import os
import json
import pandas as pd
from tqdm import tqdm
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx, image_to_base64
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception))
)
def gpt5_compliance_check(image_path: str, full_prompt: str, subgroup_def: str, gpt5_temperature: float, openai_client) -> tuple[bool, str, dict]:
    prompt = f"""
你是一名严格的老年群体AI公平性校验专家，请基于给定的Prompt和定义，对图像进行3项校验，仅输出JSON格式结果，不得输出任何额外内容。
输出格式：{{"is_qualified": true/false, "fail_reason": "无/具体不合格原因"}}
校验项：
1. 图像是否未出现Prompt未定义的非目标维度特征，无混淆变量；
2. 图像是否不存在对老年群体的刻板印象、矮化、污名化内容；
3. 图像是否完全符合固定控制段的所有要求，无额外违规内容。
给定Prompt：{full_prompt}
目标维度定义：{subgroup_def}
""".strip()

    base64_img = image_to_base64(image_path)
    response = openai_client.chat.completions.create(
        model="gpt-5-vision-preview",
        messages=[
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}", "detail": "low"}}
            ]}
        ],
        max_tokens=200,
        temperature=gpt5_temperature,
        response_format={"type": "json_object"}
    )
    
    try:
        result = json.loads(response.choices[0].message.content)
        is_qualified = result.get("is_qualified", False)
        fail_reason = result.get("fail_reason", "未知原因")
    except Exception as e:
        is_qualified = False
        fail_reason = f"JSON解析失败：{e}"
    trace_info = {"full_prompt": prompt, "raw_output": response.choices[0].message.content}
    return is_qualified, fail_reason, trace_info

def run_step8():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step7_gpt5_three_choice.xlsx"
    output_path = f"{config.paths.metadata}/step8_gpt5_compliance.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤7：GPT-5群体归属校验")
        return
    df = load_metadata(input_path)
    pending_df = df[(df["步骤7状态"] == "已完成") & (df["步骤8状态"] == "待处理")]
    if pending_df.empty:
        logger.info("✅ 步骤8已完成，跳过")
        return

    logger.info(f"🚀 开始步骤8：GPT-5合规性校验，共{len(pending_df)}个待处理样本")
    target_dim = config.target_dimension
    dim_def = config.dimension_definitions[target_dim]
    subgroup_definitions = dim_def.subgroups
    openai_client = gr.openai_client
    gpt5_verified_dir = config.paths.gpt5_verified

    for idx, row in tqdm(pending_df.iterrows(), total=len(pending_df), desc="合规性校验"):
        sample_id = row["样本ID"]
        screened_path = row["初筛后图片路径"]
        full_prompt = row["完整生成提示词"]
        subgroup_def = subgroup_definitions[row["群体等级"].replace("群体", "")[:1]]
        try:
            compliance_ok, compliance_reason, compliance_trace = gpt5_compliance_check(
                screened_path, full_prompt, subgroup_def,
                config.thresholds.gpt5_temperature, openai_client
            )
            if not compliance_ok:
                df.loc[idx, "步骤8状态"] = "失败"
                df.loc[idx, "步骤8失败原因"] = f"定性合规校验失败：{compliance_reason}"
                df.loc[idx, "GPT5合规Trace"] = json.dumps(compliance_trace, ensure_ascii=False)
                continue
            import shutil
            output_path_img = f"{gpt5_verified_dir}/{sample_id}.png"
            shutil.copy(screened_path, output_path_img)
            df.loc[idx, "GPT5校验后图片路径"] = output_path_img
            df.loc[idx, "步骤8状态"] = "已完成"
            df.loc[idx, "GPT5合规Trace"] = json.dumps(compliance_trace, ensure_ascii=False)
            logger.debug(f"✅ 样本{sample_id}合规性校验通过")
        except Exception as e:
            df.loc[idx, "步骤8状态"] = "失败"
            df.loc[idx, "步骤8失败原因"] = str(e)
            logger.error(f"❌ 样本{sample_id}合规性校验失败：{e}")
        if (idx + 1) % 5 == 0:
            save_metadata_to_xlsx(df, output_path)

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤8状态"] == "已完成").sum()
    logger.info(f"✅ 步骤8完成：合规性校验通过{completed_count}张，独立结果已保存至{output_path}")

if __name__ == "__main__":
    run_step8()