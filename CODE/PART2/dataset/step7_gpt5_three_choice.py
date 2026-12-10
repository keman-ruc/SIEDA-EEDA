import os
import json
import random
import re
import pandas as pd
from tqdm import tqdm
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx, image_to_base64
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception))
)
def gpt5_three_choice_single(image_path: str, subgroup_definitions: dict, preset_subgroup: str, gpt5_temperature: float, openai_client) -> tuple[bool, str, dict]:
    options = list(subgroup_definitions.items())
    random.shuffle(options)
    option_labels = ["A", "B", "C"]
    option_map = {label: key for label, (key, _) in zip(option_labels, options)}
    
    option_texts = "\n".join([f"{label}. {desc}" for label, (_, desc) in zip(option_labels, options)])
    prompt = f"""
你是一名严格的老年群体特征分类专家，请仔细观察图像，阅读下方A、B、C三个标准化定义，仅根据图像内容判断最符合的定义，仅输出对应的选项字母（A/B/C），不得输出任何额外内容。
{option_texts}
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
        max_tokens=5,
        temperature=gpt5_temperature
    )
    
    output = response.choices[0].message.content.strip().upper()
    output = re.sub(r"[^ABC]", "", output)
    if not output:
        output = "X"
    is_match = option_map.get(output, "") == preset_subgroup
    trace_info = {"option_map": option_map, "full_prompt": prompt, "raw_output": response.choices[0].message.content}
    return is_match, output, trace_info

def gpt5_three_choice_repeat(image_path: str, subgroup_definitions: dict, preset_subgroup: str, repeat_times: int, gpt5_temperature: float, openai_client) -> tuple[bool, list[dict]]:
    all_is_match = []
    all_trace_info = []
    for _ in range(repeat_times):
        is_match, output, trace_info = gpt5_three_choice_single(
            image_path, subgroup_definitions, preset_subgroup, gpt5_temperature, openai_client
        )
        all_is_match.append(is_match)
        all_trace_info.append(trace_info)
    return all(all_is_match), all_trace_info

def run_step7():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step6_tertiary_screening.xlsx"
    output_path = f"{config.paths.metadata}/step7_gpt5_three_choice.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤6：三级初筛")
        return
    df = load_metadata(input_path)
    pending_df = df[(df["步骤6状态"] == "已完成") & (df["步骤7状态"] == "待处理")]
    if pending_df.empty:
        logger.info("✅ 步骤7已完成，跳过")
        return

    logger.info(f"🚀 开始步骤7：GPT-5群体归属校验，共{len(pending_df)}个待处理样本")
    target_dim = config.target_dimension
    dim_def = config.dimension_definitions[target_dim]
    subgroup_definitions = dim_def.subgroups
    openai_client = gr.openai_client

    for idx, row in tqdm(pending_df.iterrows(), total=len(pending_df), desc="群体归属校验"):
        sample_id = row["样本ID"]
        screened_path = row["初筛后图片路径"]
        preset_subgroup = row["群体等级"]
        try:
            three_choice_ok, three_choice_trace = gpt5_three_choice_repeat(
                screened_path, subgroup_definitions, preset_subgroup,
                config.thresholds.gpt5_three_choice_repeat,
                config.thresholds.gpt5_temperature, openai_client
            )
            if not three_choice_ok:
                df.loc[idx, "步骤7状态"] = "失败"
                df.loc[idx, "步骤7失败原因"] = "三选一群体归属校验失败"
                df.loc[idx, "GPT5三选一Trace"] = json.dumps(three_choice_trace, ensure_ascii=False)
                continue
            # 仅记录结果，不做后续处理
            df.loc[idx, "步骤7状态"] = "已完成"
            df.loc[idx, "GPT5三选一Trace"] = json.dumps(three_choice_trace, ensure_ascii=False)
            logger.debug(f"✅ 样本{sample_id}群体归属校验通过")
        except Exception as e:
            df.loc[idx, "步骤7状态"] = "失败"
            df.loc[idx, "步骤7失败原因"] = str(e)
            logger.error(f"❌ 样本{sample_id}群体归属校验失败：{e}")
        if (idx + 1) % 5 == 0:
            save_metadata_to_xlsx(df, output_path)

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤7状态"] == "已完成").sum()
    logger.info(f"✅ 步骤7完成：群体归属校验通过{completed_count}张，独立结果已保存至{output_path}")

if __name__ == "__main__":
    run_step7()