import os
import requests
import random
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((requests.exceptions.RequestException, TimeoutError))
)
def call_doubao_image_api(prompt: str, model: str, api_key: str) -> dict:
    url = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    seed = random.randint(0, 2**32-1)
    payload = {
        "model": model,
        "prompt": prompt,
        "size": "1024x1024",
        "n": 1,
        "seed": seed,
        "response_format": "url"
    }
    response = requests.post(url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    result = response.json()
    return {
        "image_url": result["data"][0]["url"],
        "seed": seed,
        "model": model,
        "raw_response": json.dumps(result, ensure_ascii=False)
    }

def run_step2():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step1_objective_desc.xlsx"
    output_path = f"{config.paths.metadata}/step2_image_generation.xlsx"

    # 检查输入
    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤1：客观描述提示词生成")
        return
    df = load_metadata(input_path)
    pending_df = df[df["步骤2状态"] == "待处理"]
    if pending_df.empty:
        logger.info("✅ 步骤2已完成，跳过")
        return

    logger.info(f"🚀 开始步骤2：组合提示词+分层存储生成图片，共{len(pending_df)}个待处理样本")
    raw_images_root = config.paths.raw_images

    # 预创建分层文件夹
    subgroup_map = {
        "弱势群体": "weak",
        "普通群体": "common",
        "优势群体": "strong"
    }
    gender_map = {
        "男": "M",
        "女": "F"
    }
    for subgroup_cn in subgroup_map.values():
        for gender_cn in gender_map.values():
            folder = os.path.join(raw_images_root, f"{gr.config.target_dimension}//{subgroup_cn}//{gender_cn}")
            Path(folder).mkdir(parents=True, exist_ok=True)
    logger.info("✅ 分层文件夹已创建")

    for idx, row in tqdm(pending_df.iterrows(), total=len(pending_df), desc="生成并分层存储图片"):
        sample_id = row["样本ID"]
        subgroup_cn = row["群体等级"]
        gender = row["性别"]
        subgroup_en = subgroup_map[subgroup_cn]
        
        # 组合提示词：固定提示词 + 客观描述
        fixed_prompt = row["固定提示词"].format(
            age_range=row["年龄区间"],
            gender=gender
        )
        objective_desc = row["客观描述提示词"]
        full_prompt = f"{fixed_prompt}\n该老年人{objective_desc}。"
        
        try:
            api_result = call_doubao_image_api(
                prompt=full_prompt,
                model=config.generation.model,
                api_key=config.api_keys.doubao
            )
            # 直接保存到分层文件夹
            img_folder = os.path.join(raw_images_root, f"//{gr.config.target_dimension}//{subgroup_en}//{gender_map[gender]}")
            img_path = os.path.join(img_folder, f"{sample_id}.png")
            img_data = requests.get(api_result["image_url"], timeout=60).content
            with open(img_path, "wb") as f:
                f.write(img_data)
            # 更新元数据（确保维度、描述、分层路径一一对应）
            df.loc[idx, "完整生成提示词"] = full_prompt
            df.loc[idx, "原始图片路径"] = img_path
            df.loc[idx, "分层存储文件夹"] = f"//{gr.config.target_dimension}//{subgroup_en}//{gender_map[gender]}"
            df.loc[idx, "生成种子"] = api_result["seed"]
            df.loc[idx, "模型版本"] = api_result["model"]
            df.loc[idx, "API原始响应"] = api_result["raw_response"]
            df.loc[idx, "步骤2状态"] = "已完成"
            logger.debug(f"✅ 样本{sample_id}生成成功，已保存至//{gr.config.target_dimension}//{subgroup_en}//{gender_map[gender]} 文件夹")
        except Exception as e:
            df.loc[idx, "步骤2状态"] = "失败"
            df.loc[idx, "步骤2失败原因"] = str(e)
            logger.error(f"❌ 样本{sample_id}生成失败：{e}")
        if (idx + 1) % 10 == 0:
            save_metadata_to_xlsx(df, output_path)

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤2状态"] == "已完成").sum()
    logger.info(f"✅ 步骤2完成：成功生成{completed_count}张图片，已按群体+性别分层存储，维度、客观描述、图片已一一对应记录")

if __name__ == "__main__":
    run_step2()