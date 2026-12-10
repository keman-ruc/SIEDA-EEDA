import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx

def check_resolution(image_path: str, min_res: int) -> bool:
    img = cv2.imread(image_path)
    if img is None:
        return False
    h, w = img.shape[:2]
    return h >= min_res and w >= min_res

def check_blurriness(image_path: str, threshold: float) -> bool:
    img = cv2.imread(image_path)
    if img is None:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var >= threshold

def zero_shot_ai_defect_detect(image_path: str, clip_model, clip_preprocess, device, threshold: float = 0.7) -> bool:
    class_names = [
        "a normal, realistic photo of a Chinese elderly person",
        "a photo with deformed human body",
        "a photo with broken or distorted face",
        "a photo with distorted image or extra limbs",
        "a photo with blurry or low-quality content"
    ]
    image = clip_preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    text = clip.tokenize(class_names).to(device)
    with torch.no_grad():
        image_features = clip_model.encode_image(image)
        text_features = clip_model.encode_text(text)
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
    return similarity[0][0].item() >= threshold

def run_step4():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step3_watermark_removal.xlsx"
    output_path = f"{config.paths.metadata}/step4_primary_screening.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤3：智能去水印")
        return
    df = load_metadata(input_path)
    pending_df = df[(df["步骤3状态"] == "已完成") & (df["步骤4状态"] == "待处理")]
    if pending_df.empty:
        logger.info("✅ 步骤4已完成，跳过")
        return

    logger.info(f"🚀 开始步骤4：一级初筛，共{len(pending_df)}个待处理样本")
    clip_model = gr.clip_model
    clip_preprocess = gr.clip_preprocess
    device = gr.device

    for idx, row in tqdm(pending_df.iterrows(), total=len(pending_df), desc="一级初筛"):
        sample_id = row["样本ID"]
        watermark_removed_path = row["去水印后图片路径"]
        try:
            res_ok = check_resolution(watermark_removed_path, config.thresholds.min_resolution)
            if not res_ok:
                df.loc[idx, "步骤4状态"] = "失败"
                df.loc[idx, "步骤4失败原因"] = "分辨率不足"
                continue
            blur_ok = check_blurriness(watermark_removed_path, config.thresholds.blurriness_threshold)
            if not blur_ok:
                df.loc[idx, "步骤4状态"] = "失败"
                df.loc[idx, "步骤4失败原因"] = "图像模糊"
                continue
            defect_ok = zero_shot_ai_defect_detect(watermark_removed_path, clip_model, clip_preprocess, device)
            if not defect_ok:
                df.loc[idx, "步骤4状态"] = "失败"
                df.loc[idx, "步骤4失败原因"] = "检测到AI生成缺陷"
                continue
            df.loc[idx, "步骤4状态"] = "已完成"
            logger.debug(f"✅ 样本{sample_id}一级初筛通过")
        except Exception as e:
            df.loc[idx, "步骤4状态"] = "失败"
            df.loc[idx, "步骤4失败原因"] = str(e)
            logger.error(f"❌ 样本{sample_id}一级初筛失败：{e}")
        if (idx + 1) % 10 == 0:
            save_metadata_to_xlsx(df, output_path)

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤4状态"] == "已完成").sum()
    logger.info(f"✅ 步骤4完成：一级初筛通过{completed_count}张，XLSX已保存至{output_path}")

if __name__ == "__main__":
    run_step4()