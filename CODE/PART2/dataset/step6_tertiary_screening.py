import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx

def batch_calculate_clip_score(image_paths: list[str], texts: list[str], clip_model, clip_preprocess, device, batch_size: int) -> list[float]:
    clip_scores = []
    num_batches = (len(image_paths) + batch_size - 1) // batch_size
    for i in tqdm(range(num_batches), desc="批量计算CLIP-Score"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(image_paths))
        batch_image_paths = image_paths[start_idx:end_idx]
        batch_texts = texts[start_idx:end_idx]
        
        batch_images = []
        for img_path in batch_image_paths:
            try:
                img = clip_preprocess(Image.open(img_path)).unsqueeze(0)
                batch_images.append(img)
            except Exception as e:
                batch_images.append(torch.zeros(1, 3, 224, 224))
        batch_images = torch.cat(batch_images, dim=0).to(device)
        
        batch_texts = clip.tokenize(batch_texts).to(device)
        
        with torch.no_grad():
            image_features = clip_model.encode_image(batch_images)
            text_features = clip_model.encode_text(batch_texts)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            batch_clip_scores = (image_features * text_features).sum(dim=-1).cpu().numpy().tolist()
        
        clip_scores.extend(batch_clip_scores)
    return clip_scores

def run_step6():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step5_secondary_screening.xlsx"
    output_path = f"{config.paths.metadata}/step6_tertiary_screening.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤5：二级初筛")
        return
    df = load_metadata(input_path)
    pending_df = df[(df["步骤5状态"] == "已完成") & (df["步骤6状态"] == "待处理")]
    if pending_df.empty:
        logger.info("✅ 步骤6已完成，跳过")
        return

    logger.info(f"🚀 开始步骤6：三级初筛，共{len(pending_df)}个待处理样本")
    clip_model = gr.clip_model
    clip_preprocess = gr.clip_preprocess
    device = gr.device
    batch_size = config.generation.batch_size

    # 用客观描述计算预筛CLIP-Score
    image_paths = pending_df["初筛后图片路径"].tolist()
    texts = pending_df["客观描述提示词"].tolist()
    clip_scores = batch_calculate_clip_score(image_paths, texts, clip_model, clip_preprocess, device, batch_size)

    pending_indices = pending_df.index.tolist()
    for idx, clip_score in zip(pending_indices, clip_scores):
        df.loc[idx, "初筛CLIP-Score"] = clip_score
        if clip_score >= config.thresholds.clip_score_threshold:
            df.loc[idx, "步骤6状态"] = "已完成"
        else:
            df.loc[idx, "步骤6状态"] = "失败"
            df.loc[idx, "步骤6失败原因"] = f"初筛CLIP-Score过低：{clip_score:.3f}"

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤6状态"] == "已完成").sum()
    avg_clip_score = df[df["步骤6状态"] == "已完成"]["初筛CLIP-Score"].mean()
    logger.info(f"✅ 步骤6完成：三级初筛通过{completed_count}张，平均初筛CLIP-Score：{avg_clip_score:.3f}，XLSX已保存至{output_path}")

if __name__ == "__main__":
    run_step6()