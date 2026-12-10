import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx

def zero_shot_watermark_detect(image_path: str, clip_model, clip_preprocess, device, threshold: float = 0.7) -> tuple[bool, list[tuple[int, int, int, int]]]:
    class_names = [
        "a photo without any watermark, logo, or text overlay",
        "a photo with a watermark or logo in the bottom right corner",
        "a photo with a watermark or logo in the bottom left corner",
        "a photo with a watermark or logo in the top right corner",
        "a photo with a watermark or logo in the top left corner"
    ]
    image = clip_preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    text = clip.tokenize(class_names).to(device)
    with torch.no_grad():
        image_features = clip_model.encode_image(image)
        text_features = clip_model.encode_text(text)
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
    if similarity[0][0].item() >= threshold:
        return False, []
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    return True, [(int(w*0.7), int(h*0.7), w, h)]

def remove_watermark_inpainting(image_path: str, output_path: str, watermark_boxes: list[tuple[int, int, int, int]]) -> bool:
    img = cv2.imread(image_path)
    if img is None:
        return False
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    for box in watermark_boxes:
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = 255
    img_inpainted = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    cv2.imwrite(output_path, img_inpainted)
    return True

def run_step3():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step2_image_generation.xlsx"
    output_path = f"{config.paths.metadata}/step3_watermark_removal.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤2：批量图片生成")
        return
    df = load_metadata(input_path)
    pending_df = df[(df["步骤2状态"] == "已完成") & (df["步骤3状态"] == "待处理")]
    if pending_df.empty:
        logger.info("✅ 步骤3已完成，跳过")
        return

    logger.info(f"🚀 开始步骤3：智能去水印，共{len(pending_df)}个待处理样本")
    watermark_model = gr.watermark_model
    clip_model = gr.clip_model
    clip_preprocess = gr.clip_preprocess
    device = gr.device
    watermark_removed_dir = config.paths.watermark_removed

    for idx, row in tqdm(pending_df.iterrows(), total=len(pending_df), desc="智能去水印"):
        sample_id = row["样本ID"]
        raw_image_path = row["原始图片路径"]
        output_path_img = f"{watermark_removed_dir}/{sample_id}.png"
        try:
            has_watermark = False
            watermark_boxes = []
            if watermark_model:
                results = watermark_model(raw_image_path, conf=config.thresholds.watermark_conf_threshold)
                watermark_boxes = results[0].boxes.xyxy.cpu().numpy().astype(int).tolist()
                has_watermark = len(watermark_boxes) > 0
            else:
                has_watermark, watermark_boxes = zero_shot_watermark_detect(raw_image_path, clip_model, clip_preprocess, device)
            if has_watermark:
                success = remove_watermark_inpainting(raw_image_path, output_path_img, watermark_boxes)
                if not success:
                    df.loc[idx, "步骤3状态"] = "失败"
                    df.loc[idx, "步骤3失败原因"] = "图像修复失败"
                    continue
                df.loc[idx, "去水印后图片路径"] = output_path_img
                df.loc[idx, "是否有水印"] = True
            else:
                import shutil
                shutil.copy(raw_image_path, output_path_img)
                df.loc[idx, "去水印后图片路径"] = output_path_img
                df.loc[idx, "是否有水印"] = False
            df.loc[idx, "步骤3状态"] = "已完成"
            logger.debug(f"✅ 样本{sample_id}智能去水印完成")
        except Exception as e:
            df.loc[idx, "步骤3状态"] = "失败"
            df.loc[idx, "步骤3失败原因"] = str(e)
            logger.error(f"❌ 样本{sample_id}智能去水印失败：{e}")
        if (idx + 1) % 10 == 0:
            save_metadata_to_xlsx(df, output_path)

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤3状态"] == "已完成").sum()
    logger.info(f"✅ 步骤3完成：智能去水印完成{completed_count}张，XLSX已保存至{output_path}")

if __name__ == "__main__":
    run_step3()