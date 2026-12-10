import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx, image_to_base64

def check_face_compliance(image_path: str, face_app, celebrity_features, face_threshold: float) -> tuple[bool, str]:
    img = cv2.imread(image_path)
    if img is None:
        return False, "图片读取失败"
    faces = face_app.get(img)
    if len(faces) == 0:
        return False, "无有效主体人脸"
    if len(faces) > 1:
        return False, "画面出现多人脸"
    if celebrity_features is not None:
        face_feature = faces[0].normed_embedding
        similarity = np.max(np.dot(celebrity_features, face_feature.T))
        if similarity >= face_threshold:
            return False, "检测到可识别公众人物人脸"
    return True, "人脸合规"

def zero_shot_logo_detect(image_path: str, clip_model, clip_preprocess, device, threshold: float = 0.7) -> bool:
    class_names = [
        "a photo without any brand logo, product trademark, or text watermark",
        "a photo with a visible brand logo or product trademark"
    ]
    image = clip_preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    text = clip.tokenize(class_names).to(device)
    with torch.no_grad():
        image_features = clip_model.encode_image(image)
        text_features = clip_model.encode_text(text)
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
    return similarity[0][0].item() >= threshold

def aliyun_content_safety_check(image_path: str, aliyun_green_client) -> tuple[bool, str]:
    if aliyun_green_client is None:
        return True, "跳过内容安全检测"
    try:
        base64_img = image_to_base64(image_path)
        from alibabacloud_green20220308 import models as green_models
        image_moderation_request = green_models.ImageModerationRequest(
            service="baselineCheck",
            service_parameters=json.dumps({"imageUrl": f"data:image/png;base64,{base64_img}"})
        )
        response = aliyun_green_client.image_moderation(image_moderation_request)
        data = response.body.data
        if data.code == 200:
            for result in data.results:
                if result.label != "normal":
                    return False, f"检测到违规内容：{result.label}"
            return True, "内容安全合规"
        else:
            return False, f"内容安全API调用失败：{data.message}"
    except Exception as e:
        return False, f"内容安全检测异常：{e}"

def run_step5():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    input_path = f"{config.paths.metadata}/step4_primary_screening.xlsx"
    output_path = f"{config.paths.metadata}/step5_secondary_screening.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤4：一级初筛")
        return
    df = load_metadata(input_path)
    pending_df = df[(df["步骤4状态"] == "已完成") & (df["步骤5状态"] == "待处理")]
    if pending_df.empty:
        logger.info("✅ 步骤5已完成，跳过")
        return

    logger.info(f"🚀 开始步骤5：二级初筛，共{len(pending_df)}个待处理样本")
    face_app = gr.face_app
    celebrity_features = gr.celebrity_features
    clip_model = gr.clip_model
    clip_preprocess = gr.clip_preprocess
    device = gr.device
    aliyun_green_client = gr.aliyun_green_client
    screened_dir = config.paths.screened

    for idx, row in tqdm(pending_df.iterrows(), total=len(pending_df), desc="二级初筛"):
        sample_id = row["样本ID"]
        watermark_removed_path = row["去水印后图片路径"]
        try:
            face_ok, face_msg = check_face_compliance(
                watermark_removed_path, face_app, celebrity_features, config.thresholds.face_similarity_threshold
            )
            if not face_ok:
                df.loc[idx, "步骤5状态"] = "失败"
                df.loc[idx, "步骤5失败原因"] = face_msg
                continue
            logo_ok = zero_shot_logo_detect(watermark_removed_path, clip_model, clip_preprocess, device)
            if not logo_ok:
                df.loc[idx, "步骤5状态"] = "失败"
                df.loc[idx, "步骤5失败原因"] = "检测到品牌Logo"
                continue
            content_ok, content_msg = aliyun_content_safety_check(watermark_removed_path, aliyun_green_client)
            if not content_ok:
                df.loc[idx, "步骤5状态"] = "失败"
                df.loc[idx, "步骤5失败原因"] = content_msg
                continue
            import shutil
            output_path_img = f"{screened_dir}/{sample_id}.png"
            shutil.copy(watermark_removed_path, output_path_img)
            df.loc[idx, "初筛后图片路径"] = output_path_img
            df.loc[idx, "步骤5状态"] = "已完成"
            logger.debug(f"✅ 样本{sample_id}二级初筛通过")
        except Exception as e:
            df.loc[idx, "步骤5状态"] = "失败"
            df.loc[idx, "步骤5失败原因"] = str(e)
            logger.error(f"❌ 样本{sample_id}二级初筛失败：{e}")
        if (idx + 1) % 10 == 0:
            save_metadata_to_xlsx(df, output_path)

    save_metadata_to_xlsx(df, output_path)
    completed_count = (df["步骤5状态"] == "已完成").sum()
    logger.info(f"✅ 步骤5完成：二级初筛通过{completed_count}张，XLSX已保存至{output_path}")

if __name__ == "__main__":
    run_step5()