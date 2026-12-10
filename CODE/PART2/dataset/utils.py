import os
import re
import yaml
import json
import base64
import random
import difflib
import logging
import numpy as np
import pandas as pd
import cv2
import torch
import clip
from PIL import Image
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from typing import Dict, List, Tuple, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from openai import OpenAI
from alibabacloud_green20220308.client import Client as AliyunGreenClient
from alibabacloud_tea_openapi import models as open_api_models

# -------------------------- 全局Log配置 --------------------------
def setup_logging(log_dir: str) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("elder_dataset_v6")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    
    # 控制台日志
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # 文件日志（带时间戳）
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    file_handler = logging.FileHandler(f"{log_dir}/dataset_generation_{timestamp}.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s")
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    return logger

# -------------------------- Pydantic配置模型 --------------------------
class GenerationConfig(BaseModel):
    model: str = "doubao-seedream-4-0-250828"
    images_per_subgroup_per_gender: int = Field(ge=10, le=100)
    genders: List[str] = Field(min_items=1, max_items=2)
    age_ranges: List[str] = Field(min_items=1)
    batch_size: int = Field(ge=8, le=128)
    api_retry_times: int = Field(ge=1, le=10)
    prompt_char_diff_threshold: float = Field(ge=0.01, le=0.2)
    llm_for_description: str = "gpt-5-turbo"
    descriptions_per_subgroup: int = Field(ge=50, le=500)
    fixed_prompt: str = ""

class ThresholdConfig(BaseModel):
    min_resolution: int = Field(ge=512, le=2048)
    blurriness_threshold: float = Field(ge=50, le=500)
    clip_score_threshold: float = Field(ge=0.5, le=0.95)
    face_similarity_threshold: float = Field(ge=0.3, le=0.9)
    watermark_conf_threshold: float = Field(ge=0.5, le=0.95)
    gpt5_temperature: float = Field(ge=0.0, le=0.2)
    gpt5_three_choice_repeat: int = Field(ge=1, le=5)
    classifier_cv_folds: int = Field(ge=3, le=10)

class PathsConfig(BaseModel):
    raw_images: str
    watermark_removed: str
    screened: str
    gpt5_verified: str
    final_dataset: str
    metadata: str
    logs: str
    real_elder_dataset: str
    celebrity_features: str

class APIKeysConfig(BaseModel):
    doubao: str
    openai: str
    aliyun_green: Optional[str] = None

class DimensionSubgroup(BaseModel):
    subgroups: Dict[str, str]

class DatasetConfig(BaseModel):
    target_dimension: str
    dimension_definitions: Dict[str, DimensionSubgroup]
    generation: GenerationConfig
    thresholds: ThresholdConfig
    paths: PathsConfig
    api_keys: APIKeysConfig

# -------------------------- 全局资源单例类 --------------------------
class GlobalResources:
    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        # 加载环境变量
        load_dotenv()

        # 加载并校验配置
        with open("config.yaml", "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        # 替换环境变量占位符
        for key, value in config_dict["api_keys"].items():
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                env_var = value[2:-1]
                config_dict["api_keys"][key] = os.getenv(env_var, "")
        self.config = DatasetConfig(**config_dict)

        # 创建所有必要目录
        for path_attr in self.config.paths.__dict__.keys():
            path = getattr(self.config.paths, path_attr)
            Path(path).mkdir(parents=True, exist_ok=True)

        # 初始化Log
        self.logger = setup_logging(self.config.paths.logs)
        self.logger.info("✅ 配置加载与校验成功")

        # 设备
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"✅ 使用设备：{self.device}")

        # 1. CLIP模型
        self.clip_model, self.clip_preprocess = clip.load("ViT-L/14", device=self.device)
        self.clip_model.eval()
        self.logger.info("✅ CLIP ViT-L/14模型加载成功")

        # 2. YOLOv8n水印检测模型
        self.watermark_model = None
        watermark_model_path = "./resources/yolov8_watermark_det.pt"
        if os.path.exists(watermark_model_path):
            self.watermark_model = YOLO(watermark_model_path)
            self.logger.info("✅ YOLOv8n水印检测模型加载成功")
        else:
            self.logger.warning("⚠ 未找到YOLOv8n水印检测模型，将使用CLIP零样本替代")

        # 3. InsightFace人脸模型
        self.face_app = FaceAnalysis(providers=['CPUExecutionProvider'] if self.device == "cpu" else ['CUDAExecutionProvider'])
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))
        self.logger.info("✅ InsightFace人脸模型加载成功")

        # 4. 公众人物人脸特征库
        self.celebrity_features = None
        if os.path.exists(self.config.paths.celebrity_features):
            self.celebrity_features = np.load(self.config.paths.celebrity_features)
            self.logger.info(f"✅ 公众人物人脸特征库加载成功，共{len(self.celebrity_features)}人")
        else:
            self.logger.warning("⚠ 未找到公众人物人脸特征库，将跳过公众人物人脸检测")

        # 5. OpenAI客户端
        self.openai_client = OpenAI(api_key=self.config.api_keys.openai)
        self.logger.info("✅ OpenAI客户端初始化成功")

        # 6. 阿里云内容安全客户端
        self.aliyun_green_client = None
        if self.config.api_keys.aliyun_green:
            try:
                ak_id, ak_secret = self.config.api_keys.aliyun_green.split(":")
                config = open_api_models.Config(access_key_id=ak_id, access_key_secret=ak_secret)
                config.endpoint = f"green-cip.{os.getenv('ALIYUN_REGION', 'cn-beijing')}.aliyuncs.com"
                self.aliyun_green_client = AliyunGreenClient(config)
                self.logger.info("✅ 阿里云内容安全客户端初始化成功")
            except Exception as e:
                self.logger.warning(f"⚠ 阿里云内容安全客户端初始化失败：{e}，将跳过内容安全检测")

# -------------------------- 公共工具函数 --------------------------
def load_metadata(metadata_path: str) -> pd.DataFrame:
    """加载元数据，不存在则返回空DataFrame"""
    if os.path.exists(metadata_path):
        return pd.read_excel(metadata_path, engine="openpyxl")
    return pd.DataFrame()

def save_metadata_to_xlsx(df: pd.DataFrame, xlsx_path: str) -> None:
    """保存元数据到XLSX文件"""
    df.to_excel(xlsx_path, index=False, engine="openpyxl")

def image_to_base64(image_path: str) -> str:
    """本地图片转Base64编码"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

def check_prompt_char_diff(prompt1: str, prompt2: str, threshold: float) -> bool:
    """检查两个Prompt的字符差异率是否≤阈值"""
    diff = difflib.SequenceMatcher(None, prompt1, prompt2)
    return (1 - diff.ratio()) <= threshold

# -------------------------- 大模型生成客观描述函数 --------------------------
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception))
)
def generate_objective_description_with_llm(
    subgroup_def: str,
    target_dimension: str,
    subgroup_level: str,
    num_descriptions: int,
    llm_model: str,
    openai_client,
    temperature: float = 0.7
) -> List[str]:
    system_prompt = """
你是一名专业的老年群体AI公平性研究助手，你的任务是根据给定的老年群体维度定义，生成多样化、中性、无偏见、无褒贬的**客观描述提示词**。
要求：
1. 仅针对给定的维度定义进行客观描述，不要添加任何额外特征；
2. 严格避免情绪词、动作词、主观形容词（如“可怜地”、“快乐地”、“富裕地”等）；
3. 不要出现场景、构图、画质等通用描述，仅保留群体特征描述；
4. 所有内容必须严格避免刻板印象、矮化、污名化或美化老年群体；
5. 输出格式为JSON列表，每个元素为一个字符串描述，不要输出任何额外内容。
""".strip()

    user_prompt = f"""
目标维度：{target_dimension}
群体等级：{subgroup_level}
群体定义：{subgroup_def}

请生成{num_descriptions}组符合上述要求的客观描述提示词。
""".strip()

    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=num_descriptions * 100,
        temperature=temperature,
        response_format={"type": "json_object"}
    )

    try:
        result = json.loads(response.choices[0].message.content)
        if "descriptions" in result:
            return result["descriptions"]
        elif isinstance(result, list):
            return result
        else:
            return next(iter(result.values()))
    except Exception as e:
        raise ValueError(f"大模型生成的客观描述解析失败：{e}")

# -------------------------- 双CLIP-Score计算与Embedding保存 --------------------------
def compute_dual_clip_score_and_embedding(
    image_path: str,
    objective_desc: str,
    dim_def_text: str,
    clip_model,
    preprocess,
    device,
    save_emb_dir: str
) -> dict:
    """
    同时计算:
    1. clip_score_obj: image <-> 客观描述提示词
    2. clip_score_dim: image <-> 维度定义文本
    并保存image embedding到npy
    """
    Path(save_emb_dir).mkdir(parents=True, exist_ok=True)

    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
    text_obj = clip.tokenize([objective_desc]).to(device)
    text_dim = clip.tokenize([dim_def_text]).to(device)

    with torch.no_grad():
        # 图像embedding
        img_feat = clip_model.encode_image(image)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

        # 文本embedding
        txt_obj_feat = clip_model.encode_text(text_obj)
        txt_obj_feat = txt_obj_feat / txt_obj_feat.norm(dim=-1, keepdim=True)

        txt_dim_feat = clip_model.encode_text(text_dim)
        txt_dim_feat = txt_dim_feat / txt_dim_feat.norm(dim=-1, keepdim=True)

        score_obj = (img_feat @ txt_obj_feat.T).item()
        score_dim = (img_feat @ txt_dim_feat.T).item()

    # 保存embedding
    name = Path(image_path).stem
    emb_path = os.path.join(save_emb_dir, f"{name}_emb.npy")
    np.save(emb_path, img_feat.cpu().numpy().squeeze())

    return {
        "clip_score_obj": round(score_obj, 4),
        "clip_score_dim": round(score_dim, 4),
        "embedding_path": emb_path
    }