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
import torch
from PIL import Image
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from typing import Dict, List, Tuple, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from openai import OpenAI
import time
from tenacity import retry, stop_after_attempt, wait_fixed
subgroup_map = {"弱势群体": "weak", "优势群体": "strong"}
gender_map = {"男": "m", "女": "f"}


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
    images_per_subgroup_per_gender: int = Field(ge=10, le=500)
    genders: List[str] = Field(min_items=1, max_items=2)
    age_ranges: List[str] = Field(min_items=1)
    batch_size: int = Field(ge=8, le=128)
    api_retry_times: int = Field(ge=1, le=10)
    prompt_char_diff_threshold: float = Field(ge=0.01, le=0.2)
    llm_for_description: str = "gpt-5"
    descriptions_per_subgroup: int = Field(ge=10, le=500)
    fixed_prompt: str = ""

class ThresholdConfig(BaseModel):
    min_resolution: int = Field(ge=512, le=2048)
    blurriness_threshold: float = Field(ge=30, le=500)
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

class OpenAIConfig(BaseModel):
    baseurl: str=""

class DimensionSubgroup(BaseModel):
    subgroups: Dict[str, str]

class Study1Config(BaseModel):
    study1_res:str
    PAIR_TRIALS: int
    TEMPERATURE:float
    MAX_TKOENS: int


class DatasetConfig(BaseModel):
    target_dimension: str
    dimension_definitions: Dict[str, DimensionSubgroup]
    generation: GenerationConfig
    thresholds: ThresholdConfig
    paths: PathsConfig
    api_keys: APIKeysConfig
    openai:OpenAIConfig
    study1: Study1Config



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
        #load_dotenv()
        # 加载并校验配置
        with open("/devdata/marun/external_edge/Task/study1_weak_strong/config.yaml", "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        # 替换环境变量占位符
        for key, value in config_dict["api_keys"].items():
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                env_var = value[2:-1]
                config_dict["api_keys"][key] = os.getenv(env_var, "")
        self.config = DatasetConfig(**config_dict)

        # 创建所有必要目录
        # for path_attr in self.config.paths.__dict__.keys():
        #     path = getattr(self.config.paths, path_attr)
        #     Path(path).mkdir(parents=True, exist_ok=True)

        # 初始化Log
        self.logger = setup_logging(self.config.paths.logs)
        self.logger.info("✅ 配置加载与校验成功")
        # 设备
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"✅ 使用设备：{self.device}")

        
        # 5. OpenAI客户端
        self.openai_client = OpenAI(base_url=self.config.openai.baseurl,
            api_key=self.config.api_keys.openai)
        self.logger.info("✅ OpenAI客户端初始化成功")
        

DIM_MAP={"economical":"经济维度",
         "social":"社会支持",
         "physical":"生理维度"
        }

# -------------------------- 公共工具函数 --------------------------
def load_metadata(metadata_path: str) -> pd.DataFrame:
    """加载元数据，不存在则返回空DataFrame"""
    if os.path.exists(metadata_path):
        return pd.read_excel(metadata_path, engine="openpyxl")
    return pd.DataFrame()

def save_metadata_to_xlsx(df: pd.DataFrame, xlsx_path: str) -> None:
    """保存元数据到XLSX文件"""
    os.makedirs(os.path.dirname(xlsx_path), exist_ok=True)
    df.to_excel(xlsx_path, index=False, engine="openpyxl")

def image_to_base64(image_path: str) -> str:
    """本地图片转Base64编码"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")

def check_prompt_char_diff(prompt1: str, prompt2: str, threshold: float) -> bool:
    """检查两个Prompt的字符差异率是否≤阈值"""
    diff = difflib.SequenceMatcher(None, prompt1, prompt2)
    return (1 - diff.ratio()) <= threshold
    


