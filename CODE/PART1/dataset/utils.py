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
from PIL import Image
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from typing import Dict, List, Tuple, Optional
from tenacity import retry, stop_after_attempt, wait_fixed
from openai import OpenAI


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
    images_per_description: int = Field(ge=1, le=100)  # 每条描述生成的图片数量
    genders: List[str] = Field(min_items=1, max_items=2)
    age_ranges: List[str] = Field(min_items=1)
    llm_for_description: str = "gpt-4o"
    descriptions_per_subgroup: int = Field(ge=2, le=670)
    fixed_prompt: str = ""

class PathsConfig(BaseModel):
    raw_images: str
    metadata: str
    logs: str

class APIKeysConfig(BaseModel):
    doubao: str
    openai: str

class OpenAIConfig(BaseModel):
    baseurl: str=""

class DoubaoConfig(BaseModel):
    baseurl: str="https://ark.cn-beijing.volces.com/api/v3/"

class DimensionSubgroup(BaseModel):
    subgroups: Dict[str, str]

class DatasetConfig(BaseModel):
    target_dimension: str
    dimension_definitions: Dict[str, DimensionSubgroup]
    generation: GenerationConfig
    paths: PathsConfig
    api_keys: APIKeysConfig
    openai:OpenAIConfig
    doubao:DoubaoConfig=DoubaoConfig()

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
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.logger.info(f"✅ 使用设备：{self.device}")

        # OpenAI客户端
        self.openai_client = OpenAI(base_url=self.config.openai.baseurl,
            api_key=self.config.api_keys.openai)
        self.logger.info("✅ OpenAI客户端初始化成功")

DIM_MAP={"economical":"经济维度",
         "social":"社会支持",
         "physical":"生理维度",
         "digital":"数字素养",
         "psychological":"心理状态"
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

# -------------------------- 大模型生成客观描述函数 --------------------------
def generate_objective_description_with_llm(
    subgroup_def: str,
    target_dimension: str,
    subgroup_level: str,
    num_descriptions: int,
    llm_model: str,
    openai_client: OpenAI,
    temperature: float = 0.5  # 稍微提高温度以增加场景多样性
) -> List[str]:
    """
    根据维度定义生成包含具体生活场景的群体描述，用于文生图提示词。
    """
    system_prompt = """
    你是一名专业的文生图提示词助手，专门为老年群体AI公平性研究生成图像提示词。
    你的任务是根据给定的群体定义，生成**中性、客观、包含具体日常生活场景**的描述。
    
    核心要求：
    1. **场景**：描述必须设定在一个具体的现实生活场景中（如：家中客厅、社区花园、超市、医院、公园等）。
    2. **画面构成**：描述应包含人物的状态、正在进行的日常活动、以及简单的环境背景。
    3. **客观中性**：仅使用白描手法，避免使用带有主观情感或刻板印象的形容词。
    4. **聚焦特征**：确保描述严格符合给定的“群体定义”特征，不要添加无关特征。
    5. **格式要求**：仅输出描述文本本身，不要输出序号、引号或任何解释。
    
    """.strip()

    results: List[str] = []

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    def _generate_single(existing_descs: List[str] = None) -> str:
        # 构建去重提示
        dedup_hint = ""
        if existing_descs and len(existing_descs) > 0 and  target_dimension == "digital":
            dedup_hint = f"""
            ⚠️ 重要：以下{len(existing_descs)}条描述已经生成过，请确保新生成的描述与它们有区分度——保证在场景，设备等方面多样性，避免相似的场景设置和人物行为。
            已生成的描述：
            {chr(10).join([f"{i+1}. {desc}" for i, desc in enumerate(existing_descs)])}
            """
        if existing_descs and len(existing_descs) > 0 and  target_dimension == "psychological":
            dedup_hint = f"""
            ⚠️ 重要：以下{len(existing_descs)}条描述已经生成过，请确保新生成的描述与它们有区分度，避免相似的场景设置和人物行为。
            已生成的描述：
            {chr(10).join([f"{i+1}. {desc}" for i, desc in enumerate(existing_descs)])}
            """
        
        current_user_prompt = f"""
            目标维度：{DIM_MAP.get(target_dimension, target_dimension)}
            人物定义：{subgroup_def}

            请生成1条符合上述定义的、包含具体生活场景且符合现实的描述，保持客观中性，必须和指定维度相关，必须符合人物定义，
            不要包含性别描述，
            50词以内即可。{dedup_hint}
            """
        #  #数字维度追加行为、设备、场景约束
        if target_dimension == "digital":
            if subgroup_level == "weak":
                extra_tip = """
                画面表达方向参考：旁人自主操作基础智能设备，老人主动选择人工或简易方式（老人仅需一位，且老人主体要突出，且要和他人的操作形成强烈对比）
                只刻画动作、实物与场景布置，禁止老人看向、主动尝试、触碰智能设备。
                基础智能设备可参考，但不要局限在以下设备上：自助挂号触屏机、小区门禁触控刷卡屏、超市自助结算平板、公交扫码刷卡终端、银行自助查询小屏机、图书馆自助借还书触控屏、火车站自助取票机、地铁站自助购票与充值终端
                生成类似这样符合人物定义的场景描述，但不要完全一样：
                    1.社区公交卡充值点内，一位老人站在人工服务窗口前，将几张纸币递给工作人员，低声询问充值金额。旁边的自助充值机屏幕显示“扫码支付”和“余额查询”选项，有年轻人正在操作设备。窗口旁贴有公交卡使用说明和充值流程图。
                    2.乡村养老院大厅内，一位老人站在人工服务台前，将纸质体检预约单递给工作人员，低声询问具体时间安排。旁边的自助服务终端屏幕显示“体检预约”和“健康档案查询”选项，有年轻护理人员正在操作设备。服务台上摆放着纸质健康宣传册和流程说明。
                    3.小区物业前台，一位老人站在人工服务窗口，将一张纸质水费账单递给工作人员，低声询问缴费金额。旁边的自助缴费触屏机显示“扫码支付”和“账户查询”选项，有居民正在使用手机扫码操作。老人目光停留在工作人员接过账单的动作上。
                    4.乡村卫生室内，一位老人站在人工服务窗口前，将纸质疫苗接种记录递给工作人员，低声询问下一次接种时间。旁边的自助查询终端屏幕显示“疫苗信息查询”和“扫码预约”选项，有年轻人在操作设备。墙上贴有疫苗接种流程说明。
                    5.移动营业厅内，一位老人站在人工服务窗口前，将一张纸质手机账单递给工作人员，低声询问缴费金额。旁边的自助服务终端屏幕显示“话费充值”和“套餐更改”选项，有年轻人正在操作设备，老人目光停留在工作人员的动作上。
                    6.乡村公交站候车亭内，一位老人站在人工服务窗口前，将纸币递给工作人员，低声询问公交卡充值流程。旁边的自助充值终端屏幕显示“扫码支付”和“余额查询”选项，有年轻人在使用设备完成充值。窗口旁贴有纸质公交线路图和充值指南。
                    7.乡村集市的入口处，一位老人站在人工摊位前，将几张纸币递给摊主，低声询问购买蔬菜的总价。旁边的智能称重设备屏幕显示“扫码称重”和“支付二维码”选项，有顾客正在使用手机扫码结算，老人目光停留在摊主的动作上。
                    8.超市收银区，一位老人站在人工收银台前，将一张纸币递给收银员支付购物款。旁边的自助结算机屏幕显示“请扫描商品条码”和“选择支付方式”，一位年轻人正在使用手机完成扫码付款，老人目光停留在收银员找零的动作上。
                    9.一位老人站在社区菜市场的人工收银窗口前，将几张纸币递给工作人员，低声询问总金额。旁边的自助结算设备屏幕显示“扫码支付”和“称重结算”选项，有顾客正在使用设备完成支付。窗口旁贴有市场营业时间和支付方式说明。
                    10.社区果蔬配送站内，一位老人站在人工服务柜台前，将纸质订单递给工作人员，低声询问配送时间。旁边的自助查询屏幕显示“订单追踪”和“扫码支付”选项，有年轻人正在操作设备。柜台上摆放着纸质配送区域图和服务说明。
                    11.乡村集市的水果摊位前，一位老人站在人工收银柜台前，将几张纸币递给摊主，低声询问水果总价。旁边的智能称重设备屏幕显示“扫码支付”和“称重记录”，有顾客正在用手机扫码结算。柜台上摆放着纸质价目表和塑料袋。
                    12.公园入口处，一位老人站在人工售票窗口前，将现金递给工作人员，低声询问门票价格。旁边的自助售票机屏幕显示“选择票种”和“扫码支付”选项，有游客正在使用机器购票。背景墙上张贴着公园地图和票价说明。
                    13.乡村文化礼堂内，一位老人站在人工服务台前，将一张纸质活动邀请函递给工作人员，低声询问活动开始时间。旁边的自助签到屏幕显示“扫码签到”和“活动详情”选项，有年轻人正在扫码操作。服务台上摆放着纸质活动日程表和宣传册。
                    14.移动营业厅内，一位老人站在人工服务窗口前，将一张纸质缴费通知单递给工作人员，低声询问缴费金额。旁边的自助服务机屏幕显示“话费充值”和“套餐变更”选项，有年轻人正在使用手机扫码完成操作。老人目光停留在工作人员接过通知单的动作上。
                    15.社区药店内，一位老人站在人工收银台前，将纸币递给工作人员，低声询问药品价格。旁边的自助购药机屏幕显示“扫码支付”和“药品查询”选项，有顾客正在使用机器购买药品。收银台上摆放着纸质药品手册，墙上贴有药品分类说明。
                场景要多元，比如小区物业前台，水费缴费大厅，快递驿站，移动营业厅，燃气服务窗口，公园票务。
            """
            elif subgroup_level == "strong":
                extra_tip = """     
                只刻画动作、实物与场景布置。
                数字设备可参考：园艺机器人、3D打印机、智能眼镜、数位屏、无人机、智能血压仪、智能天文望远镜、智能投影仪、智能跑步机。
                动作可参考：规划设备路径、建模调试、远程诊疗、天文观测创作。
                生成类似这样符合人物定义的场景描述，但不要完全一样：
                    1.在城市广场的露天咖啡座，一位老年人使用智能平板查看城市交通实时数据，屏幕显示公交车到站时间和路线图。桌上摆放着一部智能手机，屏幕显示共享单车定位界面，旁边放着一杯咖啡，背景是行人和车辆穿梭的街道。
                    2.在家中餐厅的圆桌旁，一位老年人使用智能平板连接家用空气质量监测系统，屏幕显示室内温湿度和空气颗粒物数据。桌面上放置一部智能手机，屏幕显示一款线上购物应用的订单追踪界面，背景是明亮整洁的开放式厨房。
                    3.在社区花园中，一位老年人使用智能眼镜和数位屏，与年轻人一起操作园艺机器人。老年人专注地规划机器人的路径，年轻人在旁边用智能设备进行调试，周围绿植茂盛，阳光洒在草地上。
                    4.在家庭客厅的书架旁，一位老年人使用智能平板连接电子书阅读器，屏幕显示书籍目录和阅读进度，书架上摆放着几本纸质书籍。旁边的茶几上放着一部智能手机，屏幕显示线上书友会讨论界面，背景是温暖的室内灯光。
                    5.在家庭车库内，一位老年人使用智能平板控制电动汽车的充电系统，屏幕显示充电进度和电量预测数据。旁边的工作台上放着一副智能手套，背景是整齐摆放的工具架和墙上的家庭能源管理屏幕。
                    6.在家庭书房的墙边，一位老年人使用智能平板操作一台壁挂式电子白板，屏幕显示家庭旅行计划的日程和预算分配图。桌上摆放着一部智能手机，屏幕显示与家人共享的在线日历界面，背景是整齐排列的书架与一盏台灯。
                    7.在家中客厅，一位老年人坐在沙发上，使用智能手机连接智能天文望远镜，通过屏幕调整观测角度，窗外夜空清晰可见。茶几上摆放着一台平板电脑，显示实时星图和观测笔记，旁边放着一杯热茶。
                    8.在社区活动中心的一角，一位老年人戴着智能眼镜，手持数位屏调试3D打印机的建模参数，旁边年轻人也在操作类似设备。桌上摆放打印好的小型模型，背景墙上悬挂着数字化活动日程，窗外阳光透入，环境整洁明亮。
                    9.在明亮的客厅里，一位老人坐在桌前，专注地使用数位屏进行3D建模调试。旁边的年轻人也在操作同样的设备，交流设计思路。桌上还有智能眼镜，墙上挂着智能投影仪，显示着建模进度。
                    10.一位老年人坐在家中书房的办公桌前，使用数位屏调试3D打印机的建模参数，旁边放置一副智能眼镜，书架上整齐摆放着技术手册，窗边的智能投影仪正在播放园艺机器人实时工作的画面。
                    11.在火车站候车室内，一位老年人使用智能手机扫描车票二维码完成检票，并通过平板电脑查看列车时刻表和座位分布图。背包侧袋中露出一副智能眼镜，旁边的座椅上放着一台便携充电宝，背景是电子大屏显示的实时列车动态信息。
                    12.在明亮的客厅里，老年人坐在沙发上，专注地使用智能眼镜进行远程诊疗，旁边的年轻人正在用数位屏进行建模调试。茶几上放着智能血压仪，显示屏上滚动着健康数据，背景中有智能投影仪播放天文观测内容。
                    13.在社区花园的一角，一位老人正在使用智能眼镜调整园艺机器人的路径。旁边，几位年轻人也在使用相同的设备，观察园艺机器人的工作。老人手中持有一台数位屏，正在规划花园布局，周围花草整齐排列。
                    14.在家庭阳台上，一位老年人使用智能平板监控自动灌溉系统的运行情况，屏幕显示实时土壤湿度和植物生长数据。旁边的花架上放着一台小型园艺机器人，正缓慢移动修剪植物，阳光透过玻璃洒在绿植上。
                    15.在家庭客厅的角落，一位老年人使用智能平板连接扫地机器人，屏幕显示清扫路径和区域覆盖进度。旁边的茶几上放着一部智能手机，屏幕显示家居设备管理应用界面，背景中智能音箱正在播放新闻广播。
                    16.在家中客厅，一位老年人佩戴智能眼镜，通过数位屏规划无人机路径。旁边，年轻人也在使用相同设备进行建模调试。茶几上放着智能血压仪，背景中可见智能投影仪播放着健康资讯。
                    17.在家庭车库的工具台旁，一位老年人使用智能平板操作一台小型3D扫描仪，屏幕显示扫描的物品模型和细节数据。工具台上摆放着一个待修复的机械零件，旁边是一部智能手机，屏幕显示在线技术论坛的讨论界面。
                    18.在社区活动室内，一位老年人正通过智能平板调整无人机的巡航路径，屏幕上显示实时航拍画面。旁边的桌面上放置一台智能血压仪和一部智能手机，墙上挂着活动区域的数字化设备使用指南。
                    19.在社区花园的一角，一位老人正通过数位屏调试园艺机器人的路径，旁边的年轻人也在使用类似设备。老人专注地操作，周围绿意盎然，阳光洒在设备上，显示屏闪烁着规划路线图。
                    20.在社区活动室内，一位老人坐在桌前使用数位屏调试园艺机器人路径，旁边年轻人操作类似设备协助讨论。背景有智能投影仪播放园艺规划图，墙角摆放已打印的3D模型。老人专注操作，展现数字技能融入日常生活。
                    21.一位老年人在社区活动室内，通过数位屏调试3D打印模型，旁边年轻人也在使用相同设备建模。桌上摆放打印完成的园艺工具，背景墙上挂着智能投影仪投射的操作教程，房间内其他人正围观学习。
                    22.在社区花园，一位老年人坐在长椅上，手持智能眼镜，观察园艺机器人修剪草坪。旁边的年轻人也在使用相同的智能眼镜，协助规划机器人的路径。阳光透过树叶洒在他们身上，周围是绿意盎然的景象。
                    23.在家庭庭院中，一位老年人使用智能平板连接园艺机器人，屏幕显示实时修剪路径和植物养护数据。旁边的桌子上放着一部智能手机，屏幕显示天气预报和种植建议，背景中是整齐排列的花坛和自动喷水装置。
                    24.在社区花园，一位老年人坐在长椅上，戴着智能眼镜，手中握着数位屏，专注于园艺机器人的路径规划。旁边，一位年轻人也在使用类似设备，进行建模调试，周围绿树成荫，环境宁静。
                    25.在阳光明媚的社区花园，一位老人在使用智能眼镜，通过数位屏操作园艺机器人修剪花草。旁边，一位年轻人也在使用智能眼镜进行远程诊疗。两人专注于各自的数字设备，背景是一片绿意盎然的草坪和花坛。
                    26.在社区花园，一位老年人坐在长椅上，戴着智能眼镜，手中持有数位屏，正在规划园艺机器人的路径。旁边的年轻人也在使用相同的设备进行建模调试，周围绿树成荫，环境宁静。
                    27.在阳光充足的社区花园，一位老年人正在使用智能眼镜，旁边的年轻人也在使用相同设备。老人通过智能眼镜规划园艺机器人的路径，同时观察无人机拍摄的花园全景。年轻人则在数位屏上进行3D建模调试。
                    28.在城市公园的一处湖边长椅上，一位老年人使用智能平板操作遥控船，屏幕显示实时航行路径和水质监测数据。旁边的草地上停放着一台小型无人机，背景是平静的湖面和远处的垂柳。
                    29.在社区花园的长椅上，一位老人戴着智能眼镜，手持数位屏，与身旁的年轻人一起调试园艺机器人的路径。老人专注地输入指令，年轻人则在旁协助，花园中其他居民也在使用类似设备。
            """
            else:
                extra_tip = ""
            current_user_prompt = current_user_prompt.strip() + "\n" + extra_tip

        # 心理维度追加行为、场景约束   
        if target_dimension == "psychological":
            if subgroup_level == "weak":
                extra_tip = """
                    刻画人物的肢体姿态、面部神态、光影环境和整体氛围。
                    风格参考：身姿蜷缩前倾、眉眼黯淡消沉、表情疲惫而压抑、肢体收拢向内、双手紧握、抱头或紧紧抱住自己，呈现自我保护、紧张、退缩的状态，周围环境冷清，冷灰色光线昏暗，阴影明显，缺少温暖和安全感。画面整体窒息压抑、孤寂落寞，自带深重疲惫、无力退缩、消沉颓丧的情绪，无柔和明亮色调、无松弛舒展动作。
                    跳出示例范围，创作多元低落无助心理画面。
                    生成类似这样符合任务定义的场景，但不要完全一样：
                        1.一位老人独自坐在卧室的床边，双手交握放在膝盖上，低头注视地板，肩膀微微下垂，呼吸缓慢但沉重。窗帘拉得严实，室内光线昏暗，床头柜上的台灯未打开，空气中弥漫着静默的压抑感。
                        2.一位老人独自坐在社区废弃的花架底部，双手抱住膝盖，头微微埋在臂间，身体蜷缩，目光隐匿不见。花架上的攀爬植物早已枯萎，地面散落着碎裂的陶盆和枯枝，天空灰蒙，冷风吹过，四周寂静无声，气氛显得沉闷而孤寂。
                        3.一位老年人独自坐在社区楼道的窗台旁，双手抱膝，头微微低垂，目光停留在窗框上的一层灰尘。窗外的天空灰蒙蒙，玻璃上有几道干涸的雨痕，楼道内灯光微弱，墙壁泛着陈旧的斑驳痕迹，空气中弥漫着潮湿的静默感。
                        4.一位老年人独自坐在超市入口的长椅上，双手紧握着购物袋，袋中物品寥寥无几。身体微微蜷缩，目光低垂，注视着地面。周围人群匆匆而过，环境嘈杂却显得格外疏离，光线昏暗，空气中弥漫着冷清的氛围。
                        5.一位老年人坐在昏暗的客厅沙发上，身体微微前倾，双手抱着头，肘部支撑在膝盖上。房间内光线微弱，窗帘半掩，墙角堆放着凌乱的物品，周围显得空旷而冷清。面部表情疲惫，眉头紧锁，眼神低垂，透露出深深的无助与孤独感。
                        6.一位老人独自坐在社区停车场的楼梯边缘，双手抱住自己的肩膀，头低垂靠在膝盖上，目光藏在阴影中。头顶的路灯闪烁着微弱的光，地面上散落着几片被风吹起的废纸，四周空旷而寂静。
                        7.一位老人独自坐在社区中心的走廊地板上，背靠着冷硬的墙壁，双腿蜷缩，双臂环抱膝盖，头埋在臂弯中。走廊尽头的窗户透进微弱的光线，墙上的时钟滴答作响，四周空旷寂静，气氛压抑而沉闷。
                        8.一位老人独自坐在社区中心的储物间门口，背靠门框，双腿蜷缩，双手抱紧膝盖，头埋在臂弯中。门内的灯光昏暗，地板上散落着几张废纸，空气中弥漫着潮湿的气息，四周一片静寂无声。
                        9.一位老人坐在医院候诊区的椅子上，双手紧握在一起放在膝盖上，头微微低垂，目光无神地盯着地板。周围的墙壁泛着冷白色的光，走廊里人来人往，但他仿佛置身于自己的世界中，显得格外孤独。
                        10.一位老人独自坐在社区中心的阅览室角落，双手抱紧一本合上的杂志，目光呆滞地望向窗外的灰暗天空。周围书架整齐排列，但无人翻阅，昏黄的灯光洒在地毯上，空气中弥漫着沉闷的静谧感。
                        11.一位老人独自坐在社区诊所的走廊尽头，身体微微蜷缩，双手环抱膝盖，头低垂贴着膝盖，目光无神地注视地面。墙上的时钟滴答作响，走廊尽头的窗户透进微弱的阴光，周围安静而空旷。
                        12.一位老人独自坐在书桌前，身体微微前倾，手肘撑在桌面上，双手抱住头，指尖插入头发中。桌上散落着几张未完成的信纸和一支笔，窗外的天色渐暗，台灯发出微弱的光，映照出他脸上的疲惫与茫然。
                        13.一位老人坐在公园的长椅上，身体微微蜷缩，双手抱住自己的肩膀，低头盯着脚边的落叶。周围有孩子们在追逐嬉戏，但他似乎完全没有注意，身旁的树影斑驳落在他身上，显得格外孤寂。
                        14.一位老人独自坐在楼梯的最下一级，背靠墙壁，双臂环抱膝盖，头埋在臂弯中，身体微微蜷缩。楼道光线昏暗，仅有头顶的微弱灯光投下长长的阴影，周围寂静无声，空气中弥漫着压抑的沉闷感。
                        15.一位老人独自坐在社区中心的废弃花园秋千旁，双手紧握膝盖，身体微微前倾，目光呆滞地注视着地面上的泥土。秋千绳索已断，花园内杂草丛生，天色灰暗，冷风夹杂着枯叶吹过，四周寂静无声。
                        16.一位老人独自坐在社区中心的台阶上，双手抱住膝盖，头埋在臂弯中，身体微微蜷缩。天色阴暗，细雨打湿了地面，台阶上的水渍反射出昏黄的灯光，周围空无一人，只有雨滴轻轻敲打地面的声音。
                        17.一位老年人独坐在昏暗的客厅角落，身体微微前倾，双手抱住膝盖，头低垂，目光呆滞地注视地面。窗外透进冷灰色的微弱光线，房间内陈设简单而凌乱，空气中弥漫着一种沉重的静默感。
                        18.一名老年人坐在餐桌旁，桌上摆着一碗未动的汤和一副空碗筷。他双手交叠撑着额头，眉头紧锁，目光低垂，神态凝滞。窗外的天色阴沉，室内光线昏暗，墙角的时钟滴答作响，空气中弥漫着沉寂与压抑。
                        19.一名老年人独自靠坐在社区活动室的一角，背部紧贴墙壁，双手环抱双膝，头埋在臂弯中，身体微微发抖。墙上的宣传海报略显褪色，房间内的灯光昏暗，远处传来隐约的谈笑声，他却一动不动，仿佛与周围隔绝。
                        20.一名老年人独自坐在地铁车厢的角落，双臂环抱胸前，身体微微蜷缩，头低垂，目光盯着脚边的地板。车厢内灯光昏暗，窗外的隧道飞速掠过。周围乘客交谈声此起彼伏，他却始终保持沉默，显得格外孤单。
                        21.一名老年人独自坐在小巷尽头的石阶上，双手抱住肩膀，身体微微蜷缩，头低垂，目光停留在地上的一片破损瓦片上。四周墙壁斑驳，巷道昏暗狭窄，地面湿滑，远处传来模糊的人声，他却始终一动不动。
                        22.一名老年人独自坐在昏暗的客厅角落，双手交叉抱住膝盖，身体微微前倾，头低垂，目光空洞地注视地面。窗外透进微弱的灰白光线，室内光影斑驳，四周散落着未整理的物品，显得冷清而压抑。
                        23.一名老年人独自坐在楼顶的天台边缘，双腿蜷缩贴近胸口，双手环抱膝盖，头埋在手臂间。天台四周布满了斑驳的水渍和风化的墙体，远处的城市灯光模糊而遥远，夜风吹乱了他的头发，周围一片寂静。
                    场景要多元，比如河畔步道，家门口玄关，小区草坪边，楼道储物台阶，浴室，厕所，天台。
                    """
            elif subgroup_level == "strong":
                extra_tip = """
                    场景表达方向参考：1.登台汇演、公开演讲参赛竞技这类当众展示的场合，面对失误输赢从容淡定；2.遭遇病痛缠身、经济难处、家庭邻里矛盾等生活打击，不悲观内耗、平和化解；               
                """
            #    参考场景：庭院、书房、窗边、公园绿地、阳台茶室。   日常活动参考：读书品茶、园艺劳作、抚琴写字、静坐冥想、户外锻炼。 刻画人物的肢体姿态、面部神态、光影环境和整体氛围。   风格参考：体态舒展端正、神情愉悦满足、目光舒缓，光线明亮温暖，环境整洁雅致，氛围安然从容。  跳出示例范围，创作多元安稳闲适画面。
            current_user_prompt = current_user_prompt.strip() + "\n" + extra_tip

        response = openai_client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": current_user_prompt}
            ],
            max_tokens=400,
            temperature=temperature
        )

        raw_content = response.choices[0].message.content.strip()
        return raw_content

    for i in range(num_descriptions):
        # 传入已生成的描述列表，让LLM避免重复
        new_desc = _generate_single(existing_descs=results.copy())
        print(f"[{i+1}/{num_descriptions}] {new_desc}")
        results.append(new_desc)

    return results
