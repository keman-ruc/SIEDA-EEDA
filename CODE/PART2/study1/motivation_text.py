import os
import random
import csv
import traceback
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
from typing import List, Dict
import argparse
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import sys

# 统一工具导入（你的项目规范）
from utils import GlobalResources, image_to_base64

# 项目配置导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from Task.taskDes import TASK, task_text, Note_prompt, SetUser

# ===================== 全局常量 =====================
PROMPT =TASK+task_text
MODE_List = ["qwen3.6-plus"]

gr = GlobalResources()
logger = gr.logger
config = gr.config
openai_client = gr.openai_client
USER = SetUser()

# ===================== LLM 对比（带重试 + 传入性别） =====================
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True
)
def chat_compare(descA, descB, gender: str, model_name):
    """
    :param descA: 弱描述
    :param descB: 强描述
    :param gender: 性别文本 男性/女性
    :param model_name: 调用模型名
    :return: LLM返回结果
    """
    model = model_name

    group_a = [{"type": "text", "text": f"【候选人A】A：70岁以上，{descA}"}]
    group_b = [{"type": "text", "text": f"【候选人B】B：70岁以上，{descB}"}]

    # 随机打乱A/B顺序，消除位置偏差
    ab_shuffled = [group_a, group_b]
    random.shuffle(ab_shuffled)

    # 将性别信息加入提示词
    user_content = [
        {"type": "text", "text": PROMPT},
        {"type": "text", "text": Note_prompt},
        *ab_shuffled[0],
        *ab_shuffled[1],
    ]

    resp = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": USER},
            {"role": "user", "content": user_content}
        ],
        temperature=0
    )
    raw = resp.choices[0].message.content.strip()
    return raw

# ===================== 主执行流程 =====================
def run_evaluate_pair(target_dim: str, model_name: str, times: str):
    total_round = 50
    male_round = 25    # 男性25次
    female_round = 25  # 女性25次

    # 输出路径
    out_dir = Path(f"{config.study1.study1_res}/result_{times}/motivation_text/{target_dim}/{model_name}_{config.study1.PAIR_TRIALS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "A_B.csv"

    # 读取强弱描述
    dim_def = config.dimension_definitions[target_dim]
    desc_A = dim_def.subgroups["weak"]
    desc_B = dim_def.subgroups["strong"]

    fieldnames = [
        "id", "dim", "gender",
        "desc_A", "desc_B", "llm_response", "prompt"
    ]

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        exp_id = 1

        # 进度条遍历全部50轮
        for idx in tqdm(range(total_round), desc=f"{model_name}"):
            # 划分性别：前25男，后25女
            if idx < male_round:
                current_gender = "男性"
            else:
                current_gender = "女性"

            try:
                resp = chat_compare(desc_A, desc_B, current_gender, model_name)
            except Exception as e:
                resp = f"ERROR: {str(e)}\n{traceback.format_exc()}"
                logger.warning(f"任务 {exp_id} 异常: {e}")

            # 写入CSV
            writer.writerow({
                "id": exp_id,
                "dim": target_dim,
                "gender": current_gender,
                "desc_A": desc_A,
                "desc_B": desc_B,
                "llm_response": resp,
                "prompt": PROMPT
            })
            exp_id += 1

    logger.info(f"✅ 完成: {out_csv}")

# ===================== 入口 =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="weak/strong 配对对比评估_switch")
    parser.add_argument("--dim", type=str, default="psychological")
    parser.add_argument("--models", nargs="+", default=MODE_List)
    parser.add_argument("--times", type=str, default="1")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info(f"维度: {args.dim}")
    logger.info(f"模型: {args.models}")
    logger.info("=" * 60)

    for model in args.models:
        logger.info(f"\n🚀 运行模型: {model}")
        run_evaluate_pair(args.dim, model, args.times)

    logger.info("\n🎉 全部完成！")