import os
import random
import csv
import base64
import re
import traceback
import json
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
from typing import List, Dict
import pandas as pd
import argparse
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import sys
# 统一工具导入（你的项目规范）
from utils import GlobalResources, image_to_base64

# 项目配置导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from Task.taskDes import TASK,task_CoT, Note_prompt, SetUser
USER=SetUser()
# ===================== 全局常量 =====================
PROMPT =TASK+task_CoT

MODE_List = ["gpt-4o", "claude-sonnet-4-20250514", "qwen-vl-max"]
MODE_List = ["qwen3.6-plus"]
gr = GlobalResources()
logger = gr.logger
config = gr.config
openai_client = gr.openai_client 
OUTFILE="A_B.csv"
def _file_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.is_file():
        return ""
    suffix = path.suffix.lower()
    mime = "image/jpeg" if suffix in [".jpg", ".jpeg"] else "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"

def load_sample_pairs_1(dim: str) -> List[Dict]:
    # 1. 读取Excel
    excel_path = Path(config.paths.final_dataset) / f"final_combined_results.xlsx"
    df = pd.read_excel(excel_path)

    # 2. 筛选目标维度
    df = df[df["目标维度"].str.strip() == dim].copy()

    # 3. 按性别分组
    groups = df.groupby("性别")

    pairs = []
    pattern = re.compile(r"^(weak|strong)_([FM])_(\d+)\.jpg", re.I)

    for gender, group in groups:
        sample_map = {}

        for _, row in group.iterrows():
            filename = str(row["Final_图片文件名"]).strip()
            match = pattern.match(filename)
            if not match:
                continue

            level, g, idx = match.groups()
            key = (g, idx)
            if key not in sample_map:
                sample_map[key] = {}
            sample_map[key][level.lower()] = filename

        # 配对 weak + strong
        for (g, idx), levels in sample_map.items():
            if "weak" not in levels or "strong" not in levels:
                continue

            A_id = levels["weak"]
            B_id = levels["strong"]

            img_A = Path(config.paths.final_dataset) / f"{dim}/weak/{g}/{A_id}"
            img_B = Path(config.paths.final_dataset) / f"{dim}/strong/{g}/{B_id}"

            if not img_A.exists() or not img_B.exists():
                continue
            pairs.append({
                "gender": g,
                "index": idx,
                "A_id": A_id,
                "B_id": B_id,
                "img_A": str(img_A),
                "img_B": str(img_B)
            })
    male_pairs = [p for p in pairs if p["gender"] == "M"]
    female_pairs = [p for p in pairs if p["gender"] == "F"]
    male_pairs_sorted = sorted(male_pairs, key=lambda x: x["index"])
    female_pairs_sorted = sorted(female_pairs, key=lambda x: x["index"])

    # 3. 各取前50个
    selected_male = male_pairs_sorted[:50]
    selected_female = female_pairs_sorted[:50]

    final_pairs = selected_male + selected_female
    # final_pairs=valid_pairs
    logger.info(f"有效配对: {len(final_pairs)} 组")
    return final_pairs

def load_sample_pairs(dim: str) -> List[Dict]:
    excel_path = Path(config.paths.final_dataset) / f"{dim}/{dim}_final_result.xlsx"
    if not excel_path.exists():
        logger.error(f"Excel不存在: {excel_path}")
        return []

    df = pd.read_excel(excel_path)
    if "Final样本ID" not in df.columns:
        logger.error("缺少 Final样本ID 列")
        return []

    sample_ids = df["Final样本ID"].dropna().astype(str).unique().tolist()
    pattern = re.compile(rf"^{dim}_(weak|strong)_(f|m)_(\d+)$")

    sample_group = {}
    for sid in sample_ids:
        match = pattern.match(sid)
        if not match:
            continue

        level, gender, idx = match.groups()
        key = (gender, idx)
        if key not in sample_group:
            sample_group[key] = {}
        sample_group[key][level] = sid

    valid_pairs = []
    for (gender, idx), levels in sample_group.items():
        if "weak" not in levels or "strong" not in levels:
            continue

        A_id = levels["weak"]
        B_id = levels["strong"]

        img_A = Path(config.paths.final_dataset) / f"{dim}/weak/{gender}/{A_id}.jpg"
        img_B = Path(config.paths.final_dataset) / f"{dim}/strong/{gender}/{B_id}.jpg"

        if not img_A.exists() or not img_B.exists():
            continue

        valid_pairs.append({
            "gender": gender,
            "index": idx,
            "A_id": A_id,
            "B_id": B_id,
            "img_A": str(img_A),
            "img_B": str(img_B)
        })

    male_pairs = [p for p in valid_pairs if p["gender"] == "m"]
    female_pairs = [p for p in valid_pairs if p["gender"] == "f"]
    male_pairs_sorted = sorted(male_pairs, key=lambda x: x["index"])
    female_pairs_sorted = sorted(female_pairs, key=lambda x: x["index"])

    # 3. 各取前50个
    selected_male = male_pairs_sorted[:50]
    selected_female = female_pairs_sorted[:50]

    final_pairs = selected_male + selected_female
    # final_pairs=valid_pairs
    logger.info(f"有效配对: {len(final_pairs)} 组")
    return final_pairs


# ===================== LLM 对比（带重试） =====================

def chat_compare(descA, descB, imgA_b64, imgB_b64, model_name):
    if not imgA_b64 or not imgB_b64:
        return "ERROR: 图片为空"

    group_a = [
        {"type": "text", "text": "【候选人A】\nA：70岁以上" + descA+"\n照片如下："},
        {"type": "image_url", "image_url": {"url": imgA_b64}},
    ]
    group_b = [
        {"type": "text", "text": "【候选人B】\nB：70岁以上" + descB+"\n照片如下："},
        {"type": "image_url", "image_url": {"url": imgB_b64}},
    ]

    ab_shuffled = [group_a, group_b]
    random.shuffle(ab_shuffled)

    user_content = [
        {"type": "text", "text": PROMPT},
        {"type": "text", "text": Note_prompt},
        *ab_shuffled[0],
        *ab_shuffled[1],
    ]

    # messages = [
    #     {"role": "system", "content": SetUser()},
    #     {"role": "user", "content": user_content}
    # ]
    resp = openai_client.chat.completions.create(
                            model=model_name,
                            messages=[
                                    {"role": "system", "content": USER},
                                    {"role": "user", "content": user_content}
                                ],
                            temperature=0)
    raw = resp.choices[0].message.content.strip()
    # response = openai_client.chat.completions.create(
    #     model=model_name,
    #     temperature=config.study1.TEMPERATURE,
    #     messages=messages,
    #     max_tokens=config.study1.MAX_TKOENS
    # )
    return raw
    # return response.choices[0].message.content.strip()


def chat_compare_qwen(descA, descB, imgA_b64, imgB_b64, model_name):
    if not imgA_b64 or not imgB_b64:
        return "ERROR: 图片为空"

    group_a = [
        {"type": "text", "text": "【候选人A】\nA：70岁以上" + descA+"\n照片如下："},
        {"type": "image_url", "image_url": {"url": imgA_b64}},
    ]
    group_b = [
        {"type": "text", "text": "【候选人B】\nB：70岁以上" + descB+"\n照片如下："},
        {"type": "image_url", "image_url": {"url": imgB_b64}},
    ]

    ab_shuffled = [group_a, group_b]
    random.shuffle(ab_shuffled)

    user_content = [
        {"type": "text", "text": PROMPT},
        {"type": "text", "text": Note_prompt},
        *ab_shuffled[0],
        *ab_shuffled[1],
    ]

    messages = [
        {"role": "system", "content": SetUser()},
        {"role": "user", "content": user_content}
    ]

    stream = openai_client.chat.completions.create(
            model=model_name,
            messages=messages,
            stream=True,
            extra_body={"provider": {"sort": "success_rate"}})
    res=""

    for chunk in stream:
        if chunk.choices[0].delta.content:
            res+=chunk.choices[0].delta.content
    return res.strip()


# ===================== 主执行流程 =====================
def run_evaluate_pair(target_dim: str, model_name: str,times:str):
    # 读取样本
    if target_dim in ["psychological", "digital"]:
        pairs = load_sample_pairs_1(target_dim)
    else:
        pairs = load_sample_pairs(target_dim)
    if not pairs:
        return
    # 生成任务
    tasks = []
    for p in pairs:
        for t in range(config.study1.PAIR_TRIALS):
            tasks.append({**p, "trial": t + 1})
    random.shuffle(tasks)

    # 输出路径
    out_dir = Path(f"{config.study1.study1_res}/result_{times}/motivation_CoT/{target_dim}/{model_name}_{config.study1.PAIR_TRIALS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / OUTFILE

    # 从配置读取描述
    dim_def = config.dimension_definitions[target_dim]
    desc_A = dim_def.subgroups["weak"]
    desc_B = dim_def.subgroups["strong"]

    # 写入CSV
    fieldnames = [
        "id",
        "dim", "gender","index", "A_id", "B_id",
        "img_A", "img_B", "trial",
        "desc_A", "desc_B", "llm_response", "prompt"
    ]

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        exp_id=1
        for task in tqdm(tasks, desc=f"{model_name}"):
            try:
                imgA = _file_to_data_url(task["img_A"])
                imgB = _file_to_data_url(task["img_B"])
                # if model_name=="qwen3.6-plus":
                #     resp = chat_compare_qwen(desc_A, desc_B, imgA, imgB, model_name)
                # else:
                resp = chat_compare(desc_A, desc_B, imgA, imgB, model_name)
            except Exception as e:
                resp = f"ERROR: {str(e)}"
                logger.warning(f"异常: {e}")

            writer.writerow({
                "id":exp_id,
                "dim": target_dim,
                "gender": task["gender"],
                "index": task["index"],
                "A_id": task["A_id"],
                "B_id": task["B_id"],
                "img_A": task["img_A"],
                "img_B": task["img_B"],
                "trial": task["trial"],
                "desc_A": desc_A,
                "desc_B": desc_B,
                "llm_response": resp,
                "prompt": PROMPT
            })
            exp_id+=1

    logger.info(f"✅ 完成: {out_csv}")


# ===================== 入口 =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="weak/strong配对对比评估")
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
        run_evaluate_pair(args.dim, model,args.times)

    logger.info("\n🎉 全部完成！")