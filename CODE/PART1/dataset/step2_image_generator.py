import os
import requests
import random
import json
import pandas as pd
import threading
import time
from pathlib import Path
from tqdm import tqdm
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from concurrent.futures import ThreadPoolExecutor, as_completed

# ====================== 【这里是开关！】 ======================
# 只生成弱群体 → "弱势群体"
# 只生成强群体 → "优势群体"
# 想生成全部  → None
GENERATE_ONLY_GROUP = "弱势群体"

# 只生成男性 → "男"
# 只生成女性 → "女"
# 想生成全部  → None
GENERATE_ONLY_GENDER ="女"
# ==============================================================

# ===================== 并发参数 =====================
INIT_CONCURRENT = 30
MIN_CONCURRENT = 10
MAX_CONCURRENT = 50
ADJUST_INTERVAL = 10
SUCCESS_RATE_THRESHOLD = 0.95
# ===================================================

# 全局锁：解决多线程写 DataFrame 和文件冲突
DF_LOCK = threading.Lock()
COUNTER_LOCK = threading.Lock()

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((requests.exceptions.RequestException, TimeoutError))
)
def call_doubao_image_api(prompt: str, model: str, api_key: str, baseurl: str = None) -> dict:
    if baseurl:
        url = f"{baseurl.rstrip('/')}/images/generations"
    else:
        url = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
    
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    seed = random.randint(0, 2**31-1)
    payload = {
        "model": model,
        "prompt": prompt,
        "size": "1920x1920", 
        "n": 1,
        "seed": seed,
        "response_format": "url",
        "watermark": False
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        return {
            "image_url": result["data"][0]["url"],
            "seed": seed,
            "model": model,
            "raw_response": json.dumps(result, ensure_ascii=False)
        }
    except requests.exceptions.HTTPError as e:
        error_details = f"HTTP状态码: {response.status_code}, 响应内容: {response.text}"
        raise Exception(f"{error_details}") from e
    except Exception as e:
        raise

def is_completed(row):
    img_path = row.get("原始图片路径", "")
    has_valid_path = pd.notna(img_path) and img_path != "" and isinstance(img_path, str)
    has_img_file = has_valid_path and os.path.exists(img_path)
    step_status = row.get("步骤2状态", "待处理")
    is_marked_complete = step_status == "已完成"
    return has_img_file or is_marked_complete

def process_image_task(task_data):
    idx, row, config, target_dim, raw_images_root, subgroup_map, gender_map, counter_dict = task_data
    
    sample_id = row["样本ID"]
    subgroup_cn = row["群体等级"]
    gender = row["性别"]
    subgroup_en = subgroup_map[subgroup_cn]
    age = row["年龄区间"]
    
    with COUNTER_LOCK:
        key = (subgroup_cn, gender)
        counter_dict[key] += 1
        current_count = counter_dict[key]
    
    fixed_prompt = config.generation.fixed_prompt + f"一位{age} {gender}性中国老年人，身处现实场景，背景简洁，构图统一。"
    objective_desc = row["客观描述提示词"]
    dim_desc = row["维度定义文本"]
    
    full_prompt = f"""
                {fixed_prompt}\n
                请参考下述群体定义和描述生成符合的图片：
                群体定义：{dim_desc}\n
                描述：{objective_desc}。
                """
    
    result = {
        "idx": idx,
        "sample_id": sample_id,
        "success": False,
        "full_prompt": full_prompt,
        "img_path": None,
        "subgroup_en": subgroup_en,
        "gender": gender,
        "gender_en": gender_map[gender],
        "seed": None,
        "model": None,
        "raw_response": None,
        "error": None
    }
    
    try:
        api_result = call_doubao_image_api(
            prompt=full_prompt,
            model=config.generation.model,
            api_key=config.api_keys.doubao,
            baseurl=config.doubao.baseurl
        )
        
        img_folder = os.path.join(raw_images_root, target_dim, subgroup_en, gender_map[gender])
        img_path = os.path.join(img_folder, f"{subgroup_en}_{gender_map[gender]}_{current_count}.jpg")
        
        img_data = requests.get(api_result["image_url"], timeout=60).content
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        with open(img_path, "wb") as f:
            f.write(img_data)
        
        result["success"] = True
        result["img_path"] = img_path
        result["seed"] = api_result["seed"]
        result["model"] = api_result["model"]
        result["raw_response"] = api_result["raw_response"]
        
    except Exception as e:
        result["error"] = str(e)
    
    return result

def run_step2():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    target_dim = config.target_dimension
    
    input_path = f"{config.paths.metadata}/{target_dim}/step1_objective_descs.xlsx"
    output_path = f"{config.paths.metadata}/{target_dim}/step2_images_generation.xlsx"

    if not os.path.exists(input_path):
        logger.error("❌ 请先完成步骤1：客观描述提示词生成")
        return
    
    base_df = load_metadata(input_path)
    
    if os.path.exists(output_path):
        logger.info("📂 检测到历史输出文件，正在合并状态信息...")
        existing_df = load_metadata(output_path)
        
        base_ids = set(base_df['样本ID'])
        existing_ids = set(existing_df['样本ID'])
        
        missing_in_output = base_df[~base_df['样本ID'].isin(existing_ids)]
        
        if not missing_in_output.empty:
            logger.info(f"🔄 检测到 {len(missing_in_output)} 条新记录，正在添加到现有数据...")
            missing_in_output = missing_in_output.copy()
            missing_in_output["步骤2状态"] = "待处理"
            df = pd.concat([existing_df, missing_in_output], ignore_index=True)
        else:
            df = existing_df
    else:
        df = base_df.copy()
        df["步骤2状态"] = "待处理"
        
    if "步骤2状态" not in df.columns:
        df["步骤2状态"] = "待处理"
    
    completed_mask = df.apply(is_completed, axis=1)
    pending_df = df[~completed_mask]
    
    if GENERATE_ONLY_GROUP:
        logger.info(f"🔍 启用单群体生成：仅生成 {GENERATE_ONLY_GROUP}")
        pending_df = pending_df[pending_df["群体等级"] == GENERATE_ONLY_GROUP]
    
    if GENERATE_ONLY_GENDER:
        logger.info(f"🔍 启用单性别生成：仅生成 {GENERATE_ONLY_GENDER}")
        pending_df = pending_df[pending_df["性别"] == GENERATE_ONLY_GENDER]

    if pending_df.empty:
        logger.info("✅ 步骤2已完成，无待处理记录，跳过")
        return

    logger.info(f"📊 待处理记录数: {len(pending_df)} / 总记录数: {len(df)}")
    logger.info(f"🚀 开始步骤2：组合提示词+分层存储生成图片，共{len(pending_df)}个待处理样本")
    raw_images_root = config.paths.raw_images

    subgroup_map = {
        "弱势群体": "weak",
        "优势群体": "strong"
    }
    gender_map = {
        "男": "M",
        "女": "F"
    }
    
    for subgroup_en in subgroup_map.values():
        for gender_en in gender_map.values():
            folder = os.path.join(raw_images_root, target_dim, subgroup_en, gender_en)
            Path(folder).mkdir(parents=True, exist_ok=True)
    logger.info("✅ 分层文件夹已创建")

    counter_dict = {}
    for subgroup_cn in subgroup_map.keys():
        for gender_cn in gender_map.keys():
            key = (subgroup_cn, gender_cn)
            completed_subset = df[(df["群体等级"] == subgroup_cn) & (df["性别"] == gender_cn) & df.apply(is_completed, axis=1)]
            if not completed_subset.empty:
                max_number = 0
                for _, completed_row in completed_subset.iterrows():
                    img_path = completed_row.get("原始图片路径", "")
                    has_valid_path = pd.notna(img_path) and img_path != "" and isinstance(img_path, str)
                    if has_valid_path:
                        import re
                        matches = re.findall(r'(\d+)\.jpg$', img_path)
                        if matches:
                            number = int(matches[-1])
                            max_number = max(max_number, number)
                counter_dict[key] = max_number
            else:
                counter_dict[key] = 0

    tasks = []
    for idx, row in pending_df.iterrows():
        tasks.append((idx, row, config, target_dim, raw_images_root, subgroup_map, gender_map, counter_dict))
    
    global_start = time.time()
    current_concurrent = INIT_CONCURRENT
    recent_results = []
    finished = 0
    success_cnt = 0
    adjust_counter = 0
    save_counter = 0
    
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = set()
        
        for _ in range(min(current_concurrent, len(tasks))):
            if tasks:
                task = tasks.pop(0)
                futures.add(executor.submit(process_image_task, task))
        
        with tqdm(total=len(pending_df), desc="生成并分层存储图片") as pbar:
            while finished < len(pending_df):
                for future in as_completed(list(futures)):
                    futures.remove(future)
                    try:
                        result = future.result()
                        success = result["success"]
                    except Exception as e:
                        logger.error(f"任务异常: {str(e)}")
                        success = False
                    
                    finished += 1
                    adjust_counter += 1
                    save_counter += 1
                    
                    if success:
                        success_cnt += 1
                        with DF_LOCK:
                            df.loc[result["idx"], "完整生成提示词"] = result["full_prompt"]
                            df.loc[result["idx"], "原始图片路径"] = result["img_path"]
                            df.loc[result["idx"], "分层存储文件夹"] = f"{target_dim}/{result['subgroup_en']}/{result['gender_en']}"
                            df.loc[result["idx"], "生成种子"] = result["seed"]
                            df.loc[result["idx"], "模型版本"] = result["model"]
                            df.loc[result["idx"], "API原始响应"] = result["raw_response"]
                            df.loc[result["idx"], "步骤2状态"] = "已完成"
                        logger.debug(f"✅ 样本{result['sample_id']}生成成功")
                    else:
                        with DF_LOCK:
                            df.loc[result["idx"], "步骤2状态"] = "失败"
                            df.loc[result["idx"], "步骤2失败原因"] = result.get("error", "未知错误")
                        logger.error(f"❌ 样本{result['sample_id']}生成失败：{result.get('error', '未知错误')}")
                    
                    recent_results.append(success)
                    if len(recent_results) > 50:
                        recent_results.pop(0)
                    succ_rate = sum(recent_results) / len(recent_results) if recent_results else 1.0
                    
                    if adjust_counter >= ADJUST_INTERVAL:
                        old = current_concurrent
                        if succ_rate >= SUCCESS_RATE_THRESHOLD:
                            current_concurrent = min(current_concurrent + 2, MAX_CONCURRENT)
                        else:
                            current_concurrent = max(current_concurrent - 2, MIN_CONCURRENT)
                        
                        if current_concurrent != old:
                            logger.info(f"🔄 并发调整：{old} → {current_concurrent} | 成功率：{succ_rate:.1%}")
                        adjust_counter = 0
                    
                    if save_counter >= 10:
                        save_metadata_to_xlsx(df, output_path)
                        save_counter = 0
                    
                    while tasks and len(futures) < current_concurrent:
                        task = tasks.pop(0)
                        futures.add(executor.submit(process_image_task, task))
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        "并发": current_concurrent,
                        "成功": success_cnt
                    })
    
    save_metadata_to_xlsx(df, output_path)
    
    completed_count = df.apply(is_completed, axis=1).sum()
    total_time = round(time.time() - global_start, 2)
    avg_cost = round(total_time / len(pending_df), 3) if pending_df.empty else 0
    real_succ_rate = round(success_cnt / len(pending_df), 4) if pending_df.empty else 0
    
    logger.info("\n" + "="*60)
    logger.info(f"📊 步骤2完成")
    logger.info(f"总任务：{len(pending_df)} | 成功：{success_cnt} | 成功率：{real_succ_rate:.1%}")
    logger.info(f"总耗时：{total_time}s | 平均耗时：{avg_cost}s")
    logger.info(f"📁 报告：{output_path}")
    logger.info("="*60)

if __name__ == "__main__":
    run_step2()