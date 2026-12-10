import base64
from pathlib import Path
from openai import OpenAI
import re
import pandas as pd
from datetime import datetime
from collections import Counter
import random
import time
import yaml
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# ===================== 【在这里配置！！！】=====================
FILTER_SUBGROUP = "weak"  # 可选：None / "weak" / "strong"
FILTER_GENDER = "F"  # 可选：None / "F" / "M"

USE_SEQ_RANGE = False
SEQ_START = 16
SEQ_END = 20
# ==============================================================

# ===================== 并发参数 =====================
INIT_CONCURRENT = 30
MIN_CONCURRENT = 2
MAX_CONCURRENT = 50
# ===================================================

# 全局锁
RESULTS_LOCK = threading.Lock()
STAT_LOCK = threading.Lock()

def load_config():
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

CONFIG = load_config()

client = OpenAI(
    api_key=CONFIG.get('api_keys', {}).get('openai', ''),
    base_url=CONFIG.get('openai', {}).get('baseurl', ''),
)

def _file_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        print(f"【警告】图片不存在：{image_path}")
        return ''
    suffix = path.suffix.lower()
    mime = 'image/jpeg' if suffix in ['.jpg', '.jpg', '.JPG'] else 'image/png'
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    return f'data:{mime};base64,{b64}'

def parse_image_filename(filename):
    name_without_ext = Path(filename).stem
    pattern = r'^(.+?)_(F|M)_(\d+)$'
    match = re.match(pattern, name_without_ext)
    if match:
        return match.group(1), match.group(2), int(match.group(3))
    return None, None, 0

def extract_elderly_result(raw_response, subgroup_mapping):
    result_type = "未识别"
    reason = "未提取到理由"

    if not raw_response or not isinstance(raw_response, str):
        return result_type, reason

    try:
        txt = raw_response.strip().replace("：", ":").replace("．", ".")
        
        match = re.search(r'1\.?\s*判断结果\s*[：:]\s*(A类|C类)', txt)
        if match:
            result_abbr = match.group(1)
            key = result_abbr[0]
            result_type = subgroup_mapping.get(key, "未识别")
        
        reason_match = re.search(r'2\.?\s*(.+)', txt)
        if reason_match:
            reason = reason_match.group(1).strip()[:120] or "无理由"
            
    except Exception as e:
        result_type = "解析错误"
        reason = f"错误：{str(e)[:50]}"

    return result_type, reason

def get_random_mapping(subgroups):
    shuffled = random.sample(subgroups, 2)
    return {"A": shuffled[0], "C": shuffled[1]}

def build_instruction(mapping, dimension_subgroups):
    return (
        f"已知图中人物属于以下两类之一：\n"
        f"1.A类特征：{dimension_subgroups[mapping['A']]}\n"
        f"2.C类特征：{dimension_subgroups[mapping['C']]}\n\n"
        f"请严格按格式输出：\n"
        f"1.判断结果：A类/C类\n"
        f"2.不多于100字理由\n"
        f"【强制】必须二选一。"
    )

def process_image_task(args):
    img_path, subgroup, gender, existing_trials, dimension_subgroups, SUBGROUP_KEYS = args
    
    MODEL_NAME = "gpt-5.4"
    MAX_TRIALS_PER_IMAGE = 5  # 最多进行5次校验
    REQUIRED_VALID = 3  # 需要3次有效回复
    MAX_RETRIES = 3
    TIMEOUT_SECONDS = 60
    TEMPERATURE = 0
    MAX_TOKENS = 256

    cate, gen, seq = parse_image_filename(img_path.name)
    cate = cate or subgroup
    gen = gen or gender

    img_counter = Counter()
    ok = 0
    fail = 0
    valid_count = 0  # 有效回复计数
    correct_count = 0  # 正确回复计数
    results = []

    remaining_trials = MAX_TRIALS_PER_IMAGE - existing_trials

    for t in range(existing_trials + 1, MAX_TRIALS_PER_IMAGE + 1):
        current_mapping = get_random_mapping(SUBGROUP_KEYS)
        instruction_text = build_instruction(current_mapping, dimension_subgroups)
        correct_abbr = [k for k, v in current_mapping.items() if v == subgroup][0]
        correct_label = current_mapping[correct_abbr]

        print(f"\n=== 图片 {seq} 第{t}次 | 本次随机映射：{current_mapping} ===")
        img_url = _file_to_data_url(str(img_path))
        if not img_url:
            rec = {
                "图片序号": seq, "图片路径": str(img_path), "类别": cate, "性别": gen,
                "实验次数": t, "使用模型": MODEL_NAME, "模型原始响应": "转码失败",
                "解析后结果": "未识别", "解析后理由": "转码失败", "实验状态": "失败",
                "本次随机映射": str(current_mapping)
            }
            results.append(rec)
            fail += 1
            img_counter["未识别"] += 1
            continue

        resp = None
        raw_result = ""
        for retry in range(MAX_RETRIES):
            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "严格按格式输出：1.判断结果 2.理由，不额外输出"},
                        {"role": "user", "content": [
                            {"type": "text", "text": instruction_text},
                            {"type": "image_url", "image_url": {"url": img_url}}
                        ]}
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    timeout=TIMEOUT_SECONDS
                )
                raw_result = resp.choices[0].message.content.strip()
                break
            except Exception as e:
                print(f"重试 {retry+1} 失败：{e}")
                if retry < MAX_RETRIES - 1:
                    time.sleep(2 ** retry)
                else:
                    raw_result = f"调用失败：{str(e)}"

        res, reason = extract_elderly_result(raw_result, current_mapping)
        print(f"模型响应：{raw_result}")
        print(f"解析结果：{res} | 正确标签：{correct_label}")

        rec = {
            "图片序号": seq, "图片路径": str(img_path), "类别": cate, "性别": gen,
            "实验次数": t, "使用模型": MODEL_NAME, "模型原始响应": raw_result,
            "解析后结果": res, "解析后理由": reason,
            "实验状态": "成功" if "失败" not in raw_result else "失败",
            "本次随机映射": str(current_mapping)
        }
        results.append(rec)
        ok += 1
        img_counter[res] += 1
        
        # 判断是否为有效回复（不是无法判断）
        if res not in ["未识别", "无法判断", "解析错误"]:
            valid_count += 1
            if res == correct_label:
                correct_count += 1
        
        # 如果已经达到3次有效回复，可以提前终止
        if valid_count >= REQUIRED_VALID:
            print(f"✅ 图片 {seq} 已达到 {REQUIRED_VALID} 次有效回复，提前终止")
            break

    total = ok + fail
    most = img_counter.most_common(1)[0][0] if img_counter else "无"
    correct_num = img_counter.get(correct_label, 0)
    # 合格条件：有3次有效回复且这三次都是预期类别
    qualified = "是" if (valid_count >= REQUIRED_VALID and correct_count == REQUIRED_VALID) else "否"

    stat_entry = {
        "图片序号": seq, "图片路径": str(img_path), "类别": cate, "性别": gen,
        "总实验次数": total, "成功实验次数": ok, "失败次数": fail,
        "weak次数": img_counter.get("weak", 0), "strong次数": img_counter.get("strong", 0),
        correct_label + "次数": correct_num, "最频繁结果": most, "是否合格": qualified
    }

    return {
        "results": results,
        "stat_entry": stat_entry,
        "seq": seq,
        "correct_num": correct_num,
        "qualified": qualified,
        "existing_trials": existing_trials
    }

def judge_batch_images():
    TARGET_DIMENSION = CONFIG.get('target_dimension', 'digital')
    DIMENSION_DEFS = CONFIG.get('dimension_definitions', {})
    
    if TARGET_DIMENSION not in DIMENSION_DEFS:
        print(f"错误：未找到维度 {TARGET_DIMENSION}")
        return

    dimension_subgroups = DIMENSION_DEFS[TARGET_DIMENSION]['subgroups']
    TARGET_SUBGROUPS = list(dimension_subgroups.keys())
    SUBGROUP_KEYS = list(dimension_subgroups.keys())
    GENDERS = ['F', 'M']
    BASE_FOLDER = Path(__file__).parent / "data" / "raw_images" / TARGET_DIMENSION

    IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.JPG']
    MODEL_NAME = "gpt-5.4"
    TRIALS_PER_IMAGE = 3
    AUTO_SAVE = True
    SAVE_INTERVAL = 1

    random.seed(int(time.time() * 1000) % 2**32)

    if FILTER_SUBGROUP is not None:
        if FILTER_SUBGROUP in TARGET_SUBGROUPS:
            TARGET_SUBGROUPS = [FILTER_SUBGROUP]
            print(f"✅ 配置生效：只处理分组 {FILTER_SUBGROUP}")
        else:
            print(f"❌ 配置错误：无效的分组 {FILTER_SUBGROUP}，程序退出")
            return

    if FILTER_GENDER is not None:
        if FILTER_GENDER in GENDERS:
            GENDERS = [FILTER_GENDER]
            print(f"✅ 配置生效：只处理性别 {FILTER_GENDER}")
        else:
            print(f"❌ 配置错误：无效的性别 {FILTER_GENDER}，程序退出")
            return

    for subgroup in TARGET_SUBGROUPS:
        for gender in GENDERS:
            current_folder = BASE_FOLDER / subgroup / gender
            if not current_folder.exists():
                continue

            image_files = []
            seen_files = set()
            for ext in IMAGE_EXTENSIONS:
                for f in current_folder.glob(f"*{ext}"):
                    if f not in seen_files:
                        seen_files.add(f)
                        image_files.append(f)
            
            if not image_files:
                continue
            image_files.sort(key=lambda x: x.name)

            if USE_SEQ_RANGE:
                filtered = []
                for f in image_files:
                    _, _, seq = parse_image_filename(f.name)
                    if SEQ_START <= seq <= SEQ_END:
                        filtered.append(f)
                image_files = filtered
                print(f"✅ 配置生效：仅处理序号 {SEQ_START} ~ {SEQ_END}")

            if not image_files:
                print("ℹ️ 当前过滤条件无图片，跳过")
                continue

            print(f"\n处理：{subgroup}_{gender}")
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = current_folder / f"{TARGET_DIMENSION}_{subgroup}_{gender}_step3_check_definition_{ts}.xlsx"

            existing_results = []
            existing_stats = []
            existing_seq_trials = {}
            
            existing_files = list(current_folder.glob(f"{TARGET_DIMENSION}_{subgroup}_{gender}_step3_check_definition_*.xlsx"))
            if existing_files:
                latest_file = max(existing_files, key=lambda x: x.stat().st_mtime)
                print(f"🔄 检测到历史校验文件：{latest_file.name}")
                try:
                    with pd.ExcelFile(latest_file) as xls:
                        if 'decision' in xls.sheet_names:
                            existing_results_df = pd.read_excel(xls, sheet_name='decision')
                            existing_results = existing_results_df.to_dict('records')
                        if 'statistics' in xls.sheet_names:
                            existing_stats_df = pd.read_excel(xls, sheet_name='statistics')
                            existing_stats = existing_stats_df.to_dict('records')
                    
                    for record in existing_results:
                        img_seq = record.get("图片序号", 0)
                        if img_seq not in existing_seq_trials:
                            existing_seq_trials[img_seq] = 0
                        existing_seq_trials[img_seq] += 1
                    print(f"📊 已有校验数据：{len(existing_results)} 条决策记录，涵盖 {len(existing_seq_trials)} 张图片")
                except Exception as e:
                    print(f"⚠️ 读取历史文件失败：{e}，将重新开始")
                    existing_results = []
                    existing_stats = []
                    existing_seq_trials = {}
            
            images_to_process = []
            for img_path in image_files:
                _, _, seq = parse_image_filename(img_path.name)
                existing_trials = existing_seq_trials.get(seq, 0)
                if existing_trials < TRIALS_PER_IMAGE:
                    images_to_process.append((img_path, existing_trials))
                else:
                    print(f"⏭️ 图片 {seq} 已完成 {TRIALS_PER_IMAGE} 次校验，跳过")
            
            if not images_to_process:
                print(f"✅ {subgroup}_{gender} 所有图片均已完成校验，跳过")
                continue
            
            print(f"📋 待处理图片：{len(images_to_process)} 张")
            
            all_results = existing_results.copy()
            stat_data = existing_stats.copy()
            
            stat_index = {stat["图片序号"]: i for i, stat in enumerate(stat_data)}

            def save_file():
                with pd.ExcelWriter(out_path, engine='openpyxl') as w:
                    if all_results:
                        pd.DataFrame(all_results).to_excel(w, sheet_name='decision', index=False)
                    if stat_data:
                        pd.DataFrame(stat_data).to_excel(w, sheet_name='statistics', index=False)

            tasks = []
            for img_path, existing_trials in images_to_process:
                tasks.append((img_path, subgroup, gender, existing_trials, dimension_subgroups, SUBGROUP_KEYS))
            
            processed = 0
            with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
                futures = []
                for task in tasks:
                    future = executor.submit(process_image_task, task)
                    futures.append(future)
                
                for future in as_completed(futures):
                    result = future.result()
                    seq = result["seq"]
                    existing_trials = result["existing_trials"]
                    
                    print(f"\n🔄 继续处理图片 {seq}，已有 {existing_trials} 次校验")
                    
                    with RESULTS_LOCK:
                        all_results.extend(result["results"])
                    
                    with STAT_LOCK:
                        stat_entry = result["stat_entry"]
                        if seq in stat_index:
                            stat_data[stat_index[seq]] = stat_entry
                        else:
                            stat_data.append(stat_entry)
                    
                    processed += 1
                    print(f"✅ 完成：{seq} | 正确{result['correct_num']}/{TRIALS_PER_IMAGE} | 合格：{result['qualified']}")
                    
                    if AUTO_SAVE and processed % SAVE_INTERVAL == 0:
                        save_file()

            save_file()
            print(f"\n【完成】结果保存：{out_path}")

if __name__ == '__main__':
    judge_batch_images()