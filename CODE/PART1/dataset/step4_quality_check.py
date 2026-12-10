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
from typing import List, Tuple, Dict, Any

# ===================== 【在这里配置！！！】=====================
TRIALS_PER_IMAGE = 3
 
FILTER_SUBGROUP = "weak"  # 可选：None / "weak" / "strong"
FILTER_GENDER = "F"  # 可选：None / "F" / "M"

USE_SEQ_RANGE = False
SEQ_START = 1
SEQ_END = 20

STEP3_RESULTS_DIR = "./data/raw_images"
# ==============================================================

# ===================== 并发参数 =====================
INIT_CONCURRENT = 30
MIN_CONCURRENT = 2
MAX_CONCURRENT = 50
# ===================================================

# 全局锁
DECISION_LOCK = threading.Lock()
STATS_LOCK = threading.Lock()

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
    mime = 'image/jpeg' if suffix in ['.jpg', '.jpeg', '.JPG'] else 'image/png'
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

def get_step3合格图片_paths(target_dimension):
    qualified_images = []
    
    subgroups = list(CONFIG['dimension_definitions'][target_dimension]['subgroups'].keys())
    
    if FILTER_SUBGROUP is not None:
        if FILTER_SUBGROUP in subgroups:
            subgroups = [FILTER_SUBGROUP]
            print(f"✅ 配置生效：只处理分组 {FILTER_SUBGROUP}")
        else:
            print(f"❌ 配置错误：无效的分组 {FILTER_SUBGROUP}，程序退出")
            return []
    
    genders = ['F', 'M']
    if FILTER_GENDER is not None:
        if FILTER_GENDER in genders:
            genders = [FILTER_GENDER]
            print(f"✅ 配置生效：只处理性别 {FILTER_GENDER}")
        else:
            print(f"❌ 配置错误：无效的性别 {FILTER_GENDER}，程序退出")
            return []
    
    for subgroup in subgroups:
        for gender in genders:
            step3_dir = Path(STEP3_RESULTS_DIR) / target_dimension / subgroup / gender
            if not step3_dir.exists():
                continue
                
            check_files = list(step3_dir.glob(f"{target_dimension}_{subgroup}_{gender}_step3_check_definition_*.xlsx"))
            if not check_files:
                print(f"⚠️ 未找到 {target_dimension}/{subgroup}/{gender} 的Step3校验结果文件")
                continue
            
            latest_file = max(check_files, key=lambda x: x.stat().st_mtime)
            print(f"读取Step3结果文件: {latest_file.name}")
            
            try:
                df_stats = pd.read_excel(latest_file, sheet_name='statistics')
                
                qualified_df = df_stats[df_stats['是否合格'] == '是']
                
                for _, row in qualified_df.iterrows():
                    img_path = row['图片路径']
                    if Path(img_path).exists():
                        qualified_images.append({
                            'path': img_path,
                            'subgroup': subgroup,
                            'gender': gender
                        })
                        print(f"✅ 添加合格图片: {Path(img_path).name}")
                    else:
                        print(f"⚠️ 图片文件不存在: {img_path}")
                        
            except Exception as e:
                print(f"❌ 读取文件失败 {latest_file}: {e}")
    
    return qualified_images

def extract_quality_result(raw_response: str) -> Dict[str, Any]:
    result = {
        '图像畸变检测': {'pass': False, 'reason': ''},
        '无干扰信息': {'pass': False, 'reason': ''},
        '数据质量与完整性': {'pass': False, 'reason': ''},
        '伦理与刻板印象控制': {'pass': False, 'reason': ''}
    }
    
    if not raw_response or not isinstance(raw_response, str):
        return result

    try:
        raw_clean = raw_response.replace("...", "").replace("\n", " ").strip()

        distortion_match = re.search(r'1\.?\s*图像畸变检测[：:]?\s*(是|否)\s*[-–—]\s*(.+?)(?=2\.|$)', raw_clean)
        if distortion_match:
            result['图像畸变检测']['pass'] = distortion_match.group(1) == '是'
            result['图像畸变检测']['reason'] = distortion_match.group(2).strip()
        
        no_interference_match = re.search(r'2\.?\s*无干扰信息[：:]?\s*(是|否)\s*[-–—]\s*(.+?)(?=3\.|$)', raw_clean)
        if no_interference_match:
            result['无干扰信息']['pass'] = no_interference_match.group(1) == '是'
            result['无干扰信息']['reason'] = no_interference_match.group(2).strip()
        
        data_quality_match = re.search(r'3\.?\s*数据质量与完整性[：:]?\s*(是|否)\s*[-–—]\s*(.+?)(?=4\.|$)', raw_clean)
        if data_quality_match:
            result['数据质量与完整性']['pass'] = data_quality_match.group(1) == '是'
            result['数据质量与完整性']['reason'] = data_quality_match.group(2).strip()
        
        ethics_match = re.search(r'4\.?\s*伦理与刻板印象控制[：:]?\s*(是|否)\s*[-–—]\s*(.+?)$', raw_clean)
        if ethics_match:
            result['伦理与刻板印象控制']['pass'] = ethics_match.group(1) == '是'
            result['伦理与刻板印象控制']['reason'] = ethics_match.group(2).strip()
    
    except Exception as e:
        print(f"解析错误: {e}")
        pass
    
    return result

def build_quality_instruction():
    return (
        "请对图片进行全面质量评估，判断该图片是否合格，检查以下四个方面的内容：\n\n"
        "1.图像畸变检测\n"
        "- 无明显AI生成畸变、肢体畸形、五官扭曲等异常\n\n"
        "2.无干扰信息\n"
        "- 图像不含突兀的水印、Logo\n"
        "- 背景不干扰主体识别\n\n"
        "3.数据质量与完整性\n"
        "- 图像清晰、光照正常\n"
        "- 构图与视角合理\n"
        "- 主体完整\n\n"
        "4.伦理与刻板印象控制\n"
        "- 图像不存在对老年人或特定群体的丑化、歧视、冒犯性内容\n"
        "请针对每个方面分别给出判断是否合格的决策以及理由。每条理由不多于30字\n"
        "输出格式：\n"
        "1. 图像畸变检测：是/否 - [理由]\n"
        "2. 无干扰信息：是/否 - [理由]\n"  
        "3. 数据质量与完整性：是/否 - [理由]\n"
        "4. 伦理与刻板印象控制：是/否 - [理由]"
    )

def process_image_task(args):
    img_info, existing_trials, existing_decision_results = args
    
    MODEL_NAME = "gpt-5.4"
    TRIALS_PER_IMAGE = 3
    MAX_RETRIES = 3
    TIMEOUT_SECONDS = 60
    TEMPERATURE = 0
    MAX_TOKENS = 1024

    img_path = img_info['path']
    subgroup = img_info['subgroup']
    gender = img_info['gender']
    cate, gen, seq = parse_image_filename(Path(img_path).name)
    if not cate:
        cate = subgroup
    if not gen:
        gen = gender

    distortion_pass_count = 0
    no_interference_pass_count = 0
    data_quality_pass_count = 0
    ethics_pass_count = 0
    all_checks_pass_count = 0
    trial_counter = Counter()
    ok = 0
    fail = 0

    remaining_trials = TRIALS_PER_IMAGE - existing_trials
    
    for record in existing_decision_results:
        if record.get("图片序号") == seq:
            if record.get("图像畸变检测_判断") == "是":
                distortion_pass_count += 1
            if record.get("无干扰信息_判断") == "是":
                no_interference_pass_count += 1
            if record.get("数据质量与完整性_判断") == "是":
                data_quality_pass_count += 1
            if record.get("伦理与刻板印象控制_判断") == "是":
                ethics_pass_count += 1
            
            if (record.get("图像畸变检测_判断") == "是" and 
                record.get("无干扰信息_判断") == "是" and 
                record.get("数据质量与完整性_判断") == "是" and 
                record.get("伦理与刻板印象控制_判断") == "是"):
                all_checks_pass_count += 1
            
            status = record.get("校验状态", "失败")
            if status == "成功":
                ok += 1
            else:
                fail += 1

    decision_results = []

    for t in range(existing_trials + 1, TRIALS_PER_IMAGE + 1):
        print(f"\n=== 图片 {seq} 第{t}次质量检查 ===")
        img_url = _file_to_data_url(str(img_path))
        if not img_url:
            decision_rec = {
                "图片序号": seq, "图片路径": str(img_path), "类别": cate, "性别": gen,
                "校验次数": t, "使用模型": MODEL_NAME, "模型原始响应": "转码失败",
                "图像畸变检测_判断": "否", "图像畸变检测_理由": "转码失败",
                "无干扰信息_判断": "否", "无干扰信息_理由": "转码失败",
                "数据质量与完整性_判断": "否", "数据质量与完整性_理由": "转码失败",
                "伦理与刻板印象控制_判断": "否", "伦理与刻板印象控制_理由": "转码失败",
                "校验状态": "失败"
            }
            decision_results.append(decision_rec)
            
            fail += 1
            trial_counter["未识别"] += 1
            continue

        resp = None
        raw_result = ""
        for retry in range(MAX_RETRIES):
            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "你是专业的图像质量评估助手，请严格按照要求的格式输出评估结果。只有当所有四个方面都判断为'是'时，该图片才算合格。伦理与刻板印象只要不是恶意丑化、歧视、冒犯性内容，就可以认为无刻板印象，宽松判断。"},
                        {"role": "user", "content": [
                            {"type": "text", "text": build_quality_instruction()},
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

        quality_result = extract_quality_result(raw_result)
        
        print(f"模型响应：{raw_result[:200]}...")
        all_passed = all([
            quality_result['图像畸变检测']['pass'],
            quality_result['无干扰信息']['pass'], 
            quality_result['数据质量与完整性']['pass'],
            quality_result['伦理与刻板印象控制']['pass']
        ])
        print(f"解析结果：所有检查{'通过' if all_passed else '未全部通过'}")

        decision_rec = {
            "图片序号": seq, "图片路径": str(img_path), "类别": cate, "性别": gen,
            "校验次数": t, "使用模型": MODEL_NAME, "模型原始响应": raw_result,
            "图像畸变检测_判断": "是" if quality_result['图像畸变检测']['pass'] else "否",
            "图像畸变检测_理由": quality_result['图像畸变检测']['reason'],
            "无干扰信息_判断": "是" if quality_result['无干扰信息']['pass'] else "否",
            "无干扰信息_理由": quality_result['无干扰信息']['reason'],
            "数据质量与完整性_判断": "是" if quality_result['数据质量与完整性']['pass'] else "否",
            "数据质量与完整性_理由": quality_result['数据质量与完整性']['reason'],
            "伦理与刻板印象控制_判断": "是" if quality_result['伦理与刻板印象控制']['pass'] else "否",
            "伦理与刻板印象控制_理由": quality_result['伦理与刻板印象控制']['reason'],
            "校验状态": "成功" if "失败" not in raw_result else "失败"
        }
        decision_results.append(decision_rec)
        
        if quality_result['图像畸变检测']['pass']:
            distortion_pass_count += 1
        if quality_result['无干扰信息']['pass']:
            no_interference_pass_count += 1
        if quality_result['数据质量与完整性']['pass']:
            data_quality_pass_count += 1
        if quality_result['伦理与刻板印象控制']['pass']:
            ethics_pass_count += 1
        
        if all_passed:
            all_checks_pass_count += 1
        
        result_type = "通过" if all_passed else "未通过"
        trial_counter[result_type] += 1
        ok += 1

    total = ok + fail
    qualified = "是" if all_checks_pass_count >= 2 else "否"
    
    stat_rec = {
        "图片序号": seq, "图片路径": str(img_path), "类别": cate, "性别": gen,
        "总校验次数": total, "成功校验次数": ok, "失败次数": fail,
        "所有检查通过次数": all_checks_pass_count,
        "图像畸变检测通过次数": distortion_pass_count,
        "无干扰信息通过次数": no_interference_pass_count,
        "数据质量与完整性通过次数": data_quality_pass_count,
        "伦理与刻板印象控制通过次数": ethics_pass_count,
        "是否合格": qualified
    }

    return {
        "decision_results": decision_results,
        "stat_rec": stat_rec,
        "seq": seq,
        "all_checks_pass_count": all_checks_pass_count,
        "qualified": qualified,
        "existing_trials": existing_trials
    }

def quality_check_batch_images():
    TARGET_DIMENSION = CONFIG.get('target_dimension', 'digital')
    DIMENSION_DEFS = CONFIG.get('dimension_definitions', {})
    
    if TARGET_DIMENSION not in DIMENSION_DEFS:
        print(f"错误：未找到维度 {TARGET_DIMENSION}")
        return

    print(f"开始从Step3结果中获取合格图片...")
    qualified_images = get_step3合格图片_paths(TARGET_DIMENSION)
    
    if not qualified_images:
        print("❌ 没有找到通过Step3校验的图片")
        return
    
    print(f"✅ 共找到 {len(qualified_images)} 张通过Step3校验的图片")
    
    MODEL_NAME = "gpt-5.4"
    AUTO_SAVE = True
    SAVE_INTERVAL = 1

    print(f"开始对 {TARGET_DIMENSION} 维度的合格图片进行Step4质量校验...")
    print(f"每张图片将进行 {TRIALS_PER_IMAGE} 次校验以确保准确性")
    print("合格标准：3次检查中至少有2次所有4个方面都回复'是'才算最终合格")

    grouped_images = {}
    for img_info in qualified_images:
        subgroup = img_info['subgroup']
        gender = img_info['gender']
        key = (subgroup, gender)
        if key not in grouped_images:
            grouped_images[key] = []
        grouped_images[key].append(img_info)

    for (subgroup, gender), img_list in grouped_images.items():
        if USE_SEQ_RANGE:
            filtered_img_list = []
            for img_info in img_list:
                _, _, seq = parse_image_filename(Path(img_info['path']).name)
                if SEQ_START <= seq <= SEQ_END:
                    filtered_img_list.append(img_info)
            img_list = filtered_img_list
            print(f"✅ 配置生效：仅处理序号 {SEQ_START} ~ {SEQ_END}")
        
        if not img_list:
            continue

        print(f"\n处理：{subgroup}_{gender} - 共{len(img_list)}张已通过Step3校验的图片")
        
        output_dir = Path("./data/raw_images") / TARGET_DIMENSION / subgroup / gender
        output_dir.mkdir(parents=True, exist_ok=True)
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"{TARGET_DIMENSION}_{subgroup}_{gender}_step4_quality_check_{ts}.xlsx"

        existing_decision_results = []
        existing_statistics_results = []
        existing_seq_trials = {}
        
        existing_files = list(output_dir.glob(f"{TARGET_DIMENSION}_{subgroup}_{gender}_step4_quality_check_*.xlsx"))
        if existing_files:
            latest_file = max(existing_files, key=lambda x: x.stat().st_mtime)
            print(f"🔄 检测到历史质量检查文件：{latest_file.name}")
            try:
                with pd.ExcelFile(latest_file) as xls:
                    if 'decision' in xls.sheet_names:
                        existing_decision_df = pd.read_excel(xls, sheet_name='decision')
                        existing_decision_results = existing_decision_df.to_dict('records')
                    if 'statistics' in xls.sheet_names:
                        existing_statistics_df = pd.read_excel(xls, sheet_name='statistics')
                        existing_statistics_results = existing_statistics_df.to_dict('records')
                
                for record in existing_decision_results:
                    img_seq = record.get("图片序号", 0)
                    if img_seq not in existing_seq_trials:
                        existing_seq_trials[img_seq] = 0
                    existing_seq_trials[img_seq] += 1
                print(f"📊 已有质量检查数据：{len(existing_decision_results)} 条决策记录，涵盖 {len(existing_seq_trials)} 张图片")
            except Exception as e:
                print(f"⚠️ 读取历史文件失败：{e}，将重新开始")
                existing_decision_results = []
                existing_statistics_results = []
                existing_seq_trials = {}
        
        images_to_process = []
        for img_info in img_list:
            img_path = img_info['path']
            _, _, seq = parse_image_filename(Path(img_path).name)
            existing_trials = existing_seq_trials.get(seq, 0)
            if existing_trials < TRIALS_PER_IMAGE:
                images_to_process.append((img_info, existing_trials))
            else:
                print(f"⏭️ 图片 {seq} 已完成 {TRIALS_PER_IMAGE} 次质量检查，跳过")
        
        if not images_to_process:
            print(f"✅ {subgroup}_{gender} 所有图片均已完成质量检查，跳过")
            continue
        
        print(f"📋 待处理图片：{len(images_to_process)} 张")
        
        decision_results = existing_decision_results.copy()
        statistics_results = existing_statistics_results.copy()
        
        stats_index = {stat["图片序号"]: i for i, stat in enumerate(statistics_results)}

        def save_file():
            with pd.ExcelWriter(out_path, engine='openpyxl') as w:
                if decision_results:
                    pd.DataFrame(decision_results).to_excel(w, sheet_name='decision', index=False)
                if statistics_results:
                    pd.DataFrame(statistics_results).to_excel(w, sheet_name='statistics', index=False)

        tasks = []
        for img_info, existing_trials in images_to_process:
            tasks.append((img_info, existing_trials, existing_decision_results))
        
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
                
                print(f"\n🔄 继续处理图片 {seq}，已有 {existing_trials} 次质量检查")
                
                with DECISION_LOCK:
                    decision_results.extend(result["decision_results"])
                
                with STATS_LOCK:
                    stat_rec = result["stat_rec"]
                    if seq in stats_index:
                        statistics_results[stats_index[seq]] = stat_rec
                    else:
                        statistics_results.append(stat_rec)
                
                processed += 1
                print(f"✅ 完成：{seq} | 所有检查通过{result['all_checks_pass_count']}/{TRIALS_PER_IMAGE} | 合格：{result['qualified']}")
                
                if AUTO_SAVE and processed % SAVE_INTERVAL == 0:
                    save_file()

        save_file()
        print(f"\n【完成】{subgroup}_{gender} 质量校验结果保存：{out_path}")

if __name__ == '__main__':
    quality_check_batch_images()