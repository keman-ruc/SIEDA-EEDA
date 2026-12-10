import os
import json
import random
import pandas as pd
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx, generate_objective_description_with_llm

# ===================== 并发参数 =====================
INIT_CONCURRENT = 30
MIN_CONCURRENT = 10
MAX_CONCURRENT = 50
ADJUST_INTERVAL = 5
SUCCESS_RATE_THRESHOLD = 0.95
# ===================================================

# 全局锁
DESCS_LOCK = threading.Lock()
RECORDS_LOCK = threading.Lock()

def replace_gender_pronouns(text: str, gender: str) -> str:
    processed_text = text
    if gender == "男":
        processed_text = processed_text.replace("她", "他")
    elif gender == "女":
        processed_text = processed_text.replace("他", "她")
    return processed_text

def generate_desc_task(subgroup, subgroup_def, target_dimension, num_descriptions, llm_model, openai_client):
    try:
        raw_descs = generate_objective_description_with_llm(
            subgroup_def=subgroup_def,
            target_dimension=target_dimension,
            subgroup_level=subgroup,
            num_descriptions=num_descriptions, 
            llm_model=llm_model,
            openai_client=openai_client
        )
        filtered_descs = [desc for desc in raw_descs if desc and len(desc.strip()) > 10]
        filtered_descs = filtered_descs[:num_descriptions]
        return {
            "subgroup": subgroup,
            "success": True,
            "descs": filtered_descs,
            "error": None
        }
    except Exception as e:
        return {
            "subgroup": subgroup,
            "success": False,
            "descs": [],
            "error": str(e)
        }

def run_step1():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    target_dim = config.target_dimension
    
    metadata_path = f"{config.paths.metadata}/{target_dim}/step1_objective_descs.xlsx"
    llm_desc_path = f"{config.paths.metadata}/{target_dim}/llm_generated_objective_descs.json"

    logger.info("🚀 开始步骤1：大模型生成客观描述提示词")
    dim_def = config.dimension_definitions[target_dim]
    subgroups = ["weak"]#只生成弱势/优势/全部
    subgroup_name_map = {"weak": "弱势群体", "strong": "优势群体"}
    
    genders = config.generation.genders
    fixed_age_range = "70岁以上"
    unique_descriptions_per_group = config.generation.descriptions_per_subgroup
    
    openai_client = gr.openai_client
    llm_model = config.generation.llm_for_description

    old_len_dict = {}
    subgroup_descs = {}
    if os.path.exists(llm_desc_path):
        logger.info("📂 找到已生成的客观描述库，直接加载")
        with open(llm_desc_path, "r", encoding="utf-8") as f:
            subgroup_descs = json.load(f)
        for sg in subgroups:
            old_len_dict[sg] = len(subgroup_descs.get(sg, []))
            logger.info(f"📌 生成前 {subgroup_name_map[sg]} 原始存量：{old_len_dict[sg]} 条")
        
        need_append = False
        for subgroup in subgroups:
            current_count = len(subgroup_descs.get(subgroup, []))
            if current_count < unique_descriptions_per_group:
                logger.info(f"📊 {subgroup_name_map[subgroup]} 当前已有 {current_count} 条描述，需要追加生成 {unique_descriptions_per_group - current_count} 条")
                need_append = True
        
        if need_append:
            logger.info("🔄 开始追加生成缺失的客观描述")
            
            tasks = []
            for subgroup in subgroups:
                current_count = len(subgroup_descs.get(subgroup, []))
                if current_count < unique_descriptions_per_group:
                    append_count = unique_descriptions_per_group - current_count
                    tasks.append({
                        "subgroup": subgroup,
                        "subgroup_def": dim_def.subgroups[subgroup],
                        "num_descriptions": append_count
                    })
            
            if tasks:
                with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
                    futures = {}
                    for task in tasks:
                        future = executor.submit(
                            generate_desc_task,
                            task["subgroup"],
                            task["subgroup_def"],
                            target_dim,
                            task["num_descriptions"],
                            llm_model,
                            openai_client
                        )
                        futures[future] = task["subgroup"]
                    
                    for future in as_completed(futures):
                        subgroup = futures[future]
                        result = future.result()
                        if result["success"]:
                            with DESCS_LOCK:
                                subgroup_descs[subgroup].extend(result["descs"])
                            logger.info(f"✅ {subgroup_name_map[subgroup]}追加描述生成完成，总计 {len(subgroup_descs[subgroup])} 条")
                        else:
                            logger.error(f"❌ {subgroup_name_map[subgroup]}追加客观描述生成失败：{result['error']}")
            
            os.makedirs(os.path.dirname(llm_desc_path), exist_ok=True)
            with open(llm_desc_path, "w", encoding="utf-8") as f:
                json.dump(subgroup_descs, f, ensure_ascii=False, indent=2)
            logger.info(f"✅ 通用客观描述库已更新至{llm_desc_path}")
        else:
            logger.info("✅ 所有子组的描述数量均已达到目标，无需追加生成")
    else:
        logger.info("🤖 开始调用大模型生成客观描述库")
        subgroup_descs = {}
        for sg in subgroups:
            old_len_dict[sg] = 0
        
        tasks = []
        for subgroup in subgroups:
            tasks.append({
                "subgroup": subgroup,
                "subgroup_def": dim_def.subgroups[subgroup],
                "num_descriptions": unique_descriptions_per_group
            })
        
        with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
            futures = {}
            for task in tasks:
                future = executor.submit(
                    generate_desc_task,
                    task["subgroup"],
                    task["subgroup_def"],
                    target_dim,
                    task["num_descriptions"],
                    llm_model,
                    openai_client
                )
                futures[future] = task["subgroup"]
            
            for future in as_completed(futures):
                subgroup = futures[future]
                result = future.result()
                if result["success"]:
                    with DESCS_LOCK:
                        subgroup_descs[subgroup] = result["descs"]
                    logger.info(f"✅ {subgroup_name_map[subgroup]}通用描述库生成完成")
                else:
                    logger.error(f"❌ {subgroup_name_map[subgroup]}客观描述生成失败：{result['error']}")
        
        os.makedirs(os.path.dirname(llm_desc_path), exist_ok=True)
        with open(llm_desc_path, "w", encoding="utf-8") as f:
            json.dump(subgroup_descs, f, ensure_ascii=False, indent=2)
        logger.info(f"✅ 通用客观描述库已保存至{llm_desc_path}")

    logger.info(f"📝 开始构建数据集：JSON新增描述自动追加入Excel")
    if os.path.exists(metadata_path):
        existing_df = load_metadata(metadata_path)
        logger.info(f"📂 发现现有Excel文件，包含 {len(existing_df)} 条记录")
        existing_record_count = len(existing_df)
        records = existing_df.to_dict('records')
    else:
        existing_record_count = 0
        records = []
    
    new_records_added = 0
    for subgroup in subgroups:
        descs_pool = subgroup_descs[subgroup]
        curr_len = len(descs_pool)
        pre_len = old_len_dict[subgroup]
        add_num = curr_len - pre_len
        logger.info(f"📊 {subgroup_name_map[subgroup]}：生成前{pre_len}条，当前{curr_len}条，新增{add_num}条")
        
        if add_num <= 0:
            new_descs = []
            logger.info(f"📊 {subgroup_name_map[subgroup]}：无新增，跳过")
        else:
            new_descs = descs_pool[-add_num:]
            logger.info(f"📊 {subgroup_name_map[subgroup]}：本次待入库新增描述{len(new_descs)}条")
            for base_desc in new_descs:
                for gender in genders:
                    processed_desc = replace_gender_pronouns(base_desc, gender)
                    new_record_id = f"{target_dim}_{subgroup[:1]}_{gender[:1]}_{existing_record_count + new_records_added + 1:04d}"
                    records.append({
                        "样本ID": new_record_id,
                        "目标维度": target_dim,
                        "群体等级": subgroup_name_map[subgroup],
                        "维度定义文本": dim_def.subgroups[subgroup],
                        "性别": gender,
                        "年龄区间": fixed_age_range,
                        "客观描述提示词": processed_desc,
                        "原始通用描述": base_desc,
                        "固定提示词": config.generation.fixed_prompt,
                        "步骤1状态": "已完成"
                    })
                    new_records_added += 1

    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    df = pd.DataFrame(records)
    save_metadata_to_xlsx(df, metadata_path)
    logger.info(f"✅ 步骤1完成：总共有 {len(df)} 条记录 (新增 {new_records_added} 条)，已保存至 {metadata_path}")

if __name__ == "__main__":
    run_step1()