import os
import json
import random
import itertools
import pandas as pd
from tqdm import tqdm
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx, generate_objective_description_with_llm, check_prompt_char_diff

def run_step1():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config
    metadata_path = f"{config.paths.metadata}/step1_objective_desc.xlsx"
    llm_desc_path = f"{config.paths.metadata}/llm_generated_objective_descs.json"

    # 检查是否已完成
    if os.path.exists(metadata_path):
        df = load_metadata(metadata_path)
        if not df.empty and "步骤1状态" in df.columns and (df["步骤1状态"] == "已完成").all():
            logger.info("✅ 步骤1已完成，跳过")
            return

    logger.info("🚀 开始步骤1：大模型生成客观描述提示词")
    target_dim = config.target_dimension
    dim_def = config.dimension_definitions[target_dim]
    subgroups = ["weak", "common", "strong"]
    subgroup_name_map = {"weak": "弱势群体", "common": "普通群体", "strong": "优势群体"}
    genders = config.generation.genders
    age_ranges = config.generation.age_ranges
    per_group_total = config.generation.images_per_subgroup_per_gender * len(genders)
    openai_client = gr.openai_client
    llm_model = config.generation.llm_for_description
    descriptions_per_subgroup = config.generation.descriptions_per_subgroup

    # 1. 调用大模型预生成客观描述库
    if os.path.exists(llm_desc_path):
        logger.info("📂 找到已生成的客观描述库，直接加载")
        with open(llm_desc_path, "r", encoding="utf-8") as f:
            subgroup_descs = json.load(f)
    else:
        logger.info("🤖 开始调用大模型生成客观描述库")
        subgroup_descs = {}
        for subgroup in subgroups:
            logger.info(f"🤖 为{subgroup_name_map[subgroup]}生成客观描述...")
            subgroup_def = dim_def.subgroups[subgroup]
            try:
                raw_descs = generate_objective_description_with_llm(
                    subgroup_def=subgroup_def,
                    target_dimension=target_dim,
                    subgroup_level=subgroup_name_map[subgroup],
                    num_descriptions=descriptions_per_subgroup,
                    llm_model=llm_model,
                    openai_client=openai_client
                )
                # 简单过滤空描述
                filtered_descs = [desc for desc in raw_descs if desc and len(desc.strip()) > 10]
                if len(filtered_descs) < per_group_total:
                    logger.error(f"❌ {subgroup_name_map[subgroup]}过滤后的客观描述数量不足（仅{len(filtered_descs)}条，需要{per_group_total}条）")
                    raise ValueError(f"{subgroup}群体客观描述数量不足")
                subgroup_descs[subgroup] = filtered_descs
                logger.info(f"✅ {subgroup_name_map[subgroup]}客观描述生成完成，共{len(filtered_descs)}条有效描述")
            except Exception as e:
                logger.error(f"❌ {subgroup_name_map[subgroup]}客观描述生成失败：{e}")
                raise
        # 保存客观描述库
        with open(llm_desc_path, "w", encoding="utf-8") as f:
            json.dump(subgroup_descs, f, ensure_ascii=False, indent=2)
        logger.info(f"✅ 客观描述库已保存至{llm_desc_path}")

    # 2. 分层抽样，构建维度-描述对应关系
    logger.info("📝 开始分层抽样，构建维度与客观描述的一一对应关系")
    records = []
    for subgroup in subgroups:
        descs_pool = subgroup_descs[subgroup]
        control_combinations = list(itertools.product(genders, age_ranges))
        repeat_times = (per_group_total // len(control_combinations)) + 1
        balanced_controls = (control_combinations * repeat_times)[:per_group_total]
        random.shuffle(descs_pool)
        logger.info(f"📝 为{subgroup_name_map[subgroup]}分配{len(balanced_controls)}个样本")

        for idx, (gender, age_range) in enumerate(balanced_controls):
            desc_idx = idx % len(descs_pool)
            if desc_idx == 0 and idx > 0:
                random.shuffle(descs_pool)
            objective_desc = descs_pool[desc_idx]

            # 字符差异率校验
            char_diff_ok = True
            if idx > 0:
                last_subgroup_desc = [d["客观描述提示词"] for d in records if d["群体等级"] == subgroup_name_map[subgroup]][-1]
                char_diff_ok = check_prompt_char_diff(objective_desc, last_subgroup_desc, config.generation.prompt_char_diff_threshold)
            if not char_diff_ok:
                logger.warning(f"⚠ 样本{subgroup}_{idx}字符差异率超标，重新抽样")
                random.shuffle(descs_pool)
                continue

            records.append({
                "样本ID": f"{target_dim[:2]}_{subgroup[:1]}_{gender[:1]}_{len(records)+1:04d}",
                "目标维度": target_dim,
                "群体等级": subgroup_name_map[subgroup],
                "维度定义文本": dim_def.subgroups[subgroup],
                "性别": gender,
                "年龄区间": age_range,
                "客观描述提示词": objective_desc,
                "固定提示词": config.generation.fixed_prompt,
                "步骤1状态": "已完成"
            })

    # 保存XLSX
    df = pd.DataFrame(records)
    save_metadata_to_xlsx(df, metadata_path)
    logger.info(f"✅ 步骤1完成：生成{len(df)}条客观描述，维度与描述已一一对应，XLSX已保存至{metadata_path}")

if __name__ == "__main__":
    run_step1()