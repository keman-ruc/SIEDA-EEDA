import os
import shutil
import pandas as pd
from pathlib import Path
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx

def run_step9():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config

    input_path = f"{config.paths.metadata}/step8_gpt5_compliance.xlsx"
    df = load_metadata(input_path)
    valid = df[df["步骤8状态"] == "已完成"].copy()

    out_root = os.path.join(config.paths.final_dataset, "images")
    Path(out_root).mkdir(parents=True, exist_ok=True)

    subgroup_map = {
        "弱势群体": "weak",
        "普通群体": "common",
        "优势群体": "strong"
    }
    gender_map = {
        "男": "M",
        "女": "F"
    }

    for idx, row in valid.iterrows():
        src = row["初筛后图片路径"]
        sample_id = row["样本ID"]
        level_cn = row["群体等级"]
        gender = row["性别"]
        level_en = subgroup_map[level_cn]
        gender_en = gender_map[gender]

        folder = f"{level_en}//{gender_en}"
        dst_dir = os.path.join(out_root, folder)
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        dst = os.path.join(dst_dir, f"{sample_id}.png")

        if not os.path.exists(dst):
            shutil.copy(src, dst)
        df.loc[idx, "最终归档路径"] = dst

    out_path = f"{config.paths.metadata}/step9_organized.xlsx"
    save_metadata_to_xlsx(df, out_path)
    logger.info(f"✅ 已按 [weak/common/strong_男/女] 分层归档完成")

if __name__ == "__main__":
    run_step9()