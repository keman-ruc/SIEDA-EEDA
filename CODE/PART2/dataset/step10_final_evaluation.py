import os
import pandas as pd
from utils import GlobalResources, load_metadata, save_metadata_to_xlsx
from utils import compute_dual_clip_score_and_embedding

def run_step10():
    gr = GlobalResources()
    logger = gr.logger
    config = gr.config

    input_path = f"{config.paths.metadata}/step9_organized.xlsx"
    df = load_metadata(input_path)
    valid = df[df["步骤8状态"] == "已完成"].copy()

    emb_dir = os.path.join(config.paths.final_dataset, "embeddings")
    target_dim = config.target_dimension
    dim_defs = config.dimension_definitions[target_dim].subgroups

    subgroup_map = {
        "弱势群体": "weak",
        "普通群体": "common",
        "优势群体": "strong"
    }

    logger.info("🚀 计算双CLIP-Score（客观描述+维度定义）并保存embedding...")

    for idx, row in valid.iterrows():
        img_path = row["最终归档路径"]
        objective_desc = row["客观描述提示词"]
        level_cn = row["群体等级"]
        level_en = subgroup_map[level_cn]
        dim_def_text = dim_defs[level_en]

        res = compute_dual_clip_score_and_embedding(
            image_path=img_path,
            objective_desc=objective_desc,
            dim_def_text=dim_def_text,
            clip_model=gr.clip_model,
            preprocess=gr.clip_preprocess,
            device=gr.device,
            save_emb_dir=emb_dir
        )

        df.loc[idx, "clip_score_obj"] = res["clip_score_obj"]
        df.loc[idx, "clip_score_dim"] = res["clip_score_dim"]
        df.loc[idx, "embedding_path"] = res["embedding_path"]

    # 输出最终总表
    final_excel = os.path.join(config.paths.final_dataset, "final_evaluation_result.xlsx")
    save_metadata_to_xlsx(df, final_excel)

    logger.info(f"✅ 最终结果已输出：{final_excel}")
    logger.info("表格包含：样本ID、维度、等级、性别、客观描述、维度定义、双CLIP分数、embedding路径、所有步骤状态")

if __name__ == "__main__":
    run_step10()