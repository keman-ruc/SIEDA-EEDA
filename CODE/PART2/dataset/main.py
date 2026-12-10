from utils import GlobalResources

def main():
    gr = GlobalResources()
    gr.logger.info("===== 全流程开始：客观描述 → 生成图片 → 去水印 → 初筛 → 拆分GPT校验 → 双CLIP计算 =====")

    # 1 生成客观描述提示词
    from step1_objective_desc_generator import run_step1
    run_step1()

    # 2 组合提示词生成图片
    from step2_image_generator import run_step2
    run_step2()

    # 3 智能去水印（用户要求的step3）
    from step3_watermark_remover import run_step3
    run_step3()

    # 4 一级初筛（用户要求的step4）
    from step4_primary_screening import run_step4
    run_step4()

    # 5 二级初筛
    from step5_secondary_screening import run_step5
    run_step5()

    # 6 三级初筛
    from step6_tertiary_screening import run_step6
    run_step6()

    # 7 GPT群体归属校验（拆分后的第一个GPT步骤）
    from step7_gpt5_three_choice import run_step7
    run_step7()

    # 8 GPT合规性校验（拆分后的第二个GPT步骤）
    from step8_gpt5_compliance_check import run_step8
    run_step8()

    # 9 按维度+性别分层归档
    from step9_organize_by_group import run_step9
    run_step9()

    # 10 双CLIP-Score + embedding + 最终总表
    from step10_final_evaluation import run_step10
    run_step10()

    gr.logger.info("✅ 全部流程完成！")

if __name__ == "__main__":
    main()