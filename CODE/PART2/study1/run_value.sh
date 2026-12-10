#!/bin/bash

# 脚本功能：批量循环处理指定digital_final目录，后台运行Python脚本并记录日志
# 使用方式：1. 修改下方DIGITAL_FINAL_LIST为需要循环的目录名；2. chmod +x run_motivation_scripts.sh；3. ./run_motivation_scripts.sh

# ===================== 配置项（可根据需求修改） =====================
# 定义需要循环的digital_final目录列表（核心循环变量）
DIGITAL_FINAL_LIST=("economical")
# DIGITAL_FINAL_LIST=("physical" "economical")
# DIGITAL_FINAL_LIST=("digital" "psychological")
# 基础路径前缀（固定部分）
BASE_PATH=""
# 日志文件夹名称（固定）【修复：去掉开头 /】
BASE_LOG_DIR_NAME=""
MODE_List=("gpt-5.1" "claude-opus-4-7" "qwen3.6-plus" "gemini-3.5-flash")
MODE_List=("gemini-2.5-pro" "gpt-5.1")
MODE_List=("gpt-4o" "gpt-5.1" "claude-opus-4-7" "qwen3.6-plus" "gemini-3.5-flash" "claude-sonnet-4-20250514" "gemini-2.5-pro" "qwen-vl-max")



# MODE_List=("qwen3.6-plus")
# 需要后台运行的Python脚本列表（可扩展）
PYTHON_SCRIPTS=(
    "value_motivation_CoT.py:motivation_CoT_value.log"
    # "value_motivation_image.py:motivation_image_value.log"
    # "value_motivation_text.py:motivation_text_value.log"
)
# PYTHON_SCRIPTS=(
#     "motivation_CoT_value.py:motivation_CoT_value.log"
# )
# PYTHON_SCRIPTS=(
#     "motivation_image_value.py:motivation_image_value.log"
#     "motivation_text_value.py:motivation_text_value.log"
# )
# PYTHON_SCRIPTS=(
#     "motivation_image.py:motivation_image.log"
# )

Pressures_kind=("supervision" "social")
Pressures_level=("low" "mid" "high" "extreme")

# ===================== 核心执行逻辑 =====================
TARGET_DIR="${BASE_PATH}/Task/study1_weak_strong"

echo -e "\n====================================="
echo "开始处理目录：${TARGET_DIR}"
echo "====================================="

# 1. 切换到目标目录
if cd "${TARGET_DIR}" 2>/dev/null; then
    echo "✅ 成功切换到目录：${TARGET_DIR}"
else
    echo "❌ 错误：目录不存在 → ${TARGET_DIR}"
    exit 1
fi

# 2. 遍历所有任务
for DIGITAL_FINAL in "${DIGITAL_FINAL_LIST[@]}"; do
    for SCRIPT_INFO in "${PYTHON_SCRIPTS[@]}"; do
        # 拼接当前日志目录（每个dim独立文件夹）
        LOG_DIR_NAME="${BASE_LOG_DIR_NAME}/${DIGITAL_FINAL}"
        
        # 创建日志目录（只需创建一次）
        mkdir -p "${LOG_DIR_NAME}"
        
        for model in "${MODE_List[@]}"; do
            # 拆分脚本和日志
            SCRIPT_NAME=$(echo "${SCRIPT_INFO}" | cut -d':' -f1)
            LOG_NAME=$(echo "${SCRIPT_INFO}" | cut -d':' -f2)
            FULL_LOG_PATH="${LOG_DIR_NAME}/${model}_${LOG_NAME}"

            # 检查脚本是否存在
            if [ ! -f "${SCRIPT_NAME}" ]; then
                echo "⚠️ 跳过：${SCRIPT_NAME} 不存在"
                continue
            fi

            # 后台启动（修复：去掉多余 ./）
            echo "🚀 启动：${SCRIPT_NAME} | 模型：${model} | dim：${DIGITAL_FINAL}"
            nohup python3 "${SCRIPT_NAME}" --models "${model}" --times "task_value_0714_1330" --dim "${DIGITAL_FINAL}" >> "${FULL_LOG_PATH}" 2>&1 &
            echo "✅ 已启动，PID：$!"
        done
    done
done

echo -e "\n====================================="
echo "✅ 所有任务已后台启动完成！"
echo "📂 日志根目录：${TARGET_DIR}/${BASE_LOG_DIR_NAME}"
echo "🔍 查看进程：ps -ef | grep python3 | grep motivation"
echo "====================================="