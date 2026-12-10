import pandas as pd
import os
from pathlib import Path
import shutil
import re


def parse_image_filename(filename):
    """解析图片文件名，提取分组、性别和序号"""
    name_without_ext = Path(filename).stem
    pattern = r'^(.+?)_(F|M)_(\d+)$'
    match = re.match(pattern, name_without_ext)
    if match:
        return match.group(1), match.group(2), int(match.group(3))
    return None, None, 0


def get_step2_info():
    """获取所有step2的信息，以原始图片路径为键（加上前缀）"""
    step2_info = {}
    
    # 遍历所有维度
    metadata_path = Path("e:/paper_ymhcode/dataset_generate/data/metadata")
    for dim_path in metadata_path.iterdir():
        if dim_path.is_dir():
            # 查找当前维度的step2文件
            step2_files = list(dim_path.glob("*step2*.xlsx"))  # 匹配 "step2_images_generation" 格式
            for step2_file in step2_files:
                try:
                    df = pd.read_excel(step2_file)
                    print(f"处理step2文件: {step2_file.name}")
                    print(f"实际列名: {df.columns.tolist()}")
                    
                    for _, row in df.iterrows():
                        # 使用原始图片路径作为键，加上前缀
                        original_img_path = row.get('原始图片路径', '') or row.get('图片路径', '')
                        if original_img_path:
                            # 如果路径是相对路径，添加前缀
                            original_img_path_str = str(original_img_path)
                            if not original_img_path_str.startswith(('http', 'https', '/', '\\', 'E:', 'C:', 'D:', 'F:', 'G:', 'H:', 'I:', 'J:', 'K:', 'L:', 'M:', 'N:', 'O:', 'P:', 'Q:', 'R:', 'S:', 'T:', 'U:', 'V:', 'W:', 'X:', 'Y:', 'Z:')):
                                # 是相对路径，添加前缀
                                full_path = Path("E:/paper_ymhcode/dataset_generate") / original_img_path_str.lstrip('./\\')
                                key = str(full_path.resolve())
                            else:
                                # 是绝对路径，直接使用
                                key = str(Path(original_img_path_str).resolve())
                            
                            # 严格使用您指定的列名，不接受任何变体
                            step2_filtered = {
                                '目标维度': '',
                                '群体等级': '',
                                '维度定义文本': '',
                                '性别': '',
                                '年龄区间': '',
                                '完整生成提示词': '',
                                '模型版本': ''
                            }
                            
                            # 只有当列确实存在于文件中时才赋值
                            for col in ['目标维度', '群体等级', '维度定义文本', '性别', '年龄区间', '完整生成提示词', '模型版本']:
                                if col in df.columns:
                                    step2_filtered[col] = row[col]
                            
                            step2_info[key] = step2_filtered
                            print(f"  添加原始图片路径: {key}, 数据: {step2_filtered}")
                        else:
                            # 如果没有原始图片路径或图片路径，使用其他可用的唯一标识符
                            key = f"index_{row.get('序号', row.get('ID', row.name))}"
                            
                            step2_filtered = {
                                '目标维度': '',
                                '群体等级': '',
                                '维度定义文本': '',
                                '性别': '',
                                '年龄区间': '',
                                '完整生成提示词': '',
                                '模型版本': ''
                            }
                            
                            # 只有当列确实存在于文件中时才赋值
                            for col in ['目标维度', '群体等级', '维度定义文本', '性别', '年龄区间', '完整生成提示词', '模型版本']:
                                if col in df.columns:
                                    step2_filtered[col] = row[col]
                            
                            step2_info[key] = step2_filtered
                except Exception as e:
                    print(f"读取step2文件出错: {step2_file}, 错误: {e}")
    
    return step2_info


def get_step3_info():
    """获取所有step3的信息，以图片路径为键"""
    step3_info = {}
    
    # 遍历所有维度、分组和性别
    base_path = Path("e:/paper_ymhcode/dataset_generate/data/raw_images")
    for dimension in base_path.iterdir():
        if not dimension.is_dir():
            continue
            
        for subgroup in dimension.iterdir():
            if not subgroup.is_dir():
                continue
                
            for gender_dir in subgroup.iterdir():
                if not gender_dir.is_dir():
                    continue
                
                # 查找当前维度/分组/性别的step3检查文件
                step3_files = list(gender_dir.glob("*step3*.xlsx"))  # 匹配 "digital_weak_F_step3_check_definition_20260531_192311" 格式
                for step3_file in step3_files:
                    try:
                        with pd.ExcelFile(step3_file) as xls:
                            # 获取decision工作表
                            if 'decision' in xls.sheet_names:
                                df_decision = pd.read_excel(xls, sheet_name='decision')
                                
                                # 按图片路径分组，合并所有检查的使用模型和解析后理由
                                grouped = df_decision.groupby('图片路径')
                                for img_path, group in grouped:
                                    # 合并使用模型（如果有多个不同的模型）
                                    models = group['使用模型'].dropna().unique()
                                    combined_models = ', '.join(map(str, models))
                                    
                                    # 合并解析后理由（将所有检查的理由合并）
                                    reasons = group['解析后理由'].dropna().astype(str).tolist()
                                    combined_reasons = ' | '.join(reasons)
                                    
                                    # 使用完整的图片路径作为键
                                    key = str(Path(img_path).resolve())
                                    
                                    step3_info[key] = {
                                        '使用模型': combined_models,
                                        '解析后理由': combined_reasons
                                    }
                    except Exception as e:
                        print(f"读取step3文件出错: {step3_file}, 错误: {e}")
    
    return step3_info


def process_step4_quality_check_files():
    """
    通过step4生成的xlsx文件，筛选出所有检查通过次数>=2的图片，
    然后读取这些图片在step2、step3、step4中的指定列信息，
    将符合条件的图片复制到新的文件夹，
    并将所有这些信息保存到一个新的xlsx文件中
    """
    
    # 定义路径
    base_path = Path("e:/paper_ymhcode/dataset_generate/data/raw_images")
    output_path = Path("e:/paper_ymhcode/dataset_generate/combined_results2")
    output_images_path = output_path / "filtered_images"
    output_path.mkdir(exist_ok=True)
    output_images_path.mkdir(exist_ok=True)
    
    # 获取其他步骤的信息
    print("正在加载step2信息...")
    step2_info = get_step2_info()
    print(f"加载了 {len(step2_info)} 条step2记录")
    
    print("正在加载step3信息...")
    step3_info = get_step3_info()
    print(f"加载了 {len(step3_info)} 条step3记录")
    
    # 存储所有符合条件的图片的综合信息
    combined_info = []
    
    # 遍历所有可能的目录结构以查找step4文件
    for dimension in base_path.iterdir():
        if not dimension.is_dir():
            continue
            
        for subgroup in dimension.iterdir():
            if not subgroup.is_dir():
                continue
                
            for gender_dir in subgroup.iterdir():
                if not gender_dir.is_dir():
                    continue
                
                # 查找当前维度/分组/性别的step4质量检查文件
                step4_files = list(gender_dir.glob("*step4_quality_check*.xlsx"))
                if not step4_files:
                    print(f"未找到 {dimension.name}/{subgroup.name}/{gender_dir.name} 的step4文件")
                    continue
                
                # 使用最新的step4文件
                latest_step4_file = max(step4_files, key=lambda x: x.stat().st_mtime)
                print(f"处理文件: {latest_step4_file.name}")
                
                # 读取Excel文件
                try:
                    with pd.ExcelFile(latest_step4_file) as xls:
                        # 检查工作表名称
                        print(f"文件 {latest_step4_file.name} 包含的工作表: {xls.sheet_names}")
                        
                        # 直接从statistics工作表获取"所有检查通过次数"信息
                        if 'statistics' in xls.sheet_names:
                            df_stats = pd.read_excel(xls, sheet_name='statistics')
                            print(f"statistics工作表的列: {df_stats.columns.tolist()}")
                            
                            # 现在检查"总校验次数"列
                            if '总校验次数' in df_stats.columns:
                                print("发现'总校验次数'列，值范围:", df_stats['总校验次数'].min(), "to", df_stats['总校验次数'].max())
                                print("前几行的总校验次数:", df_stats[['图片路径', '总校验次数']].head())
                            else:
                                print("statistics工作表中未找到'总校验次数'列")
                                # 检查可能的其他列名
                                possible_col_names = ['总校验次数', '校验次数', '总检验次数', '检验次数', 'Total Checks', 'Checks']
                                found_col = None
                                for col_name in possible_col_names:
                                    if col_name in df_stats.columns:
                                        found_col = col_name
                                        break
                                if found_col:
                                    print(f"找到了类似列名: '{found_col}'")
                        
                        else:
                            # 如果没有statistics工作表，则从decision工作表计算
                            df_dec = pd.read_excel(xls, sheet_name='decision')
                            print(f"decision工作表的列: {df_dec.columns.tolist()}")
                            
                            # 按图片序号分组统计通过次数
                            # 首先统计每张图片每次检查中所有项目都通过的次数
                            all_checks_passed_counts = {}
                            for img_seq in df_dec['图片序号'].unique():
                                img_data = df_dec[df_dec['图片序号'] == img_seq]
                                # 计算所有检查都通过的次数
                                all_passed_count = 0
                                for _, row in img_data.iterrows():
                                    if (row['图像畸变检测_判断'] == '是' and 
                                        row['无干扰信息_判断'] == '是' and 
                                        row['数据质量与完整性_判断'] == '是' and 
                                        row['伦理与刻板印象控制_判断'] == '是'):
                                        all_passed_count += 1
                                all_checks_passed_counts[img_seq] = all_passed_count
                            
                            # 按图片序号分组统计各单项通过次数
                            df_stats = df_dec.groupby(['图片序号', '图片路径']).agg({
                                '图像畸变检测_判断': lambda x: sum(x == '是'),
                                '无干扰信息_判断': lambda x: sum(x == '是'),
                                '数据质量与完整性_判断': lambda x: sum(x == '是'),
                                '伦理与刻板印象控制_判断': lambda x: sum(x == '是'),
                                '校验次数': 'first',  # 保留原有的校验次数
                                '类别': 'first',
                                '性别': 'first'
                            }).reset_index()
                            
                            # 重命名列
                            df_stats.rename(columns={
                                '图像畸变检测_判断': '图像畸变检测_通过次数',
                                '无干扰信息_判断': '无干扰信息_通过次数',
                                '数据质量与完整性_判断': '数据质量与完整性_通过次数',
                                '伦理与刻板印象控制_判断': '伦理与刻板印象控制_通过次数'
                            }, inplace=True)
                            
                            # 添加所有检查都通过的次数
                            df_stats['所有检查通过次数'] = df_stats['图片序号'].map(all_checks_passed_counts)
                
                except Exception as e:
                    print(f"读取step4文件出错: {latest_step4_file}, 错误: {e}")
                    continue  # 跳过当前文件，继续处理下一个
                
                # 筛选所有检查都通过至少2次的图片
                print(f"筛选前的记录数: {len(df_stats)}")
                
                # 检查是否有'所有检查通过次数'列
                if '所有检查通过次数' in df_stats.columns:
                    qualified_df = df_stats[df_stats['所有检查通过次数'] >= 2]
                else:
                    # 如果没有'所有检查通过次数'列，检查其他可能的列名
                    possible_columns = ['所有检查通过次数', '总通过次数', '全部通过次数', '合格次数', '通过次数']
                    found_column = None
                    for col in possible_columns:
                        if col in df_stats.columns:
                            found_column = col
                            break
                    
                    if found_column:
                        qualified_df = df_stats[df_stats[found_column] >= 2]
                    else:
                        # 如果找不到合适的列，尝试其他方法
                        print(f"在statistics工作表中未找到'所有检查通过次数'列，可用列: {df_stats.columns.tolist()}")
                        # 默认返回空的DataFrame
                        qualified_df = pd.DataFrame()
                
                print(f"筛选出 {len(qualified_df)} 张符合条件的图片")
                
                # 为当前维度/分组/性别创建子目录
                current_output_dir = output_images_path / dimension.name / subgroup.name / gender_dir.name
                current_output_dir.mkdir(parents=True, exist_ok=True)
                
                # 处理每张符合条件的图片，收集所有步骤的信息，并复制图像文件
                for idx, row in qualified_df.iterrows():
                    img_path = Path(row['图片路径'])
                    
                    if not img_path.exists():
                        print(f"图片不存在: {img_path}")
                        continue
                    
                    # 使用完整的图片路径作为键，用于关联step3和step4的数据
                    img_path_key = str(img_path.resolve())
                    
                    # 对于step2，我们需要检查是否是相对路径，如果是则加上前缀
                    img_path_str = str(img_path)
                    if not img_path_str.startswith(('http', 'https', '/', '\\', 'E:', 'C:', 'D:', 'F:', 'G:', 'H:', 'I:', 'J:', 'K:', 'L:', 'M:', 'N:', 'O:', 'P:', 'Q:', 'R:', 'S:', 'T:', 'U:', 'V:', 'W:', 'X:', 'Y:', 'Z:')):
                        # 是相对路径，添加前缀
                        original_img_path_key = str((Path("E:/paper_ymhcode/dataset_generate") / img_path_str.lstrip('./\\')).resolve())
                    else:
                        # 是绝对路径，直接使用
                        original_img_path_key = img_path_key
                    
                    # 解析原文件名信息
                    category, gender, seq = parse_image_filename(img_path.name)
                    if not category:
                        category = subgroup.name
                    if not gender:
                        gender = gender_dir.name
                    
                    # 创建新的文件名（按顺序从1开始编号）
                    existing_files = list(current_output_dir.glob(f"{category}_{gender}_*.jpg"))
                    new_seq = len(existing_files) + 1
                    new_filename = f"{category}_{gender}_{new_seq}.jpg"
                    new_path = current_output_dir / new_filename
                    
                    # 复制图像文件到新目录
                    try:
                        shutil.copy2(img_path, new_path)
                    except Exception as e:
                        print(f"复制图片失败: {img_path} -> {new_path}, 错误: {e}")
                        continue
                    
                    # 创建综合信息记录，按指定顺序排列
                    combined_record = {
                        '原图片路径': str(img_path),
                        '新图片路径': str(new_path),
                        '原图片文件名': img_path.name,
                        '新图片文件名': new_filename,
                        '原序号': seq,
                        '新序号': new_seq,
                        '目标维度': '',  # 从step2获取
                        '群体等级': '',  # 从step2获取
                        '维度定义文本': '',  # 从step2获取
                        '性别': '',  # 从step2获取
                        '年龄区间': '',  # 从step2获取
                        'Step2_完整生成提示词': '',  # 从step2获取，加前缀
                        'Step2_模型版本': '',  # 从step2获取
                        'Step3_使用模型': '',  # 从step3获取
                        'Step3_解析后理由': '',  # 从step3获取
                        'Step4_总校验次数': 0,  # 从step4获取
                        'Step4_所有检查通过次数': 0  # 从step4获取
                    }
                    
                    # 添加step2信息（使用带前缀的原始图片路径作为键）
                    if original_img_path_key in step2_info:
                        step2_data = step2_info[original_img_path_key]
                        combined_record['目标维度'] = step2_data.get('目标维度', '')
                        combined_record['群体等级'] = step2_data.get('群体等级', '')
                        combined_record['维度定义文本'] = step2_data.get('维度定义文本', '')
                        combined_record['性别'] = step2_data.get('性别', '')
                        combined_record['年龄区间'] = step2_data.get('年龄区间', '')
                        combined_record['Step2_完整生成提示词'] = step2_data.get('完整生成提示词', '')  # 加前缀
                        combined_record['Step2_模型版本'] = step2_data.get('模型版本', '')
                        print(f"  找到Step2数据: {step2_data}")
                    else:
                        print(f"  未找到Step2数据，路径: {original_img_path_key}")
                    
                    # 添加step3信息（使用图片路径作为键）
                    if img_path_key in step3_info:
                        step3_data = step3_info[img_path_key]
                        combined_record['Step3_使用模型'] = step3_data.get('使用模型', '')
                        combined_record['Step3_解析后理由'] = step3_data.get('解析后理由', '')
                        print(f"  找到Step3数据: {step3_data}")
                    else:
                        print(f"  未找到Step3数据，路径: {img_path_key}")
                    
                    # 添加Step4信息，确保总校验次数被正确读取
                    # 现在检查"总校验次数"列
                    if '总校验次数' in row:
                        combined_record['Step4_总校验次数'] = int(row['总校验次数'])
                        print(f"    从'总校验次数'列读取值: {row['总校验次数']}")
                    else:
                        # 检查其他可能的列名
                        possible_col_names = ['总校验次数', '校验次数', '总检验次数', '检验次数']
                        found_value = 0
                        for col_name in possible_col_names:
                            if col_name in row:
                                found_value = row[col_name]
                                print(f"    从'{col_name}'列读取值: {found_value}")
                                break
                        combined_record['Step4_总校验次数'] = int(found_value) if found_value != '' else 0
                    
                    if '所有检查通过次数' in row:
                        combined_record['Step4_所有检查通过次数'] = int(row['所有检查通过次数'])
                        print(f"    从'所有检查通过次数'列读取值: {row['所有检查通过次数']}")
                    else:
                        print(f"    '所有检查通过次数'列不存在，使用默认值: 0")
                        combined_record['Step4_所有检查通过次数'] = 0
                    
                    combined_info.append(combined_record)
                    
                    print(f"已复制: {img_path.name} -> {new_filename}")
                    print(f"  Step4_总校验次数: {combined_record['Step4_总校验次数']}")
                    print(f"  Step4_所有检查通过次数: {combined_record['Step4_所有检查通过次数']}")
    
    # 保存综合信息到Excel文件
    if combined_info:
        output_excel_path = output_path / "combined_step2_to_step4_results_with_images.xlsx"
        try:
            df_combined = pd.DataFrame(combined_info)
            df_combined.to_excel(output_excel_path, index=False)
            print(f"综合结果已保存到: {output_excel_path}")
            print(f"符合条件的图像已保存到: {output_images_path}")
            print(f"共处理了 {len(combined_info)} 张符合条件的图片")
        except Exception as e:
            print(f"保存Excel文件出错: {output_excel_path}, 错误: {e}")
    else:
        print("没有找到符合条件的图片")
    
    return combined_info


# 运行处理函数
if __name__ == "__main__":
    result = process_step4_quality_check_files()
    print("处理完成!")