import pandas as pd
import os
import logging

# 1. 配置日志：记录处理过的文件、异常文件，方便后续排查
logging.basicConfig(
    filename="E:/社会计算/csv_process_log.txt",  # 日志保存路径
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

# 2. 定义核心参数
root_path = "E:/社会计算/CPMEdata"  # 你的MBTI根文件夹
required_cols = ["posts", "angry", "fear", "happy", "neutral", "sad", "surprise"]  # 必须包含的列
all_data = []
processed_files = []  # 记录已处理的CSV路径
error_files = []  # 记录处理失败的CSV路径

# 3. 遍历所有MBTI文件夹→遍历文件夹下所有CSV→校验+读取
for mbti_type in os.listdir(root_path):
    mbti_folder = os.path.join(root_path, mbti_type)
    # 只处理文件夹（避免根目录下的非文件夹文件）
    if not os.path.isdir(mbti_folder):
        logging.warning(f"跳过非文件夹：{mbti_folder}")
        continue
    logging.info(f"开始处理MBTI类型：{mbti_type}，文件夹路径：{mbti_folder}")

    # 遍历当前MBTI文件夹下的所有CSV文件（包括隐藏文件？用f.endswith(".csv")过滤）
    for file_name in os.listdir(mbti_folder):
        if not file_name.lower().endswith(".csv"):  # 忽略非CSV文件（如.txt、.log）
            continue
        csv_path = os.path.join(mbti_folder, file_name)
        processed_files.append(csv_path)  # 记录已处理文件

        try:
            # 4. 读取CSV：尝试多种编码（应对不同CSV的编码差异）
            try:
                df = pd.read_csv(csv_path, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(csv_path, encoding="gbk")  # 中文CSV常见编码
            except Exception as e:
                raise Exception(f"编码读取失败：{str(e)}")

            # 5. 格式校验：必须包含所有 required_cols，否则标记为异常文件
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                error_files.append(f"{csv_path} - 缺失列：{missing_cols}")
                logging.error(f"跳过异常CSV：{csv_path}，缺失列：{missing_cols}")
                continue

            # 6. 打MBTI标签+加入总列表
            df["mbti_label"] = mbti_type  # 文件夹名=MBTI标签
            all_data.append(df)
            logging.info(f"成功处理CSV：{csv_path}，样本数：{len(df)}")

        except Exception as e:
            # 捕获其他错误（如文件损坏），不中断流程，只记录
            error_msg = f"{csv_path} - 处理失败：{str(e)}"
            error_files.append(error_msg)
            logging.error(error_msg)
            continue

# 7. 合并所有有效CSV数据
if all_data:
    merged_df = pd.concat(all_data, ignore_index=True)
    # 输出整合结果
    print(f"=== 数据整合结果 ===")
    print(f"总处理CSV文件数：{len(processed_files)}")
    print(f"处理失败CSV数：{len(error_files)}")
    print(f"成功整合样本数：{len(merged_df)}")
    print(f"MBTI类型覆盖数：{merged_df['mbti_label'].nunique()}（共16类）")
    # 打印失败文件（方便用户排查）
    if error_files:
        print(f"\n=== 处理失败的CSV列表 ===")
        for err in error_files[:5]:  # 只打印前5个，避免输出过长
            print(err)
        if len(error_files) > 5:
            print(f"... 还有{len(error_files) - 5}个失败文件，详见日志：csv_process_log.txt")
else:
    print("未成功整合任何数据！请检查日志和CSV格式。")
    exit()  # 无数据则终止后续流程
# ---------------------- 补充：保存整合后的原始数据 ----------------------
# 1. 定义保存路径（可自定义，比如保存在“CPMEdata_merged”文件夹下）
merged_save_path = "E:/社会计算/CPMEdata_merged"  # 你可以修改这个路径
os.makedirs(merged_save_path, exist_ok=True)  # 自动创建文件夹（不存在则新建）

# 2. 保存整合后的原始数据（包含所有原始列：posts、6类情绪值、mbti_label、source_csv）
raw_merged_file = os.path.join(merged_save_path, "CPME_raw_merged.csv")
merged_df.to_csv(
    raw_merged_file,
    index=False,  # 不保存索引列（避免冗余）
    encoding="utf-8-sig"  # 用utf-8-sig编码，防止中文乱码
)

print(f"✅ 整合后的原始数据已保存至：{raw_merged_file}")
print(f"原始数据包含列：{merged_df.columns.tolist()}")  # 确认保存的列