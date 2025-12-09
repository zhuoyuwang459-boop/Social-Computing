import pandas as pd
import os

# ---------------------- 1. 配置文件路径（请确认路径正确） ----------------------
# 输入：清洗后但未去重的文件（上一步生成的文件）
input_file = "E:/社会计算/CPMEdata_merged/CPME_cleaned_after_modal.csv"
# 输出：去重后的最终数据文件（用于后续建模）
output_file = "E:/社会计算/CPMEdata_merged/CPME_final_model_data.csv"

# 检查输入文件是否存在
if not os.path.exists(input_file):
    raise FileNotFoundError(f"❌ 输入文件不存在，请检查路径：{input_file}")

# ---------------------- 2. 读取数据 ----------------------
try:
    # 读取清洗后的文件（确保中文正常显示）
    df = pd.read_csv(input_file, encoding="utf-8-sig")
    print(f"✅ 成功读取数据：{input_file}")
    print(f"去重前总样本数：{len(df)}")
    print(f"去重前MBTI类型数：{df['mbti_label'].nunique()}（共16类）\n")
except Exception as e:
    print(f"❌ 读取数据失败：{str(e)}")
    exit()

# ---------------------- 3. 生成唯一键并去重 ----------------------
# 核心逻辑：同一文本（cleaned_posts）+ 同一MBTI标签（mbti_label）视为重复样本
df["unique_key"] = df["cleaned_posts"] + "_" + df["mbti_label"]

# 统计去重前的重复样本总数
duplicate_count = df["unique_key"].duplicated().sum()
print(f"🔍 检测到重复样本数：{duplicate_count}")

# 去重：保留第一次出现的样本
df_deduplicated = df.drop_duplicates(subset=["unique_key"], keep="first").reset_index(drop=True)

# ---------------------- 4. 统计去重效果（按MBTI类型） ----------------------
# 计算每个MBTI类型的重复样本数
pre_dedup_counts = df["mbti_label"].value_counts().sort_index()  # 去重前各类型样本数
post_dedup_counts = df_deduplicated["mbti_label"].value_counts().sort_index()  # 去重后
duplicate_by_type = pre_dedup_counts - post_dedup_counts  # 各类型重复样本数

print("\n📊 各MBTI类型重复样本统计：")
for mbti_type, count in duplicate_by_type.items():
    if count > 0:
        print(f"   - {mbti_type}：{count}个重复样本")
    else:
        print(f"   - {mbti_type}：无重复样本")

# ---------------------- 5. 保存去重后的数据 ----------------------
# 删除临时生成的unique_key列，只保留建模需要的核心列
df_deduplicated = df_deduplicated.drop(columns=["unique_key"])
df_deduplicated.to_csv(output_file, index=False, encoding="utf-8-sig")

# 输出最终结果
print(f"\n✅ 去重完成！")
print(f"   - 去重前样本数：{len(df)}")
print(f"   - 去重后样本数：{len(df_deduplicated)}")
print(f"   - 总删除重复样本数：{len(df) - len(df_deduplicated)}")
print(f"   - 去重后数据保存至：{output_file}")