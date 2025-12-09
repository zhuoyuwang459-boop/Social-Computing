import pandas as pd
import os
import re

# ---------------------- 1. 配置路径（请确认原始文件路径正确！） ----------------------
# 原始整合文件路径（上一步生成的文件，若路径不同请修改）
raw_merged_path = "E:/社会计算/CPMEdata_merged/CPME_raw_merged.csv"
# 清洗后新文件的保存路径（与原始文件同文件夹，自动生成）
cleaned_save_path = os.path.dirname(raw_merged_path)
new_cleaned_file = os.path.join(cleaned_save_path, "CPME_cleaned_after_modal.csv")

# 检查原始文件是否存在
if not os.path.exists(raw_merged_path):
    print(f"❌ 原始文件不存在！请确认路径：{raw_merged_path}")
    exit()


# ---------------------- 2. 读取原始整合数据 ----------------------
try:
    # 用utf-8-sig编码读取，避免中文乱码
    df_raw = pd.read_csv(raw_merged_path, encoding="utf-8-sig")
    print(f"✅ 成功读取原始整合文件：{raw_merged_path}")
    print(f"原始数据总样本数：{len(df_raw)}")
    print(f"原始数据包含列：{df_raw.columns.tolist()}")
    print(f"原始MBTI类型覆盖数：{df_raw['mbti_label'].nunique()}（共16类）\n")
except Exception as e:
    print(f"❌ 读取原始文件失败：{str(e)}")
    exit()


# ---------------------- 3. 分模态清洗：文本数据（posts → cleaned_posts） ----------------------
def clean_text_modal(text):
    """文本模态专用清洗函数：针对posts列去噪"""
    # 1. 处理空值（无文本内容）
    if pd.isna(text):
        return None
    text = str(text).strip()
    # 2. 过滤过短文本（<10字符，可根据需求调整阈值，如改为8/12）
    if len(text) < 10:
        return None
    # 3. 去除乱码和特殊符号（只保留中文、英文、数字、空格）
    # 正则表达式：匹配非中英文、非数字、非空格的字符，替换为空
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", "", text)
    # 4. 去除多余空格（连续多个空格→单个空格）
    text = re.sub(r"\s+", " ", text).strip()
    # 5. 过滤广告/无意义文本（可根据数据补充关键词，如“微商”“刷单”）
    ad_keywords = ["推广", "扫码", "广告", "代购", "兼职", "引流", "刷单", "微商"]
    if any(keyword in text for keyword in ad_keywords):
        return None
    return text

# 应用文本清洗函数，生成清洗后的文本列
df_raw["cleaned_posts"] = df_raw["posts"].apply(clean_text_modal)
# 删除无有效清洗文本的样本
df_after_text = df_raw.dropna(subset=["cleaned_posts"]).reset_index(drop=True)

# 文本清洗结果统计
text_deleted = len(df_raw) - len(df_after_text)
print(f"📝 文本模态清洗结果：")
print(f"   - 原始样本数：{len(df_raw)}")
print(f"   - 清洗后样本数：{len(df_after_text)}")
print(f"   - 因文本空值/过短/广告删除样本数：{text_deleted}")
print(f"   - 文本清洗保留率：{len(df_after_text)/len(df_raw)*100:.1f}%\n")


# ---------------------- 4. 分模态清洗：情绪值数据（angry/fear等6列） ----------------------
# 定义情绪值列（固定为6类，与原始数据一致）
emotion_cols = ["angry", "fear", "happy", "neutral", "sad", "surprise"]

# 情绪值清洗步骤：
# 步骤1：删除情绪值有缺失的样本
df_no_missing = df_after_text.dropna(subset=emotion_cols).reset_index(drop=True)
# 步骤2：删除情绪值超出0-1区间的异常样本（情绪值应为概率/强度，需在0-1内）
df_after_emotion = df_no_missing[
    (df_no_missing[emotion_cols] >= 0).all(axis=1) &  # 所有情绪值≥0
    (df_no_missing[emotion_cols] <= 1).all(axis=1)   # 所有情绪值≤1
].reset_index(drop=True)

# 情绪值清洗结果统计
emotion_deleted = len(df_after_text) - len(df_after_emotion)
missing_deleted = len(df_after_text) - len(df_no_missing)  # 因缺失删除的样本数
abnormal_deleted = len(df_no_missing) - len(df_after_emotion)  # 因数值异常删除的样本数
print(f"😠 情绪值模态清洗结果：")
print(f"   - 文本清洗后样本数：{len(df_after_text)}")
print(f"   - 情绪值清洗后样本数：{len(df_after_emotion)}")
print(f"   - 总删除样本数：{emotion_deleted}（缺失值：{missing_deleted}个，数值异常：{abnormal_deleted}个）")
print(f"   - 情绪值清洗保留率：{len(df_after_emotion)/len(df_after_text)*100:.1f}%\n")


# ---------------------- 5. 保存清洗后的新文件（只保留建模核心列） ----------------------
# 核心列：清洗后文本 + 6类情绪值 + MBTI标签（删除冗余列如source_csv、posts原始列）
core_columns = ["cleaned_posts", "angry", "fear", "happy", "neutral", "sad", "surprise", "mbti_label"]
df_final_cleaned = df_after_emotion[core_columns].copy()

# 写入新文件
df_final_cleaned.to_csv(
    new_cleaned_file,
    index=False,  # 不保存索引列（避免冗余）
    encoding="utf-8-sig"  # 防止中文乱码
)

print(f"💾 清洗后新文件已保存至：{new_cleaned_file}")
print(f"   - 新文件包含列：{core_columns}")
print(f"   - 新文件总样本数：{len(df_final_cleaned)}")
print(f"   - 整体清洗保留率（相对于原始数据）：{len(df_final_cleaned)/len(df_raw)*100:.1f}%\n")


# ---------------------- 6. 最终清洗结果：MBTI类型分布（验证数据均衡性） ----------------------
mbti_distribution = df_final_cleaned["mbti_label"].value_counts().sort_index()
print(f"📊 最终清洗数据的MBTI类型分布：")
for mbti_type, count in mbti_distribution.items():
    percentage = count / len(df_final_cleaned) * 100
    print(f"   - {mbti_type}：{count}个样本（{percentage:.1f}%）")

# 检查是否存在极端不平衡（某类样本占比<1%或>10%，可后续建模时调整）
min_mbti = mbti_distribution.min()
max_mbti = mbti_distribution.max()
min_type = mbti_distribution.idxmin()
max_type = mbti_distribution.idxmax()
print(f"\n⚠️ MBTI分布提醒：")
print(f"   - 样本数最少的类型：{min_type}（{min_mbti}个，{min_mbti/len(df_final_cleaned)*100:.1f}%）")
print(f"   - 样本数最多的类型：{max_type}（{max_mbti}个，{max_mbti/len(df_final_cleaned)*100:.1f}%）")
if max_mbti / min_mbti > 5:
    print(f"   - 注意：部分MBTI类型样本不平衡（最大/最小>5倍），后续建模建议用SMOTE过采样或欠采样优化！")