from sklearn.model_selection import train_test_split
import pandas as pd
import os

# 读取去重后的最终数据
final_data_path = "E:/社会计算/CPMEdata_merged/CPME_final_model_data.csv"
df = pd.read_csv(final_data_path, encoding="utf-8-sig")

# 第一步：划分“训练集（70%）”和“临时集（30%）”
train_df, temp_df = train_test_split(
    df, test_size=0.3, random_state=42, stratify=df["mbti_label"]  # stratify保证分层
)

# 第二步：划分“验证集（20%总占比）”和“测试集（10%总占比）”
val_df, test_df = train_test_split(
    temp_df, test_size=1/3, random_state=42, stratify=temp_df["mbti_label"]  # 30%的1/3=10%总占比
)

# 保存3个数据集
save_dir = "E:/社会计算/CPMEdata_merged/split_data"
os.makedirs(save_dir, exist_ok=True)
train_df.to_csv(f"{save_dir}/train.csv", index=False, encoding="utf-8-sig")
val_df.to_csv(f"{save_dir}/val.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(f"{save_dir}/test.csv", index=False, encoding="utf-8-sig")

# 输出划分结果
print(f"✅ 数据集划分完成（总样本数：{len(df)}）：")
print(f"   - 训练集：{len(train_df)}个（70.0%），MBTI分布示例：\n{train_df['mbti_label'].value_counts(normalize=True).round(3)*100}")
print(f"   - 验证集：{len(val_df)}个（20.0%），MBTI分布示例：\n{val_df['mbti_label'].value_counts(normalize=True).round(3)*100}")
print(f"   - 测试集：{len(test_df)}个（10.0%），MBTI分布示例：\n{test_df['mbti_label'].value_counts(normalize=True).round(3)*100}")
print(f"   - 3个数据集保存至：{save_dir}")