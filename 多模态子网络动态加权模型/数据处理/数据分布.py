import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.colors import LinearSegmentedColormap

# ---------------------- 1. 配置路径（去重后的最终数据文件） ----------------------
final_data_path = "E:/社会计算/CPMEdata_merged/CPME_final_model_data.csv"

# 检查文件是否存在
if not os.path.exists(final_data_path):
    raise FileNotFoundError(f"❌ 去重后的数据文件不存在，请检查路径：{final_data_path}")

# ---------------------- 2. 读取数据并计算百分比 ----------------------
df = pd.read_csv(final_data_path, encoding="utf-8-sig")
mbti_counts = df["mbti_label"].value_counts().sort_index()  # 按类型排序
total_samples = mbti_counts.sum()  # 总样本数
mbti_percent = (mbti_counts / total_samples) * 100  # 转换为百分比（保留2位小数）

print(f"✅ 读取去重后数据：{final_data_path}")
print(f"去重后总样本数：{total_samples}")
print(f"MBTI类型百分比分布：\n{mbti_percent.round(2)}")

# ---------------------- 3. 修复字体配置（解决中文显示问题） ----------------------
plt.style.use("seaborn-v0_8-ticks")
# 只保留系统大概率存在的中文字体（移除可能缺失的字体）
plt.rcParams["font.family"] = ["SimHei", "Arial Unicode MS"]  # 优先黑体，次选兼容字体
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
plt.rcParams["figure.dpi"] = 300  # 高清分辨率
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10

# 蓝色渐变配色（16种，从浅到深）
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(mbti_percent)))

# ---------------------- 4. 绘制百分比条形图 ----------------------
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制条形图（y轴为百分比）
bars = ax.bar(
    mbti_percent.index,
    mbti_percent.values,
    color=colors,
    edgecolor="black",
    linewidth=0.8
)

# 每个条形上方标注百分比（保留1位小数）
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2.,
        height + 0.05,  # 距离条形顶部的距离
        f"{height:.1f}%",  # 显示百分比
        ha="center", va="bottom", fontsize=8
    )

# 设置坐标轴和标题
ax.set_xlabel("MBTI类型", labelpad=10)
ax.set_ylabel("占总样本的百分比（%）", labelpad=10)
ax.set_title("最终样本的MBTI类型百分比分布", pad=15)
ax.set_xticks(range(len(mbti_percent)))
ax.set_xticklabels(mbti_percent.index, rotation=45, ha="right")  # x轴标签旋转防重叠

# y轴范围：根据数据调整（你的数据在6.2%-6.3%，范围设5.5-6.5更聚焦）
ax.set_ylim(5.5, 6.5)

# 添加横向网格线
ax.yaxis.grid(True, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)

# 添加统计说明（底部注释）
min_pct = mbti_percent.min()
max_pct = mbti_percent.max()
pct_range = max_pct - min_pct  # 百分比差异（越小越均衡）
plt.figtext(
    0.5, -0.05,
    f"总样本数：{total_samples} | 最小占比（{mbti_percent.idxmin()}）：{min_pct:.2f}% | 最大占比（{mbti_percent.idxmax()}）：{max_pct:.2f}% | 占比差异：{pct_range:.2f}%",
    ha="center", fontsize=9, bbox=dict(facecolor="white", alpha=0.8, pad=5)
)

plt.tight_layout()

# ---------------------- 5. 保存图片 ----------------------
save_path = "E:/社会计算/MBTI_final_percent_distribution.png"
plt.savefig(save_path, bbox_inches="tight")
print(f"✅ 图片已保存至：{save_path}")

# 显示图片
plt.show()