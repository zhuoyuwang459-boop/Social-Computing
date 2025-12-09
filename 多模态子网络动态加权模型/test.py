import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm
from common import (
    load_single_data, MBTIDataset, MainModel, load_vocab_label_encoder
)
from sklearn.metrics import accuracy_score, f1_score

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# ---------------------- 模型评估函数 ----------------------
def evaluate_model(model, dataloader, device="cpu"):
    """评估模型在测试集上的性能（准确率、F1值）"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="评估模型性能"):
            text = batch["text"].to(device)
            emotion = batch["emotion"].to(device)
            labels = batch["label"].cpu().numpy()

            # 前向传播（获取最终预测）
            outputs = model(text, emotion)
            fused_pred = outputs["fused_pred"]  # 最终预测结果
            preds = torch.argmax(fused_pred, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)

    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    print(f"\n【测试集性能】准确率: {acc:.4f} | F1值: {f1:.4f}")
    return acc, f1


# ---------------------- 数据源重要性分析（含融合特征） ----------------------
def analyze_data_source_importance(model, dataloader, device="cpu"):
    """分析文本、情绪、融合特征三者的重要性（权重+激活强度）"""
    model.eval()
    # 存储三个特征源的权重和激活强度
    total_weights = []  # [样本数, 3]：文本(pred1)、情绪(pred2)、融合特征(pred3)的权重
    total_text_strength = []  # 文本子网络(net_a)输出强度
    total_emo_strength = []  # 情绪子网络(net_b)输出强度
    total_fusion_strength = []  # 融合子网络(net_ab)输出强度（新增）

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="分析数据源重要性"):
            text = batch["text"].to(device)
            emotion = batch["emotion"].to(device)

            # 前向传播，获取所有可解释性数据
            outputs = model(text, emotion)

            # 1. 融合权重（含三个特征源）
            batch_weights = outputs["weights"].cpu().numpy()  # 形状：[batch_size, 3]
            total_weights.append(batch_weights)

            # 2. 激活强度（含三个特征源）
            total_text_strength.append(outputs["text_strength"])  # 文本特征强度
            total_emo_strength.append(outputs["emo_strength"])  # 情绪特征强度
            total_fusion_strength.append(outputs["fusion_strength"])  # 融合特征强度（新增）

    # 计算全局统计值
    # 权重占比（三个特征源总和为100%）
    total_weights = np.concatenate(total_weights, axis=0)  # 合并所有样本的权重
    avg_weights = np.mean(total_weights, axis=0)  # 每个特征源的平均权重：[文本, 情绪, 融合]
    total_weight_sum = np.sum(avg_weights)  # 权重总和（理论上应为1.0左右，因softmax归一化）
    text_ratio = avg_weights[0] / total_weight_sum  # 文本权重占比
    emo_ratio = avg_weights[1] / total_weight_sum  # 情绪权重占比
    fusion_ratio = avg_weights[2] / total_weight_sum  # 融合特征权重占比（新增）

    # 激活强度（三个特征源的平均L2范数）
    avg_text_strength = np.mean(total_text_strength)
    avg_emo_strength = np.mean(total_emo_strength)
    avg_fusion_strength = np.mean(total_fusion_strength)  # 融合特征平均强度（新增）

    # 可视化：左右两图（权重占比+激活强度，均含三个特征源）
    plt.figure(figsize=(12, 5))

    # 子图1：三个特征源的权重占比
    plt.subplot(1, 2, 1)
    plt.bar(
        ["文本特征", "情绪特征", "融合特征"],
        [text_ratio, emo_ratio, fusion_ratio],
        color=["#1f77b4", "#ff7f0e", "#9467bd"]  # 三种颜色区分
    )
    plt.title("文本 vs 情绪 vs 融合特征 权重占比")
    plt.ylabel("平均权重占比（总和=100%）")
    plt.ylim(0, 1)
    # 显示百分比
    for i, v in enumerate([text_ratio, emo_ratio, fusion_ratio]):
        plt.text(i, v + 0.05, f"{v:.2%}", ha="center")

    # 子图2：三个特征源的激活强度
    plt.subplot(1, 2, 2)
    plt.bar(
        ["文本特征", "情绪特征", "融合特征"],
        [avg_text_strength, avg_emo_strength, avg_fusion_strength],
        color=["#2ca02c", "#d62728", "#8c564b"]  # 三种颜色区分
    )
    plt.title("文本 vs 情绪 vs 融合特征 激活强度")
    plt.ylabel("平均L2范数（越高越活跃）")
    # 显示具体值
    for i, v in enumerate([avg_text_strength, avg_emo_strength, avg_fusion_strength]):
        plt.text(i, v + 0.1, f"{v:.2f}", ha="center")

    plt.tight_layout()
    plt.savefig("test_data_source_importance_with_fusion.png", dpi=300)
    plt.show()

    # 打印完整分析结果
    print("\n===== 数据源重要性分析（含融合特征） =====")
    print(f"文本特征权重占比：{text_ratio:.2%}")
    print(f"情绪特征权重占比：{emo_ratio:.2%}")
    print(f"融合特征权重占比：{fusion_ratio:.2%}")  # 新增
    print(f"文本特征平均激活强度：{avg_text_strength:.4f}")
    print(f"情绪特征平均激活强度：{avg_emo_strength:.4f}")
    print(f"融合特征平均激活强度：{avg_fusion_strength:.4f}")  # 新增
    print("可视化结果已保存为：test_data_source_importance_with_fusion.png")


# ---------------------- 主测试逻辑 ----------------------
def main():
    # 路径配置（与训练脚本对应）
    test_path = "./CPMEdata_merged/split_data/test.csv"
    model_path = "best_model.pth"  # 训练好的最优模型
    batch_size = 16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备：{device}")

    # 1. 加载词表和标签编码器
    vocab, le = load_vocab_label_encoder()
    print(f"词表大小：{len(vocab)}，标签类别：{len(le.classes_)}")

    # 2. 加载测试数据
    test_texts, test_emo, test_labels_original = load_single_data(test_path)
    # 截取部分测试数据（快速测试用，实际可注释）
    test_texts = test_texts[:100]
    test_emo = test_emo[:100]
    test_labels_original = test_labels_original[:100]

    # 转换标签为数字
    test_labels = le.transform(test_labels_original)

    # 3. 创建测试集加载器
    test_dataset = MBTIDataset(test_texts, test_emo, test_labels, vocab)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    # 4. 加载训练好的模型
    model = MainModel(
        vocab_size=len(vocab),
        embed_dim=300  # 与训练时一致
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"已加载模型：{model_path}")

    # 5. 评估模型性能
    evaluate_model(model, test_loader, device)

    # 6. 分析数据源重要性（含融合特征）
    analyze_data_source_importance(model, test_loader, device)

    print("\n测试及可解释性分析完成！")


if __name__ == "__main__":
    main()