import torch
from torch.utils.data import DataLoader
from model.trainer import Trainer
from common import (
    load_single_data, load_pretrained_embeddings,
    MBTIDataset, MainModel, save_vocab_label_encoder
)
from sklearn.preprocessing import LabelEncoder
import numpy as np
# 绘图相关库
import matplotlib.pyplot as plt
# 解决服务器无GUI和中文显示问题
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常


def main():
    # 路径配置
    train_path = "./CPMEdata_merged/split_data/train.csv"
    val_path = "./CPMEdata_merged/split_data/val.csv"
    test_path = "./CPMEdata_merged/split_data/test.csv"
    embedding_path = "./sgns.weibo.word/sgns.weibo.word"
    model_save_path = "best_model_full.pth"
    loss_plot_path = "loss_curve.png"  # 损失曲线保存路径
    acc_plot_path = "acc_curve.png"    # 准确率曲线保存路径

    # 6. 收敛优化：调整核心超参数
    batch_size = 100  # 增大批次，提升梯度稳定性
    epochs = 2
    num_iterations = 4  # 增加迭代反馈次数，强化决策引导
    lr = 5e-5  # 提升学习率（Adam最优起步值）
    weight_decay = 1e-4  # 权重衰减，防止过拟合
    patience = 5  # 早停耐心值
    best_val_acc = 0.0
    patience_counter = 0

    # 新增：记录训练/验证指标（用于绘图）
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

    # GPU配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        torch.backends.cudnn.benchmark = True

    # 1. 加载数据集
    print("加载完整数据集...")
    train_texts, train_emo, train_labels = load_single_data(train_path)
    val_texts, val_emo, val_labels = load_single_data(val_path)
    test_texts, test_emo, test_labels = load_single_data(test_path)

    print(f"训练集样本数: {len(train_texts)}")
    print(f"验证集样本数: {len(val_texts)}")
    print(f"测试集样本数: {len(test_texts)}")

    # 2. 标签编码
    all_original_labels = train_labels + val_labels + test_labels
    le = LabelEncoder()
    le.fit(all_original_labels)
    train_labels = le.transform(train_labels)
    val_labels = le.transform(val_labels)

    print(f"标签类别数: {len(le.classes_)}")
    print(f"标签类别: {list(le.classes_)}")

    # 7. 收敛优化：计算类别权重（处理样本不平衡）
    class_counts = np.bincount(train_labels)
    class_weights = torch.FloatTensor(len(class_counts) / class_counts)  # 样本越少，权重越高
    print(f"类别权重: {class_weights.numpy()}")

    # 3. 构建词表
    all_texts = train_texts + val_texts
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for text in all_texts:
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab)
    print(f"词表大小：{len(vocab)}")

    # 4. 保存词表和标签编码器
    save_vocab_label_encoder(vocab, le)
    print("词表和标签编码器已保存")

    # 5. 加载预训练词向量
    pretrained_embeds = None
    if embedding_path is not None:
        print(f"加载预训练词向量: {embedding_path}")
        pretrained_embeds = load_pretrained_embeddings(
            embedding_path=embedding_path,
            vocab=vocab,
            embed_dim=300
        )
        if pretrained_embeds is not None:
            pretrained_embeds = torch.from_numpy(pretrained_embeds).float().to(device)
            print(f"预训练词向量加载成功，维度: {pretrained_embeds.shape}")
            print(f"匹配到的词向量数量: {pretrained_embeds.shape[0]} / {len(vocab)}")
        else:
            print("预训练词向量加载失败，将使用随机初始化")

    # 6. 创建数据集和数据加载器
    train_dataset = MBTIDataset(train_texts, train_emo, train_labels, vocab)
    val_dataset = MBTIDataset(val_texts, val_emo, val_labels, vocab)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size * 2, shuffle=False, num_workers=4, pin_memory=True
    )

    # 7. 初始化模型和训练器（传递类别权重和权重衰减）
    model = MainModel(
        vocab_size=len(vocab),
        pretrained_embeds=pretrained_embeds
    ).to(device)

    # 多GPU支持
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"使用 {torch.cuda.device_count()} 个GPU训练")

    # 初始化Trainer（传入收敛优化参数）
    trainer = Trainer(
        model=model,
        num_iterations=num_iterations,
        lr=lr,
        device=device,
        weight_decay=weight_decay,
        class_weights=class_weights  # 传递类别权重
    )

    # 8. 训练（记录指标+早停）
    print("\n开始完整训练...")
    for epoch in range(epochs):
        print(f"\n===== Epoch {epoch + 1}/{epochs} =====")
        # 训练
        train_metrics = trainer.train_epoch(train_loader)
        print(f"【训练集】损失: {train_metrics['loss']:.4f} | 准确率: {train_metrics['acc']:.4f} | F1: {train_metrics['f1']:.4f}")

        # 验证
        val_metrics = trainer.evaluate(val_loader)
        print(f"【验证集】损失: {val_metrics['loss']:.4f} | 准确率: {val_metrics['acc']:.4f} | F1: {val_metrics['f1']:.4f}")

        # 记录指标（用于绘图）
        train_loss_history.append(train_metrics['loss'])
        val_loss_history.append(val_metrics['loss'])
        train_acc_history.append(train_metrics['acc'])
        val_acc_history.append(val_metrics['acc'])

        # 保存最优模型
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            patience_counter = 0
            trainer.save_best_model(model_save_path)
            print(f"已保存最优模型（验证集准确率：{best_val_acc:.4f}）")
        else:
            patience_counter += 1
            print(f"验证集准确率未提升，早停计数器: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"早停触发！最佳验证集准确率：{best_val_acc:.4f}")
                break

    # 9. 绘制并保存损失曲线
    print("\n绘制训练曲线...")
    # 损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(train_loss_history) + 1), train_loss_history, 
             label='Train Loss', linewidth=2.5, color='#FF6B6B', marker='o', markersize=4)
    plt.plot(range(1, len(val_loss_history) + 1), val_loss_history, 
             label='Validation Loss', linewidth=2.5, color='#4ECDC4', marker='s', markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training & Validation Loss Curve', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
    print(f"损失曲线已保存至: {loss_plot_path}")

    # 准确率曲线（辅助观察收敛）
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(train_acc_history) + 1), train_acc_history, 
             label='Train Accuracy', linewidth=2.5, color='#FF6B6B', marker='o', markersize=4)
    plt.plot(range(1, len(val_acc_history) + 1), val_acc_history, 
             label='Validation Accuracy', linewidth=2.5, color='#4ECDC4', marker='s', markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Training & Validation Accuracy Curve', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=300, bbox_inches='tight')
    print(f"准确率曲线已保存至: {acc_plot_path}")

    print("\n训练完成！")
    print(f"最佳验证集准确率：{best_val_acc:.4f}")
    print(f"最优模型路径：{model_save_path}")


if __name__ == "__main__":
    main()