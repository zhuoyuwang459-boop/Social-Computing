import torch
from torch.utils.data import DataLoader
from model.trainer import Trainer
from common import (
    load_single_data, MBTIDataset, MainModel, load_vocab_label_encoder
)


def main():
    # 配置参数
    val_path = "./CPMEdata_merged/split_data/val.csv"
    model_path = "best_model.pth"
    batch_size = 1
    embed_dim = 300  # 强制与训练时的嵌入维度一致（关键）

    # 1. 加载词表和标签编码器
    vocab, le = load_vocab_label_encoder()
    print(f"验证时词表大小：{len(vocab)}")

    # 2. 加载验证集数据（10条）
    val_texts, val_emo, val_labels_original = load_single_data(val_path)
    val_texts = val_texts[:10]
    val_emo = val_emo[:10]
    val_labels_original = val_labels_original[:10]
    val_labels = le.transform(val_labels_original)  # 用训练时的编码器转换

    # 3. 创建数据集和加载器
    val_dataset = MBTIDataset(val_texts, val_emo, val_labels, vocab)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0  # 关闭多进程
    )

    # 4. 初始化模型：明确传入embed_dim=300（与训练时一致）
    model = MainModel(
        vocab_size=len(vocab),
        pretrained_embeds=None,  # 模型权重已包含嵌入层参数，无需重复传入预训练向量
        embed_dim=embed_dim  # 关键：强制嵌入维度为300，与训练时匹配
    )

    # 加载模型权重（此时维度完全匹配）
    trainer = Trainer(model)
    trainer.load_model(model_path)

    # 5. 执行验证
    print("\n===== 开始验证 =====")
    val_metrics = trainer.evaluate(val_loader)
    print(f"【验证集】损失: {val_metrics['loss']:.4f} | 准确率: {val_metrics['acc']:.4f} | F1: {val_metrics['f1']:.4f}")
    print("验证集详细分类报告:\n", val_metrics["report"])

    print("\n验证完成！")


if __name__ == "__main__":
    main()