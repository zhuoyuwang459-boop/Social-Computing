import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# 导入模型组件
from model.subnet.bilstm_a import BiLSTMA
from model.subnet.dnn_b import DNNB
from model.subnet.dnn_ab import DNNAB
from model.heads.head1 import Head1
from model.heads.head2 import Head2
from model.heads.head3 import Head3
from model.fusion.dynamic_attention import DynamicAttentionFusion
from model.trainer import Trainer


# ---------------------- 1. 数据准备：加载预处理好的分块数据 ----------------------
class MBTIDataset(Dataset):
    def __init__(self, texts, emotions, labels, vocab):
        self.texts = texts
        self.emotions = emotions
        self.labels = labels
        self.vocab = vocab
        self.max_seq_len = 50  # 文本最大长度（可调整）

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 文本转词索引（A数据）
        text = self.texts[idx].split()  # 假设已分词
        text_ids = [self.vocab.get(word, 1) for word in text[:self.max_seq_len]]  # <UNK>索引1
        # 填充到固定长度
        if len(text_ids) < self.max_seq_len:
            text_ids += [0] * (self.max_seq_len - len(text_ids))  # <PAD>索引0
        text_ids = torch.tensor(text_ids, dtype=torch.long)

        # 情绪值（B数据）
        emotion = torch.tensor(self.emotions[idx], dtype=torch.float32)

        # 标签
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return {"text": text_ids, "emotion": emotion, "label": label}


# 加载预训练词向量
def load_pretrained_embeddings(embedding_path, vocab, embed_dim=300):
    vocab_size = len(vocab)
    embedding_matrix = np.random.normal(0, 0.01, size=(vocab_size, embed_dim))
    matched = 0

    with open(embedding_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="加载预训练词向量"):
            line = line.strip().split()
            if len(line) != embed_dim + 1:
                continue
            word, vec = line[0], np.array(line[1:], dtype=np.float32)
            if word in vocab:
                embedding_matrix[vocab[word]] = vec
                matched += 1

    print(f"预训练词向量匹配完成：{matched}/{vocab_size} 个词匹配成功")
    return embedding_matrix


# 加载单份数据文件（train/test/val）
def load_single_data(file_path):
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    texts = df["cleaned_posts"].tolist()
    emotions = df[["angry", "fear", "happy", "neutral", "sad", "surprise"]].values
    labels = df["mbti_label"].tolist()
    return texts, emotions, labels


# 主数据加载函数（统一构建词表和标签编码器）
def load_all_data(train_path, val_path, test_path, embedding_path=None):
    # 1. 加载三个数据集
    train_texts, train_emo, train_labels = load_single_data(train_path)
    val_texts, val_emo, val_labels = load_single_data(val_path)
    test_texts, test_emo, test_labels = load_single_data(test_path)

    # 2. 标签编码（用训练集的标签拟合编码器，保证一致性）
    le = LabelEncoder()
    train_labels = le.fit_transform(train_labels)  # 拟合训练集标签
    val_labels = le.transform(val_labels)          # 转换验证集标签
    test_labels = le.transform(test_labels)        # 转换测试集标签

    # 3. 构建词表（用所有数据的文本，保证覆盖全面）
    all_texts = train_texts + val_texts + test_texts
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for text in all_texts:
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab)

    # 4. 加载预训练词向量（如果提供）
    pretrained_embeds = None
    if embedding_path is not None:
        pretrained_embeds = load_pretrained_embeddings(
            embedding_path=embedding_path,
            vocab=vocab,
            embed_dim=300
        )

    return (
        (train_texts, train_emo, train_labels),
        (val_texts, val_emo, val_labels),
        (test_texts, test_emo, test_labels),
        vocab, le, pretrained_embeds
    )


# ---------------------- 2. 模型组装 ----------------------
class MainModel(torch.nn.Module):
    def __init__(self, vocab_size, pretrained_embeds=None):
        super().__init__()
        # 子网络A（BiLSTM）
        self.net_a = BiLSTMA(
            vocab_size=vocab_size,
            embed_dim=300 if pretrained_embeds is not None else 128,
            hidden_dim=256,
            pretrained_embeds=pretrained_embeds
        )
        # 子网络B（DNN）
        self.net_b = DNNB(input_dim=6, hidden_dim1=128, hidden_dim2=64)
        # 子网络AB（DNN）
        self.net_ab = DNNAB(
            input_dim_a=self.net_a.hidden_dim,
            input_dim_b=self.net_b.hidden_dim
        )

        # 预测头
        self.head1 = Head1(input_dim=self.net_a.hidden_dim, num_classes=16)
        self.head2 = Head2(input_dim=self.net_b.hidden_dim, num_classes=16)
        self.head3 = Head3(
            input_dim=self.net_ab.out_features,  # 使用DNNAB的out_features属性
            num_classes=16
        )
        # 动态融合
        self.fusion = DynamicAttentionFusion(num_classes=16)

    def forward(self, x_a, x_b, prev_decision=None):
        feat_a = self.net_a(x_a, prev_decision)
        feat_b = self.net_b(x_b, prev_decision)
        feat_ab = self.net_ab(self.net_a, self.net_b, prev_decision)

        pred1 = self.head1(feat_a)
        pred2 = self.head2(feat_b)
        pred3 = self.head3(feat_ab)

        fused_pred, weights = self.fusion(pred1, pred2, pred3)
        return fused_pred, pred1, pred2, pred3, weights


# ---------------------- 3. 主流程 ----------------------
if __name__ == "__main__":
    # 配置
    train_path = "./CPMEdata_merged/split_data/train.csv"
    val_path = "./CPMEdata_merged/split_data/val.csv"
    test_path = "./CPMEdata_merged/split_data/test.csv"
    embedding_path ="./sgns.weibo.word/sgns.weibo.word"  # 不用则设为None
    batch_size = 32
    epochs = 1
    num_iterations = 2
    lr = 2e-5

    # 1. 加载所有数据（已划分好的train/val/test）
    (train_texts, train_emo, train_labels), \
    (val_texts, val_emo, val_labels), \
    (test_texts, test_emo, test_labels), \
    vocab, le, pretrained_embeds = load_all_data(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        embedding_path=embedding_path
    )
    # ---------------------- 核心修改：只保留1条训练数据 ----------------------
    # 切片取第一条数据（索引0）
    train_texts = train_texts[:1]
    train_emo = train_emo[:1]  # numpy数组切片
    train_labels = train_labels[:1]  # numpy数组切片
    # -------------------------------------------------

    # 2. 创建数据集和数据加载器
    train_dataset = MBTIDataset(train_texts, train_emo, train_labels, vocab)
    val_dataset = MBTIDataset(val_texts, val_emo, val_labels, vocab)
    test_dataset = MBTIDataset(test_texts, test_emo, test_labels, vocab)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 3. 初始化模型
    model = MainModel(
        vocab_size=len(vocab),
        pretrained_embeds=pretrained_embeds
    )

    # 4. 初始化训练器
    trainer = Trainer(model, num_iterations=num_iterations, lr=lr)

    # 5. 训练与验证
    best_val_acc = 0.0
    for epoch in range(epochs):
        print(f"\n===== Epoch {epoch + 1}/{epochs} =====")
        # 训练
        train_metrics = trainer.train_epoch(train_loader)
        print(f"【训练集】损失: {train_metrics['loss']:.4f} | 准确率: {train_metrics['acc']:.4f} | F1: {train_metrics['f1']:.4f}")

        # 验证
        val_metrics = trainer.evaluate(val_loader)
        print(f"【验证集】损失: {val_metrics['loss']:.4f} | 准确率: {val_metrics['acc']:.4f} | F1: {val_metrics['f1']:.4f}")

        # 保存最优模型（基于验证集）
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            trainer.save_best_model("best_model.pth")
            print(f"已保存最优模型（验证集准确率：{best_val_acc:.4f}）")

    # 6. 测试集评估（用最优模型）
    print("\n===== 测试集最终评估 =====")
    trainer.load_model("best_model.pth")
    test_metrics = trainer.evaluate(test_loader)
    print(f"【测试集】损失: {test_metrics['loss']:.4f} | 准确率: {test_metrics['acc']:.4f} | F1: {test_metrics['f1']:.4f}")
    print("测试集详细分类报告:\n", test_metrics["report"])

    print("\n所有流程完成！")