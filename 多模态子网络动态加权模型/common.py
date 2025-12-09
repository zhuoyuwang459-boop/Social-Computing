import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import pickle  # 用于保存/加载词表和标签编码器

# 导入模型组件（路径根据实际目录调整）
from model.subnet.bilstm_a import BiLSTMA
from model.subnet.dnn_b import DNNB
from model.subnet.dnn_ab import DNNAB
from model.heads.head1 import Head1
from model.heads.head2 import Head2
from model.heads.head3 import Head3
from model.fusion.dynamic_attention import DynamicAttentionFusion


# ---------------------- 数据集定义 ----------------------
class MBTIDataset(Dataset):
    def __init__(self, texts, emotions, labels, vocab):
        self.texts = texts
        self.emotions = emotions
        self.labels = labels
        self.vocab = vocab
        self.max_seq_len = 50  # 文本最大长度

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 文本转词索引
        text = self.texts[idx].split()
        text_ids = [self.vocab.get(word, 1) for word in text[:self.max_seq_len]]  # <UNK>=1
        if len(text_ids) < self.max_seq_len:
            text_ids += [0] * (self.max_seq_len - len(text_ids))  # <PAD>=0
        text_ids = torch.tensor(text_ids, dtype=torch.long)

        # 情绪特征
        emotion = torch.tensor(self.emotions[idx], dtype=torch.float32)

        # 标签
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return {"text": text_ids, "emotion": emotion, "label": label}


# ---------------------- 数据加载函数 ----------------------
def load_single_data(file_path):
    """加载单个数据集（train/val/test）"""
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    texts = df["cleaned_posts"].tolist()
    emotions = df[["angry", "fear", "happy", "neutral", "sad", "surprise"]].values
    labels = df["mbti_label"].tolist()
    return texts, emotions, labels


def load_pretrained_embeddings(embedding_path, vocab, embed_dim=300):
    """加载预训练词向量"""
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


def save_vocab_label_encoder(vocab, le, save_dir="./"):
    """保存词表和标签编码器（供验证/测试使用）"""
    with open(f"{save_dir}/vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(f"{save_dir}/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    print(f"词表和标签编码器已保存至 {save_dir}")


def load_vocab_label_encoder(load_dir="./"):
    """加载词表和标签编码器（验证/测试时用）"""
    with open(f"{load_dir}/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    with open(f"{load_dir}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    print(f"已从 {load_dir} 加载词表和标签编码器")
    return vocab, le


# ---------------------- 模型定义 ----------------------
class MainModel(torch.nn.Module):
    # 新增 embed_dim 可选参数，允许手动指定嵌入维度
    def __init__(self, vocab_size, pretrained_embeds=None, embed_dim=None):
        super().__init__()
        # 确定嵌入维度：优先使用手动指定的，否则自动推断
        if embed_dim is not None:
            self.embed_dim = embed_dim
        else:
            self.embed_dim = 300 if pretrained_embeds is not None else 128

        # 子网络A（BiLSTM）：使用确定的 embed_dim
        self.net_a = BiLSTMA(
            vocab_size=vocab_size,
            embed_dim=self.embed_dim,  # 关键：使用统一的嵌入维度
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
            input_dim=self.net_ab.out_features,
            num_classes=16
        )
        # 动态融合
        self.fusion = DynamicAttentionFusion(num_classes=16)

    def forward(self, x_a, x_b, prev_decision=None):
        # 1. 文本子网络处理
        feat_a = self.net_a(x_a, prev_decision)  # 文本特征
        # 2. 情绪子网络处理
        feat_b = self.net_b(x_b, prev_decision)  # 情绪特征
        # 3. 融合子网络处理（关键：计算融合特征）
        feat_ab = self.net_ab(self.net_a, self.net_b, prev_decision)  # 融合特征

        # 4. 计算各特征的激活强度（L2范数的平均值）
        text_strength = torch.norm(feat_a, dim=1).mean().item()  # 文本特征强度
        emo_strength = torch.norm(feat_b, dim=1).mean().item()  # 情绪特征强度
        fusion_strength = torch.norm(feat_ab, dim=1).mean().item()  # 融合特征强度（新增）

        # 5. 计算各特征的预测结果
        pred1 = self.head1(feat_a)  # 文本特征的预测
        pred2 = self.head2(feat_b)  # 情绪特征的预测
        pred3 = self.head3(feat_ab)  # 融合特征的预测

        # 6. 融合三个预测结果
        fused_pred, weights = self.fusion(pred1, pred2, pred3)

        # 7. 训练模式 vs 评估模式的返回值区分
        if self.training:
            # 训练时返回损失计算所需的变量
            return fused_pred, pred1, pred2, pred3, weights
        else:
            # 评估时返回完整的可解释性数据（必须包含fusion_strength）
            return {
                "fused_pred": fused_pred,
                "weights": weights,  # 三个特征源的融合权重
                "text_strength": text_strength,
                "emo_strength": emo_strength,
                "fusion_strength": fusion_strength,  # 新增：融合特征强度
                # （可选：其他需要的字段）
            }