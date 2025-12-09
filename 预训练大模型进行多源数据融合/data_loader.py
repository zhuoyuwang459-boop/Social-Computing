import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import jieba
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_stopwords(stopword_path):
    """加载停用词（需提前准备stopwords.txt）"""
    with open(stopword_path, "r", encoding="utf-8") as f:
        stopwords = set([line.strip() for line in f.readlines() if line.strip()])
    print(f"✅ 加载停用词 {len(stopwords)} 个")
    return stopwords

def chinese_tokenize(text, stopwords):
    """中文分词+过滤（停用词、数字、标点）"""
    if not isinstance(text, str):
        text = str(text)
    words = jieba.lcut(text.strip(), cut_all=False)
    words = [word for word in words if word not in stopwords
             and len(word) > 0
             and not word.isdigit()
             and word.strip() not in "，。！？；：""''（）【】、"]
    return " ".join(words) if words else ""

class MBTIDataset(Dataset):
    """MBTI数据集类（文本+情绪特征）"""
    def __init__(self, df, tokenizer, max_seq_len, emotion_cols, stopwords, scaler=None, is_train=True):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.emotion_cols = emotion_cols
        self.stopwords = stopwords
        self.is_train = is_train
        self.scaler = scaler

        # MBTI标签映射（16类）
        self.label_map = {
            'ENFJ': 0, 'ENFP': 1, 'ENTJ': 2, 'ENTP': 3,
            'ESFJ': 4, 'ESFP': 5, 'ESTJ': 6, 'ESTP': 7,
            'INFJ': 8, 'INFP': 9, 'INTJ': 10, 'INTP': 11,
            'ISFJ': 12, 'ISFP': 13, 'ISTJ': 14, 'ISTP': 15
        }

        # 文本预处理
        self.texts = self.df["cleaned_posts"].astype(str).tolist()
        self.texts = [chinese_tokenize(text, stopwords) for text in tqdm(self.texts, desc="文本分词")]

        # 情绪特征+标签提取
        self.emotion_features = self.df[emotion_cols].values
        self.labels = self.df["mbti_label"].map(self.label_map).tolist()

        # 过滤无效样本（空文本/无效标签）
        valid_idx = [i for i, (label, text) in enumerate(zip(self.labels, self.texts))
                     if label != -1 and len(text.strip()) > 0]
        self.texts = [self.texts[i] for i in valid_idx]
        self.emotion_features = self.emotion_features[valid_idx]
        self.labels = [self.labels[i] for i in valid_idx]

        # 情绪特征标准化（训练集拟合，验证/测试集复用）
        if self.is_train:
            self.scaler = StandardScaler()
            self.emotion_features = self.scaler.fit_transform(self.emotion_features)
        else:
            self.emotion_features = self.scaler.transform(self.emotion_features)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        emotion = self.emotion_features[idx]
        label = self.labels[idx]

        # BERT编码（padding/truncation/特殊token）
        tokenized = self.tokenizer(
            text, max_length=self.max_seq_len, padding='max_length',
            truncation=True, add_special_tokens=True
        )

        return {
            'input_ids': torch.tensor(tokenized['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(tokenized['attention_mask'], dtype=torch.long),
            'token_type_ids': torch.tensor(tokenized['token_type_ids'], dtype=torch.long),
            'emotion': torch.tensor(emotion, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long)
        }

def load_data(csv_path, tokenizer, max_seq_len, emotion_cols, stopwords, scaler=None, is_train=True):
    """加载单数据集（训练/验证/测试）"""
    df = pd.read_csv(csv_path)
    dataset = MBTIDataset(df, tokenizer, max_seq_len, emotion_cols, stopwords, scaler, is_train)
    return dataset, (dataset.scaler if is_train else scaler)