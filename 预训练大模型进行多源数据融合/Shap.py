import torch
from captum.attr import IntegratedGradients
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from transformers import BertTokenizer
import data_loader
from train import Config
import os

# ------------------ 配置 ------------------
config = Config()
device = config.device

# ------------------ 设置 matplotlib 字体，支持 Unicode ------------------
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ------------------ 分词器和停用词 ------------------
tokenizer = BertTokenizer.from_pretrained(
    config.local_bert_path,
    local_files_only=True,
    vocab_file=os.path.join(config.local_bert_path, "vocab.txt")
)
stopwords = data_loader.load_stopwords(config.stopword_path)

# ------------------ 数据集 ------------------
train_dataset, scaler = data_loader.load_data(
    config.train_csv_path, tokenizer, config.max_seq_len, config.emotion_cols, stopwords, is_train=True
)
test_dataset, _ = data_loader.load_data(
    config.test_csv_path, tokenizer, config.max_seq_len, config.emotion_cols, stopwords, scaler=scaler, is_train=False
)

# ------------------ 模型 ------------------
from model import EmoFuseBERTMBTI

emo_fuse_bert = EmoFuseBERTMBTI(
    local_bert_path=config.local_bert_path,
    num_classes=config.num_classes,
    emotion_dim=len(config.emotion_cols),
    dropout=config.dropout,
    freeze_bert_layers=config.freeze_bert_layers
)
emo_fuse_bert.load_state_dict(torch.load(config.best_model_path, map_location=device))
emo_fuse_bert.to(device)
emo_fuse_bert.eval()

# ------------------ 输出目录 ------------------
save_dir = "./ig_explanations"
os.makedirs(save_dir, exist_ok=True)

# ------------------ 选择样本 ------------------
sample_count = min(5, len(test_dataset))
sample_indices = np.random.choice(len(test_dataset), sample_count, replace=False)
samples = [test_dataset[i] for i in sample_indices]

# ------------------ Integrated Gradients 归因 ------------------
for i, sample in enumerate(samples):
    print(f"\n=== 样本 {i+1}/{sample_count} ===")

    # 准备输入
    input_ids = sample['input_ids'].unsqueeze(0).to(device)
    attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
    token_type_ids = sample['token_type_ids'].unsqueeze(0).to(device)
    emotion = sample['emotion'].unsqueeze(0).to(device)
    label = sample['label'].item()

    # 获取 embedding
    with torch.no_grad():
        embeddings = emo_fuse_bert.bert.embeddings.word_embeddings(input_ids)

    # forward wrapper: embedding + emotion -> logits
    def forward_from_emb(embeddings_input, emotion_input, attention_mask, token_type_ids):
        bert_out = emo_fuse_bert.bert(
            inputs_embeds=embeddings_input,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        text_feat = bert_out.last_hidden_state[:, 0, :]
        fused_feat = torch.cat([text_feat, emotion_input], dim=1)
        logits = emo_fuse_bert.classifier(fused_feat)
        return logits

    ig = IntegratedGradients(forward_from_emb)

    # 预测标签
    with torch.no_grad():
        logits = emo_fuse_bert(input_ids, attention_mask, token_type_ids, emotion)
        pred_label = torch.argmax(logits, dim=1).item()

    # 计算归因
    attributions = ig.attribute(
        inputs=(embeddings, emotion),
        target=pred_label,
        additional_forward_args=(attention_mask, token_type_ids),
        n_steps=50
    )

    token_attr = attributions[0].squeeze(0).sum(dim=1).detach().cpu().numpy()  # [seq_len]
    emotion_attr = attributions[1].squeeze(0).detach().cpu().numpy()  # [emotion_dim]

    # 计算整体归因强度（绝对值和）
    text_contrib = np.sum(np.abs(token_attr))
    emotion_contrib = np.sum(np.abs(emotion_attr))

    # 绘制文本 vs 情绪归因对比图
    plt.figure(figsize=(4, 4))
    plt.bar(['Text', 'Emotion'], [text_contrib, emotion_contrib], color=['skyblue', 'salmon'])
    plt.ylabel("Integrated Gradients Attribution (abs sum)")
    plt.title(f"Sample {i+1} - Text vs Emotion Contribution")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"sample_{i+1}_text_vs_emotion.png"), dpi=300)
    plt.close()

    print(f"✅ 样本 {i+1} 的文本 vs 情绪归因图已保存")

print("\n🎉 Integrated Gradients 解释完成，结果已保存至 'ig_explanations'")
