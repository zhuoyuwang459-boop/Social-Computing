import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import warnings  # 新增：抑制警告
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report
import data_loader
import model

# -------------------------- 关闭无关日志和警告 --------------------------
logging.set_verbosity_error()
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
plt.switch_backend('Agg')
warnings.filterwarnings('ignore')  # 新增：抑制所有警告（包括字体警告）

# -------------------------- 核心配置参数 --------------------------
class Config:
    local_bert_path = "./bert-base-chinese"
    train_csv_path = "./CPMEdata_merged/split_data/train.csv"
    val_csv_path = "./CPMEdata_merged/split_data/val.csv"
    test_csv_path = "./CPMEdata_merged/split_data/test.csv"
    best_model_path = "./EmoFuse-BERT-MBTI_best.pth"
    stopword_path = os.path.join(os.getcwd(), "stopwords.txt")
    fig_save_dir = "./train_plots"
    if not os.path.exists(fig_save_dir):
        os.makedirs(fig_save_dir)

    num_classes = 16
    emotion_cols = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
    max_seq_len = 128
    dropout = 0.4
    freeze_bert_layers = 8

    batch_size = 32
    lr = 1e-5
    weight_decay = 5e-4
    epochs = 30
    warmup_ratio = 0.1
    patience = 5
    device = "cuda" if torch.cuda.is_available() else "cpu"

config = Config()

# -------------------------- 训练评估类 --------------------------
class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader, config, label_map):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.label_map = label_map

        self.optimizer = optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay, eps=1e-8
        )
        total_steps = len(train_loader) * config.epochs
        warmup_steps = int(total_steps * config.warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        self.criterion = nn.CrossEntropyLoss()
        self.best_acc = 0.0
        self.best_f1_macro = 0.0
        self.early_stop_counter = 0

        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for batch in tqdm(self.train_loader, desc="训练"):
            batch = {k: v.to(self.config.device) for k, v in batch.items()}
            labels = batch.pop('label')

            self.optimizer.zero_grad()
            logits = self.model(** batch)
            loss = self.criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        metrics = {
            "loss": total_loss / len(self.train_loader),
            "acc": accuracy_score(all_labels, all_preds),
            "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0)
        }

        self.train_losses.append(metrics["loss"])
        self.train_accs.append(metrics["acc"])

        return metrics

    def validate(self):
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="验证"):
                batch = {k: v.to(self.config.device) for k, v in batch.items()}
                labels = batch.pop('label')
                logits = self.model(**batch)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        loss = total_loss / len(self.val_loader)

        self.val_losses.append(loss)
        self.val_accs.append(acc)

        if acc > self.best_acc or (acc == self.best_acc and f1_macro > self.best_f1_macro):
            self.best_acc = acc
            self.best_f1_macro = f1_macro
            torch.save(self.model.state_dict(), self.config.best_model_path)
            print(f"📥 保存最优模型：准确率{acc:.4f} | Macro-F1{f1_macro:.4f}")
            self.early_stop_counter = 0
        else:
            self.early_stop_counter += 1
            print(f"⚠️  验证集指标未提升，早停计数：{self.early_stop_counter}/{self.config.patience}")

        return {"loss": loss, "acc": acc, "f1_macro": f1_macro}

    # 修复：将中文标签改为英文，避免字体问题
    def plot_metrics(self):
        epochs = range(1, len(self.train_losses) + 1)

        plt.figure(figsize=(12, 5))
        # 损失曲线（中文→英文）
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_losses, label="Train Loss", marker='o', color='blue')
        plt.plot(epochs, self.val_losses, label="Val Loss", marker='s', color='red')
        plt.title("Train/Validation Loss Curve", fontsize=12)
        plt.xlabel("Epoch", fontsize=10)
        plt.ylabel("Loss", fontsize=10)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.grid(linestyle='--', alpha=0.7)
        plt.legend()

        # 准确率曲线（中文→英文）
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.train_accs, label="Train Accuracy", marker='o', color='blue')
        plt.plot(epochs, self.val_accs, label="Val Accuracy", marker='s', color='red')
        plt.title("Train/Validation Accuracy Curve", fontsize=12)
        plt.xlabel("Epoch", fontsize=10)
        plt.ylabel("Accuracy", fontsize=10)
        plt.ylim(0, 1.0)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.grid(linestyle='--', alpha=0.7)
        plt.legend()

        plt.tight_layout()
        fig_path = os.path.join(config.fig_save_dir, "loss_acc_curve.png")
        plt.savefig(fig_path, dpi=300)
        print(f"\n📊 Loss and Accuracy curves saved to: {fig_path}")  # 英文提示
        plt.close()

    def test(self):
        print("\n===== 开始测试（加载最优模型）=====")
        self.model.load_state_dict(torch.load(self.config.best_model_path))
        self.model.eval()

        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="测试"):
                batch = {k: v.to(self.config.device) for k, v in batch.items()}
                labels = batch.pop('label')
                logits = self.model(** batch)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        loss = total_loss / len(self.test_loader)

        label_names = list(self.label_map.keys())
        print("\n测试集分类报告：")
        print(classification_report(
            all_labels, all_preds, labels=list(range(16)),
            target_names=label_names, zero_division=0
        ))

        print(f"\n【测试集最终结果】")
        print(f"损失：{loss:.4f} | 准确率：{acc:.4f} | Macro-F1：{f1_macro:.4f} | Weighted-F1：{f1_weighted:.4f}")

        return {"loss": loss, "acc": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}

    def check_early_stop(self):
        return self.early_stop_counter >= self.config.patience

# -------------------------- 主函数 --------------------------
def main():
    print("===== 初始化依赖组件 =====")
    stopwords = data_loader.load_stopwords(config.stopword_path)
    tokenizer = BertTokenizer.from_pretrained(
        config.local_bert_path, local_files_only=True, vocab_file=os.path.join(config.local_bert_path, "vocab.txt")
    )
    print("✅ 停用词和分词器加载完成")

    print("\n===== 加载数据集 =====")
    train_dataset, scaler = data_loader.load_data(
        config.train_csv_path, tokenizer, config.max_seq_len, config.emotion_cols, stopwords, is_train=True
    )
    val_dataset, _ = data_loader.load_data(
        config.val_csv_path, tokenizer, config.max_seq_len, config.emotion_cols, stopwords, scaler=scaler, is_train=False
    )
    test_dataset, _ = data_loader.load_data(
        config.test_csv_path, tokenizer, config.max_seq_len, config.emotion_cols, stopwords, scaler=scaler, is_train=False
    )

    pin_memory = config.device == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size*2, shuffle=False, num_workers=0, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size*2, shuffle=False, num_workers=0, pin_memory=pin_memory
    )
    print(f"✅ 数据集加载完成：训练集{len(train_dataset)}条 | 验证集{len(val_dataset)}条 | 测试集{len(test_dataset)}条")

    print("\n===== 初始化模型 =====")
    emo_fuse_bert = model.EmoFuseBERTMBTI(
        local_bert_path=config.local_bert_path,
        num_classes=config.num_classes,
        emotion_dim=len(config.emotion_cols),
        dropout=config.dropout,
        freeze_bert_layers=config.freeze_bert_layers
    )
    print(f"模型总参数：{sum(p.numel() for p in emo_fuse_bert.parameters()):,}")
    print(f"可训练参数：{sum(p.numel() for p in emo_fuse_bert.parameters() if p.requires_grad):,}")
    print(f"训练设备：{config.device}")

    print("\n===== 开始训练 =====")
    trainer = Trainer(
        model=emo_fuse_bert,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        label_map=train_dataset.label_map
    )

    for epoch in range(config.epochs):
        print(f"\n===== Epoch {epoch+1}/{config.epochs} =====")
        train_metrics = trainer.train_epoch()
        print(f"【训练集】损失：{train_metrics['loss']:.4f} | 准确率：{train_metrics['acc']:.4f} | Macro-F1：{train_metrics['f1_macro']:.4f}")
        val_metrics = trainer.validate()
        print(f"【验证集】损失：{val_metrics['loss']:.4f} | 准确率：{val_metrics['acc']:.4f} | Macro-F1：{val_metrics['f1_macro']:.4f}")
        if trainer.check_early_stop():
            print(f"\n⚠️  早停触发！最优验证集准确率：{trainer.best_acc:.4f}")
            break

    trainer.plot_metrics()
    trainer.test()

if __name__ == "__main__":
    main()