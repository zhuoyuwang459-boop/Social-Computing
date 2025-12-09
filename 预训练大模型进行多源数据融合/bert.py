import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from transformers.utils import logging
import os
import shutil
from huggingface_hub import snapshot_download
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
import jieba
import jieba.analyse
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# -------------------------- 关闭无关日志 --------------------------
logging.set_verbosity_error()
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# -------------------------- 配置参数 --------------------------
class Config:
    bert_official_name = "bert-base-chinese"
    local_bert_path = os.path.join(os.getcwd(), "bert-base-chinese")
    num_classes = 16
    emotion_cols = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
    hidden_dim = 768
    dropout = 0.3
    freeze_bert_layers = 6

    batch_size = 8  # CPU环境建议设为4，加快速度
    lr = 2e-5
    weight_decay = 1e-4
    epochs = 30
    warmup_ratio = 0.1
    patience = 8
    max_seq_len = 128
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 数据路径
    train_csv_path = "E:/社会计算/CPMEdata_merged/split_data/train.csv"
    val_csv_path = "E:/社会计算/CPMEdata_merged/split_data/val.csv"
    test_csv_path = "E:/社会计算/CPMEdata_merged/split_data/test.csv"
    save_path = "E:/社会计算/bert_base_mbti_best.pth"
    use_auto_val = False

    # 中文分词配置
    use_jieba = True
    use_stopword = True
    stopword_path = os.path.join(os.getcwd(), "stopwords.txt")
    jieba_dict_path = None

config = Config()

# -------------------------- 加载停用词 --------------------------
def load_stopwords(stopword_path):
    if not os.path.exists(stopword_path):
        print(f"⚠️  未找到停用词文件：{stopword_path}，创建默认停用词库")
        default_stopwords = {
            "的", "了", "是", "在", "有", "我", "他", "她", "它", "我们", "你们", "他们",
            "这", "那", "哪", "什么", "怎么", "为什么", "和", "与", "或", "都", "也", "还",
            "就", "才", "但", "而", "如果", "因为", "所以", "虽然", "但是", "不仅", "而且",
            "啊", "哦", "呢", "吗", "吧", "呀", "哟", "嗯", "哼", "哈", "嘿", "喂"
        }
        with open(stopword_path, "w", encoding="utf-8") as f:
            f.write("\n".join(default_stopwords))
        return default_stopwords
    else:
        with open(stopword_path, "r", encoding="utf-8") as f:
            stopwords = set([line.strip() for line in f.readlines() if line.strip()])
        print(f"✅ 加载停用词 {len(stopwords)} 个")
        return stopwords

stopwords = load_stopwords(config.stopword_path) if config.use_stopword else set()

# -------------------------- 初始化jieba --------------------------
if config.use_jieba and config.jieba_dict_path:
    if os.path.exists(config.jieba_dict_path):
        jieba.load_userdict(config.jieba_dict_path)
        print(f"✅ 加载自定义jieba词典：{config.jieba_dict_path}")
    else:
        print(f"⚠️  未找到自定义词典：{config.jieba_dict_path}，使用默认词典")

# -------------------------- 中文分词函数 --------------------------
def chinese_tokenize(text):
    if not isinstance(text, str):
        text = str(text)
    if config.use_jieba:
        words = jieba.lcut(text.strip(), cut_all=False)
        if config.use_stopword:
            words = [word for word in words if word not in stopwords and len(word) > 0]
        words = [word for word in words if not word.isdigit() and not word.strip() in "，。！？；：""''（）【】、"]
        # 将词列表拼接成字符串（避免Tokenizer处理列表时的维度问题）
        return " ".join(words) if words else ""
    else:
        return text.strip()

# -------------------------- 模型下载函数 --------------------------
def download_bert_to_local(official_name, local_path):
    local_path = os.path.abspath(local_path)
    critical_files = ["config.json", "pytorch_model.bin", "vocab.txt"]
    local_model_exists = all([os.path.exists(os.path.join(local_path, f)) for f in critical_files])
    if local_model_exists:
        print(f"✅ 本地已存在完整模型，直接使用：{local_path}")
        return local_path

    if not os.path.exists(local_path):
        try:
            os.makedirs(local_path, exist_ok=True)
            print(f"✅ 成功创建本地目录：{local_path}")
        except PermissionError:
            print(f"❌ 目录创建失败！无权限访问：{local_path}")
            raise PermissionError("请以管理员身份运行，或选择有写入权限的目录")

    print(f"📥 尝试自动下载模型：{official_name}")
    try:
        cache_dir = snapshot_download(
            repo_id=official_name,
            ignore_patterns=["*.bin.index.json", "*.md5", "*.gitattributes", "*.txt"]
        )
        print(f"✅ 模型下载到缓存：{cache_dir}")
    except Exception as e:
        print(f"❌ 自动下载失败！错误：{str(e)}")
        print("\n🔥 推荐手动下载（100%成功）：")
        print("步骤1：访问模型地址 → https://huggingface.co/bert-base-chinese")
        print("步骤2：点击右侧「Files and versions」")
        print("步骤3：下载以下3个核心文件：")
        print("  - config.json")
        print("  - pytorch_model.bin")
        print("  - vocab.txt")
        print(f"步骤4：将3个文件放入本地目录 → {local_path}")
        print("步骤5：重新运行代码（会直接加载本地文件）")
        raise RuntimeError("自动下载失败，请按上述步骤手动下载")

    for file_name in critical_files:
        src_path = os.path.join(cache_dir, file_name)
        dst_path = os.path.join(local_path, file_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"📤 复制文件：{file_name} → {local_path}")
        else:
            raise FileNotFoundError(f"❌ 缓存中缺失核心文件：{file_name}")

    print(f"✅ 模型文件已保存到本地：{local_path}")
    return local_path

# -------------------------- 数据集类（核心修复）--------------------------
class MBTIDataset(Dataset):
    def __init__(self, df, tokenizer, max_seq_len, scaler=None, is_train=True):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.is_train = is_train
        self.scaler = scaler

        self.label_map = {
            'ENFJ': 0, 'ENFP': 1, 'ENTJ': 2, 'ENTP': 3,
            'ESFJ': 4, 'ESFP': 5, 'ESTJ': 6, 'ESTP': 7,
            'INFJ': 8, 'INFP': 9, 'INTJ': 10, 'INTP': 11,
            'ISFJ': 12, 'ISFP': 13, 'ISTJ': 14, 'ISTP': 15
        }

        self.texts = self.df["cleaned_posts"].astype(str).tolist()
        print("正在进行中文分词...")
        self.texts = [chinese_tokenize(text) for text in tqdm(self.texts, desc="分词进度")]

        self.emotion_features = self.df[config.emotion_cols].values
        self.labels = self.df["mbti_label"].map(self.label_map).tolist()

        # 过滤无效标签和空文本
        valid_idx = []
        for i, (label, text) in enumerate(zip(self.labels, self.texts)):
            if label != -1 and len(text.strip()) > 0:
                valid_idx.append(i)
        self.texts = [self.texts[i] for i in valid_idx]
        self.emotion_features = self.emotion_features[valid_idx]
        self.labels = [self.labels[i] for i in valid_idx]

        # 情绪特征标准化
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

        # 核心修复：去掉 return_tensors='pt'，直接返回list，再转换为tensor
        tokenized = self.tokenizer(
            text,
            max_length=self.max_seq_len,
            padding='max_length',
            truncation=True,
            add_special_tokens=True  # 强制添加[CLS]和[SEP]（确保长度一致）
        )

        # 将list转换为tensor（单个样本，维度为[max_seq_len]）
        input_ids = torch.tensor(tokenized['input_ids'], dtype=torch.long)
        attention_mask = torch.tensor(tokenized['attention_mask'], dtype=torch.long)
        token_type_ids = torch.tensor(tokenized['token_type_ids'], dtype=torch.long)
        emotion = torch.tensor(emotion, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'emotion': emotion,
            'label': label
        }

# -------------------------- 核心模型 --------------------------
class BertEmotionMBTI(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        critical_files = ["config.json", "pytorch_model.bin", "vocab.txt"]
        local_model_exists = all([os.path.exists(os.path.join(config.local_bert_path, f)) for f in critical_files])

        if not local_model_exists:
            print(f"❌ 本地模型不完整，尝试下载/手动配置...")
            config.local_bert_path = download_bert_to_local(config.bert_official_name, config.local_bert_path)
        else:
            print(f"✅ 本地模型完整，从本地加载：{config.local_bert_path}")

        self.bert = BertModel.from_pretrained(
            config.local_bert_path,
            return_dict=True,
            local_files_only=True,
            low_cpu_mem_usage=True
        )

        for i, (name, param) in enumerate(self.bert.named_parameters()):
            if 'encoder.layer.' in name:
                layer_idx = int(name.split('.')[2])
                if layer_idx < config.freeze_bert_layers:
                    param.requires_grad = False

        self.fusion_dim = config.hidden_dim + len(config.emotion_cols)
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(256, config.num_classes)
        )

        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask, token_type_ids, emotion):
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        text_feat = bert_output.last_hidden_state[:, 0, :]  # [batch_size, hidden_dim]
        fused_feat = torch.cat([text_feat, emotion], dim=1)  # [batch_size, hidden_dim + 6]
        logits = self.classifier(fused_feat)  # [batch_size, num_classes]
        return logits

# -------------------------- 训练与评估类 --------------------------
class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader, config, label_map):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.label_map = label_map

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            eps=1e-8
        )

        total_steps = len(train_loader) * config.epochs
        warmup_steps = int(total_steps * config.warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        self.criterion = nn.CrossEntropyLoss()
        self.best_acc = 0.0
        self.best_f1_macro = 0.0
        self.early_stop_counter = 0
        self.best_model_weights = None

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in tqdm(self.train_loader, desc="训练批次"):
            # 将batch数据移到设备上
            input_ids = batch['input_ids'].to(self.config.device)
            attention_mask = batch['attention_mask'].to(self.config.device)
            token_type_ids = batch['token_type_ids'].to(self.config.device)
            emotion = batch['emotion'].to(self.config.device)
            labels = batch['label'].to(self.config.device)

            self.optimizer.zero_grad()
            logits = self.model(input_ids, attention_mask, token_type_ids, emotion)
            loss = self.criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": acc,
            "f1_weighted": f1_weighted,
            "f1_macro": f1_macro
        }

    def evaluate(self, loader, is_test=False):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(loader, desc="评估批次"):
                input_ids = batch['input_ids'].to(self.config.device)
                attention_mask = batch['attention_mask'].to(self.config.device)
                token_type_ids = batch['token_type_ids'].to(self.config.device)
                emotion = batch['emotion'].to(self.config.device)
                labels = batch['label'].to(self.config.device)

                logits = self.model(input_ids, attention_mask, token_type_ids, emotion)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        if is_test:
            label_names = list(self.label_map.keys())
            print("\n测试集分类报告：")
            print(classification_report(
                all_labels, all_preds,
                labels=list(range(16)),
                target_names=label_names,
                zero_division=0
            ))

        if not is_test:
            if acc > self.best_acc or (acc == self.best_acc and f1_macro > self.best_f1_macro):
                self.best_acc = acc
                self.best_f1_macro = f1_macro
                self.best_model_weights = self.model.state_dict().copy()
                torch.save(self.best_model_weights, self.config.save_path)
                print(f"已保存最优模型（准确率：{acc:.4f}，Macro-F1：{f1_macro:.4f}）")
            else:
                self.early_stop_counter += 1
                print(f"验证集指标未提升，早停计数器：{self.early_stop_counter}/{self.config.patience}")

        return {
            "loss": total_loss / len(loader),
            "acc": acc,
            "f1_weighted": f1_weighted,
            "f1_macro": f1_macro
        }

    def check_early_stop(self):
        return self.early_stop_counter >= self.config.patience

# -------------------------- 主函数（优化DataLoader参数）--------------------------
def main():
    # 1. 加载分词器
    critical_files = ["config.json", "vocab.txt"]
    local_tokenizer_exists = all([os.path.exists(os.path.join(config.local_bert_path, f)) for f in critical_files])

    if not local_tokenizer_exists:
        print(f"❌ 本地分词器不完整，开始处理模型文件...")
        try:
            config.local_bert_path = download_bert_to_local(config.bert_official_name, config.local_bert_path)
        except Exception as e:
            print(f"❌ 模型文件处理失败：{str(e)}")
            return
    else:
        print(f"✅ 本地分词器完整，从本地加载：{config.local_bert_path}")

    # 加载分词器
    try:
        tokenizer = BertTokenizer.from_pretrained(
            config.local_bert_path,
            local_files_only=True,
            vocab_file=os.path.join(config.local_bert_path, "vocab.txt")
        )
        print("✅ 分词器加载成功！")
    except Exception as e:
        print(f"❌ 分词器加载失败：{str(e)}")
        print("💡 检查：bert-base-chinese 目录下是否存在 vocab.txt 文件")
        return

    # 2. 加载数据集
    print("\n加载CSV数据集...")
    try:
        train_df = pd.read_csv(config.train_csv_path)
        test_df = pd.read_csv(config.test_csv_path)
    except FileNotFoundError as e:
        print(f"❌ 数据集未找到：{str(e)}")
        return

    if config.use_auto_val:
        train_df, val_df = train_test_split(
            train_df, test_size=0.2, random_state=42, stratify=train_df["mbti_label"]
        )
        print(f"自动划分：训练集{len(train_df)}条，验证集{len(val_df)}条")
    else:
        try:
            val_df = pd.read_csv(config.val_csv_path)
            print(f"加载独立验证集：{len(val_df)}条")
        except FileNotFoundError as e:
            print(f"❌ 验证集未找到：{str(e)}")
            print("💡 建议：将 use_auto_val 设为 True 自动划分")
            return

    # 3. 创建DataLoader（核心优化：CPU环境下禁用pin_memory）
    train_dataset = MBTIDataset(train_df, tokenizer, config.max_seq_len, is_train=True)
    val_dataset = MBTIDataset(val_df, tokenizer, config.max_seq_len, scaler=train_dataset.scaler, is_train=False)
    test_dataset = MBTIDataset(test_df, tokenizer, config.max_seq_len, scaler=train_dataset.scaler, is_train=False)

    # 根据设备设置pin_memory（CPU禁用，GPU启用）
    pin_memory = config.device == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin_memory
    )
    print(f"✅ 数据集加载成功！训练集{len(train_dataset)}条，验证集{len(val_dataset)}条，测试集{len(test_dataset)}条")

    # 4. 初始化模型
    print("\n初始化BERT模型...")
    try:
        model = BertEmotionMBTI(config)
    except Exception as e:
        print(f"❌ 模型初始化失败：{str(e)}")
        return
    print(f"模型总参数：{sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数：{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"训练设备：{config.device}（CPU环境建议减小batch_size至4以加快速度）")

    # 5. 训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        label_map=train_dataset.label_map
    )

    print(f"\n开始训练（设备：{config.device}，批次大小：{config.batch_size}）...")
    for epoch in range(config.epochs):
        print(f"\n===== Epoch {epoch + 1}/{config.epochs} =====")
        train_metrics = trainer.train_epoch()
        print(f"【训练集】损失: {train_metrics['loss']:.4f} | 准确率: {train_metrics['acc']:.4f} | "
              f"Weighted-F1: {train_metrics['f1_weighted']:.4f} | Macro-F1: {train_metrics['f1_macro']:.4f}")

        val_metrics = trainer.evaluate(val_loader)
        print(f"【验证集】损失: {val_metrics['loss']:.4f} | 准确率: {val_metrics['acc']:.4f} | "
              f"Weighted-F1: {val_metrics['f1_weighted']:.4f} | Macro-F1: {val_metrics['f1_macro']:.4f}")

        if trainer.check_early_stop():
            print(f"\n早停触发！最优验证集准确率：{trainer.best_acc:.4f}")
            break

    # 6. 测试集评估
    print("\n===== 测试集评估 =====")
    model.load_state_dict(torch.load(config.save_path))
    test_metrics = trainer.evaluate(test_loader, is_test=True)
    print(f"【测试集】准确率: {test_metrics['acc']:.4f} | Weighted-F1: {test_metrics['f1_weighted']:.4f} | "
          f"Macro-F1: {test_metrics['f1_macro']:.4f}")

if __name__ == "__main__":
    main()