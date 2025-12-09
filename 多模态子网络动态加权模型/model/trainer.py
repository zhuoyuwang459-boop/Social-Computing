import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report


class Trainer:
    def __init__(self, model, num_iterations=2, lr=5e-5, weight_decay=1e-4, 
                 device="cuda" if torch.cuda.is_available() else "cpu", class_weights=None):
        self.model = model.to(device)
        self.device = device
        self.num_iterations = num_iterations
        self.best_acc = 0.0

        # 加权交叉熵（处理样本不平衡）
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            self.criterion = nn.CrossEntropyLoss()

        # 带权重衰减的Adam（防止过拟合，加速收敛）
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay  # L2正则化，抑制冗余参数
        )

        # 修复：移除低版本PyTorch不支持的 verbose=True 参数
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',  # 基于验证集loss（越小越好）
            factor=0.5,  # 学习率变为原来的50%
            patience=3,  # 3个epoch无改善则降学习率
            # verbose=True,  # 注释掉：低版本PyTorch不支持
            min_lr=1e-6  # 最小学习率（避免过低导致不收敛）
        )

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in tqdm(train_loader, desc="训练批次"):
            x_a = batch["text"].to(self.device)
            x_b = batch["emotion"].to(self.device)
            labels = batch["label"].to(self.device)
            self.optimizer.zero_grad()

            prev_decision = None
            iter_losses = []

            for iter in range(self.num_iterations):
                # 利用所有预测头（pred1/pred2/pred3）的辅助损失
                fused_pred, pred1, pred2, pred3, _ = self.model(x_a, x_b, prev_decision)
                # 主损失（融合预测）+ 辅助损失（单个子网络预测，提升特征提取）
                loss_main = self.criterion(fused_pred, labels)
                loss_aux = (self.criterion(pred1, labels) + self.criterion(pred2, labels) + self.criterion(pred3, labels)) / 3
                total_iter_loss = loss_main + 0.3 * loss_aux  # 辅助损失权重0.3（平衡主/辅）
                iter_losses.append(total_iter_loss)

                # 更新决策值（概率形式，更贴合反馈逻辑）
                prev_decision = torch.softmax(fused_pred, dim=1).detach()

            avg_loss = torch.mean(torch.stack(iter_losses))
            avg_loss.backward()
            self.optimizer.step()  # 参数更新

            total_loss += avg_loss.item()
            final_pred = torch.argmax(fused_pred, dim=1).cpu().numpy()
            all_preds.extend(final_pred)
            all_labels.extend(labels.cpu().numpy())

        # 计算训练指标
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        report = classification_report(
            all_labels, all_preds,
            labels=list(range(16)),
            target_names=[f"Type_{i}" for i in range(16)],
            zero_division=0
        )

        return {
            "loss": total_loss / len(train_loader),
            "acc": acc,
            "f1": f1,
            "report": report
        }

    def evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="评估批次"):
                x_a = batch["text"].to(self.device)
                x_b = batch["emotion"].to(self.device)
                labels = batch["label"].to(self.device)

                prev_decision = None
                iter_losses = []

                for iter in range(self.num_iterations):
                    outputs = self.model(x_a, x_b, prev_decision)
                    fused_pred = outputs["fused_pred"]
                    loss = self.criterion(fused_pred, labels)
                    iter_losses.append(loss)
                    prev_decision = torch.softmax(fused_pred, dim=1)

                avg_loss = torch.mean(torch.stack(iter_losses))
                total_loss += avg_loss.item()
                final_pred = torch.argmax(fused_pred, dim=1).cpu().numpy()
                all_preds.extend(final_pred)
                all_labels.extend(labels.cpu().numpy())

        # 计算评估指标
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        report = classification_report(
            all_labels, all_preds,
            labels=list(range(16)),
            target_names=[f"Type_{i}" for i in range(16)],
            zero_division=0
        )

        # 更新学习率调度器（基于验证集loss）
        self.scheduler.step(total_loss / len(val_loader))

        return {
            "loss": total_loss / len(val_loader),
            "acc": acc,
            "f1": f1,
            "report": report
        }

    def save_best_model(self, save_path):
        # 处理多GPU（DataParallel）情况
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        torch.save(model_to_save.state_dict(), save_path)
        print(f"已保存最优模型至：{save_path}")

    def load_model(self, load_path):
        model_to_load = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_load.load_state_dict(torch.load(load_path, map_location=self.device))
        print(f"已加载模型权重：{load_path}")