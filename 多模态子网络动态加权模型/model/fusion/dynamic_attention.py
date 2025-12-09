import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicAttentionFusion(nn.Module):
    """
    动态注意力融合模块（MFM）：
    为三个预测头的输出分配动态权重，权重由注意力网络根据预测结果自适应生成
    """
    def __init__(self, num_classes=16, hidden_dim=32):
        """
        :param num_classes: 预测类别数（MBTI为16类）
        :param hidden_dim: 注意力网络中间层维度
        """
        super().__init__()
        # 注意力打分网络：输入三个预测头的拼接结果，输出3个权重（对应三个预测头）
        self.attention_network = nn.Sequential(
            nn.Linear(num_classes * 3, hidden_dim),  # 输入：3个预测头的输出拼接（16*3=48维）
            nn.ReLU(),  # 非线性激活
            nn.Dropout(0.1),  # 防止过拟合
            nn.Linear(hidden_dim, 3)  # 输出3个权重（对应Head1/Head2/Head3）
        )

    def forward(self, pred1, pred2, pred3):
        """
        前向传播：计算动态权重并融合三个预测头的输出
        :param pred1: 预测头1的输出（Head1，shape: [batch_size, num_classes]）
        :param pred2: 预测头2的输出（Head2，shape: [batch_size, num_classes]）
        :param pred3: 预测头3的输出（Head3，shape: [batch_size, num_classes]）
        :return: 融合后的预测结果（shape: [batch_size, num_classes]）和权重（shape: [batch_size, 3]）
        """
        # 1. 拼接三个预测头的输出，作为注意力网络的输入
        combined_preds = torch.cat([pred1, pred2, pred3], dim=1)  # shape: [batch_size, 3*num_classes]

        # 2. 注意力网络计算权重（未归一化）
        raw_weights = self.attention_network(combined_preds)  # shape: [batch_size, 3]

        # 3. 权重归一化（Softmax确保权重和为1）
        attention_weights = F.softmax(raw_weights, dim=1)  # shape: [batch_size, 3]，每行和为1

        # 4. 加权融合三个预测头的输出
        # 权重扩展维度：[batch_size, 3] → [batch_size, 3, 1]，方便与预测结果相乘
        expanded_weights = attention_weights.unsqueeze(2)  # shape: [batch_size, 3, 1]
        # 预测头输出堆叠：[batch_size, 3, num_classes]
        stacked_preds = torch.stack([pred1, pred2, pred3], dim=1)  # shape: [batch_size, 3, num_classes]
        # 加权求和：权重 × 对应预测头输出，再沿第1维求和
        fused_pred = torch.sum(expanded_weights * stacked_preds, dim=1)  # shape: [batch_size, num_classes]

        return fused_pred, attention_weights