import torch
import torch.nn as nn


class DNNB(nn.Module):
    def __init__(self, input_dim=6, hidden_dim1=128, hidden_dim2=64):
        super().__init__()
        self.fc_input_dim = input_dim + 16  # 6（情绪特征）+16（决策值）=22
        # 定义两层全连接网络
        self.fc1 = nn.Linear(self.fc_input_dim, hidden_dim1)  # 第一层：22→128
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)  # 第二层：128→64
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.hidden_dim = hidden_dim2  # 最终输出维度

        # 保留初始化核心配置提示（简化格式，与其他类一致）
        print(f"\n【DNNB初始化】情绪特征处理网络配置：")
        print(f"  输入维度：原始情绪特征({input_dim}维) + 决策值(16维) → 拼接后{self.fc_input_dim}维")
        print(f"  网络结构：fc1({self.fc_input_dim}→{hidden_dim1}) → ReLU → Dropout → fc2({hidden_dim1}→{hidden_dim2})")

    def forward(self, x, prev_decision=None):
        # prev_decision处理（逻辑不变，去掉打印）
        batch_size = x.shape[0]
        device = x.device
        if prev_decision is None:
            # 生成全零虚拟决策值（与x同设备）
            prev_decision = torch.zeros(batch_size, 16, device=device, dtype=torch.float32)
        else:
            # 强制统一形状和设备（避免潜在错误）
            if not isinstance(prev_decision, torch.Tensor):
                prev_decision = torch.tensor(prev_decision, dtype=torch.float32, device=device)
            prev_decision = prev_decision.view(batch_size, 16).to(device)

        # 特征拼接（加异常捕获，明确错误信息）
        try:
            x_concat = torch.cat([x, prev_decision], dim=1)  # [batch, 22]
        except RuntimeError as e:
            raise RuntimeError(f"情绪特征与决策值拼接失败：x={x.shape}，prev_decision={prev_decision.shape}，错误：{e}")

        # 维度校验（不匹配直接报错，便于排查）
        if x_concat.shape[1] != self.fc1.in_features:
            raise ValueError(f"拼接维度不匹配！拼接后{x_concat.shape[1]}维，fc1要求{self.fc1.in_features}维")

        # 第一层全连接处理
        out1 = self.relu(self.fc1(x_concat))
        out1 = self.dropout(out1)

        # 第二层全连接处理
        out2 = self.relu(self.fc2(out1))
        out2 = self.dropout(out2)

        # 保存第二层特征（供DNNAB融合使用）
        self.second_layer_feat = out2

        return out2