import torch
import torch.nn as nn


class DNNAB(nn.Module):
    def __init__(self, input_dim_a, input_dim_b, hidden_dim=64):
        super().__init__()
        # 融合网络：输入为net_a和net_b的特征拼接
        self.fc = nn.Sequential(
            nn.Linear(input_dim_a + input_dim_b, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.out_features = hidden_dim  # 记录输出维度

        # 保留初始化核心提示（方便确认网络配置）
        print(f"\n【DNNAB初始化】融合网络配置：")
        print(f"  输入特征：net_a({input_dim_a}维) + net_b({input_dim_b}维) → 拼接后{input_dim_a + input_dim_b}维")
        print(f"  输出特征：{hidden_dim}维（全连接+ReLU+Dropout）")

    def forward(self, net_a, net_b, prev_decision=None):
        # 1. 获取子网络的深层特征（融合的原始素材）
        feat_a = net_a.second_layer_feat  # 文本子网络输出
        feat_b = net_b.second_layer_feat  # 情绪子网络输出

        # 2. 特征拼接（核心融合步骤）
        try:
            x_concat = torch.cat([feat_a, feat_b], dim=1)  # 在特征维度拼接
        except RuntimeError as e:
            raise RuntimeError(f"特征拼接失败：feat_a={feat_a.shape}，feat_b={feat_b.shape}，错误：{e}")

        # 3. 校验拼接维度与融合网络匹配性（不匹配直接报错，便于排查）
        if x_concat.shape[1] != self.fc[0].in_features:
            raise ValueError(f"维度不匹配：拼接后{x_concat.shape[1]}维，融合网络要求{self.fc[0].in_features}维")

        # 4. 融合网络处理并输出
        out = self.fc(x_concat)

        return out