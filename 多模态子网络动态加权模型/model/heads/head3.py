import torch
import torch.nn as nn

class Head3(nn.Module):
    def __init__(self, input_dim, num_classes=16):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)  # 子网络AB的输出→预测结果