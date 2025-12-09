import torch
import torch.nn as nn


class BiLSTMA(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_dim=256, pretrained_embeds=None):
        super().__init__()
        # 词嵌入层
        if pretrained_embeds is not None:
            self.embedding = nn.Embedding.from_pretrained(
                torch.tensor(pretrained_embeds, dtype=torch.float32),
                freeze=False,
                padding_idx=0
            )
            embed_dim = pretrained_embeds.shape[1]  # 获取实际嵌入维度
        else:
            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embed_dim,
                padding_idx=0
            )

        # LSTM输入维度 = 嵌入维度 + 决策值维度（16）
        self.lstm_input_size = embed_dim + 16  # 固定为拼接后的总维度

        # 双层双向LSTM
        self.lstm1 = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=hidden_dim,
            bidirectional=True,
            batch_first=True
        )
        self.lstm2 = nn.LSTM(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            bidirectional=True,
            batch_first=True
        )
        self.hidden_dim = hidden_dim * 2
        self.dropout = nn.Dropout(0.1)
        print(f"BiLSTMA初始化完成：双层双向LSTM，输出维度={self.hidden_dim}")

    def forward(self, x, prev_decision=None):
        # 词嵌入处理
        x_embed = self.embedding(x)  # [batch_size, seq_len, embed_dim]

        # prev_decision处理
        batch_size, seq_len = x_embed.shape[0], x_embed.shape[1]
        if prev_decision is None:
            # 生成全零虚拟决策值（与x同设备）
            prev_decision = torch.zeros(batch_size, 16, device=x_embed.device)

        # 扩展维度并与词嵌入拼接
        prev_decision_expanded = prev_decision.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, seq_len, 16]
        x_concat = torch.cat([x_embed, prev_decision_expanded], dim=2)  # [batch, seq_len, embed_dim+16]

        # 验证拼接后维度是否匹配LSTM输入要求（保留逻辑，去掉打印）
        if x_concat.shape[2] != self.lstm_input_size:
            raise ValueError(f"拼接维度错误！预期 {self.lstm_input_size}，实际 {x_concat.shape[2]}")

        # LSTM层处理
        out1, _ = self.lstm1(x_concat)
        out1 = self.dropout(out1)

        out2, _ = self.lstm2(out1)
        out2 = self.dropout(out2)

        # 取最后一个时间步的特征
        final_feat = out2[:, -1, :]
        self.second_layer_feat = final_feat  # 保存中间特征

        return final_feat