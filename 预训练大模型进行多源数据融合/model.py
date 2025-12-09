import torch
import torch.nn as nn
from transformers import BertModel

class EmoFuseBERTMBTI(nn.Module):
    """情绪特征融合BERT的MBTI分类模型"""
    def __init__(self, local_bert_path, num_classes=16, emotion_dim=6, hidden_dim=768, dropout=0.3, freeze_bert_layers=6):
        super().__init__()
        self.local_bert_path = local_bert_path
        self.num_classes = num_classes
        self.emotion_dim = emotion_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # 加载本地BERT模型（已提前下载）
        self.bert = BertModel.from_pretrained(
            local_bert_path,
            return_dict=True,
            local_files_only=True,
            low_cpu_mem_usage=True
        )

        # 冻结BERT前N层（降低训练成本，保留预训练知识）
        for name, param in self.bert.named_parameters():
            if 'encoder.layer.' in name:
                layer_idx = int(name.split('.')[2])
                if layer_idx < freeze_bert_layers:
                    param.requires_grad = False

        # 融合特征维度（BERT特征+情绪特征）
        self.fusion_dim = hidden_dim + emotion_dim

        # 分类头（特征转换+分类）
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        # 初始化分类头参数（提升训练稳定性）
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask, token_type_ids, emotion):
        """前向传播：特征提取→融合→分类"""
        # BERT提取文本全局特征（取[CLS]向量）
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        text_feat = bert_output.last_hidden_state[:, 0, :]  # [batch_size, 768]

        # 文本特征+情绪特征拼接融合
        fused_feat = torch.cat([text_feat, emotion], dim=1)  # [batch_size, 768+6=774]

        # 分类预测
        logits = self.classifier(fused_feat)  # [batch_size, 16]
        return logits