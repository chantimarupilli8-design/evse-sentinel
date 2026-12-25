import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = [
    "Normal Traffic",
    "DoS Flood",
    "Data Tampering",
    "Unauthorized Access",
    "Malware Activity",
]

FEATURE_NAMES = [
    "Flow Packets/s", "Fwd Packet Len Max", "Bwd Packet Len Mean", "Flow Duration",
    "Flow Bytes/s", "SYN Flag Count", "ACK Flag Count", "PSH Flag Count",
    "Init Win Bytes Fwd", "Active Mean", "Idle Mean", "Subflow Fwd Bytes",
    "OCPP Payload Entropy", "Avg Packet Size", "Down/Up Ratio",
    "Packet Length Std", "Flow IAT Mean"
]


class FTTransformer(nn.Module):
    def __init__(self, num_features: int = 17, num_classes: int = 5, d_model: int = 64, nhead: int = 4, num_layers: int = 3):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model

        # Feature tokenizer: projects each scalar feature into a d_model token
        self.feature_weights = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(num_features, d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor):
        # x shape: (batch_size, num_features)
        batch_size = x.size(0)
        tokens = x.unsqueeze(-1) * self.feature_weights.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        seq = torch.cat([cls_tokens, tokens], dim=1)  # (B, 1 + F, d_model)

        encoded = self.transformer(seq)
        cls_out = self.norm(encoded[:, 0, :])
        logits = self.head(cls_out)

        # Compute [CLS]-to-feature cosine salience for XAI
        feat_out = encoded[:, 1:, :]
        salience = F.softmax(torch.bmm(feat_out, cls_out.unsqueeze(-1)).squeeze(-1), dim=-1)
        return logits, salience


def load_model() -> FTTransformer:
    model = FTTransformer(num_features=17, num_classes=5, d_model=64, nhead=4, num_layers=3)
    model.eval()
    return model
