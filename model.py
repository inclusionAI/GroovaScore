from einops import rearrange
import numpy as np
import torch
import torch.nn as nn


class Generator(nn.Module):

    def __init__(
        self,
        in_features=1024,
        ffd_hidden_size=4096,
        num_classes=5,
        attn_layer_num=4,
    ):
        super().__init__()

        self.attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=in_features,
                    num_heads=8,
                    dropout=0.2,
                    batch_first=True,
                )
                for _ in range(attn_layer_num)
            ]
        )

        self.ffd = nn.Sequential(
            nn.Linear(in_features, ffd_hidden_size),
            nn.ReLU(),
            nn.Linear(ffd_hidden_size, in_features),
        )

        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(in_features * 2, num_classes)
        self.proj = nn.Tanh()

    def forward(self, ssl_feature, mask=None):
        ssl_feature = self.ffd(ssl_feature)
        tmp_ssl_feature = ssl_feature

        key_padding_mask = (mask == 0) if mask is not None else None

        for attn in self.attn:
            attn_out, _ = attn(
                tmp_ssl_feature,
                tmp_ssl_feature,
                tmp_ssl_feature,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            tmp_ssl_feature = tmp_ssl_feature + self.dropout(attn_out)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            valid_lengths = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            mean_pool = (tmp_ssl_feature * mask_expanded).sum(dim=1) / valid_lengths

            masked_orig_feat = ssl_feature.masked_fill(mask_expanded == 0, -1e9)
            max_pool = torch.max(masked_orig_feat, dim=1)[0]
        else:
            mean_pool = torch.mean(tmp_ssl_feature, dim=1)
            max_pool = torch.max(ssl_feature, dim=1)[0]

        pooled_feature = self.dropout(torch.cat([mean_pool, max_pool], dim=1))
        x = self.fc(pooled_feature)
        x = self.proj(x) * 2.0 + 3.0
        return x

    
