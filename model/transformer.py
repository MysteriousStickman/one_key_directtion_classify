import torch
import torch.nn as nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torchvision import models 


class FFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)


class MHA(nn.Module):
    def __init__(self, d_model=512, n_head=8, dim_head=64, dropout=0.0):
        super().__init__()

        inner_dim = dim_head * n_head
        self.qkv = nn.Linear(d_model, inner_dim * 3)
        self.heads = n_head
        self.normal = nn.LayerNorm(d_model)
        self.softmax = nn.Softmax(-1)

        self.scale = dim_head ** -0.5
        self.drop = nn.Dropout(dropout)

        proj_out = not (n_head == 1 and dim_head == d_model)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, d_model),
            nn.Dropout(dropout)
        ) if proj_out else nn.Identity()


    def forward(self, x):
        # x: [b, seq_len, d_model]
        x = self.normal(x)
        qkv = self.qkv(x).chunk(3, dim=-1)  # tuple: [b, seq_len, inner_dim]
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)  # [b, heads, seq_len, d]
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [b, heads, seq_len, seq_len]
        attn = self.softmax(dots)
        attn = self.drop(attn)  # [b, heads, seq_len, seq_len]
        out = torch.matmul(attn, v)  # [b, heads, seq_len, d_h]
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)



class VITClass(nn.Module):
    def __init__(self, cnn_model_name='resnet50', cls_num=2, pool='cls',
                 d_model=512, max_seq_len: int=200, 
                 encoder_layers: int=6, n_head=8, dim_head=64, d_ff=2048, dropout=0.2):
        super().__init__()
        cnn_model = None
        if cnn_model_name == "resnet50":
            cnn_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(cnn_model.children())[:-1])  # 移除最后一层分类头，保存全局平均池化

        self.proj = nn.Linear(cnn_model.fc.in_features, d_model)
        self.pool = pool

        # 可学习位置编码
        self.pos_enc = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)

        # cls_token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.encoder = Encoder(n_head, d_model, dim_head, d_ff, encoder_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, cls_num)
        )


    def forward(self, x):
        B, T, C, H, W = x.size()
        x = rearrange(x, 'b t c h w -> (b t) c h w')
        features = self.backbone(x)  # b*t, cnn_model.fc.in_features, 1, 1
        features = rearrange(features, '(b t) f_model 1 1 -> b t f_model', b=B)  # b, t, cnn_model.fc.in_features
        proj = self.proj(features)  # [b, t, d_model]
        cls_token = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)  # [b, 1, d_model]
        x = torch.cat((cls_token, proj), dim=1)  # [b, t+1, d_model]
        x = x + self.pos_enc[:, :T + 1, :]
        x = self.dropout(x)
        x = self.encoder(x)  # [b, t+1, d_model]
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]  # [b, d_model]
        x = self.mlp(x)
        return x
    

class Encoder(nn.Module):
    """
    输入[b, t, d_model]
    """
    def __init__(self, n_head, d_model, dim_head, d_ff, encoder_layers, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(encoder_layers):
            self.layers.append(nn.ModuleList([
                MHA(d_model=d_model, n_head=n_head, dim_head=dim_head, dropout=dropout),
                FFN(d_model=d_model, d_ff=d_ff, dropout=dropout)]
                )
            )
    
    def forward(self, x):
        for attn, ffn in self.layers:
            x = attn(x) + x
            x = ffn(x) + x
        
        return x
        