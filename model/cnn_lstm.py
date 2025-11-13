import torch.nn as nn
import torch


class CNN_LSTM_Model(nn.Module):
    def __init__(self, cnn_model, hidden_dim=256, num_classes=2, lstm_layers=1, drop_prob=0.2):
        super().__init__()
        
        # 预训练的CNN (这里用ResNet-18) 经过全局平均池化后，维度为B*T, 512, 1, 1
        self.cnn_model = nn.Sequential(*list(cnn_model.children())[:-1])  # 移除ResNet的最后全连接层和分类层
        
        # LSTM部分
        self.lstm = nn.LSTM(cnn_model.fc.in_features, hidden_size=hidden_dim, num_layers=lstm_layers, batch_first=True, dropout=drop_prob)
        self.norm = nn.LayerNorm(hidden_dim)
        # 分类头
        self.fc = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        B, T, C, H, W = x.size()  # 8, 20, 3, 224, 224
        x = x.view(B * T, C, H, W)  # (B*T, C, H, W)  160, 3, 224, 224
        features = self.cnn_model(x)  # (B*T, cnn_feat_dim, 1, 1)  160, 2048, 1, 1
        features = features.view(B, T, -1)  # (B, T, cnn_feat_dim)  8, 20, 2048
        
        # LSTM处理
        lstm_out, _ = self.lstm(features)  # (B, T, H)  8, 20, 256
        lstm_out = self.norm(lstm_out)
        # 取最后一个时间步的输出
        last_out = lstm_out[:, -1, :]  # (B, H)  # 8, 256
        
        # 分类
        output = self.fc(last_out)
        return output 
        