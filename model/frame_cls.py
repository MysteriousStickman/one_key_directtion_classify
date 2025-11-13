import torch.nn as nn
from torchvision import models


class VideoFrameClassifier(nn.Module):
    def __init__(self, num_classes=2, drop_prob=0.2):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # 预训练的CNN (这里用ResNet-18)
        self.backbone = nn.Sequential(*list(net.children())[:-1])  # 移除ResNet的最后全连接层和分类层
        
        # 分类头
        self.fc = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(net.fc.in_features, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)  # (B, c, 1, 1)  8, 512, 1, 1
        features = features.view(x.size(0), 512)
        # 分类
        output = self.fc(features)
        return output 
    
if __name__ == "__main__":
    import torch
    video_frame_model = VideoFrameClassifier(num_classes=2)
    frame_input = torch.randn(8, 3, 224, 224)
    frame_output = video_frame_model(frame_input)
    print("运动状态分类输出:", frame_output.shape)  # [8, 3]