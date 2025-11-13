from torchvision import models
from .frame_cls import VideoFrameClassifier
from .cnn_lstm import CNN_LSTM_Model
from .transformer import VITClass



def build_model(cnn_model_name, hidden_dim=256, num_classes=2, lstm_layers=1, device="cuda:0"):
    cnn_model = None
    if cnn_model_name == "resnet18":
        cnn_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    if cnn_model_name == "resnet50":
        cnn_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    
    assert cnn_model is not None, f"{cnn_model_name} is invalid"    
    model = CNN_LSTM_Model(cnn_model, hidden_dim, num_classes, lstm_layers)  
    model = model.to(device)
    return model


def build_inference_vit(cnn_model_name, device="cuda:0"):
    model = VITClass(cnn_model_name=cnn_model_name, cls_num=2, pool='cls',
                 d_model=512, max_seq_len=200, 
                 encoder_layers=6, n_head=8, dim_head=64, d_ff=2048, dropout=0.2)   
    model = model.to(device)
    return model