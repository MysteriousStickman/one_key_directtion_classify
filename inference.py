import cv2
import os
from torch.utils.data import DataLoader
from PIL import Image
import torch
import argparse
from tqdm import tqdm

from dataset import build_inference_dataset
from model import build_model, build_inference_vit, VideoFrameClassifier


def main(args, res_map):
    print_map = {True: "正确",
                 False: "错误"}
    
    inference_dataset = build_inference_dataset(args.video_dir)
    print(len(inference_dataset))
    inference_dataloader = DataLoader(inference_dataset, batch_size=1, shuffle=False)
    # model = build_model(args.cnn_model, args.hidden_dim, args.num_classes, args.lstm_layers, args.device)
    # checkpoint = torch.load(args.model_path, map_location=args.device)
    # model.load_state_dict(checkpoint['model'])
    model = build_inference_vit(args.cnn_model, args.device)
    state_dict = torch.load(args.model_path, map_location=args.device)
    model.load_state_dict(state_dict)
    model.eval()
    cls_model = VideoFrameClassifier(args.num_classes, drop_prob=0.2)
    cls_model_checkpoint = torch.load(args.cls_model_path, map_location=args.device)
    cls_model.load_state_dict(cls_model_checkpoint['model'])
    cls_model.to(args.device)
    cls_model.eval()
    os.makedirs(args.save_path, exist_ok=True)
    num, correct = 0, 0
    direction_correct, daowei_correct = 0, 0
    with torch.no_grad():
        for i, (frames, mp4_path) in enumerate(tqdm(inference_dataloader)):
            txt_path = os.path.splitext(mp4_path[0])[0] + '.txt'
            with open(txt_path, 'r') as f:
                label = f.readline().strip()

            frames = frames.to(args.device)
            direction_outputs = model(frames).cpu()[0]
            direction_pred = int(torch.argmax(direction_outputs))

            daowei_outputs = cls_model(frames[:, -1, ...])
            daowei_pred = int(torch.argmax(daowei_outputs[0]))
            pred = res_map[(direction_pred, daowei_pred)]

            direction_gt = label[0]
            direction_pred = pred[0]

            num += 1
            daowei_pred = pred[1:]
            daowei_gt = label[1:]
            if pred == label:
                correct += 1
            
            if direction_pred == direction_gt:
                direction_correct += 1
            
            if daowei_pred == daowei_gt:
                daowei_correct += 1

            print(f"当前样本预测：{print_map[pred == label]}, 方向预测：{print_map[direction_pred == direction_gt]}， 到位预测：{print_map[daowei_pred == daowei_gt]}")
            
            
    print(f"共有{num}个样本，预测正确：{correct},方向预测正确：{direction_correct}， 到位预测正确：{daowei_correct}, \
          acc:{correct/num}, 方向acc：{direction_correct/num}， 到位acc：{daowei_correct/num}")
    

def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", type=str, default="/home/ai-cv/project/lyf_workspace/dataset/one_key_data/test_frame")
    parser.add_argument("--device", type=str, default="cuda:5")
    parser.add_argument("--model_path", type=str, default="./weights/vit/dir_vit_model.pt")  # ./weights/vit/dir_vit_model.pt
    parser.add_argument("--cls-model-path", type=str, default="./weights/off_on_cls/best.pt")
    parser.add_argument("--save_path", type=str, default="/home/ai-cv/project/lyf_workspace/dataset/one_key_data/output/resnet50_rnn_res")
    
    parser.add_argument("--cnn-model", type=str, default="resnet50")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--lstm-layers", type=int, default=1)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parser_args()
    """
    方向：
        合到分：0
        分到合：1
    是否到位：
        到位：1
        不到位：0
    """
    res_map = {
        (1, 1): "合到位",
        (1, 0): "合不到位",
        (0, 1): "分到位",
        (0, 0): "分不到位"
    }
    main(args, res_map)
