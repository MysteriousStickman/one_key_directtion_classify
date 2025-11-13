from torch.utils.data import Dataset
import os
from PIL import Image
import torch
from torchvision.transforms import transforms
import random
from torchvision.transforms import functional as F
import numpy as np
import albumentations as A
import cv2
import json


class ConsistentTransform:
    """对视频序列做时序一致性增强（不含 ToTensor/Normalize/Resize）"""
    def __init__(self, aug_list):
        self.aug = A.ReplayCompose(aug_list)

    def __call__(self, frames):
        T, H, W, C = frames.shape
        
        # 先对第0帧做增强，获取 replay
        augmented = self.aug(image=frames[0])
        replay = augmented['replay']

        frames_aug = [augmented['image']]

        # 用 replay 对后续帧做同样的增强
        for i in range(1, T):
            aug = A.ReplayCompose.replay(replay, image=frames[i])
            frames_aug.append(aug['image'])

        frames_aug = np.stack(frames_aug, axis=0)  # 还是 numpy array (T,H,W,C)
        return frames_aug


class VideoDataset(Dataset):
    def __init__(self, video_path, seq_len=20, transform=None, augment=True):
        super().__init__()
        self.seq_len = seq_len
        self.augment = augment
        self.transform = transform
        assert transform is not None, f"当前dataset未实现transform,请传入transform,以实现ToTensor, Resize, Noemal"

        # 读取视频文件和对应标签
        self.base_items = []  # [(npy_path, label)]
        npy_files = sorted([
            os.path.join(video_path, f)
            for f in os.listdir(video_path) if f.endswith('.npy')
        ])
        
        for npy_path in npy_files:
            txt_path = os.path.splitext(npy_path)[0] + '.txt'
            assert os.path.exists(txt_path), f"{txt_path} not found"
            with open(txt_path, 'r') as f:
                label = int(f.readline().strip())
            
            self.base_items.append((npy_path, label))
            
        self.samples = []
        self.annotations = {}
        # 遍历每个文件，构建样本索引
        for i, (npy_path, label) in enumerate(self.base_items):
            imgs = np.load(npy_path)  # shape: [T, H, W, C]
            
            len_frames = imgs.shape[0]
            for end_idx in range(len_frames-1):
                final_label = label
                # mask_len 控制末尾遮挡
                for mask_len in range(self.seq_len - 10):
                    self.samples.append((i, end_idx, mask_len))
                    self.annotations[(i, end_idx, mask_len)] = final_label


        # albumentations 只做颜色/旋转/scale增强，不做ToTensor/Normalize/Resize
        alb_aug_list = [
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
        ]
        self.consistent_aug = ConsistentTransform(alb_aug_list)

        # 随机擦除（Tensor级别）
        self.erase = transforms.RandomErasing(p=1.0, scale=(0.02, 0.1),
                                    ratio=(0.3, 3.3), value='random')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid_idx, end_idx, mask_len = self.samples[idx]
        npy_path, _ = self.base_items[vid_idx]
        label = self.annotations[(vid_idx, end_idx, mask_len)]
        
        video = np.load(npy_path)
        frames = video[:end_idx + 1]  # 取连续seq_len帧
        
        
        do_augment = self.augment and random.random() < 0.7
        # 随机丢帧（保持顺序）
        if do_augment and len(frames) > 10:
            drop_prob = 0.3
            frames = np.array([f for idx, f in enumerate(frames) if random.random() > drop_prob and (idx != 0 or idx != len(frames) - 1)])
            if frames.shape[0] < 2:
                frames = np.array([video[0], video[1]])  # 保底保留至少一帧
        
        pad_len = max(0, self.seq_len - len(frames))
        
        if pad_len > 0:
            frames = np.concatenate([frames, np.tile(frames[-1:], (pad_len, 1, 1, 1))], axis=0)
        else:
            frames = frames[-self.seq_len:]

        if do_augment:
            frames = self.consistent_aug(frames)
            
        # mask
        if mask_len > 0:
            frames[-mask_len:] = 0

        img_tensor_seq = []
        for img in frames:
            img_pil = Image.fromarray(img, mode="RGB")  # Image.fromarray(frame.astype(np.uint8), mode="RGB")
            img_t = self.transform(img_pil)
            img_tensor_seq.append(img_t)
            
        video_tensor = torch.stack(img_tensor_seq)
        return video_tensor, label



class InferenceDataset(Dataset):
    def __init__(self, input_path, transform=None):
        super().__init__()
        self.mp4_list = [os.path.join(input_path, x) for x in os.listdir(input_path) if os.path.splitext(x)[1] == ".mp4"]
        self.transform = transform
    
    def __len__(self):
        return len(self.mp4_list)
    

    def __getitem__(self, index):
        mp4_path = self.mp4_list[index]
        frames = self.get_frame_from_mp4(mp4_path)
        return frames, mp4_path
    
    
    def get_frame_from_mp4(self, mp4_path):
        cap = cv2.VideoCapture(mp4_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        ori_total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if ori_total_frames == 0:
            print(f"当前视频:{mp4_path} 的总帧数为0， 无法切分视频！！！！！")
            raise ValueError(f"当前视频:{mp4_path} 的总帧数为0， 无法切分视频！！！！！")
        split_setp = int(fps // 2 + 0.5)
        if split_setp < 1:
            split_setp = 1  # 最少为1
        

        frames = []
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if count % split_setp == 0:
                img_pil = Image.fromarray(frame, mode="RGB")
                img = self.transform(img_pil)
                frames.append(img)

            count += 1

        cap.release()  
        num_key_frames = len(frames)
        frames = torch.stack(frames)
        print(f"当前视频帧率为:{fps}, 总帧数为:{ori_total_frames}, 每隔{split_setp}取一帧, 共提取：{num_key_frames}帧")
        return frames
    

class FrameCls(Dataset):
    def __init__(self, img_path, transform, aug_prob_high=0.8, aug_prob_low=0.3, is_training=True):
        super().__init__()
        self.annos = []
        self.transform = transform
        self.aug_prob_high = aug_prob_high
        self.aug_prob_low = aug_prob_low
        self.is_training = is_training

        img_list = [os.path.join(img_path, x) for x in os.listdir(img_path) if os.path.splitext(x)[1] == ".npy"]
        for npy_path in img_list:
            json_path = os.path.splitext(npy_path)[0] + '.json'
            if not os.path.exists(json_path):
                print(f"警告：{img_path}找不到对应的json文件：{json_path}，跳过！！！")
                continue
            with open(json_path, 'r') as f:
                json_info = json.load(f)
            start_idx, end_idx, frame_len = json_info["start"], json_info["end"], json_info["frame_len"]
            for i in range(frame_len):
                if i < start_idx or i > end_idx:
                    label = 1
                else:
                    label = 0
                if self.is_training:
                    normal = start_idx + frame_len - end_idx - 1
                    abnormal = end_idx - start_idx + 1
                    ratio = int(abnormal / normal + 0.5) if normal > 0 else 1
                    for _ in range(ratio):
                        self.annos.append((npy_path, label, i))
                else:
                    self.annos.append((npy_path, label, i))

    def __len__(self):
        return len(self.annos)
        

    def __getitem__(self, index):
        img_path, label, idx = self.annos[index]
        img = np.load(img_path)[idx]
        img_pil = Image.fromarray(img.astype('uint8'), mode="RGB")
        if self.is_training:
            img_pil = self.apply_additional_aug(img_pil, label)
        img_tensor = self.transform(img_pil)
        if self.is_training and random.random() < 0.3:
            img_tensor = transforms.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3))(img_tensor)
        return img_tensor, label
    
    
    def apply_additional_aug(self, img, label):
        do_augment = random.random() < (self.aug_prob_high if label == 1 else self.aug_prob_low)

        if do_augment:
            addtional_transforms = [
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomRotation(15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
            ]
            chosen_transform = transforms.RandomChoice(addtional_transforms)
            img = chosen_transform(img)
        return img
    