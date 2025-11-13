from .dataset import VideoDataset, InferenceDataset, FrameCls
from .transforms import transform

def build_train_dataset(video_path, seq_len, is_training=True):
    augment = True if is_training else False
    vider_dataset = VideoDataset(video_path, seq_len, transform, augment)
    return vider_dataset

def build_val_dataset(video_path, seq_len, is_training=False):
    augment = True if is_training else False
    vider_dataset = VideoDataset(video_path, seq_len, transform, augment)
    return vider_dataset


def build_inference_dataset(video_path):
    inference_dataset = InferenceDataset(video_path, transform)
    return inference_dataset

def build_cls_train_dataset(video_path, aug_prob_high=0.8, aug_prob_low=0.3, is_training=True):
    inference_dataset = FrameCls(video_path, transform, aug_prob_high, aug_prob_low, is_training)
    return inference_dataset