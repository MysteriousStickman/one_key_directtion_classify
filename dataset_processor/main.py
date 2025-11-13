import cv2
from models import Dinov2
import numpy as np
import os
import random
import shutil


def get_similarty_score(similarity_method, ref_embed, det_embed):
    """
    计算两个 embedding 之间的相似度得分。

    Args:
        similarity_method (str): 相似度计算方法，如 'cosine'。
        ref_embed (np.ndarray): 参考 embedding，shape: (D,)
        det_embed (np.ndarray): 检测 embedding，shape: (D,)

    Returns:
        float: 相似度分数
    """
    if similarity_method == 'cosine':
        # L2 归一化（避免长度影响）
        ref_norm = ref_embed / np.linalg.norm(ref_embed)
        det_norm = det_embed / np.linalg.norm(det_embed)
        similarity = np.dot(ref_norm, det_norm)  # cosine similarity
        return float(similarity)

    else:
        raise ValueError(f"Unsupported similarity method: {similarity_method}")


def extract_keyframe(model, video_path, similarity_method="cosine", sim_thr: float=0.98, save_dir=None):
    cap = cv2.VideoCapture(video_path)
    final_res = []

    reference_embedding = None
    last_frame = None  # 用于保存最后一帧
    while True:
        ret, frame = cap.read()
        # 将最后一帧加入关键帧中
        if not ret:
            break

        last_frame = frame  # 记录最后读到的帧
        # 默认首帧作为第一个关键帧
        if not final_res:
            final_res.append(frame)
            reference_embedding = model(final_res[-1])
            continue
        
        detect_embedding = model(frame)
        sim_score = get_similarty_score(similarity_method, reference_embedding, detect_embedding)
        print(sim_score, reference_embedding.shape, detect_embedding.shape)
        if sim_score < sim_thr:
            final_res.append(frame)
            reference_embedding = model(final_res[-1])
            print('--------------------', sim_score, len(final_res))
    cap.release()

    # � 强制将最后一帧加入关键帧（如果还未加入）
    if last_frame is not None and (len(final_res) == 0 or not np.array_equal(last_frame, final_res[-1])):
        final_res.append(last_frame)
        print("✅ 最后一帧已强制加入关键帧。")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for i, keyframe in enumerate(final_res):
            cv2.imwrite(os.path.join(save_dir, f"keyframe_{i:03d}.jpg"), keyframe)
        
        H, W = final_res[0].shape[:2]
        final_res = [cv2.resize(img, (W, H)) for img in final_res]
        final_res = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in final_res]
        final_res_npy = np.array(final_res)
        save_npy_path = os.path.join(save_dir, os.path.basename(save_dir) + '.npy')
        np.save(save_npy_path, final_res_npy)
        label = 1 if "从分到合" in video_path else 0
        save_txt_path = os.path.join(save_dir, os.path.basename(save_dir) + '.txt')
        with open(save_txt_path, 'w') as f:
            f.write(str(label) + '\n')
        
        valid_npy = np.load(save_npy_path)
        print(valid_npy.shape)
        assert valid_npy.shape[0] == len(final_res), f"npy_shape[0]: {valid_npy.shape[0]} != len(final_res): {len(final_res)}"

    return final_res


def extract_keyframe1(model, video_path, similarity_method="cosine", sim_thr: float=0.98, save_dir=None):
    cap = cv2.VideoCapture(video_path)
    final_res = []

    reference_embedding = None
    last_frame = None  # 用于保存最后一帧
    while True:
        ret, frame = cap.read()
        # 将最后一帧加入关键帧中
        if not ret:
            break

        last_frame = frame  # 记录最后读到的帧
        # 默认首帧作为第一个关键帧
        if not final_res:
            final_res.append(frame)
            reference_embedding = model(final_res[-1])
            continue
        
        detect_embedding = model(frame)
        sim_score = get_similarty_score(similarity_method, reference_embedding, detect_embedding)
        print(sim_score, reference_embedding.shape, detect_embedding.shape)
        if sim_score < sim_thr:
            final_res.append(frame)
            reference_embedding = model(final_res[-1])
            print('--------------------', sim_score, len(final_res))
    cap.release()

    # � 强制将最后一帧加入关键帧（如果还未加入）
    if last_frame is not None and (len(final_res) == 0 or not np.array_equal(last_frame, final_res[-1])):
        final_res.append(last_frame)
        print("✅ 最后一帧已强制加入关键帧。")

    if save_dir:
        H, W = final_res[0].shape[:2]
        final_res = [cv2.resize(img, (W, H)) for img in final_res]
        final_res = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in final_res]
        final_res_npy = np.array(final_res)
        save_npy_path = os.path.join(save_dir, os.path.splitext(os.path.basename(video_path))[0]+ '.npy')
        np.save(save_npy_path, final_res_npy)
        ori_txt_path = os.path.splitext(video_path)[0] + '.txt'
        save_txt_path = os.path.join(save_dir, os.path.basename(ori_txt_path))
        shutil.copy(ori_txt_path, save_txt_path)
        valid_npy = np.load(save_npy_path)
        print(valid_npy.shape, '--------------------------------------------------')
        assert valid_npy.shape[0] == len(final_res), f"npy_shape[0]: {valid_npy.shape[0]} != len(final_res): {len(final_res)}"

    return final_res

if __name__ == "__main__":
    model_path="/home/ai/disk/weights/dinov2_large"
    device="cuda:0"
    model = Dinov2(model_path, device)

    mp4_path = "/media/98_share/lyf_workspace/dataset/one_key_data/test"
    save_path = "/home/ai/disk/results/YJSK/data_process/val"


    mp4_list = [os.path.join(mp4_path, x) for x in sorted(os.listdir(mp4_path)) if os.path.splitext(x)[1] == ".mp4"][:5]
    random.shuffle(mp4_list)
    
    for mp4_path in mp4_list:
        extract_keyframe1(model, mp4_path, "cosine", 0.991, save_path)
        

