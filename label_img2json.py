import json
import numpy as np
import os
import cv2


def save_img(imgs_list, save_path):
    """
    1 设置当前帧为 start
    2 设置当前帧为 end
    0 重新检查当前视频（跳回第一帧）
    3 或其他按键  当前视频跳过，直接检查下一个视频
    q或exc 退出程序
    """
    os.makedirs(save_path, exist_ok=True)
    for imgs_path in imgs_list:
        
        basename = os.path.splitext(os.path.basename(imgs_path))[0]
        txt_path = os.path.splitext(imgs_path)[0] + '.txt'
        save_img_dir = os.path.join(save_path, basename)
        os.makedirs(save_img_dir, exist_ok=True)
        with open(txt_path, 'r') as f:
            label = int(f.readline().strip())
        
        label_str = "on2off" if label else "off2on"
        label_data = {
            "direction": label_str,
            "start": -1,
            "end": -1
        }
        json_path = os.path.join(save_path, f"{basename}.json")

        try:
            imgs = np.load(imgs_path)
        except Exception as e:
            print(f"无法加在文件{imgs_path}: {e}")
            return

        if len(imgs) == 0:
            print("图像列表为空: {imgs_path}")
            return 
        
        print(f"\n, 正在查看视频：{basename}")
        print(f"共{len(imgs)}帧。操作: 1=start, 2=end,0=重置, 3=下一个, q=退出")
        idx = 0
        h, w, _ = imgs[0].shape
        ratio = max(h, w) / 640
        resize_h, resize_w = int(h / ratio + 0.5), int(w / ratio + 0.5)

        while idx < len(imgs):
            img = imgs[idx]
            
            # 图像预处理
            if img.dtype != np.uint8:
                img_display = img.astype(np.uint8)
                img_display = cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR)
                img_display = cv2.resize(img_display, (resize_w, resize_h))
            else:
                img_display = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                img_display = cv2.resize(img_display, (resize_w, resize_h))

            window_name = f"[{basename}] Frame {idx} | start:{label_data['start']}, end:{label_data['end']}"

            cv2.imwrite(os.path.join(save_img_dir, basename + f"_{idx}.jpg"), img_display)
            idx += 1


def show_img(imgs_list, save_path):
    """
    1 设置当前帧为 start
    2 设置当前帧为 end
    0 重新检查当前视频（跳回第一帧）
    3 或其他按键  当前视频跳过，直接检查下一个视频
    q或exc 退出程序
    """
    os.makedirs(save_path, exist_ok=True)
    for imgs_path in imgs_list:
        basename = os.path.splitext(os.path.basename(imgs_path))[0]
        txt_path = os.path.splitext(imgs_path)[0] + '.txt'
        with open(txt_path, 'r') as f:
            label = int(f.readline().strip())
        
        label_str = "off2on" if label else "on2off"
        label_data = {
            "direction": label_str,
            "start": -1,
            "end": -1
        }
        json_path = os.path.join(save_path, f"{basename}.json")

        try:
            imgs = np.load(imgs_path)
        except Exception as e:
            print(f"无法加在文件{imgs_path}: {e}")
            return

        if len(imgs) == 0:
            print("图像列表为空: {imgs_path}")
            return 
        
        print(f"\n, 正在查看视频：{basename}")
        print(f"共{len(imgs)}帧。操作: 1=start, 2=end,0=重置, 3=下一个, q=退出")
        idx = 0
        h, w, _ = imgs[0].shape
        ratio = max(h, w) / 640
        resize_h, resize_w = int(h / ratio + 0.5), int(w / ratio + 0.5)

        while idx < len(imgs):
            img = imgs[idx]
            
            # 图像预处理
            if img.dtype != np.uint8:
                img_display = img.astype(np.uint8)
                img_display = cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR)
                img_display = cv2.resize(img_display, (resize_w, resize_h))
            else:
                img_display = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                img_display = cv2.resize(img_display, (resize_w, resize_h))

            window_name = f"[{basename}] Frame {idx} | start:{label_data['start']}, end:{label_data['end']}"
            cv2.imshow(window_name, img_display)
            

            if idx == len(imgs) - 1:
                print("当前为最后一帧，是否重新开始？请注意按键！！！！！！！！")

            key = cv2.waitKey(0) & 0xFF  # 等待按键
            cv2.destroyWindow(window_name)

            if key == ord('1'):
                label_data["start"] = idx
                print(f"{basename}: 设置start = {idx}")
                idx += 1
            
            elif key == ord('2'):
                label_data["end"] = idx
                print(f"{basename}: 设置end = {idx}")
                idx += 1
            
            elif key == ord('0'):
                label_data["start"] = idx
                print(f"{basename}: 重新开始检查（回到第0帧）")
                idx = 0
            
            elif key == ord('3'):
                print(f"{basename}: 跳过，进入下一个视频")
                break
            
            elif key == ord('q') or key == 27:  # q 或 esc
                print("退出程序")
                cv2.destroyAllWindows()
                exit(0)
            
            else:
                idx += 1  # 任意其他按键进入下一帧

        # 循环结束（正常完成或按跳过），保存json
        with open(json_path, 'w') as f:
            json.dump(label_data, f, ensure_ascii=False, indent=4)

        print(f"标注保存至: {json_path}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    imgs_path = "/home/ai/disk/results/YJSK/data_process/val"
    imgs_list = [os.path.join(imgs_path, x) for x in sorted(os.listdir(imgs_path)) if os.path.splitext(x)[1] == ".npy"]
    save_path = "/home/ai/disk/results/YJSK/data_process/val/two_cls"
    save_img(imgs_list, save_path)
