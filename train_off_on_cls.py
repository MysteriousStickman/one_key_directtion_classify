from torch.utils.data import DataLoader
from dataset import build_cls_train_dataset
import torch.nn as nn
import torch.optim as optim
import argparse
import torch
import torch.distributed as dist
from sklearn.metrics import accuracy_score
from torch.utils.tensorboard import SummaryWriter
import os
from model import build_model, VideoFrameClassifier
from tqdm import tqdm
import logging
from torch.optim.lr_scheduler import _LRScheduler, CosineAnnealingLR

from utils import setup_logger


def setup_distributed(args):
    # 初始化分布式训练环境(torchrun自动传入环境变量)
    if "RANK" in os.environ and 'WORLD_SIZE' in os.environ:
        logging.info("using distributed mode")
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.local_rank = int(os.environ['LOCAL_RANK'])
    else:
        logging.info("Not using distributed mode")
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
    
    if args.world_size > 1:
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(args.local_rank)
        dist.barrier()  # ✅加一个 barrier，同步一下
    else:
        args.local_rank = 0

    return args


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0



def save_model(model, optimizer, scheduler, epoch, best_acc, path, is_ddp):
    if is_ddp:
        model_to_save = model.module
    else:
        model_to_save = model

    torch.save({
        'model': model_to_save.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
        'best_accuracy': best_acc
    }, path)


def load_model(model, optimizer, scheduler, path, device, is_ddp):
    checkpoint = torch.load(path, map_location=device)
    if is_ddp:
        model.module.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint['model'])

    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    return checkpoint['epoch'] + 1, checkpoint.get('best_accuracy', 0.0)


def evaluate_model(model, val_loader, device, criterion=None):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for frames, labels in val_loader:
            frames, labels = frames.to(device), labels.to(device)
            outputs = model(frames)

            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item() * labels.size(0)
                total += labels.size(0)

            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / total if criterion is not None else None
    return acc, avg_loss



class GradualWarmupScheduler(_LRScheduler):
    def __init__(self, optimizer, warmup_steps, after_scheduler=None, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.after_scheduler = after_scheduler
        super().__init__(optimizer, last_epoch)
        
    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return [base_lr * float(self.last_epoch + 1) / self.warmup_steps for base_lr in self.base_lrs]
        if self.after_scheduler:
            if self.last_epoch == self.warmup_steps:
                self.after_scheduler.base_lrs = self.base_lrs
            return self.after_scheduler.get_last_lr()
        return [base_lr for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if self.last_epoch < self.warmup_steps:
            super().step(epoch)
        else:
            if self.after_scheduler:
                self.after_scheduler.step()
            self.last_epoch += 1
    

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, args, is_ddp, writer):
    start_epoch = 0
    best_acc = 0.0
        
    if args.resume_path and os.path.isfile(args.resume_path):
        start_epoch, best_acc = load_model(model, optimizer, scheduler, args.resume_path, device, is_ddp)
        if is_main_process():
            logging.info(f"Resumed from {args.resume_path}, start epoch {start_epoch}")
    model.train()
    
    for epoch in range(start_epoch, args.epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        for v_epoch in range(args.virtual_epochs_per_epoch):
            if is_ddp:
                train_loader.sampler.set_epoch(epoch * args.virtual_epochs_per_epoch + v_epoch)  # 确保每次数据不同

            for frames, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}.{v_epoch+1}", disable=not is_main_process()):
                frames, labels = frames.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(frames)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * labels.size(0)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
            
        # --- 同步 loss 和 acc ---
        if is_ddp:
            total_loss_tensor = torch.tensor(total_loss, dtype=torch.float, device=device)
            correct_tensor = torch.tensor(correct, dtype=torch.float, device=device)
            total_tensor = torch.tensor(total, dtype=torch.float, device=device)

            dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)

            avg_loss = total_loss_tensor.item() / total_tensor.item()
            train_acc = correct_tensor.item() / total_tensor.item()
        else:
            avg_loss = total_loss / total
            train_acc = correct / total

        if is_main_process():
            val_acc, val_loss = evaluate_model(model, val_loader, device, criterion)
            lr_current = optimizer.param_groups[0]["lr"]
            writer.add_scalar("Loss/train", avg_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Acc/train", train_acc, epoch)
            writer.add_scalar("Acc/val", val_acc, epoch)
            writer.add_scalar("LR", lr_current, epoch)
            logging.info(f"[Epoch {epoch+1}] train loss: {avg_loss:.4f}, val loss:{val_loss}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, LR:{lr_current}")
            
            if val_acc > best_acc:
                logging.info("开始保存best.pt")
                best_acc = val_acc
                save_model(model, optimizer, scheduler, epoch, best_acc, os.path.join(args.save_model_path, 'best.pt'), is_ddp)
                logging.info("已保存best.pt")

            if (epoch + 1) % 5 == 0:
                logging.info("开始保存last.pt")
                save_model(model, optimizer, scheduler, epoch, best_acc, os.path.join(args.save_model_path, 'last.pt'), is_ddp)
                logging.info("已保存last.pt")
        scheduler.step()
    
        

def main(args):
    args = setup_distributed(args)

    # 处理device, 支持多卡选择
    device = torch.device(f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu")
    is_ddp = args.world_size > 1

    if is_main_process():
        os.makedirs(args.save_model_path, exist_ok=True)
        setup_logger(args.save_model_path)
        logging.info(f"Using DDP: {is_ddp}, World Size: {args.world_size}")
    

    train_dataset = build_cls_train_dataset(args.img_dir, args.aug_prob_high, args.aug_prob_low, True)
    val_dataset = build_cls_train_dataset(args.img_dir, args.aug_prob_high, args.aug_prob_low, False)

    # 构建数据集，注意：多卡训练时，需要用DistributedSampler
    if is_ddp:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=8, pin_memory=True)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=8, pin_memory=True)

    # 模型
    model = VideoFrameClassifier(num_classes=2, drop_prob=0.2)
    model.to(device)
    
    if is_ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank])
    

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)


    # 余弦退火，从args.lr降到0
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs)

    # warmup + 余弦退火组合
    scheduler = GradualWarmupScheduler(
        optimizer,
        warmup_steps=args.warmup_epochs,
        after_scheduler=cosine_scheduler
    )
    
    if is_main_process:
        writer = SummaryWriter(log_dir="./runs_off_on")
    else:
        writer = None
    train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, args, is_ddp, writer)
    
    if is_main_process and writer:
        writer.close()
    # 结束分布式进程组
    if is_ddp:
        dist.destroy_process_group()


def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", type=str, default="/home/ai-cv/project/lyf_workspace/dataset/one_key_data/train")
    parser.add_argument("--test-dir", type=str, default="/home/ai-cv/project/lyf_workspace/dataset/one_key_data/val/val")
    parser.add_argument("--batch-size", type=int, default=8)  # 每张卡上的batchsize   总的batchsize = 每张卡 * 卡数
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--save-model-path", type=str, default="./weights/off_on_cls/")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resume-path", type=str, default="", help="Path to checkpoint (to resume training)")
    parser.add_argument("--aug-prob-high", type=float, default=0.8)
    parser.add_argument("--aug-prob-low", type=int, default=0.3)
    parser.add_argument("--virtual-epochs-per-epoch", type=int, default=3)
    parser.add_argument("--model-name", type=str, default="resnet18")

    # 使用torchrun会自动传入
    parser.add_argument("--local_rank", type=int, default=0, help="local rank passed from torch.distributed.launch")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parser_args()
    if is_main_process():
        os.makedirs(args.save_model_path, exist_ok=True)
        setup_logger(args.save_model_path)
    logging.info(f"Arguments: {args}")
    main(args)
    