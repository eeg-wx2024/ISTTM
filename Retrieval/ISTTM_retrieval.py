import os
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import torch.optim as optim
from torch.nn import CrossEntropyLoss
from torch.nn import functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

os.environ["WANDB_API_KEY"] = "KEY"
os.environ["WANDB_MODE"] = 'offline'
from itertools import combinations

import clip
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torchvision.transforms as transforms
import tqdm
from eegdatasets_leaveone import EEGDataset

from einops.layers.torch import Rearrange, Reduce

from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
import random
from util import wandb_logger
from braindecode.models import EEGNetv4, ATCNet, EEGConformer, EEGITNet, ShallowFBCSPNet
import csv
from torch import Tensor
import itertools
import math
import re
from subject_layers.Transformer_EncDec import Encoder, EncoderLayer
from subject_layers.SelfAttention_Family import FullAttention, AttentionLayer
from subject_layers.Embed import DataEmbedding
import numpy as np
from loss import ClipLoss
import argparse
from torch import nn
from torch.optim import AdamW
import datetime

class Config:
    def __init__(self):
        self.task_name = 'classification'  # Example task name
        self.seq_len = 250                 # Sequence length
        self.pred_len = 250                # Prediction length
        self.output_attention = False      # Whether to output attention weights
        self.d_model = 250                 # Model dimension
        self.embed = 'timeF'               # Time encoding method
        self.freq = 'h'                    # Time frequency
        self.dropout = 0.25                # Dropout rate
        self.factor = 1                    # Attention scaling factor
        self.n_heads = 4                   # Number of attention heads
        self.e_layers = 1                  # Number of encoder layers
        self.d_ff = 256                    # Feedforward network dimension
        self.activation = 'gelu'           # Activation function
        self.enc_in = 63                   # Encoder input dimension (example value)
        
class iTransformer(nn.Module):
    def __init__(self, configs, joint_train=False,  num_subjects=10):
        super(iTransformer, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        # Embedding
        self.enc_embedding = DataEmbedding(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout, joint_train=False, num_subjects=num_subjects)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        enc_out = enc_out[:, :63, :]
        return enc_out

class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        super().__init__()
        # Revised from ShallowNet
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (63, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)
        x = self.tsconv(x)
        x = self.projection(x)
        return x

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x

class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x

class Enc_eeg(nn.Sequential):
    def __init__(self, emb_size=40, **kwargs):
        super().__init__(
            PatchEmbedding(emb_size),
            FlattenHead()
        )

class Proj_eeg(nn.Sequential):
    def __init__(self, embedding_dim=1440, proj_dim=1024, drop_proj=0.5):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
        )

class ATMS(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_features=64, num_latents=1024, num_blocks=1):
        super(ATMS, self).__init__()
        
        # --- [主干分支模块 (250ms)] ---
        main_config = Config()
        main_config.seq_len = 250
        main_config.pred_len = 250
        self.encoder = iTransformer(main_config, num_subjects=num_subjects)
        self.enc_eeg = Enc_eeg()
        self.proj_eeg = Proj_eeg()
        
        # --- [新增] 自适应时间权重 ---
        initial_weights = torch.linspace(0.8, 1.2, sequence_length)
        self.temporal_weights = nn.Parameter(initial_weights)
        
        # --- [新增] 后125ms约束分支模块 ---
        high_freq_config = Config()
        high_freq_config.seq_len = 125
        high_freq_config.pred_len = 125
        self.encoder_high = iTransformer(high_freq_config, num_subjects=num_subjects)
        self.enc_eeg_high = Enc_eeg()
        self.proj_eeg_high = Proj_eeg()

        # --- [新增] 自适应beta参数 ---
        self.beta_raw = nn.Parameter(torch.tensor(0.0))
        
        # --- [保留] 通用模块 ---
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
        
    def forward(self, x, subject_ids):
        # 输入 x 预期形状为 (Batch, Seq_len, Channels), 例如 (B, 250, 63)
        
        # 1. 应用自适应时间权重
        # 将权重从 (250,) 调整为 (1, 250, 1) 以进行广播
        weights_reshaped = self.temporal_weights.unsqueeze(0).unsqueeze(-1)
        x_weighted = x * weights_reshaped
        
        # 2. 处理主干分支 (完整的250ms)
        x_main_processed = self.encoder(x_weighted, None, subject_ids)
        eeg_embedding_main = self.enc_eeg(x_main_processed)
        out_main = self.proj_eeg(eeg_embedding_main)
        
        # 3. 处理后125ms约束分支
        # 从加权输入中获取后125ms的数据
        x_high_segment = x_weighted[:, 125:, :]
        
        # 通过高频分支处理
        x_high_processed = self.encoder_high(x_high_segment, None, subject_ids)
        eeg_embedding_high = self.enc_eeg_high(x_high_processed)
        out_high = self.proj_eeg_high(eeg_embedding_high)
        
        # 返回两个分支的输出
        return out_main, out_high
    
def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    if match:
        return int(match.group())
    return None

def train_model(sub, eeg_model, dataloader, optimizer, device, text_features_all, img_features_all, config):
    eeg_model.train()
    text_features_all = text_features_all.to(device).float() # (n_cls, d)
    img_features_all = (img_features_all[::10]).to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    alpha=0.99
    features_list = []  # List to store features

    for batch_idx, (eeg_data, labels, text, text_features, img, img_features) in enumerate(dataloader):
        eeg_data = eeg_data.to(device)
        text_features = text_features.to(device).float()
        img_features = img_features.to(device).float()
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        batch_size = eeg_data.size(0)  
        subject_id = extract_id_from_string(sub)
        eeg_data = eeg_data.permute(0, 2, 1)
        subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)

        # [修改] 模型现在返回两个输出
        eeg_features, eeg_features_high = eeg_model(eeg_data, subject_ids)
        eeg_features = eeg_features.float()
        eeg_features_high = eeg_features_high.float()
        
        features_list.append(eeg_features)
        logit_scale = eeg_model.logit_scale
        
        # --- [修改] 新的复合损失计算逻辑 ---
        # 1. 主分支损失 (与原脚本逻辑一致)
        img_loss_main = eeg_model.loss_func(eeg_features, img_features, logit_scale)
        text_loss_main = eeg_model.loss_func(eeg_features, text_features, logit_scale)
        original_loss = alpha * img_loss_main + (1 - alpha) * text_loss_main

        # 2. 后125ms约束分支损失
        img_loss_high = eeg_model.loss_func(eeg_features_high, img_features, logit_scale)
        text_loss_high = eeg_model.loss_func(eeg_features_high, text_features, logit_scale)
        loss_high_constraint = alpha * img_loss_high + (1 - alpha) * text_loss_high
        
        # 3. 获取自适应beta
        beta = 0.1 * torch.sigmoid(eeg_model.beta_raw)
        
        # 4. 最终总损失
        loss = original_loss + beta * loss_high_constraint
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        # 准确率计算仍然基于主分支的输出
        logits_img = logit_scale * eeg_features @ img_features_all.T
        logits_single = logits_img
        predicted = torch.argmax(logits_single, dim=1) # (n_batch, ) in {0, 1, ..., n_cls-1}

        total += predicted.shape[0]
        correct += (predicted == labels).sum().item()
        del eeg_data, eeg_features, eeg_features_high, img_features
    
    # 打印周期结束时的beta值
    final_beta = 0.1 * torch.sigmoid(eeg_model.beta_raw)
    print(f"End of epoch beta: {final_beta.item():.6f}")

    average_loss = total_loss / (batch_idx+1)
    accuracy = correct / total
    return average_loss, accuracy, torch.cat(features_list, dim=0)

def evaluate_model(sub, eeg_model, dataloader, device, text_features_all, img_features_all, k, config):
    eeg_model.eval()
    
    text_features_all = text_features_all.to(device).float()
    img_features_all = img_features_all.to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    alpha = 0.99
    top5_correct_count = 0
    all_labels = set(range(text_features_all.size(0)))

    with torch.no_grad():
        for batch_idx, (eeg_data, labels, text, text_features, img, img_features) in enumerate(dataloader):
            eeg_data = eeg_data.to(device)
            text_features = text_features.to(device).float()
            labels = labels.to(device)
            img_features = img_features.to(device).float()
            
            batch_size = eeg_data.size(0) 
            subject_id = extract_id_from_string(sub)
            eeg_data = eeg_data.permute(0, 2, 1)
            subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)
            
            # --- [修改] 模型返回两个输出，评估时只使用第一个（主分支输出） ---
            eeg_features, _ = eeg_model(eeg_data, subject_ids)
            # --- 修改结束 ---

            logit_scale = eeg_model.logit_scale 
            img_loss = eeg_model.loss_func(eeg_features, img_features, logit_scale)
            text_loss = eeg_model.loss_func(eeg_features, text_features, logit_scale)
            loss = img_loss*alpha + text_loss*(1-alpha)
            
            total_loss += loss.item()
            
            for idx, label in enumerate(labels):
                possible_classes = list(all_labels - {label.item()})
                # 确保抽样数量不超过可用类别数
                num_to_sample = min(k - 1, len(possible_classes))
                selected_classes = random.sample(possible_classes, num_to_sample) + [label.item()]
                
                selected_img_features = img_features_all[selected_classes]
                
                logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                logits_single = logits_img
                
                predicted_label = selected_classes[torch.argmax(logits_single).item()]
                if predicted_label == label.item():
                    correct += 1
                
                # Top-5 准确率计算 (仅当k>=5时有意义)
                if k >= 5:
                    _, top5_indices = torch.topk(logits_single, 5, largest=True)
                    predicted_top5_labels = [selected_classes[i] for i in top5_indices.tolist()]
                    if label.item() in predicted_top5_labels:
                        top5_correct_count += 1
                
                total += 1

            del eeg_data, eeg_features, img_features
            
    average_loss = total_loss / (batch_idx + 1)
    accuracy = correct / total if total > 0 else 0
    top5_acc = top5_correct_count / total if total > 0 else 0
    return average_loss, accuracy, top5_acc


def main_train_loop(sub, current_time, eeg_model, train_dataloader, test_dataloader, optimizer, device, text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config, logger=None):
    logger = wandb_logger(config) if logger else None
    if logger:
        logger.watch(eeg_model,logger) 
    train_losses, train_accuracies = [], []
    test_losses, test_accuracies = [], []
    v2_accs, v4_accs, v10_accs = [], [], []

    best_accuracy = 0.0
    best_model_weights = None
    best_epoch_info = {}
    results = []  # List to store results for each epoch
    
    for epoch in range(config.epochs):
        train_loss, train_accuracy, features_tensor = train_model(sub, eeg_model, train_dataloader, optimizer, device, text_features_train_all, img_features_train_all, config=config)
        
        if (epoch + 1) % 5 == 0:
            if config.insubject==True:
                save_dir = f"./models/contrast/{config.encoder_type}/{sub}/{current_time}"
            else:
                save_dir = f"./models/contrast/across/{config.encoder_type}/{current_time}"
            os.makedirs(save_dir, exist_ok=True)
            file_path = f"{save_dir}/{epoch+1}.pth"
            torch.save(eeg_model.state_dict(), file_path)
            print(f"Model saved in {file_path}!")

        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        # Evaluate the model
        test_loss, test_accuracy, top5_acc = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,k=200, config=config)
        _, v2_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 2, config=config)
        _, v4_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 4, config=config)
        _, v10_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 10, config=config)
        _, v50_acc, v50_top5_acc = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=50, config=config)
        _, v100_acc, v100_top5_acc = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=100, config=config)
        
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        v2_accs.append(v2_acc)
        v4_accs.append(v4_acc)
        v10_accs.append(v10_acc)
        
        epoch_results = {
            "epoch": epoch + 1, "test_loss": test_loss, "test_accuracy": test_accuracy,
            "v2_acc": v2_acc, "v4_acc": v4_acc, "v10_acc": v10_acc, "top5_acc": top5_acc,
            "v50_acc": v50_acc, "v100_acc": v100_acc, "v50_top5_acc": v50_top5_acc, "v100_top5_acc": v100_top5_acc
        }
        results.append(epoch_results)

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            best_model_weights = eeg_model.state_dict().copy()
            best_epoch_info = {
                "epoch": epoch + 1, "train_loss": train_loss, "train_accuracy": train_accuracy,
                "test_loss": test_loss, "test_accuracy": test_accuracy,
                "v2_acc": v2_acc, "v4_acc": v4_acc, "v10_acc": v10_acc
            }

        if logger:
            logger.log({
                "Train Loss": train_loss, "Train Accuracy": train_accuracy, "Test Loss": test_loss,
                "Test Accuracy": test_accuracy, "v2 Accuracy": v2_acc, "v4 Accuracy": v4_acc,
                "v10 Accuracy": v10_acc, "Epoch": epoch
            })

        print(f"Epoch {epoch + 1}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, Top5 Accuracy: {top5_acc:.4f}")
        print(f"Epoch {epoch + 1}/{config.epochs} - v2 Acc:{v2_acc:.4f} - v4 Acc:{v4_acc:.4f} - v10 Acc:{v10_acc:.4f} - v50 Acc:{v50_acc:.4f} - v100 Acc:{v100_acc:.4f}")
 
    # [新增] 训练循环结束后，保存最佳模型
    if best_model_weights is not None:
        if config.insubject==True:
            save_dir = f"./models/contrast/{config.encoder_type}/{sub}/{current_time}"
        else:
            save_dir = f"./models/contrast/across/{config.encoder_type}/{current_time}"
        os.makedirs(save_dir, exist_ok=True)
        best_model_path = os.path.join(save_dir, "best_model.pth")
        torch.save(best_model_weights, best_model_path)
        print(f"\n✨ Best model from epoch {best_epoch_info.get('epoch', 'N/A')} saved to {best_model_path} ✨\n")

    # 绘图部分
    fig, axs = plt.subplots(3, 2, figsize=(10, 15))
    axs[0, 0].plot(train_losses, label='Train Loss')
    axs[0, 0].plot(test_losses, label='Test Loss')
    axs[0, 0].legend()
    axs[0, 0].set_title("Loss Curve")
    axs[0, 1].plot(train_accuracies, label='Train Accuracy')
    axs[0, 1].plot(test_accuracies, label='Test Accuracy')
    axs[0, 1].legend()
    axs[0, 1].set_title("Accuracy Curve")
    axs[1, 0].plot(v2_accs, label='2-class Accuracy')
    axs[1, 0].legend()
    axs[1, 0].set_title("2-Class Accuracy Curve")
    axs[1, 1].plot(v4_accs, label='4-class Accuracy')
    axs[1, 1].legend()
    axs[1, 1].set_title("4-Class Accuracy Curve")
    axs[2, 0].plot(v10_accs, label='10-class Accuracy')
    axs[2, 0].legend()
    axs[2, 0].set_title("10-Class Accuracy Curve")

    if best_epoch_info:
        info_text = (f"Best Model Info (from Epoch {best_epoch_info['epoch']}):\n"
                     f"Train Loss: {best_epoch_info['train_loss']:.4f}\n"
                     f"Train Accuracy: {best_epoch_info['train_accuracy']:.4f}\n"
                     f"Test Loss: {best_epoch_info['test_loss']:.4f}\n"
                     f"Test Accuracy: {best_epoch_info['test_accuracy']:.4f}\n"
                     f"v2_acc:{best_epoch_info['v2_acc']:.4f}\n"
                     f"v4_acc:{best_epoch_info['v4_acc']:.4f}\n"
                     f"v10_acc:{best_epoch_info['v10_acc']:.4f}")
        axs[2, 1].axis('off')
        axs[2, 1].text(0.5, 0.5, info_text, fontsize=10, ha='center', va='center', transform=axs[2, 1].transAxes)

    plt.tight_layout()
    plt.suptitle('pos_img_text', fontsize=16, y=1.05)
    plt.savefig('pos_img_text.png') # 保存为.png格式
    if logger:
        logger.finish()
    return results

def main():
    parser = argparse.ArgumentParser(description='EEG Transformer Training Script')
    parser.add_argument('--data_path', type=str, default="/data1/wuxia/code/EEG_Image_decode-main/EEG_Image_decode/Preprocessed_data_250Hz", help='Path to the EEG dataset')
    parser.add_argument('--output_dir', type=str, default='./outputs/contrast', help='Directory to save output results')    
    parser.add_argument('--project', type=str, default="train_pos_img_text_rep", help='WandB project name')
    parser.add_argument('--entity', type=str, default="sustech_rethinkingbci", help='WandB entity name')
    parser.add_argument('--name', type=str, default="lr=3e-4_img_pos_pro_eeg", help='Experiment name')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=40, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--logger', action='store_true', help='Enable WandB logging')
    parser.add_argument('--insubject', action='store_true', help='Train within subject')
    parser.add_argument('--gpu', type=str, default='cuda:0', help='GPU device to use')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu', help='Device to run on (cpu or gpu)')
    parser.add_argument('--encoder_type', type=str, default='ATMS', help='Encoder type')
    parser.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'], help='List of subject IDs')    
    args = parser.parse_args()

    device = torch.device(args.gpu if args.device == 'gpu' and torch.cuda.is_available() else 'cpu')

    subjects = args.subjects        
    current_time = datetime.datetime.now().strftime("%m-%d_%H-%M")

    for sub in subjects:
        eeg_model = globals()[args.encoder_type]()
        eeg_model.to(device)

        optimizer = AdamW(itertools.chain(eeg_model.parameters()), lr=args.lr)

        if args.insubject:
            train_dataset = EEGDataset(args.data_path, subjects=[sub], train=True)
            test_dataset = EEGDataset(args.data_path, subjects=[sub], train=False)
        else:
            train_dataset = EEGDataset(args.data_path, exclude_subject=sub, subjects=subjects, train=True)
            test_dataset = EEGDataset(args.data_path, exclude_subject=sub, subjects=subjects, train=False)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0, drop_last=True)

        text_features_train_all = train_dataset.text_features
        text_features_test_all = test_dataset.text_features
        img_features_train_all = train_dataset.img_features
        img_features_test_all = test_dataset.img_features

        results = main_train_loop(sub, current_time, eeg_model, train_loader, test_loader, optimizer, device, 
                                  text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config=args, logger=args.logger)

        results_dir = os.path.join(args.output_dir, args.encoder_type, sub, current_time)
        os.makedirs(results_dir, exist_ok=True)

        if args.insubject:
            results_file = f"{results_dir}/{args.encoder_type}_{sub}.csv"
        else:
            results_file = f"{results_dir}/{args.encoder_type}_cross_exclude_{sub}.csv"

        if results:
            with open(results_file, 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
                print(f'Results saved to {results_file}')
        else:
            print("No results to save.")

if __name__ == '__main__':
    main()