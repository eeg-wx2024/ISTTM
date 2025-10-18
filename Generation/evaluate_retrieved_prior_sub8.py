# Generation_metrics_sub8_with_low_level_added.py

import os
import sys
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import clip
from torch.nn import functional as F
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import random
import re
import csv
import itertools
from itertools import combinations
import datetime
from tqdm import tqdm

# --- 导入必要的自定义模块 ---
from eegdatasets_leaveone import EEGDataset
from einops.layers.torch import Rearrange, Reduce
from subject_layers.Transformer_EncDec import Encoder, EncoderLayer
from subject_layers.SelfAttention_Family import FullAttention, AttentionLayer
from subject_layers.Embed import DataEmbedding
from loss import ClipLoss
from diffusion_prior import DiffusionPriorUNet, Pipe
from custom_pipeline import Generator4Embeds
from diffusers import AutoencoderKL, DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor


# --- 环境变量设置 ---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "0"

# --- 数据加载函数 (原封不动) ---
def load_data(train=False, classes=None, pictures=None):
    texts, images = [], []
    text_directory = "/data1/wuxia/code/EEG_Image_decode-main/training_images" if train else "/data1/wuxia/code/EEG_Image_decode-main/test_images"
    dirnames = sorted([d for d in os.listdir(text_directory) if os.path.isdir(os.path.join(text_directory, d))])
    if classes is not None:
        dirnames = [dirnames[i] for i in classes]
    for dir_name in dirnames:
        try:
            description = dir_name.split('_', 1)[1]
            texts.append(f"{description}")
        except IndexError:
            print(f"Skipped: {dir_name} due to no '_' found.")
            continue
    img_directory = "/data1/wuxia/code/EEG_Image_decode-main/training_images" if train else "/data1/wuxia/code/EEG_Image_decode-main/test_images"
    all_folders = sorted([d for d in os.listdir(img_directory) if os.path.isdir(os.path.join(img_directory, d))])
    if classes is None:
        for folder in all_folders:
            folder_path = os.path.join(img_directory, folder)
            all_images = sorted([img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))])
            images.extend(os.path.join(folder_path, img) for img in all_images)
    else:
        print("Warning: This simplified load_data assumes loading all images.")
    return texts, images

# --- 模型定义 (原封不动) ---
class Config:
    def __init__(self):
        self.task_name, self.seq_len, self.pred_len, self.output_attention, self.d_model, self.embed, self.freq, self.dropout, self.factor, self.n_heads, self.e_layers, self.d_ff, self.activation, self.enc_in = 'classification', 250, 250, False, 250, 'timeF', 'h', 0.25, 1, 4, 1, 256, 'gelu', 63

class iTransformer(nn.Module):
    def __init__(self, configs, joint_train=False, num_subjects=10):
        super(iTransformer, self).__init__()
        self.task_name, self.seq_len, self.pred_len, self.output_attention = configs.task_name, configs.seq_len, configs.pred_len, configs.output_attention
        self.enc_embedding = DataEmbedding(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout, joint_train=False, num_subjects=num_subjects)
        self.encoder = Encoder([EncoderLayer(AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention), configs.d_model, configs.n_heads), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation) for l in range(configs.e_layers)], norm_layer=torch.nn.LayerNorm(configs.d_model))
    
    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        return enc_out[:, :63, :]

class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        super().__init__()
        self.tsconv = nn.Sequential(nn.Conv2d(1, 40, (1, 25), stride=(1, 1)), nn.AvgPool2d((1, 51), (1, 5)), nn.BatchNorm2d(40), nn.ELU(), nn.Conv2d(40, 40, (63, 1), stride=(1, 1)), nn.BatchNorm2d(40), nn.ELU(), nn.Dropout(0.5))
        self.projection = nn.Sequential(nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)), Rearrange('b e (h) (w) -> b (h w) e'))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.tsconv(x)
        return self.projection(x)

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        return x + res

class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x.contiguous().view(x.size(0), -1)

class Enc_eeg(nn.Sequential):
    def __init__(self, emb_size=40, **kwargs):
        super().__init__(PatchEmbedding(emb_size), FlattenHead())

class Proj_eeg(nn.Sequential):
    def __init__(self, embedding_dim=1440, proj_dim=1024, drop_proj=0.5):
        super().__init__(nn.Linear(embedding_dim, proj_dim), ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(proj_dim, proj_dim), nn.Dropout(drop_proj))), nn.LayerNorm(proj_dim))

class ATMS(nn.Module):
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=10, num_features=64, num_latents=1024, num_blocks=1):
        super(ATMS, self).__init__()
        main_config = Config()
        main_config.seq_len = 250
        main_config.pred_len = 250
        self.encoder = iTransformer(main_config, num_subjects=num_subjects)
        self.enc_eeg = Enc_eeg()
        self.proj_eeg = Proj_eeg()
        initial_weights = torch.linspace(0.8, 1.2, sequence_length)
        self.temporal_weights = nn.Parameter(initial_weights)
        high_freq_config = Config()
        high_freq_config.seq_len = 125
        high_freq_config.pred_len = 125
        self.encoder_high = iTransformer(high_freq_config, num_subjects=num_subjects)
        self.enc_eeg_high = Enc_eeg()
        self.proj_eeg_high = Proj_eeg()
        self.beta_raw = nn.Parameter(torch.tensor(0.0))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
        
    def forward(self, x, subject_ids):
        weights_reshaped = self.temporal_weights.unsqueeze(0).unsqueeze(0)
        x_weighted = x * weights_reshaped
        x_main_processed = self.encoder(x_weighted, None, subject_ids)
        eeg_embedding_main = self.enc_eeg(x_main_processed)
        out_main = self.proj_eeg(eeg_embedding_main)
        x_high_segment = x_weighted[:, :, 125:]
        x_high_processed = self.encoder_high(x_high_segment, None, subject_ids)
        eeg_embedding_high = self.enc_eeg_high(x_high_processed)
        out_high = self.proj_eeg_high(eeg_embedding_high)
        return out_main, out_high
        
def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    return int(match.group()) if match else None

def get_eegfeatures(sub, eegmodel, dataloader, device, text_features_all, img_features_all, k, output_filename):
    eegmodel.eval()
    img_features_all = img_features_all.to(device).float()
    features_list = []
    with torch.no_grad():
        for batch_idx, (eeg_data, *_) in enumerate(dataloader):
            eeg_data = eeg_data.to(device)
            subject_ids = torch.full((eeg_data.size(0),), extract_id_from_string(sub), dtype=torch.long).to(device)
            eeg_features, _ = eeg_model(eeg_data, subject_ids)
            features_list.append(eeg_features.cpu())
            print(f"Batch {batch_idx+1}/{len(dataloader)}, extracted eeg_features shape: {eeg_features.shape}")
    features_tensor = torch.cat(features_list, dim=0)
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    torch.save(features_tensor, output_filename)
    print(f"EEG features saved to {output_filename}")
    return features_tensor

class EmbeddingDataset(Dataset):
    def __init__(self, c_embeddings=None, h_embeddings=None):
        self.c_embeddings = c_embeddings
        self.h_embeddings = h_embeddings
    def __len__(self):
        return len(self.c_embeddings)
    def __getitem__(self, idx):
        return {"c_embedding": self.c_embeddings[idx], "h_embedding": self.h_embeddings[idx]}
        
# --- 主执行流程 ---
if __name__ == '__main__':
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    main_output_dir = f"output_combined_{timestamp}"
    os.makedirs(main_output_dir, exist_ok=True)
    print(f"本次运行的所有输出将保存在: {main_output_dir}")

    # --- Part 1: 使用预训练的ATMS模型提取EEG特征 (逻辑不变) ---
    print("\n--- Part 1: Extracting EEG Features using pre-trained ATMS model ---")
    config = {
        "data_path": "/data1/wuxia/code/EEG_Image_decode-main/EEG_Image_decode/Preprocessed_data_250Hz",
        "batch_size": 1024,
        "model_path": "/data1/wuxia/code/EEG_Image_decode-main-optimization/Generation/models/contrast/ATMS/sub-08/08-24_00-51/best_model.pth"
    }
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sub = 'sub-08'
    
    print(f'Loading pre-trained ATMS model from: {config["model_path"]}')
    eeg_model = ATMS()
    eeg_model.load_state_dict(torch.load(config["model_path"], map_location=device), strict=False)
    eeg_model.to(device)
    
    print("\nExtracting features for test set...")
    test_dataset = EEGDataset(config['data_path'], subjects=[sub], train=False)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    test_output_file = os.path.join(main_output_dir, f"temp_eeg_features_{sub}_test.pt")
    eeg_features_test = get_eegfeatures(sub, eeg_model, test_loader, device, test_dataset.text_features, test_dataset.img_features, k=200, output_filename=test_output_file)
    
    print("\nExtracting features for train set...")
    train_dataset = EEGDataset(config['data_path'], subjects=[sub], train=True)
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    train_output_file = os.path.join(main_output_dir, f"temp_eeg_features_{sub}_train.pt")
    eeg_features_train = get_eegfeatures(sub, eeg_model, train_loader, device, train_dataset.text_features, train_dataset.img_features, k=200, output_filename=train_output_file)

    # --- Part 2: 训练 Diffusion Prior (逻辑不变) ---
    print("\n--- Part 2: Training Diffusion Prior ---")
    emb_img_train_path = '/data1/wuxia/code/EEG_Image_decode-main/EEG_Image_decode/ViT-H-14_features_train.pt'
    emb_img_train = torch.load(emb_img_train_path)['img_features']
    emb_img_train_4 = emb_img_train.view(1654, 10, 1, 1024).repeat(1, 1, 4, 1).view(-1, 1024)
    
    prior_dataset = EmbeddingDataset(c_embeddings=eeg_features_train, h_embeddings=emb_img_train_4)
    prior_dataloader = DataLoader(prior_dataset, batch_size=1024, shuffle=True, num_workers=8)
    
    diffusion_prior = DiffusionPriorUNet(cond_dim=1024, dropout=0.1).to(device)
    pipe = Pipe(diffusion_prior, device=device)
    
    print("Starting training of Diffusion Prior for 150 epochs...")
    pipe.train(prior_dataloader, num_epochs=150, learning_rate=1e-3)
    
    prior_save_path = os.path.join(main_output_dir, "diffusion_prior.pt")
    torch.save(pipe.diffusion_prior.state_dict(), prior_save_path)
    print(f"Trained Diffusion Prior model saved to: {prior_save_path}")

    # --- Part 3: 生成图像 (注入了低级语义优化) ---
    print("\n--- Part 3: Generating Images with High-level and Low-level Guidance ---")
    pipe.diffusion_prior.load_state_dict(torch.load(prior_save_path, map_location=device))
    test_texts, _ = load_data(train=False) # 用于获取类别名
    
    # ### 新增: 加载VAE和原型库 ###
    print("Loading VAE and prototype libraries for low-level guidance...")
    local_vae_path = "./sdxl-local-cache"
    vae_pipe = DiffusionPipeline.from_pretrained(local_vae_path, torch_dtype=torch.float, variant="fp16", use_safetensors=True)
    vae = vae_pipe.vae.to(device).eval()
    image_processor = VaeImageProcessor()
    
    proto_clip_path = "prototypical_clip_features_train.pt"
    proto_vae_path = "prototypical_latents_train.pt"
    proto_clip_features = torch.load(proto_clip_path, map_location=device)
    proto_vae_latents = torch.load(proto_vae_path, map_location=device)
    # ### 新增结束 ###

    output_image_dir = os.path.join(main_output_dir, f"generated_imgs/{sub}")
    os.makedirs(output_image_dir, exist_ok=True)
    print(f"Generated images will be saved in: {output_image_dir}")
    
    for k in tqdm(range(len(eeg_features_test)), desc="Generating Final Images"):
        eeg_embeds = eeg_features_test[k:k+1].to(device)
        category_name = re.sub(r'[\\/*?:"<>|]', "", test_texts[k])
        
        # --- 步骤A: 高级语义生成 (逻辑不变) ---
        # 使用Diffusion Prior提纯EEG特征，得到高级语义引导信号 h
        with torch.no_grad():
            h_guidance = pipe.generate(
                c_embeds=eeg_embeds, 
                num_inference_steps=50, 
                guidance_scale=5.0
            )
        
        # --- 步骤B: 【新增】根据高级信号，检索匹配的低级原型 ---
        with torch.no_grad():
            similarities = F.cosine_similarity(h_guidance, proto_clip_features, dim=-1)
            best_match_idx = torch.argmax(similarities)
            retrieved_latent = proto_vae_latents[best_match_idx:best_match_idx+1]

        # --- 步骤C: 【修改】结合高低级特征进行生成 ---
        # 1. 将检索到的低级潜向量解码为“草稿”图
        with torch.no_grad():
            decoded_low_level = vae.decode(retrieved_latent / vae.config.scaling_factor).sample
            low_level_image = image_processor.postprocess(decoded_low_level, output_type='pil')[0]
        
        # 2. 创建生成器时，只传入基础配置，不传入“草稿”图
        generator = Generator4Embeds(num_inference_steps=50, device=device, strength=0.8) # <--- 1. 这里不再传入 low_level_image，并且参数名很可能是 strength 而不是 img2img_strength

        # 3. 在调用 generate 方法时，同时传入“草稿”图和高级语义 h
        image = generator.generate(
            image=low_level_image,                                            # <--- 2. 在这里把 low_level_image 作为参数传进去
            prompt_embeds=h_guidance.to(dtype=torch.float16)
        )
        
        # 4. 保存图片
        path = os.path.join(output_image_dir, category_name, f'reconstruction_0.png')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        image.save(path)
            
    print(f"\nImage generation complete for all {len(eeg_features_test)} test samples.")
    print(f"All results for this run are in the directory: {main_output_dir}")