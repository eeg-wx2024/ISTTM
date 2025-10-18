import os
import torch
import numpy as np
from PIL import Image
import json
from tqdm import tqdm
from diffusers import AutoencoderKL, DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor

# ====================================================================================
# 1. 设置与模型加载
# ====================================================================================
print("--- 初始化设置和加载VAE模型 ---")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 从本地缓存加载全精度的VAE模型
try:
    local_model_path = "./sdxl-local-cache"
    if not os.path.exists(local_model_path):
        raise FileNotFoundError(f"模型路径不存在: {local_model_path}。")
    pipe = DiffusionPipeline.from_pretrained(
        local_model_path, torch_dtype=torch.float, variant="fp16", use_safetensors=True
    )
    vae = pipe.vae.to(device)
    vae.requires_grad_(False)
    vae.eval()
    image_processor = VaeImageProcessor()
    print("Stable Diffusion VAE 已成功加载。")
except Exception as e:
    print(f"加载VAE模型失败: {e}")
    exit()

# 从配置文件加载图片路径
try:
    config_path = "data_config_low.json"
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    img_directory_training = config["img_directory_training"]
    print("数据路径配置加载成功。")
except FileNotFoundError:
    print(f"Error: `{config_path}` not found.")
    exit()

# ====================================================================================
# 2. 核心逻辑：计算每个类别的平均潜向量
# ====================================================================================
def generate_prototypes():
    """
    遍历所有图片类别，为每个类别生成一个平均的VAE潜向量原型。
    """
    prototypical_latents = []
    
    # 获取所有类别文件夹，并按字母顺序排序
    class_folders = sorted([d for d in os.listdir(img_directory_training) if os.path.isdir(os.path.join(img_directory_training, d))])
    
    print(f"找到 {len(class_folders)} 个图片类别。开始生成原型潜向量...")
    
    # 使用tqdm来显示进度条
    for class_folder in tqdm(class_folders, desc="Processing Classes"):
        folder_path = os.path.join(img_directory_training, class_folder)
        image_files = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path)
                              if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        if not image_files:
            continue

        # 存储当前类别所有图片的潜向量
        class_latents_list = []
        
        # 将当前文件夹内的图片分批处理，以防显存不足
        batch_size = 32 
        for i in range(0, len(image_files), batch_size):
            batch_paths = image_files[i:i+batch_size]
            try:
                pil_images = [Image.open(p).convert("RGB") for p in batch_paths]
                image_tensors = image_processor.preprocess(pil_images, height=512, width=512).to(device)
                
                with torch.no_grad():
                    latent_dist = vae.encode(image_tensors).latent_dist
                    mean_latents = latent_dist.mean * vae.config.scaling_factor
                    class_latents_list.append(mean_latents)
            except Exception as e:
                print(f"处理图片批次时出错，已跳过: {e}")
                continue
        
        if not class_latents_list:
            continue

        # 将当前类别的所有潜向量拼接起来
        all_class_latents = torch.cat(class_latents_list, dim=0)
        
        # 计算平均潜向量
        prototype_latent = torch.mean(all_class_latents, dim=0, keepdim=True) # keepdim保持维度为 [1, 4, 64, 64]
        prototypical_latents.append(prototype_latent)

    # 将所有类别的平均潜向量拼接成一个大张量
    final_tensor = torch.cat(prototypical_latents, dim=0)
    print(f"原型潜向量生成完毕。最终张量维度: {final_tensor.shape}")
    
    return final_tensor

# ====================================================================================
# 3. 执行并保存结果
# ====================================================================================
if __name__ == '__main__':
    # 执行生成过程
    prototypes = generate_prototypes()
    
    # 定义新的保存文件名
    output_filename = "prototypical_latents_train.pt"
    
    # 保存结果
    torch.save(prototypes, output_filename)
    print(f"所有类别的平均潜向量已成功保存到: {output_filename}")