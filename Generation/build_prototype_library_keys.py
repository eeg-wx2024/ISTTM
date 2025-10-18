import os
import torch
from PIL import Image
import json
from tqdm import tqdm
import open_clip

print("--- 初始化设置和加载CLIP模型 ---")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

try:
    vlmodel, _, preprocess_train = open_clip.create_model_and_transforms(
        'ViT-H-14', pretrained='laion2b_s32b_b79k', precision='fp32', device=device
    )
    print("OpenCLIP ViT-H-14 model loaded successfully.")
except Exception as e:
    print(f"加载CLIP模型失败: {e}")
    exit()

try:
    config_path = "data_config_low.json"
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    img_directory_training = config["img_directory_training"]
    print("数据路径配置加载成功。")
except FileNotFoundError:
    print(f"Error: `{config_path}` not found.")
    exit()

def generate_clip_prototypes():
    prototypical_features = []
    class_folders = sorted([d for d in os.listdir(img_directory_training) if os.path.isdir(os.path.join(img_directory_training, d))])
    
    print(f"找到 {len(class_folders)} 个图片类别。开始生成原型CLIP特征...")
    
    for class_folder in tqdm(class_folders, desc="Processing Classes"):
        folder_path = os.path.join(img_directory_training, class_folder)
        image_files = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path)
                              if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if not image_files: continue

        class_features_list = []
        batch_size = 64
        for i in range(0, len(image_files), batch_size):
            batch_paths = image_files[i:i+batch_size]
            try:
                pil_images = [Image.open(p).convert("RGB") for p in batch_paths]
                image_tensors = torch.stack([preprocess_train(img) for img in pil_images]).to(device)
                with torch.no_grad():
                    features = vlmodel.encode_image(image_tensors)
                    features /= features.norm(dim=-1, keepdim=True)
                    class_features_list.append(features)
            except Exception as e:
                print(f"处理图片批次时出错: {e}")
                continue
        
        if not class_features_list: continue
        all_class_features = torch.cat(class_features_list, dim=0)
        prototype_feature = torch.mean(all_class_features, dim=0, keepdim=True)
        prototypical_features.append(prototype_feature.cpu())

    final_tensor = torch.cat(prototypical_features, dim=0)
    print(f"原型CLIP特征生成完毕。最终张量维度: {final_tensor.shape}")
    return final_tensor

if __name__ == '__main__':
    prototypes = generate_clip_prototypes()
    output_filename = "prototypical_clip_features_train.pt"
    torch.save(prototypes, output_filename)
    print(f"所有类别的平均CLIP特征已成功保存到: {output_filename}")