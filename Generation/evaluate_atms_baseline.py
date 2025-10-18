import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm
from PIL import Image
import argparse
import random
import datetime

def seed_everything(seed=42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_image_tensors(image_dir):
    """加载一个目录下的所有图片，并转换为一个Tensor。"""
    tensor_list = []
    
    try:
        if not os.path.exists(image_dir) or not os.listdir(image_dir):
            print(f"Error: Directory is empty or does not exist: {image_dir}")
            return torch.empty(0)
        
        first_item_path = os.path.join(image_dir, os.listdir(image_dir)[0])
        if os.path.isdir(first_item_path):
            folder_iterator = sorted(os.listdir(image_dir))
            is_flat_dir = False
        else:
            folder_iterator = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            is_flat_dir = True
    except Exception as e:
        print(f"Error accessing directory {image_dir}: {e}")
        return torch.empty(0)

    for item_name in tqdm(folder_iterator, desc=f"Loading images from {image_dir}"):
        if is_flat_dir:
            image_path = os.path.join(image_dir, item_name)
            with Image.open(image_path) as img:
                rgb_img = img.convert("RGB")
                tensor = transforms.ToTensor()(rgb_img)
                tensor_list.append(tensor)
        else:
            folder_path = os.path.join(image_dir, item_name)
            if os.path.isdir(folder_path):
                sorted_images = sorted(os.listdir(folder_path))
                for image_name in sorted_images:
                    if image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_path = os.path.join(folder_path, image_name)
                        with Image.open(image_path) as img:
                            rgb_img = img.convert("RGB")
                            tensor = transforms.ToTensor()(rgb_img)
                            tensor_list.append(tensor)
                        
    if not tensor_list:
        print(f"Warning: No images found in {image_dir}")
        return torch.empty(0)
        
    return torch.stack(tensor_list, dim=0)

def show(imgs, figsize, save_path=None):
    """将Tensor网格可视化并保存为图片文件。"""
    if not isinstance(imgs, list):
        imgs = [imgs]
    fig, axs = plt.subplots(ncols=len(imgs), squeeze=False, figsize=figsize)
    for i, img in enumerate(imgs):
        img = img.detach()
        img = transforms.ToPILImage()(img)
        axs[0, i].imshow(np.asarray(img))
        axs[0, i].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
        plt.close()

@torch.no_grad()
def two_way_identification(all_brain_recons, all_images, model, preprocess, device, feature_layer=None, return_avg=True):
    """计算2-way identification准确率。"""
    preds = model(torch.stack([preprocess(recon) for recon in all_brain_recons], dim=0).to(device))
    reals = model(torch.stack([preprocess(indiv) for indiv in all_images], dim=0).to(device))
    if feature_layer is None:
        preds = preds.float().flatten(1).cpu().numpy()
        reals = reals.float().flatten(1).cpu().numpy()
    else:
        preds = preds[feature_layer].float().flatten(1).cpu().numpy()
        reals = reals[feature_layer].float().flatten(1).cpu().numpy()

    r = np.corrcoef(reals, preds)
    r = r[:len(all_images), len(all_images):]
    congruents = np.diag(r)

    success = r < congruents[:, np.newaxis]
    np.fill_diagonal(success, 0)
    success_cnt = np.sum(success, axis=1)

    if return_avg:
        perf = np.mean(success_cnt) / (len(all_images)-1)
        return perf
    else:
        return success_cnt, len(all_images)-1

def main():
    parser = argparse.ArgumentParser(description="Calculate metrics for reconstructed brain images.")
    
    parser.add_argument('--recon_dir', type=str, 
                        default='./output_20250824_173315/generated_imgs/sub-08', 
                        help="Path to your generated/reconstructed images.")
    
    parser.add_argument('--original_dir', type=str, 
                        default='/data1/wuxia/code/EEG_Image_decode-main/test_images', 
                        help="Path to the original ground truth test images.")
    
    parser.add_argument('--output_dir', type=str, 
                        default=None, 
                        help="Directory to save results. If not specified, a timestamped folder will be created.")
    
    parser.add_argument('--gpu', type=str, 
                        default="cuda:0", 
                        help="GPU device to use.")
    
    args = parser.parse_args()

    if args.output_dir is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"evaluation_results_{timestamp}"
    
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"All evaluation results will be saved in: {args.output_dir}")

    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    seed_everything(seed=42)
    
    # --- 1. 加载数据 ---
    print("\n--- Step 1: Loading and Preparing Images ---")
    all_brain_recons = get_image_tensors(args.recon_dir)
    all_images = get_image_tensors(args.original_dir)

    if all_brain_recons.numel() == 0 or all_images.numel() == 0:
        print("Could not load images from one or both directories. Exiting.")
        sys.exit(1)
        
    print(f"Loaded {all_images.shape[0]} original images.")
    print(f"Loaded {all_brain_recons.shape[0]} reconstructed images.")

    if all_images.shape[0] != all_brain_recons.shape[0]:
        print(f"Warning: Number of original images ({all_images.shape[0]}) does not match reconstructed images ({all_brain_recons.shape[0]}). Truncating to the smaller size.")
        min_count = min(all_images.shape[0], all_brain_recons.shape[0])
        all_images = all_images[:min_count]
        all_brain_recons = all_brain_recons[:min_count]

    all_images = all_images.to(device)
    all_brain_recons = all_brain_recons.to(device)

    # --- 2. 可视化对比 ---
    print("\n--- Step 2: Generating Visualization ---")
    imsize = 256
    all_images_resized = transforms.Resize((imsize,imsize), antialias=True)(all_images)
    all_brain_recons_resized = transforms.Resize((imsize,imsize), antialias=True)(all_brain_recons)
    
    num_samples = min(15, len(all_images_resized))
    indices = np.random.choice(len(all_images_resized), num_samples, replace=False)

    all_interleaved = torch.zeros(num_samples * 2, 3, imsize, imsize)
    for i, idx in enumerate(indices):
        all_interleaved[i*2] = all_images_resized[idx]
        all_interleaved[i*2+1] = all_brain_recons_resized[idx]

    grid = make_grid(all_interleaved, nrow=num_samples, padding=2)
    visualization_path = os.path.join(args.output_dir, "reconstruction_comparison.png")
    show(grid, figsize=(20, 4), save_path=visualization_path)

    # --- 3. 计算各项指标 ---
    print("\n--- Step 3: Calculating Metrics ---")
    metrics = {}

    # PixCorr
    print("Calculating PixCorr...")
    preprocess_pixcorr = transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)
    all_images_flattened = preprocess_pixcorr(all_images).reshape(len(all_images), -1).cpu().numpy()
    all_brain_recons_flattened = preprocess_pixcorr(all_brain_recons).reshape(len(all_brain_recons), -1).cpu().numpy()
    corrs = [np.corrcoef(all_images_flattened[i], all_brain_recons_flattened[i])[0, 1] for i in range(len(all_images_flattened))]
    metrics["PixCorr"] = np.mean(corrs)
    print(f"PixCorr: {metrics['PixCorr']:.4f}")

    # SSIM
    from skimage.color import rgb2gray
    from skimage.metrics import structural_similarity as ssim
    print("Calculating SSIM...")
    preprocess_ssim = transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)
    img_gray = rgb2gray(preprocess_ssim(all_images).permute((0,2,3,1)).cpu().numpy())
    recon_gray = rgb2gray(preprocess_ssim(all_brain_recons).permute((0,2,3,1)).cpu().numpy())
    ssim_scores = [ssim(rec, im, data_range=1.0) for im, rec in zip(img_gray, recon_gray)]
    metrics["SSIM"] = np.mean(ssim_scores)
    print(f"SSIM: {metrics['SSIM']:.4f}")

    # AlexNet
    from torchvision.models import alexnet, AlexNet_Weights
    from torchvision.models.feature_extraction import create_feature_extractor
    print("Calculating AlexNet metrics...")
    alex_weights = AlexNet_Weights.IMAGENET1K_V1
    alex_model = create_feature_extractor(alexnet(weights=alex_weights), return_nodes=['features.4','features.11']).to(device).eval().requires_grad_(False)
    preprocess_alex = alex_weights.transforms()
    metrics["AlexNet(2)"] = two_way_identification(all_brain_recons.float(), all_images.float(), alex_model, preprocess_alex, device, 'features.4')
    print(f"AlexNet(2) 2-way Percent Correct: {metrics['AlexNet(2)']:.4f}")
    metrics["AlexNet(5)"] = two_way_identification(all_brain_recons.float(), all_images.float(), alex_model, preprocess_alex, device, 'features.11')
    print(f"AlexNet(5) 2-way Percent Correct: {metrics['AlexNet(5)']:.4f}")

    # InceptionV3
    from torchvision.models import inception_v3, Inception_V3_Weights
    print("Calculating InceptionV3 metric...")
    inc_weights = Inception_V3_Weights.DEFAULT
    inception_model = create_feature_extractor(inception_v3(weights=inc_weights), return_nodes=['avgpool']).to(device).eval().requires_grad_(False)
    preprocess_inc = inc_weights.transforms()
    metrics["InceptionV3"] = two_way_identification(all_brain_recons, all_images, inception_model, preprocess_inc, device, 'avgpool')
    print(f"InceptionV3 2-way Percent Correct: {metrics['InceptionV3']:.4f}")

    # CLIP
    import clip
    print("Calculating CLIP metric...")
    clip_model, _ = clip.load("ViT-L/14", device=device)
    clip_model.eval().requires_grad_(False)
    preprocess_clip = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    ])
    metrics["CLIP"] = two_way_identification(all_brain_recons, all_images, clip_model.encode_image, preprocess_clip, device)
    print(f"CLIP 2-way Percent Correct: {metrics['CLIP']:.4f}")

    # SwAV
    print("Calculating SwAV metric...")
    swav_model = torch.hub.load('facebookresearch/swav:main', 'resnet50', force_reload=False)
    # [修正] 添加 .requires_grad_(False) 来关闭梯度计算
    swav_model = create_feature_extractor(swav_model, return_nodes=['avgpool']).to(device).eval().requires_grad_(False)
    preprocess_swav = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    gt_swav = swav_model(preprocess_swav(all_images))['avgpool'].flatten(1).cpu().numpy()
    fake_swav = swav_model(preprocess_swav(all_brain_recons))['avgpool'].flatten(1).cpu().numpy()
    metrics["SwAV"] = np.mean([1 - sp.spatial.distance.correlation(gt_swav[i], fake_swav[i]) for i in range(len(gt_swav))])
    print(f"SwAV Correlation: {metrics['SwAV']:.4f}")

    # --- 4. 汇总并保存结果 ---
    print("\n--- Step 4: Saving Results ---")
    df = pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"])
    
    print("\n--- Evaluation Metrics Summary ---")
    print(df.to_string(index=False))

    csv_path = os.path.join(args.output_dir, "evaluation_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nMetrics saved to {csv_path}")

if __name__ == '__main__':
    main()