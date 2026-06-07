## 自製 evaluation 腳本 — Restormer 彩色高斯去噪（CSIE 2103 期末重現）
## 一次完成：載入自訓 checkpoint → 加噪 → 去噪 → 當場計算 PSNR/SSIM
## 與官方 test/evaluate 兩段式流程結果一致（相同加噪協定、相同 PSNR 算法）
##
## 用法（在 ~/Restormer/Denoising 下執行）：
##   python eval_restormer.py                                   # 預設：net_g_latest，CBSD68，σ=25
##   python eval_restormer.py --sigmas 15,25,50                 # 多個噪聲等級
##   python eval_restormer.py --datasets CBSD68,Kodak,Urban100  # 多個測試集
##   python eval_restormer.py --weights experiments/GaussianColorDenoising_Restormer/models/net_g_50000.pth

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from glob import glob
from natsort import natsorted
from skimage import img_as_ubyte

from basicsr.models.archs.restormer_arch import Restormer
import utils

# ---------------- 參數 ----------------
parser = argparse.ArgumentParser(description='Restormer 彩色高斯去噪評估（自製）')
parser.add_argument('--config', default='Options/GaussianColorDenoising_Restormer.yml', type=str,
                    help='讀取 network_g 架構設定的 yml')
parser.add_argument('--weights',
                    default='experiments/GaussianColorDenoising_Restormer/models/net_g_latest.pth',
                    type=str, help='自訓 checkpoint 路徑')
parser.add_argument('--input_dir', default='./Datasets/test/', type=str, help='測試集根目錄')
parser.add_argument('--datasets', default='CBSD68', type=str, help='逗號分隔，如 CBSD68,Kodak,Urban100,McMaster')
parser.add_argument('--sigmas', default='25', type=str, help='逗號分隔的噪聲等級，如 15,25,50')
parser.add_argument('--save_dir', default='./results/eval', type=str, help='存樣本圖（每個資料集存第一張的乾淨/加噪/去噪三連圖）')
parser.add_argument('--save_samples', action='store_true', help='是否輸出樣本對比圖')
args = parser.parse_args()

factor = 8  # 影像邊長須補成 8 的倍數（Restormer 4 層下採樣需求）

# ---------------- 載入模型架構 ----------------
with open(args.config, mode='r') as f:
    cfg = yaml.safe_load(f)
cfg['network_g'].pop('type', None)

model = Restormer(**cfg['network_g'])

# 載入 checkpoint（BasicSR 存於 'params'；相容 'params_ema' 與裸 state_dict）
ckpt = torch.load(args.weights, map_location='cpu')
if 'params' in ckpt:
    state = ckpt['params']
elif 'params_ema' in ckpt:
    state = ckpt['params_ema']
else:
    state = ckpt
model.load_state_dict(state, strict=True)
model.cuda().eval()
print(f'已載入權重：{args.weights}')
print(f'參數量：{sum(p.numel() for p in model.parameters())/1e6:.2f} M')

datasets = [d.strip() for d in args.datasets.split(',')]
sigmas = [int(s) for s in args.sigmas.split(',')]

if args.save_samples:
    os.makedirs(args.save_dir, exist_ok=True)

# ---------------- 評估 ----------------
print('\n' + '=' * 60)
print(f'{"資料集":<12}{"σ":>5}{"PSNR(dB)":>12}{"SSIM":>10}{"張數":>8}')
print('=' * 60)

summary = []
for dataset in datasets:
    inp_dir = os.path.join(args.input_dir, dataset)
    files = natsorted(glob(os.path.join(inp_dir, '*.png')) + glob(os.path.join(inp_dir, '*.tif')))
    if len(files) == 0:
        print(f'{dataset:<12} 找不到測試圖，略過')
        continue

    for sigma in sigmas:
        psnr_list, ssim_list = [], []
        for idx, fpath in enumerate(files):
            torch.cuda.empty_cache()
            # 乾淨圖（uint8 RGB）→ [0,1] float
            clean = utils.load_img(fpath)
            clean_f = np.float32(clean) / 255.

            # 加入固定種子的高斯噪聲（與官方協定一致，確保可重現）
            np.random.seed(0)
            noisy_f = clean_f + np.random.normal(0, sigma / 255., clean_f.shape)

            # 轉 tensor，補邊到 8 的倍數
            inp = torch.from_numpy(noisy_f.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).cuda()
            h, w = inp.shape[2], inp.shape[3]
            H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
            padh, padw = H - h if h % factor != 0 else 0, W - w if w % factor != 0 else 0
            inp = F.pad(inp, (0, padw, 0, padh), 'reflect')

            with torch.no_grad():
                out = model(inp)

            # 去補邊、clamp、轉回 uint8 RGB
            out = out[:, :, :h, :w]
            out = torch.clamp(out, 0, 1).cpu().permute(0, 2, 3, 1).squeeze(0).numpy()
            restored = img_as_ubyte(out)

            psnr_list.append(utils.calculate_psnr(clean, restored))
            ssim_list.append(utils.calculate_ssim(clean, restored))

            # 存第一張的對比圖供報告使用
            if args.save_samples and idx == 0:
                noisy_u8 = img_as_ubyte(np.clip(noisy_f, 0, 1))
                tag = f'{dataset}_sigma{sigma}'
                utils.save_img(os.path.join(args.save_dir, f'{tag}_1_clean.png'), clean)
                utils.save_img(os.path.join(args.save_dir, f'{tag}_2_noisy.png'), noisy_u8)
                utils.save_img(os.path.join(args.save_dir, f'{tag}_3_denoised.png'), restored)

        avg_psnr = sum(psnr_list) / len(psnr_list)
        avg_ssim = sum(ssim_list) / len(ssim_list)
        print(f'{dataset:<12}{sigma:>5}{avg_psnr:>12.2f}{avg_ssim:>10.4f}{len(files):>8}')
        summary.append((dataset, sigma, avg_psnr, avg_ssim, len(files)))

print('=' * 60)
print('\n論文參考值（CBSD68）：σ=15 → 34.40 dB、σ=25 → 31.79 dB、σ=50 → 28.60 dB')
print('（本次為縮減訓練，差距分析請見 Excel / 報告 Discussion）')
