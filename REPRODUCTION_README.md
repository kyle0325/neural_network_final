# Restormer 高斯彩色去噪 — 從頭重現（CSIE 2103 期末）

本專案從頭（不使用任何預訓練權重）重現 **Restormer (CVPR 2022)** 的
**高斯彩色去噪（Gaussian Color Denoising, σ=25）** 任務，於單張 RTX 4090 完成。

> 論文：Restormer: Efficient Transformer for High-Resolution Image Restoration
> 原始碼：https://github.com/swz30/Restormer ｜ arXiv: 2111.09881

---

## 重現結果（σ=25）

| 資料集 | PSNR (dB) | SSIM | 說明 |
|--------|-----------|------|------|
| **CBSD68** | **31.61** | 0.8905 | 主對標（論文 31.79，差距 **-0.18 dB / 達 99.4%**）|
| Kodak | 32.74 | 0.8888 | 多資料集對照 |
| McMaster | 32.96 | 0.8999 | 多資料集對照 |
| Urban100 | 32.36 | 0.9247 | 多資料集對照 |
| **Set14** | **31.50** | 0.8694 | **跨資料集（論文未測）** |

- 模型：26.11 M 參數，從頭訓練 150K iter（論文為 300K）。
- 保底版本 `net_g_24000` = 31.40 dB；最終採用 lr 1e-4 重訓版 = **31.61 dB**。

---

## 環境

- Windows 11 + WSL2 Ubuntu 22.04｜RTX 4090（24 GB）｜CUDA 12.6 driver
- Python 3.10（venv）｜PyTorch 2.6.0+cu124｜BasicSR 1.2.0

```bash
python3 -m venv ~/restormer_env && source ~/restormer_env/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
git clone https://github.com/swz30/Restormer.git && cd Restormer
python setup.py develop --no_cuda_ext
pip install einops natsort tqdm opencv-python scikit-image matplotlib scipy pyyaml tensorboard ninja gdown joblib lmdb
```

## 資料準備

```bash
cd Denoising
python download_data.py --data train-test --noise gaussian   # DFWB 訓練 + 測試集
python generate_patches_dfwb.py                               # 切 512px patch（→ 71,580 個）
# 跨資料集 Set14：
#   置於 Datasets/test/Set14/（14 張彩色 PNG）
```

## 訓練（從頭，自動續訓）

設定檔 `Denoising/Options/GaussianColorDenoising_Restormer_retry.yml`（單卡縮減版）：
`num_gpu=1, batch=4, gt_size=128, total_iter=150000, lr=1e-4, mixup=false`，
`pretrain_network_g` 暖啟動自 `net_g_24000.pth`。

```bash
# 自動續訓包裝器：訓練若崩潰自動從最新 checkpoint 重啟，直到跑滿 150K
nohup bash train_auto_resume_retry.sh > train_wrapper_retry.log 2>&1 &
tail -f train_retry.log     # 看進度
```

## 評估

```bash
cd Denoising
python eval_restormer.py \
  --config Options/GaussianColorDenoising_Restormer_retry.yml \
  --weights ../experiments/GaussianColorDenoising_Restormer_retry/models/net_g_latest.pth \
  --datasets CBSD68,Kodak,McMaster,Urban100,Set14 --sigmas 25 --save_samples
```

---

## 與論文的差距分析

CBSD68 σ=25：本次 **31.61** vs 論文 **31.79**（-0.18 dB）。主因：

1. **訓練量縮減**：150K iter（論文 300K 的 50%），受單卡與時程限制。
2. **無 progressive learning**：固定 128px patch（論文 128→384 漸進），全解析度泛化略弱。
3. **學習率 / batch**：論文有效 batch = 64（8 卡 × 8），本次 = 4（1 卡 × 4，1/16）。

**改善方向**：依 linear scaling rule 調 LR、多卡跑滿 300K + progressive learning。

---

## 重現過程踩雷與修正（對原 repo 在 PyTorch 2.6 / numpy 2.x 的相容性修補）

1. `download_data.py`：`gdrive` CLI 不存在 → 改用 `gdown`。
2. `generate_patches_dfwb.py`：`np.int` 已移除 → 改 `int`。
3. `basicsr/data/paired_image_dataset.py`：補匯入 `scandir`；`Dataset_GaussianDenoising`
   的 `self.paths[index]['gt_path']` → `self.paths[index]`（path 為字串）。
4. `eval_restormer.py`：`np.random.normal` 回傳 float64 → 加噪後 `.astype(np.float32)`。

### 訓練穩定性事件（Discussion 素材）
- 多次 `libtorch_cpu.so` **SIGSEGV** → 以 bash 外層 while 迴圈自動續訓（`train_auto_resume*.sh`）解決。
- 初版 lr 3e-4 在 iter 27000 **數值發散**（loss 凍結→nan）。根因為有效 batch 縮小 16× 未縮放 LR；
  改 lr 1e-4 + 關 mixup 後，從 `net_g_24000`（發散前最佳）暖啟動，穩定收斂至 31.61 dB。
