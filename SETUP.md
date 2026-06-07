# Restormer 環境安裝紀錄

環境：Windows 11 + WSL2 Ubuntu 22.04 + RTX 4090

---

## 前置確認

```bash
# 確認 GPU 可見
nvidia-smi

# 確認 Python 版本（系統內建）
python3 --version  # Python 3.10.12
```

---

## Step 1：建立 venv 虛擬環境

```bash
python3 -m venv ~/restormer_env
source ~/restormer_env/bin/activate
# 提示符前會出現 (restormer_env) 代表啟動成功
```

---

## Step 2：安裝 PyTorch（CUDA 12.4）

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

確認 GPU 可用：

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# 輸出應為：True / NVIDIA GeForce RTX 4090
```

---

## Step 3：Clone Restormer

```bash
cd ~
git clone https://github.com/swz30/Restormer.git
cd Restormer
```

---

## Step 4：安裝 basicsr 框架

```bash
# 此 repo 無 requirements.txt，直接執行 setup.py
python setup.py develop --no_cuda_ext
```

---

## Step 5：安裝額外依賴

```bash
pip install einops natsort tqdm opencv-python scikit-image matplotlib scipy pyyaml tensorboard ninja
```

確認安裝正常：

```bash
python -c "import torch; import einops; import cv2; print('All OK')"
```

---

## 每次開啟環境

```bash
source ~/restormer_env/bin/activate
cd ~/Restormer
```

---

## 注意事項

- `~/restormer_env/`：Python 套件資料夾，不放專案程式碼
- `~/Restormer/`：專案程式碼目錄
- 此環境與 `~/Dolphin/venv310`、`~/Dolphin/venv_wsl` 完全隔離，互不影響
