#!/usr/bin/env bash
# Restormer 自動續訓包裝器
# 訓練若因 PyTorch segfault 等原因崩潰，自動從最新 checkpoint 續訓，直到跑滿 TARGET。
# 用法： cd ~/Restormer && nohup bash train_auto_resume.sh > train_wrapper.log 2>&1 &
# 監看： tail -f ~/Restormer/train_wrapper.log

cd /home/okyleo/Restormer || exit 1
PYTHON=/home/okyleo/restormer_env/bin/python   # venv 的 python（避免 PATH 沒啟動 venv 而找不到）
CONFIG=Denoising/Options/GaussianColorDenoising_Restormer_retry.yml
STATES=experiments/GaussianColorDenoising_Restormer_retry/training_states
LOG=train_retry.log
TARGET=150000
ATTEMPT=0

# 取 train.log 中出現過的最大 iter
# 注意：只看含 "epoch:" 的訓練進度行，避免抓到設定檔傾印裡的 "total_iter: 150000"
max_iter() {
  grep 'epoch:' "$LOG" 2>/dev/null | grep -oE 'iter: *[0-9,]+' | tr -d ' ,' | sed 's/iter://' | sort -n | tail -1
}

while true; do
  ATTEMPT=$((ATTEMPT + 1))

  # 完成判斷：已達 TARGET 就結束
  CUR=$(max_iter)
  if [ -n "$CUR" ] && [ "$CUR" -ge "$TARGET" ]; then
    echo "[wrapper] ✅ 已達 $TARGET iter，訓練完成。($(date '+%F %T'))"
    break
  fi

  # 將 resume_state 指向最新的 .state（崩潰後從這裡接續）
  LATEST=$(ls -t "$STATES"/*.state 2>/dev/null | head -1)
  if [ -n "$LATEST" ]; then
    sed -i "s|resume_state:.*|resume_state: ./$LATEST|" "$CONFIG"
    echo "[wrapper] 第 $ATTEMPT 次啟動：從 $LATEST 續訓 ($(date '+%F %T'))"
  else
    echo "[wrapper] 第 $ATTEMPT 次啟動：從頭開始 ($(date '+%F %T'))"
  fi

  # 執行訓練（輸出 append 到 train.log）
  "$PYTHON" basicsr/train.py -opt "$CONFIG" >> "$LOG" 2>&1
  EXIT=$?

  CUR=$(max_iter)
  echo "[wrapper] python 退出（code=$EXIT），目前最大 iter=$CUR ($(date '+%F %T'))"

  if [ -n "$CUR" ] && [ "$CUR" -ge "$TARGET" ]; then
    echo "[wrapper] ✅ 已達 $TARGET iter，訓練完成。"
    break
  fi

  echo "[wrapper] ⚠ 未完成（可能 segfault 崩潰），10 秒後自動續訓…"
  sleep 10
done

echo "[wrapper] === 結束。最終最大 iter=$(max_iter) ==="
