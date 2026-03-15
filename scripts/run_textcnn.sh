#!/usr/bin/env bash
set -euo pipefail

RAW_INPUT="${1:-data/real_data.csv}"
CLEAN_OUTPUT="${2:-data/real_train_clean.csv}"

if [[ ! -f "${RAW_INPUT}" ]]; then
  echo "Input file not found: ${RAW_INPUT}"
  echo "Try: cp data/real_data_template.csv data/real_data.csv"
  exit 1
fi

python -m src.preprocess \
  --input_path "${RAW_INPUT}" \
  --output_path "${CLEAN_OUTPUT}" \
  --min_text_len 2 \
  --max_text_len 256

python -m src.train \
  --train_path "${CLEAN_OUTPUT}" \
  --model textcnn \
  --epochs 20 \
  --batch_size 32 \
  --val_ratio 0.1 \
  --scheduler plateau \
  --early_stop_patience 3 \
  --dropout 0.3 \
  --lr 1e-3 \
  --weight_decay 1e-2
