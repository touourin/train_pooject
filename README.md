# 中文文本分类（PyTorch）

本项目提供一个可直接运行的中文文本分类基线：

- `TextCNN`（默认，训练快，便于调参）
- `BERT`（可选，通常效果更好）
- 支持自动划分验证集、早停、学习率调度器
- 支持原始 CSV 自动清洗

## 1. 环境安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 真实数据模板

模板文件：`data/real_data_template.csv`

```csv
text,label
请把这行替换成你的真实体育文本,体育
请把这行替换成你的真实财经文本,财经
请把这行替换成你的真实科技文本,科技
```

建议你复制为 `data/real_data.csv` 后填入真实样本。

## 3. 自动清洗数据

清洗规则：
- 去空文本/空标签
- 空白归一化（多空格、换行、制表符）
- 文本长度过滤（默认 `2~256`）
- 去重（默认按 `text+label` 去重）

```bash
python -m src.preprocess \
  --input_path data/real_data.csv \
  --output_path data/real_train_clean.csv
```

## 4. 一键训练（清洗 + TextCNN）

```bash
bash scripts/run_textcnn.sh data/real_data.csv data/real_train_clean.csv
```

## 5. 手动训练 TextCNN（自动划分验证集）

```bash
python -m src.train \
  --train_path data/real_train_clean.csv \
  --model textcnn \
  --epochs 20 \
  --batch_size 32 \
  --val_ratio 0.1 \
  --scheduler plateau \
  --early_stop_patience 3
```

## 6. 训练 BERT

```bash
python -m src.train \
  --train_path data/real_train_clean.csv \
  --model bert \
  --bert_model_name bert-base-chinese \
  --epochs 3 \
  --batch_size 8 \
  --lr 2e-5 \
  --val_ratio 0.1 \
  --scheduler cosine \
  --early_stop_patience 2
```

## 7. 预测

```bash
python -m src.predict \
  --checkpoint outputs/best_model.pt \
  --text "这款芯片在推理速度上有明显提升"
```

## 8. 常用参数

- `src.preprocess`
- `--text_col`：文本列名（默认 `text`）
- `--label_col`：标签列名（默认 `label`）
- `--keep_duplicates`：保留重复样本
- `--min_text_len` / `--max_text_len`：文本长度过滤范围

- `src.train`
- `--val_path`：验证集路径（可选）
- `--val_ratio`：未提供 `val_path` 时自动划分比例（默认 `0.1`）
- `--scheduler`：`none | plateau | cosine`（默认 `plateau`）
- `--early_stop_patience`：连续多少个 epoch 无提升后停止（默认 `3`，`0` 表示关闭）
- `--early_stop_min_delta`：判定“提升”的最小增量（默认 `0.0`）

## 9. 调参建议

- 先用 `TextCNN` 快速稳定数据和评估流程
- 数据和标签稳定后切 `BERT`
- `TextCNN` 重点调：`max_len`, `embed_dim`, `num_filters`, `kernel_sizes`, `dropout`, `lr`
- `BERT` 重点调：`lr`（常见 `1e-5 ~ 5e-5`）、`batch_size`、`max_len`
