import argparse

import torch

from src.data_utils import encode_text
from src.models.bert_classifier import BertClassifier
from src.models.textcnn import TextCNN


def parse_args():
    parser = argparse.ArgumentParser(description="文本分类预测")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def get_device(device_arg: str):
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    device = get_device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    metadata = checkpoint["metadata"]
    model_type = metadata["model_type"]

    label2id = metadata["label2id"]
    id2label = {int(v): k for k, v in label2id.items()}

    if model_type == "textcnn":
        vocab = metadata["vocab"]
        model = TextCNN(
            vocab_size=len(vocab),
            embed_dim=metadata["embed_dim"],
            num_classes=len(label2id),
            num_filters=metadata["num_filters"],
            kernel_sizes=tuple(metadata["kernel_sizes"]),
            dropout=metadata["dropout"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        input_ids = encode_text(args.text, vocab, metadata["max_len"])
        x = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=x)
            pred_id = int(torch.argmax(logits, dim=-1).item())
    else:
        from transformers import AutoTokenizer

        model = BertClassifier(
            model_name=metadata["bert_model_name"],
            num_classes=len(label2id),
            dropout=metadata["dropout"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(metadata["bert_model_name"])
        encoded = tokenizer(
            args.text,
            truncation=True,
            padding="max_length",
            max_length=metadata["max_len"],
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded.get("attention_mask"),
                token_type_ids=encoded.get("token_type_ids"),
            )
            pred_id = int(torch.argmax(logits, dim=-1).item())

    print(f"Text: {args.text}")
    print(f"Predicted label: {id2label[pred_id]}")


if __name__ == "__main__":
    main()
