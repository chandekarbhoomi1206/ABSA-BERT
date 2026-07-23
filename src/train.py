import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import ABSADataset, BertABSADataset, Vocabulary
from .models import build_model
from .preprocessing import stratified_split, load_csv
from .utils import get_device, save_json, set_seed


LABELS = ["negative", "neutral", "positive"]


def run_epoch(model, loader, criterion, device, optimizer=None, is_bert=False):
    training = optimizer is not None
    model.train(training)
    total_loss, predictions, labels = 0.0, [], []
    for batch in tqdm(loader, leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            if is_bert:
                inputs = {key: value for key, value in batch.items() if key != "label"}
                logits = model(**inputs).logits
            else:
                logits, _ = model(batch["text"], batch["length"], batch["aspect"], batch["aspect_length"])
            loss = criterion(logits, batch["label"])
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        total_loss += loss.item() * len(batch["label"])
        predictions.extend(logits.argmax(1).detach().cpu().tolist())
        labels.extend(batch["label"].cpu().tolist())
    return total_loss / len(loader.dataset), accuracy_score(labels, predictions), f1_score(labels, predictions, average="macro"), labels, predictions


def main():
    parser = argparse.ArgumentParser(description="Train an ABSA model")
    parser.add_argument("--data", default="data/processed/semeval2014_absa.csv")
    parser.add_argument("--model", choices=["bert", "lstm", "bilstm", "attention"], default="bert")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--pretrained-model", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()

    set_seed(args.seed)
    output = Path(args.output) / args.model
    output.mkdir(parents=True, exist_ok=True)
    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"Training data not found: {args.data}. Prepare SemEval first with "
            "python scripts/prepare_data.py --kaggle-dir data/raw"
        )
    df = load_csv(args.data)
    if df.empty:
        raise ValueError("Training data has no valid negative, neutral, or positive rows.")
    if df["sentiment"].nunique() < 3:
        raise ValueError("Training data must contain negative, neutral, and positive labels.")
    train_df, val_df, test_df = stratified_split(df, args.seed)
    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        frame.to_csv(output / f"{name}.csv", index=False)

    device = get_device()
    print(f"Using device: {device}")
    is_bert = args.model == "bert"
    if is_bert:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)
        loaders = {
            name: DataLoader(BertABSADataset(frame, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=name == "train")
            for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df))
        }
        model_args = {"pretrained_model": args.pretrained_model, "max_length": args.max_length}
        model = AutoModelForSequenceClassification.from_pretrained(args.pretrained_model, num_labels=3).to(device)
        checkpoint_info = {"tokenizer_name": args.pretrained_model}
    else:
        vocab = Vocabulary(list(train_df.text) + list(train_df.aspect))
        loaders = {
            name: DataLoader(ABSADataset(frame, vocab), batch_size=args.batch_size, shuffle=name == "train")
            for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df))
        }
        model_args = {"embed_dim": args.embed_dim, "hidden_dim": args.hidden_dim}
        model = build_model(args.model, len(vocab), **model_args).to(device)
        checkpoint_info = {"vocab": vocab.to_dict()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history, best_f1 = [], -1.0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer, is_bert)
        val_metrics = run_epoch(model, loaders["validation"], criterion, device, is_bert=is_bert)
        row = {"epoch": epoch, "train_loss": train_metrics[0], "train_accuracy": train_metrics[1],
               "train_f1": train_metrics[2], "val_loss": val_metrics[0],
               "val_accuracy": val_metrics[1], "val_f1": val_metrics[2]}
        history.append(row)
        print(f"Epoch {epoch:02d} | train loss {row['train_loss']:.4f} | val F1 {row['val_f1']:.4f}")
        if row["val_f1"] > best_f1:
            best_f1 = row["val_f1"]
            torch.save({"model_state": model.state_dict(), "model_name": args.model,
                        "model_args": model_args, **checkpoint_info}, output / "best_model.pt")

    checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test = run_epoch(model, loaders["test"], criterion, device, is_bert=is_bert)
    report = classification_report(test[3], test[4], labels=[0, 1, 2], target_names=LABELS, zero_division=0, output_dict=True)
    metrics = {"model": args.model, "test_samples": len(test_df), "test_loss": test[0], "test_accuracy": test[1], "test_macro_f1": test[2], "classification_report": report}
    save_json(metrics, output / "metrics.json")
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)

    cm = confusion_matrix(test[3], test[4], labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="Actual", title=f"{args.model.title()} Confusion Matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
