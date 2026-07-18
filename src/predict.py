import argparse

import torch

from .dataset import Vocabulary
from .models import build_model
from .preprocessing import tokenize


LABELS = ["negative", "neutral", "positive"]


def predict(checkpoint_path: str, text: str, aspect: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    model = build_model(checkpoint["model_name"], len(vocab), **checkpoint["model_args"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    text_ids, length = vocab.encode(text, 80)
    aspect_ids, aspect_length = vocab.encode(aspect, 10)
    tensors = [torch.tensor([item], device=device) for item in (text_ids, length, aspect_ids, aspect_length)]
    with torch.no_grad():
        logits, attention = model(*tensors)
        probabilities = torch.softmax(logits, dim=1)[0]
    result = {label: round(probabilities[i].item(), 4) for i, label in enumerate(LABELS)}
    result["prediction"] = LABELS[probabilities.argmax().item()]
    if attention is not None:
        tokens = tokenize(text)[:80]
        result["top_attention_words"] = sorted(zip(tokens, attention[0, :len(tokens)].cpu().tolist()), key=lambda x: x[1], reverse=True)[:5]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/attention/best_model.pt")
    parser.add_argument("--text", required=True)
    parser.add_argument("--aspect", required=True)
    args = parser.parse_args()
    print(predict(args.checkpoint, args.text, args.aspect))


if __name__ == "__main__":
    main()

