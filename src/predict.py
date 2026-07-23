import argparse
from time import perf_counter

import torch

from .dataset import Vocabulary
from .models import build_model
from .preprocessing import tokenize
from .utils import get_device


LABELS = ["negative", "neutral", "positive"]


def predict(checkpoint_path: str, text: str, aspect: str):
    started_at = perf_counter()
    device = get_device()
    # Streamlit executes inference in its own worker context. Loading a
    # serialized checkpoint directly onto Intel XPU can fail there even though
    # the same checkpoint works in a command-line process. Load CPU tensors
    # first, then copy the model and input tensors to the chosen accelerator.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name_in_checkpoint = str(checkpoint.get("model_name", "")).lower()
    # BERT checkpoints do not have a word vocabulary. Detect them from their
    # metadata as well, so a checkpoint produced by an earlier app version is
    # not accidentally sent through the LSTM inference path.
    is_bert = (
        model_name_in_checkpoint == "bert"
        or "tokenizer_name" in checkpoint
        or "pretrained_model" in checkpoint.get("model_args", {})
    )
    if is_bert:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model_name = checkpoint["model_args"]["pretrained_model"]
        tokenizer = AutoTokenizer.from_pretrained(checkpoint.get("tokenizer_name", model_name))
        # SDPA does not return attention tensors. Eager attention lets the
        # dashboard show the requested token-attention visualisation.
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, attn_implementation="eager"
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        encoded = tokenizer(text, aspect, truncation=True, max_length=checkpoint["model_args"].get("max_length", 128), return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(**encoded, output_attentions=True)
            logits = output.logits
            probabilities = torch.softmax(logits, dim=1)[0]
        attention = output.attentions[-1][0, :, 0, :].mean(0) if output.attentions else None
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
    else:
        if "vocab" not in checkpoint:
            raise ValueError(
                "This checkpoint is neither a recognised BERT checkpoint nor an LSTM checkpoint. "
                "Retrain the selected model to create a compatible best_model.pt file."
            )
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
        tokens = tokenize(text)[:80]
    result = {label: round(probabilities[i].item(), 4) for i, label in enumerate(LABELS)}
    result["prediction"] = LABELS[probabilities.argmax().item()]
    result["confidence"] = round(probabilities.max().item(), 4)
    result["inference_ms"] = round((perf_counter() - started_at) * 1000, 1)
    if attention is not None:
        weights = attention[:len(tokens)].detach().cpu().tolist() if is_bert else attention[0, :len(tokens)].cpu().tolist()
        words = [(token.replace("##", ""), weight) for token, weight in zip(tokens, weights) if token not in {"[CLS]", "[SEP]", "[PAD]"}]
        result["top_attention_words"] = sorted(words, key=lambda x: x[1], reverse=True)[:5]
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

