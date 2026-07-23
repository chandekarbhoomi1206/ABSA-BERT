import pandas as pd

from src.dataset import ABSADataset, Vocabulary
from src.models import AspectAttentionBiLSTM, BiLSTMClassifier, LSTMClassifier
from src.preprocessing import clean_text, stratified_split


def test_clean_text():
    assert clean_text("Great! Visit https://x.com 😊") == "great visit"


def test_models_shapes():
    vocab = Vocabulary(["food is good", "food"])
    frame = pd.DataFrame({"text": ["food is good"], "aspect": ["food"], "sentiment": ["positive"]})
    batch = ABSADataset(frame, vocab)[0]
    args = [batch[key].unsqueeze(0) for key in ("text", "length", "aspect", "aspect_length")]
    for model in (LSTMClassifier(len(vocab)), BiLSTMClassifier(len(vocab)), AspectAttentionBiLSTM(len(vocab))):
        logits, _ = model(*args)
        assert logits.shape == (1, 3)


def test_split_sizes():
    rows = [{"text": f"text {i}", "aspect": "item", "sentiment": label}
            for label in ("negative", "neutral", "positive") for i in range(10)]
    train, val, test = stratified_split(pd.DataFrame(rows))
    assert len(train) + len(val) + len(test) == 30

