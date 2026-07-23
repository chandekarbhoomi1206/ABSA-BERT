from collections import Counter

import torch
from torch.utils.data import Dataset

from .preprocessing import LABEL_MAP, tokenize


PAD, UNK = "<pad>", "<unk>"


class Vocabulary:
    def __init__(self, texts=None, min_freq: int = 1):
        self.itos = [PAD, UNK]
        if texts is not None:
            counts = Counter(token for text in texts for token in tokenize(text))
            self.itos += sorted(word for word, count in counts.items() if count >= min_freq)
        self.stoi = {word: index for index, word in enumerate(self.itos)}

    def encode(self, text: str, max_len: int) -> tuple[list[int], int]:
        ids = [self.stoi.get(token, 1) for token in tokenize(text)][:max_len]
        length = max(1, len(ids))
        return ids + [0] * (max_len - len(ids)), length

    def to_dict(self):
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data):
        vocab = cls()
        vocab.itos = data["itos"]
        vocab.stoi = {word: index for index, word in enumerate(vocab.itos)}
        return vocab

    def __len__(self):
        return len(self.itos)


class ABSADataset(Dataset):
    def __init__(self, dataframe, vocab: Vocabulary, max_len: int = 80, max_aspect_len: int = 10):
        self.df = dataframe.reset_index(drop=True)
        self.vocab = vocab
        self.max_len = max_len
        self.max_aspect_len = max_aspect_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        text_ids, length = self.vocab.encode(row.text, self.max_len)
        aspect_ids, aspect_length = self.vocab.encode(row.aspect, self.max_aspect_len)
        return {
            "text": torch.tensor(text_ids, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
            "aspect": torch.tensor(aspect_ids, dtype=torch.long),
            "aspect_length": torch.tensor(aspect_length, dtype=torch.long),
            "label": torch.tensor(LABEL_MAP[row.sentiment], dtype=torch.long),
        }


class BertABSADataset(Dataset):
    """SemEval rows encoded as ``review [SEP] aspect`` for BERT."""
    def __init__(self, dataframe, tokenizer, max_length: int = 128):
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        encoded = self.tokenizer(
            row.text, row.aspect, truncation=True, padding="max_length",
            max_length=self.max_length, return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["label"] = torch.tensor(LABEL_MAP[row.sentiment], dtype=torch.long)
        return item

