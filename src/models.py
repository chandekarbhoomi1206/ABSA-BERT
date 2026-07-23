import math

import torch
from torch import nn


class LSTMClassifier(nn.Module):
    """Context-only LSTM baseline."""
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, num_classes)

    def forward(self, text, length, aspect=None, aspect_length=None):
        embedded = self.dropout(self.embedding(text))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, length.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.output(self.dropout(hidden[-1])), None


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM baseline without aspect attention."""
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, text, length, aspect=None, aspect_length=None):
        embedded = self.dropout(self.embedding(text))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, length.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        features = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.output(self.dropout(features)), None


class AspectAttentionBiLSTM(nn.Module):
    """BiLSTM with aspect-conditioned dot-product attention."""
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.aspect_projection = nn.Linear(embed_dim, hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, text, length, aspect, aspect_length):
        text_emb = self.dropout(self.embedding(text))
        aspect_emb = self.embedding(aspect)
        aspect_mask = (aspect != 0).unsqueeze(-1)
        aspect_vector = (aspect_emb * aspect_mask).sum(1) / aspect_mask.sum(1).clamp(min=1)
        query = torch.tanh(self.aspect_projection(aspect_vector))

        # Pack sequences so trailing padding never becomes input to either
        # direction of the BiLSTM. Masking only after encoding is too late for
        # the backward LSTM, which would otherwise read padding first.
        packed = nn.utils.rnn.pack_padded_sequence(
            text_emb, length.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_encoded, _ = self.encoder(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            packed_encoded, batch_first=True, total_length=text.size(1)
        )
        scores = torch.bmm(encoded, query.unsqueeze(2)).squeeze(2)
        scores = scores / math.sqrt(encoded.size(-1))
        mask = text != 0
        scores = scores.masked_fill(~mask, -1e9)
        attention = torch.softmax(scores, dim=1)
        context = torch.bmm(attention.unsqueeze(1), encoded).squeeze(1)
        features = torch.cat([context, query], dim=1)
        return self.output(self.dropout(features)), attention


def build_model(name: str, vocab_size: int, **kwargs):
    if name == "lstm":
        return LSTMClassifier(vocab_size, **kwargs)
    if name == "bilstm":
        return BiLSTMClassifier(vocab_size, **kwargs)
    if name == "attention":
        return AspectAttentionBiLSTM(vocab_size, **kwargs)
    raise ValueError("model must be 'lstm', 'bilstm', or 'attention'")

