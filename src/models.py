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

        encoded, _ = self.encoder(text_emb)
        scores = torch.bmm(encoded, query.unsqueeze(2)).squeeze(2)
        mask = text != 0
        scores = scores.masked_fill(~mask, -1e9)
        attention = torch.softmax(scores, dim=1)
        context = torch.bmm(attention.unsqueeze(1), encoded).squeeze(1)
        features = torch.cat([context, query], dim=1)
        return self.output(self.dropout(features)), attention


def build_model(name: str, vocab_size: int, **kwargs):
    if name == "lstm":
        return LSTMClassifier(vocab_size, **kwargs)
    if name == "attention":
        return AspectAttentionBiLSTM(vocab_size, **kwargs)
    raise ValueError("model must be 'lstm' or 'attention'")

