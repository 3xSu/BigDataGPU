"""CNN 沿图像宽度输出序列，BiLSTM 建模，CTC blank 使用 0。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ALPHABET = "0123456789"
TO_ID = {char: index for index, char in enumerate(ALPHABET, start=1)}
HEIGHT = 32
STRIDE = 4


class CRNN(nn.Module):
    def __init__(self, hidden=64, layers=1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, (HEIGHT // STRIDE, 1)), nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.sequence = nn.LSTM(
            64, hidden, num_layers=layers, bidirectional=True,
            dropout=0.2 if layers > 1 else 0.0, batch_first=True,
        )
        self.classifier = nn.Linear(2 * hidden, len(ALPHABET) + 1)

    def forward(self, images, lengths):
        # B x C x 1 x T -> B x T x C；移除右侧填充区的时间步。
        features = self.cnn(images).squeeze(2).transpose(1, 2)
        packed = pack_padded_sequence(features, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.sequence(packed)
        sequence, _ = pad_packed_sequence(encoded, batch_first=True, total_length=features.size(1))
        return self.classifier(sequence).transpose(0, 1)  # CTC 需要 T x B x 类别


def greedy_decode(log_probs, lengths):
    best_ids = log_probs.argmax(dim=2).transpose(0, 1).tolist()
    predictions = []
    for ids, length in zip(best_ids, lengths.tolist()):
        previous = 0
        characters = []
        for current in ids[:length]:
            if current != 0 and current != previous:
                characters.append(ALPHABET[current - 1])
            previous = current
        predictions.append("".join(characters))
    return predictions
