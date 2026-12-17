import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TextCNN(nn.Module):
    def __init__(self, vocab_size, classes, embedding_size, hidden, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(embedding_size, hidden, k) for k in (2, 3, 4))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * len(self.convs), classes)

    def forward(self, input_ids, lengths):
        embeddings = self.embedding(input_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            features = conv(embeddings).relu()
            # 屏蔽落在右侧填充区的窗口。短句至少保留首个部分填充窗口。
            valid = (lengths - conv.kernel_size[0] + 1).clamp_min(1).to(features.device)
            positions = torch.arange(features.size(2), device=features.device)
            features = features.masked_fill(positions[None, None] >= valid[:, None, None], float("-inf"))
            pooled.append(features.amax(dim=2))
        return self.head(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, classes, embedding_size, hidden, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.lstm = nn.LSTM(embedding_size, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, classes))

    def forward(self, input_ids, lengths):
        vectors = self.embedding(input_ids)
        valid = pack_padded_sequence(vectors, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(valid)
        return self.head(torch.cat([hidden[-2], hidden[-1]], dim=1))


def build_baseline(config):
    model = {"textcnn": TextCNN, "bilstm": BiLSTM}[config["arch"]]
    return model(len(config["vocab"]), len(config["labels"]),
                 config["embedding"], config["hidden"], config["dropout"])


def open_bert(path, labels=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    location = str(path.resolve(strict=True))
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
    options = {}
    if labels is not None:
        # 初次微调时分类头随机初始化，BERT 编码器从预训练权重恢复。
        options = {
            "num_labels": len(labels),
            "id2label": dict(enumerate(labels)),
            "label2id": {label: index for index, label in enumerate(labels)},
        }
    model = AutoModelForSequenceClassification.from_pretrained(
        location, local_files_only=True, use_safetensors=True, **options,
    )
    return model, tokenizer


def logits_from_batch(model, features, device):
    # pack_padded_sequence 要求张量形式的 lengths 留在 CPU。
    moved = {key: tensor if key == "lengths" else tensor.to(device) for key, tensor in features.items()}
    result = model(**moved)
    return result if isinstance(result, torch.Tensor) else result.logits
