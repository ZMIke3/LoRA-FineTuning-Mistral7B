import torch
from torch.utils.data import Dataset

class training_dataset(Dataset):

    def __init__(self, inputs, labels, attn_mask):
        self.inputs = inputs
        self.labels = labels
        self.attn_mask = attn_mask
        assert len(inputs) == len(labels) == len(attn_mask), "len(inputs) == len(labels) == len(attn_mask) must be true"

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return {"inputs":torch.tensor(self.inputs[idx]), "labels":torch.tensor(self.labels[idx]), "attn_mask":torch.tensor(self.attn_mask[idx])}


class mcq_test_val_dataset(Dataset):

    def __init__(self, inputs, attn_mask, answers):
        self.inputs = inputs
        self.answers = answers
        self.attn_mask = attn_mask
        assert len(inputs) == len(answers) == len(attn_mask), "len(inputs) == len(answers) == len(attn_mask) must be true"

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return {"inputs": torch.tensor(self.inputs[idx]), "attn_mask": torch.tensor(self.attn_mask[idx]), "answers": self.answers[idx]}   