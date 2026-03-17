import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import requests

def load_text():
    path = "shakespeare.txt"
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Keep only standard ASCII characters
    # This removes unicode special chars and keeps vocab small and clean
    text = ''.join(ch for ch in text if ord(ch) < 128)

    # Trim to first 500,000 characters -- plenty to learn from, faster to train
    text = text[:500_000]

    return text


def build_vocab(text):
    """
    Build character-level vocabulary.

    We're working at the CHARACTER level, not word level.
    The entire vocabulary is just the set of unique characters
    that appear in the text.

    char_to_idx : maps each character to a unique integer
    idx_to_char : reverse mapping, integer back to character
    """
    chars       = sorted(set(text))       # all unique characters
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}

    return chars, char_to_idx, idx_to_char


def prepare_sequences(text, char_to_idx, seq_length=100):
    """
    Convert raw text into (input, target) training pairs.

    We slide a window of seq_length characters across the text.
    Input  = characters at positions [i   : i+seq_length]
    Target = characters at positions [i+1 : i+seq_length+1]

    So the target is always the input shifted one step forward.
    The network learns: given these N characters, predict the next one.

    Example with seq_length=5:
        Text:   "Hello World"
        Input:  "Hello"  -> encoded as [7, 4, 11, 11, 14]
        Target: "ello "  -> encoded as [4, 11, 11, 14, 0]
    """
    encoded = [char_to_idx[ch] for ch in text]

    inputs  = []
    targets = []

    for i in range(len(encoded) - seq_length):
        inputs.append(encoded[i : i + seq_length])
        targets.append(encoded[i + 1 : i + seq_length + 1])

    inputs  = np.array(inputs)
    targets = np.array(targets)

    return inputs, targets


class TextDataset(torch.utils.data.Dataset):
    """
    Wraps our sequences into a PyTorch Dataset so we can
    use a DataLoader to serve batches during training.
    Same pattern as CIFAR-10 -- just different data.
    """
    def __init__(self, inputs, targets):
        self.inputs  = torch.LongTensor(inputs)
        self.targets = torch.LongTensor(targets)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


def get_dataloader(batch_size=64, seq_length=100):
    text                        = load_text()
    chars, char_to_idx, idx_to_char = build_vocab(text)
    inputs, targets             = prepare_sequences(text, char_to_idx, seq_length)
    dataset                     = TextDataset(inputs, targets)
    loader                      = torch.utils.data.DataLoader(
                                    dataset,
                                    batch_size=batch_size,
                                    shuffle=True
                                  )
    return loader, chars, char_to_idx, idx_to_char


# Sanity check
if __name__ == "__main__":
    text                        = load_text()
    chars, char_to_idx, idx_to_char = build_vocab(text)

    print(f"Total characters in text:  {len(text):,}")
    print(f"Unique characters (vocab): {len(chars)}")
    print(f"Vocabulary: {''.join(chars)}")

    inputs, targets = prepare_sequences(text, char_to_idx, seq_length=100)
    print(f"\nTotal training sequences:  {len(inputs):,}")
    print(f"Input shape:               {inputs.shape}")
    print(f"Target shape:              {targets.shape}")

    print(f"\nFirst input sequence (raw):")
    print(f"  {''.join([idx_to_char[i] for i in inputs[0]])}")
    print(f"First target sequence (raw):")
    print(f"  {''.join([idx_to_char[i] for i in targets[0]])}")

    print(f"\nFirst input  (encoded): {inputs[0][:10]}...")
    print(f"First target (encoded): {targets[0][:10]}...")