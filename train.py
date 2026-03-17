import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import get_dataloader
from model import LSTMTextGenerator

def generate_sample(model, char_to_idx, idx_to_char, device,
                    seed="ROMEO:", length=200, temperature=0.8):
    """
    Generate text from the trained model.

    temperature controls randomness:
        low  (0.2) = conservative, repetitive but coherent
        high (1.0) = creative, varied but sometimes nonsensical
    """
    model.eval()
    chars = [ch for ch in seed if ch in char_to_idx]
    if not chars:
        chars = list(seed)

    input_seq = torch.LongTensor(
        [[char_to_idx.get(ch, 0) for ch in chars]]
    ).to(device)

    hidden = model.init_hidden(1, device)
    generated = seed

    with torch.no_grad():
        # Warm up hidden state with seed characters
        for i in range(len(chars) - 1):
            _, hidden = model(input_seq[:, i:i+1], hidden)

        # Generate new characters one at a time
        current_char = input_seq[:, -1:]

        for _ in range(length):
            logits, hidden = model(current_char, hidden)

            # Apply temperature -- divide logits before softmax
            # Lower temp = more confident/conservative picks
            # Higher temp = more uniform/random picks
            probs = torch.softmax(logits[0, -1] / temperature, dim=0)

            # Sample from the distribution rather than always picking the max
            # This is what makes generated text varied and interesting
            next_idx = torch.multinomial(probs, 1).item()

            generated += idx_to_char[next_idx]
            current_char = torch.LongTensor([[next_idx]]).to(device)

    model.train()
    return generated


def plot_loss(losses):
    plt.figure(figsize=(10, 4))
    plt.plot(losses, color="steelblue")
    plt.xlabel("Batch (x100)")
    plt.ylabel("Loss")
    plt.title("LSTM Training Loss")
    plt.tight_layout()
    plt.savefig("loss_curve.png")
    plt.close()
    print("Loss curve saved to loss_curve.png")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    # Hyperparameters
    batch_size  = 64
    seq_length  = 100
    num_epochs  = 20
    lr          = 0.003

    loader, chars, char_to_idx, idx_to_char = get_dataloader(
        batch_size=batch_size,
        seq_length=seq_length
    )

    vocab_size = len(chars)
    model      = LSTMTextGenerator(vocab_size=vocab_size).to(device)
    criterion  = nn.CrossEntropyLoss()
    optimizer  = optim.Adam(model.parameters(), lr=lr)

    # Reduce LR by half if loss plateaus for 2 epochs
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=2, factor=0.5
    )

    losses     = []
    epoch_losses = []

    print("Starting training...\n")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        

        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs  = inputs.to(device)
            targets = targets.to(device)

            # Detach hidden state between batches
            # Carries memory values forward but cuts gradient chain
            hidden=None

            optimizer.zero_grad()

            logits, hidden = model(inputs, hidden)

            # Reshape for CrossEntropyLoss:
            # logits:  [batch, seq_len, vocab] -> [batch*seq_len, vocab]
            # targets: [batch, seq_len]        -> [batch*seq_len]
            loss = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            loss.backward()

            # Gradient clipping -- caps gradient magnitude to prevent
            # exploding gradients, a common problem in RNNs
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)

            optimizer.step()
            epoch_loss += loss.item()

            # Log every 100 batches
            if (batch_idx + 1) % 100 == 0:
                avg = epoch_loss / (batch_idx + 1)
                losses.append(avg)
                print(f"  Epoch {epoch+1:2d} | Batch {batch_idx+1:4d} | Loss: {avg:.4f}")

        avg_epoch_loss = epoch_loss / len(loader)
        epoch_losses.append(avg_epoch_loss)
        scheduler.step(avg_epoch_loss)

        print(f"\nEpoch {epoch+1:2d}/{num_epochs} complete | Avg Loss: {avg_epoch_loss:.4f}")

        # Generate a sample after every 2 epochs to watch progress
        if (epoch + 1) % 2 == 0:
            sample = generate_sample(
                model, char_to_idx, idx_to_char, device,
                seed="ROMEO:", length=200
            )
            print(f"\n--- Generated Sample (Epoch {epoch+1}) ---")
            print(sample)
            print("---\n")

    # Save model and vocab
    torch.save({
        "model_state": model.state_dict(),
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "vocab_size":  vocab_size
    }, "lstm_textgen.pth")
    print("Model saved to lstm_textgen.pth")

    plot_loss(losses)


if __name__ == "__main__":
    train()
