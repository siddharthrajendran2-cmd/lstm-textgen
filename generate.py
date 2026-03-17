import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from model import LSTMTextGenerator


def generate(seed="ROMEO:", length=500, temperature=0.8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and vocab
    checkpoint  = torch.load("lstm_textgen.pth", map_location=device)
    vocab_size  = checkpoint["vocab_size"]
    char_to_idx = checkpoint["char_to_idx"]
    idx_to_char = checkpoint["idx_to_char"]

    model = LSTMTextGenerator(vocab_size=vocab_size)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    # Filter seed to known characters
    chars  = [ch for ch in seed if ch in char_to_idx]
    if not chars:
        print("Seed contains unknown characters, using default.")
        chars = list("ROMEO:")

    input_seq = torch.LongTensor(
        [[char_to_idx[ch] for ch in chars]]
    ).to(device)

    hidden    = None
    generated = seed

    with torch.no_grad():
        # Warm up hidden state with seed
        for i in range(len(chars) - 1):
            _, hidden = model(input_seq[:, i:i+1], hidden)

        current_char = input_seq[:, -1:]

        for _ in range(length):
            logits, hidden = model(current_char, hidden)
            probs          = torch.softmax(logits[0, -1] / temperature, dim=0)
            next_idx       = torch.multinomial(probs, 1).item()
            generated     += idx_to_char[next_idx]
            current_char   = torch.LongTensor([[next_idx]]).to(device)

    return generated


if __name__ == "__main__":
    print("=== Low Temperature (0.3) -- Conservative ===")
    print(generate(seed="HAMLET:", length=300, temperature=0.3))

    print("\n=== Medium Temperature (0.8) -- Balanced ===")
    print(generate(seed="ROMEO:", length=300, temperature=0.8))

    print("\n=== High Temperature (1.2) -- Creative ===")
    print(generate(seed="JULIET:", length=300, temperature=1.2))