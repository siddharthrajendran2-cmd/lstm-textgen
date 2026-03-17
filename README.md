# LSTM Text Generator — Shakespeare

A character-level LSTM trained from scratch in PyTorch that generates 
Shakespearean text one character at a time.

## Generated Output

After training on 500,000 characters of Shakespeare, the model produces:
```
ROMEO: a third I know, A very much in their times.
  Enter a Pompey.
ORLANDO. I have by me for their service.
FIRST LORD. He shall be food to that.
STEWARD. And now my lord?
ANTONY. Come, sir, that the world hath so endured.
```

The network learned character names, stage directions, dialogue structure,
and Shakespearean vocabulary purely from patterns — no rules were hardcoded.

## How it Works

The model processes text one character at a time, maintaining a hidden state
that acts as memory of everything seen so far. At each step it predicts the
most likely next character given all previous context.

**Training task:** given 100 characters, predict the next character at every position.
**Result:** the network learns grammar, style and structure entirely on its own.

## Architecture
```
Input [batch, seq_len]
    → Embedding(77, 128)        -- integers to dense vectors
    → LSTM(128, 256, layers=2)  -- sequence model with long-term memory
    → Dropout(0.3)
    → Linear(256, 77)           -- project to vocabulary scores
```

- Vocabulary: 77 unique characters
- Parameters: ~951,000
- Training: 20 epochs, loss 2.55 → 1.11

## Temperature

Temperature controls how creative vs conservative the output is:

| Temperature | Effect |
|---|---|
| 0.3 | Conservative, repetitive but coherent |
| 0.8 | Balanced -- best results |
| 1.2 | Creative and varied, occasionally nonsensical |

## Key Concepts

**LSTM** -- solves the vanishing gradient problem of basic RNNs by maintaining
a separate cell state that carries long-range context across hundreds of timesteps.

**Character-level modelling** -- the entire vocabulary is just 77 characters.
The network discovers words, grammar and style implicitly from character patterns.

**Temperature sampling** -- instead of always picking the highest probability
character, we sample from the distribution. Temperature controls how flat or
sharp that distribution is, trading coherence for creativity.

**Gradient clipping** -- caps gradient magnitude during backprop to prevent
exploding gradients, a common failure mode in RNN training.

## Project Structure
```
lstm-textgen/
├── model.py          # LSTM architecture
├── dataset.py        # Text loading and sequence preparation
├── train.py          # Training loop
├── generate.py       # Generate text from trained model
├── requirements.txt
├── loss_curve.png
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt

# Train from scratch
python train.py

# Generate text
python generate.py
```

## Training

Trained on 500,000 characters from the Complete Works of Shakespeare.
Loss curve showing convergence over 20 epochs:

![Loss Curve](loss_curve.png)
```

---

## Step 3 — Final Folder Check
```
lstm-textgen/
├── model.py
├── dataset.py
├── train.py
├── generate.py
├── requirements.txt
├── README.md
├── loss_curve.png
├── lstm_textgen.pth
└── shakespeare.txt
```

Add a `.gitignore`:
```
.venv/
__pycache__/
*.pyc