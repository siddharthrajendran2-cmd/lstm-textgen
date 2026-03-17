import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn

class LSTMTextGenerator(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        """
        vocab_size  : number of unique characters (77 in our case)
        embed_dim   : size of character embeddings (128)
        hidden_dim  : size of LSTM hidden state (256)
        num_layers  : number of stacked LSTM layers (2)
        dropout     : dropout between LSTM layers
        """
        super(LSTMTextGenerator, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding layer -- converts character indices to dense vectors
        # input:  [batch, seq_len]          (integers)
        # output: [batch, seq_len, embed_dim] (float vectors)
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # LSTM -- the core sequence model
        # input:  [batch, seq_len, embed_dim]
        # output: [batch, seq_len, hidden_dim]
        # batch_first=True means batch dimension comes first (more intuitive)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        # Dropout before final layer
        self.dropout = nn.Dropout(dropout)

        # Linear layer -- maps hidden state to vocabulary scores
        # input:  [batch, seq_len, hidden_dim]
        # output: [batch, seq_len, vocab_size]
        # At every position we predict the next character
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        """
        x      : [batch, seq_len] -- integer encoded characters
        hidden : tuple of (h, c) -- previous hidden and cell states
                 None on first call, network initialises to zeros
        """
        # Convert integers to embeddings
        embedded = self.embedding(x)           # [batch, seq_len, embed_dim]

        # Pass through LSTM
        # output contains hidden states at every timestep
        # hidden is the final (h, c) tuple we can pass to the next call
        output, hidden = self.lstm(embedded, hidden)  # [batch, seq_len, hidden_dim]

        output = self.dropout(output)

        # Project to vocabulary size -- one score per character per position
        logits = self.fc(output)               # [batch, seq_len, vocab_size]

        return logits, hidden

    def init_hidden(self, batch_size, device):
        """
        Initialise hidden and cell states to zeros.
        Shape: [num_layers, batch_size, hidden_dim]
        We need both h (hidden state) and c (cell state) for LSTM.
        """
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h, c)


if __name__ == "__main__":
    vocab_size = 77
    model = LSTMTextGenerator(vocab_size=vocab_size)

    print("LSTM Architecture:")
    print(model)

    # Count total trainable parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal trainable parameters: {total_params:,}")

    # Trace a dummy batch through
    batch_size = 4
    seq_length = 100
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))

    logits, hidden = model(dummy_input)

    print(f"\nInput shape:        {dummy_input.shape}")
    print(f"Output shape:       {logits.shape}")
    print(f"Hidden state shape: {hidden[0].shape}")
    print(f"Cell state shape:   {hidden[1].shape}")
    print(f"\nOutput shape means: [{batch_size} batch, {seq_length} timesteps, {vocab_size} vocab scores]")
    print(f"Predicted chars:    {logits.argmax(dim=2)[0][:10].tolist()}  (first 10 of seq 0)")