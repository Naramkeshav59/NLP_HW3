import torch
import torch.nn as nn

class SentimentRNN(nn.Module):
    """
    Generic RNN-based model for sentiment classification.
    Supports: RNN, LSTM, BiLSTM with configurable activation, dropout, and layers.
    """
    def __init__(self, vocab_size, embedding_dim=100, hidden_size=64, model_type="RNN",
                 activation="relu", dropout=0.5, num_layers=2):
        super().__init__()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        # Select RNN architecture
        if model_type == "LSTM":
            self.rnn = nn.LSTM(embedding_dim, hidden_size, num_layers,
                               batch_first=True, dropout=dropout)
        elif model_type == "BiLSTM":
            self.rnn = nn.LSTM(embedding_dim, hidden_size, num_layers,
                               batch_first=True, dropout=dropout, bidirectional=True)
        else:
            self.rnn = nn.RNN(embedding_dim, hidden_size, num_layers,
                              batch_first=True, dropout=dropout)

        # Activation function
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "tanh":
            self.activation = nn.Tanh()
        else:
            self.activation = nn.Sigmoid()

        # Fully connected layer
        self.fc = nn.Linear(hidden_size * (2 if model_type == "BiLSTM" else 1), 1)
        self.out = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass
        Args:
            x: Tensor of shape (batch_size, seq_len)
        Returns:
            y_pred: Tensor of shape (batch_size,)
        """
        x = self.embedding(x)           # (batch_size, seq_len, embedding_dim)
        rnn_out, _ = self.rnn(x)       # (batch_size, seq_len, hidden_size*directions)
        last_output = rnn_out[:, -1, :] # Take last time-step output
        x = self.activation(last_output)
        x = self.dropout(x)
        x = self.fc(x)
        return self.out(x).squeeze()
