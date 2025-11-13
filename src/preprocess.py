import pandas as pd
import re
from collections import Counter
from sklearn.model_selection import train_test_split
import torch

def clean_text(text):
    """Lowercase and remove punctuation/special characters."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)  # keep only alphanumeric and spaces
    return text

def tokenize(text):
    """Simple whitespace tokenization (can also use nltk.word_tokenize)."""
    return text.split()

def build_vocab(texts, max_vocab_size=10000):
    """Build vocab from list of tokenized texts."""
    counter = Counter()
    for tokens in texts:
        counter.update(tokens)
    vocab = {"<pad>": 0, "<unk>": 1}
    for idx, (word, _) in enumerate(counter.most_common(max_vocab_size - 2), start=2):
        vocab[word] = idx
    return vocab

def text_to_sequence(tokenized_texts, vocab):
    """Convert tokenized texts to sequences of IDs."""
    sequences = []
    for tokens in tokenized_texts:
        seq = [vocab.get(token, vocab["<unk>"]) for token in tokens]
        sequences.append(torch.tensor(seq, dtype=torch.long))
    return sequences

def pad_sequences(sequences, max_len):
    """Pad or truncate sequences to fixed length."""
    padded = []
    for seq in sequences:
        if len(seq) < max_len:
            seq = torch.cat([seq, torch.zeros(max_len - len(seq), dtype=torch.long)])
        else:
            seq = seq[:max_len]
        padded.append(seq)
    return torch.stack(padded)

def load_imdb_csv(csv_path, seq_len=50, max_vocab_size=10000):
    """Load Kaggle IMDb dataset and preprocess."""
    df = pd.read_csv(csv_path)
    df["review"] = df["review"].apply(clean_text)
    tokenized_texts = [tokenize(text) for text in df["review"]]
    labels = df["sentiment"].map({"positive": 1, "negative": 0}).values

    # Build vocabulary on entire dataset
    vocab = build_vocab(tokenized_texts, max_vocab_size=max_vocab_size)

    # Convert to sequences
    sequences = text_to_sequence(tokenized_texts, vocab)

    # Pad/truncate
    sequences = pad_sequences(sequences, max_len=seq_len)

    # Predefined 50/50 split (25k train, 25k test)
    X_train, X_test, y_train, y_test = train_test_split(
        sequences, labels, test_size=0.5, stratify=labels, random_state=42
    )

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    return (X_train, y_train), (X_test, y_test), len(vocab)
