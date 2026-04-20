import json
import os
import pickle
import re
import time
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from deep_translator import GoogleTranslator
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from settings import (
    CAR_REVIEWS_DATASET_PATH,
    EN_REVIEWS_JSON,
    LSTM_BATCH_SIZE,
    LSTM_EMBEDDING_DIM,
    LSTM_EPOCHS,
    LSTM_HIDDEN_DIM,
    LSTM_LEARNING_RATE,
    LSTM_NUM_LAYERS,
    LSTM_SEQ_LEN,
    LSTM_VOCAB_SIZE,
    MODELS_DIR,
    OUTPUT_DIR,
    REVIEWS_JSON,
    SCRAPED_DIR,
)

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_string(s):
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\d", "", s)
    return s.strip()


def tokenize(x_train, y_train, x_val, y_val):
    word_list = []
    stop_words = set(stopwords.words("english"))
    # Keep negation/intensifier words — they carry sentiment signal
    sentiment_keep = {
        "not",
        "no",
        "nor",
        "never",
        "neither",
        "nobody",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "but",
        "however",
        "very",
        "too",
        "most",
        "more",
        "less",
        "least",
        "few",
        "only",
        "just",
        "enough",
        "almost",
        "rather",
    }
    stop_words -= sentiment_keep

    for sent in x_train:
        for word in sent.lower().split():
            word = preprocess_string(word)
            if word not in stop_words and word != "":
                word_list.append(word)

    corpus = Counter(word_list)
    corpus_ = sorted(corpus, key=corpus.get, reverse=True)[:LSTM_VOCAB_SIZE]
    onehot_dict = {w: i + 1 for i, w in enumerate(corpus_)}

    final_list_train, final_list_test = [], []
    for sent in x_train:
        final_list_train.append(
            [
                onehot_dict[preprocess_string(word)]
                for word in sent.lower().split()
                if preprocess_string(word) in onehot_dict.keys()
            ]
        )
    for sent in x_val:
        final_list_test.append(
            [
                onehot_dict[preprocess_string(word)]
                for word in sent.lower().split()
                if preprocess_string(word) in onehot_dict.keys()
            ]
        )

    encoded_train = [1 if label == "positive" else 0 for label in y_train]
    encoded_test = [1 if label == "positive" else 0 for label in y_val]

    return (
        np.array(final_list_train, dtype=object),
        np.array(encoded_train),
        np.array(final_list_test, dtype=object),
        np.array(encoded_test),
        onehot_dict,
    )


def padding_(sentences, seq_len):
    features = np.zeros((len(sentences), seq_len), dtype=int)
    for ii, review in enumerate(sentences):
        if len(review) != 0:
            features[ii, -min(len(review), seq_len) :] = np.array(review)[-seq_len:]
    return features


class SentimentLSTM(nn.Module):
    def __init__(self, no_layers, vocab_size, hidden_dim, embedding_dim, drop_prob=0.5):
        super(SentimentLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.no_layers = no_layers
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=no_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if no_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(0.3)
        # bidirectional doubles output size
        self.fc = nn.Linear(self.hidden_dim * 2, 1)
        self.sig = nn.Sigmoid()

    def forward(self, x, hidden):
        batch_size = x.size(0)
        embeds = self.embedding(x)
        lstm_out, hidden = self.lstm(embeds, hidden)
        # use last timestep output (bidirectional: hidden_dim * 2)
        lstm_out = lstm_out[:, -1, :]

        out = self.dropout(lstm_out)
        out = self.fc(out)
        sig_out = self.sig(out)
        sig_out = sig_out.squeeze(-1)

        return sig_out, hidden

    def init_hidden(self, batch_size):
        # bidirectional: num_directions * no_layers
        h0 = torch.zeros((self.no_layers * 2, batch_size, self.hidden_dim)).to(device)
        c0 = torch.zeros((self.no_layers * 2, batch_size, self.hidden_dim)).to(device)
        return (h0, c0)


def acc(pred, label):
    pred = torch.round(pred.squeeze())
    return torch.sum(pred == label.squeeze()).item()


def train_lstm(model, train_loader, valid_loader, epochs, lr, pos_weight=1.0):
    # weighted loss: neg_weight > 1 penalizes misclassifying negatives more
    neg_weight = pos_weight

    def weighted_bce(pred, target):
        weights = torch.where(
            target == 1,
            torch.tensor(1.0).to(device),
            torch.tensor(neg_weight).to(device),
        )
        return nn.functional.binary_cross_entropy(pred, target, weight=weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    clip = 5

    epoch_tr_loss, epoch_vl_loss = [], []
    epoch_tr_acc, epoch_vl_acc = [], []
    valid_loss_min = np.inf

    for epoch in range(epochs):
        train_losses = []
        train_acc = 0.0
        model.train()
        h = model.init_hidden(LSTM_BATCH_SIZE)

        for inputs, labels in train_loader:
            if inputs.size(0) != LSTM_BATCH_SIZE:
                continue
            inputs, labels = inputs.to(device), labels.to(device)
            h = tuple([each.data for each in h])
            model.zero_grad()
            output, h = model(inputs, h)
            loss = weighted_bce(output.squeeze(), labels.float())
            loss.backward()
            train_losses.append(loss.item())
            accuracy = acc(output, labels)
            train_acc += accuracy
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        val_h = model.init_hidden(LSTM_BATCH_SIZE)
        val_losses = []
        val_acc = 0.0
        model.eval()

        for inputs, labels in valid_loader:
            if inputs.size(0) != LSTM_BATCH_SIZE:
                continue
            val_h = tuple([each.data for each in val_h])
            inputs, labels = inputs.to(device), labels.to(device)
            output, val_h = model(inputs, val_h)
            val_loss = weighted_bce(output.squeeze(), labels.float())
            val_losses.append(val_loss.item())
            accuracy = acc(output, labels)
            val_acc += accuracy

        epoch_train_loss = np.mean(train_losses) if train_losses else 0
        epoch_val_loss = np.mean(val_losses) if val_losses else 0
        epoch_train_acc = train_acc / max(len(train_loader.dataset), 1)
        epoch_val_acc = val_acc / max(len(valid_loader.dataset), 1)

        epoch_tr_loss.append(epoch_train_loss)
        epoch_vl_loss.append(epoch_val_loss)
        epoch_tr_acc.append(epoch_train_acc)
        epoch_vl_acc.append(epoch_val_acc)

        print(f"Epoch {epoch + 1}")
        print(f"train_loss: {epoch_train_loss:.4f} val_loss: {epoch_val_loss:.4f}")
        print(
            f"train_acc: {epoch_train_acc * 100:.1f}% val_acc: {epoch_val_acc * 100:.1f}%"
        )

        scheduler.step(epoch_val_loss)

        if epoch_val_loss <= valid_loss_min:
            valid_loss_min = epoch_val_loss

    return epoch_tr_loss, epoch_vl_loss, epoch_tr_acc, epoch_vl_acc


def predict_sentiment(text, model, vocab, seq_len):
    word_seq = np.array(
        [
            vocab[preprocess_string(word)]
            for word in text.split()
            if preprocess_string(word) in vocab.keys()
        ]
    )
    if len(word_seq) == 0:
        return 0.5
    word_seq = np.expand_dims(word_seq, axis=0)
    pad = torch.from_numpy(padding_(word_seq, seq_len))
    inputs = pad.to(device)
    h = model.init_hidden(1)
    h = tuple([each.data for each in h])
    output, h = model(inputs, h)
    return output.item()


def translate_review(text_uk):
    text_uk = text_uk[:1500]
    return GoogleTranslator(source="auto", target="en").translate(text_uk)


def load_reviews(filename: str) -> list:
    path = os.path.join(SCRAPED_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def analyze_reviews(reviews, model, vocab, seq_len, translate: bool = True):
    results = []
    model.eval()

    for i, review in enumerate(reviews):
        text = review["review_text"]
        if not text.strip():
            continue

        try:
            text_en = translate_review(text) if translate else text
            prob = predict_sentiment(text_en, model, vocab, seq_len)
            sentiment = "Positive" if prob > 0.5 else "Negative"

            results.append(
                {
                    "brand": review["brand"],
                    "model": review["model"],
                    "year": review["year"],
                    "category": review["category"],
                    "rating": review["rating"],
                    "sentiment": sentiment,
                    "probability": round(prob, 3),
                }
            )
            print(
                f"[{i + 1}/{len(reviews)}] {review['title']}: {sentiment} ({prob:.3f})"
            )
        except Exception as e:
            print(f"Error processing review {review.get('title', '')}: {e}")
        if translate:
            time.sleep(0.3)

    return pd.DataFrame(results)


# Plots


def plot_training_history(tr_loss, vl_loss, tr_acc, vl_acc, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(tr_acc, label="Train Acc")
    ax1.plot(vl_acc, label="Validation Acc")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(tr_loss, label="Train Loss")
    ax2.plot(vl_loss, label="Validation Loss")
    ax2.set_title("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "lstm_training.png"), dpi=150)
    plt.close()
    print("[OK] Saved lstm_training.png")


def plot_sentiment_distribution(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    counts = df["sentiment"].value_counts()

    plt.figure(figsize=(6, 6))
    plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
    plt.title("Sentiment Distribution of Car Reviews")
    plt.savefig(os.path.join(out_dir, "sentiment_pie.png"), dpi=150)
    plt.close()
    print("[OK] Saved sentiment_pie.png")


def plot_sentiment_by_category(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pivot = df.groupby(["category", "sentiment"]).size().unstack(fill_value=0)

    pivot.plot(kind="bar", figsize=(10, 5))
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.title("Sentiment by Car Category")
    plt.legend(title="Sentiment")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sentiment_by_category.png"), dpi=150)
    plt.close()
    print("[OK] Saved sentiment_by_category.png")


def load_car_reviews_dataset():
    df = pd.read_parquet(CAR_REVIEWS_DATASET_PATH)
    df = df.dropna(subset=["Review", "Rating"])
    df = df[df["Review"].str.strip().str.len() > 0]
    df = df[df["Rating"] != 3]
    df["sentiment"] = df["Rating"].apply(lambda r: "positive" if r >= 4 else "negative")
    df["review"] = df["Review"].str[:2000]
    df = df[["review", "sentiment"]]

    pos = df[df["sentiment"] == "positive"]
    neg = df[df["sentiment"] == "negative"]
    n_pos_target = min(len(pos), len(neg) * 3)
    pos_sampled = pos.sample(n=n_pos_target, random_state=42)
    df = (
        pd.concat([pos_sampled, neg])
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    return df


def save_model(model, vocab, path_prefix):
    torch.save(model.state_dict(), path_prefix + "_weights.pt")
    with open(path_prefix + "_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    print(f"[OK] Model saved to {path_prefix}_weights.pt")


def load_model(path_prefix):
    weights_path = path_prefix + "_weights.pt"
    vocab_path = path_prefix + "_vocab.pkl"
    if not (os.path.exists(weights_path) and os.path.exists(vocab_path)):
        return None, None
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    vocab_size = len(vocab) + 1
    model = SentimentLSTM(
        LSTM_NUM_LAYERS, vocab_size, LSTM_HIDDEN_DIM, LSTM_EMBEDDING_DIM
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    print(f"[OK] Loaded saved model from {weights_path}")
    return model, vocab


def _print_summary(df, label: str) -> None:
    print(f"\n{label}")
    print(df["sentiment"].value_counts().to_string())
    print(
        f"Avg confidence: {df['probability'].apply(lambda p: max(p, 1 - p)).mean():.3f}"
    )
    print("By category:")
    print(df.groupby("category")["sentiment"].value_counts().to_string())
    high_neg = len(df[(df["rating"] >= 4) & (df["sentiment"] == "Negative")])
    low_pos = len(df[(df["rating"] < 4) & (df["sentiment"] == "Positive")])
    total = len(df)
    print(
        f"Mismatches: {high_neg + low_pos} / {total} ({(high_neg + low_pos) / total * 100:.1f}%)"
    )
    print(f"  High rating predicted Negative: {high_neg}")
    print(f"  Low rating predicted Positive: {low_pos}")


def main():
    import nltk

    nltk.download("stopwords", quiet=True)

    model_prefix = os.path.join(MODELS_DIR, "lstm_sentiment")

    # Try loading saved model
    model, vocab = load_model(model_prefix)

    if model is None:
        print("Loading car reviews dataset")
        dataset_df = load_car_reviews_dataset()
        print(f"Dataset: {len(dataset_df)} reviews")
        print(
            f"Positive: {(dataset_df['sentiment'] == 'positive').sum()}, Negative: {(dataset_df['sentiment'] == 'negative').sum()}"
        )

        X = np.array(dataset_df["review"].tolist())
        y = np.array(dataset_df["sentiment"].tolist())
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, stratify=y, test_size=0.2
        )
        print(f"Train: {len(x_train)}, Test: {len(x_test)}")

        # tokenize and pad
        x_train_tok, y_train_enc, x_test_tok, y_test_enc, vocab = tokenize(
            x_train, y_train, x_test, y_test
        )
        print(f"Vocabulary size: {len(vocab)}")

        x_train_pad = padding_(x_train_tok, LSTM_SEQ_LEN)
        x_test_pad = padding_(x_test_tok, LSTM_SEQ_LEN)

        train_data = TensorDataset(
            torch.from_numpy(x_train_pad), torch.from_numpy(y_train_enc)
        )
        valid_data = TensorDataset(
            torch.from_numpy(x_test_pad), torch.from_numpy(y_test_enc)
        )
        train_loader = DataLoader(train_data, shuffle=True, batch_size=LSTM_BATCH_SIZE)
        valid_loader = DataLoader(valid_data, shuffle=True, batch_size=LSTM_BATCH_SIZE)

        vocab_size = len(vocab) + 1
        model = SentimentLSTM(
            LSTM_NUM_LAYERS, vocab_size, LSTM_HIDDEN_DIM, LSTM_EMBEDDING_DIM
        )
        model.to(device)
        print(model)

        # compute class weight: negative is minority, give it higher weight
        n_pos = (y == "positive").sum()
        n_neg = (y == "negative").sum()
        neg_weight = n_pos / max(n_neg, 1)
        print(f"Class weight for negative: {neg_weight:.2f}")

        # train
        print("Training LSTM on car reviews dataset")
        tr_loss, vl_loss, tr_acc, vl_acc = train_lstm(
            model,
            train_loader,
            valid_loader,
            LSTM_EPOCHS,
            LSTM_LEARNING_RATE,
            pos_weight=neg_weight,
        )
        plot_training_history(tr_loss, vl_loss, tr_acc, vl_acc, OUTPUT_DIR)

        # Save trained model
        save_model(model, vocab, model_prefix)
    else:
        print("Skipping training — using saved model")

    # analyze scraped car reviews — both UK (translated) and EN (native)
    print("\nAnalyzing Ukrainian reviews (translated)")
    uk_reviews = load_reviews(REVIEWS_JSON)
    print(f"Loaded {len(uk_reviews)} Ukrainian reviews")
    uk_df = analyze_reviews(uk_reviews, model, vocab, LSTM_SEQ_LEN, translate=True)
    uk_df["lang"] = "uk"

    print("\nAnalyzing English reviews (native)")
    en_reviews = load_reviews(EN_REVIEWS_JSON)
    print(f"Loaded {len(en_reviews)} English reviews")
    en_df = analyze_reviews(en_reviews, model, vocab, LSTM_SEQ_LEN, translate=False)
    en_df["lang"] = "en"

    results_df = pd.concat([uk_df, en_df], ignore_index=True)

    if not results_df.empty:
        plot_sentiment_distribution(results_df, OUTPUT_DIR)
        plot_sentiment_by_category(results_df, OUTPUT_DIR)

        results_path = os.path.join(OUTPUT_DIR, "sentiment_results.csv")
        results_df.to_csv(results_path, index=False, encoding="utf-8")
        print(f"\n[OK] Saved sentiment results to {results_path}")

        if not uk_df.empty:
            _print_summary(uk_df, "Ukrainian (translated)")
        if not en_df.empty:
            _print_summary(en_df, "English (native)")
    else:
        print("No reviews analyzed")


if __name__ == "__main__":
    main()
