import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from settings import (
    LISTINGS_JSON,
    NN_EPOCHS,
    NN_HIDDEN_SIZE,
    NN_LEARNING_RATE,
    OUTPUT_DIR,
    SCRAPED_DIR,
)


def load_listings() -> pd.DataFrame:
    path = os.path.join(SCRAPED_DIR, LISTINGS_JSON)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df = df[df["price_usd"] > 0].reset_index(drop=True)
    return df


def prepare_features(df: pd.DataFrame) -> tuple:
    # normalize price and year to [0, 1]
    price = df["price_usd"].values.astype(float)
    year = df["year"].values.astype(float)

    price_min, price_max = price.min(), price.max()
    year_min, year_max = year.min(), year.max()

    price_norm = (price - price_min) / (price_max - price_min + 1e-8)
    year_norm = (year - year_min) / (year_max - year_min + 1e-8)

    # log price — spreads out cheap cars better
    log_price = np.log1p(price)
    lp_min, lp_max = log_price.min(), log_price.max()
    log_price_norm = (log_price - lp_min) / (lp_max - lp_min + 1e-8)

    # price-per-year-age feature (ratio differs by platform)
    car_age = np.maximum(2025 - year + 1, 1)
    price_per_age = price / car_age
    ppa_min, ppa_max = price_per_age.min(), price_per_age.max()
    ppa_norm = (price_per_age - ppa_min) / (ppa_max - ppa_min + 1e-8)

    # one-hot category
    cat_sedan = (df["category"] == "sedan").astype(float).values
    cat_hatch = (df["category"] == "hatchback").astype(float).values
    cat_suv = (df["category"] == "suv_crossover").astype(float).values

    # one-hot top brands (strong platform signal)
    top_brands = df["brand"].value_counts().head(10).index.tolist()
    brand_features = []
    for brand in top_brands:
        brand_features.append((df["brand"] == brand).astype(float).values)

    X = np.column_stack(
        [price_norm, year_norm, log_price_norm, ppa_norm,
         cat_sedan, cat_hatch, cat_suv] + brand_features
    )

    # one-hot source target
    sources = ["autoria", "rst", "olx"]
    Y = np.zeros((len(df), 3))
    for i, src in enumerate(sources):
        Y[df["source"].values == src, i] = 1.0

    return X, Y, sources


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def generate_wt(x, y):
    return np.random.randn(x, y) * 0.5


def loss(out, y):
    return np.sum((out - y) ** 2) / len(y)


def f_forward(x, w1, w2):
    z1 = x.dot(w1)
    a1 = sigmoid(z1)
    z2 = a1.dot(w2)
    a2 = sigmoid(z2)
    return a2


def back_prop(x, y, w1, w2, alpha):
    z1 = x.dot(w1)
    a1 = sigmoid(z1)
    z2 = a1.dot(w2)
    a2 = sigmoid(z2)

    d2 = (a2 - y)
    d1 = np.multiply((w2.dot(d2.transpose())).transpose(), np.multiply(a1, 1 - a1))

    w1_adj = x.transpose().dot(d1)
    w2_adj = a1.transpose().dot(d2)

    w1 = w1 - (alpha * w1_adj)
    w2 = w2 - (alpha * w2_adj)

    return w1, w2


def train(X, Y, w1, w2, alpha=0.01, epochs=100):
    acc_list = []
    loss_list = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        for i in range(len(X)):
            x = X[i].reshape(1, -1)
            y = Y[i].reshape(1, -1)
            out = f_forward(x, w1, w2)
            total_loss += loss(out, y)
            if np.argmax(out) == np.argmax(y):
                correct += 1
            w1, w2 = back_prop(x, y, w1, w2, alpha)

        avg_loss = total_loss / len(X)
        accuracy = correct / len(X) * 100
        acc_list.append(accuracy)
        loss_list.append(avg_loss)

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}: accuracy={accuracy:.1f}%, loss={avg_loss:.4f}")

    return acc_list, loss_list, w1, w2


def predict(X, w1, w2):
    predictions = []
    for i in range(len(X)):
        x = X[i].reshape(1, -1)
        out = f_forward(x, w1, w2)
        predictions.append(np.argmax(out))
    return np.array(predictions)


def plot_training(acc, losses, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(acc)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Training Accuracy")

    ax2.plot(losses)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Loss")
    ax2.set_title("Training Loss")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "nn_training.png"), dpi=150)
    plt.close()
    print("[OK] Saved nn_training.png")


def plot_platform_comparison(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    sources = df["source"].unique()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # price distribution by platform
    for src in sources:
        prices = df[df["source"] == src]["price_usd"]
        ax1.hist(prices, bins=15, alpha=0.5, label=src)
    ax1.set_xlabel("Price (USD)")
    ax1.set_ylabel("Count")
    ax1.set_title("Price Distribution by Platform")
    ax1.legend()

    # avg price by category and platform
    pivot = df.groupby(["category", "source"])["price_usd"].mean().unstack(fill_value=0)
    pivot.plot(kind="bar", ax=ax2)
    ax2.set_xlabel("Category")
    ax2.set_ylabel("Avg Price (USD)")
    ax2.set_title("Average Price (USD) by Category and Platform")
    ax2.legend(title="Platform")
    ax2.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "platform_comparison.png"), dpi=150)
    plt.close()
    print("[OK] Saved platform_comparison.png")


def main():
    print("Loading listings")
    df = load_listings()
    print(f"Loaded {len(df)} listings")

    X, Y, sources = prepare_features(df)
    print(f"Features shape: {X.shape}, Targets shape: {Y.shape}")

    # shuffle data
    indices = np.random.permutation(len(X))
    X, Y = X[indices], Y[indices]

    # train/test split 80/20
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]

    # oversample minority classes to balance training
    labels = np.argmax(Y_train, axis=1)
    max_count = np.bincount(labels).max()
    X_balanced, Y_balanced = [X_train], [Y_train]
    for cls in range(3):
        cls_mask = labels == cls
        cls_count = cls_mask.sum()
        if cls_count < max_count:
            extra = max_count - cls_count
            extra_idx = np.random.choice(np.where(cls_mask)[0], size=extra, replace=True)
            X_balanced.append(X_train[extra_idx])
            Y_balanced.append(Y_train[extra_idx])
    X_train = np.vstack(X_balanced)
    Y_train = np.vstack(Y_balanced)
    shuffle = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[shuffle], Y_train[shuffle]

    # init weights
    w1 = generate_wt(X.shape[1], NN_HIDDEN_SIZE)
    w2 = generate_wt(NN_HIDDEN_SIZE, 3)

    print("Training NN")
    acc, losses, w1, w2 = train(X_train, Y_train, w1, w2, NN_LEARNING_RATE, NN_EPOCHS)

    # test accuracy
    preds = predict(X_test, w1, w2)
    true_labels = np.argmax(Y_test, axis=1)
    test_acc = np.mean(preds == true_labels) * 100
    print(f"\nTest accuracy: {test_acc:.1f}%")

    # per-platform precision and recall
    print("\nPer-platform results:")
    for i, src in enumerate(sources):
        mask = true_labels == i
        tp = np.sum((preds == i) & (true_labels == i))
        fp = np.sum((preds == i) & (true_labels != i))
        fn = np.sum((preds != i) & (true_labels == i))
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        print(f"  {src}: precision={precision:.1f}%, recall={recall:.1f}% ({mask.sum()} samples)")

    # platform summary
    print("\nPlatform summary:")
    for src in sources:
        src_df = df[df["source"] == src]
        print(f"  {src}: {len(src_df)} listings, avg ${src_df['price_usd'].mean():,.0f}, avg year {src_df['year'].mean():.0f}")

    plot_training(acc, losses, OUTPUT_DIR)
    plot_platform_comparison(df, OUTPUT_DIR)


if __name__ == "__main__":
    main()
