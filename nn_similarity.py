import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from typing import List, Tuple

from config import (
    OUTPUT_FILES, PLATFORM_LABELS, MODELS_DIR,
    NN_EPOCHS, NN_BATCH_SIZE, NN_MAX_FEATURES, NN_SEQ_LEN,
    NN_EMBEDDING_DIM, NN_LSTM_UNITS,
    PLATFORM_MODEL_PATH, PLATFORM_TOKENIZER_PATH,
)



#  Data preparation

def _build_dataset(jobs: list) -> Tuple[List[str], List[int]]:
    texts, labels = [], []
    label_map = {name: i for i, name in enumerate(PLATFORM_LABELS)}
    for job in jobs:
        text = (job.requirements or job.description).strip()
        if len(text) < 30:
            continue
        lbl = label_map.get(job.source)
        if lbl is None:
            continue
        texts.append(text)
        labels.append(lbl)
    return texts, labels


def _tokenize(texts: List[str], max_features: int, seq_len: int):
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    tok = Tokenizer(num_words=max_features, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    seqs = tok.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=seq_len, padding="post", truncating="post")
    return tok, padded


#  Model

def _build_model(max_features: int, embed_dim: int, lstm_units: int, n_classes: int):
    import tensorflow as tf

    inp = tf.keras.Input(shape=(NN_SEQ_LEN,))
    x = tf.keras.layers.Embedding(input_dim=max_features, output_dim=embed_dim)(inp)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units, return_sequences=True))(x)
    emb = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(lstm_units // 2), name="lstm_out")(x)
    x = tf.keras.layers.Dense(32, activation="relu")(emb)
    x = tf.keras.layers.Dropout(0.4)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


#  Plots

def _plot_training(history, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("LSTM Platform Classifier — Training History", fontsize=13)

    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {path}")



#  Main entry point

def run_nn_analysis(jobs: list) -> None:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import tokenizer_from_json
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    print("[INFO] Level I — LSTM neural analysis")
    texts, labels = _build_dataset(jobs)

    counts = {p: labels.count(i) for i, p in enumerate(PLATFORM_LABELS)}
    print(f"[INFO] Samples per platform: {counts}")
    if len(texts) < 6:
        print("[WARN] Too few samples — skipping NN analysis")
        return

    tok, X = _tokenize(texts, NN_MAX_FEATURES, NN_SEQ_LEN)
    y = np.array(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if min(counts.values()) >= 2 else None,
    )

    if PLATFORM_MODEL_PATH.exists() and PLATFORM_TOKENIZER_PATH.exists():
        print("[INFO] Loading saved platform model from data/models/")
        model = tf.keras.models.load_model(str(PLATFORM_MODEL_PATH))
        tok   = tokenizer_from_json(PLATFORM_TOKENIZER_PATH.read_text(encoding="utf-8"))
        history = None
    else:
        print(f"[INFO] Train: {len(X_train)}, Test: {len(X_test)}")
        model = _build_model(NN_MAX_FEATURES, NN_EMBEDDING_DIM, NN_LSTM_UNITS, len(PLATFORM_LABELS))
        model.summary()
        history = model.fit(
            X_train, y_train,
            epochs=NN_EPOCHS, batch_size=NN_BATCH_SIZE,
            validation_data=(X_test, y_test), verbose=1,
        )
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(PLATFORM_MODEL_PATH))
        PLATFORM_TOKENIZER_PATH.write_text(tok.to_json(), encoding="utf-8")
        print(f"[OK] Platform model saved to {PLATFORM_MODEL_PATH}")

    if history is not None:
        _plot_training(history, OUTPUT_FILES["nn_training"])
    elif not OUTPUT_FILES["nn_training"].exists():
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Loaded from cache — training history not available",
                ha="center", va="center", transform=ax.transAxes)
        plt.savefig(str(OUTPUT_FILES["nn_training"]), dpi=100)
        plt.close()

    # Classification report
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    present = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
    present_names = [PLATFORM_LABELS[i] for i in present]

    test_acc = (y_pred == y_test).mean()
    print(f"[OK] Platform classifier — test accuracy: {test_acc:.3f}")
    print(classification_report(y_test, y_pred, labels=present, target_names=present_names, zero_division=0))

    report = classification_report(
        y_test, y_pred, labels=present, target_names=present_names,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(str(OUTPUT_FILES["nn_report"]), sep=";", encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES['nn_report']}")
