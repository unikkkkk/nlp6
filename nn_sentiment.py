import json
import os
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    OUTPUT_FILES, DATASETS_DIR, MODELS_DIR,
    SENT_MAX_FEATURES, SENT_SEQ_LEN, SENT_EMBEDDING_DIM,
    SENT_LSTM_UNITS, SENT_EPOCHS, SENT_BATCH_SIZE, SENT_TRAIN_SAMPLES,
    SENTIMENT_MODEL_PATH, SENTIMENT_TOKENIZER_PATH,
    TRANSLATIONS_JOBS_PATH, TRANSLATIONS_REVIEWS_PATH,
)


#  Dataset loading (Yelp Polarity via HuggingFace datasets)

def _load_yelp_data() -> Tuple[List[str], List[int]]:
    cache_pos = DATASETS_DIR / "yelp_pos.json"
    cache_neg = DATASETS_DIR / "yelp_neg.json"

    if cache_pos.exists() and cache_neg.exists():
        pos = json.loads(cache_pos.read_text(encoding="utf-8"))
        neg = json.loads(cache_neg.read_text(encoding="utf-8"))
        print(f"[OK] Loaded Yelp Polarity from cache ({len(pos)} pos, {len(neg)} neg)")
    else:
        try:
            from datasets import load_dataset
        except ImportError:
            print("[WARN] 'datasets' package not installed — falling back to hardcoded examples")
            return _hardcoded_fallback()

        print("[INFO] Downloading Yelp Polarity (first run, will be cached)...")
        try:
            ds = load_dataset("yelp_polarity", split="train", trust_remote_code=True)
        except Exception as e:
            print(f"[WARN] Could not load Yelp Polarity: {e} — using fallback")
            return _hardcoded_fallback()

        pos = [row["text"] for row in ds if row["label"] == 1][:SENT_TRAIN_SAMPLES]
        neg = [row["text"] for row in ds if row["label"] == 0][:SENT_TRAIN_SAMPLES]
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        cache_pos.write_text(json.dumps(pos, ensure_ascii=False), encoding="utf-8")
        cache_neg.write_text(json.dumps(neg, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Yelp Polarity cached ({len(pos)} pos, {len(neg)} neg)")

    texts  = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    return texts, labels


def _hardcoded_fallback() -> Tuple[List[str], List[int]]:
    pos = [
        "Great company with excellent work-life balance and supportive management.",
        "The team is friendly, the salary is competitive, and projects are interesting.",
        "Amazing culture, clear career growth, and flexible remote work options.",
        "Really enjoyed working here — great benefits, smart colleagues, modern tools.",
        "The management listens, the office is comfortable, and the pay is fair.",
        "Excellent onboarding, transparent processes, and genuinely interesting work.",
        "Best employer I have had — respectful environment and strong engineering culture.",
        "Great benefits package, good salary, and very reasonable working hours.",
        "The company invests in employees' professional development and training.",
        "Positive atmosphere, collaborative team, and honest feedback culture.",
    ] * 10
    neg = [
        "Terrible management, constant overtime, and below-market salary.",
        "High turnover rate, toxic environment, and no career growth whatsoever.",
        "Promises made during interviews were never fulfilled after joining.",
        "Poor communication, unclear expectations, and disorganised processes.",
        "Extremely stressful workplace with no work-life balance at all.",
        "The company does not care about employees — just numbers and deadlines.",
        "No training, no mentorship, and the tech stack is completely outdated.",
        "Management micromanages everything and does not trust the team.",
        "Unpaid overtime is expected and complaints are ignored by HR.",
        "Would not recommend — low pay, bad culture, and high employee burnout.",
    ] * 10
    texts  = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    print(f"[INFO] Using hardcoded fallback: {len(texts)} samples")
    return texts, labels


#  Tokenizer save / load

def _save_tokenizer(tok, path) -> None:
    path.write_text(tok.to_json(), encoding="utf-8")


def _load_tokenizer(path):
    from tensorflow.keras.preprocessing.text import tokenizer_from_json
    return tokenizer_from_json(path.read_text(encoding="utf-8"))


#  Model

def _build_sentiment_model(vocab_size: int):
    import tensorflow as tf

    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=SENT_EMBEDDING_DIM),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(SENT_LSTM_UNITS, return_sequences=True)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(SENT_LSTM_UNITS // 2)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def _get_or_train_model():
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from sklearn.model_selection import train_test_split
    import tensorflow as tf

    if SENTIMENT_MODEL_PATH.exists() and SENTIMENT_TOKENIZER_PATH.exists():
        print("[INFO] Loading saved sentiment model from data/models/")
        model = tf.keras.models.load_model(str(SENTIMENT_MODEL_PATH))
        tok   = _load_tokenizer(SENTIMENT_TOKENIZER_PATH)
        return model, tok

    print("[INFO] Training sentiment LSTM on Yelp Polarity...")
    texts, labels = _load_yelp_data()
    y = np.array(labels)

    tok = Tokenizer(num_words=SENT_MAX_FEATURES, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    seqs = tok.texts_to_sequences(texts)
    X = pad_sequences(seqs, maxlen=SENT_SEQ_LEN, padding="post", truncating="post")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

    model = _build_sentiment_model(SENT_MAX_FEATURES)
    model.summary()
    history = model.fit(
        X_train, y_train,
        epochs=SENT_EPOCHS,
        batch_size=SENT_BATCH_SIZE,
        validation_data=(X_val, y_val),
        verbose=1,
    )
    val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"[OK] Sentiment LSTM trained — best val accuracy: {val_acc:.3f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(SENTIMENT_MODEL_PATH))
    _save_tokenizer(tok, SENTIMENT_TOKENIZER_PATH)
    print(f"[OK] Model saved to {SENTIMENT_MODEL_PATH}")

    return model, tok


#  Translation

def _translate_batch(texts: List[str], cache_path=None) -> List[str]:
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(texts):
            print(f"[OK] Loaded translations from cache ({len(cached)} texts)")
            return cached

    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        print("[WARN] deep_translator not installed — skipping translation")
        return texts

    results: List[str] = []
    for text in texts:
        snippet = text[:400]
        try:
            translated = GoogleTranslator(source="auto", target="en").translate(snippet)
            results.append(translated or snippet)
        except Exception as e:
            print(f"[WARN] Translation failed: {e}")
            results.append(snippet)
        time.sleep(0.2)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Translations cached to {cache_path}")
    return results


#  Prediction

def _predict_sentiment(model, tok, texts: List[str]) -> List[str]:
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    if not texts:
        return []
    seqs = tok.texts_to_sequences(texts)
    X = pad_sequences(seqs, maxlen=SENT_SEQ_LEN, padding="post", truncating="post")
    probs = model.predict(X, verbose=0).flatten()
    return ["Positive" if p >= 0.5 else "Negative" for p in probs]


#  Charts

def _plot_sentiment_bar(df: pd.DataFrame, group_col: str, title: str, path) -> None:
    groups    = df[group_col].unique()
    pos_counts = [len(df[(df[group_col] == g) & (df["sentiment"] == "Positive")]) for g in groups]
    neg_counts = [len(df[(df[group_col] == g) & (df["sentiment"] == "Negative")]) for g in groups]

    x, width = np.arange(len(groups)), 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.5), 5))
    ax.bar(x - width / 2, pos_counts, width, label="Positive", color="#4CAF50", alpha=0.85)
    ax.bar(x + width / 2, neg_counts, width, label="Negative", color="#F44336", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved {path}")


#  Main entry point

def run_sentiment_analysis(jobs: list, reviews: list) -> None:
    print("[INFO] Level II — LSTM sentiment analysis (Yelp Polarity)")

    model, tok = _get_or_train_model()

    # Job postings
    print("[INFO] Translating job requirements...")
    job_texts  = [(j.requirements or j.description)[:400] for j in jobs]
    translated = _translate_batch(job_texts, cache_path=TRANSLATIONS_JOBS_PATH)
    sentiments = _predict_sentiment(model, tok, translated)

    jobs_df = pd.DataFrame({
        "source":    [j.source    for j in jobs],
        "title":     [j.title     for j in jobs],
        "company":   [j.company   for j in jobs],
        "url":       [j.url       for j in jobs],
        "sentiment": sentiments,
    })
    jobs_df.to_csv(str(OUTPUT_FILES["jobs_sentiment"]), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES['jobs_sentiment']}")
    _plot_sentiment_bar(jobs_df, "source", "Job Postings Sentiment by Platform (LSTM / Yelp)", OUTPUT_FILES["jobs_sent_chart"])
    pos_j = (jobs_df["sentiment"] == "Positive").sum()
    print(f"[OK] Jobs: Positive={pos_j}, Negative={len(jobs_df)-pos_j}, Total={len(jobs_df)}")

    # Reviews
    if reviews:
        print("[INFO] Translating reviews...")
        rev_texts = [r.text[:400] for r in reviews]
        rev_trans = _translate_batch(rev_texts, cache_path=TRANSLATIONS_REVIEWS_PATH)
        rev_sents  = _predict_sentiment(model, tok, rev_trans)

        reviews_df = pd.DataFrame({
            "source":    [r.source  for r in reviews],
            "company":   [r.company for r in reviews],
            "text":      [r.text    for r in reviews],
            "sentiment": rev_sents,
        })
        reviews_df.to_csv(str(OUTPUT_FILES["reviews_sentiment"]), sep=";", index=False, encoding="utf-8")
        print(f"[OK] Saved {OUTPUT_FILES['reviews_sentiment']}")
        _plot_sentiment_bar(reviews_df, "company", "Employer Reviews Sentiment by Company (LSTM / Yelp)", OUTPUT_FILES["reviews_sent_chart"])
        pos_r = (reviews_df["sentiment"] == "Positive").sum()
        print(f"[OK] Reviews: Positive={pos_r}, Negative={len(reviews_df)-pos_r}, Total={len(reviews_df)}")
    else:
        print("[WARN] No reviews — saving empty files")
        pd.DataFrame(columns=["source", "company", "text", "sentiment"]).to_csv(
            str(OUTPUT_FILES["reviews_sentiment"]), sep=";", index=False, encoding="utf-8"
        )
        _plot_sentiment_bar(pd.DataFrame({"company": [], "sentiment": []}),
                            "company", "Reviews Sentiment", OUTPUT_FILES["reviews_sent_chart"])
