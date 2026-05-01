from pathlib import Path
from typing import Final

LAB_DIR: Final[Path] = Path(__file__).parent

DATA_DIR:     Final[Path] = LAB_DIR / "data"
SCRAPED_DIR:  Final[Path] = DATA_DIR / "scraped"
DATASETS_DIR: Final[Path] = DATA_DIR / "datasets"
MODELS_DIR:   Final[Path] = DATA_DIR / "models"
OUTPUT_DIR:   Final[Path] = LAB_DIR / "output"

HEADERS: Final[dict] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "uk-UA,uk;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

SOURCES: Final[dict] = {
    "work_ua": {
        "name":     "work.ua",
        "jobs_url": "https://www.work.ua/jobs-data+analyst/",
        "max_pages": 3,
    },
    "dou_ua": {
        "name":     "dou.ua",
        "jobs_url": "https://jobs.dou.ua/vacancies/?category=Data+Science",
        "max_pages": 2,
    },
    "djinni": {
        "name":     "djinni.co",
        "jobs_url": "https://djinni.co/jobs/?primary_keyword=Data+Analyst",
        "max_pages": 2,
    },
}

REQUEST_TIMEOUT: Final[int]   = 15
REQUEST_DELAY:   Final[float] = 1.5

OUTPUT_FILES: Final[dict] = {
    "work_ua":              OUTPUT_DIR / "01_work_ua_jobs.csv",
    "dou_ua":               OUTPUT_DIR / "02_dou_ua_jobs.csv",
    "djinni":               OUTPUT_DIR / "03_djinni_jobs.csv",
    "aggregated":           OUTPUT_DIR / "04_aggregated_jobs.csv",
    "platform_stats":       OUTPUT_DIR / "05_platform_stats.csv",
    "platform_comparison":  OUTPUT_DIR / "06_platform_comparison.png",
    "top_skills_chart":     OUTPUT_DIR / "07_top_skills.png",
    "nn_training":          OUTPUT_DIR / "08_nn_training.png",
    "nn_report":            OUTPUT_DIR / "09_nn_report.csv",
    "jobs_sentiment":       OUTPUT_DIR / "10_jobs_sentiment.csv",
    "jobs_sent_chart":      OUTPUT_DIR / "11_jobs_sentiment_chart.png",
    "reviews_sentiment":    OUTPUT_DIR / "12_reviews_sentiment.csv",
    "reviews_sent_chart":   OUTPUT_DIR / "13_reviews_sentiment_chart.png",
}

PLATFORM_LABELS: Final[list] = ["work.ua", "dou.ua", "djinni.co"]

#  Level I
NN_EPOCHS:        Final[int] = 20
NN_BATCH_SIZE:    Final[int] = 8
NN_MAX_FEATURES:  Final[int] = 3000
NN_SEQ_LEN:       Final[int] = 80
NN_EMBEDDING_DIM: Final[int] = 32
NN_LSTM_UNITS:    Final[int] = 32

#  Level II
SENT_MAX_FEATURES:  Final[int] = 10000
SENT_SEQ_LEN:       Final[int] = 200
SENT_EMBEDDING_DIM: Final[int] = 64
SENT_LSTM_UNITS:    Final[int] = 64
SENT_EPOCHS:        Final[int] = 3
SENT_BATCH_SIZE:    Final[int] = 64
SENT_TRAIN_SAMPLES: Final[int] = 3000   # per class from Yelp Polarity

SENTIMENT_MODEL_PATH: Final[Path] = MODELS_DIR / "sentiment_lstm.keras"
SENTIMENT_TOKENIZER_PATH: Final[Path] = MODELS_DIR / "sentiment_tokenizer.json"

PLATFORM_MODEL_PATH: Final[Path] = MODELS_DIR / "platform_lstm.keras"
PLATFORM_TOKENIZER_PATH: Final[Path] = MODELS_DIR / "platform_tokenizer.json"

TRANSLATIONS_JOBS_PATH: Final[Path] = SCRAPED_DIR / "translations_jobs.json"
TRANSLATIONS_REVIEWS_PATH: Final[Path] = SCRAPED_DIR / "translations_reviews.json"
