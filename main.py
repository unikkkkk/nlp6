import json
import os

import pandas as pd

from config import OUTPUT_FILES, OUTPUT_DIR, SCRAPED_DIR, DATASETS_DIR, MODELS_DIR
from scraper import scrape_work_ua, scrape_dou_ua, scrape_djinni, scrape_reviews
from comparison import run_comparison_analysis
from nn_similarity import run_nn_analysis
from nn_sentiment import run_sentiment_analysis


def _jobs_to_records(jobs: list) -> list[dict]:
    return [{
        "source":       j.source,
        "title":        j.title,
        "company":      j.company,
        "description":  j.description,
        "requirements": j.requirements,
        "url":          j.url,
        "company_url":  j.company_url,
        "salary_raw":   j.salary_raw,
        "salary_usd":   j.salary_usd,
    } for j in jobs]


def _records_to_jobs(records: list[dict]):
    from scraper import JobItem
    return [JobItem(**{k: r[k] for k in JobItem.__dataclass_fields__}) for r in records]


def _load_or_scrape(key: str, scrape_fn) -> list:
    path = SCRAPED_DIR / f"{key}_raw.json"
    if path.exists():
        records = json.loads(path.read_text(encoding="utf-8"))
        print(f"[OK] Loaded {path} from cache ({len(records)} records)")
        return _records_to_jobs(records)
    jobs = scrape_fn()
    path.write_text(
        json.dumps(_jobs_to_records(jobs), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] Saved {path} ({len(jobs)} records)")
    return jobs


def _load_or_scrape_reviews(all_jobs: list) -> list:
    path = SCRAPED_DIR / "reviews_raw.json"
    if path.exists():
        records = json.loads(path.read_text(encoding="utf-8"))
        print(f"[OK] Loaded {path} from cache ({len(records)} reviews)")
        from scraper import ReviewItem
        return [ReviewItem(**r) for r in records]
    reviews = scrape_reviews(all_jobs)
    if reviews:
        path.write_text(
            json.dumps([{"source": r.source, "company": r.company, "text": r.text}
                        for r in reviews], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] Saved {path} ({len(reviews)} reviews)")
    return reviews


def main() -> int:
    for d in (OUTPUT_DIR, SCRAPED_DIR, DATASETS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 1: Web scraping ===")
    work_jobs   = _load_or_scrape("work_ua", scrape_work_ua)
    dou_jobs    = _load_or_scrape("dou_ua",  scrape_dou_ua)
    djinni_jobs = _load_or_scrape("djinni",  scrape_djinni)
    all_jobs    = work_jobs + dou_jobs + djinni_jobs
    print(f"[INFO] Total: {len(all_jobs)} jobs")

    print("\n=== Step 2: Saving output CSVs ===")
    for key, jobs in [("work_ua", work_jobs), ("dou_ua", dou_jobs), ("djinni", djinni_jobs)]:
        df = pd.DataFrame(_jobs_to_records(jobs))
        df.to_csv(str(OUTPUT_FILES[key]), sep=";", index=False, encoding="utf-8")
        print(f"[OK] Saved {OUTPUT_FILES[key]} ({len(df)} rows)")

    agg_df = pd.DataFrame(_jobs_to_records(all_jobs))
    agg_df.to_csv(str(OUTPUT_FILES["aggregated"]), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES['aggregated']} ({len(agg_df)} rows total)")

    print("\n=== Step 3: Level I — Statistical comparison ===")
    run_comparison_analysis(all_jobs)

    print("\n=== Step 3b: Level I — NN similarity analysis ===")
    if len(all_jobs) >= 6:
        run_nn_analysis(all_jobs)
    else:
        print("[WARN] Not enough jobs for NN analysis")

    print("\n=== Step 4: Employer reviews ===")
    reviews = _load_or_scrape_reviews(all_jobs)

    print("\n=== Step 5: Level II — Sentiment analysis with LSTM ===")
    run_sentiment_analysis(all_jobs, reviews)

    print("\n=== Summary ===")
    print(f"  work.ua:   {len(work_jobs)} jobs")
    print(f"  dou.ua:    {len(dou_jobs)} jobs")
    print(f"  djinni.co: {len(djinni_jobs)} jobs")
    print(f"  Total:     {len(all_jobs)} jobs | Reviews: {len(reviews)}")
    print("Output files:")
    for path in OUTPUT_FILES.values():
        status = "[OK]" if path.exists() else "[MISSING]"
        print(f"  {status} {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
