import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_FILES
from scraper import JobItem, PLATFORM_TOTALS


# Work format detection

_REMOTE_PATTERNS = [r"\bremote\b", r"remote.first", r"повністю\s*дистанційно", r"100\s*%\s*remote"]
_HYBRID_PATTERNS = [r"\bhybrid\b", r"гібрид", r"частково\s*дистанційно"]
_OFFICE_PATTERNS = [r"\boffice\b", r"офіс", r"в\s*офісі", r"on.?site"]


def _work_format(job: JobItem) -> str:
    text = (job.title + " " + job.description + " " + job.requirements).lower()
    if any(re.search(p, text) for p in _REMOTE_PATTERNS):
        return "Remote"
    if any(re.search(p, text) for p in _HYBRID_PATTERNS):
        return "Hybrid"
    if any(re.search(p, text) for p in _OFFICE_PATTERNS):
        return "Office"
    return "Not specified"


# Skill frequency

SKILL_WHITELIST: dict[str, list[str]] = {
    "SQL":               ["sql"],
    "Python":            ["python"],
    "Excel":             ["excel"],
    "Tableau":           ["tableau"],
    "Power BI":          ["power bi"],
    "Looker":            ["looker"],
    "Google Sheets":     ["google sheets", "google таблиці"],
    "Google Analytics":  ["google analytics"],
    "Pandas":            ["pandas"],
    "NumPy":             ["numpy"],
    "Scikit-learn":      ["scikit", "sklearn"],
    "Spark":             ["spark", "apache spark", "pyspark"],
    "Airflow":           ["airflow"],
    "dbt":               [r"\bdbt\b"],
    "BigQuery":          ["bigquery", "big query"],
    "PostgreSQL":        ["postgresql", "postgres"],
    "MySQL":             ["mysql"],
    "MongoDB":           ["mongodb", "mongo"],
    "GCP":               ["gcp", "google cloud"],
    "AWS":               ["aws", "amazon web services"],
    "Azure":             ["azure"],
    "Git":               [r"\bgit\b"],
    "A/B testing":       ["a/b test", "a/b-тест", "ab test"],
    "Statistics":        ["statistic", "статистик"],
    "Machine Learning":  ["machine learning", "машинне навчання", r"\bml\b"],
    "Data Visualization":["data visual", "візуаліз"],
    "Regression":        ["regression", "регресі"],
}


def skill_frequency(jobs: list[JobItem], n: int = 20) -> dict[str, dict[str, float]]:
    sources   = sorted({j.source for j in jobs})
    src_total = {s: sum(1 for j in jobs if j.source == s) for s in sources}
    counts: dict[str, dict[str, int]] = {s: defaultdict(int) for s in sources}

    for job in jobs:
        text = (job.requirements or job.description).lower()
        for skill, patterns in SKILL_WHITELIST.items():
            if any(re.search(p, text) for p in patterns):
                counts[job.source][skill] += 1

    freq = {
        s: {skill: round(cnt / src_total[s] * 100, 1) for skill, cnt in counts[s].items()}
        for s in sources
    }
    found = {sk for s in freq for sk, pct in freq[s].items() if pct > 0}
    top   = sorted(found, key=lambda sk: max(freq[s].get(sk, 0) for s in sources), reverse=True)[:n]
    return {s: {sk: freq[s].get(sk, 0) for sk in top} for s in sources}


# Stats dataframe

def build_stats_df(jobs: list[JobItem]) -> pd.DataFrame:
    rows = []
    for job in jobs:
        rows.append({
            "source":      job.source,
            "company":     job.company,
            "salary_usd":  job.salary_usd if job.salary_usd > 0 else None,
            "has_salary":  job.salary_usd > 0,
            "work_format": _work_format(job),
            "req_words":   len((job.requirements or job.description).split()),
        })
    return pd.DataFrame(rows)


# Charts

def save_platform_comparison_chart(jobs: list[JobItem]) -> None:
    df        = build_stats_df(jobs)
    sources   = sorted(df["source"].unique())
    colors    = ["steelblue", "darkorange", "seagreen"]
    src_col   = {s: c for s, c in zip(sources, colors)}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Total available jobs (estimated from pagination) or scraped count fallback
    ax     = axes[0, 0]
    counts = df["source"].value_counts()
    totals = [PLATFORM_TOTALS.get(s, counts.get(s, 0)) for s in sources]
    has_estimated = any(s in PLATFORM_TOTALS for s in sources)
    bars   = ax.bar(sources, totals, color=[src_col[s] for s in sources])
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=10)
    ax.set_title("Доступних вакансій на платформі (оцінка)" if has_estimated
                 else "Зібрано вакансій по платформах")
    ax.set_ylabel("Кількість вакансій")

    # Salary
    ax          = axes[0, 1]
    salary_data = [df[df["source"] == s]["salary_usd"].dropna().tolist() for s in sources]
    salary_pct  = [round(df[df["source"] == s]["has_salary"].mean() * 100, 1) for s in sources]
    non_empty   = [(s, d, p) for s, d, p in zip(sources, salary_data, salary_pct) if d]

    if non_empty:
        bp_src, bp_data, bp_pct = zip(*non_empty)
        bp = ax.boxplot(bp_data, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 2})
        for patch, src in zip(bp["boxes"], bp_src):
            patch.set_facecolor(src_col[src])
        ax.set_xticks(range(1, len(bp_src) + 1))
        ax.set_xticklabels([f"{s}\n({p}% disclosed)" for s, p in zip(bp_src, bp_pct)], fontsize=8)
        ax.set_ylabel("Salary, USD")
        ax.set_title("Salary distribution per platform (disclosed only)")
    else:
        ax.bar(sources, salary_pct, color=[src_col[s] for s in sources])
        for i, (s, p) in enumerate(zip(sources, salary_pct)):
            ax.text(i, p + 0.5, f"{p}%", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("% of postings")
        ax.set_title("% of job postings with salary disclosed")

    # Work format
    ax         = axes[1, 0]
    formats    = ["Remote", "Hybrid", "Office", "Not specified"]
    fmt_colors = ["#4caf50", "#2196f3", "#ff9800", "#9e9e9e"]
    x          = np.arange(len(sources))
    width      = 0.18
    for i, (fmt, fc) in enumerate(zip(formats, fmt_colors)):
        vals = [round((df[df["source"] == s]["work_format"] == fmt).sum() / len(df[df["source"] == s]) * 100, 1)
                for s in sources]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=fmt, color=fc)
        for bar in bars:
            if bar.get_height() >= 5:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(sources)
    ax.set_ylabel("% of job postings")
    ax.set_title("Work format per platform")
    ax.legend(loc="upper right", fontsize=8)

    # Unique companies + avg req length
    ax        = axes[1, 1]
    ax2       = ax.twinx()
    unique_co = [df[df["source"] == s]["company"].nunique() for s in sources]
    avg_words = [round(df[df["source"] == s]["req_words"].mean()) for s in sources]
    bw        = 0.35
    b1 = ax.bar(x - bw / 2, unique_co, bw, label="Unique companies",
                color=[src_col[s] for s in sources], alpha=0.85)
    b2 = ax2.bar(x + bw / 2, avg_words, bw, label="Avg req. words",
                 color=[src_col[s] for s in sources], alpha=0.45, hatch="//")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(sources)
    ax.set_ylabel("Unique companies")
    ax2.set_ylabel("Avg. words in requirements")
    ax.set_title("Unique companies & requirements richness")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    lbls  = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, lbls, loc="upper right", fontsize=8)

    fig.suptitle("Comparative Platform Analysis — Data Analyst Job Market", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_FILES["platform_comparison"], dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {OUTPUT_FILES['platform_comparison']}")


def save_skills_chart(freq: dict[str, dict[str, float]]) -> None:
    sources = list(freq.keys())
    skills  = list(next(iter(freq.values())).keys())
    x       = np.arange(len(skills))
    width   = 0.8 / len(sources)
    colors  = ["steelblue", "darkorange", "seagreen"]

    fig, ax = plt.subplots(figsize=(max(14, len(skills) * 0.9), 6))
    for i, (src, color) in enumerate(zip(sources, colors)):
        vals   = [freq[src].get(sk, 0) for sk in skills]
        offset = (i - len(sources) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=src, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(skills, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("% of job postings")
    ax.set_title("Data Analyst skill requirements by platform")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_FILES["top_skills_chart"], dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {OUTPUT_FILES['top_skills_chart']}")


# Entry point

def run_comparison_analysis(jobs: list[JobItem]) -> None:
    if not jobs:
        print("[WARN] comparison: no jobs to analyse")
        return

    print(f"[INFO] Running comparative requirements analysis ({len(jobs)} jobs)...")

    df = build_stats_df(jobs)
    df.to_csv(OUTPUT_FILES["platform_stats"], sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES['platform_stats']}")

    save_platform_comparison_chart(jobs)

    print("[INFO] Computing skill frequency...")
    freq = skill_frequency(jobs)
    save_skills_chart(freq)

    summary = df.groupby("source").agg(
        postings=("source", "count"),
        unique_companies=("company", "nunique"),
        salary_pct=("has_salary", lambda x: f"{x.mean()*100:.0f}%"),
        avg_salary_usd=("salary_usd", lambda x: f"${x.mean():.0f}" if x.notna().any() else "—"),
        avg_req_words=("req_words", lambda x: f"{x.mean():.0f}"),
    )
    print("\n[INFO] Platform comparison summary:")
    print(summary.to_string())
