import re
import time
from dataclasses import dataclass
from typing import Optional

import requests
from bs4 import BeautifulSoup

from config import HEADERS, SOURCES, REQUEST_TIMEOUT, REQUEST_DELAY


@dataclass(frozen=True)
class JobItem:
    source: str
    title: str
    company: str
    description: str
    url: str
    requirements: str = ""
    company_url: str  = ""
    salary_raw: str   = ""
    salary_usd: float = 0.0


@dataclass(frozen=True)
class ReviewItem:
    source: str
    company: str
    text: str


#  Helpers

def _get(url: str, params: Optional[dict] = None) -> Optional[BeautifulSoup]:
    try:
        r = requests.get(url, headers=HEADERS, params=params, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return BeautifulSoup(r.text, "lxml")
    except Exception as e:
        print(f"[WARN] GET {url} failed: {e}")
        return None


def _clean(text: str) -> str:
    return " ".join(text.split())


#  Requirements extraction

_REQ_STARTS = [
    r"вимог[иа]\s*[:：]?",
    r"requirements?\s*[:：]?",
    r"для нас важливо",
    r"ти наш кандидат",
    r"що ми очікуємо",
    r"необхідні навички",
    r"you(?:\'ll|\ will) need",
    r"what you(?:\'ll|\ will) bring",
    r"qualifications?\s*[:：]?",
    r"skills\s+(?:required|needed)\s*[:：]?",
    r"🛠\s*requirements?",
]

_REQ_ENDS = [
    r"обов.язки\s*[:：]?",
    r"responsibilities?\s*[:：]?",
    r"ми пропонуємо",
    r"what we offer",
    r"benefits?\s*[:：]?",
    r"умови\s*[:：]",
    r"про компанію",
    r"about (?:us|the company)",
    r"твій шлях до команди",
    r"hiring process",
]


def _extract_requirements(text: str) -> str:
    tl = text.lower()

    # find the earliest requirements section marker
    best_start = len(text)
    for pat in _REQ_STARTS:
        m = re.search(pat, tl)
        if m and m.start() < best_start:
            best_start = m.start()

    if best_start == len(text):
        return text  # no section found — use full text

    # find the nearest end marker after the start
    end = len(text)
    search_from = best_start + 1
    for pat in _REQ_ENDS:
        m = re.search(pat, tl[search_from:])
        if m:
            candidate = search_from + m.start()
            if candidate < end:
                end = candidate

    return text[best_start:end].strip()


#  Salary parsing

_UAH_TO_USD: float = 42.0   # approximate exchange rate

def _parse_salary_usd(raw: str) -> float:
    # 0 if unparseable or no currency detected
    if not raw:
        return 0.0
    s = raw.replace("\u00a0", " ").replace(" ", "").lower()
    is_uah = any(c in s for c in ("грн", "uah", "₴"))
    is_usd = any(c in s for c in ("$", "usd"))
    # extract all numbers (handles "5000–8000" and "5k" etc.)
    nums = [float(n.replace("k", "000")) for n in re.findall(r"\d+(?:\.\d+)?k?", s) if n]
    if not nums:
        return 0.0
    median = sum(nums) / len(nums)
    if is_uah:
        return round(median / _UAH_TO_USD, 0)
    if is_usd or median < 15_000:    # if no currency marker but value looks like USD range
        return round(median, 0)
    return round(median / _UAH_TO_USD, 0)


#  Full-page requirement fetchers

def _fetch_work_ua_requirements(url: str) -> str:
    soup = _get(url)
    if soup is None:
        return ""
    el = soup.find("div", id="job-description")
    return _extract_requirements(el.get_text(separator="\n", strip=True)) if el else ""


def _fetch_dou_ua_requirements(url: str) -> str:
    soup = _get(url)
    if soup is None:
        return ""
    el = soup.find("div", class_="vacancy-section")
    return _extract_requirements(el.get_text(separator="\n", strip=True)) if el else ""


#  Pagination detection

def _last_page_number(soup: BeautifulSoup) -> int:
    for selector in [
        lambda s: s.find("ul", class_="pagination"),
        lambda s: s.find("div", class_="b-pager"),
        lambda s: s.find("nav", attrs={"aria-label": re.compile(r"pag", re.I)}),
    ]:
        container = selector(soup)
        if container:
            nums = []
            for a in container.find_all("a"):
                t = a.get_text(strip=True)
                if t.isdigit():
                    nums.append(int(t))
                pg = a.get("data-page", "")
                if str(pg).isdigit():
                    nums.append(int(pg))
            if nums:
                return max(nums)
    return 0   # 0 = could not detect


# module-level registry populated during scraping — used by comparison.py
PLATFORM_TOTALS: dict[str, int] = {}


#  work.ua scraper

def scrape_work_ua() -> list[JobItem]:
    cfg = SOURCES["work_ua"]
    jobs: list[JobItem] = []
    items_per_page: list[int] = []
    total_pages_available = 0

    for page in range(1, cfg["max_pages"] + 1):
        url  = cfg["jobs_url"] if page == 1 else f"{cfg['jobs_url']}?page={page}"
        soup = _get(url)
        if soup is None:
            break

        if page == 1:
            total_pages_available = _last_page_number(soup)

        cards = soup.find_all("div", class_="job-link")
        if not cards:
            print(f"[WARN] work.ua page {page}: no job cards found, stopping")
            break
        items_per_page.append(len(cards))

        for card in cards:
            try:
                h2       = card.find("h2", class_="my-0")
                link_tag = h2.find("a") if h2 else None
                title    = _clean(link_tag.get_text()) if link_tag else ""
                href     = link_tag.get("href", "") if link_tag else ""
                full_url = f"https://www.work.ua{href}" if href.startswith("/") else href

                # salary also uses strong-600 and appears first when present take last
                company_tags = card.find_all("span", class_="strong-600")
                salary_raw = ""
                if len(company_tags) >= 2:
                    salary_raw = _clean(company_tags[0].get_text())
                company = _clean(company_tags[-1].get_text()) if company_tags else "—"

                p_tags      = card.find_all("p")
                description = _clean(p_tags[0].get_text()) if p_tags else ""

                if title:
                    requirements = _fetch_work_ua_requirements(full_url) if full_url else ""
                    if requirements:
                        time.sleep(REQUEST_DELAY)
                    jobs.append(JobItem(
                        source="work.ua",
                        title=title,
                        company=company,
                        description=description,
                        url=full_url,
                        requirements=requirements,
                        salary_raw=salary_raw,
                        salary_usd=_parse_salary_usd(salary_raw),
                    ))
            except Exception as e:
                print(f"[WARN] work.ua card parse error: {e}")

        print(f"[INFO] work.ua page {page}: {len(cards)} cards")
        time.sleep(REQUEST_DELAY)

    if items_per_page and total_pages_available > 0:
        per_page   = items_per_page[0]
        last_count = items_per_page[-1]
        estimated  = (total_pages_available - 1) * per_page + last_count
        PLATFORM_TOTALS["work.ua"] = estimated
        print(f"[INFO] work.ua total pages: {total_pages_available}, estimated total: {estimated}")
    print(f"[OK] work.ua scraped: {len(jobs)} jobs")
    return jobs


#  dou.ua scraper

def scrape_dou_ua() -> list[JobItem]:
    cfg = SOURCES["dou_ua"]
    jobs: list[JobItem] = []
    items_per_page: list[int] = []
    total_pages_available = 0

    for page in range(1, cfg["max_pages"] + 1):
        url  = cfg["jobs_url"] if page == 1 else f"{cfg['jobs_url']}&page={page}"
        soup = _get(url)
        if soup is None:
            break

        if page == 1:
            total_pages_available = _last_page_number(soup)

        cards = soup.find_all("li", class_="l-vacancy")
        if not cards:
            print(f"[WARN] dou.ua page {page}: no cards found")
            break
        items_per_page.append(len(cards))

        for card in cards:
            try:
                link_tag    = card.find("a", class_="vt")
                title       = _clean(link_tag.get_text()) if link_tag else ""
                href        = link_tag.get("href", "") if link_tag else ""

                company_tag  = card.find("a", class_="company")
                company      = _clean(company_tag.get_text()) if company_tag else "—"
                company_href = company_tag.get("href", "") if company_tag else ""
                company_url  = company_href if company_href.startswith("http") else (
                    f"https://jobs.dou.ua{company_href}" if company_href else ""
                )

                desc_tag    = card.find("div", class_="sh-info") or card.find("p")
                description = _clean(desc_tag.get_text()) if desc_tag else ""

                salary_tag = card.find("span", class_="salary")
                salary_raw = _clean(salary_tag.get_text()) if salary_tag else ""

                if title:
                    requirements = _fetch_dou_ua_requirements(href) if href else ""
                    if requirements:
                        time.sleep(REQUEST_DELAY)
                    jobs.append(JobItem(
                        source="dou.ua",
                        title=title,
                        company=company,
                        description=description,
                        url=href,
                        requirements=requirements,
                        company_url=company_url,
                        salary_raw=salary_raw,
                        salary_usd=_parse_salary_usd(salary_raw),
                    ))
            except Exception as e:
                print(f"[WARN] dou.ua card parse error: {e}")

        print(f"[INFO] dou.ua page {page}: {len(cards)} cards")
        time.sleep(REQUEST_DELAY)

    if items_per_page and total_pages_available > 0:
        per_page   = items_per_page[0]
        last_count = items_per_page[-1]
        estimated  = (total_pages_available - 1) * per_page + last_count
        PLATFORM_TOTALS["dou.ua"] = estimated
        print(f"[INFO] dou.ua total pages: {total_pages_available}, estimated total: {estimated}")
    print(f"[OK] dou.ua scraped: {len(jobs)} jobs")
    return jobs


#  djinni.co scraper

def scrape_djinni() -> list[JobItem]:
    cfg = SOURCES["djinni"]
    jobs: list[JobItem] = []
    items_per_page: list[int] = []
    total_pages_available = 0

    for page in range(1, cfg["max_pages"] + 1):
        params = {"page": page} if page > 1 else {}
        soup   = _get(cfg["jobs_url"], params=params)
        if soup is None:
            break

        if page == 1:
            total_pages_available = _last_page_number(soup)

        cards = soup.find_all("div", class_="job-item")
        if not cards:
            print(f"[WARN] djinni.co page {page}: no cards found")
            break
        items_per_page.append(len(cards))

        for card in cards:
            try:
                header_link = card.find("a", class_="job_item__header-link")
                href        = header_link.get("href", "") if header_link else ""
                full_url    = f"https://djinni.co{href}" if href.startswith("/") else href

                title_tag = card.find("h2", class_="job-item__position")
                title     = _clean(title_tag.get_text()) if title_tag else ""

                company_tag = card.find("span", class_="text-gray-800")
                company     = _clean(company_tag.get_text()) if company_tag else "—"

                desc_div = card.find("div", id=lambda i: i and i.startswith("job-description-"))
                if desc_div:
                    # remove the "Більше" link, take all remaining text
                    for a in desc_div.find_all("a"):
                        a.decompose()
                    full_text = _clean(desc_div.get_text())
                else:
                    full_text = ""

                requirements = _extract_requirements(full_text) if full_text else ""

                # djinni.co shows salary in a badge: e.g. "$3000 – $5000"
                salary_tag = card.find("span", class_=re.compile(r"public-salary-item|salary"))
                if not salary_tag:
                    salary_tag = card.find("span", string=re.compile(r"\$|\d+\s*k", re.I))
                salary_raw = _clean(salary_tag.get_text()) if salary_tag else ""

                if title:
                    jobs.append(JobItem(
                        source="djinni.co",
                        title=title,
                        company=company,
                        description=full_text,
                        url=full_url,
                        requirements=requirements,
                        salary_raw=salary_raw,
                        salary_usd=_parse_salary_usd(salary_raw),
                    ))
            except Exception as e:
                print(f"[WARN] djinni.co card parse error: {e}")

        print(f"[INFO] djinni.co page {page}: {len(cards)} cards")
        time.sleep(REQUEST_DELAY)

    if items_per_page and total_pages_available > 0:
        per_page   = items_per_page[0]
        last_count = items_per_page[-1]
        estimated  = (total_pages_available - 1) * per_page + last_count
        PLATFORM_TOTALS["djinni.co"] = estimated
        print(f"[INFO] djinni.co total pages: {total_pages_available}, estimated total: {estimated}")
    print(f"[OK] djinni.co scraped: {len(jobs)} jobs")
    return jobs


#  Reviews scraper (dou.ua only)

def _fetch_dou_reviews(company_url: str, max_reviews: int = 10) -> list[str]:
    # company_url may point to /vacancies/ subpage extract base company URL
    m = re.match(r"(https://jobs\.dou\.ua/companies/[^/]+/)", company_url)
    base = m.group(1) if m else company_url.rstrip("/") + "/"
    reviews_url = base + "reviews/"
    soup = _get(reviews_url)
    if soup is None:
        return []
    texts = []
    for block in soup.find_all("div", class_="b-comment")[:max_reviews]:
        text_div = block.find("div", class_="l-text")
        if text_div:
            text = _clean(text_div.get_text(separator=" "))
            if len(text) > 30:
                texts.append(text)
    return texts


def scrape_reviews(jobs: list[JobItem], max_companies: int = 10) -> list[ReviewItem]:
    from collections import Counter

    dou_jobs = [j for j in jobs if j.source == "dou.ua" and j.company_url]
    company_counts = Counter(j.company for j in dou_jobs)
    top_companies = [company for company, _ in company_counts.most_common(max_companies)]

    # keep first seen company_url per company name
    url_by_company: dict[str, str] = {}
    for job in dou_jobs:
        if job.company not in url_by_company:
            url_by_company[job.company] = job.company_url

    reviews: list[ReviewItem] = []
    for company in top_companies:
        company_url = url_by_company.get(company, "")
        if not company_url:
            continue
        texts = _fetch_dou_reviews(company_url)
        for text in texts:
            reviews.append(ReviewItem(source="dou.ua", company=company, text=text))
        print(f"[INFO] reviews: {company.encode('ascii', 'replace').decode()} - {len(texts)} found")
        time.sleep(REQUEST_DELAY)

    print(f"[OK] reviews scraped: {len(reviews)} total from {len(top_companies)} companies")
    return reviews
