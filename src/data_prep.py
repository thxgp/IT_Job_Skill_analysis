"""Phase 1: Data loading, cleaning, normalization, and stratified splitting utilities."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Ordered from most specific to most general so specialized roles are matched first.
ROLE_PATTERNS: list[tuple[str, str]] = [
    ("Machine Learning Engineer", r"\b(machine learning|ml engineer|ai/?ml|deep learning|nlp engineer|llm)\b"),
    ("Data Scientist", r"\b(data scientist|data science)\b"),
    ("Data Analyst", r"\b(data analyst|business intelligence analyst|bi analyst|analytics engineer)\b"),
    ("DevOps Engineer", r"\b(devops|site reliability|sre|devsecops)\b"),
    ("Cloud Engineer", r"\b(cloud engineer|cloud architect|aws engineer|azure engineer|gcp engineer|cloudOps)\b"),
    ("Full Stack Developer", r"\b(full[\s-]?stack)\b"),
    ("Frontend Developer", r"\b(front[\s-]?end|react\s?developer|angular\s?developer|ui developer)\b"),
    ("Backend Developer", r"\b(back[\s-]?end|api developer|node\.?js developer)\b"),
    ("Python Developer", r"\b(python developer|python engineer|django developer|flask developer)\b"),
    ("Java Developer", r"\b(java developer|java engineer|j2ee|spring boot developer)\b"),
    ("QA / Software Testing Engineer", r"\b(qa|quality assurance|software test|test engineer|automation test|sdet|selenium)\b"),
    ("Software Engineer", r"\b(software engineer|software developer|sde|programmer)\b"),
]

TARGET_CITIES: list[tuple[str, str]] = [
    ("Bengaluru", r"\b(bengaluru|bangalore)\b"),
    ("Hyderabad", r"\b(hyderabad|secunderabad)\b"),
    ("Pune", r"\b(pune)\b"),
    ("Chennai", r"\b(chennai)\b"),
    ("Mumbai", r"\b(mumbai|navi mumbai|thane)\b"),
    ("Delhi NCR", r"\b(delhi|new delhi|ncr)\b"),
    ("Noida", r"\b(noida|greater noida)\b"),
    ("Gurugram", r"\b(gurugram|gurgaon)\b"),
]


def load_naukri_jsonl(file_paths: Iterable[Path]) -> pd.DataFrame:
    """Load one or more Naukri JSONL files into a DataFrame with source metadata."""
    records: list[dict] = []
    for path in file_paths:
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["source_file"] = path.name
                row["source_platform"] = "Naukri"
                records.append(row)
    return pd.DataFrame(records)


def clean_html_text(text: object) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^a-zA-Z0-9\+\#\.\s,/-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_job_category(title: object) -> str | None:
    """Map raw job title to one of the 12 standardized PRD IT job categories."""
    if not title or (isinstance(title, float) and np.isnan(title)):
        return None
    t = str(title).lower()
    for category, pattern in ROLE_PATTERNS:
        if re.search(pattern, t):
            return category
    return None


def standardize_location(location: object) -> str:
    """Standardize Indian city names, preserving primary IT hubs and Bengaluru focus."""
    if not location or (isinstance(location, float) and np.isnan(location)):
        return "Unknown"
    loc_str = str(location).strip()
    loc_lower = loc_str.lower()

    if "remote" in loc_lower and not any(re.search(p, loc_lower) for _, p in TARGET_CITIES):
        return "Remote"

    matched_cities = [city for city, pattern in TARGET_CITIES if re.search(pattern, loc_lower)]
    if "Bengaluru" in matched_cities:
        # Keep Bengaluru explicit when listed, or Multi-City if combined with 3+ hubs
        return "Bengaluru" if len(matched_cities) <= 2 else "Multi-City (incl. Bengaluru)"
    if len(matched_cities) == 1:
        return matched_cities[0]
    if len(matched_cities) > 1:
        return "Multi-City"
    return "Other India"


def parse_experience_years(exp: object) -> tuple[float, float, str]:
    """Extract (min_years, max_years, experience_category) from Naukri experience strings."""
    if not exp or (isinstance(exp, float) and np.isnan(exp)):
        return np.nan, np.nan, "Unknown"
    nums = re.findall(r"\d+(?:\.\d+)?", str(exp))
    if len(nums) >= 2:
        lo, hi = float(nums[0]), float(nums[1])
    elif len(nums) == 1:
        lo = hi = float(nums[0])
    else:
        return np.nan, np.nan, "Unknown"

    mid = (lo + hi) / 2.0
    if mid <= 2:
        cat = "Entry-Level (0-2 yrs)"
    elif mid <= 5:
        cat = "Mid-Level (2-5 yrs)"
    elif mid <= 10:
        cat = "Senior (5-10 yrs)"
    else:
        cat = "Lead / Principal (10+ yrs)"
    return lo, hi, cat


def parse_salary_lpa(salary: object) -> float:
    """Parse disclosed INR LPA midpoint; return NaN for 'Not disclosed' (never assume 0)."""
    if not salary or (isinstance(salary, float) and np.isnan(salary)):
        return np.nan
    s = str(salary).strip()
    if "not disclosed" in s.lower() or "unpaid" in s.lower():
        return np.nan
    # Typical Naukri format: '12-15 Lacs PA' or '8.5-14 Lacs PA'
    if "lac" in s.lower() or "lpa" in s.lower():
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        if len(nums) >= 2:
            return float(np.mean(nums[:2]))
        if len(nums) == 1:
            return nums[0]
    return np.nan


def preprocess_naukri_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean, deduplicate, and normalize raw Naukri records per PRD Phase 1 rules."""
    df = df_raw.copy()

    # Keep only essential columns that exist
    keep_cols = [
        "jobId", "title", "companyName", "jobDescription", "tagsAndSkills",
        "location", "experience", "salary", "currency", "createdDate",
        "jdURL", "source_file", "source_platform",
    ]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    # 1. Remove duplicates by jobId, then by (title, companyName, location)
    if "jobId" in df.columns:
        df = df.drop_duplicates(subset=["jobId"], keep="first")
    df = df.drop_duplicates(subset=["title", "companyName", "location"], keep="first")

    # 2. Drop invalid/incomplete postings missing core text or location
    df = df.dropna(subset=["title", "jobDescription", "location"]).copy()
    df["jobDescription"] = df["jobDescription"].astype(str)
    df = df[df["jobDescription"].str.strip().str.len() >= 30].copy()

    # 3. Handle dates (convert 1970-01-01 epoch placeholders to NaT)
    if "createdDate" in df.columns:
        df["posted_date"] = pd.to_datetime(df["createdDate"], errors="coerce")
        df.loc[df["posted_date"] < pd.Timestamp("2000-01-01"), "posted_date"] = pd.NaT

    # 4. Normalize target job_category and filter to the 12 PRD IT categories
    df["job_category"] = df["title"].apply(normalize_job_category)
    df = df.dropna(subset=["job_category"]).copy()

    # 5. Standardize location & Bengaluru indicator
    df["city_standardized"] = df["location"].apply(standardize_location)
    df["is_bengaluru"] = df["city_standardized"].str.contains("Bengaluru", na=False)

    # 6. Parse experience and salary (missing salary stays NaN, never 0)
    exp_parsed = df["experience"].apply(parse_experience_years)
    df["exp_min_years"] = [x[0] for x in exp_parsed]
    df["exp_max_years"] = [x[1] for x in exp_parsed]
    df["experience_category"] = [x[2] for x in exp_parsed]
    df["salary_lpa_mid"] = df["salary"].apply(parse_salary_lpa)

    # 7. Clean text fields
    df["tagsAndSkills"] = df["tagsAndSkills"].fillna("").astype(str)
    df["clean_description"] = df["jobDescription"].apply(clean_html_text).str.lower()
    df["clean_skills_text"] = df["tagsAndSkills"].apply(clean_html_text).str.lower()

    return df.reset_index(drop=True)


def create_balanced_sample(
    df: pd.DataFrame,
    max_per_category: int = 400,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a balanced working dataset (~3,000-5,000 records per PRD Section 3.4)."""
    sampled_parts = []
    for _, group in df.groupby("job_category", sort=True):
        n = min(len(group), max_per_category)
        sampled_parts.append(group.sample(n=n, random_state=random_state))
    return (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


def stratified_split(
    df: pd.DataFrame,
    target_col: str = "job_category",
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratified 70/30 train-test split."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
