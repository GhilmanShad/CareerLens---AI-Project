"""Build ``data/job_postings.csv`` from the local Kaggle dataset.

By default the raw files are read from the ``dataset/`` folder (falling back
to ``archive/``). Live-API data is not touched: it remains in
``data/live_jobs.db``.
"""
import os

import numpy as np
import pandas as pd

from modules.dataset_paths import (
    PROCESSED_DATASET,
    companies_path,
    raw_postings_path,
)


def prepare_dataset(
    raw_path=None,
    companies_file=None,
    output_path=None,
    verbose=True,
):
    """Convert the raw Kaggle postings into the project's canonical CSV.

    Returns the output path on success, or ``None`` when the raw dataset is
    missing. The function is safe to call again: it simply overwrites the
    processed CSV.
    """
    raw_path = raw_path or raw_postings_path()
    companies_file = companies_file or companies_path()
    output_path = output_path or PROCESSED_DATASET

    if raw_path is None or not os.path.exists(raw_path):
        if verbose:
            print(
                "Error: local postings file nahi mili. "
                "dataset/postings.csv (ya archive/postings.csv) rakhein."
            )
        return None

    if verbose:
        print(f"Data load ho raha hai: {raw_path}")

    try:
        if str(raw_path).lower().endswith(".csv"):
            # Sirf zaroori columns padho: 500MB+ raw file ka memory footprint
            # kam rakhne ke liye baqi 20+ columns skip kar do.
            available = pd.read_csv(raw_path, nrows=0).columns
            wanted = [
                "title",
                "job_title",
                "company_id",
                "company_name",
                "normalized_salary",
                "currency",
                "formatted_experience_level",
                "description",
            ]
            usecols = [column for column in wanted if column in available]
            jobs = pd.read_csv(
                raw_path,
                usecols=usecols,
                low_memory=True,
            )
        else:
            jobs = pd.read_excel(raw_path)
    except Exception as exc:
        if verbose:
            print(f"Postings file read karne mein error: {exc}")
        return None

    # Kaggle dataset mein title column ka naam 'title' hai, use 'job_title' banao.
    if "title" in jobs.columns and "job_title" not in jobs.columns:
        jobs = jobs.rename(columns={"title": "job_title"})

    # Companies ka naam merge karo (agar lookup file mojood hai).
    if companies_file is not None and os.path.exists(companies_file):
        if verbose:
            print(f"Companies ka naam merge kiya ja raha hai: {companies_file}")
        companies = pd.read_csv(companies_file, usecols=["company_id", "name"])
        jobs = jobs.merge(companies, on="company_id", how="left")
        jobs = jobs.rename(columns={"name": "company"})

    # Newer Kaggle exports already carry company_name; use it as a fallback.
    if "company" not in jobs.columns:
        jobs["company"] = jobs.get("company_name", pd.NA)
    elif "company_name" in jobs.columns:
        jobs["company"] = jobs["company"].fillna(jobs["company_name"])

    if verbose:
        print("Salary process ki ja rahi hai (Yearly USD)...")

    if "normalized_salary" in jobs.columns:
        annual_salary = pd.to_numeric(jobs["normalized_salary"], errors="coerce")
        if "currency" in jobs.columns:
            usd = jobs["currency"].astype("string").str.upper().eq("USD")
            jobs["salary"] = annual_salary.where(usd & (annual_salary > 0))
        else:
            jobs["salary"] = annual_salary.where(annual_salary > 0)
    else:
        jobs["salary"] = np.nan

    if verbose:
        print("Job Level map kiya ja raha hai...")

    if "formatted_experience_level" in jobs.columns:
        jobs["job_level"] = jobs["formatted_experience_level"].apply(
            lambda value: pd.NA if pd.isna(value) else str(value).strip()
        )
    else:
        jobs["job_level"] = pd.NA

    if "description" not in jobs.columns:
        jobs["description"] = "No description available"

    cols_to_keep = ["job_title", "company", "salary", "description", "job_level"]

    for col in cols_to_keep:
        if col not in jobs.columns:
            if verbose:
                print(f"Warning: {col} column dataset mein nahi mila!")
            jobs[col] = pd.NA

    final_df = jobs[cols_to_keep].copy()

    # Sirf woh records hatao jinka job title missing hai.
    final_df.dropna(subset=["job_title"], inplace=True)

    # Missing company aur salary ko preserve karo (values invent na karo).
    final_df["company"] = final_df["company"].fillna("Unknown")

    output_path = str(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    final_df.to_csv(output_path, index=False)

    if verbose:
        print(f"\nSuccess! Dataset prepare ho gaya: '{output_path}'")
        print(f"Total Rows: {len(final_df)}")

    return output_path


if __name__ == "__main__":
    prepare_dataset()
