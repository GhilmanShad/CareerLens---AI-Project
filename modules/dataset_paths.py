"""Local dataset path resolution for CareerLens.

The project's default local dataset lives in ``dataset/`` using the Kaggle
LinkedIn postings layout (``dataset/postings.csv`` plus the ``companies``,
``jobs`` and ``mappings`` sub-folders). The older ``archive/`` layout remains
supported as a fallback so existing installs keep working.

Live API data is intentionally not handled here; it stays in ``data/live_jobs.db``.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
ARCHIVE_DIR = PROJECT_ROOT / "archive"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATASET = DATA_DIR / "job_postings.csv"


def _first_existing(candidates):
    for path in candidates:
        if path.is_file():
            return path
    return None


def raw_postings_path():
    """Return the raw postings file, preferring ``dataset/`` over ``archive/``."""
    return _first_existing(
        [
            DATASET_DIR / "postings.csv",
            DATASET_DIR / "postings.xlsx",
            ARCHIVE_DIR / "postings.csv",
            ARCHIVE_DIR / "postings.xlsx",
        ]
    )


def companies_path():
    """Return the companies lookup CSV that belongs to the raw postings file."""
    return _first_existing(
        [
            DATASET_DIR / "companies" / "companies.csv",
            ARCHIVE_DIR / "companies" / "companies.csv",
        ]
    )


def is_stale(output=PROCESSED_DATASET):
    """True when the processed CSV is missing or older than its raw source."""
    output = Path(output)
    if not output.is_file():
        return True
    raw = raw_postings_path()
    if raw is None:
        return False
    newest_source = raw.stat().st_mtime
    companies = companies_path()
    if companies is not None:
        newest_source = max(newest_source, companies.stat().st_mtime)
    return newest_source > output.stat().st_mtime
