"""
Lending Club loan dataset download utilities.

Source: https://www.kaggle.com/datasets/wordsforthewise/lending-club
License: CC BY-SA 4.0

To download:
  1. Install Kaggle CLI: pip install kaggle
  2. Place ~/.kaggle/kaggle.json (from kaggle.com/account)
  3. Run: python -m src.data.download
"""

from pathlib import Path

RAW_DIR = Path(__file__).parents[2] / "data" / "raw"
KAGGLE_DATASET = "wordsforthewise/lending-club"
TARGET_FILE = "accepted_2007_to_2018Q4.csv.gz"


def download_lending_club() -> Path:
    """Download Lending Club data via Kaggle API."""
    try:
        import kaggle  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "kaggle package not installed. Run: pip install kaggle\n"
            "Then place your API token at ~/.kaggle/kaggle.json"
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / TARGET_FILE
    if target.exists():
        print(f"Already downloaded: {target}")
        return target

    import kaggle
    print(f"Downloading {KAGGLE_DATASET} ...")
    kaggle.api.dataset_download_file(
        KAGGLE_DATASET,
        file_name=TARGET_FILE,
        path=RAW_DIR,
    )
    print(f"Saved to {target}")
    return target


if __name__ == "__main__":
    download_lending_club()
