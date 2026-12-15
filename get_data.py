"""Download the public TensorFlow mirror of the ULB dataset, no sign-in needed."""
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
TARGET = Path("data/creditcard.csv")

if __name__ == "__main__":
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.is_file():
        print(f"Already present: {TARGET}")
        raise SystemExit(0)
    temporary = TARGET.with_suffix(".csv.part")
    try:
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as f:
            copyfileobj(response, f)
        with temporary.open("rt", encoding="utf-8-sig") as f:
            header = f.readline().strip().replace('"', "").split(",")
            if header[:2] != ["Time", "V1"] or header[-2:] != ["Amount", "Class"]:
                raise ValueError("Downloaded file has an unexpected CSV header")
        temporary.replace(TARGET)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved: {TARGET}")
