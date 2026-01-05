import pandas as pd
import re

INPUT_CSV = "D:\\EL_sem5\\iSign_v1.1.csv"
OUTPUT_CSV = "D:\\EL_sem5\\scam\\preprocessed.csv"

df = pd.read_csv(INPUT_CSV, dtype={"text": str})
df["text"] = df["text"].fillna("")

def clean_text(text):
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text

df["clean_text"] = df["text"].apply(clean_text)

# Metadata patterns (ONLY these are removed)
META_PATTERNS = [
    r"page\s*number",
    r"^page\s*\d+",
    r"^lesson\s*\d+",
    r"^unit\s*\d+",
    r"synopsis",
    r"new words",
    r"word fun",
    r"material required",
]

meta_regex = re.compile("|".join(META_PATTERNS))

# Remove metadata rows
df = df[~df["clean_text"].str.contains(meta_regex, regex=True)]

# Remove rows that are only numbers or symbols
df = df[~df["clean_text"].str.fullmatch(r"[\d\s]+")]

# Extract video_id SAFELY (handles - and --)
df["video_id"] = df["uid"].apply(lambda x: x.rsplit("-", 1)[0])

df[["uid", "text"]].to_csv(OUTPUT_CSV, index=False)

print("Filtering complete.")
print("Remaining rows:", len(df))
