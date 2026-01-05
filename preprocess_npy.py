"""import os
import shutil
import random
import pandas as pd

# ================= CONFIG =================
FILTERED_CSV = "D:\\EL_sem5\\scam\\preprocessed.csv"
NPY_SRC_DIR = "D:\\EL_sem5\\outpu_final"              # folder containing all .npy files
NPY_DST_DIR = "D:\\EL_sem5\\scam\\final_npy"        # output folder
OUTPUT_CSV = "D:\\EL_sem5\\scam\\final.csv"

NUM_VIDEOS = 972
RANDOM_SEED = 42
# =========================================

# Create output directory
os.makedirs(NPY_DST_DIR, exist_ok=True)

# Load filtered CSV safely
df = pd.read_csv(FILTERED_CSV, dtype={"text": str})
df["text"] = df["text"].fillna("")

assert "uid" in df.columns, "CSV must contain uid column"

# Extract video_id safely (handles - and --)
df["video_id"] = df["uid"].apply(lambda x: x.rsplit("-", 1)[0])

# Get unique video IDs
video_ids = df["video_id"].unique().tolist()
print(f"Total unique videos available: {len(video_ids)}")

if len(video_ids) < NUM_VIDEOS:
    raise ValueError("Not enough unique videos to select 972")

# Shuffle video IDs reproducibly
random.seed(RANDOM_SEED)
random.shuffle(video_ids)

# Select exactly 972 videos
selected_video_ids = set(video_ids[:NUM_VIDEOS])

# Keep only rows belonging to selected videos
train_df = df[df["video_id"].isin(selected_video_ids)].copy()

print(f"Selected videos: {len(selected_video_ids)}")
print(f"Total UID segments selected: {len(train_df)}")

# Copy corresponding .npy files
missing_files = []
copied_files = 0

for uid in train_df["uid"]:
    npy_file = f"{uid}.npy"
    src_path = os.path.join(NPY_SRC_DIR, npy_file)
    dst_path = os.path.join(NPY_DST_DIR, npy_file)

    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)
        copied_files += 1
    else:
        missing_files.append(npy_file)

# Save aligned training CSV
train_df[["uid", "text"]].to_csv(OUTPUT_CSV, index=False)

# ================= REPORT =================
print("\n========== COPY SUMMARY ==========")
print(f"Videos selected        : {len(selected_video_ids)}")
print(f"UID segments selected  : {len(train_df)}")
print(f".npy files copied      : {copied_files}")
print(f"Missing .npy files     : {len(missing_files)}")
print(f"Training CSV saved as  : {OUTPUT_CSV}")
print(f"NPY output directory   : {NPY_DST_DIR}")

if missing_files:
    print("\n⚠️ Example missing files:")
    print(missing_files[:10])
else:
    print("\nAll required .npy files copied successfully ✅")"""


import os
import shutil
import random
import pandas as pd

# ================= CONFIG =================
FILTERED_CSV = "D:\\EL_sem5\\scam\\preprocessed.csv"
NPY_SRC_DIR = "D:\\EL_sem5\\outpu_final"              # folder containing all .npy files
NPY_DST_DIR = "D:\\EL_sem5\\scam\\final_cleaned_npy"        # output folder
OUTPUT_CSV = "D:\\EL_sem5\\scam\\final_cleaned.csv"

NUM_VIDEOS = 972
RANDOM_SEED = 42
# =========================================

os.makedirs(NPY_DST_DIR, exist_ok=True)

# Load filtered CSV
df = pd.read_csv(FILTERED_CSV, dtype={"text": str})
df["text"] = df["text"].fillna("")

# Extract video_id safely
df["video_id"] = df["uid"].apply(lambda x: x.rsplit("-", 1)[0])

# Check existence of .npy files per UID
df["npy_exists"] = df["uid"].apply(
    lambda uid: os.path.exists(os.path.join(NPY_SRC_DIR, f"{uid}.npy"))
)

# Keep only UIDs with existing .npy
df_existing = df[df["npy_exists"]]

# Identify videos with FULL coverage
video_group = df.groupby("video_id")
complete_video_ids = [
    vid for vid, group in video_group
    if group["uid"].apply(
        lambda uid: os.path.exists(os.path.join(NPY_SRC_DIR, f"{uid}.npy"))
    ).all()
]

print(f"Videos with complete .npy coverage: {len(complete_video_ids)}")

if len(complete_video_ids) < NUM_VIDEOS:
    raise ValueError("Not enough fully valid videos to select 972")

# Shuffle and select 972 videos
random.seed(RANDOM_SEED)
random.shuffle(complete_video_ids)
selected_video_ids = set(complete_video_ids[:NUM_VIDEOS])

# Final training dataframe
final_df = df_existing[df_existing["video_id"].isin(selected_video_ids)].copy()

# Copy .npy files
copied = 0
for uid in final_df["uid"]:
    src = os.path.join(NPY_SRC_DIR, f"{uid}.npy")
    dst = os.path.join(NPY_DST_DIR, f"{uid}.npy")
    shutil.copy(src, dst)
    copied += 1

# Save final CSV
final_df[["uid", "text"]].to_csv(OUTPUT_CSV, index=False)

# ================= REPORT =================
print("\n========== FINAL DATASET SUMMARY ==========")
print(f"Videos selected (clean) : {len(selected_video_ids)}")
print(f"UID segments retained   : {len(final_df)}")
print(f".npy files copied       : {copied}")
print(f"Final CSV               : {OUTPUT_CSV}")
print(f"Final NPY folder        : {NPY_DST_DIR}")

