import csv
from pathlib import Path
from datetime import datetime

RESULT_DIR = Path(r"D:\LostLink\test_images\results")
THRESHOLD = 0.605705
FEATURE = "global_similarity"

pair_files = sorted(
    RESULT_DIR.glob("real_image_pairs_*.csv"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)

if not pair_files:
    raise FileNotFoundError("Pair CSV was not found.")

source = pair_files[0]

with source.open("r", newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))

false_positives = []
false_negatives = []

for row in rows:
    score = float(row[FEATURE])
    label = row["pair_type"]

    if label == "Negative" and score >= THRESHOLD:
        false_positives.append(row)
    elif label == "Positive" and score < THRESHOLD:
        false_negatives.append(row)

false_positives.sort(key=lambda row: float(row[FEATURE]), reverse=True)
false_negatives.sort(key=lambda row: float(row[FEATURE]))

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
fp_path = RESULT_DIR / f"global_false_positives_{timestamp}.csv"
fn_path = RESULT_DIR / f"global_false_negatives_{timestamp}.csv"

for path, data in [
    (fp_path, false_positives),
    (fn_path, false_negatives),
]:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(data)

print("=== GLOBAL SIMILARITY ERROR REVIEW ===")
print(f"Source CSV: {source}")
print(f"Threshold: {THRESHOLD}")
print(f"False Positives: {len(false_positives)}")
print(f"False Negatives: {len(false_negatives)}")

print("\n=== FALSE POSITIVES ===")
for row in false_positives:
    print(
        f"Lost: {row['lost_file']} | "
        f"Found: {row['found_file']} | "
        f"Score: {float(row[FEATURE]):.6f}"
    )

print("\n=== FALSE NEGATIVES ===")
for row in false_negatives:
    print(
        f"Lost: {row['lost_file']} | "
        f"Found: {row['found_file']} | "
        f"Score: {float(row[FEATURE]):.6f}"
    )

print("\nGenerated files:")
print(fp_path)
print(fn_path)
