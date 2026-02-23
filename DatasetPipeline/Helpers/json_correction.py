import csv
import json
import os
from collections import Counter
from pathlib import Path
import argparse

def parse_args():
    """Parse dataset CSV and JSONL paths used for item-count synchronization."""
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-file", default=str(repo_root / "dataset" / "dataset.csv"))
    parser.add_argument("--jsonl-file", default=str(repo_root / "dataset" / "item_counts.jsonl"))
    return parser.parse_args()


args = parse_args()
csv_file = args.csv_file
jsonl_file = args.jsonl_file

# Read CSV and count items
csv_counts = Counter()

with open(csv_file, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        item = row["Item"].strip()
        csv_counts[item] += 1

# Convert to dict for easier comparison
new_data = {
    item: count
    for item, count in csv_counts.items()
}

# Load existing JSONL (if it exists)
old_data = {}

if os.path.exists(jsonl_file):
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            old_data[record["item_name"]] = record["number_of_samples"]

# Find differences
added = {}
removed = {}
changed = {}

for item, count in new_data.items():
    if item not in old_data:
        added[item] = count
    elif old_data[item] != count:
        changed[item] = (old_data[item], count)

for item, count in old_data.items():
    if item not in new_data:
        removed[item] = count

# Notify user
if not (added or removed or changed):
    print("No differences found. JSONL file is already up to date.")
    exit(0)

print("\nDifferences detected:\n")

if added:
    print("Added items:")
    for item, count in added.items():
        print(f"  + {item}: {count}")

if removed:
    print("\nRemoved items:")
    for item, count in removed.items():
        print(f"  - {item}: {count}")

if changed:
    print("\nChanged items:")
    for item, (old, new) in changed.items():
        print(f"  * {item}: {old} → {new}")

# Ask for confirmation
choice = input("\nUpdate JSONL file with these changes? (y/n): ").strip().lower()

if choice != "y":
    print("Aborted. JSONL file was NOT modified.")
    exit(0)

# Write updated JSONL
with open(jsonl_file, "w", encoding="utf-8") as f:
    for item in sorted(new_data):
        record = {
            "item_name": item,
            "number_of_samples": new_data[item]
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("JSONL file successfully updated.")
