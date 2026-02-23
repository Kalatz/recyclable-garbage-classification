import os
import json
import re
from pathlib import Path
import argparse

def parse_args():
    """Parse CLI arguments for image folder and COCO input/output files."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--color-img-dir",
        default=str(repo_root / "dataset" / "color_img"),
    )
    parser.add_argument(
        "--coco-json",
        default=str(repo_root / "DatasetPipeline" / "Coco_annotations" / "combined_coco_final.json"),
    )
    parser.add_argument(
        "--output-json",
        default=str(repo_root / "dataset" / "annotations_updated.json"),
    )
    return parser.parse_args()

def normalize_filename(filename):
    """
    Remove Hxx from filename for comparison.
    Example: "1ic_M01H03T1L1C0D0.png" → "1ic_M01T1L1C0D0.png"
    """
    return re.sub(r'(H\d\d)', '', filename)

def main():
    """Update COCO image filenames to match files currently present on disk."""
    args = parse_args()

    # Load COCO JSON
    with open(args.coco_json, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)

    # Build a dictionary of files in the folder by ID
    files_by_id = {}
    for fname in os.listdir(args.color_img_dir):
        if not os.path.isfile(os.path.join(args.color_img_dir, fname)):
            continue

        # Extract numeric ID from start of filename
        id_part = ""
        for char in fname:
            if char.isdigit():
                id_part += char
            else:
                break
        if id_part:
            files_by_id[int(id_part)] = fname

    # Go through JSON images
    for image in coco_data.get("images", []):
        img_id = image["id"]
        json_fname = image["file_name"]

        if img_id not in files_by_id:
            print(f"WARNING: No file found for ID {img_id} in folder. JSON filename: {json_fname}")
            continue

        actual_fname = files_by_id[img_id]

        # Compare normalized filenames (ignore Hxx)
        if json_fname != normalize_filename(actual_fname):
            print(f"Mismatch for ID {img_id}:")
            print(f"  JSON:  {json_fname}")
            print(f"  File:  {actual_fname}")

        # Update JSON filename to actual file
        image["file_name"] = actual_fname

    # Save updated JSON
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=2)

    print("\nDone! COCO JSON has been updated with current filenames.")

if __name__ == "__main__":
    main()
