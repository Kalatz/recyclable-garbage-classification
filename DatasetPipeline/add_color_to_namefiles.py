import os
import pandas as pd
import re
from pathlib import Path
import argparse

# Define the color → H-code mapping
COLOR_MAPPING = {
    "Clear": "H00",
    "Opaque": "H01",
    "White": "H02",
    "Gray": "H03",
    "Black": "H04",
    "Red": "H10",
    "Pink": "H11",
    "Purple": "H12",
    "Green": "H20",
    "Light Green": "H21",
    "Blue": "H30",
    "Light Blue": "H31",
    "Yellow": "H40",
    "Brown": "H41",
    "Orange": "H42",
    "Other": "H99",
}

def parse_args():
    """Parse CLI arguments for source CSV and modality directories."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv-file",
        default=str(repo_root / "dataset" / "dataset_with_colors.csv"),
    )
    parser.add_argument(
        "--target-dirs",
        nargs="*",
        default=[
            str(repo_root / "dataset" / "color_img"),
            str(repo_root / "dataset" / "color_video"),
            str(repo_root / "dataset" / "depth_img"),
            str(repo_root / "dataset" / "depth_video"),
            str(repo_root / "dataset" / "audio"),
        ],
    )
    return parser.parse_args()

def insert_hue_after_material(filename, hue_code):
    """
    Inserts Hxx after the Mxx part, ensuring only one Hxx.
    Removes any existing Hxx sequence immediately after Mxx.
    """
    if "_M" not in filename or hue_code is None:
        return filename

    pre, post = filename.split("_M", 1)
    material_code = post[:2]
    rest = post[2:]

    # Remove any sequence of Hxx right after Mxx
    rest = re.sub(r'^(H\d\d)+', '', rest)

    return f"{pre}_M{material_code}{hue_code}{rest}"

def main(target_dir, csv_file):
    """Insert hue codes in filenames in a target directory using CSV labels."""
    df = pd.read_csv(csv_file)

    if "ID" not in df.columns or "Hue" not in df.columns:
        print("CSV must contain columns: ID and Hue")
        return

    # Build dictionary: ID → hue code
    hue_dict = {}
    for _, row in df.iterrows():
        color_name = str(row["Hue"]).strip()
        hue_code = COLOR_MAPPING.get(color_name, None)
        hue_dict[str(row["ID"])] = hue_code

    # Process all files
    for fname in os.listdir(target_dir):
        old_path = os.path.join(target_dir, fname)

        if not os.path.isfile(old_path):
            continue

        # Extract the ID at the beginning of each filename
        id_part = ""
        for char in fname:
            if char.isdigit():
                id_part += char
            else:
                break

        if id_part == "":
            print(f"Skipping (no ID): {fname}")
            continue

        hue_code = hue_dict.get(id_part, None)

        # Build new name
        new_name = insert_hue_after_material(fname, hue_code)

        if fname == new_name:
            print(f"No change needed: {fname}")
            continue

        new_path = os.path.join(target_dir, new_name)

        # Rename
        print(f"Renaming:\n  {fname} → {new_name}")
        os.rename(old_path, new_path)

    print("\nDone! All applicable files have been updated.")

if __name__ == "__main__":
    args = parse_args()
    for dir_path in args.target_dirs:
        main(dir_path, args.csv_file)
