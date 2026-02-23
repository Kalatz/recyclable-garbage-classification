import csv
import json
from pathlib import Path
import argparse

def parse_args():
    """Parse CLI arguments for COCO/CSV input and output file paths."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--coco-json",
        default=str(repo_root / "DatasetPipeline" / "Coco_annotations" / "combined_coco_final.json"),
    )
    parser.add_argument(
        "--csv-input",
        default=str(repo_root / "dataset" / "dataset.csv"),
    )
    parser.add_argument(
        "--csv-output",
        default=str(repo_root / "dataset" / "dataset_with_colors.csv"),
    )
    return parser.parse_args()


def main():
    """Merge color labels from COCO categories into the dataset CSV."""
    args = parse_args()

    with open(args.coco_json, 'r', encoding='utf-8') as coco_file:
        coco_data = json.load(coco_file)

    color_categories = {}
    for category in coco_data['categories']:
        image_id = category['image_id']
        color = category['color']
        color_categories[image_id] = color

    with open(args.csv_input, 'r', encoding='utf-8') as csv_file:
        csv_reader = csv.DictReader(csv_file)
        rows = list(csv_reader)
        fieldnames = csv_reader.fieldnames

        if 'Material' in fieldnames:
            material_index = fieldnames.index('Material')
            fieldnames = fieldnames[:material_index + 1] + ['Color'] + fieldnames[material_index + 1:]
        else:
            fieldnames.append('Color')

        for row in rows:
            item_id = int(row['ID'])
            row['Color'] = color_categories.get(item_id, 'Unknown')

    with open(args.csv_output, 'w', newline='', encoding='utf-8') as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    category_counts = {}
    for field in fieldnames:
        if field not in ['ID', 'Item']:
            unique_values = set(row[field] for row in rows)
            category_counts[field] = len(unique_values)

    print("Analytical Overview of All Categories (Excluding 'Item' and 'ID'):")
    for category, count in category_counts.items():
        print(f"{category}: {count} unique options")


if __name__ == "__main__":
    main()