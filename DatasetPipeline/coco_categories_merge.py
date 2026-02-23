import json
import csv

# File paths
COCO_JSON_PATH = "coco_annotations.json"
COLOR_JSON_PATH = "color_labels.json"
CSV_PATH = "Dataset_copy\dataset.csv"
OUTPUT_PATH = "coco_annotations_final.json"

def merge_coco_structured(coco_json_path, color_json_path, csv_path, output_path):
    # Load COCO base
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Load color data
    with open(color_json_path, "r", encoding="utf-8") as f:
        color_data = json.load(f)
    color_map = {entry["image_id"]: entry["color"] for entry in color_data["color_labels"]}

    # Load CSV data
    csv_data = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                csv_data[int(row["ID"])] = row
            except ValueError:
                continue

    # Prepare new structure
    new_images = []
    new_annotations = []
    new_categories = []

    for img in coco["images"]:
        image_id = img["id"]

        # Image section
        new_images.append({
            "id": image_id,
            "file_name": img["file_name"],
            "height": img["height"],
            "width": img["width"]
        })

        # Categories section
        csv_entry = csv_data.get(image_id)
        category_entry = {
            "id": image_id,  # match image id
            "image_id": image_id
        }
        if csv_entry:
            category_entry.update({
                "item": csv_entry.get("Item"),
                "material": csv_entry.get("Material"),
                "color": color_map.get(image_id),
                "top_cap": csv_entry.get("Top/Cap"),
                "label_attached": csv_entry.get("Label"),
                "contaminates": csv_entry.get("Contaminates"),
                "deformation": csv_entry.get("Deformation")
            })
        new_categories.append(category_entry)

    # Annotations section
    for ann in coco["annotations"]:
        new_annotations.append({
            "id": ann["image_id"],  # same as image id
            "image_id": ann["image_id"],
            "segmentation": ann.get("segmentation"),
            "bbox": ann.get("bbox"),
            "area": ann.get("area"),
            "iscrowd": ann.get("iscrowd", 0)
        })

    # Final structure
    merged = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": new_categories
    }

    # Save to output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"Merged structured COCO saved to: {output_path}")


# Run merge
merge_coco_structured(COCO_JSON_PATH, COLOR_JSON_PATH, CSV_PATH, OUTPUT_PATH)
