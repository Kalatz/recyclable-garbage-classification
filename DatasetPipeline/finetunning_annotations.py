import json

# Load the two annotation files
with open("combined_coco_final.json", "r") as f:
    combined = json.load(f)

with open("manual_annotations_final2.json", "r") as f:
    manual = json.load(f)

# Build a dictionary of manual annotations by image_id
manual_by_image = {}
for ann in manual.get("annotations", []):
    manual_by_image.setdefault(ann["image_id"], []).append(ann)

# Build a new list of annotations for the combined file
updated_annotations = []
combined_ids = set()

for ann in combined.get("annotations", []):
    image_id = ann["image_id"]
    if image_id in manual_by_image:
        # Replace all annotations for this image_id with the manual ones (once)
        if image_id not in combined_ids:
            updated_annotations.extend(manual_by_image[image_id])
            combined_ids.add(image_id)
    else:
        # Keep original annotation if not in manual set
        updated_annotations.append(ann)

# Add any manual annotations whose image_id wasn’t in combined
for image_id, anns in manual_by_image.items():
    if image_id not in combined_ids:
        updated_annotations.extend(anns)

# Replace the combined annotations
combined["annotations"] = updated_annotations

# Save the updated file
with open("coco_annotations.json", "w") as f:
    json.dump(combined, f, indent=2)

print("Annotations replaced successfully and saved as combined_coco_updated.json")
