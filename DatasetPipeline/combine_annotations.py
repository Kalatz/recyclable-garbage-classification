import json

# ---- INPUT FILES ----
depth_json_path = r"Coco_annotations\depth_half_grabcut_refined.json"
rgb_json_path = r"Coco_annotations\rgb_half_grabcut_refined.json"
manual_json_path = "manual_progress.json"
depth_review_path = "depth_grabcut_review.json"
rgb_review_path = "rgb_grabcut_review.json"

# ---- OUTPUT ----
output_json_path = "combined_coco.json"

# ---- LOAD ----
with open(depth_json_path, "r") as f:
    depth_data = json.load(f)
with open(rgb_json_path, "r") as f:
    rgb_data = json.load(f)
with open(manual_json_path, "r") as f:
    manual_data = json.load(f)
with open(depth_review_path, "r") as f:
    depth_review = json.load(f)
with open(rgb_review_path, "r") as f:
    rgb_review = json.load(f)

# ---- GOOD IDS ----
depth_good = set(depth_review.get("good", []))
rgb_good = set(rgb_review.get("good", []))

print(f"Depth good IDs: {len(depth_good)} | RGB good IDs: {len(rgb_good)}")

# ---- FILTER ANNOTATIONS ----
depth_anns = [
    ann for ann in depth_data.get("annotations", [])
    if ann["image_id"] in depth_good
]
rgb_anns = [
    ann for ann in rgb_data.get("annotations", [])
    if ann["image_id"] in rgb_good
]
manual_anns = manual_data.get("annotations", [])
    
# ---- COMBINE ANNOTATIONS + SORT + RENUMBER ----
combined_annotations = depth_anns + rgb_anns + manual_anns
combined_annotations.sort(key=lambda x: x["image_id"])
for i, a in enumerate(combined_annotations, 1):
    a["id"] = i
    

# ---- IMAGES ----
# You can use either RGB or Depth "images" list (they are equivalent)
images = rgb_data["images"]

# ---- CATEGORIES ----
# categories = manual_data.get("categories", [{"id": 1, "name": "object"}])

# ---- FINAL COCO STRUCTURE ----
combined_coco = {
    "images": images,
    "annotations": combined_annotations,
    # "categories": categories
}

# ---- SAVE ----
with open(output_json_path, "w") as f:
    json.dump(combined_coco, f, indent=2)

print(f"Combined COCO saved to {output_json_path}")
print(f"   Depth anns: {len(depth_anns)} | RGB anns: {len(rgb_anns)} | Manual anns: {len(manual_anns)}")
print(f"   Total anns: {len(combined_annotations)}")