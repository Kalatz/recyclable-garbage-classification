import cv2
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# ---------- PATHS ----------
rgb_dir = r"Dataset_copy\color_img"
coco_path = r"Dataset_copy\coco_annotations.json"
csv_path = r"Dataset_copy\dataset.csv"
progress_file = r"Validators\validation_progress.json" 

# ---------- GLOBAL STATE ----------
images = None
annotations = {}
csv_data = {}
fig = None
ax_img = None
ax_info = None
state = {"idx": 0, "show_seg": True}


def load_progress():
    """Load last viewed ID and convert to index."""
    if not os.path.exists(progress_file):
        return 0

    try:
        with open(progress_file, "r") as f:
            data = json.load(f)
        last_id = data.get("last_id")
    except Exception:
        return 0

    if last_id is None:
        return 0

    for i, img in enumerate(images):
        if img["id"] == last_id:
            return i

    return 0


def save_progress(img_id):
    """Save current image ID (does NOT touch dataset)."""
    with open(progress_file, "w") as f:
        json.dump({"last_id": img_id}, f, indent=2)


def main():
    """Load dataset assets and start the interactive image/metadata viewer."""
    global images, annotations, csv_data, fig, ax_img, ax_info, state

    # --- Load COCO ---
    with open(coco_path, "r") as f:
        coco = json.load(f)

    # ✅ enforce ID order
    images = sorted(coco["images"], key=lambda x: x["id"])

    for ann in coco["annotations"]:
        annotations.setdefault(ann["image_id"], []).append(ann)

    # --- Load CSV ---
    df = pd.read_csv(csv_path)
    csv_data = df.set_index("ID").to_dict(orient="index")

    # --- Restore progress ---
    state["idx"] = load_progress()

    # --- Figure setup ---
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1])
    ax_img = fig.add_subplot(gs[0])
    ax_info = fig.add_subplot(gs[1])

    fig.canvas.mpl_connect("key_press_event", on_key)

    ax_img.axis("off")
    ax_info.axis("off")

    show_image()
    plt.show()


def show_image():
    """Render current image, overlay segmentation, and show CSV attributes."""
    ax_img.clear()
    ax_info.clear()

    if state["idx"] >= len(images):
        plt.close(fig)
        return

    img_info = images[state["idx"]]
    img_id = img_info["id"]

    # ⬅ save progress on every display
    save_progress(img_id)

    img_path = os.path.join(rgb_dir, img_info["file_name"])
    img = cv2.imread(img_path)

    if img is None:
        ax_img.set_title(f"Missing {img_info['file_name']}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    height, width = img.shape[:2]

    anns = annotations.get(img_id, [])

    # ---------- ZOOM (unchanged logic) ----------
    x1, y1 = 0, 0  # Default offsets for segmentation adjustment
    if anns and "bbox" in anns[0]:
        x, y, w, h = map(int, anns[0]["bbox"])
        margin = 10

        x1 = max(x - margin, 0)
        y1 = max(y - margin, 0)
        x2 = min(x + w + margin, width)
        y2 = min(y + h + margin, height)

        crop = img_rgb[y1:y2, x1:x2]

        top_pad = max(0, -(y - margin))
        left_pad = max(0, -(x - margin))
        bottom_pad = max(0, (y + h + margin) - height)
        right_pad = max(0, (x + w + margin) - width)

        if any([top_pad, bottom_pad, left_pad, right_pad]):
            crop = cv2.copyMakeBorder(
                crop,
                top=top_pad,
                bottom=bottom_pad,
                left=left_pad,
                right=right_pad,
                borderType=cv2.BORDER_CONSTANT,
                value=[0, 0, 0],
            )

        img_rgb = crop

    ax_img.imshow(img_rgb)
    ax_img.axis("off")

    # ---------- SEGMENTATION ----------
    if state["show_seg"]:
        for ann in anns:
            for seg in ann.get("segmentation", []):
                pts = [
                    (seg[i] - x1 + left_pad, seg[i + 1] - y1 + top_pad)
                    for i in range(0, len(seg), 2)
                ]
                ax_img.add_patch(
                    Polygon(pts, closed=True, fill=False,
                            edgecolor="lime", linewidth=2)
                )

    ax_img.set_title(
        f"{img_info['file_name']} | "
        f"ID {img_id} | "
        f"Segmentation: {'ON' if state['show_seg'] else 'OFF'}"
    )

    # ---------- INFO PANEL (BOTTOM RIGHT) ----------
    ax_info.axis("off")

    if img_id in csv_data:
        info = csv_data[img_id]
        text = "ID: {}\n{}".format(
            img_id,
            "\n".join([f"{k}: {v}" for k, v in info.items()])
        )
    else:
        text = f"ID: {img_id}\nNO MATCHING CSV ENTRY"

    ax_info.text(
        0.98, 0.02,
        text,
        verticalalignment="bottom",
        horizontalalignment="right",
        fontsize=12,
        family="monospace"
    )

    fig.canvas.draw_idle()


def on_key(event):
    """Handle keyboard controls for navigation, overlay toggle, and exit."""
    if event.key == " ":
        state["show_seg"] = not state["show_seg"]
        show_image()

    elif event.key == "right":
        state["idx"] += 1
        show_image()

    elif event.key == "left":
        state["idx"] = max(0, state["idx"] - 1)
        show_image()

    elif event.key == "escape":
        save_progress(images[state["idx"]]["id"])
        plt.close(fig)


if __name__ == "__main__":
    main()
