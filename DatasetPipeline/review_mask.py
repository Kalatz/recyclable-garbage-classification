import cv2
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# Paths
coco_path = r"coco_annotations.json"
rgb_dir = r"Dataset_copy\\color_img"
progress_goodbad_file = "progress_goodbad_final.json"
recheck_file = r""  # leave empty if not rechecking

# Globals
coco = None
images = None
annotations = None
progress = None
reviewed_ids = None
fig = None
ax = None
state = None


def main():
    """Initialize COCO mask review session and open the Good/Bad UI."""
    global coco, images, annotations, progress, reviewed_ids, fig, ax, state

    # Optional recheck file
    recheck_bad_ids = set()

    # Load COCO dataset
    with open(coco_path, "r") as f:
        coco = json.load(f)
    images = coco["images"]
    annotations = {ann["image_id"]: ann for ann in coco["annotations"]}

    # Load or create progress
    if os.path.exists(progress_goodbad_file):
        with open(progress_goodbad_file, "r") as f:
            progress = json.load(f)
        print(f"Resuming from {progress_goodbad_file}")
    else:
        progress = {"good": [], "bad": [], "last_index": 0}

    # Optional recheck
    if recheck_file and os.path.exists(recheck_file):
        with open(recheck_file, "r") as f:
            recheck_data = json.load(f)
        recheck_bad_ids = set(recheck_data.get("bad", []))
        print(f"Rechecking {len(recheck_bad_ids)} bad images from {recheck_file}")

        images[:] = [img for img in images if img["id"] in recheck_bad_ids]
        progress["last_index"] = 0
        progress["good"], progress["bad"] = [], []
        print(f"Now reviewing {len(images)} bad images only.")
    else:
        if recheck_file:
            print(f"Recheck file not found: {recheck_file}. Reviewing all images.")
        else:
            print("No recheck file provided. Reviewing all images.")

    reviewed_ids = set(progress["good"]) | set(progress["bad"])

    # Setup figure and buttons
    fig, ax = plt.subplots(figsize=(16, 9))
    mng = plt.get_current_fig_manager()
    try:
        mng.full_screen_toggle()
    except:
        pass
    ax.axis("off")

    # Buttons
    ax_good = plt.axes([0.3, 0.01, 0.1, 0.05])      # New back button
    ax_bad = plt.axes([0.45, 0.01, 0.1, 0.05])
    ax_quit = plt.axes([0.6, 0.01, 0.1, 0.05])
    ax_back = plt.axes([0.75, 0.01, 0.1, 0.05])

    btn_good = Button(ax_good, "Good", color="lightgreen")
    btn_bad = Button(ax_bad, "Bad", color="lightcoral")
    btn_quit = Button(ax_quit, "Quit", color="lightgray")
    btn_back = Button(ax_back, "Back", color="lightblue")

    state = {"idx": progress["last_index"], "done": False}

    btn_back.on_clicked(on_back)
    btn_good.on_clicked(on_good)
    btn_bad.on_clicked(on_bad)
    btn_quit.on_clicked(on_quit)

    show_image(state["idx"])
    plt.show()


def save_progress():
    """Write current review progress (good/bad IDs and index) to disk."""
    with open(progress_goodbad_file, "w") as f:
        json.dump(progress, f, indent=2)


def show_image(idx):
    """Display one image with optional segmentation overlay for manual review."""
    global fig, ax
    ax.clear()

    img_info = images[idx]
    img_id = img_info["id"]
    file_name = img_info["file_name"]
    img_path = os.path.join(rgb_dir, file_name)
    img = cv2.imread(img_path)
    if img is None:
        ax.set_title(f"Missing {file_name}")
        fig.canvas.draw_idle()
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    height, width = img.shape[:2]
    ann = annotations.get(img_id, None)
    mask = np.zeros((height, width), np.uint8)

    if ann:
        # Get segmentation and bounding box
        if ann.get("segmentation"):
            seg = np.array(ann["segmentation"][0]).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [seg], 255)

        if "bbox" in ann:
            x, y, w, h = ann["bbox"]
            x, y, w, h = int(x), int(y), int(w), int(h)

            # Add 10-pixel margin
            margin = 10
            x1 = max(x - margin, 0)
            y1 = max(y - margin, 0)
            x2 = min(x + w + margin, width)
            y2 = min(y + h + margin, height)

            # Crop with padding if needed
            crop = img_rgb[y1:y2, x1:x2]
            mask_crop = mask[y1:y2, x1:x2]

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
                mask_crop = cv2.copyMakeBorder(
                    mask_crop,
                    top=top_pad,
                    bottom=bottom_pad,
                    left=left_pad,
                    right=right_pad,
                    borderType=cv2.BORDER_CONSTANT,
                    value=0,
                )

            img_rgb = crop
            mask = mask_crop

    # Overlay mask
    overlay = img_rgb.copy()
    overlay[mask == 255] = [255, 0, 0]
    display = (0.7 * img_rgb + 0.3 * overlay).astype(np.uint8)

    ax.imshow(display)
    ax.set_title(f"Image {idx+1}/{len(images)} | ID {img_id}")
    ax.axis("off")
    fig.canvas.draw_idle()


# Button Callbacks

def on_good(event):
    """Mark current sample as good and move forward."""
    update_label("good")


def on_bad(event):
    """Mark current sample as bad and move forward."""
    update_label("bad")


def on_back(event):
    """Go back to the previous image."""
    if state["idx"] > 0:
        state["idx"] -= 1
        img_info = images[state["idx"]]
        img_id = img_info["id"]

        # Remove if it was previously labeled
        if img_id in progress["good"]:
            progress["good"].remove(img_id)
        if img_id in progress["bad"]:
            progress["bad"].remove(img_id)

        progress["last_index"] = state["idx"]
        save_progress()
        show_image(state["idx"])
    else:
        print("Already at the first image.")


def on_quit(event):
    """Persist current state and close the review window."""
    save_progress()
    print(f"Progress saved. Exiting at index {state['idx']}.")
    plt.close(fig)


def update_label(label):
    """Helper for good/bad buttons."""
    img_info = images[state["idx"]]
    img_id = img_info["id"]

    # Remove old label if exists
    if img_id in progress["good"]:
        progress["good"].remove(img_id)
    if img_id in progress["bad"]:
        progress["bad"].remove(img_id)

    # Add to new label
    progress[label].append(img_id)
    progress["last_index"] = state["idx"] + 1
    save_progress()
    next_image()


def next_image():
    """Advance to the next item and finish when all images are reviewed."""
    state["idx"] += 1
    if state["idx"] >= len(images):
        print("Review complete!")
        save_progress()
        plt.close(fig)
    else:
        show_image(state["idx"])


if __name__ == "__main__":
    main()
