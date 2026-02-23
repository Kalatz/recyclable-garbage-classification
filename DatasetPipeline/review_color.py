import cv2
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
rgb_dir = str(REPO_ROOT / "dataset" / "color_img")
coco_path = str(BASE_DIR / "Coco_annotations" / "combined_coco_final.json")
color_file = str(BASE_DIR / "Coco_annotations" / "color_labels.json")

# --- Globals ---
images = None
annotations = None
color_labels = None
fig = None
ax = None
state = None


def main():
    """Initialize reviewer state and launch color-labeling UI workflow."""
    global images, annotations, color_labels, fig, ax, state

    # --- Load COCO dataset ---
    with open(coco_path, "r") as f:
        coco = json.load(f)
    images = coco["images"]
    annotations = {ann["image_id"]: ann for ann in coco["annotations"]}

    # Load or initialize color labels
    if os.path.exists(color_file):
        with open(color_file, "r") as f:
            color_labels = json.load(f)
        print(f"Resuming from {color_file}")
    else:
        color_labels = {"color_labels": [], "last_index": 0}

    # Setup figure
    fig, ax = plt.subplots(figsize=(16, 9))
    mng = plt.get_current_fig_manager()
    try:
        mng.full_screen_toggle()
    except:
        pass
    ax.axis("off")

    state = {"idx": color_labels["last_index"], "done": False}
    show_image(state["idx"])
    plt.show()


def save_colors():
    """Persist current color labels and cursor index to disk."""
    with open(color_file, "w") as f:
        json.dump(color_labels, f, indent=2)


def remove_last_label():
    """Remove the label for the previous image when going back."""
    if len(color_labels["color_labels"]) > 0:
        removed = color_labels["color_labels"].pop()
        print(f"Removed previous label for image_id: {removed['image_id']}")
        save_colors()


def remove_label_for_image(img_id):
    """Ensure no duplicate labels exist for an image."""
    color_labels["color_labels"] = [
        l for l in color_labels["color_labels"] if l["image_id"] != img_id
    ]


def show_image(idx):
    """Render one image (zoomed to bbox when available) and request a color label."""
    global fig, ax
    ax.clear()

    if idx >= len(images):
        print("All images reviewed.")
        plt.close(fig)
        return
    if idx < 0:
        state["idx"] = 0
        idx = 0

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

    # --- Zoom to bounding box (no mask) ---
    if ann and "bbox" in ann:
        x, y, w, h = ann["bbox"]
        x, y, w, h = int(x), int(y), int(w), int(h)
        margin = 10

        # Expanded bounding box with +10px margin
        x1 = max(x - margin, 0)
        y1 = max(y - margin, 0)
        x2 = min(x + w + margin, width)
        y2 = min(y + h + margin, height)

        crop = img_rgb[y1:y2, x1:x2]

        # Add black padding if margin exceeds edges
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

    ax.imshow(img_rgb)
    ax.set_title(f"Image {idx+1}/{len(images)} | ID {img_id}")
    ax.axis("off")
    fig.canvas.draw_idle()

    plt.pause(0.5)
    result = open_color_window(img_id)

    if result == "quit":
        print("User quit color labeling.")
        save_colors()
        plt.close(fig)
        return
    elif result == "back":
        remove_last_label()  # Remove previous label
        state["idx"] = max(0, idx - 1)
        save_colors()
        show_image(state["idx"])
        return
    else:
        # Remove duplicate label if it exists
        remove_label_for_image(img_id)
        color_labels["color_labels"].append({"image_id": img_id, "color": result})
        color_labels["last_index"] = idx + 1
        save_colors()
        next_image()


def next_image():
    """Advance to the next image and stop cleanly when labeling is complete."""
    state["idx"] += 1
    if state["idx"] >= len(images):
        print("Color labeling complete!")
        save_colors()
        plt.close(fig)
    else:
        show_image(state["idx"])


def open_color_window(img_id):
    """Popup for color selection, with Back and Quit options."""
    selected = {"choice": None}

    def select_color(color):
        selected["choice"] = color
        window.destroy()

    def go_back():
        selected["choice"] = "back"
        window.destroy()

    def quit_program():
        selected["choice"] = "quit"
        window.destroy()

    window = tk.Tk()
    window.title(f"Select color - Image {img_id}")
    window.geometry("900x320+100+700")
    window.attributes("-topmost", True)

    colors = [
        "Black", "White", "Gray", "Red", "Purple", "Pink", "Green", "Light Green",
        "Blue", "Light Blue", "Yellow", "Brown", "Orange", "Other", "Clear", "Opaque"
    ]

    color_map = {
        "Black": "#000000", "White": "#FFFFFF", "Gray": "#777777", "Red": "#FF0000",
        "Purple": "#9B004E", "Pink": "#FFB6C1", "Green": "#006305", "Light Green": "#00FF00",
        "Blue": "#1C00B9", "Light Blue": "#29CAFF", "Yellow": "#FFEE00",
        "Brown": "#6E2C00", "Orange": "#FA6400", "Clear": "#DDDDDD",
        "Opaque": "#555555", "Other": "#0087A8"
    }

    for i, c in enumerate(colors):
        btn = tk.Button(window, text=c, bg=color_map[c], width=12, height=3,
                        command=lambda color=c: select_color(color))
        btn.grid(row=i // 6, column=i % 6, padx=5, pady=5)

    # Add control buttons
    tk.Button(window, text="Back", bg="lightyellow", width=12, height=3,
              command=go_back).grid(row=3, column=5, padx=5, pady=5)

    tk.Button(window, text="Quit", bg="lightgray", width=12, height=3,
              command=quit_program).grid(row=3, column=6, padx=5, pady=5)

    window.update_idletasks()
    window.update()
    window.wait_window()
    return selected["choice"]


if __name__ == "__main__":
    main()
