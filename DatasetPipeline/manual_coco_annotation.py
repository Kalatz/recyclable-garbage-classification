import cv2
import os
import json
import numpy as np
import tkinter as tk


# Paths
rgb_dir = r"Dataset_copy\color_img"  # directory with RGB images
bad_ids_file = "progress_goodbad_final.json"  # JSON with list of bad IDs
progress_file = "manual_progress_final.json"  # progress (resume) file
save_coco_path = "annotations_final.json"  # final output COCO file

# Globals
bad_ids = None
id_to_filename = {}
annotations_manual = []
state = None
current_img = None  # original full-size image for current sample

# Zoom state: when enabled we crop around center (original coords) and resize crop to full window
zoom_state = {"enabled": False, "center": (0, 0), "factor": 3}

# Contrast enhancement toggle
contrast_enabled = True  # Press 'z' to toggle contrast enhancement

# Load bad IDs
with open(bad_ids_file, "r") as f:
    bad_data = json.load(f)
    bad_ids = bad_data["bad"]

# Build mapping from numeric ID prefix to filenames
for fname in os.listdir(rgb_dir):
    if fname.lower().endswith(".jpg") or fname.lower().endswith(".png"):
        try:
            img_id = int(fname.split("ic")[0])
            id_to_filename[img_id] = fname
        except Exception:
            continue

# Load or initialize progress
if os.path.exists(progress_file):
    with open(progress_file, "r") as f:
        progress = json.load(f)
    print(f"Resuming from progress file: {progress_file}")
else:
    progress = {"last_index": 0, "annotations": []}

annotations_manual = progress.get("annotations", [])
state = {"idx": progress.get("last_index", 0), "current_points": [], "mouse_disp": (0, 0)}

# Helpers: compute crop bounds, scales when zoom enabled and window making
def compute_crop_and_scale():
    """
    Returns x1,y1,x2,y2 (crop bounds in original image coords) and scale_x, scale_y
    mapping crop -> display (display size equals original image size).
    """
    h, w = current_img.shape[:2]
    factor = max(1, int(zoom_state["factor"]))
    crop_w = max(1, w // factor)
    crop_h = max(1, h // factor)

    cx, cy = zoom_state["center"]
    cx = int(round(cx))
    cy = int(round(cy))

    x1 = cx - crop_w // 2
    y1 = cy - crop_h // 2
    # clamp so crop is fully inside image
    x1 = max(0, min(x1, w - crop_w))
    y1 = max(0, min(y1, h - crop_h))
    x2 = x1 + crop_w
    y2 = y1 + crop_h

    scale_x = float(w) / float(crop_w)
    scale_y = float(h) / float(crop_h)
    return x1, y1, x2, y2, scale_x, scale_y

def disp_to_orig(x_disp, y_disp):
    """Map display (window) coords -> original image coords."""
    if not zoom_state["enabled"] or current_img is None:
        return int(x_disp), int(y_disp)
    x1, y1, x2, y2, scale_x, scale_y = compute_crop_and_scale()
    orig_x = x1 + x_disp / scale_x
    orig_y = y1 + y_disp / scale_y
    return int(round(orig_x)), int(round(orig_y))

def orig_to_disp(orig_x, orig_y):
    """Map original image coords -> display (window) coords."""
    if not zoom_state["enabled"] or current_img is None:
        return int(round(orig_x)), int(round(orig_y))
    x1, y1, x2, y2, scale_x, scale_y = compute_crop_and_scale()
    disp_x = int(round((orig_x - x1) * scale_x))
    disp_y = int(round((orig_y - y1) * scale_y))
    return disp_x, disp_y

def make_full_window(win_name):
    """Create and resize an OpenCV window to cover the full screen."""
    # get screen size using tkinter
    root = tk.Tk()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.destroy()

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, screen_w, screen_h)
    cv2.moveWindow(win_name, 0, 0)  # top-left corner

def enhance_contrast(img):
    """Apply CLAHE-based contrast enhancement in LAB color space."""
    # Convert to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE to L-channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_clahe = clahe.apply(l)

    # Merge and convert back to BGR
    lab_clahe = cv2.merge((l_clahe, a, b))
    img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return img_clahe
    
# Mouse callback
def mouse_cb(event, x, y, flags, param):
    """Handle point placement/removal in annotation mode."""
    # always update last mouse display coords (used when toggling zoom)
    state["mouse_disp"] = (x, y)

    if event == cv2.EVENT_LBUTTONDOWN:
        # convert display coords to original coords and append
        ox, oy = disp_to_orig(x, y)
        state["current_points"].append((int(ox), int(oy)))
    elif event == cv2.EVENT_RBUTTONDOWN:
        # undo last point (pop)
        if state["current_points"]:
            state["current_points"].pop()

# Save progress (incremental)
def save_progress():
    """Persist current annotation progress for resumable sessions."""
    progress["last_index"] = state["idx"]
    progress["annotations"] = annotations_manual
    with open(progress_file, "w") as f:
        json.dump(progress, f, indent=2)
    print(f"Progress saved at index {state['idx']}")

# Save final COCO JSON (images entries come from bad_ids mapping)
def save_coco():
    """Write collected manual polygons to a COCO-style JSON file."""
    coco_dict = {
        "images": [],
        "annotations": annotations_manual,
        "categories": [{"id": 1, "name": "object"}]
    }
    for img_id in bad_ids:
        file_name = id_to_filename.get(img_id)
        if file_name is None:
            continue
        img_path = os.path.join(rgb_dir, file_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        coco_dict["images"].append({
            "id": img_id,
            "file_name": file_name,
            "height": h,
            "width": w
        })
    with open(save_coco_path, "w") as f:
        json.dump(coco_dict, f, indent=2)
    print(f"Saved COCO annotations to {save_coco_path}")

# Show next image
def show_next():
    """Load and display the next image. Returns False if all are done."""
    global current_img, zoom_state
    if state["idx"] >= len(bad_ids):
        print("All bad images processed.")
        save_coco()
        cv2.destroyAllWindows()
        return False  # signal that we’re done

    img_id = bad_ids[state["idx"]]
    file_name = id_to_filename.get(img_id, None)
    if file_name is None:
        print(f"Missing file for ID {img_id}, skipping.")
        state["idx"] += 1
        return show_next()

    img_path = os.path.join(rgb_dir, file_name)
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read {file_name}, skipping.")
        state["idx"] += 1
        return show_next()

    current_img = img
    zoom_state["enabled"] = False
    state["current_points"] = []

    make_full_window("Annotator")
    cv2.setMouseCallback("Annotator", mouse_cb)

    print(f"Annotating image {state['idx']+1}/{len(bad_ids)} | ID {img_id}")
    print("Left-click: add point | Right-click: undo | Space: zoom | Z: toggle contrast | N: next | Q: quit")
    return True

# Draw current image & points
def redraw():
    """Render current frame, optional zoom, and polygon points to the UI."""
    if current_img is None:
        return

    # Apply or skip contrast enhancement based on toggle
    if contrast_enabled:
        img = enhance_contrast(current_img.copy())
    else:
        img = current_img.copy()

    h, w = img.shape[:2]

    if zoom_state["enabled"]:
        x1, y1, x2, y2, scale_x, scale_y = compute_crop_and_scale()
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            display = img.copy()
        else:
            display = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        pts_orig = state["current_points"]
        disp_pts = [orig_to_disp(xo, yo) for (xo, yo) in pts_orig]
    else:
        display = img.copy()
        disp_pts = [(int(round(x)), int(round(y))) for (x, y) in state["current_points"]]

    # draw smaller points & thinner lines
    for p in disp_pts:
        cv2.circle(display, p, 2, (0, 0, 255), -1)
    if len(disp_pts) > 1:
        cv2.polylines(display, [np.array(disp_pts)], isClosed=False, color=(0, 255, 0), thickness=1)
        
    # Overlay progress
    progress_text = f"{state['idx']+1}/{len(bad_ids)}"
    cv2.putText(display, progress_text, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    
    cv2.imshow("Annotator", display)

def main_loop():
    """Run interactive loop for polygon annotation and navigation."""
    global contrast_enabled
    if not show_next():
        return  # nothing to annotate

    while True:
        redraw()
        key = cv2.waitKey(50) & 0xFF

        if key == ord(' '):  # toggle zoom
            mx, my = state.get("mouse_disp", (0, 0))
            zx, zy = disp_to_orig(mx, my)
            zoom_state["center"] = (zx, zy)
            zoom_state["enabled"] = not zoom_state["enabled"]

        elif key == ord('z'):  # toggle contrast
            contrast_enabled = not contrast_enabled
            print(f"Contrast enhancement {'ON' if contrast_enabled else 'OFF'}")

        elif key == ord('n'):  # next/save
            img_id = bad_ids[state["idx"]]
            if len(state["current_points"]) >= 3:
                pts_arr = np.array(state["current_points"], dtype=np.int32)
                contour_flat = pts_arr.flatten().tolist()
                x, y, w, h = cv2.boundingRect(pts_arr)
                area = cv2.contourArea(pts_arr)
                annotations_manual.append({
                    "id": len(annotations_manual) + 1,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": [contour_flat],
                    "area": float(area),
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "iscrowd": 0
                })
                print(f"Saved annotation for ID {img_id}")
            else:
                print("Not enough points to create a polygon (need >= 3). Skipping save for this image.")

            state["current_points"] = []
            state["idx"] += 1
            cv2.destroyAllWindows()
            save_progress()
            if not show_next():  # stop when finished
                print("Annotation complete. Exiting.")
                break

        elif key == ord('q'):  # quit manually
            cv2.destroyAllWindows()
            save_progress()
            print("Exiting annotation session.")
            break
        
if __name__ == "__main__":
    main_loop()
