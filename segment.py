import cv2
import numpy as np
import os
import json

# ── CONFIG ────────────────────────────────────────────
CAPTURES_DIR = r"E:\Buildscape\captures"
MAX_SIZE     = 800
# ─────────────────────────────────────────────────────

parts        = []
image        = None
image_path   = None
drawing      = False
ix, iy       = -1, -1
rect         = None
current_mask = None

part_colors = [
    (255, 100, 100), (100, 255, 100), (100, 100, 255),
    (255, 255, 100), (255, 100, 255), (100, 255, 255),
    (255, 180, 50),  (180, 50, 255),
]


def draw_display():
    display = image.copy()

    for i, part in enumerate(parts):
        color = part_colors[i % len(part_colors)]
        mask  = part["mask"]
        overlay = display.copy()
        overlay[mask > 0] = color
        display = cv2.addWeighted(overlay, 0.4, display, 0.6, 0)
        coords = np.where(mask > 0)
        if len(coords[0]) > 0:
            cy = int(np.mean(coords[0]))
            cx = int(np.mean(coords[1]))
            cv2.putText(display, part["name"], (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if current_mask is not None:
        overlay = display.copy()
        overlay[current_mask > 0] = (255, 255, 255)
        display = cv2.addWeighted(overlay, 0.45, display, 0.55, 0)

    if rect is not None and drawing:
        cv2.rectangle(display, (ix, iy), rect, (0, 255, 0), 2)

    instructions = [
        "DRAG BOX  = select part region",
        "SPACE     = segment selected region",
        "S         = save current mask",
        "U         = undo last part",
        "D         = done & export",
        "Q         = quit",
    ]
    for i, line in enumerate(instructions):
        cv2.putText(display, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1,
                    cv2.LINE_AA)

    cv2.putText(display, f"Parts defined: {len(parts)}",
                (10, image.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Segmentation", display)


def on_mouse(event, x, y, flags, param):
    global drawing, ix, iy, rect, current_mask

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy  = x, y
        rect    = None
        current_mask = None

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            rect = (x, y)
            draw_display()

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        rect = (x, y)
        draw_display()
        print("Box drawn — press SPACE to segment")


def run_grabcut():
    global current_mask
    if rect is None:
        print("Draw a box around the part first")
        return

    x1 = min(ix, rect[0])
    y1 = min(iy, rect[1])
    x2 = max(ix, rect[0])
    y2 = max(iy, rect[1])

    if x2 - x1 < 10 or y2 - y1 < 10:
        print("Box too small — draw a bigger rectangle")
        return

    print("Running GrabCut segmentation... please wait")
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    gc_rect   = (x1, y1, x2 - x1, y2 - y1)
    mask_gc   = np.zeros(image.shape[:2], np.uint8)

    cv2.grabCut(image, mask_gc, gc_rect,
                bgd_model, fgd_model,
                5, cv2.GC_INIT_WITH_RECT)

    # Keep probable and definite foreground
    current_mask = np.where(
        (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD),
        255, 0
    ).astype(np.uint8)

    pixel_count = np.sum(current_mask > 0)
    print(f"Segmented {pixel_count} pixels — press S to save, or draw another box to retry")
    draw_display()


def save_part():
    global current_mask
    if current_mask is None or np.sum(current_mask > 0) == 0:
        print("No mask to save — draw a box and press SPACE first")
        return
    name = input("Enter part name (e.g. 'sole', 'upper', 'tongue'): ").strip()
    if not name:
        name = f"part_{len(parts) + 1}"
    parts.append({
        "name": name,
        "mask": current_mask.copy()
    })
    current_mask = None
    print(f"Saved part: '{name}' ({len(parts)} total)")
    draw_display()


def export_parts(filepath):
    if not parts:
        print("No parts to export")
        return

    base    = os.path.splitext(os.path.basename(filepath))[0]
    out_dir = os.path.join(CAPTURES_DIR, base + "_parts")
    os.makedirs(out_dir, exist_ok=True)

    export_data = []
    for i, part in enumerate(parts):
        safe_name  = part["name"].replace(" ", "_")
        mask_bool  = part["mask"] > 0

        mask_uint8 = part["mask"].astype(np.uint8)
        mask_path  = os.path.join(out_dir, f"{safe_name}_mask.png")
        cv2.imwrite(mask_path, mask_uint8)

        masked_img = image.copy()
        masked_img[~mask_bool] = 0
        crop_path  = os.path.join(out_dir, f"{safe_name}_crop.png")
        cv2.imwrite(crop_path, masked_img)

        coords = np.where(mask_bool)
        export_data.append({
            "id":          i,
            "name":        part["name"],
            "mask_file":   mask_path,
            "crop_file":   crop_path,
            "pixel_count": int(np.sum(mask_bool)),
            "centroid":    [int(np.mean(coords[1])), int(np.mean(coords[0]))]
        })

    json_path = os.path.join(out_dir, "parts.json")
    with open(json_path, "w") as f:
        json.dump({
            "source_image": filepath,
            "parts":        export_data
        }, f, indent=2)

    print(f"\nExported {len(parts)} parts to: {out_dir}")
    print(f"Metadata: {json_path}")


def load_image(filepath):
    global image
    img = cv2.imread(filepath)
    if img is None:
        print(f"ERROR: Could not load {filepath}")
        return False

    h, w = img.shape[:2]
    if max(w, h) > MAX_SIZE:
        scale = MAX_SIZE / max(w, h)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    image = img
    print(f"Loaded: {filepath} — {image.shape[1]}x{image.shape[0]}")
    return True


def main():
    global image_path

    os.makedirs(CAPTURES_DIR, exist_ok=True)

    captures = sorted([
        f for f in os.listdir(CAPTURES_DIR)
        if f.lower().endswith(".jpg") or f.lower().endswith(".jpeg")
    ])

    if not captures:
        print(f"No captures found in {CAPTURES_DIR}")
        return

    print(f"\nAvailable captures in {CAPTURES_DIR}:")
    for i, f in enumerate(captures):
        print(f"  {i}: {f}")

    choice = input(f"\nWhich photo to segment? (0-{len(captures)-1}): ").strip()
    try:
        idx        = int(choice)
        image_path = os.path.join(CAPTURES_DIR, captures[idx])
    except (ValueError, IndexError):
        print("Invalid choice")
        return

    if not load_image(image_path):
        return

    cv2.namedWindow("Segmentation")
    cv2.setMouseCallback("Segmentation", on_mouse)
    draw_display()

    print("\nHow to use:")
    print("  1. Click and drag a box around a part")
    print("  2. Press SPACE to segment it")
    print("  3. Press S to name and save it")
    print("  4. Repeat for each part")
    print("  5. Press D when done to export\n")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            run_grabcut()
        elif key == ord('s'):
            save_part()
        elif key == ord('u'):
            if parts:
                removed = parts.pop()
                print(f"Undid: {removed['name']}")
                draw_display()
        elif key == ord('d'):
            export_parts(image_path)
            break

    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()