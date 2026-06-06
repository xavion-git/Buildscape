import cv2
import numpy as np
import os
import json
import torch # limits the CPU usage
torch.set_num_threads(2)  
from segment_anything import sam_model_registry, SamPredictor
from dotenv import load_dotenv

load_dotenv()

# ── CONFIG
SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"
DEVICE         = "cpu"


print("Loading SAM model... (this takes 10-20 seconds on CPU)")
sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(DEVICE)
predictor = SamPredictor(sam)
print("SAM ready")

parts = []
current_mask = None
image = None
image_display = None
part_colors = [
    (255, 100, 100), (100, 255, 100), (100, 100, 255),
    (255, 255, 100), (255, 100, 255), (100, 255, 255),
    (255, 180, 50),  (180, 50, 255),
]

def draw_display():
    global image_display
    display = image.copy()

    # Draw all saved parts
    for i, part in enumerate(parts):
        color = part_colors[i % len(part_colors)]
        mask = part["mask"]
        overlay = display.copy()
        overlay[mask] = color
        display = cv2.addWeighted(overlay, 0.35, display, 0.65, 0)

        # Draw part label
        coords = np.where(mask)
        if len(coords[0]) > 0:
            cy = int(np.mean(coords[0]))
            cx = int(np.mean(coords[1]))
            cv2.putText(display, part["name"], (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw current pending mask
    if current_mask is not None:
        overlay = display.copy()
        overlay[current_mask] = (255, 255, 255)
        display = cv2.addWeighted(overlay, 0.4, display, 0.6, 0)

    # Instructions
    instructions = [
        "LEFT CLICK  = segment part",
        "S           = save current mask",
        "U           = undo last part",
        "D           = done & export",
        "Q           = quit",
    ]
    for i, line in enumerate(instructions):
        cv2.putText(display, line, (10, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)

    # Part count
    cv2.putText(display, f"Parts defined: {len(parts)}", (10, image.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    image_display = display
    cv2.imshow("SAM Segmentation", display)

def on_click(event, x, y, flags, param):
    global current_mask
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Segmenting at ({x}, {y})... please wait")
        input_point = np.array([[x, y]])
        input_label = np.array([1])
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True
        )
        # Pick best mask
        current_mask = masks[np.argmax(scores)]
        print(f"Mask ready — press S to save it and name this part")
        draw_display()

def load_image(filepath):
    global image, current_mask
    current_mask = None
    img_bgr = cv2.imread(filepath)
    
    # Resize BEFORE giving to SAM so mask size matches display size
    h, w = img_bgr.shape[:2]
    if w > 800:
        scale = 800 / w
        img_bgr = cv2.resize(img_bgr, (800, int(h * scale)))
    
    image = img_bgr  # store resized version
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(img_rgb)  # SAM gets the same resized image
    
    print(f"Image loaded: {filepath} — size: {image.shape[1]}x{image.shape[0]}")
    draw_display()

def save_part():
    global current_mask
    if current_mask is None:
        print("No mask to save — click a region first")
        return
    name = input("Enter part name (e.g. 'front wheel', 'door'): ").strip()
    if not name:
        name = f"part_{len(parts) + 1}"
    parts.append({
        "name": name,
        "mask": current_mask.copy()
    })
    current_mask = None
    print(f"Saved part: '{name}' ({len(parts)} total)")
    draw_display()

def export_parts(image_path):
    if not parts:
        print("No parts to export")
        return

    base = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join("captures", base + "_parts")
    os.makedirs(out_dir, exist_ok=True)

    export_data = []
    for i, part in enumerate(parts):
        # Save mask as PNG
        mask_uint8 = (part["mask"] * 255).astype(np.uint8)
        mask_path = os.path.join(out_dir, f"{part['name'].replace(' ', '_')}_mask.png")
        cv2.imwrite(mask_path, mask_uint8)

        # Save cropped part image
        masked_img = image.copy()
        masked_img[~part["mask"]] = 0
        crop_path = os.path.join(out_dir, f"{part['name'].replace(' ', '_')}_crop.png")
        cv2.imwrite(crop_path, masked_img)

        # Collect polygon points
        coords = np.where(part["mask"])
        export_data.append({
            "id": i,
            "name": part["name"],
            "mask_file": mask_path,
            "crop_file": crop_path,
            "pixel_count": int(part["mask"].sum()),
            "centroid": [int(np.mean(coords[1])), int(np.mean(coords[0]))]
        })

    # Save JSON metadata
    json_path = os.path.join(out_dir, "parts.json")
    with open(json_path, "w") as f:
        json.dump({
            "source_image": image_path,
            "parts": export_data
        }, f, indent=2)

    print(f"\nExported {len(parts)} parts to: {out_dir}")
    print(f"Metadata saved to: {json_path}")

def main():
    # Pick most recent capture
    captures = sorted([
        f for f in os.listdir("captures") if f.endswith(".jpg")
    ])

    if not captures:
        print("No captures found — run capture.py first")
        return

    print("\nAvailable captures:")
    for i, f in enumerate(captures):
        print(f"  {i}: {f}")

    choice = input(f"\nWhich photo to segment? (0-{len(captures)-1}): ").strip()
    try:
        idx = int(choice)
        image_path = os.path.join("captures", captures[idx])
    except:
        print("Invalid choice")
        return

    cv2.namedWindow("SAM Segmentation")
    cv2.setMouseCallback("SAM Segmentation", on_click)
    load_image(image_path)

    while True:
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            save_part()
        elif key == ord('u'):
            if parts:
                removed = parts.pop()
                print(f"Undid part: {removed['name']}")
                draw_display()
        elif key == ord('d'):
            export_parts(image_path)
            break

    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()