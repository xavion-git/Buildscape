import os
os.environ["HF_HOME"] = r"E:\Buildscape\models"
os.environ["TRANSFORMERS_CACHE"] = r"E:\Buildscape\models"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"E:\Buildscape\models"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import open3d as o3d
import numpy as np
import json
import cv2
from PIL import Image
from transformers import pipeline

DEVICE = "cpu"
MAX_IMAGE_SIZE = 640

print("Loading depth model... (first run downloads ~200MB)")
depth_estimator = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Small-hf",
    device=-1
)
print("Model ready")

def load_latest_parts():
    captures_dir = "captures"
    part_dirs = [
        d for d in os.listdir(captures_dir)
        if os.path.isdir(os.path.join(captures_dir, d)) and d.endswith("_parts")
    ]
    if not part_dirs:
        print("No segmented parts found — run segment.py first")
        return None, None

    print("\nAvailable segmented objects:")
    for i, d in enumerate(part_dirs):
        print(f"  {i}: {d}")

    choice = input(f"\nWhich to reconstruct? (0-{len(part_dirs)-1}): ").strip()
    try:
        idx = int(choice)
        parts_dir = os.path.join(captures_dir, part_dirs[idx])
    except:
        print("Invalid choice")
        return None, None

    json_path = os.path.join(parts_dir, "parts.json")
    with open(json_path) as f:
        metadata = json.load(f)

    return parts_dir, metadata

def estimate_depth(image_path):
    print(f"\nEstimating depth for {image_path}...")
    img = Image.open(image_path).convert("RGB")

    # Resize to manageable size
    w, h = img.size
    if w > MAX_IMAGE_SIZE:
        scale = MAX_IMAGE_SIZE / w
        img = img.resize((MAX_IMAGE_SIZE, int(h * scale)), Image.LANCZOS)

    result = depth_estimator(img)
    depth = np.array(result["depth"])

    # Normalise depth to 0-1
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    print(f"Depth map shape: {depth.shape}")
    return img, depth

def build_point_cloud(img, depth, mask=None):
    img_np = np.array(img)
    h, w = depth.shape

    # Resize mask to match depth if needed
    if mask is not None:
        mask_resized = cv2.resize(
            mask.astype(np.uint8), (w, h),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    else:
        mask_resized = np.ones((h, w), dtype=bool)

    # Camera intrinsics (estimated)
    fx = fy = w
    cx, cy = w / 2, h / 2

    points = []
    colors = []

    for v in range(h):
        for u in range(w):
            if not mask_resized[v, u]:
                continue
            z = depth[v, u] * 2.0 + 0.1  # scale depth
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points.append([x, -y, -z])

            img_v = int(v * img_np.shape[0] / h)
            img_u = int(u * img_np.shape[1] / w)
            img_v = min(img_v, img_np.shape[0] - 1)
            img_u = min(img_u, img_np.shape[1] - 1)
            colors.append(img_np[img_v, img_u] / 255.0)

    if not points:
        return None

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors))
    return pcd

def point_cloud_to_mesh(pcd):
    print("  Estimating normals...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(10)

    print("  Running Poisson reconstruction...")
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=7
    )

    # Clean up mesh
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    return mesh

def reconstruct_all_parts(parts_dir, metadata):
    source_image = metadata["source_image"]
    parts = metadata["parts"]

    output_dir = parts_dir.replace("_parts", "_meshes")
    os.makedirs(output_dir, exist_ok=True)

    # Estimate depth once for the full image
    img, depth = estimate_depth(source_image)

    mesh_metadata = []

    for part in parts:
        print(f"\nReconstructing part: {part['name']}")

        # Load mask
        mask_path = part["mask_file"]
        if not os.path.exists(mask_path):
            print(f"  Mask not found: {mask_path}")
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_bool = mask > 127

        # Build point cloud for this part
        pcd = build_point_cloud(img, depth, mask=mask_bool)
        if pcd is None or len(pcd.points) < 100:
            print(f"  Not enough points for {part['name']} — skipping")
            continue

        print(f"  Point cloud: {len(pcd.points)} points")

        # Downsample to save memory
        pcd = pcd.voxel_down_sample(voxel_size=0.02)
        print(f"  Downsampled: {len(pcd.points)} points")

        # Convert to mesh
        try:
            mesh = point_cloud_to_mesh(pcd)
        except Exception as e:
            print(f"  Mesh failed for {part['name']}: {e}")
            continue

        # Save mesh
        safe_name = part["name"].replace(" ", "_")
        mesh_path = os.path.join(output_dir, f"{safe_name}.ply")
        o3d.io.write_triangle_mesh(mesh_path, mesh)
        print(f"  Saved: {mesh_path}")

        mesh_metadata.append({
            "id": part["id"],
            "name": part["name"],
            "mesh_file": mesh_path,
            "centroid": part["centroid"]
        })

    # Save mesh metadata
    json_path = os.path.join(output_dir, "meshes.json")
    with open(json_path, "w") as f:
        json.dump({
            "source_image": source_image,
            "parts": mesh_metadata
        }, f, indent=2)

    print(f"\n✅ Reconstruction complete!")
    print(f"   {len(mesh_metadata)} meshes saved to: {output_dir}")
    print(f"   Metadata: {json_path}")
    return output_dir, json_path

def preview_meshes(output_dir):
    print("\nOpening 3D preview...")
    meshes = []
    colors = [
        [0.8, 0.2, 0.2], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8],
        [0.8, 0.8, 0.2], [0.8, 0.2, 0.8], [0.2, 0.8, 0.8],
    ]
    ply_files = [f for f in os.listdir(output_dir) if f.endswith(".ply")]
    for i, ply in enumerate(ply_files):
        mesh = o3d.io.read_triangle_mesh(os.path.join(output_dir, ply))
        mesh.paint_uniform_color(colors[i % len(colors)])
        mesh.compute_vertex_normals()
        meshes.append(mesh)

    if meshes:
        o3d.visualization.draw_geometries(
            meshes,
            window_name="3D Object Preview",
            width=900,
            height=600
        )
    else:
        print("No meshes found to preview")

if __name__ == "__main__":
    parts_dir, metadata = load_latest_parts()
    if metadata:
        output_dir, json_path = reconstruct_all_parts(parts_dir, metadata)
        preview = input("\nOpen 3D preview? (y/n): ").strip().lower()
        if preview == "y":
            preview_meshes(output_dir)