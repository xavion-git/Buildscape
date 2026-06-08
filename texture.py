import cv2
import numpy as np
import json
import os
import trimesh

def project_texture_onto_mesh(mesh_path, image_path, mask_path, output_texture_path, output_mesh_path):
    """
    Project the original photo onto the mesh using camera-space UV projection.
    This makes the texture actually match the photo instead of being randomly mapped.
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"  Could not load image: {image_path}")
        return False

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # Load mesh
    mesh = trimesh.load(mesh_path, force="mesh")
    if mesh is None or len(mesh.vertices) == 0:
        print(f"  Could not load mesh: {mesh_path}")
        return False

    # Centre and normalise mesh (same as viewer does)
    mesh.vertices -= mesh.center_mass
    scale = np.max(np.abs(mesh.vertices))
    if scale > 0:
        mesh.vertices /= scale

    # Apply same rotation as viewer
    rotation = trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0])
    mesh.apply_transform(rotation)

    verts = np.array(mesh.vertices)

    # Project vertices into image space using orthographic projection
    # Map X,Y extents of mesh to image UV space
    x_min, x_max = verts[:, 0].min(), verts[:, 0].max()
    y_min, y_max = verts[:, 1].min(), verts[:, 1].max()

    x_range = x_max - x_min if x_max != x_min else 1.0
    y_range = y_max - y_min if y_max != y_min else 1.0

    # Generate UVs by projecting from front face (x,y plane)
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    uvs[:, 0] = (verts[:, 0] - x_min) / x_range          # U = X mapped to 0-1
    uvs[:, 1] = 1.0 - (verts[:, 1] - y_min) / y_range    # V = Y mapped to 0-1, flipped

    # Sample colours from the image at each UV position
    vertex_colors = np.zeros((len(verts), 3), dtype=np.uint8)
    for i, uv in enumerate(uvs):
        px = int(np.clip(uv[0] * (w - 1), 0, w - 1))
        py = int(np.clip(uv[1] * (h - 1), 0, h - 1))
        vertex_colors[i] = img_rgb[py, px]

    # Build texture atlas from vertex colors
    # Create a 512x512 texture by rasterising the UV layout
    tex_size = 512
    texture = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    texture[:] = [40, 40, 40]  # dark background

    for face in mesh.faces:
        pts_uv = uvs[face]
        pts_px = (pts_uv * (tex_size - 1)).astype(np.int32)

        col = vertex_colors[face].mean(axis=0).astype(np.uint8)

        # Fill triangle in texture
        triangle = pts_px.reshape((-1, 1, 2))
        cv2.fillPoly(texture, [triangle], color=col.tolist())

    # Smooth the texture slightly
    texture = cv2.GaussianBlur(texture, (3, 3), 0)

    # Save texture
    cv2.imwrite(output_texture_path, cv2.cvtColor(texture, cv2.COLOR_RGB2BGR))
    print(f"  Saved texture: {output_texture_path}")

    # Save updated mesh with UVs embedded
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uvs,
        image=None
    )

    return True


def generate_all_textures():
    captures_dir = "captures"

    part_dirs = sorted([
        d for d in os.listdir(captures_dir)
        if os.path.isdir(os.path.join(captures_dir, d)) and d.endswith("_parts")
    ])

    if not part_dirs:
        print("No segmented parts found — run segment.py first")
        return

    print(f"Found {len(part_dirs)} part set(s)\n")

    for part_dir_name in part_dirs:
        parts_path = os.path.join(captures_dir, part_dir_name)
        json_path  = os.path.join(parts_path, "parts.json")

        if not os.path.exists(json_path):
            continue

        with open(json_path) as f:
            metadata = json.load(f)

        source_image = metadata["source_image"]
        mesh_dir = parts_path.replace("_parts", "_meshes")

        print(f"Processing: {part_dir_name}")
        print(f"  Source image: {source_image}")

        if not os.path.exists(source_image):
            print(f"  Source image not found: {source_image}")
            continue

        for part in metadata["parts"]:
            safe_name  = part["name"].replace(" ", "_")
            mesh_path  = os.path.join(mesh_dir, f"{safe_name}.ply")
            mask_path  = part["mask_file"]
            tex_path   = os.path.join(mesh_dir, f"{safe_name}_texture.jpg")

            if not os.path.exists(mesh_path):
                print(f"  Mesh not found: {mesh_path} — skipping")
                continue

            print(f"\n  Part: {part['name']}")
            project_texture_onto_mesh(
                mesh_path, source_image, mask_path, tex_path, mesh_path
            )

    print("\nAll textures generated!")
    print("Run viewer.py to see the result.")


if __name__ == "__main__":
    generate_all_textures()