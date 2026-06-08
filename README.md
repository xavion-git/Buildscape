<div align="center">

# Buildscape
### Photographic 3D Object Display System

**Capture → Segment → Reconstruct → Interact**

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)
![OpenGL](https://img.shields.io/badge/OpenGL-PyOpenGL-green?style=flat-square)
![AWS](https://img.shields.io/badge/AWS-S3%20%2B%20Rekognition-orange?style=flat-square&logo=amazonaws)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

</div>

---

##  What is Buildscape?

Buildscape is an end-to-end pipeline that takes a **real-world photograph of any object** and transforms it into an **interactive 3D model** you can explore, disassemble, and rebuild on your desktop — using only a camera and your hands.

Point a camera at a shoe, a toy, a piece of furniture — Buildscape segments it into parts, reconstructs each part as a 3D mesh, and lets you pull those parts apart and reassemble them in a live OpenGL viewer.

The project was inspired by the idea of making physical objects feel as malleable as Lego — where every component can be understood, removed, and recombined.

---

## Demo


<img width="578" height="387" alt="Screenshot 2026-06-07 210134" src="https://github.com/user-attachments/assets/0618d4c4-d929-4449-95e1-11944b6cbe83" />


---

##  What Was Achieved

This project successfully built a complete 7-phase pipeline from hardware capture through interactive 3D manipulation:

| Phase | What Was Built | Status |
|-------|---------------|--------|
| 1 | Camera capture — ESP32-CAM + Python webcam fallback | ✅ Complete |
| 2 | AWS S3 upload pipeline with boto3 | ✅ Complete |
| 3 | SAM (Segment Anything Model) click-to-segment UI | ✅ Complete |
| 4 | ZoeDepth single-image 3D reconstruction → Open3D mesh | ✅ Complete |
| 5 | PyOpenGL interactive desktop viewer with part management | ✅ Complete |
| 6 | Texture projection from original photo onto 3D mesh | ✅ Complete |
| 7 | Hand gesture framework (MediaPipe) | 🔄 In progress |

### Key technical milestones

- **ESP32-CAM firmware** written in Arduino C++ with WiFi HTTP upload to a FastAPI server
- **SAM segmentation UI** built with OpenCV — click any region of a photo to get a clean pixel mask, name the part, export to JSON metadata
- **Single-image depth estimation** using Intel's Depth-Anything-V2-Small model — converts one JPEG into a metric depth map
- **Open3D mesh pipeline** — depth map + RGB → point cloud → Poisson surface reconstruction → per-part `.ply` files
- **PyOpenGL viewer** with smooth camera orbit, zoom, per-part selection, animated detach/reattach, display list GPU caching, Laplacian mesh smoothing, and a 3-light rendering setup
- **Camera-projection texturing** — maps original photo pixels onto mesh vertices via orthographic UV projection
- **AWS S3 + Rekognition** integration — all captured images stored in the cloud with IAM access control

---

## Screenshots

### Capture & Segmentation

```
<!-- SCREENSHOT: SAM segmentation UI with mask overlays on the Jordan 1 -->
![Segmentation](docs/images/segmentation.png)
```

> Click any part of the object in the SAM UI — the model returns a clean mask in seconds.

---

### 3D Reconstruction

```
<!-- SCREENSHOT: Open3D preview window showing the reconstructed shoe mesh -->
![Reconstruction](docs/images/reconstruction.png)
```

> ZoeDepth estimates depth from a single photo. Open3D converts that into a polygon mesh — no multi-angle photogrammetry required.

---

### Interactive Viewer

```
<!-- SCREENSHOT: PyOpenGL viewer showing all 3 shoe parts with HUD panel -->
![Viewer](docs/images/viewer.png)
```

```
<!-- SCREENSHOT: Parts detached and floating in world space -->
![Dismantle](docs/images/dismantle.png)
```

> Drag to orbit. Scroll to zoom. Click to select. Press D to detach any part. Press R to reassemble.

---

### Texture Rendering

```
<!-- SCREENSHOT: Viewer with photo texture applied to mesh parts -->
![Textured](docs/images/textured.png)
```

> The original photo is projected onto each mesh — giving parts their real-world colour and detail.

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Firmware | Arduino C++ (ESP32-WROVER-E) | WiFi camera capture & upload |
| Capture fallback | Python + OpenCV | Webcam capture on desktop |
| Cloud storage | AWS S3 + boto3 | Raw image persistence |
| AI segmentation | Meta SAM (segment-anything) | Click-to-mask part definition |
| Depth estimation | Depth-Anything-V2-Small (HuggingFace) | Single-image depth map |
| 3D reconstruction | Open3D | Point cloud → Poisson mesh |
| 3D viewer | PyOpenGL + PyGame | Interactive OpenGL desktop app |
| Mesh processing | trimesh + fast-simplification | Load, smooth, simplify meshes |
| Texture generation | OpenCV + PIL | Camera-projection UV mapping |
| Gesture tracking | MediaPipe | Hand landmark detection |
| Local server | FastAPI + Uvicorn | ESP32 HTTP upload endpoint |

---

## Project Structure

```
Buildscape/
├── capture.py              # Webcam capture script
├── server.py               # FastAPI server for ESP32 uploads
├── upload.py               # Upload captures to AWS S3
├── segment.py              # SAM segmentation UI
├── reconstruct.py          # Depth estimation + 3D mesh builder
├── viewer.py               # PyOpenGL interactive 3D viewer
├── generate_textures.py    # Photo-to-mesh texture projection
├── .env                    # AWS credentials (not committed)
├── .gitignore
├── captures/
│   ├── *.jpg               # Raw captured photos
│   ├── *_parts/            # SAM masks + JSON metadata
│   └── *_meshes/           # Reconstructed .ply files + textures
├── sam_vit_b_01ec64.pth    # SAM model checkpoint (not committed)
└── docs/
    └── images/             # Screenshots for this README
```

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/buildscape.git
cd buildscape
pip install opencv-python boto3 python-dotenv fastapi uvicorn
pip install torch torchvision timm transformers
pip install open3d trimesh fast-simplification
pip install segment-anything
pip install moderngl pygame PyOpenGL
pip install mediapipe
```

### 2. Configure AWS

Create a `.env` file in the project root:

```env
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_DEFAULT_REGION=us-east-2
S3_BUCKET_NAME=your-bucket-name
HF_HOME=E:\Buildscape\models
TRANSFORMERS_CACHE=E:\Buildscape\models
```

### 3. Download SAM model checkpoint

```bash
# Download to project root (~375MB)
# https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### 4. Run the pipeline

```bash
# Step 1: Capture a photo
python capture.py

# Step 2: Upload to S3
python upload.py

# Step 3: Segment parts (click parts, press S to save, D when done)
python segment.py

# Step 4: Reconstruct 3D mesh
python reconstruct.py

# Step 5: Generate textures
python generate_textures.py

# Step 6: Launch interactive viewer
python viewer.py
```

---

## Viewer Controls

| Input | Action |
|-------|--------|
| Left drag | Orbit camera |
| Scroll wheel | Zoom in / out |
| Left click | Cycle part selection |
| `D` | Detach / reattach selected part |
| `R` | Reassemble all parts |
| `Q` | Quit |

---

## Photo Tips for Best Results

Getting good input photos is the biggest factor in reconstruction quality:

- **Background**: plain white or black surface
- **Lighting**: natural window light at 45° — no flash
- **Framing**: object should fill 80%+ of the frame
- **Focus**: tap to focus on the object before capturing
- **Angles**: side profile gives the best depth estimation
- **Parts**: photograph each part separately for best individual mesh detail

---

##  Known Limitations

- **Single-image reconstruction** produces approximate geometry — silhouette and proportions are good, fine details and occluded surfaces are not
- **Thin features** (laces, small straps, logos) often collapse to near-zero thickness in the mesh
- **Texture projection** uses orthographic mapping — curved surfaces may have some stretching
- **8GB RAM** is the minimum viable configuration — close all other applications before running reconstruction
- **CPU-only** inference is supported but slow — CUDA GPU speeds up both SAM and depth estimation significantly

---

##  Roadmap

- [ ] MediaPipe hand gesture controls (pinch zoom, pull-to-detach)
- [ ] Lego-style snap-on component library
- [ ] Live scan and attach — scan a new object and add it to an existing model
- [ ] Multi-angle photogrammetry option (COLMAP) for higher accuracy
- [ ] Scene save / load — persist assembled objects between sessions
- [ ] Web viewer port (Three.js)

---

## Architecture Overview

```
ESP32-CAM / Webcam
        │
        ▼ HTTP POST (JPEG)
FastAPI Server
        │
        ▼ boto3
AWS S3 (raw images)
        │
        ▼
SAM Segmentation UI ──► parts.json + mask PNGs
        │
        ▼
Depth-Anything-V2 ──► depth map
        │
        ▼
Open3D Pipeline ──► per-part .ply meshes
        │
        ▼
Texture Projection ──► _texture.jpg per part
        │
        ▼
PyOpenGL Viewer ──► interactive 3D scene
        │
        ▼
MediaPipe (in progress) ──► gesture commands
```

---

## 🙏 Acknowledgements

- [Meta AI — Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)
- [Depth Anything V2 — DepthAnything Team](https://huggingface.co/depth-anything)
- [Open3D — open3d.org](http://www.open3d.org/)
- [trimesh — mikedh](https://github.com/mikedh/trimesh)
- [MediaPipe — Google](https://mediapipe.dev/)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with persistence, debugging, and a Jordan 1 shoe.
</div>
