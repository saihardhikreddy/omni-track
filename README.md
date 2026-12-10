# 👁️ Omni-Track Command Center v12.0
**Real-Time Crowd Topography, SVD Anomaly Detection, and Fully-Connected Mesh Analysis.**

Omni-Track is an advanced Computer Vision and Linear Algebra pipeline designed for high-density crowd management. By layering Singular Value Decomposition (SVD) and Euclidean Graph Theory over standard YOLO/ByteTrack neural networks, this system translates raw pixel data into mathematical crowd topology.

---

## 🧠 How It Works: The Mathematics

Standard object detection models are "black boxes"—they identify *where* people are, but they do not understand the physical structure or flow of the crowd. Omni-Track solves this by bridging Deep Learning with pure Linear Algebra.

### 1. Dual AI Engines (The Vision)
The system utilizes two distinct AI brains running on NVIDIA GPU acceleration:
* **Live Mode:** Uses `YOLOv8-Large` coupled with ByteTrack for high-speed, temporal tracking of moving crowds.
* **Static Mode:** Uses Slicing Aided Hyper Inference (**SAHI**) to chop massive, ultra-high-resolution stadium images into smaller grids, finding micro-targets (distant faces) that standard convolutional networks miss.

### 2. SVD Rank-1 Topography (The Macro-Structure)
To understand the crowd's shape, the system counts each tracked person's box centre into a coarse 32 x 18 grid over the frame: the density matrix $M$ (`topography.density_grid`).
* The system performs real-time **Singular Value Decomposition** ($M = U \Sigma V^T$).
* By extracting only the primary singular value ($\sigma_1$), the system computes a **Rank-1 Approximation**. This mathematically acts as a noise filter, isolating the "Core Structural Mass" of the crowd and mapping it dynamically with a **Blue Grid**.
* **Anomaly Detection:** An occupied cell that the rank-1 pattern barely explains, where $|\sigma_1 u_1 v_1^T|$ is under 20 % of its peak (`CORE_FRACTION`), is flagged as an anomaly with a **Red Grid**, e.g. a small group standing apart from the main crowd. If two groups tie for the largest singular value, both count as core. With fewer than two people there is no topography.

### 3. Fully Connected $K_n$ Network Graph (The Micro-Structure)
To calculate physical proximity and crush-risk tension, the system treats every detected person as a node in a fully connected graph.
* It links *every single active target* to every other one (`topography.mesh_edges`); the lines are drawn, no distances are computed.
* Using combinatorics, it visualizes the exact $O(N^2)$ computational complexity, calculating and drawing $\frac{N(N-1)}{2}$ connection vectors per frame (the **Yellow Web**).

---

## 🚀 Step-by-Step Installation

Follow these instructions to deploy Omni-Track on your local machine.

### Prerequisites
* **Python 3.9+** installed on your system.
* **Git** installed on your system.
* (Optional) An **NVIDIA GPU** with CUDA for real-time live feed processing.

### 1. Clone the Repository
Open your terminal and download the code:
```bash
git clone https://github.com/saihardhikreddy/omni-track.git
cd omni-track
```

### 2. Create and Activate Virtual Environment
```bash
# On Linux/macOS:
python3 -m venv venv
source venv/bin/activate

# On Windows:
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies & Pretrained Weights
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
*Note: Ultralytics automatically downloads standard YOLOv8 weights (`yolov8n.pt` / `yolov8l.pt`) on first run.*

*`app.py` also needs your SAHI detection weights saved as `best.pt` in the project folder (the file is gitignored, so it is not in the repo). It uses an NVIDIA GPU when CUDA is available and falls back to the CPU otherwise.*

---

## ⚡ Running Omni-Track

### 1. Run Live Stream Anomaly Detector (`app.py`)
Launch live webcam processing with SVD crowd topography overlays:
```bash
python app.py
```
Option 1 in its menu scans a single photo: type or drag in its path (quotes, PowerShell's `& ` and the backslash-escaped spaces of a macOS or Linux terminal are fine, and so are folder names outside English) and the marked-up result is saved as `scan_result.jpg`.

### 2. Run Static High-Resolution SAHI Analysis (`stadium_elite.py`)
Run sliced hyper-inference on high-density crowd photos:
```bash
python stadium_elite.py --image stadium_crowd.jpg --model yolov8l.pt --device cpu
```

| Option | Default | What it does |
| --- | --- | --- |
| `--image`, `-i` | `stadium_crowd.jpg` | Crowd photo to scan |
| `--model`, `-m` | `yolov8l.pt` | YOLOv8 weights, a path or a name such as `yolov8n.pt` |
| `--device`, `-d` | `cpu` | `cpu`, or a GPU such as `cuda:0` |
| `--conf` | `0.15` | Detection confidence threshold, 0 to 1. Lower finds more distant people and more false hits |
| `--slice-size` | `400` | SAHI tile size in pixels (at least 32). Smaller tiles help with tiny, far-away people but take longer |
| `--out-dir` | `.` | Folder for the marked-up result, `elite_prediction_final.png` (created if missing) |

### 3. Hardware Camera Diagnostic Tool (`test_cam.py`)
Test connected video feeds and camera indices:
```bash
python test_cam.py --camera 0
```

`--width` and `--height` (default 1920 x 1080) set the resolution to ask the camera for.
Without `--camera` it tries indices 0 to 3 and uses the first that streams. Stop the feed with `q`, Esc or the window's close button. The exit code is 1 when no camera works or the feed stops sending frames, so scripts can check it.
