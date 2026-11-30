# Object Detection + Distance Estimation for Robotics Navigation

Detects **cones, barriers and stop signs**, estimates **how far each one is from the robot** using
camera geometry, and measures how the model runs on limited hardware (CPU vs GPU, ONNX,
FP16, INT8 quantization, pruning, smaller input).

<p align="center"><img src="results/annotated/montage.jpg" width="900"></p>

| | |
|---|---|
| Model | YOLOv8n (COCO-pretrained) fine-tuned for 3 classes: transfer learning |
| Accuracy (val, 668 images) | **mAP50 0.475**, mAP50-95 0.282 (stop sign 0.82, barrier 0.37, cone 0.24 mAP50) |
| Distance | Pinhole model `Z = f·H / h` with f from focal length ÷ pixel size; ground-plane check |
| Speed (GTX 1650 / Ryzen 5 5600H) | **82 FPS** GPU (ONNX Runtime) · **30 FPS** CPU (PyTorch) · 74 FPS CPU at 320 px. See [Edge optimization](#3-edge-optimization) |
| Extra credit | Bird's-eye view (homography), optical-flow cone tracking, stereo disparity–depth derivation |

---

## Repository layout

```
configs/
  classes.yaml         class names + real object heights used for distance
  camera.yaml          focal length (mm), pixel size (um), resolution, mount height/pitch
src/navdet/            the library (clean, importable, no script logic)
  config.py            loads the two YAML files
  distance.py          pinhole distance, ground-plane distance, stereo depth
  detector.py          wrapper over YOLO (.pt / .onnx / .engine)
  pipeline.py          detector + distance -> results;  annotate()
  annotate.py          draws "Cone, 1.5m" labels
  bev.py               bird's-eye-view homography
  data/                BDD100K, COCO and Roadwork-Cones converters -> one YOLO dataset
scripts/
  prepare_data.py      1. build the dataset
  train.py             2. fine-tune
  infer.py             3. run on images / folder / video -> annotated output + CSV
  optimize.py          4. ONNX FP32/FP16/320, INT8 quantization, pruning
  benchmark.py         5. mAP + CPU/GPU FPS for every variant
  birds_eye_view.py    extra: BEV
  track_flow.py        extra: optical-flow tracking
  extract_sequence.py  extra: pull consecutive frames for the tracking demo
  calibrate_camera.py  measure your own camera's focal length with a checkerboard
docs/stereo_disparity.md   extra: epipolar geometry derivation
models/yolov8n_nav.pt      fine-tuned weights (6 MB)
results/                   annotated images, benchmark tables, training curves, BEV, tracking
samples/                   validation images used for the demo
tests/test_distance.py     geometry unit tests
```

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows  (Linux: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest -q tests                                        # 8 geometry tests
```

Quick demo with the included weights:

```bash
python scripts/infer.py --source samples/ --weights models/yolov8n_nav.pt
```

---

## 1. Object detection

### Data: why BDD100K alone is not enough

BDD100K was the starting point, but its 10 detection classes contain **no cone and no barrier**.
Stop signs are also not a class of their own: every sign is labelled `traffic sign`. So three
sources were combined into one YOLO dataset (`scripts/prepare_data.py`):

| Source | Used for | How |
|---|---|---|
| **BDD100K** (local copy, official labels) | stop signs in real driving scenes | 7,500 images with traffic signs were scanned. A BDD `traffic sign` box becomes `stop_sign` when a COCO-pretrained YOLOv8n detects a stop sign on it (IoU ≥ 0.3). The **box is still the human BDD label**; the model only picks which signs are stop signs. An equal number of sign-only images are kept as hard negatives. |
| **COCO val2017** (local copy) | extra stop signs | all 69 images with category `stop sign` |
| **Roadwork Cones** ([StarLineResearch, Hugging Face](https://huggingface.co/datasets/StarLineResearch/Roadwork_Cones_Dataset)) | cones and barriers | `cone` → cone, `vertical_pannel` (guide panels that close off lanes) → barrier. Its own split is by driving session, so val frames never come from a training session. |

| Split | Images | cone | barrier | stop_sign |
|---|---:|---:|---:|---:|
| train | 3,114 (2,871 cone-dataset + 190 BDD + 53 COCO) | 6,208 | 6,969 | 163 |
| val | 668 (600 cone-dataset + 52 BDD + 16 COCO) | 729 | 748 | 46 |

(The cone dataset's parquet file repeats some boxes verbatim. Duplicates are dropped.)

Stop signs are rare (1.6 % of scanned BDD images), so training images with a stop sign are listed
4 times in `train.txt` (oversampling). Validation is untouched. Images are stored at 640 px on the long side.

### Transfer learning

`scripts/train.py` starts from **COCO-pretrained YOLOv8n** (3.0 M parameters, the smallest
YOLOv8, chosen for edge devices). Its backbone and neck already know road scenes and stop signs.
Only the 3-class head is new.

* 640×640, AdamW (auto-selected by Ultralytics, lr 0.0014) with cosine schedule, mosaic off for the last
  3 epochs, **12 epochs** on a GTX 1650 (~27 min)
* batch 8: batch 16 ran out of the 4 GB of GPU memory on images with 30+ cones/panels.
  Training was continued from the epoch-3 checkpoint with batch 8.

| Class | Val images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 668 | 1,523 | 0.621 | 0.465 | **0.475** | **0.282** |
| cone | 100 | 729 | 0.482 | 0.239 | 0.236 | 0.114 |
| barrier | 102 | 748 | 0.775 | 0.222 | 0.369 | 0.148 |
| stop_sign | 42 | 46 | 0.606 | 0.935 | **0.819** | **0.585** |

<p align="center"><img src="results/training/training_curves.png" width="800"></p>

**Reading the numbers.** Stop signs are detected well. Cone and barrier *recall* is low because
the source images are 2880×1860 and are shrunk 4.5× to 640 px: a cone 40 px tall becomes 9 px.
Most misses are far-away cones in long rows (up to 32 cones per frame). Precision is reasonable,
so what *is* detected is usually right. The fixes are known and listed under
[Limitations](#limitations-and-next-steps).

---

## 2. Distance estimation

`src/navdet/distance.py` uses only camera geometry.

**Focal length in pixels** from the physical camera (`configs/camera.yaml`):

```
f_px = focal_length_mm / pixel_size_mm               (at the sensor's native width)
f_px(image) = f_px * image_width / native_width      (when the image is resized)
```

Default camera: Raspberry Pi Camera v2 (IMX219), 3.04 mm / 1.12 µm → 2714 px at 3280 px
→ 1059 px at 1280 px, HFOV 62.2° (matches the datasheet; checked in the tests).

**Known-size method (all classes).** By similar triangles, an object of real height *H* at depth
*Z* appears *h* pixels tall:

```
h / f = H / Z      =>      Z = f · H / h
X = (u - c_x) · Z / f          lateral offset of the box centre
distance = sqrt(X² + Z²)       ground range to the robot  -> label "Cone, 1.5m"
```

Real heights are in `configs/classes.yaml`: cone 0.70 m, barrier 1.00 m, stop-sign plate 0.75 m.

**Ground-plane method (cross-check for cones and barriers).** For an object standing on a
flat road, the bottom edge of its box at row *v* is where the ray hits the ground:
`Z = h_cam / tan(pitch + atan((v - c_y) / f))`. It needs no object size, only the camera mount
height and pitch. It returns *None* when the contact point is outside the frame. Both methods
are compared in the unit tests (they agree exactly on synthetic data).

**What limits accuracy.** Error in *Z* is proportional to error in *H* and *h*: a cone 10 % shorter
than assumed reads 10 % too far, and a box 2 px too short on a 20 px cone reads 10 % too far.
BDD100K and the cone dataset do not publish camera intrinsics, so distances on *those* images are
illustrative. On a real robot, run `scripts/calibrate_camera.py` and set the real cone height.

---

## 3. Edge optimization

`scripts/optimize.py` builds the variants and `scripts/benchmark.py` measures each one the same way:

* **Accuracy:** mAP on the full 668-image validation split (the *after* number for every technique).
* **Speed:** 250 validation images held in memory. The first 50 are discarded as warm-up; 200 are timed
  one by one, end to end (pre-processing + inference + NMS, batch 1).
  **FPS = 1000 / median time per frame.** The laptop ran on battery (Windows *Balanced* plan), which
  caused occasional clock-down spikes, so the median is reported (mean and p95 are in
  [results/benchmark.md](results/benchmark.md)). Plugged in, absolute times will be lower. The comparisons hold.
* Hardware: AMD Ryzen 5 5600H (6 cores) · NVIDIA GTX 1650 4 GB laptop · PyTorch 2.11 + CUDA 12.8 ·
  ONNX Runtime 1.22.

| Variant | Hardware | File (MB) | mAP50 | mAP50-95 | ms / frame (median) | **FPS** |
|---|---|---:|---:|---:|---:|---:|
| **Baseline:** PyTorch FP32, 640 | CPU | 6.5 | 0.475 | 0.282 | 32.9 | **30.4** |
| **Baseline:** PyTorch FP32, 640 | GPU | 6.5 | 0.475 | 0.282 | 13.5 | **74.0** |
| PyTorch FP16 | GPU | 6.5 | 0.300 ⚠ | 0.172 | 22.7 | 44.1 |
| ONNX Runtime FP32 | CPU | 12.8 | 0.477 | 0.286 | 45.4 | 22.0 |
| ONNX Runtime FP32 | GPU | 12.8 | 0.477 | 0.286 | 12.2 | **82.0** |
| ONNX Runtime FP16 | GPU | 6.4 | 0.475 | 0.284 | 29.8 | 33.5 |
| **Quantization:** ONNX INT8 static PTQ | CPU | 6.2 | 0.488 | 0.284 | 45.8 | 21.8 |
| **Smaller input:** ONNX FP32, 320 | CPU | 12.6 | 0.320 | 0.172 | 13.5 | **73.9** |
| **Smaller input:** ONNX FP32, 320 | GPU | 12.6 | 0.320 | 0.172 | 7.5 | **133.5** |
| **Pruning:** 10 % L1 unstructured | GPU | 6.5 | 0.474 | 0.281 | 13.0 | 77.0 |
| **Pruning:** 30 % L1 unstructured | GPU | 6.5 | 0.460 | 0.272 | 13.6 | 73.4 |
| **Pruning:** 50 % L1 unstructured | GPU | 6.5 | 0.449 | 0.256 | 14.9 | 67.2 |
| **Pruning:** 30 % L1 unstructured | CPU | 6.5 | 0.460 | 0.272 | 32.2 | 31.0 |

### Before vs after

| Technique | Accuracy (mAP50) before → after | Speed before → after | Verdict on this hardware |
|---|---|---|---|
| CPU → GPU | 0.475 → 0.475 | 30 → 74 FPS (PyTorch), 22 → 82 FPS (ONNX) | 2.4–3.7× faster, no accuracy cost |
| PyTorch → ONNX Runtime (GPU) | 0.475 → 0.477 | 74 → 82 FPS | small gain, and ONNX is the portable format for edge runtimes |
| FP16 (PyTorch, GPU) | 0.475 → **0.300** | 74 → 44 FPS | **worse on both.** The GTX 1650 (Turing TU117) has no Tensor Cores, and its FP16 path is known to give wrong conv results with some cuDNN kernels. On a Jetson (Tensor Cores) FP16 is the standard choice. |
| FP16 (ONNX Runtime, GPU) | 0.477 → 0.475 | 82 → 34 FPS | accuracy kept and file halved, but slower: no Tensor Cores to exploit, plus cast overhead |
| INT8 static quantization (ONNX, CPU) | 0.477 → 0.488 (within noise) | 22.0 → 21.8 FPS | **accuracy kept, file 2× smaller, no speed-up.** Zen 3 has no VNNI int8 dot-product instructions, and the float detection head adds Quantize/Dequantize overhead. Expect a real gain on CPUs with VNNI, ARM dot-product, or TensorRT INT8. |
| Input 640 → 320 | 0.477 → **0.320** | 22 → 74 FPS (CPU) | the cheapest 3.4× speed-up, but small/far cones disappear. Fine when only near obstacles matter. |
| Pruning 10 / 30 / 50 % (no fine-tune) | 0.475 → 0.474 / 0.460 / 0.449 | unchanged (13.0–14.9 ms vs 13.5 ms) | **no speed or size gain.** Unstructured zeros are still multiplied by dense kernels and stored as dense tensors. Speed needs *structured* (channel) pruning + fine-tuning. |
| Lightweight backbone | already the lightest YOLOv8 (n: 3.0 M params, 8.2 GFLOPs) | | YOLOv8n *is* the lightweight-backbone choice. |

**Recommendation.** On a GPU robot, use ONNX Runtime FP32 (82 FPS). On a CPU-only robot, use PyTorch FP32 at
640 (30 FPS), or 320 input when only near obstacles matter (74 FPS). On a Jetson, use TensorRT FP16.

---

## Extra credit

### Homography: bird's-eye view
`src/navdet/bev.py` builds the ground-plane → image homography from the same camera model
(`H = K [r1 r3 h·r2]`, with *r* the columns of the pitch rotation) and inverse-warps the road into a
top-down metric grid. Each detection is dropped at its estimated (X, Z), so the view also shows
whether the distances are consistent with the road geometry.

<p align="center"><img src="results/bev/cone_99293b66-9449-427d-975b-b6a8d82f4648_bev.jpg" width="850"></p>

The pitch (9° down) was read off the image: the road's vanishing point is 86 px above the image centre,
and atan(86 / 530) ≈ 9°. With it, the lane markings come out parallel, and the barriers and cones line up
along the right lane edge, where they are in the image.

### Optical flow: tracking cones across frames
`scripts/track_flow.py` runs the detector every 5th frame only. In between, each cone box is moved by
the median pyramidal Lucas–Kanade flow of corner features inside it, so the network is skipped on
80 % of frames. IDs persist through IoU matching, and each cone keeps a trail.
Demo: 40 consecutive 10 Hz frames from a held-out session of the cone dataset.

<p align="center"><img src="results/tracking/frame_039.jpg" width="700"></p>

Frame 39 is an optical-flow-only frame (no detector run): six cones keep their IDs and distances.
Full clip: [results/tracking/cone_tracking.mp4](results/tracking/cone_tracking.mp4).

### Epipolar geometry: disparity–depth
Derivation in [docs/stereo_disparity.md](docs/stereo_disparity.md): rectified epipolar
constraint → *y_L = y_R* → `Z = f·B/d`, plus the depth-error law `ΔZ ≈ Z²/(f·B)·Δd`.
Implemented as `depth_from_disparity()` and unit-tested.

---

## Reproduce everything

```bash
python scripts/prepare_data.py --out D:/nav_data/navdet_yolo --sources coco bdd cones \
    --bdd-root <BDD100K root> --coco-root <folder with val2017.zip + annotations> \
    --cones-root <roadwork_cones_dataset.zip> --coco-weights yolov8n.pt
python scripts/train.py     --data D:/nav_data/navdet_yolo/data.yaml --weights yolov8n.pt --epochs 12
python scripts/optimize.py  --data D:/nav_data/navdet_yolo/data.yaml
python scripts/benchmark.py --data D:/nav_data/navdet_yolo/data.yaml
python scripts/infer.py     --source samples/
python scripts/birds_eye_view.py --image samples/<image>.jpg
python scripts/extract_sequence.py --out D:/nav_data/cone_sequence --frames 40
python scripts/track_flow.py --source D:/nav_data/cone_sequence --detect-every 5
```

## Data credits

* BDD100K: Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020.
* COCO: Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014 (CC BY 4.0 annotations).
* Roadwork Cones Dataset: StarLineResearch, Hugging Face. Its dataset card states no license, so it
  is used here for coursework only. The dataset is not redistributed; only a few resized example frames
  appear in `samples/` and `results/`.

No dataset is stored in this repository. `scripts/prepare_data.py` rebuilds everything from the originals.

## Limitations and next steps

* **Small cones.** Train at 960–1280 px or on tiles of the 2880 px images, and train longer
  (12 epochs was the time budget). This is the biggest accuracy lever.
* **Unknown intrinsics** for the dataset images: distances there are illustrative. With a calibrated
  robot camera the method is exact up to the object-height assumption.
* **Unlabelled objects.** BDD images may contain unlabelled cones, and cone-dataset images may
  contain unlabelled stop signs. Both are treated as background (a small source of label noise).
* **Unstructured pruning** gives zeros, not speed: see the optimization section. Real speed-ups need
  channel pruning (e.g. torch-pruning) followed by fine-tuning.
* **TensorRT** (FP16/INT8 engines) is the natural next step on a Jetson.
