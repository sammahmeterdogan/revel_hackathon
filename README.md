
---

# 🚀 **REVEL KITTI Dataset Generation & YOLOv10 Pipeline**  
### *NVIDIA Omniverse & ROS 2 Integrated Synthetic Data Training System*  
> LycheeAI x REVEL Hackathon Project — End-to-End Automation for Industrial Object Detection

---

## 🔍 Introduction: Why This Pipeline?

In robotics, collecting real-world data is not only expensive but also potentially hazardous — especially for delicate tasks like Pick & Place. As NVIDIA’s [Synthetic Data Best Practices](https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/syntheticdata_best_practices.html) document emphasizes:

> _“Synthetic data enables safe, scalable, and controlled training of perception models — a critical advantage in robotics.”_

This pipeline adheres strictly to that philosophy:  
✅ **Controlled variation**: Objects are fixed, only camera and lighting change → scene integrity preserved.  
✅ **Industry-standard output**: KITTI → YOLO conversion compatible with Ultralytics and NVIDIA TAO.  
✅ **GPU-accelerated**: CUDA + TensorRT support for low-latency inference.  
✅ **ROS 2 integration**: Directly connectable to real robotic systems.

---

## 🧩 Pipeline Overview (5 Steps)

Each step depends on the previous one. If an error occurs, rerun the exact same command — no alternatives suggested. The system is optimized considering hackathon time constraints and resource limits.

---

## ✅ 1. Isaac Sim KITTI Dataset Generation (Train/Val Split)

### ⚙️ Why These Settings?

- `Semantics.class=<label>` annotation enables NVIDIA Replicator’s automatic bounding box generation — refer to [Replicator Semantic Annotation Guide](https://docs.omniverse.nvidia.com/prod_extensions/prod_extensions/ext_replicator/semantics.html).
- Camera jitter is limited to position and orientation → preserves physical scene coherence.
- Light randomization (`dome` + `sphere`) introduces natural shadow and reflection variations — boosts model robustness against illumination changes ([Isaac Sim Lighting Best Practices](https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/lighting_best_practices.html)).

### 📜 Script (Isaac Sim Script Editor)

```python
# === REVEL → KITTI dataset (train/val), safe jitter (objects fixed) ===
import omni.replicator.core as rep, os
from pathlib import Path

USER     = os.getenv("USER")
OUT_ROOT = Path(f"/home/{USER}/datasets/revel_kitti")  # Output directory
RES      = (1280, 720)                                 # Image resolution — HD standard
N_TOTAL  = 6000                                        # Total frames
SPLIT    = 0.9                                         # Train ratio (90%)
N_TRAIN  = int(N_TOTAL * SPLIT)
N_VAL    = N_TOTAL - N_TRAIN

# 1) Target: All prims with Semantics.class annotation
targets = rep.get.prims(semantics=[('class','*')])
assert targets, "ERROR: No 'Semantics.class' found on any object. Add to Root Xform!"

# 2) Camera + Render Product — FOV and viewpoint near human eye level
cam = rep.create.camera(position=(0,1.6,2.2), look_at=(0,0.6,0), focal_length=24.0)
rp  = rep.create.render_product(cam, RES)

# 3) ONLY randomize light & camera — NO object movement!
def jitter():
    # Dome light: ambient illumination — randomize temp & intensity
    rep.randomizer.light(light_type='dome',
                         intensity=rep.distribution.uniform(800, 3000),
                         temperature=rep.distribution.uniform(4500, 8500))
    # Sphere light: directional spot effects — random pos & count
    rep.create.light(light_type='sphere',
                     intensity=rep.distribution.uniform(1000, 4000),
                     position =rep.distribution.uniform((-2,2,-2),(2,4,2)),
                     temperature=rep.distribution.uniform(3000, 9000),
                     count    =rep.distribution.choice([1,2,3]))
    # Slightly perturb camera — focus on objects
    with cam:
        rep.modify.pose(
            position=rep.distribution.uniform((-1.5,1.2,-1.5),(1.5,2.2,1.5)),  # +/- 1.5m lateral
            look_at =rep.distribution.choice(targets)                          # Look at random object
        )

rep.randomizer.register(jitter)  # Register randomizer

writer = rep.WriterRegistry.get("KittiWriter")  # Standard KITTI format

def run_split(out_dir, frames):
    writer.initialize(output_dir=str(out_dir))   # Set output path
    writer.attach([rp])                          # Attach render product
    print(f"[RUN] {out_dir}  frames={frames}")
    rep.orchestrator.run(num_frames=frames)      # Generate frames

# Produce train and val sets separately
run_split(OUT_ROOT / "train", N_TRAIN)
run_split(OUT_ROOT / "val",   N_VAL)
print(f"[DONE] KITTI dataset ready → {OUT_ROOT}")
```

### 🔎 Verification (Terminal)

```bash
ls ~/datasets/revel_kitti/train/rgb_*.png | head -5
ls ~/datasets/revel_kitti/train/label_*.txt | head -5
echo "Train: $(find ~/datasets/revel_kitti/train -name "*.png" | wc -l) images"
echo "Val: $(find ~/datasets/revel_kitti/val -name "*.png" | wc -l) images"
```

> ✅ Expected: `train/` → 5400 images + labels, `val/` → 600 images + labels.  
> ⚠️ If label files are empty → Check `Semantics` tags in Isaac Sim are correctly assigned.

---

## 🔄 2. KITTI → YOLO Format Conversion

### ⚙️ Why This Conversion?

KITTI format is designed for 3D detection and has different class & coordinate structures. YOLO format uses normalized 2D bounding boxes `(class_id center_x center_y width height)` — directly consumable by Ultralytics training. NVIDIA TAO Toolkit also expects this format.

### 📜 Script (`kitti2yolo.py`)

```python
import os, cv2, shutil

KITTI_ROOT = os.path.expanduser("~/datasets/revel_kitti")
YOLO_ROOT  = os.path.expanduser("~/datasets/revel_yolo")
CLASSES_TXT= os.path.expanduser("~/classes.txt")  # One class name per line
IMG_EXT    = (".png", ".jpg", ".jpeg")

# Load class names and map to IDs
classes = [l.strip() for l in open(CLASSES_TXT) if l.strip()]
name2id = {n:i for i,n in enumerate(classes)}  # "bottle" → 0, "can" → 1, ...

def find_label_for(stem, search_dir):
    """Find KITTI label file — usually in same dir"""
    for root, _, files in os.walk(search_dir):
        if stem + ".txt" in files:
            return os.path.join(root, stem + ".txt")
    return None

def convert_split(split):
    split_dir = os.path.join(KITTI_ROOT, split)
    out_img = os.path.join(YOLO_ROOT, "images", split)
    out_lbl = os.path.join(YOLO_ROOT, "labels", split)
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    for root, _, files in os.walk(split_dir):
        for fn in files:
            if not fn.lower().endswith(IMG_EXT):
                continue
            img_path = os.path.join(root, fn)
            stem = os.path.splitext(fn)[0]
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]  # Image dimensions for normalization

            lab_path = find_label_for(stem, split_dir)
            yolo_lines = []
            if lab_path and os.path.exists(lab_path):
                with open(lab_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 8:
                            continue
                        cls_name = parts[0]  # Class name (e.g., "bottle")
                        try:
                            # KITTI bbox format: xmin, ymin, xmax, ymax (pixels)
                            xmin, ymin, xmax, ymax = map(float, parts[4:8])
                        except:
                            # Fallback: extract numeric values
                            nums = [float(p) for p in parts if p.replace('.','',1).isdigit()]
                            if len(nums) >= 4:
                                xmin, ymin, xmax, ymax = nums[:4]
                            else:
                                continue
                        # Normalize: center x,y and width/height ratios
                        cx = (xmin + xmax) / 2.0 / w
                        cy = (ymin + ymax) / 2.0 / h
                        bw = (xmax - xmin) / w
                        bh = (ymax - ymin) / h
                        cid = name2id.get(cls_name)
                        # Valid class and bbox size? Append
                        if cid is not None and 0 < bw <= 1 and 0 < bh <= 1:
                            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            # Copy image and write YOLO label
            dst_img = os.path.join(out_img, fn)
            shutil.copy2(img_path, dst_img)
            with open(os.path.join(out_lbl, stem + ".txt"), "w") as f:
                f.write("\n".join(yolo_lines))

# Convert both train and val
for sp in ("train","val"):
    convert_split(sp)

print(f"✅ YOLO dataset ready → {YOLO_ROOT}")
```

### ▶️ Execution

```bash
python3 kitti2yolo.py
```

> ✅ Output: `~/datasets/revel_yolo/images/train`, `labels/train`, `images/val`, `labels/val` created.

---

## 📄 3. Ultralytics YAML Configuration File Generation

### ⚙️ Why YAML?

Ultralytics reads data paths, train/val splits, and class mappings from `dataset.yaml`. Dynamic generation prevents manual class list errors.

### 📜 Bash Command

```bash
DATA_ROOT=~/datasets/revel_yolo
YAML_PATH=~/revel_dataset.yaml
{
  echo "path: $DATA_ROOT"          # Root data directory
  echo "train: images/train"       # Train image path (relative to path)
  echo "val: images/val"           # Val image path
  echo "names:"                    # Class names → ID map
  nl -v 0 -ba ~/classes.txt | awk '{printf("  %d: %s\n",$1-1,$2)}'  # Zero-indexed
} > "$YAML_PATH"

echo "✅ YAML file created:"
cat "$YAML_PATH"
```

> ✅ Example output:
> ```yaml
> path: /home/user/datasets/revel_yolo
> train: images/train
> val: images/val
> names:
>   0: bottle
>   1: can
>   2: box
> ```

---

## 🧠 4. Ultralytics YOLOv10-L Training

### ⚙️ Why YOLOv10-L? Why These Params?

- **YOLOv10-L**: High accuracy + reasonable speed tradeoff — see [Ultralytics YOLOv10 Docs](https://docs.ultralytics.com/models/yolov10/).
- `imgsz=960`: Optimal downsampled size for 1280x720 inputs.
- `mosaic=1`: Multi-image mixing — critical for data augmentation.
- `cos_lr=1`: Cosine learning rate scheduler — reduces overfitting.
- `patience=20`: Early stopping — halt if val mAP doesn’t improve for 20 epochs.

### 📦 Dependencies (One-time)

```bash
source /opt/ros/jazzy/setup.bash
sudo apt install -y ros-jazzy-vision-msgs ros-jazzy-cv-bridge ros-jazzy-image-transport python3-colcon-common-extensions
python3 -m pip install --upgrade ultralytics "torch>=2.4" torchvision opencv-python --break-system-packages
python3 -m pip install "numpy==1.26.4" --break-system-packages  # Ultralytics compatibility
```

### 🏋️ Training

```bash
yolo detect train \
  model=yolov10l.pt \
  data=~/revel_dataset.yaml \
  epochs=100 \
  imgsz=960 \
  batch=16 \
  device=0 \
  project=revel_hackathon \
  name=y10l_revel \
  mosaic=1 \
  hsv=1 \          # Hue-Saturation-Value augmentation
  cos_lr=1 \       # Cosine LR scheduler
  patience=20      # Early stopping
```

### 📊 Validation

```bash
yolo detect val \
  model=runs/detect/revel_hackathon_y10l_revel/weights/best.pt \
  data=~/revel_dataset.yaml \
  imgsz=960
```

### ⚡ Optional: TensorRT Export (Real-time Inference)

```bash
yolo export \
  model=runs/detect/revel_hackathon_y10l_revel/weights/best.pt \
  format=engine \    # TensorRT Engine (.engine)
  device=0
```

> ✅ Output: `best.engine` — ready for low-latency inference on NVIDIA Jetson or RTX systems.

---

## 🤖 5. ROS2 Node for Real-time Detector Integration

### ⚙️ Why This Node?

The trained model must integrate not just offline but into a live robotics pipeline. This node:

- Subscribes to `/rgb` topic for images.
- Runs YOLOv10 detection.
- Publishes annotated images to `/yolo/annotated`.
- Publishes detections as `vision_msgs/Detection2DArray` on `/yolo/detections` — standard format for NVIDIA Isaac ROS.

### ▶️ Launch

```bash
source ~/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

ros2 launch yolo_detector yolo.launch.py \
  image_topic:=/rgb \
  device:=cuda:0 \
  model:=/home/$USER/runs/detect/revel_hackathon_y10l_revel/weights/best.pt
```

### 🖥️ RViz Monitoring

1. Launch RViz:
   ```bash
   rviz2
   ```
2. Add → **Image** → Topic: `/yolo/annotated`
3. Terminal: Inspect detection messages:
   ```bash
   ros2 topic echo /yolo/detections -n 1
   ```

> ✅ Message type: `vision_msgs/Detection2DArray` — each Detection2D contains `bbox.center`, `bbox.size`, `results[].id`, `results[].score`.

---

## 🏁 Conclusion: End-to-End Pipeline Complete

| Step | Technology | Output | NVIDIA Reference |
|------|-----------|-------|-----------------|
| 1 | Isaac Sim 5.0 + Replicator | 6000 frame KITTI dataset | [Synthetic Data Best Practices](https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/syntheticdata_best_practices.html) |
| 2 | Python Script | YOLO format dataset | Ultralytics Docs |
| 3 | Bash + YAML | `dataset.yaml` | Ultralytics Config Guide |
| 4 | Ultralytics YOLOv10-L | `best.pt` + `best.engine` | [YOLOv10 Docs](https://docs.ultralytics.com/models/yolov10/) |
| 5 | ROS 2 Jazzy | Real-time detector node | [Isaac ROS Vision Msgs](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_common) |

---

## 💡 Notes & Tips

- **Error?** → Rerun the exact command. Pipeline is idempotent by design.
- **Poor Data Quality?** → Increase light & camera jitter ranges in Isaac Sim.
- **Model Overfitting?** → Reduce `epochs`, boost `augment` params.
- **ROS2 Node Fails?** → Verify `cv_bridge` and `vision_msgs` packages are installed.

---

## 📌 License & Attribution

This pipeline is developed in full compliance with official documentation from NVIDIA Omniverse, Ultralytics, and ROS 2 ecosystems. For commercial use, refer to respective licenses.

> Prepared by: Şamma ERDOĞAN  
> LycheeAI x REVEL Hackathon — September 2025

--- 

