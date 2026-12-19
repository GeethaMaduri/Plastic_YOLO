# ♻️ Plastic_YOLO: Real-Time Plastic Waste Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![YOLO](https://img.shields.io/badge/Model-YOLOv8n%20%7C%20YOLOv5n-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-live%20webcam-green)
![Dataset License](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)

A lightweight computer-vision project that detects **plastic waste** (bags and bottles) in images and in a **live webcam feed** using custom-trained YOLO models. The two small "nano" models in this repo are fast enough to run in real time on a laptop CPU and are suitable for edge devices.

---

## ✨ Features

- Real-time plastic detection from a laptop webcam (or any OpenCV-compatible camera)
- Two trained checkpoints included: **YOLOv8n** and **YOLOv5n**
- Bounding boxes with confidence scores drawn live on the video feed
- Adjustable confidence threshold and camera index
- Roboflow-formatted dataset layout (`train / valid / test`) ready for retraining
- Sample test images for quick qualitative checks

---

## 📁 Repository Structure

```
Plastic_YOLO/
├── best.pt                 # YOLOv8n checkpoint (single class: plastic, trained at 416 px)
├── best PLASTIC.pt         # YOLOv5n checkpoint (single class: plastic, trained at 640 px)
├── live_detect.py          # Live webcam detection script
├── data.yaml               # Dataset config (Roboflow export)
├── train/                  # Training images + YOLO-format labels
├── valid/                  # Validation images
├── test/                   # Test images + labels
├── D1/                     # 100 extra sample images
├── pic/                    # Real-world photos for qualitative testing
├── i1.jpg                  # Example image
├── README.dataset.txt      # Dataset source info (Roboflow)
└── README.roboflow.txt     # Roboflow export notes
```

---

## 🧠 Models

| File | Architecture | Classes | Train image size | Use with |
|---|---|---|---|---|
| `best.pt` | YOLOv8n | `plastic` | 416 | `ultralytics` (`live_detect.py` default) |
| `best PLASTIC.pt` | YOLOv5n | `plastic` | 640 | YOLOv5 codebase / `torch.hub` |

> **Note:** `best PLASTIC.pt` was trained with the YOLOv5 repository, so it needs the YOLOv5 code to load. See [Using the YOLOv5 model](#-using-the-yolov5-model).

---

## 🗂️ Dataset

The images come from public **Roboflow Universe** plastic-detection datasets (about 2,400 images across train/valid/test), and the models in this repo were trained on a merged version of them.

- Source (as listed in `data.yaml`): [plastic-detection-3eqca, v15](https://universe.roboflow.com/arpitha-p-kulkarni/plastic-detection-3eqca/dataset/15)
- Source (as listed in `README.dataset.txt`): [plastic-detection-snozo](https://universe.roboflow.com/abraham-william/plastic-detection-snozo)
- Pre-processing: auto-orient, resize to 640×640 (stretch)
- License: **CC BY 4.0**, so please credit the original dataset authors

The `data.yaml` in this repo is the original Roboflow export and lists two classes (`plastic_bag`, `plastic_bottle`). The released checkpoints detect a single merged class, `plastic`.

---

## ⚙️ Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/Plastic_YOLO.git
cd Plastic_YOLO

# 2. (Optional) create a virtual environment
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# 3. Install dependencies
pip install ultralytics opencv-python
```

---

## 🚀 Usage

### Live webcam detection

```bash
python live_detect.py
```

Press **`q`** in the video window to quit.

Settings are at the top of `live_detect.py`:

```python
MODEL_PATH = "best.pt"      # trained model file
CAMERA_INDEX = 0            # 0 = built-in webcam; try 1 or 2 for external cameras
CONFIDENCE_THRESHOLD = 0.6  # lower = more detections (and more false positives)
```

### Detect on a single image or folder

```bash
yolo detect predict model=best.pt source=pic/ conf=0.5 save=True
```

Results are saved to `runs/detect/predict*/`.

### 🔁 Using the YOLOv5 model

```python
import torch

model = torch.hub.load("ultralytics/yolov5", "custom", path="best PLASTIC.pt")
results = model("pic/2.jpg")
results.show()
```

---

## 🏋️ Training / Retraining

Update the paths in `data.yaml` to match your machine, then run, for example:

```bash
yolo detect train data=data.yaml model=yolov8n.pt imgsz=416 epochs=100 batch=16
```

The best weights are saved to `runs/detect/train*/weights/best.pt`.

---

## 📊 Results

<!-- Add your metrics here, e.g. mAP@0.5, precision, recall, and a few annotated output images. -->

_Coming soon: evaluation metrics and annotated example outputs._

---

## 🛣️ Roadmap

- [ ] Add evaluation metrics (mAP, precision, recall) and annotated output samples
- [ ] GPS-tagged detection logging (TM4C123 over serial → CSV)
- [ ] Edge deployment on Jetson Nano with a detection dashboard
- [ ] Split detection into `plastic_bag` / `plastic_bottle` classes

---

## 🙏 Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv5 / YOLOv8
- [Roboflow Universe](https://universe.roboflow.com) and the original dataset authors (CC BY 4.0)
- [OpenCV](https://opencv.org/)

---

## 👩‍💻 Author

**Geetha Maduri**
B.Tech Computer and Communication Engineering, Amrita Vishwa Vidyapeetham, Chennai

---

## 📄 License

Code: MIT License (add a `LICENSE` file to the repo).
Dataset: CC BY 4.0 (see the Roboflow sources above).
