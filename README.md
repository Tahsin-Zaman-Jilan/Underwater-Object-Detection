# Real-Time Underwater Animal Detection on NVIDIA Edge GPUs

**Author:** Tahsin Zaman Jilan  
**Course:** COMP 790 — Independent Study, Spring 2026  
**Institution:** North Carolina A&T State University  
**Advisor:** Dr. Yantian Zha  

---

## Project Overview

This project develops a real-time underwater animal detection system using YOLO11 (Ultralytics) for deployment on NVIDIA Jetson AGX Orin edge hardware. The model detects 7 aquatic species (fish, jellyfish, penguin, puffin, shark, starfish, stingray) from the Roboflow Aquarium Dataset (638 images).

### Key Results

| Metric | Value |
|--------|-------|
| **mAP@50** | **75.6%** |
| **mAP@50-95** | 48.0% |
| **Precision** | 83.6% |
| **Recall** | 72.9% |
| **FPS (P100)** | 82 |
| **Model Size** | 19.2 MB |
| **Total Improvement** | +11.1% (from 64.5% baseline) |

### Training Progression

```
Stage 1: YOLO11n, 10 epochs     → 64.5% mAP@50 (baseline)
Stage 2: YOLO11n, 100 epochs    → 71.7% mAP@50 (+7.2%)
Stage 3: YOLO11s, 100 epochs    → 74.6% mAP@50 (+2.9%)
Stage 4: YOLO11s + Frozen FT    → 75.6% mAP@50 (+1.0%)  ★ Best
```

---

## Repository Structure

```
.
├── README.md
├── notebooks/
│   └── underwater-object-detection.ipynb    # Complete training & experiment code
├── report/
│   ├── underwater_detection_final_report.pdf  # IEEE double-column final report (8 pages)
│   └── report_source.tex                      # LaTeX source
└── slides/
    ├── final_presentation.pptx                # Final presentation slides (13 slides)
    └── final_presentation_Tahsin.pptx         # Presentation (alternate version)
```

---

## Dataset

- **Name:** Roboflow Aquarium Dataset
- **Source:** [Roboflow Universe](https://universe.roboflow.com/brad-dwyer/aquarium-combined)
- **Images:** 638 (Train: 448 / Val: 127 / Test: 63)
- **Classes:** 7 (fish, jellyfish, penguin, puffin, shark, starfish, stingray)
- **Format:** YOLO bounding box annotations
- **Resolution:** 1024×768

### Class Distribution

| Class | Instances | Share |
|-------|-----------|-------|
| Fish | 459 | 45.3% |
| Jellyfish | 155 | 15.3% |
| Penguin | 104 | 10.3% |
| Puffin | 74 | 7.3% |
| Shark | 57 | 5.6% |
| Stingray | 33 | 3.3% |
| Starfish | 27 | 2.7% |

---

## Methodology

### Model: YOLO11s (Ultralytics)
- **Parameters:** 9.43M
- **GFLOPs:** 21.6
- **Pretrained:** MS-COCO (transfer learning)
- **Architecture:** C3k2 backbone + FPN neck + 3-scale detection head

### Training Configuration
- **Optimizer:** SGD (momentum=0.937)
- **Learning Rate:** 0.01 → 0.0001 (cosine annealing)
- **Batch Size:** 16
- **Image Size:** 640×640
- **Epochs:** 100 (early stopping, patience=15)
- **GPU:** Tesla P100-PCIE-16GB (Kaggle)

### Data Augmentation
- Mosaic (p=1.0), HSV jitter, Copy-paste (p=0.1)
- Mixup (p=0.1), Random erasing (p=0.4), Horizontal flip (p=0.5)
- Close mosaic at epoch 90 for final refinement

### Fine-Tuning Experiments
| Experiment | Description | mAP@50 |
|-----------|-------------|--------|
| **A: Frozen Backbone FT (640)** | Freeze 10 layers, LR÷10, no mosaic | **75.6% ★** |
| B: High Resolution (960) | Train at 960×960 | 71.4% |
| C: High-Res + Frozen FT | Combine B + freeze | 72.5% |

**Key Finding:** Frozen backbone refinement outperforms high-resolution training on small datasets.

---

## Per-Class Results (Final Model)

| Class | Baseline mAP@50 | Final mAP@50 | Improvement |
|-------|-----------------|--------------|-------------|
| Puffin | 35.5% | 65.3% | **+29.8%** |
| Starfish | 59.2% | 81.5% | **+22.3%** |
| Penguin | 59.8% | 76.7% | +16.9% |
| Stingray | 73.3% | 88.8% | +15.5% |
| Fish | 73.0% | 83.5% | +10.5% |
| Jellyfish | 87.5% | 94.2% | +6.7% |
| Shark | 63.1% | 75.1% | +12.0% |

---

## Deployment

### Target Hardware
- NVIDIA Jetson AGX Orin
- Projected: 60-80 FPS with TensorRT FP16

### Export Pipeline
```
PyTorch (.pt) → ONNX (.onnx) → TensorRT FP16 (.engine)
```

### ROS 2 Integration
- Subscribes: `/camera/image_raw`
- Publishes: `/detections` (Detection2DArray)
- Publishes: `/detection_image` (annotated visualization)
- Confidence threshold: 0.385 (F1-optimal)

---

## How to Run

### Training (Kaggle)
1. Create a new Kaggle notebook
2. Add dataset: search "Aquarium Data COTS" by slavkoprytula
3. Enable GPU: Settings → Accelerator → GPU P100
4. Upload `notebooks/underwater-object-detection.ipynb`
5. Run All

### Jetson Deployment
```bash
# Convert to TensorRT on Jetson
yolo export model=best.pt format=engine imgsz=640 half=True device=0

# Run inference
python3 detector_node.py --model best.engine --conf 0.385
```

---

## Project Phases

- [x] **Phase 1:** Training & optimization (complete — this submission)
- [ ] **Phase 2:** Edge deployment on Jetson AGX Orin
- [ ] **Phase 3:** Isaac Sim simulation validation

---

## References

1. Redmon et al., "You Only Look Once," CVPR 2016
2. Ultralytics, "YOLO11," 2024
3. Roboflow, "Aquarium Combined Dataset," 2020
4. Li et al., "Generalized Focal Loss," NeurIPS 2020
5. Rauf et al., "Underwater Object Detection Survey," IEEE Access 2023
6. Wang et al., "YOLOv7," CVPR 2023
7. Bochkovskiy et al., "YOLOv4," 2020
8. Lin et al., "Feature Pyramid Networks," CVPR 2017

---

## License

This project is for academic purposes (COMP 790 coursework at NC A&T State University).
