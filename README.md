# 🚗 Licence Plate Detection & ALPR System

Real-time Automatic License Plate Recognition (ALPR) system with red light violation detection, built with Ultralytics YOLO and OpenCV. Developed for KMITL PCC.

## Features

- 🔍 Real-time license plate detection from video feeds
- 🚦 Red light violation detection with evidence logging
- 🖥️ Full-screen Tkinter GUI with live video display
- 📸 Timestamped plate image capture and history
- 🔎 Searchable detection history with image preview
- ⚡ Multi-GPU support — NVIDIA (CUDA), AMD (DirectML), CPU
- 🕐 NTP time synchronization for accurate timestamps
- 📦 NCNN model export for edge deployment (Raspberry Pi)

## Requirements

- Python 3.8+
- Webcam or video file input
- GPU recommended (NVIDIA / AMD) or CPU fallback

## Installation

### CPU
```bash
pip install -r requirements_main.txt
pip install ultralytics
```

### NVIDIA GPU (CUDA 12.6)
```bash
pip install -r requirements_nvidia.txt
```

### AMD GPU (DirectML)
```bash
pip install -r requirements_amd.txt
```

## Usage

### Main ALPR System
```bash
python main.py
```
Launches the full-screen GUI. The system requires 4 consecutive detections before capturing a plate to filter false positives.

### Red Light Violation Detection
```bash
python red_light_detector.py
```
Monitors vehicles crossing a configurable stop line during red lights. Logs cropped plate images and full frames with timestamps.

### Test / Validate (Raspberry Pi optimized)
```bash
python test.py
```

### Train Custom Model (NVIDIA GPU)
```bash
python train_nvdia.py
```
Runs a 2-phase tournament training pipeline — audition rounds → championship training — exports to NCNN format for edge deployment for edge deployment.

## Project Structure

```
├── main.py                  # Core ALPR GUI application
├── red_light_detector.py    # Traffic violation detection system
├── test.py                  # Validation script (Raspberry Pi optimized)
├── train_nvdia.py           # NVIDIA GPU model training pipeline
├── yolo26n.pt               # Custom YOLO base weights
├── requirements_main.txt    # CPU dependencies
├── requirements_nvidia.txt  # NVIDIA CUDA 12.6 dependencies
├── requirements_amd.txt     # AMD DirectML dependencies
├── carplate-edit/           # License plate image utilities
└── plate-save/              # Saved detection images and JSON history
```

## Tech Stack

| Component | Library |
|-----------|---------|
| Object Detection | Ultralytics YOLO |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch |
| GUI | Tkinter |
| Edge Inference | NCNN |
| Image Processing | Pillow |

## License

KMITL+KMUTT Student
