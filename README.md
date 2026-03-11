# AUV TEKNOFEST - Autonomous Underwater Vehicle

A complete autonomous underwater vehicle (AUV) system developed for the **TEKNOFEST Autonomous Underwater Vehicle Competition**.

## 📋 Project Structure

```
AUV_TEKNOFEST/
├── Object-Detection-Test/      # Object and cable detection models
│   ├── cable.py               # Cable tracking algorithm
│   ├── objectMain.py          # Main object detection code
│   ├── Model/                 # Trained YOLOv8 models
│   │   ├── 45epoc.pt         # Model trained for 45 epochs
│   │   ├── best.pt           # Best performing model
│   │   ├── last.pt           # Latest trained model
│   │   └── yolov8n.pt        # YOLOv8 Nano pre-trained model
│   └── Test/                  # Test files
│
└── simulation/                 # Simulation environments
    ├── cabletracking.py       # Cable tracking simulation
    ├── hardware.py            # Hardware simulation
    ├── treasurehuntsim.py     # Treasure hunt simulation
    ├── underwater.py          # Underwater environment simulation
    └── webots_simulations/    # Webots simulation worlds
        ├── webots_buoy/       # Buoy simulation environment
        └── webots_CableTrack/ # Cable tracking simulation
```

## 🎯 Key Components

### 1. **Object Detection**

- Real-time object detection based on **YOLOv8**
- Cable detection and tracking
- Multiple model checkpoints (45 epoch, best, last)
- Files: `Object-Detection-Test/cable.py`, `objectMain.py`

### 2. **Simulation Environment (Webots)**

- **webots_buoy**: Buoy simulation and person counting
- **webots_CableTrack**: Cable tracking simulation
- AUV and pipe/buoy controllers
- GUI integration

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- YOLOv8
- Webots (for simulations)
- Required Python packages (see requirements in respective modules)

### Running Object Detection

```bash
cd Object-Detection-Test
python objectMain.py          # Run main object detection
python cable.py               # Run cable tracking
```

### Running Simulations

```bash
cd simulation/webots_simulations
# Open Webots and load the simulation worlds
# Or run simulations via Python controllers
```

## 📦 Dependencies

- **YOLOv8**: Object detection framework
- **Webots**: Robotics simulation platform
- **Python 3.x**: Programming language
- **Git LFS**: Large file storage for model files (\*.pt)

## ℹ️ Notes

- Large model files (\*.pt) are managed with Git LFS to comply with GitHub's file size limits
- Configure Git LFS before cloning if you plan to work with model files
- All .pt files are automatically tracked by `.gitattributes`

---

**Last Updated**: March 11, 2026  
**Repository**: https://github.com/buraksanlilar/IUE_AUV
