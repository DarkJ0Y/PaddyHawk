<div align="center">

# 🌾🚁 PaddyHawk

### See the disease. Stop. Spray. Only where it's needed.

**An autonomous crop-health monitoring & precision pesticide-spraying drone for rice paddies, powered by on-board Edge AI.**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-4B-C51A4A?logo=raspberrypi&logoColor=white)
![Pixhawk](https://img.shields.io/badge/Pixhawk-2.4.8-1E88E5)
![ArduPilot](https://img.shields.io/badge/ArduCopter-MAVLink-orange)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-ncnn-00FFFF)

*Robotics Lab Project — Department of EEE, Bangladesh University of Engineering and Technology (BUET), Level 4 Term 2*

</div>

---

## 📖 Table of Contents

1. [The Idea](#-the-idea)
2. [How It Works — The Big Picture](#-how-it-works--the-big-picture)
3. [System Architecture](#-system-architecture)
4. [Mission Flow](#-mission-flow)
5. [The AI Brain](#-the-ai-brain)
6. [Flight Control Deep-Dive](#-flight-control-deep-dive)
7. [Hardware & Bill of Materials](#-hardware--bill-of-materials)
8. [Wiring](#-wiring)
9. [Repository Structure](#-repository-structure)
10. [Getting Started](#-getting-started)
11. [Configuration](#%EF%B8%8F-configuration)
12. [Development Journey](#-development-journey)
13. [Safety Notes](#%EF%B8%8F-safety-notes)
14. [Future Work](#-future-work)
15. [Documents & Presentations](#-documents--presentations)

---

## 💡 The Idea

Farmers in Bangladesh — and most of the world — still inspect paddy fields by eye and spray pesticide **uniformly over the whole field**. That means:

- 🐢 **Late detection** — by the time disease is visible to a walking farmer, it has already spread.
- 💸 **Wasted chemicals** — healthy plants get sprayed along with sick ones.
- 🌍 **Environmental damage** — run-off into water, soil and the food chain.
- 👷 **Labour-heavy** — someone has to walk every row.

**PaddyHawk closes the loop between *diagnosis* and *treatment* on a single autonomous platform.** The drone flies over the crop, a neural network running on a Raspberry Pi classifies every camera frame in real time, and the moment a diseased plant is detected the drone **stops, hovers, and sprays only that spot.**

| Conventional | PaddyHawk |
| --- | --- |
| Manual visual inspection | Real-time AI inspection from the air |
| Blanket spraying of the entire field | Spot-spraying only where disease is found |
| Diagnosis and treatment are separate jobs | Detect → decide → spray in one flight |
| No records | Every prediction logged to CSV with timestamp |

---

## 🧭 How It Works — The Big Picture

```mermaid
flowchart LR
    A["📷 Pi Camera<br/>640×480 frames"] --> B["🧠 Raspberry Pi 4B<br/>ResNet18 · ONNX Runtime"]
    B -->|"healthy"| C["➡️ Keep flying forward"]
    B -->|"disease ≥ 75% conf."| D["🛑 Stop & hover"]
    D --> E["💦 GPIO 17 → Relay → 12V pump"]
    E --> F["🛬 Land & log mission"]
    B <-->|"MAVLink over UART"| G["🎛️ Pixhawk 2.4.8<br/>ArduCopter"]
    G --> H["⚙️ 4× ESC + Motors"]
```

The Raspberry Pi is the **mission computer** (the brain): it sees, decides and commands.
The Pixhawk is the **flight controller** (the reflexes): it keeps the drone stable and executes the Pi's commands.

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph PERCEPTION["👁️ Perception"]
        CAM["Pi Camera (picamera2)<br/>or USB webcam fallback"]
    end

    subgraph EDGE["🧠 Edge AI — Raspberry Pi 4B"]
        PRE["Pre-process<br/>resize 224² · RGB · ImageNet norm"]
        ONNX["ONNX Runtime (4 threads)<br/>paddy_model.onnx"]
        DEC["Decision logic<br/>disease ∧ conf ≥ 0.75"]
        LOG["CSV mission log"]
        PRE --> ONNX --> DEC --> LOG
    end

    subgraph FLIGHT["✈️ Flight — Pixhawk 2.4.8 (ArduCopter)"]
        FC["Attitude / altitude control"]
        GPS["Radiolink SE100 GPS"]
        ESC["4× Hornet 20A ESC → DJI 2212 920KV"]
        GPS --> FC --> ESC
    end

    subgraph SPRAY["💦 Precision Spray Unit"]
        REL["Active-LOW relay (GPIO 17)"]
        PUMP["12V diaphragm pump · 3.6 LPM"]
        NOZ["Misting nozzles"]
        REL --> PUMP --> NOZ
    end

    CAM --> PRE
    DEC -- "MAVLink /dev/ttyS0 @ 57600<br/>RC override · GUIDED velocity · LAND" --> FC
    FC -- "Telemetry: altitude, GPS, heartbeat" --> DEC
    DEC -- "pump_on() / pump_off()" --> REL
```

### Software components

| File | Role |
| --- | --- |
| [`src/mission/paddy_mission.py`](src/mission/paddy_mission.py) | ⭐ **Main autonomous mission** — takeoff, forward search, detect, hover-spray, land |
| [`src/inference/drone_inference.py`](src/inference/drone_inference.py) | Stand-alone live disease classifier (no flight) with optional preview window & CSV log |
| [`src/inference/yolo_detection.py`](src/inference/yolo_detection.py) | YOLOv8n object detection on the Pi via **ncnn** (experimental detector path) |
| [`src/tools/motor_control.py`](src/tools/motor_control.py) | Bench motor test using DroneKit (`MAV_CMD_DO_MOTOR_TEST`) |
| [`src/tools/hybrid_control.py`](src/tools/hybrid_control.py) | pymavlink helpers: mode, arm/disarm, per-motor test |
| [`src/label_map.json`](src/label_map.json) | Class-index → disease-name mapping (10 classes) |

---

## 🔄 Mission Flow

The final mission ([`paddy_mission.py`](src/mission/paddy_mission.py)) runs two threads: the **flight thread** (main) and a **detection thread** that continuously classifies frames and raises a shared `disease_detected` flag.

```mermaid
stateDiagram-v2
    [*] --> Init: Load model · open camera · init GPIO
    Init --> Prepare: Connect Pixhawk · request telemetry
    Prepare --> Armed: Disable failsafes · STABILIZE · ARM
    Armed --> TakeOff: 3-phase proportional climb to 1 m
    TakeOff --> Search: Release RC override · GUIDED mode<br/>start detection thread
    Search --> Search: Fly forward 0.5 m/s<br/>(velocity cmd @ 10 Hz)
    Search --> Spray: Disease detected (≥75%)
    Search --> Land: 3 m travelled / timeout
    Spray --> Land: Hover + pump ON for 5 s → pump OFF
    Land --> [*]: Descend → LAND mode → disarm · save CSV
    Search --> Land: Ctrl+C (safe abort)
```

```mermaid
sequenceDiagram
    participant Cam as 📷 Camera
    participant AI as 🧠 Detection thread
    participant Main as 🛫 Mission (main)
    participant PX as 🎛️ Pixhawk
    participant Pump as 💦 Pump

    Main->>PX: ARM, takeoff (RC override throttle)
    Main->>PX: GUIDED + forward velocity (10 Hz)
    loop every 3rd frame
        Cam->>AI: frame
        AI->>AI: ResNet18 → softmax → label, conf
    end
    AI-->>Main: disease_detected = True (e.g. "blast", 91%)
    Main->>PX: stop_movement() — hover
    Main->>Pump: GPIO 17 LOW (relay ON)
    Note over Main,Pump: spray for 5 s, keep sending hover cmd
    Main->>Pump: GPIO 17 HIGH (relay OFF)
    Main->>PX: gradual descent → LAND → DISARM
```

---

## 🧠 The AI Brain

### Dataset
Trained on the **[Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification)** dataset — ~10,400 labelled paddy-leaf images across 10 classes (plus variety and age metadata).

| ID | Class | Spray? |
| :-: | --- | :-: |
| 0 | Bacterial leaf blight | ✅ |
| 1 | Bacterial leaf streak | ✅ |
| 2 | Bacterial panicle blight | ✅ |
| 3 | Blast | ✅ |
| 4 | Brown spot | ✅ |
| 5 | Dead heart | ✅ |
| 6 | Downy mildew | ✅ |
| 7 | Hispa | ✅ |
| 8 | **Normal (healthy)** | ❌ |
| 9 | Tungro | ✅ |

### Model — Multi-task ResNet18 (deployed)
Notebook: [`notebooks/01_resnet18_multitask_disease_classifier.ipynb`](notebooks/01_resnet18_multitask_disease_classifier.ipynb)

```mermaid
flowchart LR
    IN["Image 3×224×224"] --> BB["ResNet18 backbone<br/>(timm, ImageNet-pretrained)"]
    BB --> F["512-d features"]
    F --> H1["🦠 Disease head (10)"]
    F --> H2["🌾 Variety head (10)"]
    F --> H3["📅 Age head (regression)"]
```

- Shared backbone with **three heads** — predicting rice variety and crop age as auxiliary tasks regularises the features learned for the main disease task.
- Loss = `CE(disease) + 0.05·CE(variety) + w_a·MSE(age)`; Adam, lr = 1e-3; best checkpoint saved by validation accuracy.
- Exported to **ONNX** (`models/paddy_model.onnx`) — on the drone only the disease output is used.
- On-device: ONNX Runtime CPU provider, 4 threads, full graph optimisation, warm-up pass before flight; every 3rd frame is classified to keep the control loop responsive.

### Other experiments

| Notebook | Model | Notes |
| --- | --- | --- |
| [`02_squeezenet_baseline_classifier`](notebooks/02_squeezenet_baseline_classifier.ipynb) | SqueezeNet-style CNN (TensorFlow/Keras, 128²) | Lightweight from-scratch baseline (~0.74 M params); ~60 % val. accuracy — motivated the move to a pretrained ResNet18 |
| [`03_yolov8n_detection_training`](notebooks/03_yolov8n_detection_training.ipynb) | YOLOv8n (Ultralytics) | Trained on the YOLO-DP PDT dataset → `best.pt`, exported to **ncnn** for the Pi (`best_ncnn_model.zip`), used by `yolo_detection.py` |

---

## 🎛️ Flight Control Deep-Dive

### Why RC override + GUIDED?
The drone flies with **no RC transmitter switched on**. The mission therefore:

1. **Disables failsafes** over MAVLink (`ARMING_CHECK=0`, `FS_THR_ENABLE=0`, `FS_GCS_ENABLE=0`) and sets `MOT_SPIN_ARM=0.10`, `MOT_SPIN_MIN=0.15`.
2. Takes off in **STABILIZE** using `RC_CHANNELS_OVERRIDE` on the throttle channel, holding roll/pitch/yaw at **1500 (neutral)** — *not* 0, because 0 means "release to RC", which is undefined with no transmitter and makes the Pixhawk reject throttle.
3. **Releases the overrides**, switches to **GUIDED** and streams body-frame velocity set-points (`SET_POSITION_TARGET_LOCAL_NED`, `MAV_FRAME_BODY_OFFSET_NED`) at 10 Hz.
4. Tracks distance travelled from GPS (`GLOBAL_POSITION_INT`) using the haversine formula.

### 3-phase proportional takeoff

```
Phase 1 — Ramp       1100 → 1450 PWM in 10-PWM steps (~3.5 s), motors spin up gently
Phase 2 — P-climb    pwm = 1500 + clamp(120 · (target − alt), ±150),  hard-limited to [1100, 1600]
                     exits after 3 s continuously inside ±0.05 m of target
Phase 3 — Fine hold  pwm = 1500 + clamp(80 · error, ±80),  limited to [1420, 1580], 3 s
```

| Altitude error | Throttle PWM | Behaviour |
| --- | --- | --- |
| 1.0 m below | 1620 → capped 1600 | Strong climb |
| 0.5 m below | 1560 | Gentle climb |
| 0 | 1500 | Hover |
| 0.1 m above | 1488 | Slight descent |

The throttle automatically eases off as the drone approaches the target, preventing overshoot.

### Precision spraying
The relay is **active-LOW**: `GPIO.LOW` = pump ON, `GPIO.HIGH` = pump OFF. The relay is forced OFF at start-up and again in every exit path (`finally:` block), so the pump can never be left running after an abort.

---

## 🔩 Hardware & Bill of Materials

| # | Component | Qty | Price (BDT) |
| :-: | --- | :-: | --: |
| 1 | DJI 2212 920KV brushless motor | 4 | 2,800 |
| 2 | Hornet 20A Mini ESC | 4 | 4,800 |
| 3 | S500 carbon frame | 1 | 5,200 |
| 4 | 14.8 V 5200 mAh 45C 4S LiPo | 1 | 5,900 |
| 5 | RadioLink **Pixhawk 2.4.8** flight controller | 1 | 13,900 |
| 6 | Radiolink **SE100 GPS** | 1 | 3,800 |
| 7 | **Raspberry Pi 4B** (mission computer) | 1 | 14,500 |
| 8 | FlySky FS-i6X transmitter (manual backup) | 1 | 5,900 |
| 9 | 12 V 2.5 A diaphragm pump, 87 PSI, 3.6 LPM | 1 | 545 |
| 10 | Misting/fogging spray nozzle with filter (6 mm) | 3 | 300 |
| 11 | 1045 self-locking propellers | 3 sets | 800 |
| 12 | HotRC A400 3S/4S LiPo charger | 1 | 1,650 |
| 13 | Wiring, connectors, heat-shrink, tape, velcro, cell checker | — | 935 |
| | **Total** | | **≈ 61,450** |

Plus: Pi Camera module and a 5 V active-LOW relay module.

---

## 🔌 Wiring

```
┌──────────────────┐   UART (TX/RX/GND)   ┌──────────────────┐
│  Raspberry Pi 4B │◀────────────────────▶│  Pixhawk 2.4.8   │──▶ 4× ESC ──▶ 4× Motor
│                  │  /dev/ttyS0 @ 57600  │  TELEM2          │
│  CSI ◀── Pi Cam  │                      │  GPS ◀── SE100   │
│                  │                      └──────────────────┘
│  GPIO17 ─────────┼──▶ Relay IN (active LOW)
│  5V / GND ───────┼──▶ Relay VCC / GND
└──────────────────┘        │
                     Relay COM/NO ──▶ 12V pump ──▶ nozzles
```

> Enable the Pi's hardware UART (`sudo raspi-config` → Interface → Serial: login shell **No**, hardware **Yes**) and set the Pixhawk's TELEM port baud to 57600.

---

## 📁 Repository Structure

```
PaddyHawk/
├── src/
│   ├── mission/
│   │   └── paddy_mission.py        ⭐ final autonomous detect-and-spray mission
│   ├── inference/
│   │   ├── drone_inference.py      live classification only (no flight)
│   │   └── yolo_detection.py       YOLOv8n + ncnn detector
│   ├── tools/
│   │   ├── motor_control.py        DroneKit motor bench test
│   │   └── hybrid_control.py       pymavlink arm/mode/motor helpers
│   └── label_map.json              class id → disease name
├── models/                         trained weights (see models/README.md)
│   ├── paddy_model.onnx            deployed classifier
│   ├── best_model.pth              PyTorch checkpoint (ResNet18 multi-task)
│   ├── best.pt                     YOLOv8n weights
│   └── best_ncnn_model.zip         YOLOv8n exported to ncnn
├── notebooks/                      model training (Kaggle)
├── archive/mission_iterations/     v01 → v09: how the mission script evolved
├── docs/
│   ├── reports/                    proposal + system design report
│   ├── presentations/              proposal + final presentation slides
│   └── assets/                     images
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Prepare the Raspberry Pi

```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv python3-picamera2 libopenblas-dev
python3 -m venv --system-site-packages ~/dronepaddy_env
source ~/dronepaddy_env/bin/activate
pip install -r requirements.txt
```

### 2. Copy the files to the Pi

The mission script expects the model and label map in `/home/raspberrypi/dronepaddy_env/`:

```powershell
scp src/mission/paddy_mission.py src/label_map.json models/paddy_model.onnx `
    raspberrypi@<pi-hostname>:/home/raspberrypi/dronepaddy_env/
```

### 3. Test step-by-step (props OFF!)

```bash
# a) Does the AI work? (live camera classification, no flight)
python3 drone_inference.py --display --save-log --confidence 0.7

# b) Do the motors respond?  (motor_control.py / hybrid_control.py)
python3 motor_control.py

# c) Full mission
python3 paddy_mission.py
```

Press **Ctrl+C** at any time — the script turns the pump off, releases overrides, lands and disarms.

### 4. Output
Every run writes `mission_YYYYMMDD_HHMMSS.csv`:

```
timestamp,label,confidence,status
14:02:11,normal,0.9312,OK
14:02:12,blast,0.9107,DISEASE
```

---

## ⚙️ Configuration

All tunables live at the top of [`paddy_mission.py`](src/mission/paddy_mission.py):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `SERIAL_PORT` / `BAUD_RATE` | `/dev/ttyS0` / `57600` | Pi ↔ Pixhawk link |
| `TAKEOFF_ALT` | `1.0` m | Target hover altitude |
| `FORWARD_DISTANCE` | `3.0` m | Search leg length |
| `FORWARD_SPEED` | `0.5` m/s | Search speed |
| `CONFIDENCE_MIN` | `0.75` | Minimum confidence to trigger spraying |
| `SPRAY_DURATION` | `5.0` s | Pump-on time per target |
| `FRAME_SKIP` | `3` | Classify every Nth frame |
| `RELAY_PIN` | `17` (BCM) | Pump relay pin |
| `PWM_TAKEOFF` / `PWM_HOVER` / `PWM_LAND` | `1600` / `1500` / `1300` | Throttle PWM levels |

---

## 🧪 Development Journey

The mission script went through ten iterations of real bench and flight testing. Each earlier version is kept in [`archive/mission_iterations/`](archive/mission_iterations/) — see its [README](archive/mission_iterations/README.md) for the full changelog. Highlights:

- **v01–v02** — first end-to-end loop: arm → takeoff → detect → spray.
- **v03** — failsafes disabled via MAVLink; altitude read from `GLOBAL_POSITION_INT`.
- **v04–v05** — hover-in-place while spraying; support for active-LOW relay.
- **v06** — GUIDED-mode takeoff experiment.
- **v07–v08** — fixed-distance (3 m) forward leg then land; 80 % throttle test for the 20 A ESCs.
- **v09** — 🔑 key fix: neutral (1500) RC override instead of 0, telemetry stream requests, `COMMAND_ACK` check for arming.
- **v10 (final)** — 3-phase proportional takeoff controller for smooth, overshoot-free climbs.

---

## ⚠️ Safety Notes

- **Always remove propellers for bench tests.**
- The mission **disables ArduPilot arming checks and RC/GCS failsafes** so it can fly without a transmitter. Only fly in an open, controlled area, at low altitude, with a person ready to cut power.
- Check LiPo voltage before each flight; the 20 A ESCs limit the safe maximum throttle.
- Use water, not real pesticide, during testing.

---

## 🔭 Future Work

- Multispectral camera + NDVI for pre-symptomatic stress detection
- RTK-GPS and lawn-mower survey patterns over a full field
- Per-nozzle targeting with variable dose based on disease type & severity
- Geo-tagged treatment maps pushed to a Farm Management System dashboard
- Obstacle avoidance and terrain following
- Model quantisation (INT8) for higher FPS on the Pi

---

## 📚 Documents & Presentations

| Document | Link |
| --- | --- |
| Project proposal | [PDF](docs/reports/project_proposal.pdf) |
| System design report | [PDF](docs/reports/system_design_report.pdf) · [DOCX](docs/reports/system_design_report.docx) |
| Proposal presentation | [PPTX](docs/presentations/proposal_presentation.pptx) |
| Final presentation (BUET EEE) | [PPTX](docs/presentations/final_presentation_BUET_EEE.pptx) |

---

<div align="center">

**Built at BUET 🇧🇩 — for smarter, cleaner farming.**

</div>
