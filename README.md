# SHODH — Smart Habitat Obstacle and Data Harvester (Neon AI Edition)

**SHODH (Smart Habitat Obstacle and Data Harvester)** is an autonomous 4WD field-inspection and environmental sampling rover powered by a **Raspberry Pi 5** and **Arduino Uno**. It fuses **MobileNet-SSD deep learning object detection** with **LAB-space pothole segmentation**, projects exact-size hazards onto a calibrated `480×480` top-down 2D occupancy map, navigates nose-to-pin via anti-flicker **A\*** path planning, harvests soil moisture and air-quality telemetry, operates a **4-DOF robotic collection arm**, and streams a **Neon High-Contrast Mission Control Dashboard** locally and over the cloud.

---

## Problem Statement & Motivation
Inspecting disaster-struck structures, industrial zones, agricultural fields, or planetary-analog habitats exposes human operators to hazardous gases, unstable terrain, and hidden ground depressions. Conventional low-cost rovers rely solely on single-point ultrasonic distance sensors, which cannot differentiate between flat floor tile patterns, solid 3D obstacles, and negative drop-offs (potholes/craters), and are typically restricted to local line-of-sight operation.

**SHODH** solves this by combining bird's-eye computer vision, edge neural inference, deterministic path planning, automated subsurface probing, and encrypted cloud tunneling into a self-contained headless rover platform.

---

## Core Capabilities & Technical Innovations

* **Hybrid Edge AI + LAB Pothole Vision (`SSD-AI` + LAB Fusion):**
  * Runs a pretrained **MobileNet-SSD** neural network on OpenCV DNN (`300×300` input) to classify real-world obstacles (`CHAIR`, `BOTTLE`, `PERSON`, `TABLE`, `SOFA`, `PLANT`, `TV`, etc.) and projects their ground footprints onto the 2D map via perspective homography.
  * Runs parallel **median-filtered LAB luminance and chroma segmentation** (`5×5` median blur + `7×7` morphological opening + inscribed distance-transform filtering) to detect negative ground depressions (`HOLE`) while rejecting floor tile grout seams and surface reflections.
* **Real-Time 2D Top-Down Occupancy Mapping:**
  * Applies Inverse Perspective Mapping (IPM) to warp the forward `640×480` USB webcam feed into a calibrated `480×480` bird's-eye ground plane with three live display modes: **2D Neon Map**, **Pure Radar**, and **AI Cam** (with real-time bounding boxes and confidence percentages).
* **Zero Double-Inflation & Anti-Flicker Nose-to-Pin A\* Navigation:**
  * Maps every detected obstacle and pothole at its **exact physical bounding box** (`pad = 0`) and applies a single rover-half-width Configuration-Space (C-Space) clearance (`11 px` on the `240×240` planning grid / `22 px` on the `480×480` map), preventing artificial double-distance blockages.
  * Stabilizes detections with multi-frame Intersection-over-Union (IoU) tracking (`0.78/0.22` box smoothing) and prevents left/right path flip-flopping using **path-continuity hysteresis** and a low-pass differential-drive pure-pursuit steering controller originating directly from the rover's front nose `(240, 352)`.
* **Environmental Data Harvesting & 4-DOF Manipulation:**
  * Deploys a servo-actuated capacitive **soil moisture probe** into the terrain, logs **MQ-series gas concentration**, generates timestamped field reports, and manipulates a **PCA9685-driven 4-DOF robotic arm** with a specimen collection basket.
* **Headless Auto-Boot & Cloud Mission Control (`Live Rover` + `Demo Simulator`):**
  * Starts automatically on Raspberry Pi 5 power-on via Linux `systemd` (`rover.service`) on ports `80` and `5000` with CORS enabled.
  * Exposes live video and control APIs over public HTTPS via **Cloudflare Tunnel** (`rover-cloud.service`) to a standalone cloud frontend (`frontend/index.html`) that also includes a built-in **Interactive HTML5 Demo Simulator** when hardware is powered off.

---

## System Architecture

```text
+-----------------------------------------------------------------------------------+
|                        CLOUD & OPERATOR LAYER (Browser / Vercel)                  |
|   frontend/index.html  --->  [Live Rover Mode (HTTPS)]  OR  [Demo Simulator]      |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS / CORS (Cloudflare Tunnel)
                                          v
+-----------------------------------------------------------------------------------+
|                     EDGE COMPUTE LAYER (Raspberry Pi 5 — rover.py)                |
|  +-----------------------+    +------------------------+    +------------------+  |
|  |   USB Camera Thread   |--->| Hybrid Vision & AI     |--->| Nose-to-Pin A*   |  |
|  |  (640x480 MJPG V4L2)  |    | MobileNet-SSD + LAB    |    | Pure-Pursuit     |  |
|  +-----------------------+    +------------------------+    +--------+---------+  |
|                                                                      |            |
|  +-----------------------+    +------------------------+             |            |
|  | Dual-Port Flask Server|<---| 480x480 Neon 2D Mapper |<------------+            |
|  | (Ports 80 & 5000)     |    | & IoU Hazard Tracker   |                          |
|  +-----------------------+    +------------------------+                          |
+-----------------------------------------+-----------------------------------------+
                                          | USB Serial (115200 baud JSON / ASCII)
                                          v
+-----------------------------------------------------------------------------------+
|               REAL-TIME EMBEDDED LAYER (Arduino Uno — rover_uno.ino)              |
|  +-----------------------+    +------------------------+    +------------------+  |
|  | L298N 4WD Motor Driver|    | Ultrasonic Safety Stop |    | PCA9685 16-Ch    |  |
|  | Differential & Pivot  |    | + MQ Gas & Soil Probe  |    | 4-DOF Arm Servos |  |
|  +-----------------------+    +------------------------+    +------------------+  |
+-----------------------------------------------------------------------------------+
```

---

## Hardware Pinout & Wiring Reference

### Arduino Uno Connections (`firmware/rover_uno.ino`)

| Subsystem | Pin / Bus | Signal | Function |
| :--- | :--- | :--- | :--- |
| **L298N Left Motors** | `D5` (PWM), `D2`, `D3` | `ENA`, `IN1`, `IN2` | Left drivetrain speed & direction |
| **L298N Right Motors** | `D6` (PWM), `D4`, `D7` | `ENB`, `IN3`, `IN4` | Right drivetrain speed & direction |
| **Front Ultrasonic** | `D8`, `D9` | `TRIG_F`, `ECHO_F` | Hardware emergency obstacle stop (`< 22 cm`) |
| **Left Ultrasonic** | `D10`, `D11` | `TRIG_L`, `ECHO_L` | Left clearance sensing |
| **Right Ultrasonic** | `D12`, `D13` | `TRIG_R`, `ECHO_R` | Right clearance sensing |
| **MQ Gas Sensor** | `A0` | `PIN_GAS` | Analog air-quality / hazardous gas level (`0–100%`) |
| **Soil Moisture Sensor** | `A1` | `PIN_SOIL` | Capacitive subsurface soil moisture (`0–100%`) |
| **Soil Probe Servo** | `A2` | `PIN_PROBE` | Lowers (`125°`) and retracts (`30°`) soil probe |
| **PCA9685 Servo Shield** | `A4` (`SDA`), `A5` (`SCL`) | I2C (`50 Hz`) | Drives 4-DOF arm: `CH0` Base, `CH1` Lower, `CH2` Upper, `CH3` Claw |

---

## Communication Protocols

### 1. Raspberry Pi 5 ↔ Arduino Uno Serial Protocol (`115200` baud)
* **Pi 5 → Arduino Commands (Newline-terminated ASCII):**
  * `D,<steer>,<speed>` — Differential drive (`steer`: `-45.0` to `45.0` deg, `speed`: `0.0` to `1.0`; executes high-torque skid pivot when `|steer/45| > 0.85`).
  * `S` — Stop all drive motors immediately.
  * `K` / `R` — Engage Emergency Killswitch (`K`) or Re-Arm drivetrain (`R`).
  * `M` / `U` — Drop soil moisture probe (`M`) or lift soil probe (`U`).
  * `A,<joint>,<delta>` — Adjust 4-DOF arm joint (`B`, `L`, `U`, `C`) by `delta` degrees.
  * `H` — Return 4-DOF arm to home position (`Base 90°`, `Lower 90°`, `Upper 90°`, `Claw 45°`).
* **Arduino → Pi 5 Telemetry (`150 ms` JSON stream):**
  ```json
  {"gas_raw":210,"gas_pct":14,"soil_raw":640,"soil_pct":47,"obs":0,"probe":"UP","killed":0}
  ```

### 2. Web & Cloud REST API (`rover.py`)
* `GET /` — Serves the built-in Neon AI control dashboard.
* `GET /video_feed` — Streams live `multipart/x-mixed-replace` JPEG frames (`480×480` 2D map or AI camera view).
* `GET /api/status` — Returns JSON state (`state`, `cam`, `ai`, `ai_labels`, `serial`, `telem`, `report`).
* `POST /api/cmd` — Accepts JSON commands (`drive`, `kill`, `rearm`, `stop`, `auto`, `target`, `sens`, `mode`, `probe_down`, `probe_up`, `arm`, `arm_home`).

---

## Repository Structure

```text
shodh-rover-neon-ai/
├── rover.py                     # Raspberry Pi 5 MobileNet-SSD AI, 2D mapper, A* planner & Flask server
├── requirements.txt             # Python dependencies
├── vercel.json                  # Zero-config Vercel frontend routing configuration
├── README.md                    # Complete project documentation & deployment guide
├── .gitignore                   # Python, OS, and large model weight exclusions
├── frontend/
│   └── index.html               # Standalone Neon AI Mission Control (Live Rover + Demo Simulator)
├── firmware/
│   └── rover_uno.ino            # Arduino Uno motor, ultrasonic, gas/soil & 4-DOF arm firmware
├── scripts/
│   └── setup_pi5.sh             # One-command Raspberry Pi 5 installer & MobileNet-SSD downloader
└── systemd/
    ├── rover.service            # Headless Linux auto-boot service (ports 80 & 5000)
    └── rover-cloud.service      # Cloudflare Tunnel auto-boot HTTPS service
```

---

## Quick Start

### 1. Deploy the Cloud Frontend (Vercel — 1 Click)
1. Push this repository to GitHub.
2. Open [vercel.com/new](https://vercel.com/new), import your **`shodh-rover`** repository, and click **Deploy** (`vercel.json` automatically routes `/` to `frontend/index.html`).
3. Open your live Vercel URL:
   * Click **DEMO MODE** at any time to test interactive 2D map pin-routing, obstacle avoidance, soil sampling, and 4-DOF arm controls directly in the browser without hardware connected.
   * Paste your Raspberry Pi's Cloudflare Tunnel URL (`https://xxxx.trycloudflare.com`) into the top connection bar and click **CONNECT LIVE** to control the physical rover from anywhere.
   * *Direct Auto-Connect Link:* Append `?api=https://xxxx.trycloudflare.com` to your Vercel URL to connect automatically on page load.

### 2. Flash the Arduino Uno Firmware
1. Open `firmware/rover_uno.ino` in the Arduino IDE.
2. Install **Adafruit PWM Servo Driver Library** via **Sketch → Include Library → Manage Libraries**.
3. Select **Arduino Uno** and its serial port, then click **Upload**.

### 3. Install & Auto-Boot on Raspberry Pi 5
Run the automated setup script from the repository root on your Raspberry Pi 5:
```bash
chmod +x scripts/setup_pi5.sh
./scripts/setup_pi5.sh
```
This installs Python dependencies, downloads `MobileNetSSD_deploy.prototxt` and `MobileNetSSD_deploy.caffemodel` into `~/models/`, grants `dialout` and `video` hardware permissions, and enables `rover.service` on boot. Access the local dashboard at `http://<RASPBERRY_PI_IP>`.

### 4. Expose the Live Rover via Cloudflare HTTPS Tunnel
To allow your Vercel cloud frontend to communicate with the physical Raspberry Pi 5 over HTTPS from any network:
```bash
curl -fsSL [https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb](https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb) -o /tmp/cloudflared.deb
sudo dpkg -i /tmp/cloudflared.deb && rm -f /tmp/cloudflared.deb

sed "s|User=pi|User=$USER|g" systemd/rover-cloud.service | sudo tee /etc/systemd/system/rover-cloud.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now rover-cloud.service

sleep 5
journalctl -u rover-cloud.service --no-pager | grep -o 'https://[-a-z0-9]*\.trycloudflare\.com' | tail -n 1
```

---

## Operator Controls & Shortcuts

| Input | Action |
| :--- | :--- |
| **Left-Click / Tap 2D Map** | Places a destination pin; the rover's nose `(240, 352)` plans an obstacle-free A\* path and drives to the pin (`GOTO_TARGET` → `ARRIVED`). |
| **Right-Click Map / `AUTO MOVE`** | Engages continuous autonomous exploration and obstacle avoidance (`AUTONOMOUS`). |
| **`W` / `A` / `D` or Arrow Keys** | Manual differential drive (`Forward`, `Left`, `Right`); releasing stops smoothly. |
| **`S` or `Down Arrow`** | Stops drivetrain and enters `STANDBY`. |
| **`SPACEBAR` or Killswitch Button** | Immediately cuts motor power (`KILLED`) until `RE-ARM` is clicked. |
