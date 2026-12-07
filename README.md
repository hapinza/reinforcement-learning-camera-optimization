# Edge Camera RL System

Reinforcement-learning-based camera optimization on an **NVIDIA Jetson Orin Nano** using a **FLIR / Point Grey Grasshopper3 GS3-U3-41C6C** camera, **Spinnaker/PySpin**, and tabular Q-learning.

The system observes image-quality features, chooses camera settings, captures a new frame, and updates a Q-table from the measured improvement.

---

## Project Goal

The goal of this project is to build a closed-loop camera controller that can automatically select camera settings that improve measured image quality under changing conditions.

The validated version controls **exposure**. A newer extension expands the action space to **exposure + gain**.

The controller does **not** post-process pixels after capture. Instead, it improves image acquisition by choosing better camera settings before the next image is captured.

---

## System Overview

```text
Capture image
    ↓
Brightness / Contrast / Sharpness
    ↓
Discretized state
    ↓
Q-learning agent
    ↓
Choose camera action
    ↓
Apply exposure (or exposure + gain)
    ↓
Discard one stale frame
    ↓
Capture new image
    ↓
Compute new image-quality proxy
    ↓
Reward + Q-table update
```

Lower proxy values indicate better measured image quality.

The reward used during training is:

```text
reward = (proxy_before - proxy_after) * 10
```

So an action that lowers the proxy receives a positive reward.

---

## Hardware

- NVIDIA Jetson Orin Nano Developer Kit
- microSD card used as the Jetson boot drive
- FLIR / Point Grey Grasshopper3 GS3-U3-41C6C USB3 camera
- USB3 camera cable
- **Powered USB hub**
- Monitor / keyboard / mouse for initial Jetson setup
- Windows computer for preparing the microSD card and transferring installation files

> **Important:** In the tested setup, the powered USB hub was necessary for reliable camera detection on the Jetson.

---

## Tested Software Environment

The working Jetson environment was:

| Component | Version |
|---|---|
| Jetson | NVIDIA Jetson Orin Nano |
| JetPack / L4T | JetPack 6.2 / R36.4.3 |
| Ubuntu | 22.04.5 LTS |
| Kernel | 5.15.148-tegra |
| Architecture | aarch64 / ARM64 |
| Python | 3.10.12 |
| Spinnaker SDK | 4.3.0.189 |
| PySpin | Matching Python 3.10 ARM64 package |
| NumPy | 1.26.4 |
| OpenCV | 4.8.0 |
| Camera | Grasshopper3 GS3-U3-41C6C |

### Compatibility note

NumPy 2.x caused compatibility problems with PySpin in this setup. The working version is:

```bash
python3 -m pip install --user "numpy==1.26.4"
```

---

## Repository Structure

```text
SURF_rl_camera_optimization/
├── agent/
│   └── RLAgent.py
├── camera/
│   └── CameraController.py
├── environment/
│   └── camera_environment.py
├── processing/
│   └── image_analyzer.py
├── project/
│   ├── test_exposure_transition.py
│   ├── run_baseline.py
│   ├── run_training.py
│   └── run_evaluation.py
└── experiment_data/
    ├── ...
    ├── q_table.pkl
    └── CSV / image outputs
```

### Main modules

- `CameraController.py`  
  Opens the FLIR camera through PySpin, applies camera parameters, and performs stable single-frame capture.

- `image_analyzer.py`  
  Computes brightness, contrast, sharpness, and the image-quality proxy.

- `RLAgent.py`  
  Converts image features into discrete states and performs epsilon-greedy tabular Q-learning.

- `camera_environment.py`  
  Runs one complete RL interaction: capture → analyze → choose action → apply setting → capture again → reward → learn.

- `run_baseline.py`  
  Measures fixed camera settings without RL.

- `run_training.py`  
  Trains the policy and saves the Q-table, CSV results, configuration, and images.

- `run_evaluation.py`  
  Loads the trained Q-table, disables exploration, and evaluates the learned policy.

---

# Quick Start

## 1. Prepare and boot the Jetson

The tested system used **JetPack 6.2 / L4T R36.4.3**.

On Windows:

1. Download the JetPack 6.2 SD Card Image for Jetson Orin Nano.
2. Format the microSD card using **SD Memory Card Formatter**.
3. Flash the JetPack image using **balenaEtcher**.
4. Insert the microSD card into the Jetson.
5. Boot and finish the Ubuntu first-time setup.
6. Connect the Jetson to Wi-Fi or Ethernet.

Verify the system:

```bash
uname -m
cat /etc/os-release
cat /etc/nv_tegra_release
uname -a
python3 --version
```

---

## 2. Install basic packages

```bash
sudo apt update
sudo apt upgrade -y

sudo apt install -y \
    python3-pip \
    python3-venv \
    git \
    openssh-server \
    libusb-1.0-0
```

Enable SSH:

```bash
sudo systemctl enable --now ssh
```

Find the Jetson IP address:

```bash
hostname -I
```

The returned address can be used from another computer:

```bash
ssh <JETSON_USER>@<JETSON_IP>
```

or:

```bash
scp <FILE> <JETSON_USER>@<JETSON_IP>:~
```

---

## 3. Install NumPy

```bash
python3 -m pip install --user "numpy==1.26.4"
```

Verify:

```bash
python3 -c "import numpy; print(numpy.__version__)"
python3 -c "import cv2; print(cv2.__version__)"
```

Expected working versions:

```text
NumPy: 1.26.4
OpenCV: 4.8.0
```

---

## 4. Install Spinnaker SDK and PySpin

Use the **Ubuntu 22.04 ARM64 / aarch64** build of Spinnaker **4.3.0.189**.

The project used matching SDK and Python 3.10 ARM64 packages.

Typical files:

```text
spinnaker-4.3.0.189-Ubuntu22.04-arm64-pkg.tar.gz

spinnaker_python-4.3.0.189-cp310-cp310-linux_aarch64.tar.gz
```

After copying the packages to the Jetson:

```bash
sudo apt-get install -y \
    libusb-1.0-0 \
    qtbase5-dev \
    qtchooser \
    qt5-qmake \
    qtbase5-dev-tools
```

Extract and install the SDK:

```bash
cd ~

tar -xvf spinnaker-4.3.0.189-Ubuntu22.04-arm64-pkg.tar.gz

cd spinnaker-4.3.0.189-arm64

sudo bash ./install_spinnaker_arm.sh
```

When prompted, allow the Jetson user to be added to the `flirimaging` camera-access group.

Then reboot:

```bash
sudo reboot
```

Install PySpin using the matching Python 3.10 / ARM64 wheel.

Verify:

```bash
dpkg -l | grep -i spin

python3 -c "import PySpin; print('PySpin OK')"
```

---

## 5. Connect the camera

Recommended connection:

```text
Grasshopper3 camera
        ↓
USB3 cable
        ↓
Powered USB hub
        ↓
Jetson USB port
```

Verify:

```bash
lsusb
```

Expected camera:

```text
ID 1e10:3300 Point Grey Research, Inc. Grasshopper3 GS3-U3-41C6C
```

Check USB link speed:

```bash
lsusb -t
```

Typical values:

```text
5000M = USB3 SuperSpeed
480M  = USB2 High-Speed
```

The project was still able to perform full-resolution single-frame capture when the camera negotiated at 480M, although USB3 is preferred.

---

## 6. Clone the project

```bash
cd ~

git clone <REPOSITORY_URL> SURF_rl_camera_optimization

cd SURF_rl_camera_optimization
```

Verify dependencies:

```bash
python3 -c "import PySpin, cv2, numpy; print('Dependencies OK')"
```

> For exact reproduction of the validated exposure-only experiments, use the validated exposure-only commit or tag rather than a newer experimental branch.

---

# Running the Experiment

Keep the camera position, target position, and lighting fixed while running one complete baseline → training → evaluation cycle.

If the lighting changes, start again from the baseline.

---

## Step 0 — Camera Test

```bash
python3 project/test_exposure_transition.py
```

This should:

- detect the camera,
- capture images without buffer errors,
- change exposure,
- show corresponding image changes.

If this fails, fix the camera connection before starting RL training.

---

## Step 1 — Baseline

```bash
python3 project/run_baseline.py
```

The baseline measures image quality at fixed camera settings without reinforcement learning.

For the validated exposure-only experiments, the tested exposure set was:

```text
500
1000
2000
5000
10000 microseconds
```

For each exposure, the system records:

- brightness
- contrast
- sharpness
- proxy
- captured images

The exposure with the **lowest mean proxy** becomes the best fixed-setting baseline for the current lighting condition.

---

## Step 2 — Training

```bash
python3 project/run_training.py
```

Training repeatedly performs:

```text
capture current image
→ measure brightness / contrast / sharpness
→ convert features to state
→ choose camera action
→ apply setting
→ discard stale frame
→ capture new image
→ compute new proxy
→ calculate reward
→ update Q-table
```

Typical training parameters:

```text
learning rate = 0.1
discount factor = 0.9
epsilon = 0.2
```

Training outputs include:

```text
q_table.pkl
training_results.csv
captured images
experiment config
```

The Q-table stores the learned value of each camera action for each observed image state.

---

## Step 3 — Evaluation

```bash
python3 project/run_evaluation.py
```

Evaluation loads the trained Q-table and disables random exploration:

```text
epsilon = 0
```

The agent therefore uses only the best action it learned for each known state.

Evaluation records:

- selected camera action
- before / after image-quality proxy
- brightness / contrast / sharpness
- known-state coverage
- captured images

---

## Step 4 — Compare Baseline vs. Evaluation

Compare:

1. Best fixed baseline mean proxy
2. Evaluation mean after-proxy
3. Camera settings chosen by the RL policy
4. Number of known states during evaluation
5. Brightness / contrast / sharpness
6. Baseline and evaluation images

Lower proxy values indicate better measured image quality.

The purpose is not necessarily for RL to outperform the mathematically best fixed setting in a static scene. The important result is whether the learned controller can select appropriate settings for the observed state and adapt when the imaging condition changes.

---

# Validated Results

## Full-resolution capture

```text
Resolution: 2048 × 2048
Pixel format: Mono8
Successful captures: 20 / 20
Elapsed time: ~6.71 seconds
```

This validated the current single-frame acquisition method.

---

## Lighting-change experiment

Normal-light baseline:

```text
Best fixed exposure: 2000 µs
Mean proxy: ~0.5448
```

Darker-light baseline:

```text
Best fixed exposure: 10000 µs
Mean proxy: ~0.8898
```

Old policy evaluated in darker lighting:

```text
Mean proxy: ~0.9062
Known states: 0 / 30
```

After retraining in darker lighting:

```text
Mean proxy: ~0.8964
Known states: 30 / 30
```

Repeatability runs later selected:

```text
10000 µs: 30 / 30
```

under the tested darker condition.

These experiments show that a policy trained under one lighting condition may fail when the state distribution changes, but retraining allows the controller to adapt to the new condition.

---

# Important Camera Stability Fixes

## Powered USB hub

The camera was detected reliably on a Windows computer but was intermittently detected on the Jetson.

Using a **powered USB hub** made the connection much more stable.

If the camera disappears:

1. Check hub power.
2. Reseat the USB cable.
3. Run `lsusb`.
4. Run `lsusb -t`.
5. Only then debug the Python code.

---

## SingleFrame instead of Continuous acquisition

Continuous streaming caused buffer errors and incomplete frames on the Jetson.

The RL loop does not require live video. It only needs:

```text
capture
→ analyze
→ change setting
→ capture again
```

The controller therefore uses:

```text
AcquisitionMode = SingleFrame
StreamBufferCountManual = 3
```

Each capture:

1. calls `BeginAcquisition()`,
2. retrieves one image,
3. copies the frame into NumPy,
4. releases the Spinnaker image buffer,
5. calls `EndAcquisition()`.

Do not switch back to Continuous mode without retesting USB and buffer stability.

---

## Stale frame after parameter changes

The first frame immediately after changing exposure sometimes still reflected the previous camera setting.

The current environment therefore does:

```python
self.camera.set_parameters(**action)

discarded_image = self.camera.capture_image()

image2 = self.camera.capture_image()
```

The discarded frame is not used for the reward calculation.

---

## Spinnaker buffer error -1016

If acquisition fails with a stream-buffer allocation error:

1. Keep the current `SingleFrame + 3 buffers` configuration.
2. Open SpinView.
3. Open **User Set Control**.
4. Select **Default**.
5. Load the Default User Set.
6. Set the default startup User Set to Default.

If the error occurs only on Linux, inspect:

```bash
cat /sys/module/usbcore/parameters/usbfs_memory_mb
```

---

# Exposure + Gain Extension

The original validated controller used exposure as the action.

The newer extension allows the RL agent to choose both exposure and gain:

```python
self.actions = [
    {"exposure": exposure, "gain": gain}
    for exposure in [20000, 30000, 40000]
    for gain in [0.0, 5.0, 10.0]
]
```

This creates 9 actions.

`RLAgent` itself does not need to understand exposure or gain. It treats each camera configuration as one action and learns a Q-value for its action index.

`CameraController` already supports:

```python
set_parameters(
    exposure=...,
    gain=...
)
```

### Important

The Exposure + Gain action space changes the meaning and number of Q-table action indices.

**Do not load the old exposure-only `q_table.pkl`.**

Start a new experiment and train a fresh Q-table.

The Exposure + Gain extension should be considered experimental until the complete baseline → training → evaluation cycle has been validated on hardware.

---

# Current Project Status

| Component | Status |
|---|---|
| Jetson + FLIR capture | Validated |
| 2048×2048 Mono8 SingleFrame | Validated |
| Exposure-only RL | Validated on hardware |
| Lighting-change experiment | Completed |
| Repeatability runs | Completed |
| Exposure + Gain control | Implemented in code / hardware validation pending |

---

# Recommended Reproduction Order

```text
1. Flash JetPack 6.2
2. Boot Jetson
3. Verify Python / NumPy / OpenCV
4. Install Spinnaker + PySpin
5. Connect FLIR through powered hub
6. Confirm camera with lsusb / SpinView
7. Clone repository
8. Run camera test
9. Run baseline
10. Run training
11. Save q_table.pkl
12. Run evaluation
13. Compare baseline vs evaluation
```

---

# Documentation

For a complete first-time installation walkthrough, experiment reproduction notes, and troubleshooting history, see:

```text
Edge Camera RL System
Installation, Setup, and Experiment Reproduction Manual
```

---

## Project Context

This project was developed as undergraduate research at the **University of Wisconsin-Milwaukee** under **Prof. Yongjin Sung**.

The main contribution is a hardware-in-the-loop reinforcement-learning workflow that connects image-quality measurements directly to camera parameter control on an embedded NVIDIA Jetson platform.
