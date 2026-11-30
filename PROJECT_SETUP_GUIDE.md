# Project Setup & Migration Guide

This guide will help you set up and run the Forest Fire Detection project on another laptop.

## 1. Prerequisites
Ensure the new laptop has:
- **Python 3.9 to 3.12** installed.
- **A functioning Webcam** (for real-time detection).
- **An Internet connection** (only for the first-time download of ResNet50 weights).

## 2. Installation Steps

### Step A: Copy Project Files
Copy the entire `Forest-fire-detection` folder to the new laptop's Desktop.

### Step B: Create a Virtual Environment (Recommended)
Open a terminal (PowerShell or CMD) in the project folder and run:
```powershell
# Navigate to the app folder
cd Forest-fire-detection/FireDetectionApp

# Create environment
python -m venv venv

# Activate environment
# On Windows:
.\venv\Scripts\activate
```

### Step C: Install Dependencies
With the environment activated, install all required libraries:
```powershell
pip install -r requirements.txt
```

## 3. How to Run the Project

### Part 1: Main Web Application (YOLO + Hybrid + Grad-CAM)
1. Open a terminal in `FireDetectionApp`.
2. Activate your environment (`.\venv\Scripts\activate`).
3. Run:
   ```bash
   python app.py
   ```
4. Open your browser and go to `http://127.0.0.1:5000`.

### Part 2: Real-Time Camera Detection
1. Open a **SECOND** terminal window in `FireDetectionApp`.
2. Activate your environment (`.\venv\Scripts\activate`).
3. Run:
   ```bash
   python webcam_stream.py
   ```
4. On the main website (from Part 1), click the **"Launch Real-Time Detection"** button.

## 4. Troubleshooting
- **No such file or directory**: Make sure you always `cd FireDetectionApp` before running `python app.py`.
- **Port Conflict**: If port 5000 is used by another app, you can change it at the bottom of `app.py`.
- **Model weights missing**: Ensure the folder `Weights` contains `best.pt`.
