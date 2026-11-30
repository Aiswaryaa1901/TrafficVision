# TrafficVision Dashboard (Member 4)

A modern, high-performance web dashboard for the **TrafficVision** Smart City Traffic Monitoring system.

Built with **Streamlit**, **Plotly**, and **OpenCV**, integrating:
- **Member 1 (vehicle_detection)**: YOLO11n object detector
- **Member 2 (vehicle_counting)**: Directional tripwire line crossing & centroid tracker
- **Member 3 (congestion_prediction)**: Flow rate classification (Free/Moderate/Heavy), multi-horizon forecasting (5, 10, 15 min), and historical SARIMA modeling
- **Gemini AI**: Automated traffic situation advisories with deterministic rule-based fallback

---

## 1. Quick Start Guide

### Step 1: Open PowerShell in the Project Root
Ensure you are in the `TrafficVision` root folder:
```powershell
cd path\to\TrafficVision
```

### Step 2: Activate the Virtual Environment
Activate the existing virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell execution policy blocks activation, run:*
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`*)*

### Step 3: Install Dashboard Dependencies (if not already installed)
```powershell
python -m pip install -r dashboard\requirements.txt
```

### Step 4: (Optional) Set Google Gemini API Key
To enable live AI-generated traffic operations advisories:
```powershell
$env:GEMINI_API_KEY = "your_gemini_api_key_here"
```
*(If omitted, the dashboard automatically runs its intelligent **Rule-Based Fallback** engine seamlessly with no errors).*

### Step 5: Launch the Dashboard
```powershell
streamlit run dashboard\app.py
```
The browser will automatically open to `http://localhost:8501`.

---

## 2. Main Dashboard Features

1. **Live Video Surveillance & Tracking**:
   - Interactive playback of `sample_data/Traffic1.mp4` (or custom uploaded video).
   - Live bounding boxes, class labels, and tracking IDs with FPS meter and HUD banner.
   - Live directional counting tripwires (`towards_camera` and `away_from_camera`).

2. **Executive Live Vehicle Counts**:
   - Total cumulative crossings & currently active vehicles in frame.
   - Category-wise breakdown: Cars, Two-Wheelers, Buses, and Trucks.
   - Interactive vehicle category distribution donut chart.

3. **Four-Lane / Directional Congestion Map**:
   - Visual horizontal lane representations with color-coded flow indicators:
     - 🟢 **FREE** ($\le 10$ veh/min/lane)
     - 🟡 **MODERATE** ($\le 20$ veh/min/lane)
     - 🔴 **HEAVY** ($> 20$ veh/min/lane)
     - ⚪ **UNKNOWN** (no data)
   - Real-time flow meters and overall junction congestion status.

4. **Multi-Horizon Traffic Prediction**:
   - Forecasts for **5, 10, and 15 minutes** into the future.
   - Plotly interactive chart visually comparing observed history against forecast trajectories.
   - Transparent algorithm selection (Weighted Moving Average, Exponential Smoothing, or Damped Trend).

5. **AI Traffic Operations Advisory**:
   - Synthesizes vehicle flow, lane congestion, and forecasts into practical operational advice.
   - Powered by Gemini 1.5 Flash when `GEMINI_API_KEY` is present.
   - Graceful deterministic rule-based fallback when offline or without an API key.

6. **Traffic Analytics & Export**:
   - Historical minute-wise category distribution stacked bar charts.
   - Directional volume tracking trends.
   - One-click **Download CSV Report** exporting to `dashboard/outputs/`.

7. **Historical SARIMA & Synthetic Scenarios**:
   - Explore SARIMA walk-forward predictions trained on the Minneapolis highway dataset.
   - Interactive 60-minute synthetic wave simulation playground.

---

## 3. Architecture & Safety Guarantees

- **No Core Files Modified**: All dashboard code lives exclusively within `dashboard/`. Original files in `vehicle_detection/`, `vehicle_counting/`, `congestion_prediction/`, `data/`, and `sample_data/` remain untouched.
- **Separate Output Directory**: Dashboard exports and temporary files are written to `dashboard/outputs/` to protect existing project outputs.
- **Non-blocking Execution**: Model weights (`yolo11n.pt`) load once and are cached; video streaming releases OpenCV capture descriptors cleanly upon stopping.
