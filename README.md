# 🚌 Smart Public Transport Optimization System

A complete AI/ML-powered system for bus/train route optimization, delay prediction,
demand analysis, and smart timetable generation.

## 📁 Project Structure

```
smart_transport/
│
├── app.py                          ← Flask backend (all APIs)
├── requirements.txt                ← Python dependencies
│
├── data/
│   ├── simulator.py                ← Generates all synthetic datasets
│   ├── gps_data.csv                ← GPS tracking data (500 records)
│   ├── demand_data.csv             ← Passenger demand (5100 records)
│   ├── traffic_data.csv            ← Congestion data (2880 records)
│   └── schedule_data.csv           ← GTFS-style schedule (1040 records)
│
├── backend/
│   ├── ml/
│   │   ├── ml_models.py            ← ML: Delay Prediction + K-Means Clustering
│   │   ├── delay_model.pkl         ← Saved trained model
│   │   └── demand_model.pkl        ← Saved trained model
│   └── routes/
│       └── route_optimizer.py      ← Dijkstra route optimization
│
└── frontend/
    └── static/
        └── index.html              ← Full dashboard (map + analytics + timetable)
```

## ⚙️ Architecture

```
Frontend (HTML/JS/Leaflet/Chart.js)
        ↕ REST API calls
Flask Backend (app.py)
   ├── /api/vehicles         → Live vehicle GPS positions
   ├── /api/stops            → Transit stop info
   ├── /api/predict-delay    → ML delay prediction
   ├── /api/optimize-route   → Dijkstra route finding
   ├── /api/demand-analysis  → K-Means demand clusters
   ├── /api/timetable/<id>   → Smart timetable
   ├── /api/crowd-analysis   → Peak-hour analytics
   └── /api/metrics          → ML model performance
        ↕
ML Models (sklearn)
   ├── Gradient Boosting Regressor → Delay prediction
   └── K-Means Clustering          → Demand segmentation
        ↕
Data Layer (CSV files)
   ├── GPS data    (simulated live positions)
   ├── Demand data (30-day passenger counts)
   ├── Traffic     (congestion index per hour)
   └── Schedule    (GTFS-style timetable)
```

## 🚀 Step-by-Step Setup

### Step 1: Clone / Extract Project
```bash
cd smart_transport
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Generate Data (already done, but run if needed)
```bash
python data/simulator.py
```
This creates all 4 CSV files in the `data/` folder.

### Step 5: Train ML Models (already done, but run if needed)
```bash
python -c "
import sys; sys.path.insert(0,'.')
from backend.ml.ml_models import DelayPredictor, DemandClusterer
d = DelayPredictor(); d.train()
c = DemandClusterer(); c.train()
print('Models trained!')
"
```
Models are saved as `.pkl` files in `backend/ml/`.

### Step 6: Start the Flask Server
```bash
python app.py
```
You should see:
```
Loading ML models...
✅ Models ready
🚌 Smart Transport API → http://localhost:5000
```

### Step 7: Open the Dashboard
Open your browser and go to:
```
http://localhost:5000
```

## 🧠 ML Models

| Model | Algorithm | Purpose | Metric |
|-------|-----------|---------|--------|
| Delay Predictor | Gradient Boosting Regressor | Predict delay in minutes | MAE=1.7min, R²=0.94 |
| Demand Clusterer | K-Means (k=4) | Segment demand levels | 4 clusters |

### Features used for delay prediction:
- Hour of day
- Day of week
- Is weekend (boolean)
- Congestion index (0–1)
- Average passenger demand

### Demand clusters:
- 🟢 Low Demand → bus every 30 min
- 🟡 Moderate Demand → bus every 20 min
- 🟠 High Demand → bus every 12 min
- 🔴 Peak Demand → bus every 8 min

## 🗺 Route Optimization (Dijkstra)

The system models transit stops as a weighted graph where edge weights are
travel times adjusted by real-time congestion:

```
adjusted_time = base_time × (1 + congestion_index)
```

Dijkstra's algorithm finds the path with minimum total travel time.

## 📡 API Reference

```bash
# Get all live vehicles
GET  /api/vehicles

# Get all stops
GET  /api/stops

# Predict delay
POST /api/predict-delay
Body: {"hour":9, "day_of_week":1, "is_weekend":0, "congestion_index":0.8, "avg_demand":120}

# Find optimal route
POST /api/optimize-route
Body: {"source_id":"S1", "dest_id":"S6"}

# Demand analytics
GET  /api/demand-analysis

# Smart timetable
GET  /api/timetable/R1

# Crowd analysis
GET  /api/crowd-analysis

# ML model metrics
GET  /api/metrics
```

## 🎯 Dashboard Features

1. **Live Map** – Leaflet map with real-time vehicle positions (updates every 5s)
2. **Delay Predictor** – Adjust hour/congestion/demand sliders and predict delay instantly
3. **Route Optimizer** – Select source/destination, see Dijkstra-optimized path on map
4. **Analytics** – Hourly demand charts, busiest stops, weekday/weekend comparison
5. **Timetable** – Demand-aware smart schedule with adaptive bus frequency
6. **ML Metrics** – Live model performance stats (MAE, RMSE, R², Inertia)
