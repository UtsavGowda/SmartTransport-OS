"""
app.py – Flask Backend
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import random
from datetime import datetime

from ml_models import DelayPredictor, DemandClusterer, TimetableOptimizer
from route_optimizer import optimize_route

app = Flask(__name__, static_folder="frontend/static")
CORS(app)

print("Loading ML models...")
delay_model   = DelayPredictor()
demand_model  = DemandClusterer()
timetable_opt = TimetableOptimizer()

try:
    delay_model._load()
    if not delay_model.is_trained: delay_model.train()
except: delay_model.train()

try:
    demand_model._load()
    if not demand_model.is_trained: demand_model.train()
except: demand_model.train()

print("✅ Models ready\n")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
def load_csv(name):
    path = os.path.join(DATA_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

gps_data      = load_csv("gps_data.csv")
demand_data   = load_csv("demand_data.csv")
traffic_data  = load_csv("traffic_data.csv")
schedule_data = load_csv("schedule_data.csv")

def get_live_vehicles():
    if gps_data.empty: return []
    latest = gps_data.sort_values("timestamp").groupby("vehicle_id").last().reset_index()
    vehicles = []
    for _, row in latest.iterrows():
        vehicles.append({
            "vehicle_id":   row["vehicle_id"],
            "route_id":     row["route_id"],
            "lat":          round(float(row["lat"]) + np.random.uniform(-0.0005, 0.0005), 6),
            "lon":          round(float(row["lon"]) + np.random.uniform(-0.0005, 0.0005), 6),
            "speed_kmh":    round(random.uniform(10, 55), 1),
            "nearest_stop": row["nearest_stop"],
            "status":       random.choice(["On Time", "Delayed", "On Time", "On Time"]),
            "timestamp":    datetime.now().strftime("%H:%M:%S"),
        })
    return vehicles

@app.route("/")
def index():
    return send_from_directory("frontend/static", "index.html")

@app.route("/api/vehicles")
def vehicles():
    data = get_live_vehicles()
    return jsonify({"status": "ok", "count": len(data), "vehicles": data})

@app.route("/api/stops")
def stops():
    stops_list = [{"stop_id": sid, **info} for sid, info in STOPS_INFO.items()]
    return jsonify({"status": "ok", "stops": stops_list})

@app.route("/api/predict-delay", methods=["POST"])
def predict_delay():
    body = request.get_json(force=True)
    hour             = int(body.get("hour", datetime.now().hour))
    day_of_week      = int(body.get("day_of_week", datetime.now().weekday()))
    is_weekend       = int(body.get("is_weekend", 1 if day_of_week >= 5 else 0))
    congestion_index = float(body.get("congestion_index", 0.5))
    avg_demand       = float(body.get("avg_demand", 60))
    delay = delay_model.predict(hour, day_of_week, is_weekend, congestion_index, avg_demand)
    if delay < 5: severity = "On Time"
    elif delay < 15: severity = "Minor Delay"
    elif delay < 30: severity = "Moderate Delay"
    else: severity = "Major Delay"
    return jsonify({"status":"ok","predicted_delay":delay,"severity":severity,"hour":hour,"congestion_index":congestion_index})

@app.route("/api/optimize-route", methods=["POST"])
def optimize():
    body = request.get_json(force=True)
    src  = body.get("source_id", "S1")
    dst  = body.get("dest_id",   "S5")
    result = optimize_route(src, dst)
    return jsonify({"status": "ok", **result})

@app.route("/api/demand-analysis")
def demand_analysis():
    if demand_data.empty: return jsonify({"status":"error"}), 500
    hourly = demand_data.groupby("hour")["passenger_count"].agg(["mean","max","min"]).reset_index()
    hourly.columns = ["hour","avg","max","min"]
    stop_avg = demand_data.groupby(["stop_id","stop_name"])["passenger_count"].mean().reset_index()
    stop_avg["passenger_count"] = stop_avg["passenger_count"].round(1)
    return jsonify({
        "status":"ok",
        "hourly_demand": hourly.round(1).to_dict(orient="records"),
        "stop_averages": stop_avg.to_dict(orient="records"),
        "cluster_info":  demand_model.metrics,
    })

@app.route("/api/timetable/<route_id>")
def timetable(route_id):
    tt = timetable_opt.generate(route_id, demand_model)
    return jsonify({"status":"ok","route_id":route_id,"timetable":tt})

@app.route("/api/crowd-analysis")
def crowd_analysis():
    if demand_data.empty: return jsonify({"status":"error"}), 500
    busiest   = demand_data.groupby(["stop_id","stop_name"])["passenger_count"].mean().nlargest(5).reset_index()
    peak_hrs  = demand_data.groupby("hour")["passenger_count"].mean().nlargest(3).reset_index()
    comp      = demand_data.groupby("is_weekend")["passenger_count"].mean().to_dict()
    return jsonify({
        "status":"ok",
        "busiest_stops": busiest.round(1).to_dict(orient="records"),
        "peak_hours":    peak_hrs.round(1).to_dict(orient="records"),
        "weekday_avg":   round(comp.get(0, 0), 1),
        "weekend_avg":   round(comp.get(1, 0), 1),
    })

@app.route("/api/metrics")
def metrics():
    return jsonify({"status":"ok","delay_prediction":delay_model.metrics,"demand_clustering":demand_model.metrics})

if __name__ == "__main__":
    print("🚌 Smart Transport API → http://localhost:5000")
    app.run(debug=True, port=5000)
