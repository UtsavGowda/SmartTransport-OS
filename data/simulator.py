"""
simulator.py
Generates synthetic data for:
- GPS positions of buses/trains
- Passenger demand at stops
- Traffic congestion levels
- GTFS-style schedule data
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# 1. DEFINE STOPS (lat/lon for Bengaluru-like city)
# ─────────────────────────────────────────────
STOPS = [
    {"stop_id": "S1",  "name": "Central Station",   "lat": 12.9780, "lon": 77.5650},
    {"stop_id": "S2",  "name": "MG Road",            "lat": 12.9756, "lon": 77.6097},
    {"stop_id": "S3",  "name": "Koramangala",        "lat": 12.9352, "lon": 77.6245},
    {"stop_id": "S4",  "name": "Indiranagar",        "lat": 12.9784, "lon": 77.6408},
    {"stop_id": "S5",  "name": "Whitefield",         "lat": 12.9698, "lon": 77.7499},
    {"stop_id": "S6",  "name": "Electronic City",    "lat": 12.8458, "lon": 77.6603},
    {"stop_id": "S7",  "name": "Jayanagar",          "lat": 12.9252, "lon": 77.5935},
    {"stop_id": "S8",  "name": "Yeshwanthpur",       "lat": 13.0215, "lon": 77.5540},
    {"stop_id": "S9",  "name": "Hebbal",             "lat": 13.0353, "lon": 77.5975},
    {"stop_id": "S10", "name": "Banashankari",       "lat": 12.9256, "lon": 77.5462},
]

# ─────────────────────────────────────────────
# 2. DEFINE ROUTES
# ─────────────────────────────────────────────
ROUTES = [
    {"route_id": "R1", "name": "Central ↔ Whitefield", "stops": ["S1","S2","S4","S5"]},
    {"route_id": "R2", "name": "Central ↔ Electronic City", "stops": ["S1","S7","S3","S6"]},
    {"route_id": "R3", "name": "Yeshwanthpur ↔ Koramangala", "stops": ["S8","S1","S2","S3"]},
    {"route_id": "R4", "name": "Hebbal ↔ Banashankari", "stops": ["S9","S8","S1","S10"]},
]

# ─────────────────────────────────────────────
# 3. GENERATE GPS DATA
# ─────────────────────────────────────────────
def generate_gps_data(n_vehicles=10, n_records=500):
    """Simulate GPS pings from moving vehicles"""
    records = []
    for vehicle_id in range(1, n_vehicles + 1):
        route = random.choice(ROUTES)
        stops_on_route = [s for s in STOPS if s["stop_id"] in route["stops"]]
        base_time = datetime.now() - timedelta(hours=2)

        for i in range(n_records // n_vehicles):
            # Interpolate between stops
            stop = random.choice(stops_on_route)
            lat_noise = np.random.normal(0, 0.002)
            lon_noise = np.random.normal(0, 0.002)
            speed = round(random.uniform(5, 60), 1)  # km/h

            records.append({
                "vehicle_id": f"VH{vehicle_id:03d}",
                "route_id": route["route_id"],
                "lat": round(stop["lat"] + lat_noise, 6),
                "lon": round(stop["lon"] + lon_noise, 6),
                "speed_kmh": speed,
                "timestamp": (base_time + timedelta(minutes=i * 2)).strftime("%Y-%m-%d %H:%M:%S"),
                "nearest_stop": stop["stop_id"],
            })
    return pd.DataFrame(records)

# ─────────────────────────────────────────────
# 4. GENERATE PASSENGER DEMAND DATA
# ─────────────────────────────────────────────
def generate_demand_data(n_days=30):
    """Simulate hourly passenger counts per stop"""
    records = []
    hours = list(range(6, 23))  # 6AM to 10PM

    for day_offset in range(n_days):
        date = datetime.now().date() - timedelta(days=day_offset)
        is_weekend = date.weekday() >= 5

        for stop in STOPS:
            for hour in hours:
                # Peak hours: 8-10 AM and 5-7 PM
                if hour in [8, 9]:
                    base_demand = random.randint(80, 150)
                elif hour in [17, 18]:
                    base_demand = random.randint(100, 180)
                elif hour in [12, 13]:
                    base_demand = random.randint(40, 80)
                else:
                    base_demand = random.randint(10, 40)

                # Weekends have lower demand
                if is_weekend:
                    base_demand = int(base_demand * 0.6)

                records.append({
                    "stop_id": stop["stop_id"],
                    "stop_name": stop["name"],
                    "date": str(date),
                    "hour": hour,
                    "day_of_week": date.weekday(),
                    "is_weekend": int(is_weekend),
                    "passenger_count": base_demand + np.random.randint(-5, 5),
                })

    return pd.DataFrame(records)

# ─────────────────────────────────────────────
# 5. GENERATE TRAFFIC CONGESTION DATA
# ─────────────────────────────────────────────
def generate_traffic_data(n_days=30):
    """Simulate congestion index (0=free flow, 1=standstill) per route/hour"""
    records = []
    hours = list(range(0, 24))

    for day_offset in range(n_days):
        date = datetime.now().date() - timedelta(days=day_offset)
        is_weekend = date.weekday() >= 5

        for route in ROUTES:
            for hour in hours:
                if hour in [8, 9, 10]:
                    congestion = round(random.uniform(0.6, 0.95), 2)
                elif hour in [17, 18, 19]:
                    congestion = round(random.uniform(0.65, 1.0), 2)
                elif 0 <= hour <= 5:
                    congestion = round(random.uniform(0.0, 0.15), 2)
                else:
                    congestion = round(random.uniform(0.2, 0.5), 2)

                if is_weekend:
                    congestion = round(congestion * 0.6, 2)

                # Delay caused by congestion (minutes)
                delay = round(congestion * 30 + random.uniform(-2, 5), 1)
                delay = max(0, delay)

                records.append({
                    "route_id": route["route_id"],
                    "date": str(date),
                    "hour": hour,
                    "day_of_week": date.weekday(),
                    "is_weekend": int(is_weekend),
                    "congestion_index": congestion,
                    "delay_minutes": delay,
                })

    return pd.DataFrame(records)

# ─────────────────────────────────────────────
# 6. GENERATE GTFS-STYLE SCHEDULE
# ─────────────────────────────────────────────
def generate_schedule():
    """Generate scheduled departure times for each route"""
    records = []
    for route in ROUTES:
        # Bus every 15 min from 6AM to 10PM
        current_time = datetime.strptime("06:00", "%H:%M")
        end_time = datetime.strptime("22:00", "%H:%M")
        trip_num = 1

        while current_time <= end_time:
            for i, stop_id in enumerate(route["stops"]):
                records.append({
                    "route_id": route["route_id"],
                    "route_name": route["name"],
                    "trip_id": f"{route['route_id']}_T{trip_num:03d}",
                    "stop_id": stop_id,
                    "stop_sequence": i + 1,
                    "scheduled_departure": (current_time + timedelta(minutes=i * 5)).strftime("%H:%M"),
                })
            current_time += timedelta(minutes=15)
            trip_num += 1

    return pd.DataFrame(records)

# ─────────────────────────────────────────────
# 7. SAVE ALL DATA
# ─────────────────────────────────────────────
def generate_and_save_all():
    import os
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("Generating GPS data...")
    gps_df = generate_gps_data()
    gps_df.to_csv(f"{out_dir}/gps_data.csv", index=False)

    print("Generating demand data...")
    demand_df = generate_demand_data()
    demand_df.to_csv(f"{out_dir}/demand_data.csv", index=False)

    print("Generating traffic data...")
    traffic_df = generate_traffic_data()
    traffic_df.to_csv(f"{out_dir}/traffic_data.csv", index=False)

    print("Generating schedule data...")
    schedule_df = generate_schedule()
    schedule_df.to_csv(f"{out_dir}/schedule_data.csv", index=False)

    print(f"✅ All datasets saved to {out_dir}/")
    print(f"   GPS records:      {len(gps_df)}")
    print(f"   Demand records:   {len(demand_df)}")
    print(f"   Traffic records:  {len(traffic_df)}")
    print(f"   Schedule records: {len(schedule_df)}")

    return gps_df, demand_df, traffic_df, schedule_df

if __name__ == "__main__":
    generate_and_save_all()
