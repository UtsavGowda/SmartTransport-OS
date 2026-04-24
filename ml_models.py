"""
ml_models.py
Contains:
1. Delay Prediction → Gradient Boosting Regressor
2. Demand Clustering → K-Means
3. Timetable Optimizer → rule-based using ML outputs
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Walk up to project root (smart_transport/)
_THIS = os.path.dirname(os.path.abspath(__file__))
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

traffic_path = os.path.join(DATA_DIR, "traffic_data.csv")
demand_path = os.path.join(DATA_DIR, "demand_data.csv")
gps_path = os.path.join(DATA_DIR, "gps_data.csv")
schedule_path = os.path.join(DATA_DIR, "schedule_data.csv")

print("DEBUG PATH:", traffic_path)  # 👈 ADD THIS

traffic = pd.read_csv(traffic_path)
MODEL_DIR = _THIS

# ═══════════════════════════════════════════════
# MODEL 1: DELAY PREDICTION (Regression)
# ═══════════════════════════════════════════════
class DelayPredictor:
    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.metrics = {}

    def load_data(self):
        """Load and merge traffic + demand data for features"""
        traffic = pd.read_csv(f"{DATA_DIR}/traffic_data.csv")
        demand  = pd.read_csv(f"{DATA_DIR}/demand_data.csv")

        # Aggregate demand per route/hour/day
        demand_agg = demand.groupby(["date", "hour", "day_of_week", "is_weekend"])\
                           ["passenger_count"].mean().reset_index()
        demand_agg.rename(columns={"passenger_count": "avg_demand"}, inplace=True)

        # Merge on date, hour, day_of_week
        df = pd.merge(traffic, demand_agg, on=["date", "hour", "day_of_week", "is_weekend"], how="left")
        df["avg_demand"] = df["avg_demand"].fillna(df["avg_demand"].median())
        df = df.dropna(subset=["hour","day_of_week","is_weekend","congestion_index","avg_demand","delay_minutes"])
        return df

    def train(self):
        """Train the delay prediction model"""
        df = self.load_data()

        # Features
        feature_cols = ["hour", "day_of_week", "is_weekend", "congestion_index", "avg_demand"]
        X = df[feature_cols].values
        y = df["delay_minutes"].values

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate
        y_pred = self.model.predict(X_test)
        self.metrics = {
            "MAE":  round(mean_absolute_error(y_test, y_pred), 3),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
            "R2":   round(r2_score(y_test, y_pred), 3),
            "train_samples": len(X_train),
            "test_samples":  len(X_test),
        }
        print(f"[DelayPredictor] Trained ✅ | MAE={self.metrics['MAE']} | RMSE={self.metrics['RMSE']} | R²={self.metrics['R2']}")
        self._save()
        return self.metrics

    def predict(self, hour, day_of_week, is_weekend, congestion_index, avg_demand):
        """Predict delay in minutes"""
        if not self.is_trained:
            self._load()
        X = np.array([[hour, day_of_week, is_weekend, congestion_index, avg_demand]])
        X_scaled = self.scaler.transform(X)
        delay = self.model.predict(X_scaled)[0]
        return round(max(0, delay), 1)

    def _save(self):
        with open(f"{MODEL_DIR}/delay_model.pkl", "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler, "metrics": self.metrics}, f)

    def _load(self):
        path = f"{MODEL_DIR}/delay_model.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.model   = data["model"]
            self.scaler  = data["scaler"]
            self.metrics = data["metrics"]
            self.is_trained = True


# ═══════════════════════════════════════════════
# MODEL 2: DEMAND CLUSTERING (K-Means)
# ═══════════════════════════════════════════════
class DemandClusterer:
    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.scaler = StandardScaler()
        self.cluster_labels = {
            0: "Low Demand",
            1: "Moderate Demand",
            2: "High Demand",
            3: "Peak Demand",
        }
        self.is_trained = False
        self.metrics = {}

    def load_data(self):
        demand = pd.read_csv(f"{DATA_DIR}/demand_data.csv")
        return demand

    def train(self):
        """Cluster stop-hour combinations by demand pattern"""
        df = self.load_data()

        feature_cols = ["hour", "day_of_week", "is_weekend", "passenger_count"]
        X = df[feature_cols].values
        X_scaled = self.scaler.fit_transform(X)

        self.model.fit(X_scaled)
        df["cluster"] = self.model.labels_

        # Sort clusters by mean demand so labels make sense
        cluster_means = df.groupby("cluster")["passenger_count"].mean().sort_values()
        self.cluster_map = {old: new for new, old in enumerate(cluster_means.index)}

        self.is_trained = True
        self.metrics = {
            "inertia": round(self.model.inertia_, 2),
            "n_clusters": self.n_clusters,
            "samples": len(df),
        }

        # Compute cluster summary
        df["cluster_label"] = df["cluster"].map(self.cluster_map).map(self.cluster_labels)
        summary = df.groupby("cluster_label")["passenger_count"].agg(["mean","min","max","count"])
        self.cluster_summary = summary.to_dict()

        print(f"[DemandClusterer] Trained ✅ | Inertia={self.metrics['inertia']} | Clusters={self.n_clusters}")
        self._save()
        return self.metrics

    def predict(self, hour, day_of_week, is_weekend, passenger_count):
        """Return cluster label for given conditions"""
        if not self.is_trained:
            self._load()
        X = np.array([[hour, day_of_week, is_weekend, passenger_count]])
        X_scaled = self.scaler.transform(X)
        raw_cluster = self.model.predict(X_scaled)[0]
        mapped = self.cluster_map.get(raw_cluster, raw_cluster)
        return self.cluster_labels.get(mapped, f"Cluster {mapped}")

    def get_stop_demand_profile(self):
        """Return hourly demand profile for all stops"""
        df = self.load_data()
        profile = df.groupby(["stop_id", "stop_name", "hour"])["passenger_count"].mean().reset_index()
        profile["passenger_count"] = profile["passenger_count"].round(1)
        return profile.to_dict(orient="records")

    def _save(self):
        with open(f"{MODEL_DIR}/demand_model.pkl", "wb") as f:
            pickle.dump({
                "model": self.model, "scaler": self.scaler,
                "cluster_map": self.cluster_map, "metrics": self.metrics
            }, f)

    def _load(self):
        path = f"{MODEL_DIR}/demand_model.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.scaler = data["scaler"]
            self.cluster_map = data["cluster_map"]
            self.metrics = data["metrics"]
            self.is_trained = True


# ═══════════════════════════════════════════════
# MODEL 3: SMART TIMETABLE GENERATOR
# ═══════════════════════════════════════════════
class TimetableOptimizer:
    """
    Uses demand clustering output to adjust bus frequency:
    - Peak Demand   → every 8 min
    - High Demand   → every 12 min
    - Moderate      → every 20 min
    - Low Demand    → every 30 min
    """
    FREQ_MAP = {
        "Peak Demand":     8,
        "High Demand":    12,
        "Moderate Demand": 20,
        "Low Demand":     30,
    }

    def generate(self, route_id, demand_clusterer: DemandClusterer):
        """Generate optimized timetable for a route"""
        schedule = pd.read_csv(f"{DATA_DIR}/schedule_data.csv")
        route_stops = schedule[schedule["route_id"] == route_id]["stop_id"].unique().tolist()

        timetable = []
        for hour in range(6, 23):
            # Estimate demand at peak stop of route
            dow = 1  # Tuesday (typical weekday)
            avg_demand = 60  # placeholder
            demand_label = demand_clusterer.predict(hour, dow, 0, avg_demand)
            freq = self.FREQ_MAP.get(demand_label, 15)

            timetable.append({
                "hour": hour,
                "time_range": f"{hour:02d}:00 - {hour+1:02d}:00",
                "demand_level": demand_label,
                "frequency_min": freq,
                "buses_per_hour": 60 // freq,
            })

        return timetable


# ═══════════════════════════════════════════════
# TRAIN ALL MODELS
# ═══════════════════════════════════════════════
def train_all():
    print("\n" + "="*50)
    print("  TRAINING ALL ML MODELS")
    print("="*50)

    delay_model = DelayPredictor()
    delay_metrics = delay_model.train()

    demand_model = DemandClusterer()
    demand_metrics = demand_model.train()

    print("\n📊 Final Metrics:")
    print(f"  Delay Prediction → MAE: {delay_metrics['MAE']} min | R²: {delay_metrics['R2']}")
    print(f"  Demand Clustering → Inertia: {demand_metrics['inertia']} | Clusters: {demand_metrics['n_clusters']}")
    print("="*50 + "\n")

    return delay_model, demand_model

if __name__ == "__main__":
    train_all()
