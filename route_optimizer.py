"""
route_optimizer.py
Implements Dijkstra's algorithm for optimal route finding
between any two stops, considering live congestion weights.
"""

import heapq

# ─────────────────────────────────────────────
# STOP & GRAPH DEFINITIONS
# ─────────────────────────────────────────────
STOPS_INFO = {
    "S1":  {"name": "Central Station",   "lat": 12.9780, "lon": 77.5650},
    "S2":  {"name": "MG Road",           "lat": 12.9756, "lon": 77.6097},
    "S3":  {"name": "Koramangala",       "lat": 12.9352, "lon": 77.6245},
    "S4":  {"name": "Indiranagar",       "lat": 12.9784, "lon": 77.6408},
    "S5":  {"name": "Whitefield",        "lat": 12.9698, "lon": 77.7499},
    "S6":  {"name": "Electronic City",   "lat": 12.8458, "lon": 77.6603},
    "S7":  {"name": "Jayanagar",         "lat": 12.9252, "lon": 77.5935},
    "S8":  {"name": "Yeshwanthpur",      "lat": 13.0215, "lon": 77.5540},
    "S9":  {"name": "Hebbal",            "lat": 13.0353, "lon": 77.5975},
    "S10": {"name": "Banashankari",      "lat": 12.9256, "lon": 77.5462},
}

# Default graph: edges with base travel time (minutes)
# Format: { stop_id: [(neighbor, base_time_min), ...] }
BASE_GRAPH = {
    "S1":  [("S2", 12), ("S7", 18), ("S8", 20), ("S9", 22)],
    "S2":  [("S1", 12), ("S3", 15), ("S4", 10)],
    "S3":  [("S2", 15), ("S4", 14), ("S6", 25), ("S7", 12)],
    "S4":  [("S2", 10), ("S3", 14), ("S5", 28)],
    "S5":  [("S4", 28)],
    "S6":  [("S3", 25), ("S7", 30)],
    "S7":  [("S1", 18), ("S3", 12), ("S10", 10)],
    "S8":  [("S1", 20), ("S9", 15)],
    "S9":  [("S1", 22), ("S8", 15)],
    "S10": [("S7", 10), ("S1", 22)],
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate straight-line distance between two GPS points in km"""
    import math
    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def build_weighted_graph(congestion_map=None):
    """
    Build graph with congestion-adjusted weights.
    congestion_map: {route_edge_key: congestion_index (0-1)}
    Higher congestion → more time.
    """
    graph = {}
    for stop, neighbors in BASE_GRAPH.items():
        graph[stop] = []
        for neighbor, base_time in neighbors:
            # Default congestion = 0.3 (light traffic)
            edge_key = f"{stop}_{neighbor}"
            congestion = congestion_map.get(edge_key, 0.3) if congestion_map else 0.3
            # Adjusted time = base_time * (1 + congestion)
            adjusted_time = base_time * (1 + congestion)
            graph[stop].append((neighbor, round(adjusted_time, 1)))
    return graph


def dijkstra(graph, source, destination):
    """
    Dijkstra's shortest path algorithm.
    Returns (total_time, path_list) or (inf, []) if no path.
    """
    # Priority queue: (cost, node, path_so_far)
    pq = [(0, source, [source])]
    visited = set()

    while pq:
        cost, node, path = heapq.heappop(pq)

        if node in visited:
            continue
        visited.add(node)

        # Destination reached
        if node == destination:
            return cost, path

        # Explore neighbors
        for neighbor, weight in graph.get(node, []):
            if neighbor not in visited:
                heapq.heappush(pq, (cost + weight, neighbor, path + [neighbor]))

    return float("inf"), []  # No path found


def optimize_route(source_id, dest_id, congestion_map=None):
    """
    Main function: find optimal route using Dijkstra.
    Returns full route info dict.
    """
    graph = build_weighted_graph(congestion_map)
    total_time, path = dijkstra(graph, source_id, dest_id)

    if not path:
        return {"error": f"No route found from {source_id} to {dest_id}"}

    # Build detailed stop list
    stops_detail = []
    total_dist_km = 0
    for i, stop_id in enumerate(path):
        info = STOPS_INFO[stop_id]
        stops_detail.append({
            "stop_id": stop_id,
            "name": info["name"],
            "lat": info["lat"],
            "lon": info["lon"],
            "sequence": i + 1,
        })
        if i > 0:
            prev = STOPS_INFO[path[i-1]]
            total_dist_km += haversine_km(prev["lat"], prev["lon"], info["lat"], info["lon"])

    return {
        "source": STOPS_INFO[source_id]["name"],
        "destination": STOPS_INFO[dest_id]["name"],
        "path": path,
        "stops": stops_detail,
        "total_time_min": round(total_time, 1),
        "total_distance_km": round(total_dist_km, 2),
        "num_stops": len(path),
        "algorithm": "Dijkstra",
    }


if __name__ == "__main__":
    # Test: S8 (Yeshwanthpur) → S6 (Electronic City)
    result = optimize_route("S8", "S6")
    print("Optimal Route:", " → ".join([s["name"] for s in result["stops"]]))
    print(f"Time: {result['total_time_min']} min | Distance: {result['total_distance_km']} km")
