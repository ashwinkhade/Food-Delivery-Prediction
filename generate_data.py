"""
generate_data.py
Generates a synthetic food delivery dataset of 50,000 records
that mimics real-world delivery patterns.
"""

import numpy as np
import pandas as pd
import os

def generate_delivery_data(n_samples=50000, seed=42):
    np.random.seed(seed)

    # --- Core features ---
    distance_km = np.random.exponential(scale=4.0, size=n_samples).clip(0.5, 30)

    weather_options = ["Clear", "Rainy", "Foggy", "Stormy"]
    weather_probs   = [0.55, 0.25, 0.12, 0.08]
    weather = np.random.choice(weather_options, size=n_samples, p=weather_probs)

    traffic_options = ["Low", "Medium", "High", "Very High"]
    traffic_probs   = [0.20, 0.40, 0.30, 0.10]
    traffic = np.random.choice(traffic_options, size=n_samples, p=traffic_probs)

    order_hour = np.random.choice(range(24), size=n_samples,
                                  p=[0.01]*6 + [0.04]*2 + [0.05]*2 +
                                    [0.06]*2 + [0.07, 0.08] + [0.06]*2 +
                                    [0.05]*2 + [0.07, 0.08] + [0.06]*2 +
                                    [0.04]*2 + [0.02]*2)

    is_weekend = np.random.binomial(1, 0.30, n_samples)
    restaurant_prep_time = np.random.normal(12, 4, n_samples).clip(3, 35)
    num_items = np.random.randint(1, 10, n_samples)

    # --- Weather & traffic multipliers ---
    weather_multiplier = {"Clear": 1.0, "Rainy": 1.3, "Foggy": 1.2, "Stormy": 1.6}
    traffic_multiplier = {"Low": 1.0, "Medium": 1.25, "High": 1.55, "Very High": 2.0}

    w_mult = np.array([weather_multiplier[w] for w in weather])
    t_mult = np.array([traffic_multiplier[t] for t in traffic])

    rush_hour = ((order_hour >= 12) & (order_hour <= 14) |
                 (order_hour >= 18) & (order_hour <= 21)).astype(int)

    # --- Target: delivery_time_min ---
    base_time = (
        5                                    # fixed base
        + distance_km * 3.5 * w_mult * t_mult
        + restaurant_prep_time
        + num_items * 0.5
        + rush_hour * 5
        + is_weekend * (-2)
    )
    noise = np.random.normal(0, 3, n_samples)
    delivery_time = (base_time + noise).clip(5, 120)

    # --- Introduce ~5% missing values in a few columns ---
    df = pd.DataFrame({
        "distance_km":           distance_km,
        "weather_condition":     weather,
        "traffic_level":         traffic,
        "order_hour":            order_hour,
        "is_weekend":            is_weekend,
        "restaurant_prep_time":  restaurant_prep_time,
        "num_items":             num_items,
        "rush_hour":             rush_hour,
        "delivery_time_min":     delivery_time,
    })

    for col in ["restaurant_prep_time", "distance_km", "traffic_level"]:
        mask = np.random.rand(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_delivery_data()
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/delivery_data.csv", index=False)
    print(f"Dataset saved → data/delivery_data.csv  ({len(df):,} rows)")
    print(df.head())
    print("\nMissing values:\n", df.isnull().sum())
