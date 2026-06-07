"""
main.py
Full end-to-end pipeline runner.

Usage:
    python main.py
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from data.generate_data import generate_delivery_data
from src.preprocess import preprocess_pipeline
from src.train import train_and_evaluate, save_model
from src.evaluate import generate_all_plots


def main():
    print("=" * 55)
    print("   Food Delivery Time Prediction — Full Pipeline")
    print("=" * 55)

    # Step 1: Generate data
    print("\n[1/4] Generating dataset...")
    os.makedirs("data", exist_ok=True)
    df = generate_delivery_data(n_samples=50000)
    df.to_csv("data/delivery_data.csv", index=False)
    print(f"  → {len(df):,} records saved to data/delivery_data.csv")

    # Step 2: Preprocess + feature engineering
    print("\n[2/4] Preprocessing & feature engineering...")
    X, y, encoders = preprocess_pipeline("data/delivery_data.csv")

    # Step 3: Train & evaluate
    print("\n[3/4] Training models...")
    trained, cv_results, test_preds, X_test, y_test = train_and_evaluate(X, y)

    # Step 4: Save best model
    save_model(trained["Random Forest"], "random_forest_model.pkl")

    # Step 5: Visualizations
    print("\n[4/4] Generating visualizations...")
    generate_all_plots(
        rf_model        = trained["Random Forest"],
        feature_names   = list(X.columns),
        y_test          = y_test,
        predictions_dict= test_preds,
    )

    print("\n" + "=" * 55)
    print("   Pipeline complete!")
    print("   Models  →  /models/")
    print("   Plots   →  /visualizations/")
    print("=" * 55)


if __name__ == "__main__":
    main()
