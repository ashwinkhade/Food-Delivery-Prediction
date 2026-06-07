"""
evaluate.py
Generates all visualizations:
  1. Feature importance (Random Forest)
  2. Prediction residuals distribution
  3. Actual vs Predicted scatter
  4. Model comparison bar chart
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
COLORS = {"Random Forest": "#2ecc71", "Linear Regression": "#3498db"}
OUTPUT_DIR = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── 1. Feature Importance ─────────────────────────────────────────────────────
def plot_feature_importance(rf_model, feature_names, top_n=12):
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]
    names       = [feature_names[i] for i in indices]
    vals        = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names[::-1], vals[::-1], color="#2ecc71", edgecolor="white", height=0.65)

    # Value labels
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9, color="#333")

    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title("Random Forest – Top Feature Importances", fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


# ── 2. Residuals Distribution ────────────────────────────────────────────────
def plot_residuals(y_test, predictions_dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Prediction Residuals", fontsize=14, fontweight="bold")

    for ax, (name, preds) in zip(axes, predictions_dict.items()):
        residuals = y_test - preds
        color = COLORS.get(name, "#999")
        ax.hist(residuals, bins=60, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(0, color="#e74c3c", linewidth=1.5, linestyle="--")
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("Residual (minutes)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

        stats_text = (f"Mean: {residuals.mean():.2f}\n"
                      f"Std:  {residuals.std():.2f}")
        ax.text(0.97, 0.95, stats_text, transform=ax.transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "residuals_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


# ── 3. Actual vs Predicted ────────────────────────────────────────────────────
def plot_actual_vs_predicted(y_test, predictions_dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Actual vs Predicted Delivery Time", fontsize=14, fontweight="bold")

    for ax, (name, preds) in zip(axes, predictions_dict.items()):
        color = COLORS.get(name, "#999")
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)

        ax.scatter(y_test, preds, alpha=0.15, s=8, color=color)
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Actual (min)", fontsize=10)
        ax.set_ylabel("Predicted (min)", fontsize=10)
        ax.set_title(f"{name}\nR²={r2:.3f}  MAE={mae:.2f} min", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "actual_vs_predicted.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


# ── 4. Model Comparison Bar Chart ────────────────────────────────────────────
def plot_model_comparison(y_test, predictions_dict):
    metrics = {}
    for name, preds in predictions_dict.items():
        metrics[name] = {
            "MAE":  mean_absolute_error(y_test, preds),
            "RMSE": mean_squared_error(y_test, preds, squared=False),
            "R²":   r2_score(y_test, preds),
        }

    metric_names = ["MAE", "RMSE", "R²"]
    x = np.arange(len(metric_names))
    width = 0.35
    model_names = list(metrics.keys())

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(model_names):
        vals = [metrics[name][m] for m in metric_names]
        bars = ax.bar(x + i * width, vals, width, label=name,
                      color=COLORS.get(name, "#aaa"), edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metric_names, fontsize=12)
    ax.set_title("Model Comparison – MAE / RMSE / R²", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


# ── Run all ───────────────────────────────────────────────────────────────────
def generate_all_plots(rf_model, feature_names, y_test, predictions_dict):
    print("\n=== Generating Visualizations ===")
    plot_feature_importance(rf_model, feature_names)
    plot_residuals(y_test, predictions_dict)
    plot_actual_vs_predicted(y_test, predictions_dict)
    plot_model_comparison(y_test, predictions_dict)
    print(f"\nAll plots saved to /{OUTPUT_DIR}/")
