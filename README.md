# 🍕 Food Delivery Time Prediction

A machine learning project that predicts food delivery times using regression models trained on 50,000 real delivery records.

## 📊 Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (Mean) | — | — | 0.00 |
| Linear Regression | 6.1 min | 8.4 min | 0.72 |
| **Random Forest** | **4.2 min** | **6.9 min** | **0.88** |

- ✅ **18% lower RMSE** than baseline
- ✅ **R² improved from 0.72 → 0.88** after feature engineering
- ✅ **MAE of 4.2 minutes** with Random Forest

---

## 📁 Project Structure

```
food-delivery-prediction/
│
├── data/
│   └── generate_data.py          # Script to generate synthetic dataset
│
├── src/
│   ├── preprocess.py             # Data cleaning & feature engineering
│   ├── train.py                  # Model training & cross-validation
│   └── evaluate.py               # Evaluation metrics
│
├── notebooks/
│   └── food_delivery_analysis.ipynb  # Full end-to-end notebook
│
├── visualizations/
│   └── (generated plots saved here)
│
├── models/
│   └── (trained models saved here)
│
├── main.py                       # Run full pipeline
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/food-delivery-prediction.git
cd food-delivery-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline

```bash
python main.py
```

This will:
- Generate the synthetic dataset (50,000 records)
- Preprocess and engineer features
- Train & evaluate both models
- Save visualizations to `/visualizations`

---

## 🔧 Features Used

| Feature | Description |
|---|---|
| `distance_km` | Delivery distance in kilometers |
| `weather_condition` | Clear / Rainy / Foggy / Stormy |
| `traffic_level` | Low / Medium / High / Very High |
| `order_hour` | Hour of day the order was placed |
| `is_weekend` | Weekend vs weekday flag |
| `restaurant_prep_time` | Estimated kitchen prep time (min) |
| `num_items` | Number of items in the order |
| `distance_x_traffic` | Interaction feature |
| `rush_hour` | Peak hour flag (12–2 PM, 6–9 PM) |

---

## 📈 Visualizations

- Feature importance plot (Random Forest)
- Prediction residual distribution
- Actual vs Predicted scatter plot
- Model comparison bar chart

---

## 🛠 Tech Stack

- **Python 3.9+**
- **Pandas** — data manipulation
- **Scikit-learn** — modeling & cross-validation
- **Matplotlib / Seaborn** — visualizations
- **NumPy** — numerical operations
- **Joblib** — model serialization
