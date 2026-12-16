# California Housing Price Prediction (Regression)

An end-to-end supervised machine learning regression project built in Google Colab using `scikit-learn` to predict median house values across California census block groups.

## Overview
- **Problem Type:** Tabular Regression
- **Target Variable:** `MedHouseVal` — Median house value for California districts (expressed in `$100,000` units)
- **Dataset:** `fetch_california_housing` from `scikit-learn` (20,640 samples, 8 numerical features)
- **Evaluation Metrics:** Root Mean Squared Error (`RMSE`) and Coefficient of Determination (`R²`)

## Features Used
| Feature | Description |
| :--- | :--- |
| `MedInc` | Median income in block group |
| `HouseAge` | Median house age in block group |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

## Methodology
1. **Train/Test Split:** 80% training / 20% hold-out test split (`random_state=42`).
2. **Preprocessing & Pipeline:** Feature standardization via `StandardScaler` bundled inside a `scikit-learn` `Pipeline` to prevent data leakage.
3. **Baseline & Iteration:**
   - **Baseline:** L2-regularized linear regression (`Ridge`)
   - **Improvements:** Hyperparameter tuning with 5-fold cross-validation (`GridSearchCV`), domain ratio feature engineering, and non-linear ensemble models (`RandomForestRegressor` / `HistGradientBoostingRegressor`).
4. **Model Serialization:** Saved the trained pipeline with `joblib` for reproducible inference.

## Results
| Model | Test RMSE ($100k) | Test R² | Notes |
| :--- | :---: | :---: | :--- |
| `StandardScaler` + `Ridge` (Baseline) | `<e.g. 0.7456>` | `<e.g. 0.5758>` | Linear baseline (`alpha=1.0`) |
| `HistGradientBoostingRegressor` *(optional)* | `<e.g. 0.4612>` | `<e.g. 0.8378>` | Captures non-linear feature & spatial interactions |

## Repository Structure
```text
├── notebooks/
│   └── california_housing_regression.ipynb   # Main Colab notebook with training & evaluation
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Ignored artifacts and cache files
└── README.md                                 # Project documentation
```

## How to Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the notebook:**
   Open `notebooks/california_housing_regression.ipynb` in Google Colab or Jupyter Notebook and run all cells.
