import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================================
# LOAD DATASET
# =====================================================

print("\nLoading Dataset...")

df = pd.read_csv("coin_Aave.csv")

print(f"Dataset Shape: {df.shape}")

# =====================================================
# PREPROCESSING
# =====================================================

print("\nPerforming Data Preprocessing...")

# Remove missing values
df.dropna(inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Extract date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Clean numeric columns if commas exist
numeric_cols = ["Open", "High", "Low", "Close", "Volume"]

for col in numeric_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

print("Preprocessing Completed Successfully!")

# =====================================================
# FEATURES & TARGET
# =====================================================

features = [
    "Open",
    "High",
    "Low",
    "Volume",
    "Year",
    "Month",
    "Day"
]

X = df[features]
y = df["Close"]

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print(f"\nTraining Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# =====================================================
# MODELS
# =====================================================

models = {

    "Linear Regression": {
        "model": LinearRegression(),
        "params": {}
    },

    "Decision Tree": {
        "model": DecisionTreeRegressor(
            random_state=42
        ),
        "params": {
            "max_depth": [5, 10, 15, 20],
            "min_samples_split": [2, 5, 10]
        }
    },

    "Random Forest": {
        "model": RandomForestRegressor(
            random_state=42
        ),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20, None]
        }
    },

    "Gradient Boosting": {
        "model": GradientBoostingRegressor(
            random_state=42
        ),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.01, 0.1],
            "max_depth": [3, 5]
        }
    }
}

# =====================================================
# TRAINING
# =====================================================

best_model = None
best_r2 = -999

results = []

print("\nStarting Model Training...")

for name, config in models.items():

    print("\n")
    print("=" * 70)
    print(f"TRAINING MODEL : {name}")
    print("=" * 70)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", config["model"])
    ])

    params = {}

    for key, value in config["params"].items():
        params[f"model__{key}"] = value

    if len(params) > 0:

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            cv=5,
            scoring="r2",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        model = grid.best_estimator_
        best_params = grid.best_params_

    else:

        pipeline.fit(X_train, y_train)

        model = pipeline
        best_params = {}

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append([
        name,
        mae,
        mse,
        rmse,
        r2
    ])

    # Save sample predictions
    pred_df = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    file_name = (
        name.replace(" ", "_")
        + "_predictions.csv"
    )

    pred_df.to_csv(file_name, index=False)

    # Display Results
    print("\nBest Hyperparameters:")
    print(best_params)

    print("\nPerformance Metrics")
    print("-" * 40)
    print(f"MAE      : {mae:.4f}")
    print(f"MSE      : {mse:.4f}")
    print(f"RMSE     : {rmse:.4f}")
    print(f"R² Score : {r2:.4f}")

    print("\nTop 5 Predictions")
    print("-" * 40)

    print(
        pred_df.head(5).round(2)
    )

    # Select best model
    if r2 > best_r2:
        best_r2 = r2
        best_model = model

# =====================================================
# FINAL COMPARISON
# =====================================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2"
    ]
)

print("\n")
print("=" * 90)
print("FINAL MODEL COMPARISON")
print("=" * 90)

print(
    results_df.round(4).to_string(index=False)
)

# =====================================================
# BEST MODEL
# =====================================================

best_row = results_df.loc[
    results_df["R2"].idxmax()
]

print("\n")
print("=" * 90)
print("BEST MODEL SELECTED")
print("=" * 90)

print(f"Model Name : {best_row['Model']}")
print(f"R² Score   : {best_row['R2']:.4f}")
print(f"RMSE       : {best_row['RMSE']:.4f}")

print("=" * 90)

# =====================================================
# SAVE FILES
# =====================================================

joblib.dump(
    best_model,
    "bitcoin_model.pkl"
)

results_df.to_csv(
    "model_results.csv",
    index=False
)

print("\nSaved Files:")
print("✔ bitcoin_model.pkl")
print("✔ model_results.csv")
print("✔ Individual prediction CSV files")

print("\nTraining Completed Successfully!")