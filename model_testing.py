
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from neural_network_generator import Neural_Network


# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

data = np.load("trained_model.npz")

# Automatically determine architecture from saved weights
input_size = data["W1"].shape[0]
hidden_size = data["W1"].shape[1]
output_size = data["W2"].shape[1]

model = Neural_Network(
    input_size=input_size,
    hidden_size=hidden_size,
    output_size=output_size,
    learning_rate=0.0005
)

model.W1 = data["W1"]
model.b1 = data["b1"]
model.W2 = data["W2"]
model.b2 = data["b2"]

print("Model loaded successfully!")
print("Architecture:", input_size, "-", hidden_size, "-", output_size)


# ==========================================
# 2. LOAD SCALERS
# ==========================================

X_scaler = joblib.load("X_scaler.pkl")
y_scaler = joblib.load("y_scaler.pkl")


# ==========================================
# 3. LOAD DATASET
# ==========================================

df = pd.read_csv("carbon_footprint_dataset.csv")

input_cols = [
    "transport_km",
    "electricity_kwh",
    "meat_meals",
    "plant_meals",
    "waste_kg"
]

output_cols = [
    "transport_emissions",
    "electricity_emissions",
    "food_emissions",
    "waste_emissions",
    "monthly_carbon_footprint",
    "annual_carbon_footprint"
]

X = df[input_cols]
y = df[output_cols]


# ==========================================
# 4. RECREATE TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# IMPORTANT:
# test_size and random_state MUST match your training script.


# ==========================================
# 5. SCALE TEST INPUTS
# ==========================================

X_test_scaled = X_scaler.transform(X_test)


# ==========================================
# 6. GENERATE PREDICTIONS
# ==========================================

predictions_scaled = model.predict(X_test_scaled)

predictions = y_scaler.inverse_transform(
    predictions_scaled
)

actual_values = y_test.to_numpy()


# ==========================================
# 7. ACTUAL VS PREDICTED
# ==========================================

print("\n========== ACTUAL VS PREDICTED ==========")

for i, column in enumerate(output_cols):

    comparison = pd.DataFrame({
        "Actual": actual_values[:, i],
        "Predicted": predictions[:, i],
        "Absolute Error": np.abs(
            actual_values[:, i] - predictions[:, i]
        )
    })

    print(f"\n========== {column} ==========")
    print(comparison.round(3).to_string(index=False))


# ==========================================
# 8. MODEL PERFORMANCE
# ==========================================

print("\n========== MODEL PERFORMANCE ==========")

for i, column in enumerate(output_cols):

    actual = actual_values[:, i]
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print(f"\n{column}")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


# ==========================================
# 9. SAVE COMPARISON
# ==========================================

comparison_results = pd.DataFrame()

for i, column in enumerate(output_cols):

    comparison_results[f"{column}_actual"] = actual_values[:, i]
    comparison_results[f"{column}_predicted"] = predictions[:, i]
    comparison_results[f"{column}_error"] = np.abs(
        actual_values[:, i] - predictions[:, i]
    )

comparison_results.to_csv(
    "actual_vs_predicted.csv",
    index=False
)

print("\nComparison saved to actual_vs_predicted.csv")
