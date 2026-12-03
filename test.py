
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from neural_network_generator import Neural_Network


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("carbon_footprint_dataset.csv")

print("\n========== DATASET INFORMATION ==========")
print(df.describe())
print(df.info())
print(df.head())


# ==========================================
# 2. SELECT INPUT AND OUTPUT FEATURES
# ==========================================

input_cols = [
    'transport_km',
    'electricity_kwh',
    'meat_meals',
    'plant_meals',
    'waste_kg'
]

output_cols = [
    'transport_emissions',
    'electricity_emissions',
    'food_emissions',
    'waste_emissions',
    'monthly_carbon_footprint',
    'annual_carbon_footprint'
]

X = df[input_cols]
y = df[output_cols]


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

if X.isnull().any().any() or y.isnull().any().any():
    raise ValueError("Dataset contains missing values. Clean them first.")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Input data contains infinite or invalid values.")

if not np.isfinite(y.to_numpy(dtype=float)).all():
    raise ValueError("Output data contains infinite or invalid values.")


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== DATA SPLIT ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 5. FEATURE SCALING
# ==========================================

X_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train = X_scaler.fit_transform(X_train)
X_test = X_scaler.transform(X_test)

y_train = y_scaler.fit_transform(y_train)
y_test = y_scaler.transform(y_test)


# ==========================================
# 6. INITIALIZE NEURAL NETWORK
# ==========================================

model = Neural_Network(
    input_size=X_train.shape[1],
    hidden_size=8192,
    output_size=y_train.shape[1],
    learning_rate=0.0005
)


# ==========================================
# 7. TRAIN NEURAL NETWORK
# ==========================================

print("\n========== TRAINING ==========")

history = model.train(
    X_train,
    y_train,
    epochs=500
)


# ==========================================
# 8. TEST NEURAL NETWORK
# ==========================================

print("\n========== TESTING ==========")

predictions_scaled = model.predict(X_test)

# Convert predictions back to original units
predictions = y_scaler.inverse_transform(predictions_scaled)
actual = y_scaler.inverse_transform(y_test)


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

mse = mean_squared_error(actual, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(actual, predictions)
r2 = r2_score(actual, predictions, multioutput='uniform_average')

print("\n========== MODEL PERFORMANCE ==========")
print("MSE :", mse)
print("RMSE:", rmse)
print("MAE :", mae)
print("R2  :", r2)


# ==========================================
# 10. DISPLAY PREDICTIONS
# ==========================================

results = pd.DataFrame(
    predictions,
    columns=output_cols
)

actual_results = pd.DataFrame(
    actual,
    columns=[col + "_actual" for col in output_cols]
)

comparison = pd.concat(
    [actual_results.reset_index(drop=True),
     results.add_suffix("_predicted").reset_index(drop=True)],
    axis=1
)

print("\n========== PREDICTION COMPARISON ==========")
print(comparison.head(10))



import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. GET PREDICTIONS
# ==========================================

predictions_scaled = model.predict(X_test)

# Convert scaled values back to original units
predictions = y_scaler.inverse_transform(predictions_scaled)
actual = y_scaler.inverse_transform(y_test)


# ==========================================
# 2. BASELINE MODEL
# ==========================================

# Baseline predicts the training-set mean
mean_prediction_scaled = np.tile(
    np.mean(y_train, axis=0),
    (len(y_test), 1)
)

baseline_predictions = y_scaler.inverse_transform(
    mean_prediction_scaled
)


# ==========================================
# 3. INDIVIDUAL OUTPUT EVALUATION
# ==========================================

print("\n========== INDIVIDUAL OUTPUT PERFORMANCE ==========")

for i, col in enumerate(output_cols):

    actual_col = actual[:, i]
    predicted_col = predictions[:, i]
    baseline_col = baseline_predictions[:, i]

    # Neural Network metrics
    nn_r2 = r2_score(actual_col, predicted_col)
    nn_mae = mean_absolute_error(actual_col, predicted_col)
    nn_rmse = np.sqrt(
        mean_squared_error(actual_col, predicted_col)
    )

    # Baseline metrics
    base_r2 = r2_score(actual_col, baseline_col)
    base_mae = mean_absolute_error(actual_col, baseline_col)
    base_rmse = np.sqrt(
        mean_squared_error(actual_col, baseline_col)
    )

    print(f"\nOUTPUT: {col}")

    print("Neural Network:")
    print(f"R2   : {nn_r2:.4f}")
    print(f"MAE  : {nn_mae:.4f}")
    print(f"RMSE : {nn_rmse:.4f}")

    print("Mean Baseline:")
    print(f"R2   : {base_r2:.4f}")
    print(f"MAE  : {base_mae:.4f}")
    print(f"RMSE : {base_rmse:.4f}")


# ==========================================
# 4. ACTUAL VS PREDICTED PLOTS
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

axes = axes.flatten()

for i, col in enumerate(output_cols):

    ax = axes[i]

    actual_col = actual[:, i]
    predicted_col = predictions[:, i]

    # Scatter plot
    ax.scatter(
        actual_col,
        predicted_col,
        alpha=0.6
    )

    # Perfect prediction reference line
    min_val = min(actual_col.min(), predicted_col.min())
    max_val = max(actual_col.max(), predicted_col.max())

    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--"
    )

    ax.set_title(col)
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")

    ax.grid(True, alpha=0.3)

plt.suptitle(
    "Actual vs Predicted Carbon Emissions",
    fontsize=16
)

plt.tight_layout()
plt.show()


# ==========================================
# 5. OVERALL PERFORMANCE
# ==========================================

print("\n========== OVERALL MODEL PERFORMANCE ==========")

print("MSE :", mean_squared_error(actual, predictions))
print("RMSE:", np.sqrt(mean_squared_error(actual, predictions)))
print("MAE :", mean_absolute_error(actual, predictions))

print(
    "R2  :",
    r2_score(
        actual,
        predictions,
        multioutput="uniform_average"
    )
)


# Monthly footprint consistency
predicted_monthly = predictions[:, 4]
predicted_monthly_sum = np.sum(predictions[:, :4], axis=1)

# Annual footprint consistency
predicted_annual = predictions[:, 5]
predicted_annual_from_monthly = predicted_monthly * 12

print(
    "Monthly consistency MAE:",
    np.mean(np.abs(predicted_monthly - predicted_monthly_sum))
)

print(
    "Annual consistency MAE:",
    np.mean(np.abs(predicted_annual - predicted_annual_from_monthly))
)

import numpy as np

np.savez(
    "trained_model.npz",
    W1=model.W1,
    b1=model.b1,
    W2=model.W2,
    b2=model.b2
)

print("Model saved successfully!")