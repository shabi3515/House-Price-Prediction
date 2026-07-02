import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import math
# ==============================
# Load Dataset
# ==============================
df = pd.read_csv("data/house_prices.csv")

# ==============================
# Explore Dataset
# ==============================

print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

print("\n========== DATASET INFO ==========\n")
df.info()

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# ==============================
# Separate Features and Target
# ==============================
print("\n========== FEATURE NAMES ==========\n")
print(df.columns)

X = df.drop("medv", axis=1)
y = df["medv"]

print("\n========== FEATURES (X) ==========\n")
print(X.head())

print("\n========== TARGET (y) ==========\n")
print(y.head())

# ==============================
# Split Dataset
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# ==============================
# Train Model
# ==============================

model = LinearRegression()

model.fit(X_train, y_train)

# ==============================
# Predictions
# ==============================

predictions = model.predict(X_test)
print("\n========== ACTUAL VS PREDICTED ==========\n")

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

print(comparison.head(10))

# ==============================
# Model Evaluation
# ==============================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = math.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========\n")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# ==============================
# Save Trained Model
# ==============================

joblib.dump(model, "models/house_price_model.pkl")

print("\nMachine Learning model saved successfully!")

print("\n========== FIRST 10 PREDICTIONS ==========\n")
print(predictions[:10])
# ==============================
# Predict Price for a New House
# ==============================

print("\n========== PREDICT NEW HOUSE ==========\n")

new_house = [[
    0.02731,   # crim
    0.0,       # zn
    7.07,      # indus
    0,         # chas
    0.469,     # nox
    6.421,     # rm
    78.9,      # age
    4.9671,    # dis
    2,         # rad
    242,       # tax
    17.8,      # ptratio
    396.90,    # b
    9.14       # lstat
]]

predicted_price = model.predict(new_house)

print(f"Predicted House Price: {predicted_price[0]:.2f}")

print("\n========== TRAIN TEST SPLIT ==========\n")
print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape :", y_test.shape)   
