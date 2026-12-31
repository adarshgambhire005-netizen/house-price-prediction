
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n========== HOUSE PRICE PREDICTION ==========\n")

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("Bosting_Housing.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())

# 2. Select input features and target
X = df[["RM", "LSTAT", "PTRATIO"]]
y = df["MEDV"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Create ML model
print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 8. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/house_price_model.pkl")

print("\nModel saved successfully!")
print("Location: models/house_price_model.pkl")
print("\n========== TRAINING COMPLETED ==========")
