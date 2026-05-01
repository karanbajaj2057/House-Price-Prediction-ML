
# ============================================
# 🏠 House Price Prediction - Main Pipeline
# ============================================

# 📌 Import Libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split

# 📌 Import from src/
from src.data_loader import load_data
from src.preprocess import clean_data
from src.feature_engineering import add_features
from src.train import train_models
from src.evaluate import evaluate_model
from src.predict import predict

# ============================================
# 📁 Create Required Folders
# ============================================
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ============================================
# 📥 Step 1: Load Data
# ============================================
print("📥 Loading data...")
df = load_data("data/raw/housing_data.csv")

print("\n🔍 Data Preview:")
print(df.head())

# ============================================
# 🧹 Step 2: Data Cleaning
# ============================================
print("\n🧹 Cleaning data...")
df = clean_data(df)

# ============================================
# ⚙️ Step 3: Feature Engineering
# ============================================
print("\n⚙️ Adding features...")
df = add_features(df)

# ============================================
# 📊 Step 4: Split Data
# ============================================
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# 🤖 Step 5: Train Models
# ============================================
print("\n🤖 Training models...")
lr_model, rf_model = train_models(X_train, y_train)

# ============================================
# 📈 Step 6: Evaluate Models
# ============================================
print("\n📊 Evaluating models...")

lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

lr_metrics = evaluate_model(y_test, lr_pred)
rf_metrics = evaluate_model(y_test, rf_pred)

print("\n🔹 Linear Regression Metrics:")
for k, v in lr_metrics.items():
    print(f"{k}: {v}")

print("\n🔹 Random Forest Metrics:")
for k, v in rf_metrics.items():
    print(f"{k}: {v}")

# ============================================
# 🏆 Step 7: Select Best Model
# ============================================
best_model = rf_model
print("\n🏆 Best Model Selected: Random Forest")

# ============================================
# 💾 Step 8: Save Model
# ============================================
model_path = "models/house_price_model.pkl"
joblib.dump(best_model, model_path)

print(f"\n💾 Model saved at: {model_path}")

# ============================================
# 📊 Step 9: Visualization
# ============================================
print("\n📊 Generating visualization...")

plt.figure(figsize=(6, 4))
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")

plot_path = "outputs/prediction_plot.png"
plt.savefig(plot_path)
plt.close()

print(f"📁 Plot saved at: {plot_path}")

# ============================================
# 🔮 Step 10: Sample Prediction
# ============================================
print("\n🔮 Making sample prediction...")

# Format: [area, bedrooms, bathrooms, age, price_per_sqft]
sample = pd.DataFrame([{
    "area": 2000,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 5,
    "price_per_sqft": 2000 / 2000  # must match feature engineering
}])

prediction = predict(best_model, sample)

print(f"\n💰 Predicted House Price: ₹{prediction[0]:,.2f}")

# ============================================
# ✅ DONE
# ============================================
print("\n✅ Pipeline completed successfully!")

