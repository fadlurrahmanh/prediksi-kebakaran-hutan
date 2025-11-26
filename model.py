import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

def train_model():
    # Load dataset
    data = pd.read_csv("dataset/forestfires.csv")

    # Fitur iklim utama
    X = data[["temp", "RH", "wind", "rain"]]
    y = data["area"]  # target: luas kebakaran hutan

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model Random Forest untuk regresi
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Simpan model
    joblib.dump(model, "forest_fire_model.pkl")
    print("Model trained and saved as forest_fire_model.pkl")

def predict_fire(features):
    # Load model
    model = joblib.load("forest_fire_model.pkl")
    prediction = model.predict([features])
    return prediction[0]