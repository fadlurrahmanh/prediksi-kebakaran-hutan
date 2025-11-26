from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# ==========================================================
# 1. LOAD DATASET
# ==========================================================
df = pd.read_csv("forestfires.csv")

# Tambahkan label klasifikasi
df["fire"] = df["area"].apply(lambda x: 1 if x > 0 else 0)

# Pilih fitur penting saja
feature_cols = ["temp", "RH", "wind", "rain"]
X = df[feature_cols]
y = df["fire"]

# Training model
model = RandomForestClassifier(n_estimators=250, random_state=42)
model.fit(X, y)


# ==========================================================
# HALAMAN HOME
# ==========================================================
@app.route("/")
def home():
    return render_template("index.html")


# ==========================================================
# HALAMAN FORM PREDIKSI
# ==========================================================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        
        # Ambil data dari form
        temp = float(request.form["temp"])
        rh = float(request.form["rh"])
        wind = float(request.form["wind"])
        rain = float(request.form["rain"])

        # HARUS PAKAI URUTAN FEATURE YANG SAMA
        data_input = pd.DataFrame([{
            "temp": temp,
            "RH": rh,
            "wind": wind,
            "rain": rain
        }])

        # Prediksi
        pred = model.predict(data_input)[0]

        hasil = "🔥 Terjadi Kebakaran" if pred == 1 else "🌱 Tidak Terjadi Kebakaran"

        return render_template("predict.html", prediction=hasil)

    return render_template("form.html")


# ==========================================================
# RUN
# ==========================================================
if __name__ == "__main__":
    app.run(debug=True)
