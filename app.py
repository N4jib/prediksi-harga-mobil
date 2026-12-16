import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

model = joblib.load("model/car_model.joblib")
with open("model/meta.json") as f:
    meta = json.load(f)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/meta")
def get_meta():
    return jsonify(meta)


@app.route("/api/predict", methods=["POST"])
def predict():
    d = request.get_json()
    try:
        levy = d.get("levy")
        row = {
            "Levy": float(levy) if levy not in (None, "") else meta["defaults"]["Levy"],
            "Manufacturer": d["manufacturer"],
            "Model": d["model"],
            "Category": d["category"],
            "Leather interior": 1 if d["leather"] == "Yes" else 0,
            "Fuel type": d["fuel"],
            "Engine volume": float(d["engine"]),
            "Mileage": float(d["mileage"]),
            "Cylinders": float(d["cylinders"]),
            "Gear box type": d["gearbox"],
            "Drive wheels": d["drive"],
            "Doors": int(d["doors"]),
            "Wheel": d["wheel"],
            "Color": d["color"],
            "Airbags": int(d["airbags"]),
            "Turbo": 1 if d["turbo"] == "Yes" else 0,
            "Car age": meta["ref_year"] - int(d["year"]),
        }
    except (KeyError, ValueError, TypeError) as e:
        return jsonify(error=f"Input tidak valid: {e}"), 400

    X = pd.DataFrame([row])[meta["features"]]
    price = float(model.predict(X)[0])
    return jsonify(price=round(price, 2))


if __name__ == "__main__":
    app.run(debug=True)