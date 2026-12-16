import os, json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
REF_YEAR = 2020

df = pd.read_csv("car_price_prediction.csv")
data = df.copy().drop(columns=["ID"])

# ---------- cleaning (sama seperti notebook) ----------
data["Levy"] = pd.to_numeric(data["Levy"].replace("-", np.nan), errors="coerce")
data["Mileage"] = data["Mileage"].astype(str).str.replace(" km", "", regex=False).astype(float)
data["Turbo"] = data["Engine volume"].astype(str).str.contains("Turbo").astype(int)
data["Engine volume"] = (
    data["Engine volume"].astype(str).str.replace(" Turbo", "", regex=False).astype(float)
)
data["Doors"] = data["Doors"].map({"04-May": 4, "02-Mar": 2, ">5": 5})
data["Leather interior"] = data["Leather interior"].map({"Yes": 1, "No": 0})
data["Car age"] = REF_YEAR - data["Prod. year"]
data = data.drop(columns=["Prod. year"])

for c in data.select_dtypes(include=np.number).columns:
    data[c] = data[c].fillna(data[c].median())
for c in data.select_dtypes(exclude=np.number).columns:
    data[c] = data[c].fillna(data[c].mode()[0])

data = data.drop_duplicates()

def iqr_filter(d, col):
    q1, q3 = d[col].quantile(0.25), d[col].quantile(0.75)
    iqr = q3 - q1
    return d[(d[col] >= q1 - 1.5 * iqr) & (d[col] <= q3 + 1.5 * iqr)]

data = data[data["Price"] >= 500]
data = iqr_filter(data, "Price")
data = iqr_filter(data, "Mileage")
data = data.reset_index(drop=True)
print("Data setelah cleaning:", data.shape)

# ---------- split & pipeline ----------
X = data.drop(columns=["Price"])
y = data["Price"]
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
num_cols = X.select_dtypes(include=np.number).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                          min_frequency=20, sparse_output=False), cat_cols),
    ("num", StandardScaler(), num_cols),
])

rf = RandomForestRegressor(
    n_estimators=200, min_samples_split=5, min_samples_leaf=4,
    max_features=1.0, max_depth=None,
    random_state=RANDOM_STATE, n_jobs=-1,
)
model = TransformedTargetRegressor(
    regressor=Pipeline([("prep", prep), ("model", rf)]),
    func=np.log1p, inverse_func=np.expm1,
)

model.fit(X_train, y_train)

pred = model.predict(X_test)
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
print(f"Test R2={r2:.4f} | MAE={mae:,.0f} | RMSE={rmse:,.0f}")

# ---------- simpan model + info buat web ----------
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/car_model.joblib")

meta = {
    "features": X.columns.tolist(),
    "options": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
    "models_by_manufacturer": {
        m: sorted(g["Model"].unique().tolist())
        for m, g in X.groupby("Manufacturer")
    },
    "defaults": {"Levy": float(X["Levy"].median())},
    "ranges": {
        "Price_min": float(y.min()), "Price_max": float(y.max()),
    },
    "metrics": {"r2": float(r2), "mae": float(mae), "rmse": rmse},
    "ref_year": REF_YEAR,
}
with open("model/meta.json", "w") as f:
    json.dump(meta, f)
print("Tersimpan di folder model/")