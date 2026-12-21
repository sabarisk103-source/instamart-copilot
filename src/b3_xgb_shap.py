import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DB_PATH = Path("data/instamart.db")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# 1. Load tables from SQLite
con = sqlite3.connect(DB_PATH)
customers = pd.read_sql("SELECT * FROM customers", con)
orders = pd.read_sql("SELECT * FROM orders", con)
con.close()

# 2. Clean timestamps and completed orders
orders["order_ts"] = pd.to_datetime(orders["order_ts"], errors="coerce")
customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")

completed = orders[orders["status"].str.lower() == "completed"].copy()
max_ts = completed["order_ts"].max()
cutoff_ts = max_ts - pd.Timedelta(days=30)

# 3. Leakage-controlled split in time:
#    Features from orders <= cutoff_ts; Target = no completed order in (cutoff_ts, max_ts]
hist = completed[completed["order_ts"] <= cutoff_ts].copy()
future = completed[completed["order_ts"] > cutoff_ts].copy()

rfm = (
    hist.groupby("customer_id")
    .agg(
        last_order=("order_ts", "max"),
        frequency=("order_id", "nunique"),
        monetary=("order_amount", "sum"),
        avg_discount=("discount_pct", "mean"),
        avg_delivery_min=("delivery_minutes", "mean"),
    )
    .reset_index()
)
rfm["recency"] = (cutoff_ts - rfm["last_order"]).dt.days
rfm = rfm.drop(columns=["last_order"])

active_in_future = set(future["customer_id"].unique())
rfm["lapsed"] = (~rfm["customer_id"].isin(active_in_future)).astype(int)

# 4. Merge customer demographics
df = rfm.merge(
    customers[["customer_id", "city", "age", "gender", "signup_date"]],
    on="customer_id",
    how="left",
)
df["tenure_days"] = (cutoff_ts - df["signup_date"]).dt.days.fillna(0)
df = df.drop(columns=["customer_id", "signup_date"])

print(f"Dataset shape: {df.shape} | Lapsed rate: {df['lapsed'].mean():.2%}")

X = df.drop(columns=["lapsed"])
y = df["lapsed"].astype(int)

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train & compare 3 models
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    ),
}

results = []
best_name, best_auc, best_pipe = None, -1.0, None

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "model": name,
        "f1": round(float(f1_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }
    results.append(metrics)

    if name in ("RandomForest", "XGBoost") and metrics["roc_auc"] > best_auc:
        best_auc = metrics["roc_auc"]
        best_name = name
        best_pipe = pipe

print("\n=== MODEL COMPARISON (Holdout Test Set) ===")
results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
print(results_df.to_string(index=False))

# 6. SHAP explainability on the best tree model
X_test_transformed = best_pipe.named_steps["prep"].transform(X_test)
feature_names = best_pipe.named_steps["prep"].get_feature_names_out()
explainer = shap.TreeExplainer(best_pipe.named_steps["clf"])
shap_values = explainer.shap_values(X_test_transformed)

if isinstance(shap_values, list):
    shap_matrix = np.abs(shap_values[1])
elif shap_values.ndim == 3:
    shap_matrix = np.abs(shap_values[:, :, 1])
else:
    shap_matrix = np.abs(shap_values)

mean_abs_shap = shap_matrix.mean(axis=0)
top_idx = np.argsort(mean_abs_shap)[::-1][:5]
top_shap = [
    {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
    for i in top_idx
]

print(f"\n=== TOP 5 SHAP FEATURES ({best_name}) ===")
for item in top_shap:
    print(f"  {item['feature']}: {item['mean_abs_shap']}")

summary = {"comparison": results, "best_tree_model": best_name, "top_shap": top_shap}
(OUT_DIR / "xgb_shap_metrics.json").write_text(json.dumps(summary, indent=2))
joblib.dump(best_pipe, OUT_DIR / "lapse_model_best.joblib")