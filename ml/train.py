import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier
import pickle
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DB_CONN = "postgresql+psycopg2://airflow:airflow@postgres:5432/stocks"
MODEL_PATH = "/opt/airflow/ml/model.pkl"
SCALER_PATH = "/opt/airflow/ml/scaler.pkl"

FEATURES = ["open", "high", "low", "close", "volume", "sma_7", "sma_30", "daily_return", "volatility_7", "volume_spike"]
TARGET = "target"

def load_data(engine):
    logger.info("Loading features from processed.stock_features...")
    df = pd.read_sql("SELECT * FROM processed.stock_features", engine)
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df.sort_values(["ticker", "date"])
    logger.info(f"Loaded {len(df)} rows across {df['ticker'].nunique()} tickers")
    return df

def split_data(df):
    df["date"] = pd.to_datetime(df["date"])
    cutoff = df["date"].quantile(0.8)
    logger.info(f"Train: before {cutoff.date()} | Test: after {cutoff.date()}")
    train = df[df["date"] <= cutoff]
    test  = df[df["date"] > cutoff]
    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_test  = test[FEATURES]
    y_test  = test[TARGET]
    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test, test

def train_model(X_train, y_train):
    logger.info("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    logger.info("Training XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    logger.info("Training complete!")
    return model, scaler

def evaluate_model(model, scaler, X_test, y_test):
    X_test_scaled = scaler.transform(X_test)
    preds = model.predict(X_test_scaled)
    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec  = recall_score(y_test, preds)
    f1   = f1_score(y_test, preds)
    cm   = confusion_matrix(y_test, preds)
    logger.info("=" * 40)
    logger.info(f"  Accuracy  : {acc:.4f}")
    logger.info(f"  Precision : {prec:.4f}")
    logger.info(f"  Recall    : {rec:.4f}")
    logger.info(f"  F1 Score  : {f1:.4f}")
    logger.info(f"  Confusion Matrix:\n{cm}")
    logger.info("=" * 40)
    return preds, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

def save_predictions(test_df, preds, metrics, engine):
    logger.info("Saving predictions to ml.predictions...")
    result_df = test_df[["ticker", "date"] + FEATURES + [TARGET]].copy()
    result_df["prediction"] = preds
    result_df["correct"] = (result_df["prediction"] == result_df[TARGET]).astype(int)

    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS ml;"))
        conn.execute(text("DROP TABLE IF EXISTS ml.predictions;"))

    result_df.to_sql("predictions", engine, schema="ml", if_exists="replace", index=False)
    logger.info(f"Saved {len(result_df)} predictions")

    metrics_df = pd.DataFrame([metrics])
    metrics_df["run_at"] = pd.Timestamp.now()
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS ml.metrics;"))
    metrics_df.to_sql("metrics", engine, schema="ml", if_exists="replace", index=False)
    logger.info("Saved metrics to ml.metrics")

def save_model(model, scaler):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"Model saved to {MODEL_PATH}")

def feature_importance(model):
    importance = dict(zip(FEATURES, model.feature_importances_))
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    logger.info("Feature Importance:")
    for feat, score in importance.items():
        bar = "█" * int(score * 100)
        logger.info(f"  {feat:<20} {bar} {score:.4f}")

def run():
    engine = create_engine(DB_CONN)
    df = load_data(engine)
    X_train, X_test, y_train, y_test, test_df = split_data(df)
    model, scaler = train_model(X_train, y_train)
    preds, metrics = evaluate_model(model, scaler, X_test, y_test)
    save_predictions(test_df, preds, metrics, engine)
    save_model(model, scaler)
    feature_importance(model)
    logger.info("✅ ML Pipeline complete!")

if __name__ == "__main__":
    run()
