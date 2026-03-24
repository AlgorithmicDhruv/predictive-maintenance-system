import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.features import add_rul, create_features, get_sensor_cols
from src.model import get_rul_model, get_anomaly_model

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error


def main():

    # ======================
    # LOAD DATA
    # ======================
    df = load_data("data/train_FD001.txt")

    # ======================
    # FEATURES
    # ======================
    df = add_rul(df)
    df = create_features(df)

    sensor_cols = get_sensor_cols(df)

    # ======================
    # RUL MODEL
    # ======================
    X = df.drop(columns=["engine_id", "cycle", "RUL"])
    y = df["RUL"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    rul_model = get_rul_model()
    rul_model.fit(X_train, y_train)

    preds = rul_model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)

    print("\n===== RUL MODEL =====")
    print("RMSE:", rmse)
    print("MAE:", mae)

    # ======================
    # ANOMALY DETECTION
    # ======================
    iso = get_anomaly_model()
    iso.fit(X[sensor_cols])

    df["anomaly_label"] = iso.predict(X[sensor_cols])
    df["anomaly_score"] = iso.decision_function(X[sensor_cols])

    # ======================
    # RISK SCORE
    # ======================
    df["rul_risk"] = 1 / (df["RUL"] + 1)
    df["anomaly_risk"] = -df["anomaly_score"]

    df["risk_score"] = 0.6 * df["rul_risk"] + 0.4 * df["anomaly_risk"]

    # ======================
    # ALERT SYSTEM 🚨
    # ======================
    RUL_THRESHOLD = 50
    RISK_THRESHOLD = df["risk_score"].quantile(0.90)

    def generate_alert(row):
        if row["RUL"] < RUL_THRESHOLD:
            return "CRITICAL"
        elif row["anomaly_label"] == -1:
            return "WARNING"
        elif row["risk_score"] > RISK_THRESHOLD:
            return "HIGH RISK"
        else:
            return "NORMAL"

    df["alert_status"] = df.apply(generate_alert, axis=1)

    # ======================
    # OUTPUT SAMPLE
    # ======================
    print("\n===== SAMPLE OUTPUT =====")
    print(df[[
        "engine_id",
        "cycle",
        "RUL",
        "anomaly_label",
        "risk_score",
        "alert_status"
    ]].head(20))

    # ======================
    # FEATURE IMPORTANCE
    # ======================
    importances = rul_model.feature_importances_
    feat_names = X.columns

    fi = pd.DataFrame({
        "feature": feat_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    print("\n===== TOP FEATURES =====")
    print(fi.head(10))

    plt.figure()
    plt.barh(fi["feature"][:10][::-1], fi["importance"][:10][::-1])
    plt.title("Top Feature Importance")
    plt.show()


if __name__ == "__main__":
    main()