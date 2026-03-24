from sklearn.ensemble import RandomForestRegressor, IsolationForest

def get_rul_model():
    return RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )


def get_anomaly_model():
    return IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )