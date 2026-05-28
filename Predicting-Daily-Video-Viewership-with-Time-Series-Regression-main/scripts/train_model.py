import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def make_synthetic_data(n=500):
    rng = np.random.RandomState(42)
    views_lag1 = rng.poisson(lam=100, size=n)
    views_lag7 = rng.poisson(lam=90, size=n)
    views_lag14 = rng.poisson(lam=85, size=n)
    noise = rng.normal(scale=10, size=n)
    # simple relationship
    views = 0.6 * views_lag1 + 0.25 * views_lag7 + 0.1 * views_lag14 + noise
    # rolling/aggregate feature (simulated)
    views_mean7 = (views_lag1 + views_lag7 + views_lag14) / 3.0
    df = pd.DataFrame({
        'views_lag1': views_lag1,
        'views_lag7': views_lag7,
        'views_lag14': views_lag14,
        'views_mean7': views_mean7,
        'views': views
    })
    return df


def train_and_save(model_path):
    df = make_synthetic_data()
    X = df[['views_lag1', 'views_lag7', 'views_lag14', 'views_mean7']]
    y = df['views']
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved model to {model_path}")


if __name__ == '__main__':
    repo_root = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(repo_root, 'model', 'model.pkl')
    train_and_save(model_path)
# Script for training the model
