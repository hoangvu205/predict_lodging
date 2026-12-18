import numpy as np
import pandas as pd
import joblib
import time
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class ManualRandomForest:
    def __init__(self, n_estimators=100, max_depth=10, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = None
        self.feature_importances_ = None
        self.training_time = 0

    def fit(self, X, y):
        start_time = time.time()
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.model.fit(X, y)
        self.training_time = time.time() - start_time
        self.feature_importances_ = self.model.feature_importances_
        return self

    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not fitted yet. Call 'fit' first.")
        return self.model.predict(X)

    def cross_validation(self, X, y, n_folds=5, random_states=None):
        if random_states is None:
            random_states = [42, 43, 44, 45, 46]

        mae_scores = []
        mse_scores = []
        rmse_scores = []
        r2_scores = []
        training_times = []

        for i, rs in enumerate(random_states):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=rs
            )

            rf = ManualRandomForest(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=rs
            )
            rf.fit(X_train, y_train)

            y_pred = rf.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            mae_scores.append(mae)
            mse_scores.append(mse)
            rmse_scores.append(rmse)
            r2_scores.append(r2)
            training_times.append(rf.training_time)

        r2_mean = np.mean(r2_scores)
        r2_std = np.std(r2_scores)
        mae_mean = np.mean(mae_scores)
        mae_std = np.std(mae_scores)
        rmse_mean = np.mean(rmse_scores)
        rmse_std = np.std(rmse_scores)
        training_time_mean = np.mean(training_times)

        return {
            'r2_scores': r2_scores,
            'r2_mean': r2_mean,
            'r2_std': r2_std,
            'mae_scores': mae_scores,
            'mae_mean': mae_mean,
            'mae_std': mae_std,
            'rmse_scores': rmse_scores,
            'rmse_mean': rmse_mean,
            'rmse_std': rmse_std,
            'training_times': training_times,
            'training_time_mean': training_time_mean
        }

    def save(self, path):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)


def target_encoding_train_test(X_train, X_test, y_train, column):
    encoding_dict = {}
    overall_mean = float(y_train.mean())

    for category in X_train[column].unique():
        mask = X_train[column] == category
        mean_val = float(y_train[mask].mean())
        encoding_dict[category] = mean_val

    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()

    X_train_encoded[column] = X_train_encoded[column].map(encoding_dict).fillna(overall_mean)
    X_test_encoded[column] = X_test_encoded[column].map(encoding_dict).fillna(overall_mean)

    return X_train_encoded, X_test_encoded, encoding_dict


def one_hot_encode(X, columns=['ward', 'district'], drop_first=True):
    X_encoded = pd.get_dummies(X, columns=columns, drop_first=drop_first)
    return X_encoded