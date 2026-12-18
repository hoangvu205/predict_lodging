import pandas as pd
import numpy as np
import joblib
import time
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from rf_model import ManualRandomForest, one_hot_encode

DATA_PATH = r'D:\\code\\random_forest\\data\\filter_outliers_v3.csv'
MODEL_DIR = r'D:\\code\\random_forest\\model'
RANDOM_STATE = 42
N_ITERATIONS = 5


def load_data(data_path):
    df = pd.read_csv(data_path)
    print("=== Data Overview ===")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nMissing Values:")
    print(df.isnull().sum())
    return df


def cross_validation_rf(X, y, n_folds=5, random_states=None):
    if random_states is None:
        random_states = [42, 43, 44, 45, 46]

    print(f"\n=== {n_folds}-Fold Cross Validation ===")

    rf = ManualRandomForest(n_estimators=100, max_depth=10, random_state=42)
    cv_results = rf.cross_validation(X, y, n_folds=n_folds, random_states=random_states)

    return rf, cv_results


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_data(DATA_PATH)

    X = df.drop(['id', 'url', 'price_vnd'], axis=1, errors='ignore')
    y = df['price_vnd']

    print("\n=== After One-Hot Encoding ===")
    from rf_model import one_hot_encode
    X = one_hot_encode(X)
    print("New features count:", X.shape[1])
    print("Shape:", X.shape)

    print("\n=== 5-Fold Cross Validation ===")
    rf, cv_results = cross_validation_rf(X, y, n_folds=N_ITERATIONS)

    print("\n=== Train Final Model on Full Data ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    final_r2 = r2_score(y_test, y_pred)
    final_mae = mean_absolute_error(y_test, y_pred)
    final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"Final R2: {final_r2:.4f}")
    print(f"Final MAE: {final_mae:,.0f} VND")
    print(f"Final RMSE: {final_rmse:,.0f} VND")
    print(f"Training time: {rf.training_time:.2f} seconds")

    model_path = os.path.join(MODEL_DIR, 'random_forest_rent_basic.pkl')
    rf.save(model_path)
    print(f"Model saved to: {model_path}")

    features = X.columns.tolist()
    features_path = os.path.join(MODEL_DIR, 'model_features_basic.pkl')
    joblib.dump(features, features_path)
    print(f"Features saved to: {features_path}")

    log_data = {
        'dataset': 'filter_outliers_v3.csv',
        'total_records': df.shape[0],
        'encoding': 'one-hot',
        'n_features': len(features),
        'cv_r2_mean': cv_results['r2_mean'],
        'cv_r2_std': cv_results['r2_std'],
        'cv_mae_mean': cv_results['mae_mean'],
        'cv_mae_std': cv_results['mae_std'],
        'cv_rmse_mean': cv_results['rmse_mean'],
        'cv_rmse_std': cv_results['rmse_std'],
        'training_time_mean': cv_results['training_time_mean'],
        'final_r2': final_r2,
        'final_mae': final_mae,
        'final_rmse': final_rmse,
        'model_params': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42
        }
    }

    log_path = os.path.join(MODEL_DIR, 'basic_cv_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=4)
    print(f"CV log saved to: {log_path}")

    importances = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\n=== Top 10 Feature Importance ===")
    for i, row in importances.head(10).iterrows():
        try:
            feat_name = str(row.feature)[:30]
        except:
            feat_name = "unknown"
        print(f"  {i+1}. {feat_name}: {row.importance:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()