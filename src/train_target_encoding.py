"""
Train Random Forest with Target Encoding - Code tay
Dữ liệu: D:\code\random_forest\data\filter_outliers_v3.csv
Mục tiêu: Train model dùng Target Encoding + 5-Fold CV + lưu model
"""

import pandas as pd
import numpy as np
import joblib
import time
import json
import os

# Import custom RF class
from rf_model import ManualRandomForest, target_encoding_train_test
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===== CONFIG =====
DATA_PATH = r'D:\\code\\random_forest\\data\\filter_outliers_30f_v1.csv'
MODEL_DIR = r'D:\\code\\random_forest\\model'
RANDOM_STATE = 42
N_ITERATIONS = 5  # 5-Fold CV


def load_data(data_path):
    """Load dataset."""
    df = pd.read_csv(data_path)
    print("=== Data Overview ===")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nMissing Values:")
    print(df.isnull().sum())
    return df


def cross_validation_rf_with_target_encoding(X, y, n_folds=5, random_states=None):
    """
    5-Fold Cross Validation với Target Encoding.
    Quan trọng: Target encoding phải được tính từ training fold thôi,
    không dùng toàn bộ dữ liệu (tránh data leakage).
    """
    if random_states is None:
        random_states = [42, 43, 44, 45, 46]

    print(f"\n=== 5-Fold Cross Validation (Target Encoding) ===")

    mae_scores = []
    mse_scores = []
    rmse_scores = []
    r2_scores = []
    training_times = []

    for i, rs in enumerate(random_states):
        print(f"\n--- Round {i+1} (random_state={rs}) ---")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=rs
        )

        # Target Encoding (chỉ dùng training data để tính encoding!)
        X_train_encoded = X_train.copy()
        X_test_encoded = X_test.copy()

        # Encode ward
        X_train_encoded, X_test_encoded, ward_encoding = target_encoding_train_test(
            X_train_encoded, X_test_encoded, y_train, 'ward'
        )

        # Encode district
        X_train_encoded, X_test_encoded, district_encoding = target_encoding_train_test(
            X_train_encoded, X_test_encoded, y_train, 'district'
        )

        # Overall mean (fallback)
        overall_mean = float(y_train.mean())

        print(f"Ward encoding classes: {len(ward_encoding)}")
        print(f"District encoding classes: {len(district_encoding)}")

        # Train model sử dụng class ManualRandomForest
        rf = ManualRandomForest(n_estimators=100, max_depth=10, random_state=rs)
        rf.fit(X_train_encoded, y_train)
        training_times.append(rf.training_time)

        # Predict
        y_pred = rf.predict(X_test_encoded)

        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        mae_scores.append(mae)
        mse_scores.append(mse)
        rmse_scores.append(rmse)
        r2_scores.append(r2)

        print(f"MAE: {mae:,.0f} VND")
        print(f"RMSE: {rmse:,.0f} VND")
        print(f"R2: {r2:.4f}")
        print(f"Training time: {rf.training_time:.2f} seconds")

    # Summary
    r2_mean = np.mean(r2_scores)
    r2_std = np.std(r2_scores)
    mae_mean = np.mean(mae_scores)
    mae_std = np.std(mae_scores)
    rmse_mean = np.mean(rmse_scores)
    rmse_std = np.std(rmse_scores)
    training_time_mean = np.mean(training_times)

    print(f"\n=== 5-Fold CV Summary ===")
    print(f"R2: Mean = {r2_mean:.4f}, Std = {r2_std:.4f}")
    print(f"MAE: Mean = {mae_mean:,.0f} VND, Std = {mae_std:,.0f} VND")
    print(f"RMSE: Mean = {rmse_mean:,.0f} VND, Std = {rmse_std:,.0f} VND")
    print(f"Training time: Mean = {training_time_mean:.2f} seconds")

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
        'training_time_mean': training_time_mean,
        'ward_encoding': ward_encoding if 'ward_encoding' in dir() else {},
        'district_encoding': district_encoding if 'district_encoding' in dir() else {}
    }


def main():
    """Hàm chính."""
    # Ensure model directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load data
    df = load_data(DATA_PATH)

    # Prepare features and target
    X = df.drop(['id', 'url', 'price_vnd'], axis=1, errors='ignore')
    y = df['price_vnd']

    # 5-Fold Cross Validation với Target Encoding
    cv_results = cross_validation_rf_with_target_encoding(X, y, n_folds=N_ITERATIONS)

    # Train final model on full data sử dụng encoding từ fold cuối
    print("\n=== Train Final Model on Full Data ===")

    # Use last random state's encoding
    rs = 46  # Last random state
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=rs
    )

    # Target Encoding
    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()

    # Encode ward
    X_train_encoded, X_test_encoded, ward_encoding = target_encoding_train_test(
        X_train_encoded, X_test_encoded, y_train, 'ward'
    )

    # Encode district
    X_train_encoded, X_test_encoded, district_encoding = target_encoding_train_test(
        X_train_encoded, X_test_encoded, y_train, 'district'
    )

    overall_mean = float(y_train.mean())

    # Train model sử dụng class ManualRandomForest
    rf = ManualRandomForest(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train_encoded, y_train)

    # Evaluate
    y_pred = rf.predict(X_test_encoded)
    final_r2 = r2_score(y_test, y_pred)
    final_mae = mean_absolute_error(y_test, y_pred)
    final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"Final R2: {final_r2:.4f}")
    print(f"Final MAE: {final_mae:,.0f} VND")
    print(f"Final RMSE: {final_rmse:,.0f} VND")
    print(f"Training time: {rf.training_time:.2f} seconds")

    # Save model
    model_path = os.path.join(MODEL_DIR, 'random_forest_rent_target_encoding.pkl')
    rf.save(model_path)
    print(f"\nModel saved to: {model_path}")

    # Save feature columns
    features = X_train_encoded.columns.tolist()
    features_path = os.path.join(MODEL_DIR, 'model_features_target_encoding.pkl')
    joblib.dump(features, features_path)
    print(f"Features saved to: {features_path}")

    # Save CV log
    log_data = {
        'dataset': 'filter_outliers_v3.csv',
        'total_records': df.shape[0],
        'encoding': 'target_encoding',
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
        },
        'n_ward_classes': len(cv_results.get('ward_encoding', {})),
        'n_district_classes': len(cv_results.get('district_encoding', {}))
    }

    log_path = os.path.join(MODEL_DIR, 'target_encoding_cv_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=4)
    print(f"CV log saved to: {log_path}")

    # Print feature importance
    importances = pd.DataFrame({
        'feature': X_train_encoded.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\n=== Top 10 Feature Importance (Target Encoding) ===")
    for i, row in importances.head(10).iterrows():
        try:
            feat_name = str(row.feature)[:30]
        except:
            feat_name = "unknown"
        print(f"  {i+1}. {feat_name}: {row.importance:.4f}")

    # Print ward/district encoding samples
    print(f"\n=== Target Encoding Samples ===")
    print(f"Ward encoding sample (3 wards):")
    for i, (ward, val) in enumerate(list(ward_encoding.items())[:3]):
        print(f"  {ward}: {val:,.0f} VND")
    print(f"District encoding sample (3 districts):")
    for i, (district, val) in enumerate(list(district_encoding.items())[:3]):
        print(f"  {district}: {val:,.0f} VND")

    print("\nDone!")


if __name__ == "__main__":
    main()