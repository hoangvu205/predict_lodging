"""
Train Random Forest Target Encoding + Log Score - Code tay
Dữ liệu: D:\code\random_forest\data\filter_outliers_v3.csv
Mục tiêu: Train model dùng Target Encoding + ghi log chi tiết scores mỗi fold
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
import time

# Import custom RF class
from rf_model import ManualRandomForest, target_encoding_train_test
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===== CONFIG =====
DATA_PATH = r'D:\code\random_forest\data\filter_outliers_30f_v1.csv'
MODEL_DIR = r'D:\\code\\random_forest\\model'
OUTPUT_DIR = r'D:\\code\\random_forest\\output'
RANDOM_STATES = [42, 43, 44, 45, 46]


def load_data(data_path):
    """Load dataset."""
    df = pd.read_csv(data_path)
    print("=== Data Overview ===")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nMissing Values:")
    print(df.isnull().sum())
    return df


def main():
    """Hàm chính - tập trung vào việc log score chi tiết."""
    # Ensure model and output directories exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    df = load_data(DATA_PATH)

    # Prepare features and target
    X = df.drop(['id', 'url', 'price_vnd'], axis=1, errors='ignore')
    y = df['price_vnd']

    print(f"\n{'='*60}")
    print("TARGET ENCODING + LOG SCORE DETAILED")
    print(f"{'='*60}")

    # Collect results from each fold
    all_r2_scores = []
    all_mae_scores = []
    all_rmse_scores = []
    all_training_times = []

    # Store per-fold details for logging
    fold_details = []

    for i, rs in enumerate(RANDOM_STATES):
        print(f"\n{'#'*20} FOLD {i+1} (random_state={rs}) {'#'*20}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=rs
        )

        # Target Encoding
        X_train_encoded = X_train.copy()
        X_test_encoded = X_test.copy()

        X_train_encoded, X_test_encoded, ward_encoding = target_encoding_train_test(
            X_train_encoded, X_test_encoded, y_train, 'ward'
        )

        X_train_encoded, X_test_encoded, district_encoding = target_encoding_train_test(
            X_train_encoded, X_test_encoded, y_train, 'district'
        )

        overall_mean = float(y_train.mean())

        # Train model sử dụng class ManualRandomForest
        rf = ManualRandomForest(n_estimators=100, max_depth=10, random_state=rs)
        rf.fit(X_train_encoded, y_train)
        all_training_times.append(rf.training_time)

        # Predict
        y_pred = rf.predict(X_test_encoded)

        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        all_r2_scores.append(r2)
        all_mae_scores.append(mae)
        all_rmse_scores.append(rmse)

        # Store fold details
        fold_detail = {
            'fold': i + 1,
            'random_state': rs,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'training_time': rf.training_time,
            'n_train': X_train.shape[0],
            'n_test': X_test.shape[0],
            'n_features': len(X_train_encoded.columns),
            'ward_encoding_classes': len(ward_encoding),
            'district_encoding_classes': len(district_encoding),
        }
        fold_details.append(fold_detail)

        print(f"R2: {r2:.4f}")
        print(f"MAE: {mae:,.0f} VND")
        print(f"RMSE: {rmse:,.0f} VND")
        print(f"Training time: {rf.training_time:.2f} seconds")
        print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    # Calculate summary statistics
    r2_mean = np.mean(all_r2_scores)
    r2_std = np.std(all_r2_scores)
    mae_mean = np.mean(all_mae_scores)
    mae_std = np.std(all_mae_scores)
    rmse_mean = np.mean(all_rmse_scores)
    rmse_std = np.std(all_rmse_scores)
    training_time_mean = np.mean(all_training_times)

    print(f"\n{'='*60}")
    print("SUMMARY ACROSS ALL FOLDS")
    print(f"{'='*60}")
    print(f"R2: Mean = {r2_mean:.4f}, Std = {r2_std:.4f}")
    print(f"  - Individual R2 scores: {[f'{x:.4f}' for x in all_r2_scores]}")
    print(f"MAE: Mean = {mae_mean:,.0f} VND, Std = {mae_std:,.0f} VND")
    print(f"  - Individual MAE scores: {[f'{x:,.0f}' for x in all_mae_scores]}")
    print(f"RMSE: Mean = {rmse_mean:,.0f} VND, Std = {rmse_std:,.0f} VND")
    print(f"  - Individual RMSE scores: {[f'{x:,.0f}' for x in all_rmse_scores]}")
    print(f"Training time: Mean = {training_time_mean:.2f} seconds")
    print(f"  - Individual times: {[f'{x:.2f}' for x in all_training_times]}")

    # Train final model on full data
    print(f"\n{'='*60}")
    print("TRAIN FINAL MODEL ON FULL DATASET")
    print(f"{'='*60}")

    # Use the last fold's encoding or compute from full data
    rs = RANDOM_STATES[-1]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=rs
    )

    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()

    X_train_encoded, X_test_encoded, ward_encoding = target_encoding_train_test(
        X_train_encoded, X_test_encoded, y_train, 'ward'
    )

    X_train_encoded, X_test_encoded, district_encoding = target_encoding_train_test(
        X_train_encoded, X_test_encoded, y_train, 'district'
    )

    overall_mean = float(y_train.mean())

    # Train model sử dụng class ManualRandomForest
    rf = ManualRandomForest(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train_encoded, y_train)

    y_pred = rf.predict(X_test_encoded)
    final_r2 = r2_score(y_test, y_pred)
    final_mae = mean_absolute_error(y_test, y_pred)
    final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"Final R2: {final_r2:.4f}")
    print(f"Final MAE: {final_mae:,.0f} VND")
    print(f"Final RMSE: {final_rmse:,.0f} VND")
    print(f"Training time: {rf.training_time:.2f} seconds")

    # Save model
    model_path = os.path.join(MODEL_DIR, 'random_forest_rent_target_encoding_log.pkl')
    rf.save(model_path)
    print(f"\nModel saved to: {model_path}")

    # Save feature columns
    features = X_train_encoded.columns.tolist()
    features_path = os.path.join(MODEL_DIR, 'model_features_target_encoding_log.pkl')
    joblib.dump(features, features_path)
    print(f"Features saved to: {features_path}")

    # Save detailed CV log
    log_data = {
        'dataset': 'filter_outliers_v3.csv',
        'total_records': df.shape[0],
        'encoding': 'target_encoding',
        'n_folds': len(RANDOM_STATES),
        'random_states': RANDOM_STATES,
        'cv_r2_scores': all_r2_scores,
        'cv_r2_mean': r2_mean,
        'cv_r2_std': r2_std,
        'cv_mae_scores': all_mae_scores,
        'cv_mae_mean': mae_mean,
        'cv_mae_std': mae_std,
        'cv_rmse_scores': all_rmse_scores,
        'cv_rmse_mean': rmse_mean,
        'cv_rmse_std': rmse_std,
        'cv_training_times': all_training_times,
        'cv_training_time_mean': training_time_mean,
        'final_r2': final_r2,
        'final_mae': final_mae,
        'final_rmse': final_rmse,
        'model_params': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42
        },
        'fold_details': fold_details,
        'ward_encoding_classes': len(ward_encoding),
        'district_encoding_classes': len(district_encoding),
        'n_original_features': len(X.columns),
        'n_encoded_features': len(X_train_encoded.columns)
    }

    # Save to output directory
    log_path = os.path.join(OUTPUT_DIR, 'target_encoding_detailed_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=4)
    print(f"\nDetailed CV log saved to: {log_path}")

    # Save summary log to model directory too
    summary_log_path = os.path.join(MODEL_DIR, 'target_encoding_log_summary.json')
    summary_data = {
        'dataset': 'filter_outliers_v3.csv',
        'encoding': 'target_encoding',
        'cv_r2_mean': r2_mean,
        'cv_r2_std': r2_std,
        'cv_mae_mean': mae_mean,
        'cv_rmse_mean': rmse_mean,
        'training_time_mean': training_time_mean,
        'final_r2': final_r2,
        'n_folds': len(RANDOM_STATES)
    }
    with open(summary_log_path, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=4)
    print(f"Summary log saved to: {summary_log_path}")

    # Print feature importance
    importances = pd.DataFrame({
        'feature': X_train_encoded.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\n=== Top 10 Feature Importance ===")
    for i, row in importances.head(10).iterrows():
        try:
            feat_name = str(row.feature)[:30]
        except:
            feat_name = "unknown"
        print(f"  {i+1}. {feat_name}: {row.importance:.4f}")

    # Print encoding samples
    print(f"\n=== Target Encoding Samples ===")
    print(f"Ward encoding sample (5 wards):")
    for i, (ward, val) in enumerate(list(ward_encoding.items())[:5]):
        print(f"  {ward}: {val:,.0f} VND")
    print(f"District encoding sample (5 districts):")
    for i, (district, val) in enumerate(list(district_encoding.items())[:5]):
        print(f"  {district}: {val:,.0f} VND")

    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()