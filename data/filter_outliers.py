import pandas as pd
import numpy as np


AMENITY_WEIGHTS = {
    "private_wc":  0.05,   # WC riêng   +5%
    "air_conditioner":  0.07,   # Điều hoà   +7%
    "water_heater":     0.04,   # Nóng lạnh  +4%
    "washing_machine":  0.06,   # Máy giặt   +6%
}

# Ngưỡng lọc thô (VND/m²) — loại các giá trị vô lý trước khi tính score
RAW_PRICE_PER_M2_MIN = 30_000
RAW_PRICE_PER_M2_MAX = 800_000

IQR_K = 1.5   # hệ số IQR (1.5 = outlier nhẹ, 3.0 = cực đoan)


def compute_score(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """Thêm cột `score` = giá/m² đã hiệu chỉnh theo tiện ích."""
    df = df.copy()

    # Tổng trọng số tiện ích của từng phòng
    amenity_factor = sum(
        df[col].fillna(0) * w for col, w in weights.items()
    )

    # score = price_vnd / (area_m2 * (1 + amenity_factor))
    df["score"] = df["price_vnd"] / (df["area_m2"] * (1 + amenity_factor))
    return df


def iqr_filter(group: pd.DataFrame, col: str = "score", k: float = 1.5) -> pd.DataFrame:
    """Lọc outlier trong 1 nhóm bằng IQR."""
    q1, q3 = group[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return group[group[col].between(lo, hi)]

# ============================================================
# 3b. LỌC OUTLIER TOÀN BỘ DATASET (KHÔNG GROUP)
# ============================================================
def filter_outliers_global(df: pd.DataFrame, col: str = "score",
                           k: float = 1.5) -> pd.DataFrame:
    """
    Lọc outlier trên toàn bộ dataset (không chia theo district).
    Dùng IQR trên cột `score` đã hiệu chỉnh tiện ích.
    """
    # Bước 1: lọc thô theo giá/m² thuần
    raw_ppm2 = df["price_vnd"] / df["area_m2"]
    df = df[raw_ppm2.between(RAW_PRICE_PER_M2_MIN, RAW_PRICE_PER_M2_MAX)].copy()

    # Bước 2: tính score hiệu chỉnh tiện ích
    df = compute_score(df, AMENITY_WEIGHTS)

    # Bước 3: IQR trên toàn bộ (1 lần, không groupby)
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr

    df_clean = df[df[col].between(lo, hi)].reset_index(drop=True)
    return df_clean

def filter_outliers(df: pd.DataFrame, group_col: str = "district") -> pd.DataFrame:
    # Bước 1: lọc thô theo giá/m² thuần
    raw_ppm2 = df["price_vnd"] / df["area_m2"]
    df = df[raw_ppm2.between(RAW_PRICE_PER_M2_MIN, RAW_PRICE_PER_M2_MAX)].copy()

    # Bước 2: tính score hiệu chỉnh tiện ích
    df = compute_score(df, AMENITY_WEIGHTS)

    # Bước 3: tính ngưỡng IQR theo nhóm bằng transform (giữ nguyên mọi cột)
    g = df.groupby(group_col)["score"]
    q1  = g.transform(lambda s: s.quantile(0.25))
    q3  = g.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    lo, hi = q1 - IQR_K * iqr, q3 + IQR_K * iqr

    df_clean = df[df["score"].between(lo, hi)].reset_index(drop=True)
    return df_clean
if __name__ == "__main__":

    df = pd.read_csv(r"D:\code\random_forest\data\train_data_hcmV2.csv", encoding="utf-8-sig")  # Nếu đọc từ CSV thì dùng

    df_clean = filter_outliers(df, group_col="district")

    # print(df[["id", "price_vnd", "area_m2", "district"]].to_string(index=False))

    df_scored = compute_score(df, AMENITY_WEIGHTS)
    # print(df_scored[["id", "price_vnd", "area_m2", "score"]].to_string(index=False))

    # print(df_clean[["id", "price_vnd", "area_m2", "district", "score"]].to_string(index=False))
    df_clean = df_clean.drop(columns=['score'])
    print(df_clean.head(5))
    # Lưu kết quả
    df_clean.to_csv("data/filter_outliers_30f_v1.csv", index=False)