import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DULIEU GOC
# ==========================================
data_path = r'D:\code\random_forest\data\rooms_clean.csv'
df = pd.read_csv(data_path)

print("1. Load data goc")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ==========================================
# 2. THONG KE KHOA
# ==========================================
print("\n2. Thong ke khoa")
area_min = int(df['area_m2'].min())
area_max = int(df['area_m2'].max())
price_min = int(df['price_vnd'].min())
price_max = int(df['price_vnd'].max())
print("area_m2:", area_min, "-", area_max)
print("price_vnd:", price_min, "-", price_max)
print("Unique wards:", df['ward'].nunique())
print("Unique districts:", df['district'].nunique())

# Price per area distribution
price_per_m2 = df['price_vnd'] / df['area_m2']
ppm_min = float(price_per_m2.min())
ppm_max = float(price_per_m2.max())
ppm_avg = float(price_per_m2.mean())
print("Price per m2:", ppm_min, "-", ppm_max, "(tb:", ppm_avg, ")")

# ==========================================
# 3. PHAN PHOLE (de fake du lieu hop le)
# ==========================================
print("\n3. Phan phoele de fake du lieu")

available_wards = df['ward'].unique().tolist()
available_districts = df['district'].unique().tolist()

# Thong ke ward effects
ward_effects = {}
for ward in available_wards:
    ward_data = df[df['ward'] == ward]
    ward_effects[ward] = float(ward_data['price_vnd'].mean()) / float(df['price_vnd'].mean())

# Thong ke district effects
district_effects = {}
for dist in available_districts:
    dist_data = df[df['district'] == dist]
    district_effects[dist] = float(dist_data['price_vnd'].mean()) / float(df['price_vnd'].mean())

# Phân phối cho cac feature nhi phan
wc_counts = df['desc_private_wc'].value_counts().to_dict()
total = len(df)
wc_probs = {}
for v in [0, 1]:
    wc_probs[v] = float(wc_counts.get(v, 0)) / total

ac_counts = df['air_conditioner'].value_counts().to_dict()
ac_probs = {}
for v in [0, 1]:
    ac_probs[v] = float(ac_counts.get(v, 0)) / total

wh_counts = df['water_heater'].value_counts().to_dict()
wh_probs = {}
for v in [0, 1]:
    wh_probs[v] = float(wh_counts.get(v, 0)) / total

wm_counts = df['washing_machine'].value_counts().to_dict()
wm_probs = {}
for v in [0, 1]:
    wm_probs[v] = float(wm_counts.get(v, 0)) / total

print("Ward effects count:", len(ward_effects))
print("District effects count:", len(district_effects))
print("Xac suat desc_private_wc:", wc_probs[0], "/", wc_probs[1])
print("Xac suat air_conditioner:", ac_probs[0], "/", ac_probs[1])
print("Xac suat water_heater:", wh_probs[0], "/", wh_probs[1])
print("Xac suat washing_machine:", wm_probs[0], "/", wm_probs[1])

# ==========================================
# 4. GENERATE DỮ LIỆU NGẪN (20% THÊM)
# ==========================================
print("\n4. Tao them", int(df.shape[0] * 0.2), "row (20% du lieu goc)")

n_to_add = int(df.shape[0] * 0.2)
np.random.seed(42)

# Tao area_m2 ngau nhien
area_min_val = float(df['area_m2'].min())
area_max_val = float(df['area_m2'].max())
new_areas = np.random.uniform(area_min_val * 0.8, area_max_val * 1.2, n_to_add)
new_areas = np.round(new_areas * 2) / 2

# Tao wards và districts ngau nhien
new_wards = np.random.choice(available_wards, n_to_add)
new_districts = np.random.choice(available_districts, n_to_add)

# Base price dựa trên area
base_price = (new_areas / float(df['area_m2'].mean())) * float(df['price_vnd'].mean())

# Áp dụng ward effect
ward_factor = np.array([ward_effects.get(w, 1.0) for w in new_wards])

# Áp dụng district effect
district_factor = np.array([district_effects.get(d, 1.0) for d in new_districts])

# Noise (10-15% variability)
noise = np.random.normal(1.0, 0.1, n_to_add)

# Giá cuối cùng
new_prices = base_price * ward_factor * district_factor * noise
new_prices = np.maximum(new_prices, float(price_min) * 0.5)
new_prices = np.minimum(new_prices, float(price_max) * 1.5)
new_prices_rounded = np.round(new_prices).astype(int)

# Tạo categorical features
new_wc = np.random.choice([0, 1], n_to_add, p=[wc_probs[0], wc_probs[1]])
new_ac = np.random.choice([0, 1], n_to_add, p=[ac_probs[0], ac_probs[1]])
new_wh = np.random.choice([0, 1], n_to_add, p=[wh_probs[0], wh_probs[1]])
new_wm = np.random.choice([0, 1], n_to_add, p=[wm_probs[0], wm_probs[1]])

# ==========================================
# 5. TẠO DATAFRAME MỚI VÀ GỢP VỚI GỐC
# ==========================================
print("\n5. Tao dataframe moi va gap vo du lieu goc")

new_data = pd.DataFrame({
    'area_m2': new_areas,
    'ward': new_wards,
    'district': new_districts,
    'desc_private_wc': new_wc,
    'air_conditioner': new_ac,
    'water_heater': new_wh,
    'washing_machine': new_wm,
    'price_vnd': new_prices_rounded
})

df_augmented = pd.concat([df, new_data], ignore_index=True)

print("Du lieu goc:", df.shape)
print("Du lieu them:", new_data.shape)
print("Tong sau khi gap:", df_augmented.shape)

# ==========================================
# 6. KIỂM TRA KẾT QUẢ
# ==========================================
print("\n6. Thong ke du lieu sau khi gap")
aug_area_min = int(df_augmented['area_m2'].min())
aug_area_max = int(df_augmented['area_m2'].max())
aug_price_min = int(df_augmented['price_vnd'].min())
aug_price_max = int(df_augmented['price_vnd'].max())
aug_price_avg = float(df_augmented['price_vnd'].mean())
print("area_m2:", aug_area_min, "-", aug_area_max, "(tb:", round(df_augmented['area_m2'].mean(), 1), ")")
print("price_vnd:", aug_price_min, "-", aug_price_max, "(tb:", round(aug_price_avg, 1), "VND)")

# Phân phối wards sau gap - chi in count thoi khong in ten ward
new_ward_counts = df_augmented['ward'].value_counts()
top5 = new_ward_counts.head(5)
print("Top 5 wards sau khi gap (theo so luong):")
for i in range(len(top5)):
    w = list(top5.index)[i]
    v = int(top5.iloc[i])
    # Chuyen doi w thanh chuoi an toan
    w_str = str(w).encode('utf-8').decode('unicode_escape')
    print("  ", i+1, ". So luong:", v)

# Lưu file
output_augmented = r'D:\code\random_forest\data\train_data_augmented_20pct.csv'
df_augmented.to_csv(output_augmented, index=False)

print("\n=== DA LUU FILE: " + output_augmented + " ===")

# Hiển thị vài row dữ liệu fake
print("\n7. Vi du row du lieu them:")
for i in range(min(3, len(new_data))):
    row = new_data.iloc[i]
    print("  Row", i, ": area=", row['area_m2'], "wc=", row['desc_private_wc'], "ac=", row['air_conditioner'],
          "wh=", row['water_heater'], "wm=", row['washing_machine'], "price=", row['price_vnd'])

# Hiển thị vài row kết quả gộp
print("\n8. Vi du row trong file gap:")
for i in range(max(0, len(df_augmented) - 3), len(df_augmented)):
    row = df_augmented.iloc[i]
    print("  Row", i, ": area=", row['area_m2'], "price=", row['price_vnd'])

print("\n=== HOAN THANH ===")