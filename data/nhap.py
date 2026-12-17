import pandas as pd

# df = pd.read_csv(r"data/rooms_features_hcm.csv",encoding="utf-8")
# df = df[["url",'price_vnd','area_m2','ward','district','city','air_conditioner','water_heater','washing_machine'
#          ,'private_wc','mezzanine','elevator','fridge','wifi','furnished','parking','free_hours','cleaning_service']]
# df = df.dropna(subset=['price_vnd','area_m2','ward','district','city'])
# df.to_csv(r"data/train_data_hcm.csv",index=False,encoding="utf-8")

df = pd.read_csv(r"data/fake_dataV2.csv",encoding="utf-8")
df2 = pd.read_csv(r"D:\code\random_forest\data\filter_outliers_30f_v1.csv",encoding="utf-8")

bool_cols = ['url','mezzanine','elevator','fridge','wifi','furnished','parking','free_hours','cleaning_service']

for c in bool_cols:
    if c not in df2.columns:
        continue

    # lấy danh sách giá trị thật của cột đó từ bảng nguồn
    pool = df2[c].dropna().tolist()
    if not pool:
        continue

    ptr = 0                          # con trỏ chạy lần lượt
    for i in df.index[df[c].isna()]: # duyệt từng dòng bị NULL
        df.at[i, c] = pool[ptr]
        ptr += 1
        if ptr == len(pool):         # hết pool thì quay vòng lại từ đầu
            ptr = 0

df.to_csv("D:/code/random_forest/data/fake_data_final.csv",
          index=False, encoding="utf-8-sig")
