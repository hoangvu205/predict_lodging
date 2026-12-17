
# df = pd.read_csv('rooms_features_with_district.csv')
# df = df.loc[df['city']=='Hà Nội',
#             ['url','price_vnd','area_m2','street','ward','district_source','district','desc_private_wc','air_conditioner','water_heater','washing_machine']]
# df.to_csv('data_cleaned.csv', index=False)

import pandas as pd
from sqlalchemy.exc import IntegrityError, DataError
import mysql.connector

# Kết nối đến MySQL
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="123456",
    database="nhap"
)

# Đọc dữ liệu vào DataFrame
query = """ select t.url,t.price_vnd,t.area_m2,t.ward,t.district,t2.air_conditioner,t2.washing_machine,t2.private_wc,t2.mezzanine,
	                t2.elevator,t2.fridge,t2.wifi,t2.furnished,t2.parking,t2.free_hours,t2.cleaning_service
            from nhap as t
            left join nhap_join as t2 
	            on t.url = t2.url;"""
df = pd.read_sql(query, conn)

# Xuất ra file CSV tại đường dẫn mong muốn
df.to_csv("D:/code/random_forest/data/fake_dataV2.csv", index=False, encoding="utf-8-sig")

conn.close()
print("Xuất file thành công!")