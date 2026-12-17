import pandas as pd
from sqlalchemy import create_engine

# 1. Đọc CSV — pandas tự suy ra kiểu dữ liệu cho từng cột
df = pd.read_csv(r"D:\code\random_forest\data\fake_data.csv", encoding="utf-8")

# 2. Kết nối MySQL (cần cài: pip install pandas sqlalchemy pymysql)
engine = create_engine(
    "mysql+pymysql://root:123456@localhost/nhap?charset=utf8mb4"
)

# 3. Tự tạo bảng mới + đổ dữ liệu
df.to_sql(
    name="nhap",        # tên bảng muốn tạo
    con=engine,
    if_exists="fail",    # 'fail' = báo lỗi nếu bảng đã tồn tại (tạo mới hoàn toàn)
                         # 'replace' = xóa bảng cũ, tạo lại
                         # 'append' = thêm vào bảng có sẵn
    index=False,         # không thêm cột index của pandas
    chunksize=1000,      # import theo lô, tránh tràn RAM với file lớn
)