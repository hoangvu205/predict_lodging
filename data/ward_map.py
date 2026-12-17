import json
import pandas as pd
import unicodedata
df = pd.read_csv("D:/code/random_forest/new_data.csv", encoding="utf-8-sig")
# 1) Đọc JSON
# ward_map_raw = {
#   "Từ Liêm": "Nam Từ Liêm",
#   "Phú Diễn": "Bắc Từ Liêm",
#   "Tương Mai": "Hoàng Mai",
#   "Bạch Mai": "Hai Bà Trưng",
#   "Khương Đình": "Thanh Xuân",
#   "Hồng Hà": "Đan Phượng",
#   "Hai Bà Trưng": "Hai Bà Trưng",
#   "Xuân Phương": "Nam Từ Liêm",
#   "Chương Mỹ": "Chương Mỹ",
#   "Ba Đình": "Ba Đình",
#   "Đông Ngạc": "Bắc Từ Liêm",
#   "Tây Mỗ": "Nam Từ Liêm",
#   "Đại Mỗ": "Nam Từ Liêm",
#   "Cầu Giấy": "Cầu Giấy",
#   "Giảng Võ": "Ba Đình",
#   "Đống Đa": "Đống Đa",
#   "Thanh Liệt": "Thanh Trì",
#   "Hà Đông": "Hà Đông",
#   "Yên Hòa": "Cầu Giấy",
#   "Nghĩa Đô": "Cầu Giấy",
#   "Tây Tựu": "Bắc Từ Liêm",
#   "Xuân Đỉnh": "Bắc Từ Liêm",
#   "Ô Chợ Dừa": "Đống Đa",
#   "Hoàng Liệt": "Hoàng Mai",
#   "Thanh Xuân": "Thanh Xuân",
#   "Long Biên": "Long Biên",
#   "Tây Hồ": "Tây Hồ",
#   "Vĩnh Tuy": "Hai Bà Trưng",
#   "Thanh Trì": "Thanh Trì",
#   "Dương Nội": "Hà Đông",
#   "Hoàng Mai": "Hoàng Mai",
#   "Kiến Hưng": "Hà Đông",
#   "Định Công": "Hoàng Mai",
#   "Láng": "Đống Đa",
#   "Gia Lâm": "Gia Lâm",
#   "Phúc Lợi": "Long Biên",
#   "Ngọc Hà": "Ba Đình",
#   "Phương Liệt": "Thanh Xuân",
#   "An Khánh": "Hoài Đức",
#   "Phú Lương": "Hà Đông",
#   "Việt Hưng": "Long Biên",
#   "Yên Nghĩa": "Hà Đông",
#   "Kim Liên": "Đống Đa",
#   "Sóc Sơn": "Sóc Sơn",
#   "Văn Miếu - Quốc Tử Giám": "Đống Đa",
#   "Bồ Đề": "Long Biên",
#   "Hạ Bằng": "Thạch Thất",
#   "Hoài Đức": "Hoài Đức",
#   "Phú Thượng": "Tây Hồ",
#   "Phú Nghĩa": "Chương Mỹ",
#   "Thuận An": "Gia Lâm",
#   "Phù Đổng": "Gia Lâm",
#   "Vĩnh Hưng": "Hoàng Mai",
#   "Yên Sở": "Hoàng Mai",
#   "Thanh Oai": "Thanh Oai",
#   "Hòa Lạc": "Thạch Thất",
#   "Bát Tràng": "Gia Lâm",
#   "An Thượng": "Hoài Đức",
#   "Ngọc Hồi": "Thanh Trì",
#   "Sơn Đồng": "Hoài Đức",
#   "Mê Linh": "Mê Linh",
#   "Lĩnh Nam": "Hoàng Mai",
#   "Đàn": "Đống Đa",
#   "Lạc Phượng": None,
#   "Thượng Phúc": "Thường Tín",
#   "Trung Giã": "Sóc Sơn",
#   "Thượng Cát": "Bắc Từ Liêm",
#   "Đại Thanh": "Thanh Trì",
#   "Đông Anh": "Đông Anh",
#   "quốc oai": "Quốc Oai",
#   "Cửa Nam": "Hoàn Kiếm",
#   "Vĩnh Thanh": "Đông Anh",
#   "Hòa Vang": None,
#   "Phúc Thịnh": "Đông Anh",
#   "Ô Chợ Dừa Phố Hào Nam": "Đống Đa",
#   "Thường Tín": "Thường Tín",
#   "Hoàn Kiếm": "Hoàn Kiếm",
#   "Hồng Vân": "Thường Tín",
#   "Phú Xuyên": "Phú Xuyên",
#   "Ô Diên": "Đan Phượng",
#   "Kiều Phú": "Quốc Oai",
#   "Đan Phượng": "Đan Phượng",
#   "Đại Xuyên": "Phú Xuyên",
#   "Nội Bài": "Sóc Sơn",
#   "Yên Xuân": "Thạch Thất",
#   "Kim Anh": "Sóc Sơn",
#   "Quảng Bị": "Chương Mỹ",
#   "Xuân Mai": "Chương Mỹ",
#   "Đàn 3 Đường Nguyễn Lương Bằng": "Đống Đa",
#   "Dương Hòa": "Hoài Đức",
#   "Khâm Thiên": "Đống Đa",
#   "Quan Hoa - Quận Cầu Giấy - Thành phố Hà Nội Đường Nguyễn Khánh Toàn": "Cầu Giấy",
#   "Đàn Đường Nguyễn Lương Bằng": "Đống Đa",
#   "Phúc La": "Hà Đông",
#   "Ngọc Hồi thanh trì": "Thanh Trì"
# }
ward_map_raw = {
  "Từ Liêm": "Từ Liêm",
  "Phú Diễn": "Phú Diễn",
  "Tương Mai": "Tương Mai",
  "Bạch Mai": "Bạch Mai",
  "Khương Đình": "Khương Đình",
  "Hồng Hà": "Hồng Hà",
  "Hai Bà Trưng": "Hai Bà Trưng",
  "Xuân Phương": "Xuân Phương",
  "Chương Mỹ": "Chương Mỹ",
  "Ba Đình": "Ba Đình",
  "Đông Ngạc": "Đông Ngạc",
  "Tây Mỗ": "Tây Mỗ",
  "Đại Mỗ": "Đại Mỗ",
  "Cầu Giấy": "Cầu Giấy",
  "Giảng Võ": "Giảng Võ",
  "Đống Đa": "Đống Đa",
  "Thanh Liệt": "Thanh Liệt",
  "Hà Đông": "Hà Đông",
  "Yên Hòa": "Yên Hòa",
  "Nghĩa Đô": "Nghĩa Đô",
  "Tây Tựu": "Tây Tựu",
  "Xuân Đỉnh": "Xuân Đỉnh",
  "Ô Chợ Dừa": "Ô Chợ Dừa",
  "Hoàng Liệt": "Hoàng Liệt",
  "Thanh Xuân": "Thanh Xuân",
  "Long Biên": "Long Biên",
  "Tây Hồ": "Tây Hồ",
  "Vĩnh Tuy": "Vĩnh Tuy",
  "Thanh Trì": "Thanh Trì",
  "Dương Nội": "Dương Nội",
  "Hoàng Mai": "Hoàng Mai",
  "Kiến Hưng": "Kiến Hưng",
  "Định Công": "Định Công",
  "Láng": "Láng",
  "Gia Lâm": "Gia Lâm",
  "Phúc Lợi": "Phúc Lợi",
  "Ngọc Hà": "Ngọc Hà",
  "Phương Liệt": "Phương Liệt",
  "An Khánh": "An Khánh",
  "Phú Lương": "Phú Lương",
  "Việt Hưng": "Việt Hưng",
  "Yên Nghĩa": "Yên Nghĩa",
  "Kim Liên": "Kim Liên",
  "Sóc Sơn": "Sóc Sơn",
  "Văn Miếu - Quốc Tử Giám": "Văn Miếu - Quốc Tử Giám",
  "Bồ Đề": "Bồ Đề",
  "Hạ Bằng": "Hạ Bằng",
  "Hoài Đức": "Hoài Đức",
  "Phú Thượng": "Phú Thượng",
  "Phú Nghĩa": "Phú Nghĩa",
  "Thuận An": "Thuận An",
  "Phù Đổng": "Phù Đổng",
  "Vĩnh Hưng": "Vĩnh Hưng",
  "Yên Sở": "Yên Sở",
  "Thanh Oai": "Thanh Oai",
  "Hòa Lạc": "Hòa Lạc",
  "Bát Tràng": "Bát Tràng",
  "An Thượng": "An Thượng",
  "Ngọc Hồi": "Ngọc Hồi",
  "Sơn Đồng": "Sơn Đồng",
  "Mê Linh": "Mê Linh",
  "Lĩnh Nam": "Lĩnh Nam",
  "Đàn": "Xã Đàn",
  "Lạc Phượng": "Lạc Phượng",
  "Thượng Phúc": "Thượng Phúc",
  "Trung Giã": "Trung Giã",
  "Thượng Cát": "Thượng Cát",
  "Đại Thanh": "Đại Thanh",
  "Đông Anh": "Đông Anh",
  "quốc oai": "Quốc Oai",
  "Cửa Nam": "Cửa Nam",
  "Vĩnh Thanh": "Vĩnh Thanh",
  "Hòa Vang": "Hòa Vang",
  "Phúc Thịnh": "Phúc Thịnh",
  "Ô Chợ Dừa Phố Hào Nam": "Ô Chợ Dừa",
  "Thường Tín": "Thường Tín",
  "Hoàn Kiếm": "Hoàn Kiếm",
  "Hồng Vân": "Hồng Vân",
  "Phú Xuyên": "Phú Xuyên",
  "Ô Diên": "Ô Diên",
  "Kiều Phú": "Kiều Phú",
  "Đan Phượng": "Đan Phượng",
  "Đại Xuyên": "Đại Xuyên",
  "Nội Bài": "Nội Bài",
  "Yên Xuân": "Yên Xuân",
  "Kim Anh": "Kim Anh",
  "Quảng Bị": "Quảng Bị",
  "Xuân Mai": "Xuân Mai",
  "Đàn 3 Đường Nguyễn Lương Bằng": "Xã Đàn",
  "Dương Hòa": "Dương Hòa",
  "Khâm Thiên": "Khâm Thiên",
  "Quan Hoa - Quận Cầu Giấy - Thành phố Hà Nội Đường Nguyễn Khánh Toàn": "Quan Hoa",
  "Đàn Đường Nguyễn Lương Bằng": "Xã Đàn",
  "Phúc La": "Phúc La",
  "Ngọc Hồi thanh trì": "Ngọc Hồi"
}
# 2) Chuẩn hoá key để lookup (lowercase + strip + gộp khoảng trắng)
def norm(s: str) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s)).strip().lower()
    s = " ".join(s.split())  # gộp nhiều khoảng trắng
    return s

# Lookup chính: key chuẩn hoá -> district
lookup = {norm(k): v for k, v in ward_map_raw.items() if v}

# Lookup "dài" (key chứa nhiều từ) để fallback contains-match
long_keys = {k: v for k, v in lookup.items() if " " in k}

def find_district(ward: str):
    if ward is None or (isinstance(ward, float) and pd.isna(ward)):
        return None

    w = norm(ward)

    # a) khớp chính xác sau chuẩn hoá
    if w in lookup:
        return lookup[w]

    # b) fallback: nếu ward chứa 1 key dài (vd "ô chợ dừa phố hào nam" chứa "ô chợ dừa")
    for k, v in long_keys.items():
        if k in w:
            return v

    # c) fallback ngược: key chứa ward (vd ward "đàn" nằm trong "đàn 3 đường...")
    for k, v in lookup.items():
        if w and w in k:
            return v

    return None

# 3) Áp dụng vào DataFrame
df["ward"] = df["ward"].apply(find_district)

# 4) Kiểm tra các ward không map được
# unmatched = df.loc[df["district"].isna(), "ward"].dropna().unique()
# print(f"Số ward chưa match: {len(unmatched)}")
# print(unmatched[:50])

df.to_csv("new_data.csv",index=False, encoding="utf-8-sig")