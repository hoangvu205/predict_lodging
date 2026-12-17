import json
import re
import sys
import unicodedata

import pandas as pd


# ---------- Tiện ích ----------
def normalize(text: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt để so khớp từ khoá dễ hơn."""
    text = (text or "").lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text)


def parse_price(s: str):
    """'1.7 triệu/tháng' -> 1700000 ; '800 nghìn' -> 800000"""
    t = normalize(s).replace(",", ".")
    m = re.search(r"(\d+(?:\.\d+)?)", t)
    if not m:
        return None
    v = float(m.group(1))
    if "trieu" in t:
        v *= 1_000_000
    elif "nghin" in t or "ngan" in t or t.strip().endswith("k"):
        v *= 1_000
    return int(v)


def parse_area(s: str):
    m = re.search(r"(\d+(?:[.,]\d+)?)", s or "")
    return float(m.group(1).replace(",", ".")) if m else None


def clean_district(d):
    """'Quận 7' -> 'Quận 7' ; 'Quận Cầu Giấy' -> 'Cầu Giấy' ; 'Huyện Gia Lâm' -> 'Gia Lâm'."""
    if d is None or (isinstance(d, float) and pd.isna(d)):
        return None
    d = re.sub(r"\s+", " ", str(d)).strip()
    if not d:
        return None
    m = re.match(r"^(quận|huyện|thị xã)\s+(.+)$", d, flags=re.I)
    if m:
        name = m.group(2).strip()
        return f"Quận {name}" if name.isdigit() else name  # quận đánh số giữ chữ "Quận"
    return d


def to_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "có", "co")
    return bool(v)


def load_records(path):
    """Đọc JSON; tự sửa lỗi hay gặp khi copy (dấu phẩy cuối, thiếu ']')."""
    with open(path, encoding="utf-8") as f:
        txt = f.read().strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        txt = txt.rstrip(",").strip()
        if not txt.startswith("["):
            txt = "[" + txt
        if not txt.endswith("]"):
            txt += "]"
        txt = re.sub(r",\s*([\]}])", r"\1", txt)
        data = json.loads(txt)
    return [data] if isinstance(data, dict) else data


# ---------- Địa chỉ ----------
def parse_location(loc: str) -> dict:
    loc = loc or ""
    parts = [p.strip() for p in loc.split(",") if p.strip()]

    def grab(pattern):
        m = re.search(pattern, loc, flags=re.IGNORECASE)
        return m.group(1).strip() if m else None

    house = grab(r"^\s*(\d+[a-zA-Z]?(?:/\d+[a-zA-Z]?)*)")
    alley = grab(r"(?:ngõ|ngách|hẻm|kiệt)\s*(\d+[a-zA-Z]?)")
    street = grab(r"(?:đường|phố)\s+([^,]+)")
    if street and street.isdigit():  # đường đánh số, vd. "34 đường 36"
        street = f"Đường {street}"
    ward = grab(r"(?<!\w)(?:phường|p\.|xã|thị trấn)\s*([^,]+)")
    if ward and ward.isdigit():  # phường đánh số, vd. "Phường 12"
        ward = f"Phường {ward}"
    district = grab(r"(?:quận|huyện|thị xã)\s+([^,]+)")
    city = re.sub(r"^(thành phố|tp\.?)\s*", "", parts[-1], flags=re.I) if parts else None

    # độ sâu hẻm: mỗi dấu "/" và mỗi từ ngõ/ngách/hẻm tính 1 cấp
    depth = (house or "").count("/") + len(
        re.findall(r"ngõ|ngách|hẻm|kiệt", loc, flags=re.I)
    )
    return {
        "house_number": house,
        "alley": alley,
        "alley_depth": depth,
        "street": street,
        "ward": ward,
        "district": district,
        "city": city,
    }


# ---------- Tiện nghi từ mô tả ----------
FEATURES = {
    "air_conditioner": r"dieu ?hoa|may lanh",
    "water_heater": r"nong ?lanh|binh nong",
    "washing_machine": r"may giat",
    "private_wc": r"wc (rieng|khep kin)|khep kin|ve sinh (rieng|khep kin)",
    "mezzanine": r"gac xep|gac lung",
    "balcony": r"ban cong",
    "elevator": r"thang may",
    "fridge": r"tu lanh",
    "wifi": r"wifi|wi-fi",
    "furnished": r"noi that|giuong|tu quan ao",
    "parking": r"de xe|giu xe|gui xe|bai xe",
    "free_hours": r"gio giac tu do|tu do gio giac",
    "near_school": r"gan (cac )?truong|dai hoc|\bdh\b",
    "shared_wc": r"wc (ngoai|chung|dung chung)|ve sinh chung",
    "shared_room": r"o ghep|ky tuc xa|\bktx\b|giuong tang|\bshare\b",
    "utilities_included": r"tron goi|mien phi[^.]{0,80}?dien nuoc|bao gom dien nuoc|free dien nuoc",
    "security": r"van tay|camera|bao ve|an ninh tot",
    "kitchen": r"bep (nau|rieng|chung)|khu bep|nau an",
    "cleaning_service": r"don ve sinh|don phong",
    "in_apartment": r"chung cu|can ho",
}
NEG = re.compile(r"(khong|ko|chua|het)\s*(co\s*)?$")


def has_feature(text_norm: str, pattern: str) -> bool:
    """True nếu có từ khoá và không bị phủ định ('không có điều hòa')."""
    for m in re.finditer(pattern, text_norm):
        before = text_norm[max(0, m.start() - 10): m.start()]
        if not NEG.search(before):
            return True
    return False


def parse_description(desc: str) -> dict:
    t = normalize(desc)
    out = {k: has_feature(t, p) for k, p in FEATURES.items()}
    floors = [int(x) for x in re.findall(r"tang\s*(\d+)", t)]
    out["floor_min"] = min(floors) if floors else None
    out["num_rooms_offered"] = (
        int(m.group(1)) if (m := re.search(r"(\d+)\s*phong", t)) else None
    )
    return out


# ---------- Gộp 1 bản ghi ----------
def process(rec: dict) -> dict:
    row = {
        "url": rec.get("url"),
        "price_vnd": parse_price(rec.get("price")),
        "area_m2": parse_area(rec.get("area")),
    }
    row.update(parse_location(rec.get("location")))
    row.update(parse_description(rec.get("description")))

    # Quận/huyện: lấy từ trường "district" gốc làm chuẩn,
    # nếu thiếu thì dùng quận ghi sẵn trong địa chỉ (nếu có)
    row["district"] = clean_district(rec.get("district")) or clean_district(row.get("district"))

    # Cờ True/False: True nếu raw HOẶC mô tả có; chỉ False khi cả hai cùng False
    for k in FEATURES:
        row[k] = to_bool(rec.get(k)) or bool(row[k])
    return row


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else r"D:\code\random_forest\data\descriptionsV4.json"
    data = load_records(path)

    df = pd.DataFrame(process(r) for r in data)
    df.to_csv("data/rooms_featuresV4.csv", index=False, encoding="utf-8-sig")
    print(df.T)