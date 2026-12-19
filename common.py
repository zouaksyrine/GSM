import numpy as np, json
KX = 111.32 * np.cos(np.radians(33.0))   # km per degree lon (projection used everywhere, also in JS)
KY = 110.57
S3 = np.sqrt(3.0)
LEVELS = {'L0': 32.0, 'L1': 8.0, 'L2': 2.0, 'L3': 0.5}   # hex circumradius in km
OFF = 1 << 20
BBOX = (-8.8, 18.9, 12.1, 37.3)  # lon0, lat0, lon1, lat1 Algeria

# Wilaya seats (approximate coordinates), used to name zones by nearest city
CITIES = [
("Adrar",27.87,-0.29),("Chlef",36.165,1.335),("Laghouat",33.80,2.865),("Oum El Bouaghi",35.875,7.11),
("Batna",35.555,6.174),("Béjaïa",36.75,5.084),("Biskra",34.85,5.73),("Béchar",31.617,-2.217),
("Blida",36.47,2.83),("Bouira",36.375,3.90),("Tamanrasset",22.785,5.523),("Tébessa",35.40,8.12),
("Tlemcen",34.88,-1.315),("Tiaret",35.37,1.32),("Tizi Ouzou",36.71,4.05),("Alger",36.75,3.06),
("Djelfa",34.67,3.25),("Jijel",36.82,5.766),("Sétif",36.19,5.41),("Saïda",34.83,0.15),
("Skikda",36.876,6.909),("Sidi Bel Abbès",35.19,-0.63),("Annaba",36.90,7.76),("Guelma",36.46,7.43),
("Constantine",36.365,6.61),("Médéa",36.264,2.75),("Mostaganem",35.93,0.09),("M'Sila",35.70,4.54),
("Mascara",35.40,0.14),("Ouargla",31.95,5.32),("Oran",35.70,-0.63),("El Bayadh",33.68,1.02),
("Illizi",26.48,8.47),("Bordj Bou Arréridj",36.07,4.76),("Boumerdès",36.76,3.47),("El Tarf",36.77,8.31),
("Tindouf",27.67,-8.15),("Tissemsilt",35.61,1.81),("El Oued",33.37,6.86),("Khenchela",35.43,7.14),
("Souk Ahras",36.29,7.95),("Tipaza",36.59,2.45),("Mila",36.45,6.26),("Aïn Defla",36.26,1.97),
("Naâma",33.27,-0.31),("Aïn Témouchent",35.30,-1.14),("Ghardaïa",32.49,3.67),("Relizane",35.74,0.56),
("Timimoun",29.26,0.24),("Bordj Badji Mokhtar",21.33,0.95),("Ouled Djellal",34.42,5.06),("Béni Abbès",30.13,-2.17),
("In Salah",27.19,2.48),("In Guezzam",19.57,5.77),("Touggourt",33.10,6.06),("Djanet",24.55,9.48),
("El M'Ghair",33.95,5.92),("El Meniaa",30.58,2.88)]

def proj(lon, lat):
    return lon * KX, lat * KY

def hex_id(lon, lat, s):
    x, y = proj(lon, lat)
    q = (S3 / 3 * x - y / 3) / s
    r = (2 / 3 * y) / s
    xx, zz = q, r; yy = -xx - zz
    rx, ry, rz = np.round(xx), np.round(yy), np.round(zz)
    dx, dy, dz = np.abs(rx - xx), np.abs(ry - yy), np.abs(rz - zz)
    a = (dx > dy) & (dx > dz); b = (~a) & (dy > dz)
    rx = np.where(a, -ry - rz, rx); rz = np.where((~a) & (~b), -rx - ry, rz)
    return rx.astype(np.int64), rz.astype(np.int64)

def hex_center(q, r, s):
    x = s * S3 * (q + r / 2.0); y = s * 1.5 * r
    return x / KX, y / KY

def nearest_city(lon, lat, chunk=2_000_000):
    cl = np.array([c[2] for c in CITIES]) * KX; ca = np.array([c[1] for c in CITIES]) * KY
    out = np.empty(len(lon), np.int16); dist = np.empty(len(lon), np.float32)
    for i in range(0, len(lon), chunk):
        x = lon[i:i+chunk, None] * KX; y = lat[i:i+chunk, None] * KY
        d = (x - cl) ** 2 + (y - ca) ** 2
        k = np.argmin(d, 1); out[i:i+chunk] = k; dist[i:i+chunk] = np.sqrt(d[np.arange(len(k)), k])
    return out, dist

def place_name(lon, lat):
    k, d = nearest_city(np.array([lon]), np.array([lat]))
    c = CITIES[k[0]]; d = float(d[0])
    if d < 4: return c[0]
    dx = (lon - c[2]) * KX; dy = (lat - c[1]) * KY
    ang = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    dirs = ['N','NE','E','SE','S','SW','W','NW']
    return f"{d:.0f} km {dirs[int((ang+22.5)//45)%8]} of {c[0]}"

def haversine(lon1, lat1, lon2, lat2):
    p = np.pi / 180
    a = np.sin((lat2-lat1)*p/2)**2 + np.cos(lat1*p)*np.cos(lat2*p)*np.sin((lon2-lon1)*p/2)**2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def dump(obj, path):
    with open(path, 'w') as f: json.dump(obj, f, separators=(',', ':'), ensure_ascii=False)
