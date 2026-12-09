import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import (
    AIRPORTS_BY_ID,
    CORRIDOR_WAYPOINTS,
    DEFAULT_TOUR_ORDER,
    EARTH_DEG_X,
    EARTH_DEG_Z,
    EARTH_ORIGIN_LAT,
    EARTH_ORIGIN_LON,
    MOUNTAIN_HEIGHT,
    SEA_LEVEL_Y,
    WORLD_AIRPORTS,
    WORLD_MAP_BOUNDS,
    WORLD_UNITS_PER_KM,
    xz_to_latlon,
)

ATLAS_W = 512
ATLAS_H = 256

_EARTH_ATLAS_F32: np.ndarray | None = None
_EARTH_ATLAS_U8: np.ndarray | None = None

# Precomputed vectorized arrays & O(1) spatial grid over all 195 countries/airports
_AP_GRID_CELL = 2400.0
_AP_TUPLES = []
_AP_GRID: dict[tuple[int, int], list[tuple]] = {}
_AP_XS = np.zeros(len(WORLD_AIRPORTS), dtype=np.float32)
_AP_ZS = np.zeros(len(WORLD_AIRPORTS), dtype=np.float32)

for _idx, _ap in enumerate(WORLD_AIRPORTS):
    _ax, _az = float(_ap["pos"][0]), float(_ap["pos"][1])
    _cx, _cz = float(_ap["city_pos"][0]), float(_ap["city_pos"][1])
    _rhl = float(_ap.get("rwy_half_len", 540.0))
    _rhw = float(_ap.get("rwy_half_w", 28.0))
    _tup = (_ax, _az, _cx, _cz, _rhl, _rhw, _ap)
    _AP_TUPLES.append(_tup)
    _AP_XS[_idx] = _ax
    _AP_ZS[_idx] = _az
    _gx = int(math.floor(_ax / _AP_GRID_CELL))
    _gz = int(math.floor(_az / _AP_GRID_CELL))
    _AP_GRID.setdefault((_gx, _gz), []).append(_tup)
    _cgx = int(math.floor(_cx / _AP_GRID_CELL))
    _cgz = int(math.floor(_cz / _AP_GRID_CELL))
    if (_cgx, _cgz) != (_gx, _gz):
        _AP_GRID.setdefault((_cgx, _cgz), []).append(_tup)


def get_nearest_airports(x: float, z: float, limit: int = 32) -> list[dict]:
    """Returns the nearest `limit` airports to (x, z) in ~40 microseconds using NumPy."""
    d2 = (_AP_XS - float(x)) ** 2 + (_AP_ZS - float(z)) ** 2
    k = min(limit, len(WORLD_AIRPORTS))
    idxs = np.argpartition(d2, k - 1)[:k]
    idxs = idxs[np.argsort(d2[idxs])]
    return [WORLD_AIRPORTS[int(i)] for i in idxs]


def _lonlat_to_atlas_px(lon: float, lat: float) -> tuple[float, float]:
    u = (lon + 180.0) / 360.0
    v = (90.0 - lat) / 180.0
    return (u * (ATLAS_W - 1), v * (ATLAS_H - 1))


def _poly_px(coords_lonlat: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [_lonlat_to_atlas_px(lon, lat) for lon, lat in coords_lonlat]


def _draw_blob(draw: ImageDraw.ImageDraw, lon: float, lat: float, r_lon: float, r_lat: float, val: int):
    cx, cy = _lonlat_to_atlas_px(lon, lat)
    rx = r_lon / 360.0 * ATLAS_W
    ry = r_lat / 180.0 * ATLAS_H
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=val)


def _build_earth_atlas() -> tuple[np.ndarray, np.ndarray]:
    """
    Rasterizes all 7 real-world continents, seas/oceans, major deserts (Sahara, Arabia,
    Gobi, Mojave/Sonoran, Atacama, Kalahari, Outback), major forests (Amazon, Congo,
    Siberian Taiga, Canadian Boreal, Europe, North America), mountain ranges (Himalayas,
    Alps, Rockies, Andes, Urals, Atlas), and stamps solid land for all 195 countries (~35ms).
    """
    land_img = Image.new("L", (ATLAS_W, ATLAS_H), 0)
    mtn_img = Image.new("L", (ATLAS_W, ATLAS_H), 0)
    arid_img = Image.new("L", (ATLAS_W, ATLAS_H), 0)
    for_img = Image.new("L", (ATLAS_W, ATLAS_H), 0)

    dl = ImageDraw.Draw(land_img)
    dm = ImageDraw.Draw(mtn_img)
    da = ImageDraw.Draw(arid_img)
    df = ImageDraw.Draw(for_img)

    # 1) CONTINENTS & MAJOR ISLANDS
    # North America
    dl.polygon(_poly_px([
        (-168, 66), (-156, 71), (-135, 70), (-110, 69), (-92, 64), (-78, 62),
        (-62, 58), (-55, 50), (-64, 44), (-70, 42), (-76, 35), (-81, 25),
        (-83, 30), (-90, 29), (-97, 26), (-97, 19), (-87, 21), (-83, 14),
        (-78, 8), (-82, 8), (-92, 15), (-105, 20), (-110, 24), (-117, 32),
        (-124, 40), (-125, 49), (-136, 58), (-152, 60), (-165, 55),
    ]), fill=255)
    dl.polygon(_poly_px([(-52, 60), (-42, 60), (-20, 72), (-16, 82), (-46, 83), (-68, 76), (-56, 68)]), fill=255)  # Greenland
    _draw_blob(dl, -19.0, 64.8, 5.5, 2.2, 255)  # Iceland
    _draw_blob(dl, -78.5, 21.5, 4.5, 1.4, 255)  # Cuba

    # South America
    dl.polygon(_poly_px([
        (-79, 9), (-72, 11), (-62, 10), (-50, 1), (-35, -6), (-38, -14),
        (-42, -23), (-53, -34), (-64, -42), (-68, -55), (-74, -52),
        (-72, -36), (-71, -18), (-81, -5), (-79, 4),
    ]), fill=255)

    # Europe
    dl.polygon(_poly_px([
        (-9, 37), (-9, 43), (-2, 43), (-4, 48), (2, 51), (8, 54), (10, 58),
        (5, 61), (14, 68), (28, 71), (44, 68), (62, 69), (60, 50),
        (42, 46), (38, 45), (30, 46), (26, 41), (22, 37), (19, 40),
        (14, 45), (16, 40), (12, 41), (8, 44), (3, 42), (-5, 36),
    ]), fill=255)
    dl.polygon(_poly_px([(-5, 50), (2, 51), (0, 55), (-2, 58), (-6, 57), (-5, 53)]), fill=255)  # UK
    _draw_blob(dl, -8.2, 53.3, 2.2, 1.8, 255)  # Ireland
    dl.polygon(_poly_px([(8, 44), (13, 45), (18, 40), (16, 38), (12, 41)]), fill=255)  # Italy
    dl.polygon(_poly_px([(20, 41), (26, 41), (24, 37), (21, 37)]), fill=255)  # Greece

    # Africa
    dl.polygon(_poly_px([
        (-10, 35), (0, 36), (11, 37), (12, 33), (20, 32), (25, 31.8), (32.4, 31.4),
        (34.5, 28), (37, 22), (43, 12), (51, 11), (42, -2), (40, -14),
        (35, -26), (28, -33), (18, -34), (14, -22), (12, -6), (9, 4),
        (2, 6), (-8, 5), (-16, 12), (-17, 16), (-14, 27),
    ]), fill=255)
    dl.polygon(_poly_px([(49, -13), (50, -18), (47, -25), (44, -24), (45, -17)]), fill=255)  # Madagascar

    # Middle East / Arabian Peninsula & Anatolia
    dl.polygon(_poly_px([
        (26, 40), (36, 42), (44, 41), (52, 37), (62, 36), (66, 25),
        (59, 22), (53, 16), (44, 13), (39, 21), (35, 29), (35.5, 33.5),
        (36, 36.5), (30, 36.8), (27, 37),
    ]), fill=255)

    # Asia
    dl.polygon(_poly_px([
        (44, 42), (58, 69), (88, 74), (130, 72), (172, 66), (160, 56),
        (142, 54), (132, 42), (126, 35), (121, 39), (122, 30), (116, 22),
        (108, 16), (104, 10), (103, 1), (100, 6), (98, 15), (90, 22),
        (80, 8), (72, 20), (66, 25), (55, 37),
    ]), fill=255)
    dl.polygon(_poly_px([(130, 31), (136, 34), (141, 36), (142, 41), (145, 44), (140, 42), (137, 37), (131, 33)]), fill=255)  # Japan
    _draw_blob(dl, 101.0, 0.0, 5.5, 2.5, 255)
    _draw_blob(dl, 110.0, -7.2, 5.5, 1.5, 255)
    _draw_blob(dl, 115.0, 1.0, 4.5, 4.0, 255)
    _draw_blob(dl, 122.0, 13.5, 3.0, 5.0, 255)
    _draw_blob(dl, 141.0, -5.5, 7.5, 3.0, 255)

    # Australia & New Zealand
    dl.polygon(_poly_px([
        (114, -22), (123, -16), (136, -12), (143, -11), (153, -26),
        (150, -37), (140, -38), (131, -32), (115, -34), (113, -27),
    ]), fill=255)
    _draw_blob(dl, 146.5, -42.2, 2.0, 1.6, 255)
    dl.polygon(_poly_px([(173, -35), (178, -38), (174, -41), (168, -46), (167, -44), (173, -39)]), fill=255)

    # Antarctica
    dl.polygon(_poly_px([
        (-180, -70), (-120, -73), (-62, -64), (-55, -72), (0, -70),
        (60, -68), (120, -67), (168, -72), (180, -72), (180, -90), (-180, -90),
    ]), fill=255)

    # 2) REAL-WORLD SEA CARVE-OUTS
    dl.polygon(_poly_px([
        (-5.5, 36.0), (2.0, 38.5), (10.5, 38.0), (14.0, 36.5), (24.0, 35.5),
        (35.0, 36.0), (35.0, 31.8), (25.0, 32.0), (12.0, 33.2), (10.0, 37.0), (0.0, 36.5),
    ]), fill=0)
    _draw_blob(dl, 4.5, 40.2, 5.2, 2.6, 0)
    _draw_blob(dl, 16.5, 38.0, 4.2, 2.2, 0)
    _draw_blob(dl, 25.0, 36.8, 3.8, 2.4, 0)
    _draw_blob(dl, 33.4, 35.0, 1.5, 0.75, 255)  # Cyprus Island

    dl.polygon(_poly_px([
        (32.8, 29.8), (34.4, 29.5), (38.8, 21.8), (43.2, 13.0),
        (41.2, 12.6), (36.8, 21.2), (32.4, 28.8),
    ]), fill=0)  # Red Sea
    _draw_blob(dl, 34.2, 43.3, 6.2, 2.1, 0)  # Black Sea
    dl.polygon(_poly_px([(48.5, 29.8), (56.2, 26.2), (55.0, 25.5), (50.5, 26.5), (48.0, 29.0)]), fill=0)  # Persian Gulf
    dl.polygon(_poly_px([(-5.0, 49.4), (1.8, 51.0), (1.4, 50.4), (-4.5, 48.8)]), fill=0)  # English Channel
    _draw_blob(dl, 51.0, 42.0, 2.2, 4.5, 0)  # Caspian Sea

    # 3) MAJOR MOUNTAIN RANGES (Green Channel: Himalayas, Alps, Rockies, Andes, Urals, Atlas, etc.)
    _draw_blob(dm, 85.0, 31.5, 14.0, 5.5, 255)   # Himalayas & Tibet
    _draw_blob(dm, 74.0, 35.5, 8.0, 3.8, 245)    # Karakoram / Hindu Kush
    for lat_a, lon_a in [(-48, -73), (-38, -71), (-26, -69), (-15, -71), (-4, -78), (5, -75)]:
        _draw_blob(dm, lon_a, lat_a, 3.8, 6.5, 240)  # Andes
    for lat_r, lon_r in [(61, -142), (54, -124), (45, -112), (38, -108), (25, -105)]:
        _draw_blob(dm, lon_r, lat_r, 5.8, 5.5, 225)  # Rockies & Sierra
    _draw_blob(dm, 9.5, 46.5, 6.5, 2.4, 240)     # European Alps
    _draw_blob(dm, 0.5, 42.7, 3.4, 1.3, 185)     # Pyrenees
    _draw_blob(dm, 43.5, 42.8, 4.8, 1.9, 230)    # Caucasus
    _draw_blob(dm, 59.5, 60.0, 3.8, 10.5, 220)   # Urals
    _draw_blob(dm, 98.0, 64.0, 18.0, 6.5, 225)   # Siberian Ice Peaks
    _draw_blob(dm, 142.0, 64.0, 16.0, 6.0, 235)  # Far East Russian Peaks
    _draw_blob(dm, 38.0, 63.0, 11.0, 3.2, 180)   # Northern Russian Frost Ridges
    _draw_blob(dm, -4.5, 32.2, 7.2, 2.3, 190)    # Atlas Mountains (North Africa)
    _draw_blob(dm, 34.5, 38.0, 7.5, 2.0, 185)    # Anatolia / Taurus
    _draw_blob(dm, 51.0, 32.5, 5.5, 4.0, 185)    # Zagros
    _draw_blob(dm, 36.2, 33.8, 1.4, 2.2, 150)    # Mount Lebanon
    _draw_blob(dm, 41.2, 22.0, 2.8, 6.5, 160)    # Hejaz
    _draw_blob(dm, 36.5, 2.0, 3.8, 7.5, 180)     # East African Rift / Kilimanjaro
    _draw_blob(dm, 138.0, 36.5, 2.4, 3.2, 185)   # Japanese Alps
    _draw_blob(dm, 170.5, -43.5, 2.2, 3.4, 200)  # Southern Alps (NZ)
    _draw_blob(dm, 145.0, -78.0, 32.0, 5.0, 215) # Transantarctic

    # 4) MAJOR DESERTS (Blue Channel: Sahara, Arabia, Gobi, Mojave/Sonoran, Atacama, Kalahari, Outback)
    _draw_blob(da, 11.0, 23.5, 26.0, 9.8, 255)   # Sahara Desert
    _draw_blob(da, 28.5, 27.0, 8.0, 5.5, 245)    # Egyptian Western/Eastern Desert
    _draw_blob(da, 46.5, 23.5, 12.0, 8.8, 255)   # Arabian Desert
    _draw_blob(da, 61.0, 34.0, 12.0, 7.2, 215)   # Iranian / Karakum Desert
    _draw_blob(da, 98.0, 42.5, 17.0, 5.8, 240)   # Gobi & Taklamakan Deserts
    _draw_blob(da, 71.0, 27.0, 4.5, 3.5, 210)    # Thar Desert
    _draw_blob(da, 132.0, -25.0, 16.0, 7.8, 255) # Australian Outback
    _draw_blob(da, -112.5, 32.5, 9.5, 6.5, 240)  # Mojave / Sonoran / Chihuahuan Deserts
    _draw_blob(da, -70.0, -23.0, 3.0, 7.5, 245)  # Atacama Desert
    _draw_blob(da, 20.5, -24.0, 7.8, 6.2, 235)   # Kalahari & Namib Deserts

    # 5) MAJOR FORESTS & JUNGLES (Alpha Channel: Amazon, Congo, Siberian Taiga, Canadian Boreal, Europe, N.America)
    _draw_blob(df, -61.0, -5.0, 17.5, 12.5, 255)   # Amazon Rainforest
    _draw_blob(df, 20.5, 0.0, 14.5, 8.8, 250)      # Congo Basin Rainforest
    _draw_blob(df, -4.0, 7.5, 9.5, 4.2, 225)       # West African Rainforest
    _draw_blob(df, 52.0, 59.0, 24.0, 8.0, 240)     # Western Russian Taiga
    _draw_blob(df, 108.0, 60.5, 42.0, 8.2, 240)    # Siberian Taiga
    _draw_blob(df, -104.0, 55.0, 28.0, 8.5, 245)   # Canadian Boreal Forest
    _draw_blob(df, -82.0, 41.0, 16.0, 10.5, 240)   # Eastern North America Temperate Forests
    _draw_blob(df, -121.0, 46.0, 7.5, 8.5, 235)    # Pacific Northwest Forests
    _draw_blob(df, 8.0, 49.5, 16.0, 8.0, 240)      # Western & Central Europe Forests
    _draw_blob(df, 18.0, 60.0, 14.0, 7.2, 235)     # Scandinavian Boreal Forests
    _draw_blob(df, 106.0, 11.0, 15.0, 12.5, 250)   # Southeast Asia Rainforest
    _draw_blob(df, 114.0, 27.5, 12.5, 8.0, 225)    # Southern China Forests
    _draw_blob(df, 139.0, 37.0, 4.8, 5.2, 230)     # Japan Forests
    _draw_blob(df, 150.0, -31.0, 4.8, 8.8, 215)    # Eastern Australia Forests
    _draw_blob(df, 172.0, -40.0, 5.2, 6.2, 230)    # New Zealand Forests
    # Egypt Nile Delta Oasis (north of Cairo, leaving Cairo/Giza surrounded by golden Sahara sand)
    df.polygon(_poly_px([(30.5, 31.4), (32.0, 31.4), (31.4, 30.35), (30.9, 30.35)]), fill=225)
    da.polygon(_poly_px([(30.5, 31.4), (32.0, 31.4), (31.4, 30.35), (30.9, 30.35)]), fill=70)

    land_img = land_img.filter(ImageFilter.GaussianBlur(radius=1.5))
    mtn_img = mtn_img.filter(ImageFilter.GaussianBlur(radius=2.6))
    arid_img = arid_img.filter(ImageFilter.GaussianBlur(radius=3.8))
    for_img = for_img.filter(ImageFilter.GaussianBlur(radius=3.0))

    # Stamp guaranteed solid flat land discs for ALL 195 recognized countries!
    dl2 = ImageDraw.Draw(land_img)
    dm2 = ImageDraw.Draw(mtn_img)
    for ap in WORLD_AIRPORTS:
        _draw_blob(dl2, ap["lon"], ap["lat"], 0.85, 0.65, 255)
        _draw_blob(dm2, ap["lon"], ap["lat"], 0.72, 0.55, 0)

    rgba_u8 = np.stack([
        np.asarray(land_img, dtype=np.uint8),
        np.asarray(mtn_img, dtype=np.uint8),
        np.asarray(arid_img, dtype=np.uint8),
        np.asarray(for_img, dtype=np.uint8),
    ], axis=-1)
    rgba_f32 = rgba_u8.astype(np.float32) * (1.0 / 255.0)
    return rgba_f32, rgba_u8


def get_earth_atlas_u8() -> np.ndarray:
    global _EARTH_ATLAS_F32, _EARTH_ATLAS_U8
    if _EARTH_ATLAS_U8 is None:
        _EARTH_ATLAS_F32, _EARTH_ATLAS_U8 = _build_earth_atlas()
    return _EARTH_ATLAS_U8


def get_earth_atlas_f32() -> np.ndarray:
    global _EARTH_ATLAS_F32, _EARTH_ATLAS_U8
    if _EARTH_ATLAS_F32 is None:
        _EARTH_ATLAS_F32, _EARTH_ATLAS_U8 = _build_earth_atlas()
    return _EARTH_ATLAS_F32


def _smoothstep_scalar(e0: float, e1: float, x: float) -> float:
    t = (x - e0) / (e1 - e0) if e1 != e0 else 0.0
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _sample_atlas_scalar(x: float, z: float) -> tuple[float, float, float, float, float, float]:
    atlas = get_earth_atlas_f32()
    lon = EARTH_ORIGIN_LON + x / EARTH_DEG_X
    lat = EARTH_ORIGIN_LAT - z / EARTH_DEG_Z
    lon_w = ((lon + 180.0) % 360.0) - 180.0
    lat_c = max(-89.5, min(89.5, lat))

    fx = ((lon_w + 180.0) / 360.0) * (ATLAS_W - 1)
    fy = ((90.0 - lat_c) / 180.0) * (ATLAS_H - 1)

    x0 = int(fx)
    y0 = int(fy)
    x1 = (x0 + 1) % ATLAS_W
    y1 = min(y0 + 1, ATLAS_H - 1)
    tx = fx - x0
    ty = fy - y0

    c00 = atlas[y0, x0]
    c10 = atlas[y0, x1]
    c01 = atlas[y1, x0]
    c11 = atlas[y1, x1]

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    r = float(c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11)
    g = float(c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11)
    b = float(c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11)
    a = float(c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11)
    return r, g, b, a, lat_c, lon_w


def _nearby_ap_tuples(x: float, z: float):
    gx = int(math.floor(x / _AP_GRID_CELL))
    gz = int(math.floor(z / _AP_GRID_CELL))
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            bucket = _AP_GRID.get((gx + dx, gz + dz))
            if bucket:
                for item in bucket:
                    yield item


def _hub_masks_scalar(x: float, z: float) -> tuple[float, float, float]:
    air_flat = 0.0
    city_flat = 0.0
    hub_land = 0.0
    for apx, apz, cpx, cpz, rhl, _, _ in _nearby_ap_tuples(x, z):
        dx_a = abs(x - apx)
        dz_a = abs(z - apz)
        if dx_a < 1700.0 and dz_a < (rhl + 1500.0):
            ex = max(dx_a - 360.0, 0.0)
            ez = max(dz_a - (rhl + 220.0), 0.0)
            af = 1.0 - _smoothstep_scalar(0.0, 210.0, math.hypot(ex, ez))
            if af > air_flat:
                air_flat = af
            hl = 1.0 - _smoothstep_scalar(780.0, 1280.0, math.hypot(dx_a, dz_a))
            if hl > hub_land:
                hub_land = hl
        dx_c = abs(x - cpx)
        dz_c = abs(z - cpz)
        if dx_c < 1800.0 and dz_c < 1800.0:
            ex = max(dx_c - 820.0, 0.0)
            ez = max(dz_c - 820.0, 0.0)
            cf = 1.0 - _smoothstep_scalar(0.0, 240.0, math.hypot(ex, ez))
            if cf > city_flat:
                city_flat = cf
            hlc = 1.0 - _smoothstep_scalar(860.0, 1380.0, math.hypot(dx_c, dz_c))
            if hlc > hub_land:
                hub_land = hlc
    return air_flat, city_flat, hub_land


def evaluate_world_point(x: float, z: float) -> dict:
    land_raw, mtn_env, arid, forest, lat, lon = _sample_atlas_scalar(x, z)
    air_flat, city_flat, hub_land = _hub_masks_scalar(x, z)
    keep_flat = max(air_flat, city_flat)

    sea_channel = (1.0 - _smoothstep_scalar(0.32, 0.56, land_raw)) * (1.0 - hub_land)
    if keep_flat > 0.999:
        return {
            "land_height": 0.0, "water_mask": 0.0, "sea_mask": 0.0,
            "mountain_env": 0.0, "aridity": arid, "forest": forest,
            "lat": lat, "lon": lon, "air_flat": air_flat, "city_flat": city_flat,
        }

    ridge = (
        0.52
        + 0.28 * abs(math.sin(x * 0.0012 + z * 0.0009))
        + 0.20 * abs(math.cos(x * 0.0021 - z * 0.0017))
    )
    rolling = 3.5 + 4.5 * math.sin(x * 0.00085) * math.cos(z * 0.00085)
    mtn_h = mtn_env * ridge * MOUNTAIN_HEIGHT * (1.0 - sea_channel)
    land_h = ((rolling + mtn_h) * (1.0 - sea_channel) + (-44.0) * sea_channel) * (1.0 - keep_flat)

    submerged = max(0.0, SEA_LEVEL_Y - land_h)
    water_mask = _smoothstep_scalar(0.0, 5.0, submerged) * (1.0 - keep_flat)
    final_y = max(land_h, SEA_LEVEL_Y) * (1.0 - air_flat)

    return {
        "land_height": final_y, "water_mask": water_mask, "sea_mask": sea_channel,
        "mountain_env": mtn_env * (1.0 - sea_channel) * (1.0 - keep_flat),
        "aridity": arid, "forest": forest, "lat": lat, "lon": lon,
        "air_flat": air_flat, "city_flat": city_flat,
    }


def evaluate_world_grid(xx: np.ndarray, zz: np.ndarray) -> dict:
    atlas = get_earth_atlas_f32()
    lon = EARTH_ORIGIN_LON + xx * (1.0 / EARTH_DEG_X)
    lat = EARTH_ORIGIN_LAT - zz * (1.0 / EARTH_DEG_Z)
    lon_w = ((lon + 180.0) % 360.0) - 180.0
    lat_c = np.clip(lat, -89.5, 89.5)

    fx = ((lon_w + 180.0) / 360.0) * (ATLAS_W - 1)
    fy = ((90.0 - lat_c) / 180.0) * (ATLAS_H - 1)

    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = (x0 + 1) % ATLAS_W
    y1 = np.minimum(y0 + 1, ATLAS_H - 1)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    sampled = (
        atlas[y0, x0] * w00[..., None]
        + atlas[y0, x1] * w10[..., None]
        + atlas[y1, x0] * w01[..., None]
        + atlas[y1, x1] * w11[..., None]
    )
    land_raw = sampled[..., 0]
    mtn_env = sampled[..., 1]
    arid = sampled[..., 2]
    forest = sampled[..., 3]

    x_min, x_max = float(xx.min()) - 1800.0, float(xx.max()) + 1800.0
    z_min, z_max = float(zz.min()) - 1800.0, float(zz.max()) + 1800.0
    air_flat = np.zeros_like(xx, dtype=np.float32)
    city_flat = np.zeros_like(xx, dtype=np.float32)
    hub_land = np.zeros_like(xx, dtype=np.float32)

    # Fast vectorized bounding filter over all 195 airports
    in_bounds = np.where((_AP_XS >= x_min) & (_AP_XS <= x_max) & (_AP_ZS >= z_min) & (_AP_ZS <= z_max))[0]
    for i in in_bounds:
        apx, apz, cpx, cpz, rhl, _, _ = _AP_TUPLES[int(i)]
        dx = np.abs(xx - apx)
        dz = np.abs(zz - apz)
        ex = np.maximum(dx - 360.0, 0.0)
        ez = np.maximum(dz - (rhl + 220.0), 0.0)
        t = np.clip(np.hypot(ex, ez) / 210.0, 0.0, 1.0)
        air_flat = np.maximum(air_flat, 1.0 - t * t * (3.0 - 2.0 * t))
        th = np.clip((np.hypot(dx, dz) - 780.0) / 500.0, 0.0, 1.0)
        hub_land = np.maximum(hub_land, 1.0 - th * th * (3.0 - 2.0 * th))

        dxc = np.abs(xx - cpx)
        dzc = np.abs(zz - cpz)
        exc = np.maximum(dxc - 820.0, 0.0)
        ezc = np.maximum(dzc - 820.0, 0.0)
        tc = np.clip(np.hypot(exc, ezc) / 240.0, 0.0, 1.0)
        city_flat = np.maximum(city_flat, 1.0 - tc * tc * (3.0 - 2.0 * tc))
        thc = np.clip((np.hypot(dxc, dzc) - 860.0) / 520.0, 0.0, 1.0)
        hub_land = np.maximum(hub_land, 1.0 - thc * thc * (3.0 - 2.0 * thc))

    t_sea = np.clip((land_raw - 0.32) / 0.24, 0.0, 1.0)
    sea_channel = (1.0 - t_sea * t_sea * (3.0 - 2.0 * t_sea)) * (1.0 - hub_land)
    keep_flat = np.maximum(air_flat, city_flat)

    ridge = (
        0.52
        + 0.28 * np.abs(np.sin(xx * 0.0012 + zz * 0.0009))
        + 0.20 * np.abs(np.cos(xx * 0.0021 - zz * 0.0017))
    )
    rolling = 3.5 + 4.5 * np.sin(xx * 0.00085) * np.cos(zz * 0.00085)
    mtn_h = mtn_env * ridge * MOUNTAIN_HEIGHT * (1.0 - sea_channel)
    land_h = ((rolling + mtn_h) * (1.0 - sea_channel) + (-44.0) * sea_channel) * (1.0 - keep_flat)

    submerged = np.maximum(0.0, SEA_LEVEL_Y - land_h)
    tw = np.clip(submerged / 5.0, 0.0, 1.0)
    water_mask = (tw * tw * (3.0 - 2.0 * tw)) * (1.0 - keep_flat)
    final_y = np.maximum(land_h, SEA_LEVEL_Y) * (1.0 - air_flat)

    return {
        "land_height": final_y, "water_mask": water_mask, "sea_mask": sea_channel,
        "mountain_env": mtn_env * (1.0 - sea_channel) * (1.0 - keep_flat),
        "aridity": arid, "forest": forest, "lat": lat_c, "lon": lon_w,
        "air_flat": air_flat, "city_flat": city_flat,
    }


def is_ocean_xz(x: float, z: float) -> bool:
    return evaluate_world_point(float(x), float(z))["water_mask"] > 0.30


def get_terrain_height(x: float, z: float) -> float:
    return evaluate_world_point(float(x), float(z))["land_height"]


def detect_territory(x: float, z: float) -> tuple[str, bool]:
    """
    Returns (territory_name, is_water) for live border crossing announcements:
      - Over water: Mediterranean Sea, Red Sea, Black Sea, Persian Gulf, Caspian Sea,
        Caribbean Sea, Atlantic Ocean, Pacific Ocean, Indian Ocean, Arctic Ocean, Southern Ocean
      - Over land: Exact country name among all 195 recognized countries (or Antarctica)
    """
    pt = evaluate_world_point(float(x), float(z))
    lat, lon = pt["lat"], pt["lon"]

    if pt["water_mask"] > 0.48:
        if 30.0 < lat < 45.2 and -6.0 < lon < 37.0:
            return "MEDITERRANEAN SEA", True
        if 40.5 < lat < 47.2 and 27.0 < lon < 42.5:
            return "BLACK SEA", True
        if 12.0 < lat < 30.6 and 32.0 < lon < 44.0:
            return "RED SEA", True
        if 23.5 < lat < 30.5 and 47.5 < lon < 56.8:
            return "PERSIAN GULF", True
        if 36.5 < lat < 47.5 and 46.5 < lon < 54.5:
            return "CASPIAN SEA", True
        if 9.5 < lat < 23.5 and -88.0 < lon < -59.0:
            return "CARIBBEAN SEA", True
        if lat > 66.0:
            return "ARCTIC OCEAN", True
        if lat < -58.0:
            return "SOUTHERN OCEAN", True
        if -72.0 < lon < 18.0:
            return "ATLANTIC OCEAN", True
        if 20.0 < lon < 118.0 and lat < 28.0:
            return "INDIAN OCEAN", True
        return "PACIFIC OCEAN", True

    if lat < -63.0:
        return "ANTARCTICA", False

    # Fast vectorized nearest-country Voronoi lookup across all 195 countries (<20 microseconds)
    d2 = (_AP_XS - float(x)) ** 2 + (_AP_ZS - float(z)) ** 2
    idx = int(np.argmin(d2))
    return WORLD_AIRPORTS[idx]["country"].upper(), False


def get_biome_label(x: float, z: float) -> str:
    terr, is_w = detect_territory(x, z)
    if is_w:
        return terr.title()
    pt = evaluate_world_point(float(x), float(z))
    lat, lon = pt["lat"], pt["lon"]
    if lat < -62.0:
        return "Antarctica (Polar Ice)"
    if pt["mountain_env"] > 0.36:
        if 25.0 < lat < 40.0 and 65.0 < lon < 105.0:
            return f"{terr.title()} (Himalayas)"
        if lon < -60.0 and lat < 10.0:
            return f"{terr.title()} (Andes)"
        if lon < -95.0:
            return f"{terr.title()} (Rockies)"
        if 42.0 < lat < 49.0 and 4.0 < lon < 17.0:
            return f"{terr.title()} (Alps)"
        return f"{terr.title()} (Mountains)"
    if pt["aridity"] > 0.50:
        return f"{terr.title()} (Desert)"
    if lat > 53.0:
        return f"{terr.title()} (Winter / Boreal)"
    if abs(lat) < 16.0 and pt["forest"] > 0.35:
        return f"{terr.title()} (Rainforest)"
    if pt["forest"] > 0.28:
        return f"{terr.title()} (Forest)"
    return terr.title()


_ALL_AP_RUNWAYS = [
    (
        float(ap["pos"][0]),
        float(ap["pos"][1]),
        float(ap.get("rwy_half_len", 600.0)),
        float(ap.get("rwy_half_w", 28.0)),
        ap["id"],
    )
    for ap in WORLD_AIRPORTS
]


def is_in_runway_exclusion_zone(
    x: float,
    z: float,
    half_w: float = 0.0,
    half_d: float = 0.0,
    side_margin: float = 155.0,
    approach_margin: float = 380.0,
    exclude_apron: bool = True,
    ignore_airport_id: str | None = None,
) -> bool:
    """
    Authoritative global runway & airport exclusion check across ALL 195 airfields.
    Tests a footprint centered at (x, z) with half-extents (half_w, half_d) against every runway's
    oriented bounding box (width + taxiway/side safety buffer, length + approach clearway on both ends)
    and concrete apron so ZERO buildings, city tiles, or props ever overlap any runway on Earth.
    """
    hw = max(0.0, float(half_w))
    hd = max(0.0, float(half_d))
    for apx, apz, rhl, rhw, ap_id in _ALL_AP_RUNWAYS:
        dx = abs(x - apx)
        dz = abs(z - apz)
        if ignore_airport_id is not None and ap_id == ignore_airport_id:
            # Own airport terminal: still strictly forbidden from runway + parallel inner strip + approach!
            if dx < (rhw + 92.0 + hw) and dz < (rhl + approach_margin + hd):
                return True
            continue
        # Full runway + approach clearway OBB (both ends)
        if dx < (rhw + side_margin + hw) and dz < (rhl + approach_margin + hd):
            return True
        # Full apron + parallel taxiways (x = apx ± 110m)
        if exclude_apron and dx < (245.0 + hw) and dz < (rhl * 0.70 + 135.0 + hd):
            return True
    return False


def is_runway_or_spawn_xz(
    x: float,
    z: float,
    dest_x: float = 0.0,
    dest_z: float = 0.0,
    half_w: float = 0.0,
    half_d: float = 0.0,
) -> bool:
    if is_in_runway_exclusion_zone(x, z, half_w=half_w, half_d=half_d):
        return True
    if dest_x != 0.0 or dest_z != 0.0:
        if abs(x - dest_x) < (165.0 + half_w) and abs(z - dest_z) < (880.0 + half_d):
            return True
    return False


def find_airport_at_runway(x: float, z: float, margin_x: float = 48.0, margin_z: float = 110.0) -> dict | None:
    for apx, apz, _, _, rhl, rhw, ap in _nearby_ap_tuples(x, z):
        if abs(x - apx) <= (rhw + margin_x) and abs(z - apz) <= (rhl + margin_z):
            return ap
    return None


def _glsl_fract(v: float) -> float:
    return v - math.floor(v)


def _glsl_hash21(px: float, py: float) -> float:
    px = _glsl_fract(px * 127.1)
    py = _glsl_fract(py * 311.7)
    d = px * (px + 34.5) + py * (py + 34.5)
    px += d
    py += d
    return _glsl_fract(px * py)


def _glsl_noise2(px: float, py: float) -> float:
    ix, iy = math.floor(px), math.floor(py)
    fx, fy = px - ix, py - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _glsl_hash21(ix, iy)
    b = _glsl_hash21(ix + 1.0, iy)
    c = _glsl_hash21(ix, iy + 1.0)
    d = _glsl_hash21(ix + 1.0, iy + 1.0)
    ab = a + (b - a) * ux
    cd = c + (d - c) * ux
    return ab + (cd - ab) * uy


def _glsl_fbm(px: float, py: float) -> float:
    val = 0.0
    amp = 0.5
    for _ in range(4):
        val += amp * _glsl_noise2(px, py)
        # Matches GLSL column-major mat2(0.80, -0.60, 0.60, 0.80) * p
        nx = (0.80 * px + 0.60 * py) * 2.03 + 11.3
        ny = (-0.60 * px + 0.80 * py) * 2.03 + 7.9
        px, py = nx, ny
        amp *= 0.5
    return val


def _nile_river_metrics(x: float, z: float) -> tuple[float, float]:
    """
    Exact Python mirror of shaders.py Nile River spline + FBM local meander bend + Rosetta/Damietta Delta branches.
    Returns (river_d_m, half_w_m), where river_d_m <= half_w_m means strictly inside the rendered Nile water.
    """
    n_lon = 31.4 + x / 780.0
    n_lat = 30.1 - z / 840.0
    if n_lat < -1.5 or n_lat > 31.90 or n_lon < 27.2 or n_lon > 35.8:
        return 1e6, 0.0
    d_lat = 30.1 - n_lat
    main_lon = (
        30.44
        - 0.38 * math.sin(d_lat * 0.42 + 0.35)
        + 0.86 * math.sin(d_lat * 0.19)
        + 0.28 * math.sin(d_lat * 0.92 + 1.1)
        + 0.14 * math.sin(d_lat * 2.15 + 0.6)
        + 0.06 * math.sin(d_lat * 4.40)
        + 0.55 * max(0.0, min(1.0, (18.0 - n_lat) / 18.0))
    )
    local_bend = (
        (_glsl_fbm(z * 0.00055, x * 0.00018 + 3.7) - 0.5) * 195.0
        + (_glsl_fbm(z * 0.0019, 11.4) - 0.5) * 78.0
    )
    dist_x_w = abs((n_lon - main_lon) * 780.0 - local_bend)
    width_scale = 1.0
    if n_lat > 30.38:
        dt_n = max(0.0, min(1.0, (n_lat - 30.38) / 1.42))
        s_curve = dt_n * dt_n * (3.0 - 2.0 * dt_n)
        d_anc = 30.1 - 30.38
        anchor_lon = (
            30.44
            - 0.38 * math.sin(d_anc * 0.42 + 0.35)
            + 0.86 * math.sin(d_anc * 0.19)
            + 0.28 * math.sin(d_anc * 0.92 + 1.1)
            + 0.14 * math.sin(d_anc * 2.15 + 0.6)
            + 0.06 * math.sin(d_anc * 4.40)
        )
        lon_ros = anchor_lon - s_curve * 0.92 - 0.12 * math.sin(dt_n * math.pi) * dt_n
        lon_dam = anchor_lon + s_curve * 1.08 + 0.14 * math.sin(dt_n * math.pi) * dt_n
        bend_ros = local_bend * (1.0 - 0.35 * s_curve)
        bend_dam = local_bend * (1.0 - 0.35 * s_curve)
        d_ros = abs((n_lon - lon_ros) * 780.0 - bend_ros)
        d_dam = abs((n_lon - lon_dam) * 780.0 - bend_dam)
        dist_x_w = min(d_ros, d_dam)
        width_scale = 1.0 + (0.64 - 1.0) * s_curve
    w_var = 0.84 + 0.32 * _glsl_fbm(z * 0.0009, 2.3)
    bank_j = (_glsl_fbm(x * 0.0055, z * 0.0055) - 0.5) * 26.0
    river_d = max(0.0, dist_x_w + bank_j)
    half_w = 56.0 * width_scale * w_var
    return river_d, half_w


def nile_river_distance_m(x: float, z: float) -> float:
    """
    Returns exact horizontal distance in world units (meters) from (x, z) to the rendered meandering
    Nile River centerline or its Rosetta/Damietta Delta branches (bit-for-bit matched to shaders.py).
    Returns 1e6 outside Egypt/Sudan.
    """
    river_d, _ = _nile_river_metrics(x, z)
    return river_d


def nile_river_clearance_m(x: float, z: float) -> float:
    """
    Returns signed clearance in meters outside the rendered Nile River water edge (river_d - half_w).
    Values <= 0.0 mean strictly inside the Nile River water channel!
    """
    river_d, half_w = _nile_river_metrics(x, z)
    return river_d - half_w


def is_water_or_nile(
    x: float,
    z: float,
    water_thresh: float = 0.25,
    nile_pad: float = 155.0,
    pad_r: float = 0.0,
) -> bool:
    """
    Returns True if (x, z) — or any footprint corner/edge within pad_r — sits inside ocean/coastal water
    (water_mask > water_thresh or land_height <= SEA_LEVEL_Y + 0.25) or inside/near the rendered meandering Nile River.
    Used to strictly prevent ANY building, city tile, terminal, or prop from spawning in water!
    """
    pts = [(x, z)]
    if pad_r > 1.0:
        pts.extend([
            (x - pad_r, z - pad_r),
            (x + pad_r, z - pad_r),
            (x - pad_r, z + pad_r),
            (x + pad_r, z + pad_r),
            (x - pad_r, z),
            (x + pad_r, z),
            (x, z - pad_r),
            (x, z + pad_r),
        ])
    shore_clear = max(65.0, nile_pad - 75.0)
    for px, pz in pts:
        geo = evaluate_world_point(px, pz)
        if geo["water_mask"] > water_thresh:
            return True
        if geo["land_height"] <= (SEA_LEVEL_Y + 0.25) and geo["air_flat"] < 0.5 and geo["city_flat"] < 0.5:
            return True
        if nile_pad > 0.0:
            r_d, r_hw = _nile_river_metrics(px, pz)
            if r_d < nile_pad or (r_d - r_hw) < shore_clear:
                return True
    return False


def generate_minimap_rgb(width: int = 320, height: int = 190) -> np.ndarray:
    min_x, max_x, min_z, max_z = WORLD_MAP_BOUNDS
    xs = np.linspace(min_x, max_x, width, dtype=np.float32)
    zs = np.linspace(min_z, max_z, height, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs)

    geo = evaluate_world_grid(xx, zz)
    w_mask = geo["water_mask"]
    mtn = geo["mountain_env"]
    arid = geo["aridity"]
    forest = geo["forest"]
    lat = geo["lat"]
    lon = geo["lon"]

    r = np.full_like(xx, 92.0)
    g = np.full_like(xx, 138.0)
    b = np.full_like(xx, 82.0)

    f_w = np.clip(forest * 0.85, 0.0, 0.90)
    r = r * (1.0 - f_w) + 46.0 * f_w
    g = g * (1.0 - f_w) + 114.0 * f_w
    b = b * (1.0 - f_w) + 56.0 * f_w

    d_w = np.clip(arid, 0.0, 1.0)
    r = r * (1.0 - d_w) + 214.0 * d_w
    g = g * (1.0 - d_w) + 178.0 * d_w
    b = b * (1.0 - d_w) + 116.0 * d_w

    t_rus = np.clip((lat - 53.0) / 11.0, 0.0, 1.0)
    t_pol = np.clip((np.abs(lat) - 63.0) / 8.0, 0.0, 1.0)
    snow_w = np.maximum(t_pol, t_rus * np.where(lon > 24.0, 0.92, 0.72))
    r = r * (1.0 - snow_w) + 220.0 * snow_w
    g = g * (1.0 - snow_w) + 234.0 * snow_w
    b = b * (1.0 - snow_w) + 248.0 * snow_w

    m_blend = np.clip(mtn * 1.1, 0.0, 0.88)
    r = r * (1.0 - m_blend) + (142.0 + 75.0 * snow_w) * m_blend
    g = g * (1.0 - m_blend) + (132.0 + 95.0 * snow_w) * m_blend
    b = b * (1.0 - m_blend) + (126.0 + 118.0 * snow_w) * m_blend

    peak_cap = np.clip((mtn - 0.55) / 0.30, 0.0, 1.0)
    r = r * (1.0 - peak_cap * 0.75) + 245.0 * (peak_cap * 0.75)
    g = g * (1.0 - peak_cap * 0.75) + 250.0 * (peak_cap * 0.75)
    b = b * (1.0 - peak_cap * 0.75) + 255.0 * (peak_cap * 0.75)

    shore = np.clip(w_mask * (1.0 - w_mask) * 4.0, 0.0, 1.0)
    sea_r = 12.0 + 36.0 * shore
    sea_g = 46.0 + 74.0 * shore
    sea_b = 98.0 + 62.0 * shore

    r = r * (1.0 - w_mask) + sea_r * w_mask
    g = g * (1.0 - w_mask) + sea_g * w_mask
    b = b * (1.0 - w_mask) + sea_b * w_mask

    coast = np.clip(1.0 - np.abs(w_mask - 0.38) * 5.0, 0.0, 1.0)
    r += coast * 26.0
    g += coast * 34.0
    b += coast * 38.0

    # Carve distinct, natural meandering Nile River + lush green Nile Valley from Lake Victoria to Mediterranean
    def _nile_lon_arr(lat_v: np.ndarray) -> np.ndarray:
        d = 30.1 - lat_v
        return (
            30.44
            - 0.38 * np.sin(d * 0.42 + 0.35)
            + 0.86 * np.sin(d * 0.19)
            + 0.28 * np.sin(d * 0.92 + 1.1)
            + 0.14 * np.sin(d * 2.15 + 0.6)
            + 0.06 * np.sin(d * 4.40)
            + 0.55 * np.clip((18.0 - lat_v) / 18.0, 0.0, 1.0)
        )

    # Pixel width in degrees for crisp narrow river & green Nile Valley strip on any map size
    deg_per_px = 360.0 / max(float(width), 1.0)
    in_main = (lat >= -1.2) & (lat <= 30.40) & (w_mask < 0.65)
    main_dlon = np.abs(lon - _nile_lon_arr(lat))

    in_delta = (lat > 30.38) & (lat <= 31.80) & (w_mask < 0.72)
    dt_n = np.clip((lat - 30.38) / 1.42, 0.0, 1.0)
    s_curve = dt_n * dt_n * (3.0 - 2.0 * dt_n)
    anchor_lon = (
        30.44
        - 0.38 * math.sin(-0.28 * 0.42 + 0.35)
        + 0.86 * math.sin(-0.28 * 0.19)
        + 0.28 * math.sin(-0.28 * 0.92 + 1.1)
        + 0.14 * math.sin(-0.28 * 2.15 + 0.6)
    )
    lon_ros = anchor_lon - s_curve * 0.88 - 0.14 * np.sin(dt_n * 3.8)
    lon_dam = anchor_lon + s_curve * 1.12 + 0.16 * np.sin(dt_n * 3.4 + 0.5)
    delta_dlon = np.minimum(np.abs(lon - lon_ros), np.abs(lon - lon_dam))
    in_delta_fan = in_delta & (lon >= lon_ros - 0.35) & (lon <= lon_dam + 0.35)

    river_dlon = np.where(in_main, main_dlon, np.where(in_delta, delta_dlon, 99.0))
    nile_valley = np.clip(1.0 - (river_dlon - deg_per_px * 0.95) / (deg_per_px * 1.55), 0.0, 1.0)
    nile_valley = np.maximum(nile_valley, np.where(in_delta_fan, 0.88, 0.0)) * (1.0 - np.clip(w_mask * 1.4, 0.0, 1.0))
    nile_water = np.clip(1.0 - (river_dlon - deg_per_px * 0.55) / (deg_per_px * 0.55), 0.0, 1.0)

    # Lush green Nile Valley cutting cleanly through the yellow Sahara Desert
    r = r * (1.0 - nile_valley * 0.78) + 52.0 * (nile_valley * 0.78)
    g = g * (1.0 - nile_valley * 0.78) + 148.0 * (nile_valley * 0.78)
    b = b * (1.0 - nile_valley * 0.78) + 64.0 * (nile_valley * 0.78)

    # Crisp narrow cerulean-blue Nile River ribbon
    r = r * (1.0 - nile_water) + 32.0 * nile_water
    g = g * (1.0 - nile_water) + 152.0 * nile_water
    b = b * (1.0 - nile_water) + 228.0 * nile_water

    return np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)


def build_leg_between(from_id: str, to_id: str, index: int = 0) -> dict:
    src = AIRPORTS_BY_ID[from_id]
    dst = AIRPORTS_BY_ID[to_id]
    ox, oz = src["pos"]
    dx, dz = dst["pos"]
    cx, cz = dst["city_pos"]
    total_world_dist = max(1.0, math.hypot(dx - ox, dz - oz))
    real_km = total_world_dist / WORLD_UNITS_PER_KM

    raw_wps = CORRIDOR_WAYPOINTS.get((src["id"], dst["id"]))
    if not raw_wps:
        rev = CORRIDOR_WAYPOINTS.get((dst["id"], src["id"]))
        if rev:
            raw_wps = list(reversed(rev))
        else:
            steps = 2 if total_world_dist > 26000.0 else 1
            raw_wps = []
            for s in range(1, steps + 1):
                f = s / (steps + 1)
                wx = ox + (dx - ox) * f
                wz = oz + (dz - oz) * f
                terr, _ = detect_territory(wx, wz)
                raw_wps.append((f"{terr.title()} Corridor", wx, wz, 340.0))

    pts = []
    for w_name, wx, wz, w_alt in raw_wps:
        pts.append({"name": w_name, "x": float(wx), "y": float(w_alt), "z": float(wz), "is_destination": False})
    pts.append({"name": f"{dst['airport']} ({dst['country']})", "x": float(dx), "y": 35.0, "z": float(dz), "is_destination": True})

    est_flight_s = total_world_dist / 155.0
    recommended_time_s = max(140.0, round(est_flight_s * 1.65 + 45.0, 0))

    return {
        "index": index,
        "from_id": src["id"],
        "to_id": dst["id"],
        "from_country": src["country"],
        "from_airport": src["airport"],
        "from_code": src["code"],
        "to_country": dst["country"],
        "to_airport": dst["airport"],
        "to_code": dst["code"],
        "real_km": float(real_km),
        "total_world_dist": float(total_world_dist),
        "recommended_time_s": float(recommended_time_s),
        "origin_x": float(ox),
        "origin_z": float(oz),
        "dest_x": float(dx),
        "dest_z": float(dz),
        "dest_city_x": float(cx),
        "dest_city_z": float(cz),
        "landing_radius": float(dst.get("landing_radius", 880.0)),
        "waypoints": pts,
    }


def build_tour_legs(start_id: str = "egypt", first_dest_id: str | None = "france") -> list[dict]:
    s_id = AIRPORTS_BY_ID[start_id]["id"]
    order = [s_id]
    if first_dest_id and first_dest_id in AIRPORTS_BY_ID:
        d_id = AIRPORTS_BY_ID[first_dest_id]["id"]
        if d_id != s_id:
            order.append(d_id)
    for aid in DEFAULT_TOUR_ORDER:
        if aid not in order and aid in AIRPORTS_BY_ID:
            order.append(aid)

    legs = []
    for i in range(len(order)):
        legs.append(build_leg_between(order[i], order[(i + 1) % len(order)], index=i))
    return legs


class MissionManager:
    def __init__(self, start_id: str = "egypt", first_dest_id: str = "france"):
        self.legs = build_tour_legs(start_id, first_dest_id)
        self.leg_index = 0
        self.wp_index = 0
        self.phase = "TAKEOFF"
        self.awaiting_next_leg = False
        self.landed_airport_id: str | None = None
        self.status_banner = ""
        self.banner_timer = 0.0

    def configure_tour(self, start_id: str = "egypt", first_dest_id: str | None = "france"):
        self.legs = build_tour_legs(start_id, first_dest_id)
        leg = self.legs[0]
        self.reset_for_leg(0, f"DEPART {leg['from_country'].upper()} -> {leg['to_country'].upper()} ({leg['to_code']})")

    @property
    def current_leg(self) -> dict:
        return self.legs[self.leg_index % len(self.legs)]

    @property
    def active_waypoint(self) -> dict:
        wps = self.current_leg["waypoints"]
        return wps[min(self.wp_index, len(wps) - 1)]

    def reset_for_leg(self, leg_idx: int, message: str = ""):
        self.leg_index = leg_idx % len(self.legs)
        self.wp_index = 0
        self.phase = "TAKEOFF"
        self.awaiting_next_leg = False
        self.landed_airport_id = None
        if message:
            self.status_banner = message
            self.banner_timer = 5.0

    def mark_arrived(self, grade: str, earned: int, free_flight: bool = False):
        leg = self.current_leg
        self.phase = "ARRIVED"
        self.awaiting_next_leg = True
        self.landed_airport_id = leg["to_id"]
        if free_flight:
            self.status_banner = f"ARRIVED AT {leg['to_airport'].upper()}! PRESS [N] FOR NEXT ROUTE"
        else:
            self.status_banner = (
                f"LANDED IN {leg['to_country'].upper()} (GRADE {grade}, +{earned} CR) — PRESS [N] FOR NEXT LEG"
            )
        self.banner_timer = 12.0

    def next_leg(self):
        nxt = (self.leg_index + 1) % len(self.legs)
        leg = self.legs[nxt]
        self.reset_for_leg(
            nxt,
            f"NEXT FLIGHT: {leg['from_country'].upper()} -> {leg['to_country'].upper()} ({leg['to_airport']})",
        )

    def _world_to_real_km(self, world_dist: float) -> float:
        return max(0.0, world_dist / WORLD_UNITS_PER_KM)

    def distance_to_active_km(self, pos: np.ndarray) -> float:
        wp = self.active_waypoint
        dist_u = math.hypot(wp["x"] - float(pos[0]), wp["z"] - float(pos[2]))
        return self._world_to_real_km(dist_u)

    def distance_to_destination_km(self, pos: np.ndarray) -> float:
        leg = self.current_leg
        dist_u = math.hypot(leg["dest_x"] - float(pos[0]), leg["dest_z"] - float(pos[2]))
        return self._world_to_real_km(dist_u)

    def bearing_deg(self, pos: np.ndarray, yaw: float) -> float:
        wp = self.active_waypoint
        dx = wp["x"] - float(pos[0])
        dz = wp["z"] - float(pos[2])
        target_yaw = math.atan2(dx, dz)
        diff = (yaw - target_yaw + math.pi) % (2.0 * math.pi) - math.pi
        return math.degrees(diff)

    @staticmethod
    def compass_heading_deg(yaw: float) -> float:
        return math.degrees(math.atan2(math.sin(yaw), -math.cos(yaw))) % 360.0

    def update(self, pos: np.ndarray, speed: float, on_ground: bool, ground_y: float, dt: float):
        if self.banner_timer > 0.0:
            self.banner_timer = max(0.0, self.banner_timer - dt)
            if self.banner_timer == 0.0:
                self.status_banner = ""

        if self.awaiting_next_leg:
            return

        leg = self.current_leg
        wp = self.active_waypoint
        dist_wp = math.hypot(wp["x"] - float(pos[0]), wp["z"] - float(pos[2]))
        dist_dest = math.hypot(leg["dest_x"] - float(pos[0]), leg["dest_z"] - float(pos[2]))

        if on_ground and speed < 5.0 and dist_dest > leg.get("landing_radius", 880.0):
            self.phase = "TAKEOFF"
        elif dist_dest <= leg.get("landing_radius", 880.0) * 3.0:
            self.phase = "APPROACH"
        else:
            self.phase = "ENROUTE"

        if not wp.get("is_destination", False):
            if dist_wp < 1100.0:
                self.wp_index += 1
                next_wp = self.active_waypoint
                self.status_banner = f"WAYPOINT PASSED -> {next_wp['name'].upper()}"
                self.banner_timer = 4.5
