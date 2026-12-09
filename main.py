import math
import os
import random
import moderngl
import numpy as np
import pygame

from assets import (
    Cockpit3DRenderer,
    RadioManager,
    SoundManager,
    StoryVoiceManager,
    billboard_light_vao,
    box_vao,
    build_airport_runway_lighting_vaos,
    create_dummy_texture,
    create_procedural_ground_textures,
    create_shadow_map,
    create_world_map_texture,
    extract_obj_building_aabbs,
    foam_ring_vao,
    load_f15_asset,
    load_obj_asset,
    render_parts,
    render_shadow_parts,
    sky_sphere_vao,
    sphere_vao,
    terrain_grid_vao,
    transform_local_aabbs,
)
from career import AVAILABLE_CONTRACTS, CareerManager, StoryManager
from config import (
    AIRPORTS_BY_ID,
    ATC_STORM_HAZARD_MAX_M,
    ATC_STORM_HAZARD_MIN_M,
    BUILDING_SPECS,
    CITY_CAR_COUNT,
    CITY_OBJ_PATH,
    CITY_OBJ_ROT_Y,
    CITY_OBJ_SPAN,
    CLOUD_ALTITUDE,
    CONTINENT_FILTERS,
    EXPOSURE,
    F15_NOSE_FIX_YAW,
    F15_OBJ_PATH,
    F15_SPAN,
    F15_TEX_DIR,
    GROUND_Y,
    GameSettings,
    HEIGHT,
    KEYBIND_ITEMS,
    MAX_SPEED,
    MENU_SONG_BPM,
    MENU_SONG_PATH,
    MIN_SPEED,
    MOUNTAIN_HEIGHT,
    NOSE_FIX_YAW,
    OCEAN_SHIP_COUNT,
    STORY_ACTS,
    STORY_BOSS_MUSIC_PATH,
    STORY_BRIEFING_BG_MUSIC_PATH,
    STORY_CUTSCENE_PATH,
    STORY_ENDING_MUSIC_PATH,
    STORY_FUNERAL_CUTSCENE_PATH,
    STORY_FUNERAL_END_S,
    STORY_FUNERAL_START_S,
    STORY_MEDAL_MUSIC_PATH,
    STORY_SAVE_PATH,
    STORY_VOICES_DIR,
    format_key_name,
    PARIS_OBJ_PATH,
    PARIS_OBJ_SPAN,
    PLANE_CENTER_X_FIX,
    PLANE_OBJ_PATH,
    PLANE_SPAN,
    RADIO_STATIONS,
    SEA_COLOR_RGB,
    SEA_LEVEL_Y,
    SFX_PATHS,
    SHADOW_RES,
    STALL_SPEED,
    TAKEOFF_SPEED,
    TIME_PRESETS,
    WAR_HISTORICAL_EVENTS,
    WAVE_AMPLITUDE,
    WEATHER_PRESETS,
    WIDTH,
    WORLD_AIRPORTS,
    WORLD_GRID_RES,
    WORLD_MAP_BOUNDS,
    WORLD_SIZE,
    WORLD_TERRAIN_SCALE,
    latlon_to_xz,
    xz_to_latlon,
)
from math3d import (
    mat4_look_at,
    mat4_ortho,
    mat4_perspective,
    mat4_rot_x,
    mat4_rot_y,
    mat4_rot_z,
    mat4_scale,
    mat4_translate,
    plane_model,
    wrap_angle,
)
from missions import (
    MissionManager,
    detect_territory,
    evaluate_world_point,
    find_airport_at_runway,
    generate_minimap_rgb,
    get_biome_label,
    get_earth_atlas_u8,
    get_nearest_airports,
    get_terrain_height,
    is_in_runway_exclusion_zone,
    is_ocean_xz,
    is_water_or_nile,
)
from shaders import (
    FRAGMENT_SHADER,
    NEON_SPLASH_FRAGMENT_SHADER,
    NEON_SPLASH_VERTEX_SHADER,
    SHADOW_FRAGMENT_SHADER,
    SHADOW_VERTEX_SHADER,
    VERTEX_SHADER,
)
from traffic import (
    OceanShipsRenderer,
    RunwayEmergencyVehicles,
    StreamingForestRenderer,
    WarModeEngine,
    build_instanced_car_renderer,
    build_instanced_fill_renderer,
    build_instanced_night_lights_renderer,
    create_city_billboards,
    create_city_bridges,
    create_city_cars,
    create_city_urban_fill,
    render_city_billboards,
    render_city_bridges,
    render_instanced_cars,
    render_instanced_fill,
    render_instanced_night_lights,
    update_city_cars,
)

MAX_SHADER_AIRPORTS = 36


def upload_nearby_airport_uniforms(program: moderngl.Program, pos_x: float = 0.0, pos_z: float = 0.0):
    """Uploads the nearest 32 airports (from all 195 countries) to GLSL so every runway stays flat & solid."""
    nearby = get_nearest_airports(pos_x, pos_z, limit=32)
    n = min(len(nearby), MAX_SHADER_AIRPORTS)
    ap_arr = np.zeros((MAX_SHADER_AIRPORTS, 2), dtype=np.float32)
    city_arr = np.zeros((MAX_SHADER_AIRPORTS, 2), dtype=np.float32)
    rwy_arr = np.full((MAX_SHADER_AIRPORTS,), 600.0, dtype=np.float32)

    for i in range(n):
        ap = nearby[i]
        ap_arr[i, 0], ap_arr[i, 1] = ap["pos"]
        city_arr[i, 0], city_arr[i, 1] = ap["city_pos"]
        rwy_arr[i] = float(ap.get("rwy_half_len", 600.0))

    program["u_num_airports"].value = n
    program["u_airport_xz"].write(ap_arr.tobytes())
    program["u_city_xz"].write(city_arr.tobytes())
    program["u_airport_rwy_len"].write(rwy_arr.tobytes())


def get_time_of_day_label(time_of_day: float) -> str:
    h = time_of_day % 24.0
    if 5.0 <= h < 11.0:
        return "MORNING"
    if 11.0 <= h < 16.5:
        return "AFTERNOON"
    if 16.5 <= h < 19.5:
        return "SUNSET"
    return "NIGHT"


def compute_celestial_state(time_of_day: float):
    """Computes sun/moon direction, night/twilight factors, and balanced dynamic exposure."""
    h = time_of_day % 24.0
    phase = ((h - 6.0) / 24.0) * 2.0 * math.pi
    sun_y = math.sin(phase)
    sun_x = math.cos(phase) * 0.85
    sun_z = 0.42

    sun_dir = np.array([sun_x, sun_y, sun_z], dtype=np.float32)
    sun_norm = float(np.linalg.norm(sun_dir))
    if sun_norm > 1e-6:
        sun_dir /= sun_norm

    moon_dir = -sun_dir
    moon_dir[1] = abs(moon_dir[1]) + 0.14
    moon_norm = float(np.linalg.norm(moon_dir))
    if moon_norm > 1e-6:
        moon_dir /= moon_norm

    night_factor = max(0.0, min(1.0, (-sun_y - 0.02) / 0.24))
    # Keep morning twilight soft so dawn/morning never double-stacks glare with daylight
    is_morning = 5.0 <= h <= 11.5
    twi_scale = 0.62 if is_morning else 1.0
    twilight_factor = max(0.0, 1.0 - abs(sun_y) / 0.24) * twi_scale
    twilight_factor *= 1.0 - night_factor * 0.55

    # Natural balanced exposure across the 24-hour cycle (prevents over-bright morning!)
    morning_dip = math.exp(-(((h - 8.0) / 2.6) ** 2)) * 0.08
    dyn_exposure = EXPOSURE - morning_dip + night_factor * 0.10 + twilight_factor * 0.03
    dyn_exposure = max(0.76, min(1.02, dyn_exposure))

    return sun_dir, moon_dir, float(night_factor), float(twilight_factor), float(dyn_exposure)


def build_paris_models() -> list[tuple[np.ndarray, str]]:
    paris = AIRPORTS_BY_ID["paris"]
    dcx, dcz = paris["city_pos"]
    paris_half = 420.0
    for ox, oz in ((140.0, 0.0), (420.0, 0.0), (0.0, 420.0), (-420.0, 0.0), (420.0, 420.0)):
        tx, tz = dcx + ox, dcz + oz
        if (
            not is_in_runway_exclusion_zone(tx, tz, half_w=paris_half, half_d=paris_half)
            and not is_water_or_nile(tx, tz, water_thresh=0.25, nile_pad=165.0, pad_r=paris_half * 0.5)
        ):
            return [(mat4_translate(tx, 0.0, tz) @ mat4_scale(1.05, 1.05, 1.05), "Paris Building")]
    return []


def build_world_city_models() -> list[tuple[np.ndarray, str]]:
    """
    Places 1 clean city_new.obj tile per non-Paris hub strictly on dry land AND strictly outside
    EVERY airport's runway + approach + apron exclusion zone across all 195 airfields!
    """
    models = []
    city_scale = 0.84
    city_half = float(CITY_OBJ_SPAN) * city_scale * 0.52  # Full conservative half-extent of city_new.obj (~505m)
    # Candidate inland offsets around each city anchor so coastal & closely-packed hubs clear ALL runways & water
    offset_candidates = (
        (90.0, 0.0),
        (260.0, 0.0),
        (0.0, 260.0),
        (0.0, -260.0),
        (420.0, 240.0),
        (420.0, -240.0),
        (-420.0, 240.0),
        (-420.0, -240.0),
        (680.0, 0.0),
        (-680.0, 0.0),
        (0.0, 680.0),
        (0.0, -680.0),
        (760.0, 520.0),
        (760.0, -520.0),
        (-760.0, 520.0),
        (-760.0, -520.0),
        (1050.0, 0.0),
        (-1050.0, 0.0),
    )
    for ap in WORLD_AIRPORTS:
        if ap["id"] in ("paris", "mcmurdo"):
            continue
        cx, cz = ap["city_pos"]
        chosen = None
        for ox, oz in offset_candidates:
            tx, tz = cx + ox, cz + oz
            # Check FULL city tile footprint against EVERY ONE of the 195 airfields' runways & approaches!
            if is_in_runway_exclusion_zone(tx, tz, half_w=city_half, half_d=city_half, side_margin=160.0, approach_margin=380.0):
                continue
            if is_water_or_nile(tx, tz, water_thresh=0.22, nile_pad=185.0, pad_r=city_half * 0.92):
                continue
            chosen = (tx, tz)
            break
        if chosen is None:
            continue
        tx, tz = chosen
        m = mat4_translate(tx, 0.0, tz) @ mat4_rot_y(CITY_OBJ_ROT_Y) @ mat4_scale(city_scale, 0.90, city_scale)
        models.append((m, f"{ap['city']} Skyscraper"))
    return models


def build_all_airport_terminals(base_buildings: list[dict]) -> list[dict]:
    instances = []
    for ap in WORLD_AIRPORTS:
        ax, az = ap["pos"]
        for bldg in base_buildings:
            rel_x = float(bldg["rel_pos"][0])
            rel_z = float(bldg["rel_pos"][2])
            tx = ax + rel_x
            tz = az + rel_z
            hx = float(bldg["half_ext"][0])
            hz = float(bldg["half_ext"][1])
            # Strictly clear of own runway/approach AND clear of ALL other 194 airfields' runways/aprons!
            if is_in_runway_exclusion_zone(tx, tz, half_w=hx, half_d=hz, exclude_apron=True, ignore_airport_id=ap["id"]):
                continue
            if is_water_or_nile(tx, tz, water_thresh=0.35, nile_pad=110.0, pad_r=max(hx, hz, 45.0)):
                continue
            sc = float(bldg.get("scale", 1.0))
            m = mat4_translate(tx, 0.0, tz) @ mat4_rot_y(bldg["rot_y"]) @ mat4_scale(sc, sc, sc)
            instances.append({
                "parts": bldg["parts"],
                "model": m,
                "glass_boost": bldg["glass_boost"],
                "x": tx,
                "z": tz,
                "hx": hx,
                "hz": hz,
                "h": float(bldg["height"]),
                "label": f"{ap['code']} Terminal",
            })
    return instances


def build_regional_landmarks() -> list[dict]:
    """
    Builds recognizable 3D procedural OpenGL world landmarks across countries:
      - Egypt: Pyramids of Giza & Great Sphinx (Abu El-Hol)
      - France: Eiffel Tower
      - Maldives: Turquoise lagoon atolls & tropical resort islands / overwater bungalows
      - USA (New York): Statue of Liberty & Freedom Spire
      - UK (London): Big Ben (Elizabeth Tower) & Westminster
      - Italy (Rome): Colosseum & Leaning Tower
      - India: Taj Mahal silhouette
      - China: Great Wall ridge segments & watchtowers
      - Brazil: Christ the Redeemer & Sugarloaf peak
      - Australia (Sydney): Sydney Opera House & Harbour Bridge arch
      - Japan: Mount Fuji snow-capped volcanic cone & Tokyo Tower
      - Jordan: Petra (Al-Khazneh Treasury) rose-red canyon facade
      - Plus Moscow Kremlin/Spires, Riyadh Kingdom Tower & Dubai Burj Spire
    """
    landmarks = []

    def add_lm(x, y, z, sx, sy, sz, color, label, h_top=None, glass=0.0, metal=0.0, rx=0.0, ry=0.0, rz=0.0, base_y=0.0, allow_water=False):
        # Strictly reject ANY building/landmark overlapping ANY airport runway, approach, or Nile/water channel!
        hx_lm = max(sx, sz) * 0.5
        if is_in_runway_exclusion_zone(float(x), float(z), half_w=hx_lm, half_d=hx_lm, side_margin=140.0, approach_margin=360.0):
            return
        if not allow_water and is_water_or_nile(float(x), float(z), water_thresh=0.22, nile_pad=145.0, pad_r=max(hx_lm, 18.0)):
            return
        m = mat4_translate(x, base_y + y, z)
        if ry:
            m = m @ mat4_rot_y(ry)
        if rx:
            m = m @ mat4_rot_x(rx)
        if rz:
            m = m @ mat4_rot_z(rz)
        m = m @ mat4_scale(sx, sy, sz)
        landmarks.append({
            "x": float(x), "z": float(z),
            "hx": max(sx, sz) * 0.5, "hz": max(sx, sz) * 0.5,
            "h": float(base_y + (h_top if h_top is not None else (y + sy * 0.5))),
            "label": label, "model": m,
            "color": color, "glass": glass, "metal": metal,
        })

    # 1) EGYPT — Pyramids of Giza & Great Sphinx (Abu El-Hol) spaced cleanly southwest of Downtown Cairo
    for px, pz, base_w, h_tot in [
        (-2280.0, 1140.0, 235.0, 144.0),
        (-2580.0, 1420.0, 198.0, 122.0),
        (-2810.0, 1650.0, 134.0, 82.0),
    ]:
        by = max(0.0, get_terrain_height(px, pz))
        steps = 8
        for s in range(steps):
            frac = s / steps
            w = base_w * (1.0 - frac * 0.89)
            sh = h_tot / steps
            add_lm(px, (s + 0.5) * sh, pz, w, sh + 2.5, w, (0.85 - frac * 0.06, 0.72 - frac * 0.05, 0.48 - frac * 0.04), "Giza Pyramid", h_top=h_tot, base_y=by)

    # Great Sphinx of Giza (Abu El-Hol) guarding the Giza plateau east of the Great Pyramid
    spx, spz = -1990.0, 1140.0
    sby = max(0.0, get_terrain_height(spx, spz))
    sand_hi = (0.84, 0.70, 0.46)
    sand_mid = (0.78, 0.64, 0.42)
    sand_dark = (0.68, 0.54, 0.36)
    # Temple plinth & elongated recumbent lion torso
    add_lm(spx, 4.0, spz, 130.0, 8.0, 56.0, sand_dark, "Great Sphinx (Abu El-Hol)", h_top=52.0, base_y=sby)
    add_lm(spx - 6.0, 17.0, spz, 84.0, 22.0, 32.0, sand_mid, "Great Sphinx (Abu El-Hol)", h_top=52.0, base_y=sby)
    # Rear haunches & carved tail ridge
    add_lm(spx - 38.0, 20.0, spz, 34.0, 26.0, 38.0, sand_hi, "Great Sphinx (Abu El-Hol)", h_top=52.0, base_y=sby)
    # Two iconic outstretched front lion paws facing east (+X)
    for paw_z in (-12.5, 12.5):
        add_lm(spx + 48.0, 11.0, spz + paw_z, 44.0, 10.0, 11.0, sand_hi, "Great Sphinx (Abu El-Hol)", h_top=52.0, base_y=sby)
    # Broad chest & royal neck
    add_lm(spx + 26.0, 26.0, spz, 26.0, 28.0, 28.0, sand_hi, "Great Sphinx (Abu El-Hol)", h_top=52.0, base_y=sby)
    # Sculpted Royal Head + flared Nemes Pharaonic headdress wings + brow uraeus
    add_lm(spx + 30.0, 44.0, spz, 22.0, 20.0, 22.0, sand_hi, "Great Sphinx (Abu El-Hol)", h_top=58.0, base_y=sby)
    add_lm(spx + 24.0, 43.0, spz, 18.0, 24.0, 36.0, (0.80, 0.66, 0.42), "Great Sphinx (Abu El-Hol)", h_top=58.0, base_y=sby)
    add_lm(spx + 31.0, 55.0, spz, 16.0, 6.0, 24.0, (0.86, 0.72, 0.48), "Great Sphinx (Abu El-Hol)", h_top=58.0, base_y=sby)

    # 1B) EGYPT — Iconic Cairo Tower (Borg El-Qahira) & Expanded Downtown Cairo (West El Balad) With Street Grid!
    # Place Cairo Tower on dry Zamalek/Gezira west bank overlooking the meandering Nile (strictly clear of water!)
    ct_candidates = [(-940.0, 260.0), (-990.0, 290.0), (-1040.0, 240.0), (-410.0, 240.0)]
    ctx_t, ctz_t = ct_candidates[0]
    for cx_c, cz_c in ct_candidates:
        if not is_water_or_nile(cx_c, cz_c, water_thresh=0.25, nile_pad=160.0, pad_r=36.0):
            ctx_t, ctz_t = cx_c, cz_c
            break
    ct_by = max(0.0, get_terrain_height(ctx_t, ctz_t))
    tower_stone = (0.78, 0.73, 0.64)
    tower_rib = (0.88, 0.82, 0.72)
    # Granite stepped plaza base
    add_lm(ctx_t, 5.0, ctz_t, 56.0, 10.0, 56.0, (0.58, 0.54, 0.48), "Cairo Tower (Borg El-Qahira)", h_top=196.0, base_y=ct_by)
    add_lm(ctx_t, 14.0, ctz_t, 40.0, 10.0, 40.0, (0.68, 0.63, 0.56), "Cairo Tower (Borg El-Qahira)", h_top=196.0, base_y=ct_by)
    # Sculpted fluted lotus concrete-lattice shaft (2 rotated octagon cores + glowing lattice windows!)
    add_lm(ctx_t, 84.0, ctz_t, 20.0, 134.0, 20.0, tower_stone, "Cairo Tower (Borg El-Qahira)", h_top=196.0, glass=0.45, base_y=ct_by)
    add_lm(ctx_t, 84.0, ctz_t, 20.0, 134.0, 20.0, tower_rib, "Cairo Tower (Borg El-Qahira)", h_top=196.0, ry=math.pi * 0.25, glass=0.38, base_y=ct_by)
    # Iconic flared lotus-blossom revolving observation crown (glows vividly at dusk/night!)
    add_lm(ctx_t, 152.0, ctz_t, 28.0, 11.0, 28.0, tower_rib, "Cairo Tower (Borg El-Qahira)", h_top=196.0, glass=0.72, base_y=ct_by)
    add_lm(ctx_t, 152.0, ctz_t, 28.0, 11.0, 28.0, tower_rib, "Cairo Tower (Borg El-Qahira)", h_top=196.0, ry=math.pi * 0.25, glass=0.72, base_y=ct_by)
    add_lm(ctx_t, 162.0, ctz_t, 34.0, 10.0, 34.0, (0.90, 0.86, 0.78), "Cairo Tower (Borg El-Qahira)", h_top=196.0, glass=0.80, metal=0.25, base_y=ct_by)
    add_lm(ctx_t, 162.0, ctz_t, 34.0, 10.0, 34.0, (0.90, 0.86, 0.78), "Cairo Tower (Borg El-Qahira)", h_top=196.0, ry=math.pi * 0.25, glass=0.80, metal=0.25, base_y=ct_by)
    add_lm(ctx_t, 171.0, ctz_t, 24.0, 7.0, 24.0, (0.76, 0.72, 0.65), "Cairo Tower (Borg El-Qahira)", h_top=196.0, base_y=ct_by)
    # Tall broadcast spire rising above the lotus crown
    add_lm(ctx_t, 185.0, ctz_t, 3.2, 24.0, 3.2, (0.92, 0.30, 0.24), "Cairo Tower (Borg El-Qahira)", h_top=198.0, metal=0.80, base_y=ct_by)

    # Expanded Downtown Cairo (West El Balad & Zamalek) — Structured City Blocks + Visible Asphalt Street Corridors!
    dt_rng = np.random.default_rng(1956)
    west_el_balad_palette = [
        (0.76, 0.68, 0.56),  # Warm Cairo limestone
        (0.70, 0.62, 0.50),  # Classic sandstone
        (0.80, 0.74, 0.62),  # Cream Belle-Epoque facade
        (0.64, 0.58, 0.52),  # Downtown stone
        (0.56, 0.62, 0.68),  # Nile Corniche glass hotel tower
    ]
    # Structured blocks on East Bank (West El Balad / Tahrir) & West Bank (Zamalek / Dokki / Mohandessin)
    # Surface-matched asphalt avenues, sidewalks, dashed lanes & night streetlights are rendered in shaders.py!
    # Every building block is strictly verified dry land (water_mask <= 0.25 & clear of Nile & CAI runway!)
    dt_districts = [
        # (name, x_cols, z_rows) — East Bank set cleanly back east of the Nile River bend!
        ("East", [-370.0, -290.0], [-220.0, -110.0, 0.0, 110.0, 220.0, 330.0, 440.0, 550.0, 660.0]),
        ("West", [-1490.0, -1380.0, -1270.0, -1160.0, -1050.0, -940.0], [-180.0, -70.0, 40.0, 150.0, 260.0, 370.0, 480.0, 590.0, 700.0]),
    ]
    block_idx = 0
    for _side_n, x_cols, z_rows in dt_districts:
        # Structured West El Balad & Zamalek city blocks neatly framed by the shader street corridors!
        for bx_c in x_cols:
            for bz_c in z_rows:
                # Keep a grand plaza clearing right around Cairo Tower
                if math.hypot(bx_c - ctx_t, bz_c - ctz_t) < 72.0:
                    continue
                # Keep clear of CAI runway apron
                if abs(bx_c) < 260.0 and abs(bz_c) < 760.0:
                    continue
                if is_water_or_nile(bx_c, bz_c, water_thresh=0.25, nile_pad=160.0, pad_r=36.0):
                    continue
                # 1 or 2 complementary buildings inside each block (creating rich skyline variety & street canyons!)
                bby = max(0.0, get_terrain_height(bx_c, bz_c))
                is_corniche = (bx_c in (-430.0, -940.0)) and (block_idx % 2 == 0)
                if is_corniche:
                    bw_d = float(dt_rng.uniform(32.0, 46.0))
                    bd_d = float(dt_rng.uniform(32.0, 48.0))
                    bh_d = float(dt_rng.uniform(62.0, 108.0))
                    add_lm(
                        bx_c, bh_d * 0.5, bz_c, bw_d, bh_d, bd_d,
                        west_el_balad_palette[4], "Downtown Cairo (West El Balad)",
                        h_top=bh_d, glass=0.74, metal=0.28, base_y=bby,
                    )
                else:
                    for sub_i in range(2):
                        ox = (-17.0 if sub_i == 0 else 17.0) + float(dt_rng.uniform(-3.0, 3.0))
                        oz = (-15.0 if sub_i == 0 else 15.0) + float(dt_rng.uniform(-4.0, 4.0))
                        sx_b, sz_b = bx_c + ox, bz_c + oz
                        if is_water_or_nile(sx_b, sz_b, water_thresh=0.25, nile_pad=160.0, pad_r=18.0):
                            continue
                        bw_d = float(dt_rng.uniform(22.0, 32.0))
                        bd_d = float(dt_rng.uniform(24.0, 36.0))
                        bh_d = float(dt_rng.uniform(24.0, 56.0))
                        bcol_d = west_el_balad_palette[(block_idx + sub_i) % 4]
                        add_lm(
                            sx_b, bh_d * 0.5, sz_b, bw_d, bh_d, bd_d,
                            bcol_d, "Downtown Cairo (West El Balad)",
                            h_top=bh_d, glass=0.58, metal=0.0, base_y=bby,
                        )
                block_idx += 1

    # 2) FRANCE (Paris) — Eiffel Tower
    fx, fz = AIRPORTS_BY_ID["france"]["city_pos"]
    ex, ez = fx - 240.0, fz + 180.0
    fby = max(0.0, get_terrain_height(ex, ez))
    iron = (0.36, 0.30, 0.25)
    iron_hi = (0.48, 0.40, 0.32)
    for lx in (-1.0, 1.0):
        for lz in (-1.0, 1.0):
            add_lm(ex + lx * 34.0, 42.0, ez + lz * 34.0, 14.0, 88.0, 14.0, iron, "Eiffel Tower", h_top=320.0, metal=0.65, rx=lz * 0.24, rz=-lx * 0.24, base_y=fby)
            add_lm(ex + lx * 18.0, 118.0, ez + lz * 18.0, 10.0, 74.0, 10.0, iron, "Eiffel Tower", h_top=320.0, metal=0.65, rx=lz * 0.14, rz=-lx * 0.14, base_y=fby)
    add_lm(ex, 84.0, ez, 66.0, 10.0, 66.0, iron_hi, "Eiffel Tower", h_top=320.0, metal=0.7, base_y=fby)
    add_lm(ex, 152.0, ez, 40.0, 9.0, 40.0, iron_hi, "Eiffel Tower", h_top=320.0, metal=0.7, base_y=fby)
    add_lm(ex, 224.0, ez, 18.0, 136.0, 18.0, iron, "Eiffel Tower", h_top=320.0, metal=0.72, base_y=fby)
    add_lm(ex, 298.0, ez, 8.0, 44.0, 8.0, (0.88, 0.78, 0.46), "Eiffel Tower", h_top=320.0, metal=0.85, base_y=fby)

    # 3) MALDIVES (Male) — Turquoise Lagoons & Tropical Resort Islands with Overwater Bungalows
    if "maldives" in AIRPORTS_BY_ID:
        mlx, mlz = AIRPORTS_BY_ID["maldives"]["pos"]
        rx_m, rz_m = mlx + 780.0, mlz - 520.0
        # Turquoise coral lagoon disc & golden-white sandbar islet
        add_lm(rx_m, 0.4, rz_m, 420.0, 1.2, 420.0, (0.08, 0.78, 0.80), "Maldives Turquoise Lagoon", h_top=4.0, glass=0.25, base_y=SEA_LEVEL_Y, allow_water=True)
        add_lm(rx_m, 2.0, rz_m, 175.0, 3.8, 130.0, (0.94, 0.88, 0.72), "Maldives Resort Island", h_top=14.0, base_y=SEA_LEVEL_Y, allow_water=True)
        # Tropical palms & wooden pier extending into turquoise lagoon
        add_lm(rx_m + 135.0, 3.2, rz_m, 155.0, 1.4, 8.0, (0.56, 0.38, 0.22), "Maldives Overwater Walkway", h_top=6.0, base_y=SEA_LEVEL_Y, allow_water=True)
        for bi in range(6):
            bx_m = rx_m + 82.0 + bi * 24.0
            bz_m = rz_m + (22.0 if bi % 2 == 0 else -22.0)
            add_lm(bx_m, 4.8, bz_m, 14.0, 5.5, 14.0, (0.68, 0.50, 0.32), "Maldives Overwater Bungalow", h_top=12.0, base_y=SEA_LEVEL_Y, allow_water=True)
            add_lm(bx_m, 9.2, bz_m, 18.0, 4.2, 18.0, (0.78, 0.62, 0.34), "Maldives Overwater Bungalow", h_top=12.0, base_y=SEA_LEVEL_Y, allow_water=True)

    # 4) UNITED STATES (New York) — Statue of Liberty & Freedom Spire
    ux, uz = AIRPORTS_BY_ID["united_states"]["city_pos"]
    slx, slz = ux - 360.0, uz + 240.0
    uby = max(0.0, get_terrain_height(slx, slz))
    patina = (0.34, 0.68, 0.58)
    granite = (0.64, 0.60, 0.54)
    add_lm(slx, 12.0, slz, 68.0, 24.0, 68.0, granite, "Statue of Liberty", h_top=135.0, base_y=uby)
    add_lm(slx, 38.0, slz, 40.0, 32.0, 40.0, (0.72, 0.68, 0.62), "Statue of Liberty", h_top=135.0, base_y=uby)
    add_lm(slx, 78.0, slz, 22.0, 52.0, 20.0, patina, "Statue of Liberty", h_top=135.0, metal=0.45, base_y=uby)
    add_lm(slx, 110.0, slz, 14.0, 14.0, 14.0, patina, "Statue of Liberty", h_top=135.0, metal=0.45, base_y=uby)
    add_lm(slx + 12.0, 116.0, slz, 6.0, 28.0, 6.0, patina, "Statue of Liberty", h_top=138.0, metal=0.45, rz=-0.16, base_y=uby)
    add_lm(slx + 15.0, 134.0, slz, 9.0, 11.0, 9.0, (1.0, 0.84, 0.26), "Statue of Liberty Torch", h_top=140.0, metal=0.90, base_y=uby)

    # 5) UNITED KINGDOM (London) — Big Ben (Elizabeth Tower) & Westminster
    ukx, ukz = AIRPORTS_BY_ID["united_kingdom"]["city_pos"]
    bbx, bbz = ukx - 260.0, ukz - 140.0
    ukby = max(0.0, get_terrain_height(bbx, bbz))
    add_lm(bbx - 75.0, 24.0, bbz, 130.0, 48.0, 54.0, (0.74, 0.64, 0.46), "Palace of Westminster", h_top=48.0, base_y=ukby)
    add_lm(bbx, 56.0, bbz, 28.0, 112.0, 28.0, (0.78, 0.68, 0.48), "Big Ben (Elizabeth Tower)", h_top=168.0, base_y=ukby)
    add_lm(bbx, 118.0, bbz, 31.0, 22.0, 31.0, (0.94, 0.92, 0.82), "Big Ben Clock Face", h_top=168.0, glass=0.25, base_y=ukby)
    add_lm(bbx, 148.0, bbz, 20.0, 42.0, 20.0, (0.24, 0.28, 0.34), "Big Ben Spire", h_top=168.0, metal=0.75, base_y=ukby)

    # 6) ITALY (Rome) — Colosseum & Leaning Tower
    if "italy" in AIRPORTS_BY_ID:
        itx, itz = AIRPORTS_BY_ID["italy"]["city_pos"]
        cx_i, cz_i = itx - 260.0, itz + 120.0
        iby = max(0.0, get_terrain_height(cx_i, cz_i))
        trav = (0.82, 0.74, 0.58)
        for seg in range(14):
            a = (seg / 14.0) * 2.0 * math.pi
            rx_c = math.cos(a) * 68.0
            rz_c = math.sin(a) * 54.0
            h_seg = 46.0 if seg < 10 else 32.0
            add_lm(cx_i + rx_c, h_seg * 0.5, cz_i + rz_c, 26.0, h_seg, 16.0, trav, "Rome Colosseum", h_top=48.0, ry=-a, base_y=iby)
        # Leaning Tower landmark nearby
        ltx, ltz = cx_i + 150.0, cz_i - 90.0
        add_lm(ltx, 46.0, ltz, 22.0, 92.0, 22.0, (0.90, 0.88, 0.82), "Leaning Tower", h_top=92.0, rz=0.12, base_y=iby)

    # 7) INDIA (New Delhi / Agra) — Taj Mahal Silhouette
    if "india" in AIRPORTS_BY_ID:
        inx, inz = AIRPORTS_BY_ID["india"]["city_pos"]
        tmx, tmz = inx - 260.0, inz + 140.0
        inby = max(0.0, get_terrain_height(tmx, tmz))
        marble = (0.94, 0.92, 0.88)
        add_lm(tmx, 6.0, tmz, 146.0, 12.0, 146.0, marble, "Taj Mahal", h_top=115.0, base_y=inby)
        add_lm(tmx, 34.0, tmz, 76.0, 48.0, 76.0, marble, "Taj Mahal", h_top=115.0, base_y=inby)
        add_lm(tmx, 74.0, tmz, 46.0, 34.0, 46.0, (0.97, 0.96, 0.93), "Taj Mahal Dome", h_top=115.0, base_y=inby)
        add_lm(tmx, 98.0, tmz, 24.0, 22.0, 24.0, (0.96, 0.95, 0.90), "Taj Mahal Dome", h_top=115.0, base_y=inby)
        add_lm(tmx, 113.0, tmz, 5.0, 16.0, 5.0, (0.94, 0.80, 0.28), "Taj Mahal Finial", h_top=122.0, metal=0.90, base_y=inby)
        for mx_o in (-62.0, 62.0):
            for mz_o in (-62.0, 62.0):
                add_lm(tmx + mx_o, 44.0, tmz + mz_o, 11.0, 76.0, 11.0, marble, "Taj Mahal Minaret", h_top=84.0, base_y=inby)

    # 8) CHINA (Beijing) — Great Wall of China winding across ridges
    if "china" in AIRPORTS_BY_ID:
        chx, chz = AIRPORTS_BY_ID["china"]["city_pos"]
        gwx, gwz = chx - 420.0, chz - 280.0
        stone = (0.62, 0.58, 0.52)
        for wi in range(12):
            wx = gwx + wi * 68.0
            wz = gwz + math.sin(wi * 0.65) * 95.0
            wby = max(0.0, get_terrain_height(wx, wz))
            ang = math.atan2(math.cos(wi * 0.65) * 62.0, 68.0)
            add_lm(wx, 12.0, wz, 72.0, 24.0, 15.0, stone, "Great Wall of China", h_top=36.0, ry=-ang, base_y=wby)
            if wi % 3 == 0:
                add_lm(wx, 21.0, wz, 22.0, 40.0, 22.0, (0.54, 0.50, 0.46), "Great Wall Watchtower", h_top=42.0, base_y=wby)

    # 9) BRAZIL (Brasilia / Rio) — Christ the Redeemer atop Sugarloaf/Corcovado Peak
    if "brazil" in AIRPORTS_BY_ID:
        brx, brz = AIRPORTS_BY_ID["brazil"]["city_pos"]
        crx, crz = brx - 280.0, brz + 160.0
        bby = max(0.0, get_terrain_height(crx, crz))
        # Granite mountain peak (Corcovado / Sugarloaf)
        add_lm(crx, 45.0, crz, 145.0, 90.0, 145.0, (0.34, 0.36, 0.32), "Corcovado Peak", h_top=175.0, base_y=bby)
        add_lm(crx, 102.0, crz, 86.0, 42.0, 86.0, (0.38, 0.40, 0.36), "Corcovado Peak", h_top=175.0, base_y=bby)
        # Pedestal & Statue with wide outstretched arms
        add_lm(crx, 132.0, crz, 24.0, 22.0, 24.0, (0.76, 0.74, 0.70), "Christ the Redeemer", h_top=192.0, base_y=bby)
        add_lm(crx, 164.0, crz, 14.0, 48.0, 12.0, (0.92, 0.91, 0.88), "Christ the Redeemer", h_top=192.0, base_y=bby)
        add_lm(crx, 174.0, crz, 54.0, 9.0, 9.0, (0.92, 0.91, 0.88), "Christ the Redeemer", h_top=192.0, base_y=bby)

    # 10) AUSTRALIA (Sydney) — Sydney Opera House & Harbour Bridge Arch
    if "australia" in AIRPORTS_BY_ID:
        aux, auz = AIRPORTS_BY_ID["australia"]["city_pos"]
        ohx, ohz = aux - 260.0, auz + 180.0
        aby = max(0.0, get_terrain_height(ohx, ohz))
        shell_w = (0.95, 0.94, 0.90)
        add_lm(ohx, 8.0, ohz, 145.0, 16.0, 88.0, (0.68, 0.64, 0.58), "Sydney Opera House", h_top=72.0, base_y=aby)
        for ox_s, h_s, tilt in [(-42.0, 52.0, 0.28), (-16.0, 68.0, 0.24), (16.0, 58.0, -0.22), (44.0, 44.0, -0.28)]:
            add_lm(ohx + ox_s, 14.0 + h_s * 0.45, ohz, 26.0, h_s, 42.0, shell_w, "Sydney Opera House", h_top=74.0, glass=0.2, rz=tilt, base_y=aby)
        # Sydney Harbour Bridge steel arch span nearby
        hbx, hbz = ohx + 220.0, ohz - 60.0
        add_lm(hbx, 28.0, hbz, 240.0, 8.0, 26.0, (0.42, 0.46, 0.50), "Sydney Harbour Bridge", h_top=86.0, metal=0.80, base_y=aby)
        for bi in range(-3, 4):
            arch_y = 34.0 + (1.0 - (bi / 3.6) ** 2) * 52.0
            add_lm(hbx + bi * 32.0, arch_y, hbz, 34.0, 9.0, 22.0, (0.48, 0.52, 0.56), "Sydney Harbour Bridge", h_top=88.0, metal=0.82, base_y=aby)

    # 11) JAPAN (Tokyo) — Mount Fuji Snow-Capped Cone & Tokyo Tower
    if "japan" in AIRPORTS_BY_ID:
        jpx, jpz = AIRPORTS_BY_ID["japan"]["city_pos"]
        fjx, fjz = jpx - 560.0, jpz - 220.0
        jby = max(0.0, get_terrain_height(fjx, fjz))
        # Iconic Mount Fuji layered volcanic cone with snow-capped summit
        for s in range(9):
            frac = s / 9.0
            w = 340.0 * (1.0 - frac * 0.82)
            sh = 34.0
            col = (0.94, 0.96, 0.99) if s >= 6 else (0.28 + frac * 0.14, 0.30 + frac * 0.14, 0.36 + frac * 0.14)
            add_lm(fjx, (s + 0.5) * sh, fjz, w, sh + 1.5, w, col, "Mount Fuji", h_top=315.0, base_y=jby)
        # Tokyo Tower red-and-white lattice spire
        ttx, ttz = jpx - 200.0, jpz + 150.0
        tby = max(0.0, get_terrain_height(ttx, ttz))
        for ti, (tw, ty, th, tcol) in enumerate([
            (48.0, 42.0, 84.0, (0.86, 0.22, 0.16)),
            (32.0, 110.0, 56.0, (0.94, 0.94, 0.95)),
            (20.0, 166.0, 60.0, (0.86, 0.22, 0.16)),
            (10.0, 226.0, 62.0, (0.94, 0.94, 0.95)),
        ]):
            add_lm(ttx, ty, ttz, tw, th, tw, tcol, "Tokyo Tower", h_top=260.0, metal=0.65, base_y=tby)

    # 12) JORDAN (Amman / Petra) — Petra Canyon & Al-Khazneh Treasury
    if "jordan" in AIRPORTS_BY_ID:
        jox, joz = AIRPORTS_BY_ID["jordan"]["city_pos"]
        ptx, ptz = jox - 240.0, joz + 160.0
        joby = max(0.0, get_terrain_height(ptx, ptz))
        rose = (0.78, 0.44, 0.32)
        rose_hi = (0.86, 0.52, 0.38)
        # Flanking rose-red canyon cliffs
        add_lm(ptx - 58.0, 46.0, ptz, 54.0, 92.0, 68.0, (0.66, 0.34, 0.24), "Petra Siq Canyon", h_top=94.0, base_y=joby)
        add_lm(ptx + 58.0, 46.0, ptz, 54.0, 92.0, 68.0, (0.66, 0.34, 0.24), "Petra Siq Canyon", h_top=94.0, base_y=joby)
        # Carved Treasury facade + classical columns + upper tholos urn
        add_lm(ptx, 38.0, ptz - 12.0, 66.0, 76.0, 24.0, rose, "Petra Treasury", h_top=82.0, base_y=joby)
        for col_x in (-24.0, -8.0, 8.0, 24.0):
            add_lm(ptx + col_x, 22.0, ptz + 4.0, 6.0, 44.0, 6.0, rose_hi, "Petra Treasury", h_top=82.0, base_y=joby)
        add_lm(ptx, 48.0, ptz + 4.0, 64.0, 8.0, 12.0, rose_hi, "Petra Treasury", h_top=82.0, base_y=joby)
        add_lm(ptx, 66.0, ptz + 2.0, 18.0, 26.0, 18.0, (0.90, 0.58, 0.42), "Petra Treasury", h_top=82.0, base_y=joby)

    # 13) Moscow Kremlin & Frost Spires
    mx, mz = AIRPORTS_BY_ID["moscow"]["city_pos"]
    add_lm(mx - 260.0, 22.0, mz - 80.0, 220.0, 44.0, 160.0, (0.64, 0.20, 0.18), "Moscow Kremlin", h_top=44.0, glass=0.18)
    for ox, oz, h, dome_col in [
        (-340.0, -140.0, 118.0, (0.94, 0.78, 0.24)),
        (-180.0, -140.0, 134.0, (0.96, 0.80, 0.26)),
        (-260.0, -10.0, 158.0, (0.20, 0.58, 0.84)),
    ]:
        tx, tz = mx + ox, mz + oz
        add_lm(tx, h * 0.5, tz, 32.0, h, 32.0, (0.78, 0.82, 0.88), "Moscow Spire", h_top=h + 28.0, glass=0.12)
        add_lm(tx, h + 14.0, tz, 24.0, 28.0, 24.0, dome_col, "Moscow Dome", h_top=h + 28.0, metal=0.85)

    # 14) Riyadh Kingdom Tower
    rx, rz = AIRPORTS_BY_ID["riyadh"]["city_pos"]
    kx, kz = rx - 240.0, rz + 40.0
    add_lm(kx, 110.0, kz, 64.0, 220.0, 32.0, (0.68, 0.78, 0.88), "Riyadh Kingdom Tower", h_top=295.0, glass=0.45, metal=0.65)
    for side in (-20.0, 20.0):
        add_lm(kx + side, 255.0, kz, 18.0, 78.0, 28.0, (0.76, 0.86, 0.96), "Riyadh Kingdom Tower", h_top=295.0, glass=0.35, metal=0.75)
    add_lm(kx, 288.0, kz, 58.0, 9.0, 20.0, (0.94, 0.84, 0.58), "Riyadh Kingdom Tower", h_top=295.0, metal=0.90)

    # 15) Dubai Burj Spire
    dx, dz = AIRPORTS_BY_ID["dubai"]["city_pos"]
    bx, bz = dx - 220.0, dz
    for tier_y, tier_h, tier_w in [(80.0, 160.0, 56.0), (220.0, 140.0, 38.0), (335.0, 110.0, 22.0), (425.0, 90.0, 10.0)]:
        add_lm(bx, tier_y, bz, tier_w, tier_h, tier_w, (0.76, 0.84, 0.92), "Dubai Spire", h_top=470.0, glass=0.55, metal=0.85)

    return landmarks


class ObstacleSpatialGrid:
    """
    Fast O(1) spatial hash grid storing per-building 3D AABBs extracted from city .obj meshes
    (New York skyscrapers, Paris, Cairo, London, etc.), airport terminals, bridges, and landmarks.
    Allows flying cleanly between skyscrapers while colliding accurately with any building wall or roof.
    """

    def __init__(self, cell_size: float = 500.0):
        self.cell_size = float(cell_size)
        self.cells: dict[tuple[int, int], list[tuple[float, float, float, float, float, str]]] = {}
        self.total_count = 0

    def add_box(self, obs: tuple[float, float, float, float, float, str]):
        ox, oz, hx, hz, _, _ = obs
        c = self.cell_size
        x0 = int(math.floor((ox - hx) / c))
        x1 = int(math.floor((ox + hx) / c))
        z0 = int(math.floor((oz - hz) / c))
        z1 = int(math.floor((oz + hz) / c))
        for ix in range(x0, x1 + 1):
            for iz in range(z0, z1 + 1):
                self.cells.setdefault((ix, iz), []).append(obs)
        self.total_count += 1

    def add_many(self, boxes: list[tuple[float, float, float, float, float, str]]):
        for b in boxes:
            self.add_box(b)

    def check_collision(self, pos: np.ndarray, plane_radius: float = 6.5) -> tuple[bool, bool, str]:
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        c = self.cell_size
        ix = int(math.floor(px / c))
        iz = int(math.floor(pz / c))

        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                bucket = self.cells.get((ix + dx, iz + dz))
                if not bucket:
                    continue
                for ox, oz, hx, hz, top_y, label in bucket:
                    if abs(px - ox) > (hx + plane_radius):
                        continue
                    if abs(pz - oz) > (hz + plane_radius):
                        continue
                    if py <= (top_y + 2.8):
                        near_roof = py >= (top_y - 6.0)
                        outer_edge = (abs(px - ox) > hx - 2.0) or (abs(pz - oz) > hz - 2.0)
                        return True, (near_roof or outer_edge), label
        return False, False, ""


def build_collision_obstacles(
    terminal_instances: list[dict],
    regional_landmarks: list[dict],
    city_fill_buildings: list[dict],
    city_bridges: list[dict],
) -> ObstacleSpatialGrid:
    """
    Builds the base spatial hash grid with terminals, landmarks, fill, and bridges.
    Per-building OBJ skyscraper AABBs for the 195 cities are lazily registered on proximity
    so startup stays < 2.5 seconds while every city on Earth has exact building collisions.
    """
    grid = ObstacleSpatialGrid(cell_size=500.0)
    for t in terminal_instances:
        grid.add_box((t["x"], t["z"], t["hx"], t["hz"], t["h"], t["label"]))
    seen_lm = set()
    for lm in regional_landmarks:
        key = (round(lm["x"], 0), round(lm["z"], 0))
        if key in seen_lm:
            continue
        seen_lm.add(key)
        grid.add_box((lm["x"], lm["z"], lm["hx"], lm["hz"], lm["h"], lm["label"]))
    for b in city_fill_buildings:
        grid.add_box((float(b["x"]), float(b["z"]), float(b["w"]) * 0.5, float(b["d"]) * 0.5, float(b["h"]), "City Building"))
    for br in city_bridges:
        grid.add_box((float(br["cx"]), float(br["cz"]), float(br["length"]) * 0.5, float(br["width"]) * 0.5, float(br["cy"]) + 2.5, "City Bridge"))
    return grid


class WeatherEngine:
    """
    Manages the 5-state Dynamic Weather System:
      - Crosswind vector drift & air-pocket turbulence bumps
      - 3D falling rain streak particles around the aircraft
      - Periodic 3D jagged lightning bolts & sky/terrain flash illumination during Thunderstorm
    """

    MIN_LIGHTNING_INTERVAL = 11.0
    MAX_LIGHTNING_INTERVAL = 18.0

    def __init__(self, unit_box_vao):
        self.box_vao = unit_box_vao
        self.wind_angle = 0.85
        self.wind_vec_xz = np.zeros(2, dtype=np.float32)
        self.turb_roll = 0.0
        self.turb_pitch = 0.0
        self.turb_bump_y = 0.0
        self.lightning_flash = 0.0
        self.lightning_cooldown = 10.5
        self.bolt_segments: list[tuple[np.ndarray, float]] = []
        self.bolt_timer = 0.0
        self.bolt_max_timer = 0.45
        self.just_flashed = False
        self.was_direct_strike = False
        self.last_bolt_dist = 600.0
        self.rain_drops: list[list[float]] = [
            [random.uniform(-55.0, 55.0), random.uniform(-12.0, 32.0), random.uniform(-55.0, 55.0)]
            for _ in range(110)
        ]

    def update(self, dt: float, sim_time: float, weather: dict, pos: np.ndarray, on_ground: bool, yaw: float = 0.0):
        self.just_flashed = False
        self.was_direct_strike = False
        w_str = float(weather["wind_strength"])
        turb = float(weather["turbulence"])

        # Smooth shifting crosswind
        self.wind_angle = 0.85 + 0.35 * math.sin(sim_time * 0.14)
        gust = 1.0 + 0.35 * math.sin(sim_time * 1.15) * math.cos(sim_time * 0.43)
        self.wind_vec_xz[0] = math.cos(self.wind_angle) * w_str * gust
        self.wind_vec_xz[1] = math.sin(self.wind_angle) * w_str * gust

        # Periodic air-pocket turbulence when airborne
        if turb > 0.01 and not on_ground:
            p1 = math.sin(sim_time * 3.7) * math.cos(sim_time * 1.9)
            p2 = math.sin(sim_time * 5.3 + 1.4) * math.cos(sim_time * 2.4)
            self.turb_roll = p1 * 0.24 * turb
            self.turb_pitch = p2 * 0.11 * turb
            self.turb_bump_y = (p1 + p2) * 5.5 * turb
        else:
            self.turb_roll = 0.0
            self.turb_pitch = 0.0
            self.turb_bump_y = 0.0

        # Falling 3D rain streaks wrapped around aircraft
        rain_int = float(weather["rain_intensity"])
        if rain_int > 0.01:
            fall_v = (48.0 + 22.0 * rain_int) * dt
            drift_x = float(self.wind_vec_xz[0]) * 0.55 * dt
            drift_z = float(self.wind_vec_xz[1]) * 0.55 * dt
            for drop in self.rain_drops:
                drop[0] += drift_x
                drop[1] -= fall_v
                drop[2] += drift_z
                if drop[1] < -14.0:
                    drop[0] = random.uniform(-55.0, 55.0)
                    drop[1] = random.uniform(22.0, 36.0)
                    drop[2] = random.uniform(-55.0, 55.0)

        # Thunderstorm lightning bolts + vivid electric cyan-blue sky/cloud flash
        if self.lightning_flash > 0.0:
            self.lightning_flash = max(0.0, self.lightning_flash - 2.35 * dt)
        if self.bolt_timer > 0.0:
            self.bolt_timer = max(0.0, self.bolt_timer - dt)
            if self.bolt_timer == 0.0:
                self.bolt_segments.clear()

        l_rate = float(weather["lightning_rate"])
        if l_rate > 0.01:
            self.lightning_cooldown -= dt
            if self.lightning_cooldown <= 0.0:
                self.lightning_cooldown = random.uniform(self.MIN_LIGHTNING_INTERVAL, self.MAX_LIGHTNING_INTERVAL)
                self._spawn_lightning_bolt(pos, direct_hit=False, yaw=yaw)
        else:
            self.bolt_segments.clear()
            self.lightning_flash = 0.0
            self.lightning_cooldown = max(self.lightning_cooldown, 9.5)

    def _add_bolt_chain(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, steps: int, width_top: float, width_bot: float, jitter_amp: float, glow_w: float):
        cur_x, cur_z = x0, z0
        for i in range(steps):
            t0 = i / steps
            t1 = (i + 1) / steps
            sy0 = y0 + (y1 - y0) * t0
            sy1 = y0 + (y1 - y0) * t1
            tx = x0 + (x1 - x0) * t1
            tz = z0 + (z1 - z0) * t1
            j = jitter_amp * (1.0 - t1 * 0.75)
            nx = tx + random.uniform(-j, j) if i < steps - 1 else x1
            nz = tz + random.uniform(-j, j) if i < steps - 1 else z1
            dx, dy, dz = nx - cur_x, sy1 - sy0, nz - cur_z
            seg_len = max(8.0, math.sqrt(dx * dx + dy * dy + dz * dz) + 5.0)
            mid_x, mid_y, mid_z = 0.5 * (cur_x + nx), 0.5 * (sy0 + sy1), 0.5 * (cur_z + nz)
            w = width_top + (width_bot - width_top) * t0
            # Orient cylinder/box segment gently along horizontal zig-zag
            tilt_yaw = math.atan2(dx, dz) if (abs(dx) + abs(dz)) > 0.1 else 0.0
            m = mat4_translate(mid_x, mid_y, mid_z) @ mat4_rot_y(tilt_yaw) @ mat4_scale(w, seg_len, w)
            self.bolt_segments.append((m, glow_w))
            cur_x, cur_z = nx, nz

    def _spawn_lightning_bolt(self, pos: np.ndarray, direct_hit: bool = False, yaw: float = 0.0):
        self.lightning_flash = 1.95 if direct_hit else 1.40
        self.bolt_max_timer = 0.56 if direct_hit else 0.46
        self.bolt_timer = self.bolt_max_timer
        self.bolt_segments.clear()
        self.just_flashed = True
        self.was_direct_strike = direct_hit

        if direct_hit:
            self.last_bolt_dist = 0.0
            bx = float(pos[0])
            bz = float(pos[2])
            top_y = max(CLOUD_ALTITUDE + 120.0, float(pos[1]) + 360.0)
            bot_y = float(pos[1])
            start_x = bx + random.uniform(-55.0, 55.0)
            start_z = bz + random.uniform(-55.0, 55.0)
            # Thick electric white-cyan main bolt slamming directly onto the aircraft + 2 fork branches
            self._add_bolt_chain(start_x, top_y, start_z, bx, bot_y, bz, 12, 7.5, 4.2, 34.0, 1.55)
            for _ in range(2):
                fy = top_y - (top_y - bot_y) * random.uniform(0.25, 0.55)
                fx = 0.5 * (start_x + bx) + random.uniform(-25.0, 25.0)
                fz = 0.5 * (start_z + bz) + random.uniform(-25.0, 25.0)
                self._add_bolt_chain(fx, fy, fz, fx + random.uniform(-110.0, 110.0), bot_y + 20.0, fz + random.uniform(-110.0, 110.0), 6, 3.6, 1.8, 24.0, 1.1)
            return

        # Spawn storm bolt strictly in the PILOT'S FORWARD VIEW (yaw ± 42°) so it is always dramatically visible!
        ang = yaw + random.uniform(-0.72, 0.72)
        dist = random.uniform(340.0, 960.0)
        self.last_bolt_dist = dist
        bx = float(pos[0]) + math.sin(ang) * dist
        bz = float(pos[2]) + math.cos(ang) * dist
        top_y = max(CLOUD_ALTITUDE + 90.0, float(pos[1]) + 280.0)
        bot_y = max(get_terrain_height(bx, bz), SEA_LEVEL_Y)

        # Main forked bolt + 2 jagged branches reaching down toward sea/horizon
        self._add_bolt_chain(bx + random.uniform(-40.0, 40.0), top_y, bz + random.uniform(-40.0, 40.0), bx, bot_y, bz, 12, 8.2, 4.6, 42.0, 1.35)
        for _ in range(2):
            fy = top_y - (top_y - bot_y) * random.uniform(0.22, 0.58)
            fx = bx + random.uniform(-35.0, 35.0)
            fz = bz + random.uniform(-35.0, 35.0)
            self._add_bolt_chain(fx, fy, fz, fx + random.uniform(-140.0, 140.0), bot_y + random.uniform(25.0, 110.0), fz + random.uniform(-140.0, 140.0), 6, 4.0, 2.0, 28.0, 0.95)

    def spawn_direct_strike(self, pos: np.ndarray, yaw: float = 0.0):
        """Triggers a direct 3D multi-branch jagged lightning bolt striking the aircraft."""
        self.lightning_cooldown = random.uniform(self.MIN_LIGHTNING_INTERVAL + 1.5, self.MAX_LIGHTNING_INTERVAL)
        self._spawn_lightning_bolt(pos, direct_hit=True, yaw=yaw)

    def render(self, program: moderngl.Program, cam_pos: np.ndarray, weather: dict):
        rain_int = float(weather["rain_intensity"])
        if rain_int <= 0.01 and not self.bolt_segments:
            return

        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 0.0
        program["u_cloud_mode"].value = 0.0
        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        program["u_glass_boost"].value = 0.0
        program["u_metallic_boost"].value = 0.0
        program["u_neon_mode"].value = 1.0
        program["u_alpha"].value = 1.0

        # 3D falling rain streaks around camera
        if rain_int > 0.01:
            count = int(len(self.rain_drops) * rain_int)
            program["u_color"].value = (0.68, 0.78, 0.92)
            cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
            for drop in self.rain_drops[:count]:
                m = mat4_translate(cx + drop[0], cy + drop[1], cz + drop[2]) @ mat4_scale(0.09, 2.8, 0.09)
                program["u_model"].write(m.T.tobytes())
                self.box_vao.render()

        # 3D multi-branch jagged electric cyan-white lightning bolt with realistic double-flicker
        if self.bolt_segments and self.bolt_timer > 0.0:
            prog_t = 1.0 - (self.bolt_timer / max(self.bolt_max_timer, 0.01))
            flicker = 1.0 if prog_t < 0.28 else (0.35 if prog_t < 0.42 else (1.05 if prog_t < 0.68 else max(0.0, (1.0 - prog_t) / 0.32)))
            for m, glow_w in self.bolt_segments:
                # Outer electric cyan-blue corona + dazzling white-blue core
                b = flicker * glow_w
                program["u_color"].value = (2.2 * b, 3.6 * b, 6.2 * b)
                program["u_model"].write(m.T.tobytes())
                self.box_vao.render()

        program["u_neon_mode"].value = 0.0


class EffectsManager:
    """3D OpenGL fireball/debris explosions, wing-damage smoke trails, and ocean water splashes."""

    def __init__(self, sphere_v, ring_v, box_v):
        self.sphere_vao = sphere_v
        self.ring_vao = ring_v
        self.box_vao = box_v
        self.particles: list[dict] = []
        self.rings: list[dict] = []
        self.flash_pos = np.zeros(3, dtype=np.float32)
        self.flash_intensity = 0.0
        self.shake_timer = 0.0
        self.shake_strength = 0.0

    def clear(self):
        self.particles.clear()
        self.rings.clear()
        self.flash_intensity = 0.0
        self.shake_timer = 0.0
        self.shake_strength = 0.0

    def trigger_shake(self, duration: float, strength: float):
        self.shake_timer = max(self.shake_timer, duration)
        self.shake_strength = max(self.shake_strength, strength)

    def spawn_explosion(self, pos: np.ndarray):
        p = np.array(pos, dtype=np.float32)
        self.flash_pos = p.copy()
        self.flash_intensity = 4.2
        self.trigger_shake(1.45, 2.8)

        for _ in range(36):
            ang = random.uniform(0.0, 2.0 * math.pi)
            elev = random.uniform(-0.2, 1.35)
            spd = random.uniform(8.0, 48.0)
            vx = math.cos(ang) * math.cos(elev) * spd
            vy = abs(math.sin(elev)) * spd + random.uniform(5.0, 20.0)
            vz = math.sin(ang) * math.cos(elev) * spd
            hot = random.random()
            col = (3.4, 2.4, 0.75) if hot > 0.55 else (3.0, 1.05, 0.18)
            self.particles.append({
                "kind": "fire",
                "pos": p + np.array([random.uniform(-3, 3), random.uniform(0, 4), random.uniform(-3, 3)], dtype=np.float32),
                "vel": np.array([vx, vy, vz], dtype=np.float32),
                "size": random.uniform(3.2, 8.5), "grow": random.uniform(8.0, 16.0),
                "life": random.uniform(0.65, 1.45), "max_life": 1.45,
                "color": col, "grav": -4.0, "neon": True,
            })

        for _ in range(30):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(4.0, 22.0)
            self.particles.append({
                "kind": "smoke",
                "pos": p + np.array([random.uniform(-5, 5), random.uniform(1, 7), random.uniform(-5, 5)], dtype=np.float32),
                "vel": np.array([math.cos(ang) * spd, random.uniform(12.0, 32.0), math.sin(ang) * spd], dtype=np.float32),
                "size": random.uniform(4.5, 9.5), "grow": random.uniform(10.0, 18.0),
                "life": random.uniform(1.8, 3.4), "max_life": 3.4,
                "color": (0.14, 0.13, 0.13), "grav": 2.5, "neon": False,
            })

        for _ in range(24):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(22.0, 68.0)
            self.particles.append({
                "kind": "debris",
                "pos": p.copy(),
                "vel": np.array([math.cos(ang) * spd, random.uniform(18.0, 52.0), math.sin(ang) * spd], dtype=np.float32),
                "size": random.uniform(1.1, 2.6), "grow": 0.0,
                "life": random.uniform(1.5, 2.8), "max_life": 2.8,
                "color": (2.2, 0.72, 0.20) if random.random() > 0.4 else (0.28, 0.28, 0.32),
                "grav": -28.0, "neon": random.random() > 0.4,
            })

    def emit_damage_smoke(self, pos: np.ndarray, yaw: float, roll: float, spin_dir: float, m_plane: np.ndarray | None = None):
        """
        Emits realistic localized burning jet-engine fire, glowing embers, and compact translucent
        dark-grey smoke trailing smoothly behind the struck underwing engine (never blocking camera!).
        """
        fwd_x, fwd_z = math.sin(yaw), math.cos(yaw)
        side_sign = 1.0 if spin_dir >= 0.0 else -1.0
        if m_plane is not None:
            wp_fire = (m_plane @ np.array([side_sign * 2.02, -1.58, -1.15, 1.0], dtype=np.float32))[0:3]
            wp_smoke = (m_plane @ np.array([side_sign * 2.15, -1.52, -2.55, 1.0], dtype=np.float32))[0:3]
        else:
            side = side_sign * 2.1
            wx = float(pos[0]) + math.cos(yaw) * side - fwd_x * 1.2
            wz = float(pos[2]) - math.sin(yaw) * side - fwd_z * 1.2
            wy = float(pos[1]) - 1.5 + math.sin(roll) * side * 0.35
            wp_fire = np.array([wx, wy, wz], dtype=np.float32)
            wp_smoke = wp_fire - np.array([fwd_x * 1.4, 0.0, fwd_z * 1.4], dtype=np.float32)

        # Bright localized jet-engine flame tongues right at the burning engine nozzle
        for _ in range(2):
            hot = random.random()
            fire_col = (4.0, 2.75, 0.72) if hot > 0.45 else (3.6, 1.15, 0.16)
            self.particles.append({
                "kind": "fire",
                "pos": wp_fire + np.array([random.uniform(-0.35, 0.35), random.uniform(-0.25, 0.25), random.uniform(-0.35, 0.35)], dtype=np.float32),
                "vel": np.array([random.uniform(-1.4, 1.4), random.uniform(0.6, 2.8), random.uniform(-1.4, 1.4)], dtype=np.float32),
                "size": random.uniform(0.55, 1.05), "grow": -0.35,
                "life": random.uniform(0.18, 0.32), "max_life": 0.32,
                "color": fire_col, "grav": 1.2, "neon": True, "alpha": 0.90,
            })

        # Compact translucent dark-grey smoke wisps trailing cleanly behind the flame (max ~1.35m!)
        self.particles.append({
            "kind": "smoke",
            "pos": wp_smoke + np.array([random.uniform(-0.35, 0.35), random.uniform(-0.2, 0.3), random.uniform(-0.35, 0.35)], dtype=np.float32),
            "vel": np.array([random.uniform(-1.2, 1.2), random.uniform(1.6, 3.8), random.uniform(-1.2, 1.2)], dtype=np.float32),
            "size": random.uniform(0.45, 0.78), "grow": 0.78,
            "life": random.uniform(0.55, 0.85), "max_life": 0.85,
            "color": (0.14, 0.15, 0.17), "grav": 1.0, "neon": False, "alpha": 0.42,
        })

        # Glowing ember sparks trailing behind the burning wing
        if random.random() < 0.82:
            self.particles.append({
                "kind": "debris",
                "pos": wp_fire + np.array([random.uniform(-0.4, 0.4), random.uniform(-0.3, 0.3), random.uniform(-0.4, 0.4)], dtype=np.float32),
                "vel": np.array([random.uniform(-3.5, 3.5), random.uniform(-1.5, 3.0), random.uniform(-3.5, 3.5)], dtype=np.float32),
                "size": random.uniform(0.16, 0.32), "grow": -0.15,
                "life": random.uniform(0.32, 0.58), "max_life": 0.58,
                "color": (4.0, 2.25, 0.45), "grav": -5.5, "neon": True, "alpha": 0.95,
            })

    def spawn_water_splash(self, pos: np.ndarray, intensity: float = 1.0):
        p = np.array([float(pos[0]), SEA_LEVEL_Y + 0.6, float(pos[2])], dtype=np.float32)
        if intensity >= 0.8:
            self.trigger_shake(0.65, 1.1)

        count = int(round(34 * intensity))
        for _ in range(max(6, count)):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(6.0, 34.0 * intensity)
            self.particles.append({
                "kind": "splash",
                "pos": p + np.array([random.uniform(-5, 5), 0.2, random.uniform(-5, 5)], dtype=np.float32),
                "vel": np.array([math.cos(ang) * spd, random.uniform(14.0, 36.0 * intensity), math.sin(ang) * spd], dtype=np.float32),
                "size": random.uniform(2.0, 4.8 * intensity), "grow": 3.5,
                "life": random.uniform(0.85, 1.65), "max_life": 1.65,
                "color": (0.88, 0.95, 1.00), "grav": -26.0, "neon": False,
            })

        for delay_scale in (0.9, 1.25, 1.65, 2.15, 2.75):
            self.rings.append({
                "pos": p.copy(), "radius": 6.5 * delay_scale,
                "expand": (28.0 + 18.0 * intensity) / delay_scale,
                "life": 3.0, "max_life": 3.0,
            })

    def emit_water_downwash_spray(self, pos: np.ndarray, alt_over_sea: float):
        """Emits rising white ocean spray beneath the aircraft during low-altitude water passes."""
        strength = max(0.0, min(1.0, (58.0 - alt_over_sea) / 52.0))
        if strength <= 0.05:
            return
        for _ in range(2):
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(5.0, 16.0 + (1.0 - strength) * 14.0)
            sp = np.array([
                float(pos[0]) + math.cos(ang) * rad,
                SEA_LEVEL_Y + 0.5,
                float(pos[2]) + math.sin(ang) * rad,
            ], dtype=np.float32)
            out_v = random.uniform(6.0, 18.0) * strength
            self.particles.append({
                "kind": "splash",
                "pos": sp,
                "vel": np.array([math.cos(ang) * out_v, random.uniform(5.0, 13.0) * strength, math.sin(ang) * out_v], dtype=np.float32),
                "size": random.uniform(1.4, 2.8) * (0.6 + 0.5 * strength),
                "grow": 2.4,
                "life": random.uniform(0.45, 0.85),
                "max_life": 0.85,
                "color": (0.90, 0.96, 1.00),
                "grav": -16.0,
                "neon": False,
            })

    def update(self, dt: float):
        if self.flash_intensity > 0.0:
            self.flash_intensity = max(0.0, self.flash_intensity - 3.6 * dt)
        if self.shake_timer > 0.0:
            self.shake_timer = max(0.0, self.shake_timer - dt)
            if self.shake_timer == 0.0:
                self.shake_strength = 0.0

        alive = []
        for pt in self.particles:
            pt["life"] -= dt
            if pt["life"] <= 0.0:
                continue
            pt["vel"][1] += pt["grav"] * dt
            pt["pos"] = pt["pos"] + pt["vel"] * dt
            pt["size"] = max(0.2, pt["size"] + pt["grow"] * dt)
            if pt["kind"] == "splash" and pt["pos"][1] < SEA_LEVEL_Y - 1.0:
                continue
            alive.append(pt)
        self.particles = alive[-180:]

        alive_r = []
        for rg in self.rings:
            rg["life"] -= dt
            if rg["life"] <= 0.0:
                continue
            rg["radius"] += rg["expand"] * dt
            alive_r.append(rg)
        self.rings = alive_r[-16:]

    def get_camera_shake_offset(self, sim_time: float) -> np.ndarray:
        if self.shake_timer <= 0.0 or self.shake_strength <= 0.0:
            return np.zeros(3, dtype=np.float32)
        amp = self.shake_strength * min(1.0, self.shake_timer)
        return np.array([
            math.sin(sim_time * 47.0) * amp,
            math.cos(sim_time * 53.0) * amp * 0.7,
            math.sin(sim_time * 39.0 + 1.3) * amp * 0.5,
        ], dtype=np.float32)

    def render(self, program: moderngl.Program, ctx: moderngl.Context | None = None):
        if not self.particles and not self.rings:
            return
        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 0.0
        program["u_cloud_mode"].value = 0.0
        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        program["u_glass_boost"].value = 0.0
        program["u_metallic_boost"].value = 0.0

        if ctx is not None:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ctx.depth_mask = False

        # Draw smoke first, then bright fire/embers on top so flames shine vividly through smoke!
        ordered = sorted(self.particles, key=lambda p: (1 if p["neon"] else 0))
        for pt in ordered:
            fade = max(0.0, pt["life"] / max(pt["max_life"], 0.01))
            base_a = float(pt.get("alpha", 0.55 if pt["kind"] == "smoke" else 0.92))
            program["u_alpha"].value = max(0.05, min(1.0, base_a * fade))
            program["u_neon_mode"].value = 1.0 if pt["neon"] else 0.0
            c = pt["color"]
            program["u_color"].value = (c[0] * (0.45 + 0.55 * fade), c[1] * (0.45 + 0.55 * fade), c[2] * (0.45 + 0.55 * fade)) if pt["neon"] else c
            s = pt["size"]
            m = mat4_translate(float(pt["pos"][0]), float(pt["pos"][1]), float(pt["pos"][2])) @ mat4_scale(s, s, s)
            program["u_model"].write(m.T.tobytes())
            if pt["kind"] == "debris":
                self.box_vao.render()
            else:
                self.sphere_vao.render()

        program["u_neon_mode"].value = 1.0
        for rg in self.rings:
            fade = max(0.0, rg["life"] / max(rg["max_life"], 0.01))
            r = rg["radius"]
            program["u_alpha"].value = max(0.05, min(1.0, fade * 0.78))
            program["u_color"].value = (0.85 * fade, 0.94 * fade, 1.02 * fade)
            m = mat4_translate(float(rg["pos"][0]), SEA_LEVEL_Y + 0.45, float(rg["pos"][2])) @ mat4_scale(r, 1.0, r)
            program["u_model"].write(m.T.tobytes())
            self.ring_vao.render()

        program["u_neon_mode"].value = 0.0
        program["u_alpha"].value = 1.0
        if ctx is not None:
            ctx.depth_mask = True
            ctx.disable(moderngl.BLEND)


def render_afterburner_glow(
    program: moderngl.Program,
    sphere_v,
    m_plane: np.ndarray,
    sim_time: float,
    is_f15: bool = False,
):
    """
    Renders glowing cyan-orange twin jet engine afterburner exhaust cones locked squarely
    onto the actual left & right engine nozzles (both Civil Airliner & F-15 Eagle!).
    """
    flicker = 0.88 + 0.22 * math.sin(sim_time * 42.0)
    program["u_sky_mode"].value = 0.0
    program["u_ground_mode"].value = 0.0
    program["u_cloud_mode"].value = 0.0
    program["u_use_tex"].value = 0.0
    program["u_use_rough_tex"].value = 0.0
    program["u_glass_boost"].value = 0.0
    program["u_metallic_boost"].value = 0.0
    program["u_neon_mode"].value = 1.0

    nozzles = ((-1.15, -0.10, -7.6), (1.15, -0.10, -7.6)) if is_f15 else ((-2.02, -1.58, -1.05), (2.02, -1.58, -1.05))
    outer_col = (3.4, 1.35, 0.26) if is_f15 else (0.32, 1.85, 3.45)
    core_col = (2.6, 3.0, 3.8) if is_f15 else (3.5, 2.35, 0.95)
    scale_mul = 0.82 if is_f15 else 1.0

    for ex_x, ex_y, ex_z in nozzles:
        m_outer = m_plane @ mat4_translate(ex_x, ex_y, ex_z - (1.1 + 0.65 * flicker) * scale_mul) @ mat4_scale(0.58 * scale_mul, 0.58 * scale_mul, 2.75 * flicker * scale_mul)
        program["u_color"].value = outer_col
        program["u_model"].write(m_outer.T.tobytes())
        sphere_v.render()

        m_core = m_plane @ mat4_translate(ex_x, ex_y, ex_z - 0.25 * flicker) @ mat4_scale(0.35 * scale_mul, 0.35 * scale_mul, 1.25 * flicker * scale_mul)
        program["u_color"].value = core_col
        program["u_model"].write(m_core.T.tobytes())
        sphere_v.render()

    program["u_neon_mode"].value = 0.0


def _billboard_model_matrix(world_pos: np.ndarray, cam_pos: np.ndarray, size: float) -> np.ndarray:
    """Builds a 4x4 camera-facing billboard matrix at world_pos with uniform scale `size`."""
    f = cam_pos - world_pos
    fn = float(np.linalg.norm(f))
    f = (f / fn) if fn > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(f[1])) < 0.96 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    r = np.cross(up_ref, f)
    rn = float(np.linalg.norm(r))
    r = (r / rn) if rn > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(f, r)
    m = np.eye(4, dtype=np.float32)
    m[0:3, 0] = r * size
    m[0:3, 1] = u * size
    m[0:3, 2] = f * size
    m[0:3, 3] = world_pos
    return m


def render_aircraft_night_lights(
    ctx: moderngl.Context,
    program: moderngl.Program,
    light_quad_vao: moderngl.VertexArray,
    m_plane_mesh: np.ndarray,
    cam_pos: np.ndarray,
    sim_time: float,
    night_factor: float,
    twilight_factor: float,
    is_f15: bool = False,
):
    """
    Renders photo-realistic aviation starburst lights anchored directly to the EXACT measured
    3D mesh vertices of BOTH PLANE.obj and F-15 Eagle using the EXACT SAME `m_plane_mesh`
    model matrix rendered for the aircraft (both live flight & every cutscene shot — zero drift!):
      - Port (Left) wingtip steady RED navigation light
      - Starboard (Right) wingtip steady GREEN navigation light
      - Top dorsal & bottom ventral rhythmic flashing RED anti-collision beacons
      - Wingtip & tail high-intensity double-flash WHITE strobes
      - Nose gear & wing-root warm-white landing / taxi headlights
    """
    vis = max(night_factor, twilight_factor * 0.85)
    if vis < 0.08:
        return

    b_cyc = (sim_time * 1.05) % 1.0
    beacon_on = 1.0 if b_cyc < 0.16 else (0.18 if b_cyc < 0.26 else 0.0)
    s_cyc = (sim_time * 1.28) % 1.0
    strobe_on = 1.0 if (s_cyc < 0.075 or (0.14 < s_cyc < 0.215)) else 0.0

    # EXACT measured local vertex positions inside `m_plane_mesh`!
    if is_f15:
        # F-15 mesh local space (before 180° Y nose-fix baked into m_plane_mesh):
        # -Z = nose (-9.75), +Z = tail (+9.75), -X = port/left wingtip (-6.74), +X = starboard/right (+6.74)
        lights = [
            ((-6.74,  0.59,  4.34), (2.7, 0.05, 0.04), 1.45, 1.0),       # Port (Left) vivid RED wingtip nav
            (( 6.74,  0.59,  4.34), (0.05, 2.7, 0.20), 1.45, 1.0),       # Starboard (Right) vivid GREEN wingtip nav
            (( 0.00,  1.78,  1.60), (2.9, 0.04, 0.03), 1.85, beacon_on), # Dorsal RED anti-collision beacon
            (( 0.00, -1.42,  1.10), (2.9, 0.04, 0.03), 1.70, beacon_on), # Ventral RED beacon
            ((-1.80,  4.05,  7.46), (2.6, 2.8, 3.1),   1.65, strobe_on), # Left tailfin tip WHITE strobe
            (( 1.80,  4.05,  7.46), (2.6, 2.8, 3.1),   1.65, strobe_on), # Right tailfin tip WHITE strobe
            ((-6.74,  0.59,  4.50), (2.6, 2.8, 3.1),   1.60, strobe_on), # Left wingtip WHITE strobe
            (( 6.74,  0.59,  4.50), (2.6, 2.8, 3.1),   1.60, strobe_on), # Right wingtip WHITE strobe
            (( 0.00, -1.95, -6.49), (2.5, 2.2, 1.6),   1.55, 1.0),       # Nose gear landing light
        ]
    else:
        # PLANE.obj mesh local space (m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0, 0)):
        # Fuselage centerline is at x = -2.63; port (+X) wingtip = (+3.74, 0.16, -2.20); starboard (-X) = (-9.00, 0.16, -2.20)
        cx = -PLANE_CENTER_X_FIX
        lights = [
            ((cx + 6.37,  0.16, -2.20), (2.7, 0.05, 0.04), 1.55, 1.0),       # Port (Left) vivid RED wingtip nav
            ((cx - 6.37,  0.16, -2.20), (0.05, 2.7, 0.22), 1.55, 1.0),       # Starboard (Right) vivid GREEN wingtip nav
            ((cx,        -0.28,  0.55), (3.0, 0.04, 0.03), 1.95, beacon_on), # Top dorsal fuselage spine RED beacon
            ((cx,        -1.88,  0.15), (3.0, 0.04, 0.03), 1.80, beacon_on), # Bottom belly RED anti-collision beacon
            ((cx + 6.37,  0.16, -2.32), (2.6, 2.8, 3.1),   1.75, strobe_on), # Left wingtip WHITE strobe
            ((cx - 6.37,  0.16, -2.32), (2.6, 2.8, 3.1),   1.75, strobe_on), # Right wingtip WHITE strobe
            ((cx,         2.22, -6.89), (2.5, 2.7, 3.0),   1.55, 0.65 + 0.35 * strobe_on), # Vertical tailfin tip WHITE strobe
            ((cx,        -1.90,  5.68), (2.5, 2.2, 1.6),   1.55, 1.0),       # Nose gear strut landing headlight
            ((cx + 1.65, -1.35,  1.55), (2.3, 2.1, 1.5),   1.35, 0.85),      # Left wing-root landing light
            ((cx - 1.65, -1.35,  1.55), (2.3, 2.1, 1.5),   1.35, 0.85),      # Right wing-root landing light
        ]

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
    ctx.depth_mask = False
    program["u_sky_mode"].value = 0.0
    program["u_ground_mode"].value = 0.0
    program["u_cloud_mode"].value = 0.0
    program["u_neon_mode"].value = 0.0
    program["u_light_beacon_mode"].value = 1.0
    program["u_use_tex"].value = 0.0
    program["u_use_rough_tex"].value = 0.0
    program["u_glass_boost"].value = 0.0
    program["u_metallic_boost"].value = 0.0

    for (lx, ly, lz), col, sz, strength in lights:
        eff = strength * vis
        if eff <= 0.02:
            continue
        wp = (m_plane_mesh @ np.array([lx, ly, lz, 1.0], dtype=np.float32))[0:3]
        mb = _billboard_model_matrix(wp, cam_pos, sz * (0.78 + 0.28 * eff))
        program["u_color"].value = col
        program["u_alpha"].value = float(min(1.0, eff))
        program["u_model"].write(mb.T.tobytes())
        light_quad_vao.render()

    program["u_light_beacon_mode"].value = 0.0
    program["u_alpha"].value = 1.0
    ctx.depth_mask = True
    ctx.disable(moderngl.BLEND)


def render_runway_lighting(
    ctx: moderngl.Context,
    program: moderngl.Program,
    light_vaos: dict,
    night_factor: float,
    twilight_factor: float,
    sim_time: float,
    fog_density: float = 0.0,
):
    """
    Renders ICAO dotted dusk/night/low-vis runway centerline, edge, touchdown zone, green threshold,
    extended ALSF-2 approach crossbars, red side-row/PAPI, and blue-green taxiway lights across
    ALL 195 airfields from -length/2 to +length/2 using additive optical starburst quads!
    """
    vis = max(night_factor, twilight_factor * 0.96, fog_density * 0.78)
    if vis < 0.05:
        return
    boost = 0.85 + twilight_factor * 1.45 + night_factor * 2.45 + fog_density * 0.90
    pulse = 0.90 + 0.10 * math.sin(sim_time * 4.5)

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
    ctx.depth_mask = False
    program["u_sky_mode"].value = 0.0
    program["u_ground_mode"].value = 0.0
    program["u_cloud_mode"].value = 0.0
    program["u_neon_mode"].value = 0.0
    program["u_light_beacon_mode"].value = 1.0
    if "u_runway_light_mode" in program:
        program["u_runway_light_mode"].value = 1.0
    program["u_use_tex"].value = 0.0
    program["u_use_rough_tex"].value = 0.0
    program["u_glass_boost"].value = 0.0
    program["u_metallic_boost"].value = 0.0
    program["u_alpha"].value = float(min(1.0, vis * 1.25))
    program["u_model"].write(mat4_translate(0.0, 0.0, 0.0).T.tobytes())

    layers = [
        ("centerline",     (1.95 * boost, 1.78 * boost, 1.28 * boost)),
        ("centerline_red", (2.60 * boost, 0.14 * boost, 0.08 * boost)),
        ("tdz",            (1.90 * boost, 1.68 * boost, 1.20 * boost)),
        ("edge",           (1.95 * boost, 1.74 * boost, 1.22 * boost)),
        ("edge_amber",     (2.35 * boost, 1.38 * boost, 0.24 * boost)),
        ("threshold",      (0.08 * boost, 2.55 * boost, 0.38 * boost)),
        ("approach_white", (2.05 * boost * pulse, 1.72 * boost * pulse, 1.10 * boost * pulse)),
        ("approach_red",   (2.65 * boost, 0.08 * boost, 0.05 * boost)),
        ("taxiway",        (0.06 * boost, 1.55 * boost, 2.15 * boost)),
    ]
    for key, col in layers:
        vao = light_vaos.get(key)
        if vao is not None:
            program["u_color"].value = col
            vao.render()

    program["u_light_beacon_mode"].value = 0.0
    if "u_runway_light_mode" in program:
        program["u_runway_light_mode"].value = 0.0
    program["u_alpha"].value = 1.0
    ctx.depth_mask = True
    ctx.disable(moderngl.BLEND)


def render_guide_arrows(
    program: moderngl.Program,
    arrow_arm_vao: moderngl.VertexArray,
    pos: np.ndarray,
    wp,
    sim_time: float,
):
    if wp is None:
        return
    if isinstance(wp, dict):
        wx = float(wp["x"])
        wy = float(wp.get("y", pos[1]))
        wz = float(wp.get("z", wp.get("y", 0.0)))
    elif isinstance(wp, (tuple, list, np.ndarray)):
        if len(wp) >= 3:
            wx, wy, wz = float(wp[0]), float(wp[1]), float(wp[2])
        elif len(wp) == 2:
            wx, wy, wz = float(wp[0]), float(pos[1]), float(wp[1])
        else:
            return
    else:
        return

    dx = wx - float(pos[0])
    dz = wz - float(pos[2])
    dist_xz = math.hypot(dx, dz)
    if dist_xz < 80.0:
        return

    dir_x = dx / dist_xz
    dir_z = dz / dist_xz
    heading = math.atan2(dir_x, dir_z)
    target_y = max(float(pos[1]), wy)

    program["u_ground_mode"].value = 0.0
    program["u_neon_mode"].value = 1.0
    program["u_use_tex"].value = 0.0
    program["u_use_rough_tex"].value = 0.0
    program["u_color"].value = (0.32, 2.65, 3.40)

    scroll = (sim_time * 78.0) % 190.0
    for i in range(6):
        d = 150.0 + i * 190.0 + scroll
        if d > min(dist_xz, 1300.0):
            continue
        ax = float(pos[0]) + dir_x * d
        az = float(pos[2]) + dir_z * d
        ay = float(pos[1]) + (target_y - float(pos[1])) * min(1.0, d / max(dist_xz, 1.0)) + 5.0

        for side in (-1.0, 1.0):
            chevron_rot = heading + side * 0.65
            arm_m = (
                mat4_translate(ax + math.sin(heading + side * 1.15) * 7.5, ay, az + math.cos(heading + side * 1.15) * 7.5)
                @ mat4_rot_y(chevron_rot)
            )
            program["u_model"].write(arm_m.T.tobytes())
            arrow_arm_vao.render()

    program["u_neon_mode"].value = 0.0


# ---------------------------------------------------------------------------
# True 3D Cockpit Camera + Mouse Freelook + Territory Border / ATC Banners
# ---------------------------------------------------------------------------

_CHIME_SOUND = None
_CHIME_INIT_TRIED = False


def play_border_chime():
    """Plays a gentle synthesized chime when crossing a country or ocean border (no external audio needed)."""
    global _CHIME_SOUND, _CHIME_INIT_TRIED
    if not _CHIME_INIT_TRIED:
        _CHIME_INIT_TRIED = True
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            sr = 22050
            dur = 0.28
            t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
            env = np.exp(-t * 11.0) * np.minimum(1.0, t * 45.0)
            wave = (0.55 * np.sin(2.0 * math.pi * 660.0 * t) + 0.45 * np.sin(2.0 * math.pi * 990.0 * t)) * env
            pcm = (wave * 6500.0).astype(np.int16)
            _CHIME_SOUND = pygame.mixer.Sound(buffer=pcm.tobytes())
        except Exception:
            _CHIME_SOUND = None
    if _CHIME_SOUND is not None:
        try:
            _CHIME_SOUND.play()
        except Exception:
            pass


def compute_cockpit_camera_3d(
    m_plane: np.ndarray,
    head_turn_yaw: float = 0.0,
    freelook_yaw: float = 0.0,
    freelook_pitch: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the 3D cockpit world transform and pilot eye camera with exact bank/turn sign
    and full mouse freelook (front windshield, left/right side windows, overhead panel, yokes):
      - Local aircraft axes: +Z forward, +Y up, +X left (port), -X right (starboard)
      - Turning/banking LEFT (+roll): rot_z(-roll) tilts local +Y toward +X (LEFT) -> horizon rolls CW (left wing down)
      - Looking LEFT (+freelook_yaw): looks out LEFT side window over the real 3D left wing & engine
      - Looking RIGHT (-freelook_yaw): looks out RIGHT side window over the real 3D right wing & engine
    """
    m_cockpit_world = m_plane @ mat4_translate(0.0, 1.35, 3.65)
    rot_m = m_cockpit_world[0:3, 0:3]
    cam_pos = m_cockpit_world[0:3, 3].astype(np.float32)

    ly = float(freelook_yaw) + (float(head_turn_yaw) if abs(freelook_yaw) < 0.08 else 0.0)
    lp = max(-0.85, min(0.95, float(freelook_pitch)))
    c_p, s_p = math.cos(lp), math.sin(lp)
    c_y, s_y = math.cos(ly), math.sin(ly)

    local_dir = np.array([s_y * c_p, s_p, c_y * c_p], dtype=np.float32)
    local_up = np.array([-s_y * s_p, c_p, -c_y * s_p], dtype=np.float32)

    world_dir = rot_m @ local_dir
    world_up = rot_m @ local_up
    cam_target = cam_pos + world_dir * 80.0
    return cam_pos, cam_target, world_up, m_cockpit_world


def draw_border_and_atc_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    banner_vao: moderngl.VertexArray,
    banner_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    border_text: str,
    border_is_ocean: bool,
    border_alpha: float,
    atc_banner_text: str,
    atc_is_hazard: bool,
    engine_failed: bool,
    freelook_active: bool,
    sim_time: float,
):
    """Renders non-overlapping top-center territory crossing banner & ATC Storm / Lightning Fall alerts."""
    if border_alpha <= 0.01 and not atc_banner_text and not engine_failed and not freelook_active:
        return

    bw, bh = 500, 128
    surf = pygame.Surface((bw, bh), pygame.SRCALPHA)

    y_cur = 4
    # 1) Territory / Ocean border crossing banner with smooth alpha fade
    if border_alpha > 0.01 and border_text:
        a = max(0, min(255, int(border_alpha * 255)))
        pill = pygame.Rect(34, y_cur, bw - 68, 38)
        bg_rgb = (10, 34, 62) if border_is_ocean else (14, 24, 42)
        bd_rgb = (90, 215, 255) if border_is_ocean else (255, 212, 95)
        pygame.draw.rect(surf, (*bg_rgb, int(a * 0.88)), pill, border_radius=10)
        pygame.draw.rect(surf, (*bd_rgb, a), pill, width=2, border_radius=10)
        lbl = font_lg.render(border_text[:30], True, (155, 238, 255) if border_is_ocean else (255, 234, 145))
        lbl.set_alpha(a)
        surf.blit(lbl, (pill.centerx - lbl.get_width() // 2, pill.centery - lbl.get_height() // 2))
        y_cur += 44

    # 2) Thunderstorm ATC Safe Clearance Altitude / Direct Lightning Fall Alert
    if engine_failed:
        blink = int(sim_time * 6.0) % 2 == 0
        e_rect = pygame.Rect(10, y_cur, bw - 20, 34)
        pygame.draw.rect(surf, (155, 18, 24, 236) if blink else (95, 14, 20, 224), e_rect, border_radius=9)
        pygame.draw.rect(surf, (255, 95, 95, 255), e_rect, width=2, border_radius=9)
        et = font_md.render("!! LIGHTNING HIT: ENGINE FIRE — FALLING !!", True, (255, 242, 160))
        surf.blit(et, (e_rect.centerx - et.get_width() // 2, e_rect.centery - et.get_height() // 2))
        y_cur += 38
    elif atc_banner_text:
        a_rect = pygame.Rect(10, y_cur, bw - 20, 30)
        if atc_is_hazard:
            blink = int(sim_time * 5.0) % 2 == 0
            pygame.draw.rect(surf, (125, 20, 24, 230) if blink else (78, 16, 20, 215), a_rect, border_radius=8)
            pygame.draw.rect(surf, (255, 88, 82, 245), a_rect, width=2, border_radius=8)
            tc = (255, 225, 140)
        else:
            pygame.draw.rect(surf, (12, 34, 30, 210), a_rect, border_radius=8)
            pygame.draw.rect(surf, (85, 230, 165, 220), a_rect, width=2, border_radius=8)
            tc = (135, 252, 190)
        at = font_sm.render(atc_banner_text[:64], True, tc)
        surf.blit(at, (a_rect.centerx - at.get_width() // 2, a_rect.centery - at.get_height() // 2))
        y_cur += 34

    # 3) Mouse Freelook indicator pill
    if freelook_active:
        f_rect = pygame.Rect(110, y_cur, bw - 220, 24)
        pygame.draw.rect(surf, (14, 24, 42, 210), f_rect, border_radius=8)
        pygame.draw.rect(surf, (110, 215, 255, 220), f_rect, width=1, border_radius=8)
        ft = font_sm.render("FREELOOK ACTIVE  [ALT / HOME]", True, (150, 232, 255))
        surf.blit(ft, (f_rect.centerx - ft.get_width() // 2, f_rect.centery - ft.get_height() // 2))

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    banner_tex.write(rgba)

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    banner_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    banner_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


# ---------------------------------------------------------------------------
# Full-Earth HUD Mini-Map, Weather Icons, Boost Button & Menus
# ---------------------------------------------------------------------------

def get_boost_button_rect() -> pygame.Rect:
    """Clickable on-screen [2X SPEED] button positioned cleanly beneath the top-right status panel."""
    return pygame.Rect(WIDTH - 356, 186, 336, 36)


def draw_weather_icon(surf: pygame.Surface, weather_id: str, cx: int, cy: int):
    """Draws a crisp vector weather icon on the HUD."""
    if weather_id == "clear":
        pygame.draw.circle(surf, (255, 222, 85), (cx, cy), 8)
        for i in range(8):
            a = i * math.pi * 0.25
            pygame.draw.line(surf, (255, 222, 85), (cx + int(math.cos(a) * 10), cy + int(math.sin(a) * 10)),
                             (cx + int(math.cos(a) * 14), cy + int(math.sin(a) * 14)), 2)
    elif weather_id == "windy":
        for dy in (-6, 0, 6):
            pygame.draw.line(surf, (145, 230, 255), (cx - 12, cy + dy), (cx + 10, cy + dy), 2)
            pygame.draw.circle(surf, (145, 230, 255), (cx + 11, cy + dy - 2), 3, 1)
    elif weather_id == "fog":
        for dy in (-7, -2, 3, 8):
            pygame.draw.line(surf, (195, 208, 222), (cx - 13, cy + dy), (cx + 13, cy + dy), 2)
    elif weather_id == "rainy":
        pygame.draw.circle(surf, (150, 170, 195), (cx - 5, cy - 4), 7)
        pygame.draw.circle(surf, (170, 190, 215), (cx + 4, cy - 5), 8)
        for dx in (-7, 0, 7):
            pygame.draw.line(surf, (95, 200, 255), (cx + dx, cy + 4), (cx + dx - 3, cy + 12), 2)
    else:  # thunderstorm
        pygame.draw.circle(surf, (95, 110, 138), (cx - 5, cy - 5), 7)
        pygame.draw.circle(surf, (115, 130, 160), (cx + 5, cy - 6), 8)
        pygame.draw.polygon(surf, (255, 230, 75), [(cx + 1, cy - 1), (cx - 5, cy + 7), (cx, cy + 7), (cx - 3, cy + 14), (cx + 6, cy + 4), (cx + 1, cy + 4)])


def build_minimap_basemap(width: int, height: int, font_xs: pygame.font.Font) -> pygame.Surface:
    rgb = generate_minimap_rgb(width, height)
    raw = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    surf.blit(raw, (0, 0))

    grid_col = (255, 255, 255, 24)
    for gx in range(1, 6):
        x = int(width * gx / 6)
        pygame.draw.line(surf, grid_col, (x, 0), (x, height), 1)
    for gy in range(1, 4):
        y = int(height * gy / 4)
        pygame.draw.line(surf, grid_col, (0, y), (width, y), 1)

    min_x, max_x, min_z, max_z = WORLD_MAP_BOUNDS

    def ll2p(lat: float, lon: float) -> tuple[int, int]:
        wx, wz = latlon_to_xz(lat, lon)
        u = (wx - min_x) / (max_x - min_x)
        v = (wz - min_z) / (max_z - min_z)
        return int(u * width), int(v * height)

    labels = [
        ("ATLANTIC", 22.0, -38.0, (130, 198, 250)),
        ("PACIFIC", 8.0, -145.0, (130, 198, 250)),
        ("INDIAN", -18.0, 76.0, (130, 198, 250)),
        ("N.AMERICA", 48.0, -100.0, (215, 248, 205)),
        ("S.AMERICA", -14.0, -58.0, (190, 246, 185)),
        ("EUROPE", 52.0, 14.0, (220, 250, 215)),
        ("AFRICA", 8.0, 20.0, (255, 232, 175)),
        ("ASIA", 48.0, 92.0, (240, 244, 215)),
        ("AUSTRALIA", -25.0, 134.0, (255, 222, 165)),
        ("ANTARCTICA", -78.0, 15.0, (235, 246, 255)),
    ]
    for txt, lat, lon, col in labels:
        px, py = ll2p(lat, lon)
        lbl = font_xs.render(txt, True, col)
        surf.blit(lbl, (px - lbl.get_width() // 2, py - lbl.get_height() // 2))

    return surf


def draw_minimap_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    mm_vao: moderngl.VertexArray,
    mm_tex: moderngl.Texture,
    basemap: pygame.Surface,
    font_sm: pygame.font.Font,
    font_xs: pygame.font.Font,
    mission: MissionManager,
    pos: np.ndarray,
    yaw: float,
    flight_trail: list[tuple[float, float]],
    local_zoom: bool,
):
    panel_w, panel_h = 334, 232
    map_x, map_y = 10, 26
    map_w, map_h = basemap.get_width(), basemap.get_height()

    surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(surf, (10, 14, 24, 220), surf.get_rect(), border_radius=12)
    pygame.draw.rect(surf, (75, 195, 255, 225), surf.get_rect(), width=2, border_radius=12)

    min_x, max_x, min_z, max_z = WORLD_MAP_BOUNDS
    if local_zoom:
        half_span_x = 18000.0
        half_span_z = half_span_x * (map_h / map_w)
        v_min_x, v_max_x = float(pos[0]) - half_span_x, float(pos[0]) + half_span_x
        v_min_z, v_max_z = float(pos[2]) - half_span_z, float(pos[2]) + half_span_z
    else:
        v_min_x, v_max_x, v_min_z, v_max_z = min_x, max_x, min_z, max_z

    def world_to_map(wx: float, wz: float) -> tuple[float, float]:
        u = (wx - v_min_x) / max(v_max_x - v_min_x, 1.0)
        v = (wz - v_min_z) / max(v_max_z - v_min_z, 1.0)
        return u * map_w, v * map_h

    map_layer = pygame.Surface((map_w, map_h), pygame.SRCALPHA)
    if not local_zoom:
        map_layer.blit(basemap, (0, 0))
    else:
        map_layer.fill((12, 34, 62, 255))
        bw_ratio = map_w / (max_x - min_x)
        bh_ratio = map_h / (max_z - min_z)
        src_x = (v_min_x - min_x) * bw_ratio
        src_y = (v_min_z - min_z) * bh_ratio
        src_w = (v_max_x - v_min_x) * bw_ratio
        src_h = (v_max_z - v_min_z) * bh_ratio
        scale_x = map_w / max(src_w, 1.0)
        scale_y = map_h / max(src_h, 1.0)
        scaled = pygame.transform.smoothscale(basemap, (max(1, int(round(map_w * scale_x))), max(1, int(round(map_h * scale_y)))))
        map_layer.blit(scaled, (-int(round(src_x * scale_x)), -int(round(src_y * scale_y))))

    leg = mission.current_leg
    route_pts = [world_to_map(leg["origin_x"], leg["origin_z"])]
    for wp in leg["waypoints"]:
        route_pts.append(world_to_map(wp["x"], wp["z"]))
    if len(route_pts) >= 2:
        pygame.draw.lines(map_layer, (255, 78, 210, 225), False, route_pts, 2)
    for wp in leg["waypoints"][:-1]:
        wx, wy = world_to_map(wp["x"], wp["z"])
        if 0 <= wx <= map_w and 0 <= wy <= map_h:
            pygame.draw.polygon(map_layer, (255, 220, 90), [(wx, wy - 3), (wx + 3, wy), (wx, wy + 3), (wx - 3, wy)])

    if len(flight_trail) >= 2:
        trail_pts = [world_to_map(tx, tz) for tx, tz in flight_trail]
        pygame.draw.lines(map_layer, (85, 245, 255, 200), False, trail_pts, 2)

    featured_codes = {"CAI", "CDG", "SVO", "RUH", "JFK", "LAX", "GRU", "JNB", "HND", "SIN", "SYD", "NZWD"}
    for ap in WORLD_AIRPORTS:
        ax, az = ap["pos"]
        px, py = world_to_map(ax, az)
        if -8 <= px <= map_w + 8 and -8 <= py <= map_h + 8:
            is_dest = ap["id"] == leg["to_id"]
            is_orig = ap["id"] == leg["from_id"]
            dot_col = (255, 80, 210) if is_dest else ((110, 245, 175) if is_orig else (235, 242, 255))
            pygame.draw.circle(map_layer, (20, 32, 54), (int(px), int(py)), 4 if is_dest else 3)
            pygame.draw.circle(map_layer, dot_col, (int(px), int(py)), 3 if is_dest else 2)
            if local_zoom or is_dest or is_orig or ap["code"] in featured_codes:
                code_lbl = font_xs.render(ap["code"], True, (255, 238, 125) if is_dest else (232, 242, 255))
                map_layer.blit(code_lbl, (int(px) + 4, int(py) - 6))

    ppx, ppy = world_to_map(float(pos[0]), float(pos[2]))
    ppx = max(6.0, min(map_w - 6.0, ppx))
    ppy = max(6.0, min(map_h - 6.0, ppy))
    fx, fy = math.sin(yaw), math.cos(yaw)
    rx, ry = -fy, fx
    nose = (ppx + fx * 8.5, ppy + fy * 8.5)
    wing_l = (ppx - fx * 5.5 + rx * 5.0, ppy - fy * 5.5 + ry * 5.0)
    tail = (ppx - fx * 2.5, ppy - fy * 2.5)
    wing_r = (ppx - fx * 5.5 - rx * 5.0, ppy - fy * 5.5 - ry * 5.0)
    pygame.draw.polygon(map_layer, (255, 255, 255), [nose, wing_l, tail, wing_r])
    pygame.draw.polygon(map_layer, (0, 235, 255), [nose, wing_l, tail, wing_r], 1)

    n_lbl = font_xs.render("N", True, (255, 230, 110))
    pygame.draw.circle(map_layer, (14, 20, 34, 205), (map_w - 14, 13), 9)
    map_layer.blit(n_lbl, (map_w - 14 - n_lbl.get_width() // 2, 13 - n_lbl.get_height() // 2))

    surf.blit(map_layer, (map_x, map_y))
    pygame.draw.rect(surf, (110, 175, 225, 180), pygame.Rect(map_x, map_y, map_w, map_h), width=1)

    lat, lon = xz_to_latlon(float(pos[0]), float(pos[2]))
    mode_tag = "RADAR [TAB]" if local_zoom else "EARTH MAP [TAB]"
    hdg = int(round(MissionManager.compass_heading_deg(yaw))) % 360
    hdr = font_sm.render(f"{mode_tag} · {lat:+.0f}°,{lon:+.0f}° · {hdg:03d}°", True, (145, 225, 255))
    surf.blit(hdr, (12, 6))

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    mm_tex.write(rgba)

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    mm_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    mm_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def get_filtered_airport_indices(continent_filter: str, search_query: str) -> list[int]:
    """Returns WORLD_AIRPORTS indices matching the selected continent filter and search string."""
    q = search_query.strip().lower()
    out = []
    for i, ap in enumerate(WORLD_AIRPORTS):
        if continent_filter != "ALL" and ap["continent"] != continent_filter:
            continue
        if q:
            hay = f"{ap['country']} {ap['city']} {ap['code']} {ap['airport']} {ap['continent']}".lower()
            if q not in hay:
                continue
        out.append(i)
    return out if out else list(range(len(WORLD_AIRPORTS)))


def get_skip_intro_rect() -> pygame.Rect:
    return pygame.Rect(WIDTH - 196, HEIGHT - 54, 172, 34)


def get_menu_layout() -> dict:
    panel_w = 980
    panel_h = 640
    px = (WIDTH - panel_w) // 2
    py = (HEIGHT - panel_h) // 2

    # Page 0 (ROOT): Sleek left-docked interactive AAA Main Menu (PLAY / SETTINGS / QUIT) over live 3D world!
    root_x = 76
    root_w = 408
    root_h = 76
    root_gap = 18
    root_y0 = 304
    root_play = pygame.Rect(root_x, root_y0, root_w, root_h)
    root_settings = pygame.Rect(root_x, root_y0 + (root_h + root_gap), root_w, root_h)
    root_quit = pygame.Rect(root_x, root_y0 + (root_h + root_gap) * 2, root_w, root_h)

    # Page 1 (PLAY_ROLES): Three bold interactive mode cards (COMMERCIAL PILOT | ARMY PILOT | STORY MODE)
    hero_w = 290
    hero_h = 356
    hero_gap = 20
    hero_x0 = px + (panel_w - (hero_w * 3 + hero_gap * 2)) // 2
    hero_y = py + 150

    # Page 2C (STORY): CONTINUE & NEW GAME primary campaign cards + 3-Act tracker
    story_w = 424
    story_h = 258
    story_gap = 28
    story_x0 = px + (panel_w - (story_w * 2 + story_gap)) // 2
    story_y = py + 248

    # Page 2A (COMMERCIAL): 3 civil mode cards + 195-country route/weather/camera selectors
    card_w = 292
    card_h = 114
    gap = 16
    cards_x0 = px + (panel_w - (card_w * 3 + gap * 2)) // 2
    cards_y = py + 92

    row_x = px + 36
    row_w = panel_w - 72
    filter_y = cards_y + card_h + 14
    pill_gap = 6
    num_pills = len(CONTINENT_FILTERS)
    pill_w = (row_w - 230 - pill_gap * num_pills) // num_pills
    cont_rects = {}
    for ci, cname in enumerate(CONTINENT_FILTERS):
        cont_rects[cname] = pygame.Rect(row_x + ci * (pill_w + pill_gap), filter_y, pill_w, 30)
    search_rect = pygame.Rect(row_x + row_w - 224, filter_y, 224, 30)

    row_h = 44
    dep_y = filter_y + 40
    dst_y = dep_y + row_h + 10
    env_y = dst_y + row_h + 10
    third_w = (row_w - 24) // 3

    # Page 2B (ARMY): F-15 Loadout & Historical War Theater Briefing
    war_row_y = py + 344
    war_cam_y = war_row_y + 62

    # Page 3 (SETTINGS): Audio Volume Sliders, Flight Defaults & 2-Column Rebindable Key Binds
    set_x = px + 40
    set_w = panel_w - 80
    sl_w = (set_w - 28) // 2
    sl_y = py + 104
    music_slider_track = pygame.Rect(set_x + 16, sl_y + 42, sl_w - 32, 14)
    sfx_slider_track = pygame.Rect(set_x + sl_w + 28 + 16, sl_y + 42, sl_w - 32, 14)
    toggle_y = sl_y + 84
    tog_w = (set_w - 32) // 3
    cam_default_btn = pygame.Rect(set_x, toggle_y, tog_w, 40)
    invert_pitch_btn = pygame.Rect(set_x + tog_w + 16, toggle_y, tog_w, 40)
    display_mode_btn = pygame.Rect(set_x + (tog_w + 16) * 2, toggle_y, set_w - (tog_w + 16) * 2, 40)

    kb_y0 = toggle_y + 74
    kb_col_w = (set_w - 24) // 2
    kb_row_h = 34
    kb_gap_y = 6
    keybind_rects = {}
    for idx_k, (act_k, _lbl_k) in enumerate(KEYBIND_ITEMS):
        col_i = idx_k // 7
        row_i = idx_k % 7
        kx = set_x + col_i * (kb_col_w + 24)
        ky = kb_y0 + row_i * (kb_row_h + kb_gap_y)
        keybind_rects[act_k] = pygame.Rect(kx, ky, kb_col_w, kb_row_h)

    reset_defaults_btn = pygame.Rect(WIDTH // 2 - 140, py + panel_h - 56, 280, 40)

    return {
        "panel": pygame.Rect(px, py, panel_w, panel_h),
        "back_btn": pygame.Rect(px + 24, py + 20, 118, 36),
        "root_play": root_play,
        "root_settings": root_settings,
        "root_quit": root_quit,
        "home_commercial": pygame.Rect(hero_x0, hero_y, hero_w, hero_h),
        "home_army": pygame.Rect(hero_x0 + hero_w + hero_gap, hero_y, hero_w, hero_h),
        "home_story": pygame.Rect(hero_x0 + (hero_w + hero_gap) * 2, hero_y, hero_w, hero_h),
        "story_continue": pygame.Rect(story_x0, story_y, story_w, story_h),
        "story_new_game": pygame.Rect(story_x0 + story_w + story_gap, story_y, story_w, story_h),
        "free": pygame.Rect(cards_x0, cards_y, card_w, card_h),
        "medical": pygame.Rect(cards_x0 + card_w + gap, cards_y, card_w, card_h),
        "vip": pygame.Rect(cards_x0 + (card_w + gap) * 2, cards_y, card_w, card_h),
        "continents": cont_rects,
        "search_box": search_rect,
        "dep_row": pygame.Rect(row_x, dep_y, row_w, row_h),
        "dep_prev": pygame.Rect(row_x + row_w - 468, dep_y + 6, 36, 32),
        "dep_next": pygame.Rect(row_x + row_w - 44, dep_y + 6, 36, 32),
        "dst_row": pygame.Rect(row_x, dst_y, row_w, row_h),
        "dst_prev": pygame.Rect(row_x + row_w - 468, dst_y + 6, 36, 32),
        "dst_next": pygame.Rect(row_x + row_w - 44, dst_y + 6, 36, 32),
        "time_box": pygame.Rect(row_x, env_y, third_w, row_h),
        "weather_box": pygame.Rect(row_x + third_w + 12, env_y, third_w, row_h),
        "cam_box": pygame.Rect(row_x + (third_w + 12) * 2, env_y, third_w, row_h),
        "start": pygame.Rect(WIDTH // 2 - 210, py + panel_h - 68, 420, 50),
        "war_row": pygame.Rect(row_x, war_row_y, row_w, 50),
        "war_prev": pygame.Rect(row_x + row_w - 500, war_row_y + 8, 38, 34),
        "war_next": pygame.Rect(row_x + row_w - 46, war_row_y + 8, 38, 34),
        "war_cam": pygame.Rect(row_x, war_cam_y, row_w, 48),
        "music_card": pygame.Rect(set_x, sl_y, sl_w, 72),
        "sfx_card": pygame.Rect(set_x + sl_w + 28, sl_y, sl_w, 72),
        "music_slider": music_slider_track,
        "sfx_slider": sfx_slider_track,
        "cam_default_btn": cam_default_btn,
        "invert_pitch_btn": invert_pitch_btn,
        "display_mode_btn": display_mode_btn,
        "keybind_rects": keybind_rects,
        "reset_defaults_btn": reset_defaults_btn,
    }


def get_gameover_retry_rect() -> pygame.Rect:
    return pygame.Rect(WIDTH // 2 - 252, HEIGHT // 2 + 106, 274, 50)


def get_gameover_menu_rect() -> pygame.Rect:
    return pygame.Rect(WIDTH // 2 + 34, HEIGHT // 2 + 106, 218, 50)


def blit_fullscreen_rgba(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    surf: pygame.Surface,
):
    rgba = pygame.image.tobytes(surf, "RGBA", True)
    menu_tex.write(rgba)
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    menu_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    menu_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def _star_polygon(cx: float, cy: float, r_outer: float, r_inner: float) -> list[tuple[float, float]]:
    pts = []
    for i in range(10):
        ang = -math.pi * 0.5 + i * (math.pi / 5.0)
        r = r_outer if (i % 2 == 0) else r_inner
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    return pts


class MP4CutscenePlayer:
    """
    Pure-Python Windows Media Foundation (.mp4 -> RGB32 GPU texture + 16-bit PCM audio) cutscene player.
    Plays full-motion 1080p video directly inside our ModernGL fullscreen window with synchronized audio
    and zero third-party video libraries, falling back gracefully to an in-engine briefing card if
    Media Foundation is unavailable or the file is missing.
    """

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.prog = ctx.program(
            vertex_shader="""
            #version 330
            in vec2 in_pos;
            in vec2 in_uv;
            out vec2 v_uv;
            void main() {
                v_uv = in_uv;
                gl_Position = vec4(in_pos, 0.0, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec2 v_uv;
            uniform sampler2D u_tex;
            uniform float u_flip_y;
            out vec4 fragColor;
            void main() {
                vec2 uv = vec2(v_uv.x, (u_flip_y > 0.5) ? (1.0 - v_uv.y) : v_uv.y);
                vec4 bgra = texture(u_tex, uv);
                fragColor = vec4(bgra.b, bgra.g, bgra.r, 1.0);
            }
            """,
        )
        quad = np.array(
            [-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        self.video_tex: moderngl.Texture | None = None
        self.vid_w: int = 0
        self.vid_h: int = 0
        self.flip_y: float = 1.0
        self.active: bool = False
        self.finished: bool = False
        self.fallback_mode: bool = False
        self.elapsed: float = 0.0
        self.last_frame_ts: float = -1.0
        self.clip_start_s: float = 0.0
        self.clip_end_s: float | None = None
        self.fade_out_s: float = 0.0
        self.fallback_dur: float = 4.2

        # Media Foundation COM state
        self._mf_started = False
        self._reader = None
        self._read_sample_fn = None
        self._audio_channel = None
        self._audio_sound = None
        self._mfplat = None

    def _release_mf(self):
        if self._audio_channel is not None:
            try:
                self._audio_channel.stop()
            except Exception:
                pass
            self._audio_channel = None
        self._audio_sound = None
        if self._reader is not None:
            try:
                import ctypes
                from ctypes import wintypes
                vt = ctypes.cast(ctypes.cast(self._reader, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt[2])(self._reader)
            except Exception:
                pass
            self._reader = None
        self._read_sample_fn = None
        if self._mf_started and self._mfplat is not None:
            try:
                self._mfplat.MFShutdown()
            except Exception:
                pass
            self._mf_started = False

    def stop(self):
        self._release_mf()
        self.active = False
        self.finished = False
        self.fallback_mode = False
        self.elapsed = 0.0
        self.last_frame_ts = -1.0

    def _extract_pcm_audio(self, path: str, volume: float = 0.78):
        """Extracts 16-bit stereo PCM audio track via Media Foundation into a Pygame Sound for crisp sync."""
        if not pygame.mixer.get_init():
            return
        try:
            import ctypes
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]
                @classmethod
                def from_str(cls, s):
                    s = s.strip("{}").replace("-", "")
                    return cls(int(s[0:8], 16), int(s[8:12], 16), int(s[12:16], 16), (ctypes.c_ubyte * 8)(*[int(s[16 + 2 * i:18 + 2 * i], 16) for i in range(8)]))

            mfplat = ctypes.WinDLL("mfplat")
            mfreadwrite = ctypes.WinDLL("mfreadwrite")
            areader = ctypes.c_void_p()
            hr = mfreadwrite.MFCreateSourceReaderFromURL(ctypes.c_wchar_p(path), None, ctypes.byref(areader))
            if hr != 0 or not areader:
                return
            vt_r = ctypes.cast(ctypes.cast(areader, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            SetMT = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p)(vt_r[7])
            ReadS = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_void_p))(vt_r[9])
            RelR = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_r[2])

            amt = ctypes.c_void_p()
            mfplat.MFCreateMediaType(ctypes.byref(amt))
            vt_m = ctypes.cast(ctypes.cast(amt, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            SetGUID = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID))(vt_m[24])
            SetU32 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), wintypes.UINT)(vt_m[21])
            SetGUID(amt, ctypes.byref(_GUID.from_str("48EBA18E-F8C9-4687-BF11-0A74C9F96A8F")), ctypes.byref(_GUID.from_str("73647561-0000-0010-8000-00AA00389B71")))
            SetGUID(amt, ctypes.byref(_GUID.from_str("F7E34C9A-42E8-4714-B74B-CB29D72C35E5")), ctypes.byref(_GUID.from_str("00000001-0000-0010-8000-00AA00389B71")))
            SetU32(amt, ctypes.byref(_GUID.from_str("F2DEB57F-40FA-4764-AA33-ED4F2D1FF669")), 16)
            SetU32(amt, ctypes.byref(_GUID.from_str("37E48BF5-645E-4C5B-89DE-ADA9E29B696A")), 2)
            SetU32(amt, ctypes.byref(_GUID.from_str("5FAEEAE7-0290-4C31-9E8A-C534F68D9DBA")), 44100)
            hr_a = SetMT(areader, 0xFFFFFFFD, None, amt)
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_m[2])(amt)

            chunks = []
            if hr_a == 0:
                total_bytes = 0
                max_bytes = 44100 * 4 * 180  # Cap at 3 minutes safety
                while total_bytes < max_bytes:
                    sidx = wintypes.DWORD(); flags = wintypes.DWORD(); ts = ctypes.c_longlong(); sample = ctypes.c_void_p()
                    hr_s = ReadS(areader, 0xFFFFFFFD, 0, ctypes.byref(sidx), ctypes.byref(flags), ctypes.byref(ts), ctypes.byref(sample))
                    if hr_s != 0 or (flags.value & 2):  # MF_SOURCE_READERF_ENDOFSTREAM = 2
                        if sample:
                            vt_s = ctypes.cast(ctypes.cast(sample, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_s[2])(sample)
                        break
                    if sample:
                        vt_s = ctypes.cast(ctypes.cast(sample, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                        buf = ctypes.c_void_p()
                        hr_b = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vt_s[41])(sample, ctypes.byref(buf))
                        if hr_b == 0 and buf:
                            vt_b = ctypes.cast(ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                            ptr = ctypes.c_void_p(); maxl = wintypes.DWORD(); curl = wintypes.DWORD()
                            if ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD))(vt_b[3])(buf, ctypes.byref(ptr), ctypes.byref(maxl), ctypes.byref(curl)) == 0 and curl.value > 0:
                                chunks.append(ctypes.string_at(ptr.value, curl.value))
                                total_bytes += curl.value
                                ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vt_b[4])(buf)
                            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_b[2])(buf)
                        ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_s[2])(sample)
            RelR(areader)
            if chunks:
                pcm = b"".join(chunks)
                self._audio_sound = pygame.mixer.Sound(buffer=pcm)
                self._audio_sound.set_volume(max(0.0, min(1.0, float(volume))))
                self._audio_channel = self._audio_sound.play()
        except Exception:
            self._audio_channel = None
            self._audio_sound = None

    def start(
        self,
        path: str,
        volume: float = 0.78,
        start_s: float = 0.0,
        end_s: float | None = None,
        mute_video_audio: bool = False,
        fade_out_s: float = 0.0,
    ) -> bool:
        """Starts decoding and playing the MP4 cutscene (supports exact start_s..end_s trim & fade-out)."""
        self.stop()
        self.active = True
        self.finished = False
        self.elapsed = 0.0
        self.clip_start_s = max(0.0, float(start_s))
        self.clip_end_s = float(end_s) if end_s is not None else None
        self.fade_out_s = max(0.0, float(fade_out_s))
        self.last_frame_ts = self.clip_start_s - 0.05
        if os.name != "nt" or not path or not os.path.isfile(path):
            self.fallback_mode = True
            return False
        try:
            import ctypes
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]
                @classmethod
                def from_str(cls, s):
                    s = s.strip("{}").replace("-", "")
                    return cls(int(s[0:8], 16), int(s[8:12], 16), int(s[12:16], 16), (ctypes.c_ubyte * 8)(*[int(s[16 + 2 * i:18 + 2 * i], 16) for i in range(8)]))

            class _PROPVARIANT(ctypes.Structure):
                _fields_ = [("vt", wintypes.WORD), ("r1", wintypes.WORD), ("r2", wintypes.WORD), ("r3", wintypes.WORD), ("hVal", ctypes.c_int64), ("pad", ctypes.c_int64)]

            ole32 = ctypes.OleDLL("ole32")
            mfplat = ctypes.WinDLL("mfplat")
            mfreadwrite = ctypes.WinDLL("mfreadwrite")
            try:
                ole32.CoInitializeEx(None, 2)
            except Exception:
                pass
            if mfplat.MFStartup(0x00020070, 0) != 0:
                self.fallback_mode = True
                return False
            self._mfplat = mfplat
            self._mf_started = True

            attrs = ctypes.c_void_p()
            mfplat.MFCreateAttributes(ctypes.byref(attrs), 1)
            vt_a = ctypes.cast(ctypes.cast(attrs, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), wintypes.UINT)(vt_a[21])(
                attrs, ctypes.byref(_GUID.from_str("FB394F3D-CCF1-42EE-BBB3-F9B845D5681D")), 1
            )
            reader = ctypes.c_void_p()
            hr = mfreadwrite.MFCreateSourceReaderFromURL(ctypes.c_wchar_p(path), attrs, ctypes.byref(reader))
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_a[2])(attrs)
            if hr != 0 or not reader:
                self._release_mf()
                self.fallback_mode = True
                return False

            vt_r = ctypes.cast(ctypes.cast(reader, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            SetMT = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p)(vt_r[7])
            GetMT = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p))(vt_r[6])
            SetPos = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_PROPVARIANT))(vt_r[8])
            ReadS = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_void_p))(vt_r[9])

            vmt = ctypes.c_void_p()
            mfplat.MFCreateMediaType(ctypes.byref(vmt))
            vt_m = ctypes.cast(ctypes.cast(vmt, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            SetGUID = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID))(vt_m[24])
            SetGUID(vmt, ctypes.byref(_GUID.from_str("48EBA18E-F8C9-4687-BF11-0A74C9F96A8F")), ctypes.byref(_GUID.from_str("73646976-0000-0010-8000-00AA00389B71")))
            SetGUID(vmt, ctypes.byref(_GUID.from_str("F7E34C9A-42E8-4714-B74B-CB29D72C35E5")), ctypes.byref(_GUID.from_str("00000016-0000-0010-8000-00AA00389B71")))
            hr_mt = SetMT(reader, 0xFFFFFFFC, None, vmt)
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_m[2])(vmt)
            if hr_mt != 0:
                self._reader = reader
                self._release_mf()
                self.fallback_mode = True
                return False

            # Fast hardware keyframe seek if start_s > 0 (e.g. Funeral Scene.mp4 strictly from 01:24 = 84.0s!)
            if self.clip_start_s > 0.01:
                guid_null = _GUID(0, 0, 0, (ctypes.c_ubyte * 8)(0, 0, 0, 0, 0, 0, 0, 0))
                pv = _PROPVARIANT(20, 0, 0, 0, int(self.clip_start_s * 1e7), 0)
                SetPos(reader, ctypes.byref(guid_null), ctypes.byref(pv))

            cur_mt = ctypes.c_void_p()
            GetMT(reader, 0xFFFFFFFC, ctypes.byref(cur_mt))
            vt_cm = ctypes.cast(ctypes.cast(cur_mt, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            fs = ctypes.c_uint64()
            ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_uint64))(vt_cm[8])(
                cur_mt, ctypes.byref(_GUID.from_str("1652C33D-D6B2-4012-B834-72030849A37D")), ctypes.byref(fs)
            )
            stride = wintypes.UINT()
            hr_st = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(wintypes.UINT))(vt_cm[7])(
                cur_mt, ctypes.byref(_GUID.from_str("644B4E48-1E02-4516-B0EB-C01CA9D49AC6")), ctypes.byref(stride)
            )
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_cm[2])(cur_mt)

            w = int((fs.value >> 32) & 0xFFFFFFFF)
            h = int(fs.value & 0xFFFFFFFF)
            if w < 64 or h < 64:
                self._reader = reader
                self._release_mf()
                self.fallback_mode = True
                return False

            signed_stride = ctypes.c_int32(stride.value).value if hr_st == 0 else (w * 4)
            self.flip_y = 1.0 if signed_stride >= 0 else 0.0
            self.vid_w, self.vid_h = w, h
            if self.video_tex is None or self.video_tex.size != (w, h):
                if self.video_tex is not None:
                    self.video_tex.release()
                self.video_tex = self.ctx.texture((w, h), 4)
                self.video_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self.video_tex.repeat_x = False
                self.video_tex.repeat_y = False

            self._reader = reader
            self._read_sample_fn = ReadS
            self.fallback_mode = False
            if not mute_video_audio:
                self._extract_pcm_audio(path, volume=volume)
            return True
        except Exception:
            self._release_mf()
            self.fallback_mode = True
            return False

    def update_and_render(
        self,
        dt: float,
        hud_prog: moderngl.Program,
        menu_vao: moderngl.VertexArray,
        menu_tex: moderngl.Texture,
        font_title: pygame.font.Font,
        font_md: pygame.font.Font,
        font_sm: pygame.font.Font,
        mouse_pos: tuple[int, int],
    ) -> bool:
        """Advances playback, renders the video frame + SKIP button, and returns True while playing."""
        if not self.active or self.finished:
            return False
        self.elapsed += max(0.0, float(dt))
        target_ts = self.clip_start_s + self.elapsed
        if self.clip_end_s is not None and target_ts >= self.clip_end_s:
            self.finished = True

        if not self.finished and not self.fallback_mode and self._reader is not None and self._read_sample_fn is not None:
            try:
                import ctypes
                from ctypes import wintypes

                latest_bytes = None
                steps = 0
                max_steps = 48 if (self.last_frame_ts < self.clip_start_s) else 8
                while self.last_frame_ts < target_ts and steps < max_steps:
                    steps += 1
                    sidx = wintypes.DWORD(); flags = wintypes.DWORD(); ts = ctypes.c_longlong(); sample = ctypes.c_void_p()
                    hr = self._read_sample_fn(self._reader, 0xFFFFFFFC, 0, ctypes.byref(sidx), ctypes.byref(flags), ctypes.byref(ts), ctypes.byref(sample))
                    if hr != 0 or (flags.value & 2):
                        if sample:
                            vt_s = ctypes.cast(ctypes.cast(sample, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_s[2])(sample)
                        self.finished = True
                        break
                    if sample:
                        self.last_frame_ts = ts.value / 1e7
                        vt_s = ctypes.cast(ctypes.cast(sample, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                        if self.last_frame_ts >= target_ts - 0.04 or steps == max_steps:
                            buf = ctypes.c_void_p()
                            if ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vt_s[41])(sample, ctypes.byref(buf)) == 0 and buf:
                                vt_b = ctypes.cast(ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                                ptr = ctypes.c_void_p(); maxl = wintypes.DWORD(); curl = wintypes.DWORD()
                                need = self.vid_w * self.vid_h * 4
                                if ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD))(vt_b[3])(buf, ctypes.byref(ptr), ctypes.byref(maxl), ctypes.byref(curl)) == 0 and curl.value >= need:
                                    latest_bytes = ctypes.string_at(ptr.value, need)
                                    ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vt_b[4])(buf)
                                ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_b[2])(buf)
                        ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt_s[2])(sample)

                if latest_bytes is not None and self.video_tex is not None:
                    self.video_tex.write(latest_bytes)

                if self.video_tex is not None:
                    self.ctx.disable(moderngl.DEPTH_TEST)
                    self.ctx.disable(moderngl.BLEND)
                    self.video_tex.use(location=4)
                    self.prog["u_tex"].value = 4
                    self.prog["u_flip_y"].value = self.flip_y
                    self.vao.render(moderngl.TRIANGLE_STRIP)
            except Exception:
                self.fallback_mode = True

        # Fallback cinematic narrative card + optional smooth fade-out to black + SKIP pill
        surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        if self.fallback_mode:
            surf.fill((8, 10, 18, 255))
            if self.elapsed >= self.fallback_dur:
                self.finished = True
            t1 = font_title.render("OPERATION SKYJACK — CINEMATIC SEQUENCE", True, (248, 118, 198))
            t2 = font_md.render("FLIGHT 7500 STORY CAMPAIGN", True, (238, 244, 255))
            surf.blit(t1, (WIDTH // 2 - t1.get_width() // 2, HEIGHT // 2 - 36))
            surf.blit(t2, (WIDTH // 2 - t2.get_width() // 2, HEIGHT // 2 + 12))

        if self.fade_out_s > 0.05 and self.clip_end_s is not None:
            rem_s = max(0.0, self.clip_end_s - target_ts)
            if rem_s < self.fade_out_s:
                fo_u = max(0.0, min(1.0, 1.0 - rem_s / self.fade_out_s))
                fo_a = int(round((fo_u * fo_u * (3.0 - 2.0 * fo_u)) * 255.0))
                surf.fill((0, 0, 0, fo_a), special_flags=pygame.BLEND_RGBA_MAX)

        sk = get_skip_intro_rect()
        hov = sk.collidepoint(mouse_pos)
        pygame.draw.rect(surf, (68, 24, 58, 228) if hov else (18, 14, 28, 185), sk, border_radius=8)
        pygame.draw.rect(surf, (255, 138, 212, 235) if hov else (164, 112, 178, 180), sk, width=1, border_radius=8)
        sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (248, 234, 255))
        surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
        blit_fullscreen_rgba(self.ctx, hud_prog, menu_vao, menu_tex, surf)
        self.ctx.enable(moderngl.DEPTH_TEST)

        if self.finished:
            self.stop()
            return False
        return True


class NeonSplashRenderer:
    """
    Two-Stage High-Resolution GPU GLSL SDF + 3D Aircraft Fly-Through Opening:
      - Stage 1 (0.0s - 2.1s): Full "ABDALLAH MOHAMED" high-DPI neon reveal + animated light sweep
      - Stage 2A (2.1s - 3.45s): Real 3D aircraft mesh (PLANE.obj) streaks across the screen with rim glow,
        wiping away "ABDALLAH MOHAMED" in its wake to unveil the glowing Rockstar-style "AM" neon star emblem!
      - Stage 2B (3.45s - 6.2s): Glowing "AM" emblem + "ABDALLAH MOHAMED • COMPUTER GRAPHICS" beats to music,
        then fades seamlessly into the 6-clip 3D cloud/world cinematic trailer!
    """

    def __init__(self, ctx: moderngl.Context, out_w: int = WIDTH, out_h: int = HEIGHT):
        self.ctx = ctx
        self.out_w = max(WIDTH, min(2560, int(out_w)))
        self.out_h = max(HEIGHT, min(1440, int(out_h)))
        self.prog = ctx.program(
            vertex_shader=NEON_SPLASH_VERTEX_SHADER,
            fragment_shader=NEON_SPLASH_FRAGMENT_SHADER,
        )
        quad = np.array(
            [-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        (
            self.text_tex,
            self.bloom_tex,
            self.fullname_tex,
            self.fullname_bloom,
        ) = self._build_supersampled_typography_textures()

    def _load_ttf(self, candidates: tuple[str, ...], size: int):
        from PIL import ImageFont
        win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        for fn in candidates:
            p = os.path.join(win_fonts, fn)
            if os.path.isfile(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    def _make_tex_pair(self, core_img, bloom_src, ss: int):
        from PIL import Image, ImageFilter
        b_tight = bloom_src.filter(ImageFilter.GaussianBlur(radius=9 * ss))
        b_wide = bloom_src.filter(ImageFilter.GaussianBlur(radius=22 * ss))
        bloom_comp = Image.new("RGBA", core_img.size, (0, 0, 0, 0))
        bloom_comp.alpha_composite(b_wide)
        bloom_comp.alpha_composite(b_tight)

        core_final = core_img.resize((self.out_w, self.out_h), Image.Resampling.LANCZOS)
        bloom_final = bloom_comp.resize((self.out_w, self.out_h), Image.Resampling.LANCZOS)

        t_tex = self.ctx.texture((self.out_w, self.out_h), 4, core_final.tobytes())
        t_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        t_tex.repeat_x = False
        t_tex.repeat_y = False
        b_tex = self.ctx.texture((self.out_w, self.out_h), 4, bloom_final.tobytes())
        b_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        b_tex.repeat_x = False
        b_tex.repeat_y = False
        return t_tex, b_tex

    def _build_supersampled_typography_textures(self):
        from PIL import Image, ImageDraw

        ss = 2
        sw, sh = WIDTH * ss, HEIGHT * ss
        cx = sw // 2
        cy = int(sh * (0.5 - 0.068))

        # --- Texture Pair 1: Stage 2 "AM" Monogram + Studio Subtitle ---
        core_img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        bloom_src = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        draw_c = ImageDraw.Draw(core_img)
        draw_b = ImageDraw.Draw(bloom_src)

        f_am = self._load_ttf(("arialbi.ttf", "segoeuiz.ttf", "impact.ttf", "arialbd.ttf"), 192 * ss // 2)
        am_tile = Image.new("RGBA", (540, 320), (0, 0, 0, 0))
        am_d = ImageDraw.Draw(am_tile)
        bbox = am_d.textbbox((0, 0), "AM", font=f_am)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        am_d.text(((540 - tw) // 2 - bbox[0], (320 - th) // 2 - bbox[1]), "AM", font=f_am, fill=(255, 250, 252, 255))
        am_tile = am_tile.transform(am_tile.size, Image.Transform.AFFINE, (1.0, 0.14, -22.0, 0.0, 1.0, 0.0), resample=Image.Resampling.BICUBIC)

        am_x = cx - am_tile.width // 2 - int(22 * ss)
        am_y = cy - am_tile.height // 2 - int(18 * ss)
        core_img.alpha_composite(am_tile, (am_x, am_y))
        bloom_src.alpha_composite(am_tile, (am_x, am_y))

        f_title = self._load_ttf(("segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"), 32 * ss)
        f_sub = self._load_ttf(("segoeui.ttf", "arial.ttf", "calibri.ttf"), 19 * ss)

        title_str = "ABDALLAH MOHAMED"
        sub_str = "ABDALLAH MOHAMED   •   COMPUTER GRAPHICS"
        tb = draw_c.textbbox((0, 0), title_str, font=f_title)
        sb = draw_c.textbbox((0, 0), sub_str, font=f_sub)
        ty = cy + int(172 * ss)
        sy = ty + int(46 * ss)

        draw_c.text((cx - (tb[2] - tb[0]) // 2 - tb[0], ty), title_str, font=f_title, fill=(255, 242, 224, 255))
        draw_b.text((cx - (tb[2] - tb[0]) // 2 - tb[0], ty), title_str, font=f_title, fill=(255, 220, 190, 255))
        draw_c.text((cx - (sb[2] - sb[0]) // 2 - sb[0], sy), sub_str, font=f_sub, fill=(255, 178, 232, 245))
        draw_b.text((cx - (sb[2] - sb[0]) // 2 - sb[0], sy), sub_str, font=f_sub, fill=(255, 130, 220, 220))
        t_tex, b_tex = self._make_tex_pair(core_img, bloom_src, ss)

        # --- Texture Pair 2: Stage 1 Full Centered "ABDALLAH MOHAMED" Reveal ---
        fn_core = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        fn_bloom = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        fd_c = ImageDraw.Draw(fn_core)
        fd_b = ImageDraw.Draw(fn_bloom)

        f_hero = self._load_ttf(("segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"), 68 * ss)
        f_kick = self._load_ttf(("segoeui.ttf", "arial.ttf", "calibri.ttf"), 20 * ss)
        hero_str = "ABDALLAH MOHAMED"
        kick_str = "COMPUTER GRAPHICS   •   PRESENTS"
        hb = fd_c.textbbox((0, 0), hero_str, font=f_hero)
        kb = fd_c.textbbox((0, 0), kick_str, font=f_kick)
        hy = int(sh * 0.44) - (hb[3] - hb[1]) // 2 - hb[1]
        ky = int(sh * 0.56) - (kb[3] - kb[1]) // 2 - kb[1]

        fd_c.text((cx - (hb[2] - hb[0]) // 2 - hb[0], hy), hero_str, font=f_hero, fill=(255, 248, 240, 255))
        fd_b.text((cx - (hb[2] - hb[0]) // 2 - hb[0], hy), hero_str, font=f_hero, fill=(255, 225, 200, 255))
        fd_c.text((cx - (kb[2] - kb[0]) // 2 - kb[0], ky), kick_str, font=f_kick, fill=(255, 185, 232, 235))
        fd_b.text((cx - (kb[2] - kb[0]) // 2 - kb[0], ky), kick_str, font=f_kick, fill=(255, 120, 215, 210))
        fn_t_tex, fn_b_tex = self._make_tex_pair(fn_core, fn_bloom, ss)

        return t_tex, b_tex, fn_t_tex, fn_b_tex

    def render(
        self,
        hud_prog: moderngl.Program,
        menu_vao: moderngl.VertexArray,
        menu_tex: moderngl.Texture,
        font_sm: pygame.font.Font,
        splash_t: float,
        duration: float,
        mouse_pos: tuple[int, int],
        program: moderngl.Program | None = None,
        dummy_tex=None,
        plane_parts: list | None = None,
        unit_box_vao=None,
        proj_mat: np.ndarray | None = None,
        aspect_ratio: float | None = None,
    ):
        # Smooth cubic fade-in & fade-out across full Stage 1 -> 3D Plane Wipe -> Stage 2 AM hold
        fi = max(0.0, min(1.0, splash_t / 0.72))
        fi = fi * fi * (3.0 - 2.0 * fi)
        fo = max(0.0, min(1.0, (duration - splash_t) / 0.65))
        fo = fo * fo * (3.0 - 2.0 * fo)
        env = fi * fo

        # Stage 1 (0.0..2.10s): Full "ABDALLAH MOHAMED"
        # Stage 2A (2.10..3.45s): 3D Aircraft Fly-Through Wipe left->right unveiling glowing "AM"
        # Stage 2B (3.45..6.20s): Glowing "AM" neon star emblem + subtitle hold
        fly_t0, fly_dur = 2.10, 1.35
        if splash_t < fly_t0:
            wipe_x = -0.50
            wipe_glow = 0.0
            fly_u = -1.0
        elif splash_t <= (fly_t0 + fly_dur):
            raw_u = (splash_t - fly_t0) / fly_dur
            # Smooth fast jet flyby ease
            fly_u = raw_u * raw_u * (3.0 - 2.0 * raw_u)
            wipe_x = -0.18 + fly_u * 1.38
            wipe_glow = math.sin(raw_u * math.pi)
        else:
            wipe_x = 1.50
            wipe_glow = 0.0
            fly_u = 2.0

        # Subtitle under AM fades cleanly in right as the plane completes the wipe
        te = max(0.0, min(1.0, (splash_t - (fly_t0 + 0.55)) / 0.65))
        te = te * te * (3.0 - 2.0 * te) * fo

        beat_phase = (splash_t * (MENU_SONG_BPM / 60.0)) * math.pi
        beat_pulse = (max(0.0, math.cos(beat_phase)) ** 4) * env

        # 1) Fullscreen GPU GLSL Neon Splash Background (Stage 1 Full Name -> Wipe -> Stage 2 AM Emblem)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.text_tex.use(location=5)
        self.bloom_tex.use(location=6)
        self.fullname_tex.use(location=7)
        self.fullname_bloom.use(location=8)
        self.prog["u_time"].value = float(splash_t)
        self.prog["u_env"].value = float(env)
        self.prog["u_text_env"].value = float(te)
        self.prog["u_beat_pulse"].value = float(beat_pulse)
        self.prog["u_aspect"].value = float(aspect_ratio) if aspect_ratio else (float(WIDTH) / float(HEIGHT))
        self.prog["u_wipe_x"].value = float(wipe_x)
        self.prog["u_wipe_glow"].value = float(wipe_glow)
        self.prog["u_text_tex"].value = 5
        self.prog["u_bloom_tex"].value = 6
        self.prog["u_fullname_tex"].value = 7
        self.prog["u_fullname_bloom"].value = 8
        self.vao.render(moderngl.TRIANGLE_STRIP)

        # 2) Stage 2A: Real 3D Aircraft Fly-Through Streak directly across the text with rim glow & wingtip trails!
        if 0.0 <= fly_u <= 1.0 and program is not None and plane_parts and dummy_tex is not None and proj_mat is not None:
            # Clear depth buffer ONLY (preserve neon backdrop!) so the 3D aircraft renders cleanly in front
            self.ctx.fbo.color_mask = (False, False, False, False)
            self.ctx.fbo.use()
            self.ctx.clear(depth=1.0)
            self.ctx.fbo.color_mask = (True, True, True, True)
            self.ctx.fbo.use()
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.disable(moderngl.BLEND)

            # Studio camera positioned along +Z looking at origin (x = -29..+29 maps smoothly to screen u = -0.18..1.20!)
            cam_s = np.array([0.0, 2.2, 34.0], dtype=np.float32)
            tgt_s = np.array([0.0, 0.8, 0.0], dtype=np.float32)
            vm_s = mat4_look_at(cam_s, tgt_s, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            px_s = -29.0 + fly_u * 58.0
            py_s = 1.6 + math.sin(fly_u * math.pi) * 1.4
            pz_s = 2.0 - math.sin(fly_u * math.pi) * 4.5
            # Banked sleek left-to-right jet pass (+X nose heading = yaw +pi/2, banked toward camera!)
            m_fly = (
                plane_model(np.array([px_s, py_s, pz_s], dtype=np.float32), math.pi * 0.5, 0.06, -0.44, nose_fix_yaw=NOSE_FIX_YAW)
                @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
                @ mat4_scale(0.88, 0.88, 0.88)
            )

            program["u_view"].write(vm_s.T.tobytes())
            program["u_proj"].write(proj_mat.T.tobytes())
            program["u_light_vp"].write((mat4_ortho(-40, 40, -40, 40, 1, 100) @ vm_s).T.tobytes())
            program["u_light_dir"].value = (-0.45, 0.72, 0.52)
            program["u_moon_dir"].value = (0.4, 0.5, 0.6)
            program["u_cam_pos"].value = tuple(float(v) for v in cam_s)
            program["u_plane_pos"].value = (px_s, py_s, pz_s)
            program["u_plane_alt"].value = 500.0
            program["u_time"].value = float(splash_t)
            program["u_night_factor"].value = 0.08
            program["u_twilight_factor"].value = 0.75
            program["u_weather_haze"].value = 0.0
            program["u_fog_density"].value = 0.0
            program["u_storm_dark"].value = 0.0
            program["u_wetness"].value = 0.0
            program["u_lightning_flash"].value = 0.0
            program["u_sun_dim"].value = 1.15
            program["u_underwater_factor"].value = 0.0
            program["u_flash_pos"].value = (px_s - 6.0, py_s + 2.0, pz_s + 6.0)
            program["u_flash_intensity"].value = 1.25 * wipe_glow
            program["u_exposure"].value = 1.05
            program["u_sky_mode"].value = 0.0
            program["u_ground_mode"].value = 0.0
            program["u_cloud_mode"].value = 0.0
            program["u_light_beacon_mode"].value = 0.0
            program["u_neon_mode"].value = 0.0
            program["u_alpha"].value = 1.0
            program["u_glass_boost"].value = 0.15
            program["u_metallic_boost"].value = 0.85
            program["u_model"].write(m_fly.T.tobytes())
            render_parts(program, dummy_tex, plane_parts)

        # 3) Composite non-intrusive [SPACE / ESC] SKIP pill over bottom-right corner
        surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        sk = get_skip_intro_rect()
        hov = sk.collidepoint(mouse_pos)
        pygame.draw.rect(surf, (44, 28, 64, 215) if hov else (20, 16, 34, 175), sk, border_radius=8)
        pygame.draw.rect(surf, (255, 160, 225, 220) if hov else (138, 102, 168, 170), sk, width=1, border_radius=8)
        sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (240, 228, 255))
        surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
        blit_fullscreen_rgba(self.ctx, hud_prog, menu_vao, menu_tex, surf)
        self.ctx.enable(moderngl.DEPTH_TEST)


def draw_trailer_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    trailer_t: float,
    duration: float,
    shot_caption: str,
    shot_sub: str,
    cut_flash: float,
    mouse_pos: tuple[int, int],
    cloud_veil: float = 0.0,
):
    """Phase B — Beat-synced 3D in-engine cinematic trailer letterbox, cloud pass-through mist & skip pill."""
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)

    # Volumetric cloud-layer pass-through mist veil when slicing directly through clouds!
    if cloud_veil > 0.01:
        cv = max(0.0, min(1.0, float(cloud_veil)))
        mist_a = int(min(185, cv * 180))
        surf.fill((224, 238, 252, mist_a))
        # Subtle speed-whip wispy streaks inside cloud layer
        for wi in range(6):
            wy = int(((wi * 127 + int(trailer_t * 320)) % (HEIGHT - 120)) + 60)
            pygame.draw.ellipse(
                surf,
                (245, 250, 255, int(min(140, cv * 125))),
                (-80 + wi * 180, wy - 48, 420, 96),
            )

    # Sleek cinema letterbox bars
    bar_h = 46
    pygame.draw.rect(surf, (4, 5, 10, 242), (0, 0, WIDTH, bar_h))
    pygame.draw.rect(surf, (4, 5, 10, 242), (0, HEIGHT - bar_h, WIDTH, bar_h))
    pygame.draw.line(surf, (255, 156, 72, 110), (0, bar_h), (WIDTH, bar_h), 1)
    pygame.draw.line(surf, (255, 78, 175, 110), (0, HEIGHT - bar_h), (WIDTH, HEIGHT - bar_h), 1)

    # Top-left studio watermark
    wm = font_sm.render("ABDALLAH MOHAMED  •  COMPUTER GRAPHICS", True, (255, 196, 130))
    surf.blit(wm, (22, 15))

    # Bottom-left shot caption
    cap_s = font_lg.render(shot_caption, True, (255, 244, 215))
    sub_s = font_sm.render(shot_sub, True, (150, 225, 255))
    surf.blit(cap_s, (24, HEIGHT - bar_h - 54))
    surf.blit(sub_s, (24, HEIGHT - bar_h - 28))

    # Smooth progress bar along bottom edge
    prog_r = max(0.0, min(1.0, trailer_t / max(duration, 0.01)))
    pygame.draw.rect(surf, (32, 36, 52, 220), (24, HEIGHT - 22, WIDTH - 240, 6), border_radius=3)
    pygame.draw.rect(surf, (255, 145, 75, 240), (24, HEIGHT - 22, int((WIDTH - 240) * prog_r), 6), border_radius=3)

    # Clickable Skip pill
    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (42, 62, 95, 235) if hov else (18, 24, 40, 210), sk, border_radius=8)
    pygame.draw.rect(surf, (135, 228, 255, 240) if hov else (95, 135, 185, 195), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (240, 248, 255))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))

    # Subtle beat-cut flash
    if cut_flash > 0.01:
        fa = int(min(135, cut_flash * 140))
        surf.fill((255, 226, 188, fa), special_flags=pygame.BLEND_RGBA_ADD)

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def compute_radio_wheel_hover(mouse_pos: tuple[int, int], current_hover: int) -> int:
    """Maps radial mouse offset from screen center to one of 5 GTA Radio Wheel slots (0..3 stations, 4 = OFF)."""
    cx, cy = WIDTH // 2, HEIGHT // 2
    dx = float(mouse_pos[0] - cx)
    dy = float(mouse_pos[1] - cy)
    if math.hypot(dx, dy) < 42.0:
        return current_hover
    # Angle starting from top (-90 deg) going clockwise across 5 slots (72 deg each)
    ang = (math.degrees(math.atan2(dy, dx)) + 90.0 + 36.0) % 360.0
    return int(ang // 72.0) % 5


def draw_gta_radio_wheel_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    radio: RadioManager,
    hover_slot: int,
    sim_time: float,
):
    """
    GTA V-Inspired Radial Radio Selector Overlay (Hold [R] to open, move mouse or press 1-5, release [R] to tune):
      0: Radio 9090 (90.9 FM)
      1: On Sport FM (93.7 FM)
      2: Sha3by FM (95.0 FM)
      3: Hits Radio (104.2 FM)
      4: RADIO OFF
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    surf.fill((6, 9, 16, 132))

    cx, cy = WIDTH // 2, HEIGHT // 2
    r_outer = 228
    r_inner = 96

    slots = []
    for st in RADIO_STATIONS:
        slots.append((st["name"], st["freq"], st["genre"], st["color"]))
    slots.append(("RADIO OFF", "MUTE", "Cockpit Quiet", (150, 166, 190)))

    # Draw 5 radial wedges
    for idx in range(5):
        a_mid_deg = -90.0 + idx * 72.0
        a0 = math.radians(a_mid_deg - 34.0)
        a1 = math.radians(a_mid_deg + 34.0)
        is_hov = (idx == hover_slot)
        is_cur = (idx == radio.station_idx) if (idx < 4 and radio.active) else (idx == 4 and not radio.active)
        col_rgb = slots[idx][3]

        pts_out = []
        pts_in = []
        steps = 18
        r_o = r_outer + (12 if is_hov else 0)
        for s in range(steps + 1):
            a = a0 + (a1 - a0) * (s / steps)
            pts_out.append((cx + math.cos(a) * r_o, cy + math.sin(a) * r_o))
            pts_in.append((cx + math.cos(a) * r_inner, cy + math.sin(a) * r_inner))
        poly = pts_out + list(reversed(pts_in))

        if is_hov:
            fill = (col_rgb[0] // 2, col_rgb[1] // 2, col_rgb[2] // 2, 228)
            border = (min(255, col_rgb[0] + 45), min(255, col_rgb[1] + 45), min(255, col_rgb[2] + 45), 255)
        elif is_cur:
            fill = (24, 38, 56, 215)
            border = (col_rgb[0], col_rgb[1], col_rgb[2], 230)
        else:
            fill = (14, 18, 30, 198)
            border = (78, 96, 128, 175)
        pygame.draw.polygon(surf, fill, poly)
        pygame.draw.polygon(surf, border, poly, width=3 if is_hov else 2)

        # Station label & frequency badge inside wedge
        a_mid = math.radians(a_mid_deg)
        lx = cx + math.cos(a_mid) * ((r_inner + r_o) * 0.50)
        ly = cy + math.sin(a_mid) * ((r_inner + r_o) * 0.50)
        freq_s = font_sm.render(f"[{idx + 1}] {slots[idx][1]}", True, col_rgb if not is_hov else (255, 255, 255))
        name_s = font_md.render(slots[idx][0], True, (255, 255, 255) if is_hov else (220, 232, 248))
        surf.blit(freq_s, (int(lx - freq_s.get_width() // 2), int(ly - 20)))
        surf.blit(name_s, (int(lx - name_s.get_width() // 2), int(ly + 2)))
        if is_cur:
            live_s = font_sm.render("● ON AIR", True, (110, 255, 165))
            surf.blit(live_s, (int(lx - live_s.get_width() // 2), int(ly + 22)))

    # Center hub glass disc displaying selected station info & live track
    hov_name, hov_freq, hov_genre, hov_col = slots[hover_slot % 5]
    pygame.draw.circle(surf, (10, 14, 24, 242), (cx, cy), r_inner - 6)
    pygame.draw.circle(surf, (*hov_col, 235), (cx, cy), r_inner - 6, width=3)

    h_f = font_sm.render(hov_freq, True, hov_col)
    h_n = font_md.render(hov_name, True, (255, 255, 255))
    h_g = font_sm.render(hov_genre, True, (170, 195, 220))
    surf.blit(h_f, (cx - h_f.get_width() // 2, cy - 38))
    surf.blit(h_n, (cx - h_n.get_width() // 2, cy - 14))
    surf.blit(h_g, (cx - h_g.get_width() // 2, cy + 12))

    # Animated EQ pulse inside center hub when radio is active
    if radio.active:
        for bi in range(7):
            bh = int(5 + abs(math.sin(sim_time * 9.0 + bi * 1.15)) * 13)
            bx = cx - 26 + bi * 8
            pygame.draw.rect(surf, (*radio.station_color, 230), (bx, cy + 52 - bh, 5, bh), border_radius=2)

    # Bottom banner showing active track + usage hint
    now_bar = pygame.Rect(cx - 280, cy + r_outer + 28, 560, 56)
    pygame.draw.rect(surf, (10, 15, 26, 232), now_bar, border_radius=12)
    pygame.draw.rect(surf, (*hov_col, 200), now_bar, width=2, border_radius=12)
    if radio.active:
        np_str = f"NOW PLAYING ({radio.station_name}): {radio.track_title[:42]}"
    else:
        np_str = "RADIO OFF — MOVE MOUSE OR PRESS [1-5], RELEASE [R] TO TUNE"
    t1 = font_sm.render(np_str, True, (240, 248, 255))
    t2 = font_sm.render("Release [R] to tune  ·  [BKSP] Reset Flight", True, (155, 185, 215))
    surf.blit(t1, (now_bar.centerx - t1.get_width() // 2, now_bar.y + 8))
    surf.blit(t2, (now_bar.centerx - t2.get_width() // 2, now_bar.y + 30))

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_cockpit_radio_tuner_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    radio_vao: moderngl.VertexArray,
    radio_tex: moderngl.Texture,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    radio: RadioManager,
    sim_time: float,
):
    """
    Clean illuminated First-Person Cockpit Audio/FM Radio Display showing active station & track.
    Rendered bottom-center exclusively in COCKPIT mode so the pilot always sees the tuned station!
    """
    rw, rh = 380, 62
    surf = pygame.Surface((rw, rh), pygame.SRCALPHA)
    st_col = radio.station_color
    bg_col = (10, 16, 26, 224) if radio.active else (12, 16, 24, 188)
    bd_col = (*st_col, 235) if radio.active else (82, 108, 138, 180)
    pygame.draw.rect(surf, bg_col, (0, 0, rw, rh), border_radius=10)
    pygame.draw.rect(surf, bd_col, (0, 0, rw, rh), width=2, border_radius=10)

    # Left FM badge + animated equalizer bars
    tag = font_sm.render(radio.station_freq if radio.active else "FM OFF", True, st_col)
    surf.blit(tag, (14, 10))
    st_lbl = font_md.render(radio.station_name, True, (245, 250, 255))
    surf.blit(st_lbl, (86, 7))

    hint = font_sm.render("[HOLD R] TUNE", True, (152, 184, 214))
    surf.blit(hint, (rw - hint.get_width() - 12, 10))

    tr_txt = radio.track_title[:42] if radio.active else "Hold [R] for Radio 9090 · On Sport · Sha3by · Hits"
    tr_s = font_sm.render(tr_txt, True, (195, 232, 252) if radio.active else (142, 162, 186))
    surf.blit(tr_s, (14, 36))

    if radio.active:
        for bi in range(5):
            bh = int(4 + abs(math.sin(sim_time * 10.0 + bi * 1.3)) * 12)
            bx = rw - 52 + bi * 8
            pygame.draw.rect(surf, (*st_col, 235), (bx, rh - 10 - bh, 5, bh), border_radius=2)

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    radio_tex.write(rgba)

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    radio_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    radio_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def draw_start_menu_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    career: CareerManager,
    dep_idx: int,
    dst_idx: int,
    time_idx: int,
    weather_idx: int,
    cam_mode_label: str,
    focus_row: int,
    mouse_pos: tuple[int, int],
    continent_filter: str = "ALL",
    search_query: str = "",
    filtered_count: int = 195,
    menu_page: str = "ROOT",
    selected_war_idx: int = -1,
    settings: GameSettings | None = None,
    sim_time: float = 0.0,
    root_hover_anim: list[float] | None = None,
    root_focus_idx: int = 0,
    rebinding_action: str | None = None,
    active_slider: str | None = None,
    story: StoryManager | None = None,
):
    """
    Impressive Interactive AAA Main Menu rendered over a live rotating 3D aerial backdrop:
      - Page 0 ("ROOT"):       Interactive PLAY / SETTINGS / QUIT landing over open live 3D world
      - Page 1 ("PLAY_ROLES"): COMMERCIAL PILOT vs ARMY PILOT hero role cards
      - Page 2A ("COMMERCIAL"): Free Flight / Medical / VIP + 195-Country Airports + Weather/Time/Cam
      - Page 2B ("ARMY"):      F-15 Eagle Loadout + Highscore + Historical War Theater Selector + Launch Sortie
      - Page 3 ("SETTINGS"):   Live Music/SFX Volume Sliders, Camera/Pitch Defaults, Rebindable Key Binds & Reset
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    rects = get_menu_layout()
    hover_vals = root_hover_anim if (root_hover_anim and len(root_hover_anim) >= 3) else [0.0, 0.0, 0.0]

    # -------------------------------------------------------------------------
    # PAGE 0 ("ROOT"): Cinematic Left-Docked PLAY / SETTINGS / QUIT Main Menu
    # -------------------------------------------------------------------------
    if menu_page == "ROOT":
        # Smooth pixel-continuous left-to-right cinematic vignette (zero banding, open 3D Egypt/Nile/Pyramids on right!)
        vig_w = 760
        vig_strip = pygame.Surface((vig_w, 1), pygame.SRCALPHA)
        for vx in range(vig_w):
            t_v = 1.0 - (vx / float(vig_w - 1))
            a_v = int(224 * (t_v ** 1.45))
            vig_strip.set_at((vx, 0), (6, 11, 22, a_v))
        surf.blit(pygame.transform.scale(vig_strip, (vig_w, HEIGHT)), (0, 0))
        # Subtle bottom atmospheric gradient bar
        pygame.draw.rect(surf, (5, 9, 18, 172), pygame.Rect(0, HEIGHT - 54, WIDTH, 54))

        pulse = 0.5 + 0.5 * math.sin(sim_time * 3.1)

        # Glowing studio credit pill
        pill = pygame.Rect(76, 86, 366, 30)
        pygame.draw.rect(surf, (18, 28, 50, 220), pill, border_radius=15)
        pygame.draw.rect(surf, (255, 168, 86, int(190 + 55 * pulse)), pill, width=1, border_radius=15)
        sub_b = font_sm.render("ABDALLAH MOHAMED  •  COMPUTER GRAPHICS", True, (255, 206, 140))
        surf.blit(sub_b, (pill.centerx - sub_b.get_width() // 2, pill.centery - sub_b.get_height() // 2))

        # Bold stacked hero title + animated neon accent underline
        t1 = font_title.render("GLOBAL EARTH", True, (245, 250, 255))
        t2 = font_title.render("FLIGHT SIMULATOR 3D", True, (96, 226, 255))
        surf.blit(t1, (76, 134))
        surf.blit(t2, (76, 172))

        bar_w = 368
        for bi in range(18):
            u = bi / 17.0
            c_r = int(56 + 199 * u)
            c_g = int(218 - 44 * u)
            c_b = int(255 - 175 * u)
            pygame.draw.rect(surf, (c_r, c_g, c_b, 240), pygame.Rect(76 + int(u * bar_w), 216, 22, 4), border_radius=2)

        tag_s = font_sm.render(
            f"195 NATIONS  ·  3D PBR COCKPIT  ·  F-15 WAR OPERATIONS",
            True,
            (182, 208, 236),
        )
        surf.blit(tag_s, (76, 232))

        # Three bold interactive primary buttons with smooth slide-right hover animation & neon edge glow!
        root_items = [
            (
                0, rects["root_play"], "PLAY", "Commercial, F-15 War & Story Campaign",
                (64, 218, 255), (16, 46, 76, 236), (26, 76, 122, 248),
            ),
            (
                1, rects["root_settings"], "SETTINGS", "Music & SFX Volumes, Rebindable Key Binds",
                (255, 192, 68), (38, 32, 22, 232), (66, 50, 28, 246),
            ),
            (
                2, rects["root_quit"], "QUIT", "Exit Flight Simulator Safely",
                (255, 92, 106), (38, 18, 24, 228), (74, 24, 34, 246),
            ),
        ]
        for idx_r, base_r, label_r, desc_r, acc, bg_idle, bg_hi in root_items:
            h_t = max(0.0, min(1.0, float(hover_vals[idx_r])))
            is_foc = (root_focus_idx == idx_r) or base_r.collidepoint(mouse_pos)
            eff_t = max(h_t, 0.55 if is_foc else 0.0)
            shift_x = int(round(16.0 * eff_t))
            r_draw = pygame.Rect(base_r.x + shift_x, base_r.y, base_r.w + int(round(10.0 * eff_t)), base_r.h)

            # Soft outer glow halo when hovered/focused
            if eff_t > 0.05:
                glow_r = r_draw.inflate(8, 8)
                pygame.draw.rect(surf, (*acc, int(52 * eff_t)), glow_r, border_radius=16)

            bg_c = (
                int(bg_idle[0] + (bg_hi[0] - bg_idle[0]) * eff_t),
                int(bg_idle[1] + (bg_hi[1] - bg_idle[1]) * eff_t),
                int(bg_idle[2] + (bg_hi[2] - bg_idle[2]) * eff_t),
                int(bg_idle[3] + (bg_hi[3] - bg_idle[3]) * eff_t),
            )
            pygame.draw.rect(surf, bg_c, r_draw, border_radius=13)
            pygame.draw.rect(surf, (*acc, int(130 + 125 * eff_t)), r_draw, width=3 if eff_t > 0.35 else 2, border_radius=13)

            # Luminous left accent stripe
            stripe = pygame.Rect(r_draw.x + 8, r_draw.y + 12, 6, r_draw.h - 24)
            pygame.draw.rect(surf, (*acc, int(185 + 70 * eff_t)), stripe, border_radius=3)

            # Subtle top inner highlight line when hovered/focused
            if eff_t > 0.2:
                pygame.draw.rect(
                    surf,
                    (255, 255, 255, int(42 * eff_t)),
                    pygame.Rect(r_draw.x + 18, r_draw.y + 3, r_draw.w - 36, 2),
                    border_radius=1,
                )

            lt = font_lg.render(label_r, True, (255, 255, 255) if eff_t > 0.25 else (232, 240, 252))
            dt_s = font_sm.render(desc_r, True, (226, 238, 252) if eff_t > 0.25 else (164, 184, 212))
            surf.blit(lt, (r_draw.x + 28, r_draw.y + 14))
            surf.blit(dt_s, (r_draw.x + 28, r_draw.y + 43))

            chev = font_lg.render(">>" if eff_t > 0.45 else ">", True, acc)
            surf.blit(chev, (r_draw.right - chev.get_width() - 22, r_draw.centery - chev.get_height() // 2))

        # Sleek floating live telemetry / status card on right-bottom over open 3D world
        st_card = pygame.Rect(WIDTH - 360, HEIGHT - 178, 326, 108)
        pygame.draw.rect(surf, (10, 16, 30, 198), st_card, border_radius=13)
        pygame.draw.rect(surf, (88, 178, 240, 185), st_card, width=1, border_radius=13)
        mv_pct = int(round((settings.music_volume if settings else 1.0) * 100))
        sv_pct = int(round((settings.sfx_volume if settings else 1.0) * 100))
        surf.blit(font_md.render("FLIGHT OPERATIONS READY", True, (112, 232, 255)), (st_card.x + 16, st_card.y + 12))
        surf.blit(font_sm.render(f"Best War Highscore: {career.war_high_score} Kills", True, (255, 214, 112)), (st_card.x + 16, st_card.y + 38))
        surf.blit(font_sm.render(f"Audio: Music {mv_pct}%  |  SFX {sv_pct}%", True, (198, 216, 238)), (st_card.x + 16, st_card.y + 60))
        surf.blit(font_sm.render("♪  The Weeknd — Moth To A Flame", True, (255, 162, 224)), (st_card.x + 16, st_card.y + 82))

        foot = font_sm.render(
            "Use Mouse or [UP / DOWN] + [ENTER] to Select   |   [ESC] Quit",
            True,
            (172, 196, 226),
        )
        surf.blit(foot, (76, HEIGHT - 36))
        blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)
        return

    # Shared dark backdrop & glassmorphic panel for PLAY_ROLES, STORY, SETTINGS, COMMERCIAL & ARMY
    surf.fill((6, 10, 20, 152))
    panel = rects["panel"]
    is_army_pg = menu_page == "ARMY"
    is_settings_pg = menu_page == "SETTINGS"
    is_story_pg = menu_page == "STORY"
    panel_bd = (
        (255, 168, 58, 232) if is_army_pg
        else ((228, 86, 168, 236) if is_story_pg
              else ((255, 198, 78, 226) if is_settings_pg else (78, 188, 255, 224)))
    )
    panel_bg = (
        (20, 14, 12, 228) if is_army_pg
        else ((18, 11, 24, 232) if is_story_pg else (12, 16, 28, 228))
    )
    pygame.draw.rect(surf, panel_bg, panel, border_radius=18)
    pygame.draw.rect(surf, panel_bd, panel, width=2, border_radius=18)

    # Shared [< BACK] button across all sub-pages (PLAY_ROLES, STORY, SETTINGS, COMMERCIAL, ARMY)
    back_r = rects["back_btn"]
    hov_b = back_r.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (46, 66, 98, 245) if hov_b else (24, 34, 54, 230), back_r, border_radius=9)
    pygame.draw.rect(surf, (130, 220, 255, 245) if hov_b else (86, 114, 152, 210), back_r, width=2, border_radius=9)
    bt = font_md.render("< BACK", True, (245, 250, 255))
    surf.blit(bt, (back_r.centerx - bt.get_width() // 2, back_r.centery - bt.get_height() // 2))

    # -------------------------------------------------------------------------
    # PAGE 1 ("PLAY_ROLES"): COMMERCIAL PILOT | ARMY PILOT | STORY MODE
    # -------------------------------------------------------------------------
    if menu_page in ("PLAY_ROLES", "HOME"):
        title = font_title.render("SELECT GAME MODE", True, (130, 232, 255))
        sub = font_md.render("COMMERCIAL AVIATION  ·  F-15 WAR COMMAND  ·  3-ACT STORY CAMPAIGN", True, (255, 186, 110))
        surf.blit(title, (WIDTH // 2 - title.get_width() // 2, panel.y + 30))
        surf.blit(sub, (WIDTH // 2 - sub.get_width() // 2, panel.y + 72))

        story_badge = (
            f"Saved: Act {story.saved_act} ({story.saved_act_info['short_title']})"
            if (story is not None and story.has_save)
            else "No checkpoint saved yet"
        )
        hero_specs = [
            (
                rects["home_commercial"],
                "COMMERCIAL PILOT",
                "GLOBAL CIVIL AVIATION",
                [
                    f"All {len(WORLD_AIRPORTS)} countries & landmarks",
                    "Nile, Cairo Tower & Pyramids",
                    "Free Flight, Medical & VIP",
                    "3D Cockpit, Weather & Ships",
                ],
                "COMMERCIAL OPS >",
                (75, 215, 255),
                (16, 36, 62, 240),
                (24, 58, 98, 248),
            ),
            (
                rects["home_army"],
                "ARMY PILOT",
                "F-15 WAR OPERATIONS",
                [
                    "McDonnell Douglas F-15 Eagle",
                    "6 Oct 1973 Sinai & WWII",
                    "20mm Cannon & Afterburners",
                    f"Best Highscore: {career.war_high_score} Kills",
                ],
                "COMBAT BRIEFING >",
                (255, 178, 56),
                (44, 22, 16, 240),
                (72, 34, 20, 248),
            ),
            (
                rects["home_story"],
                "STORY MODE",
                "FLIGHT 7500 -> AIR FORCE",
                [
                    "4-Act narrative campaign",
                    "Act 1-2: Hijack & Engine Fire",
                    "Act 3-4: F-15 Air Force Ops",
                    story_badge,
                ],
                "ENTER CAMPAIGN >",
                (238, 92, 178),
                (38, 16, 44, 242),
                (64, 24, 72, 250),
            ),
        ]

        for rect, h_title, h_sub, bullets, cta, accent, bg_norm, bg_hov in hero_specs:
            hov = rect.collidepoint(mouse_pos)
            r_card = rect.move(0, -6) if hov else rect
            if hov:
                pygame.draw.rect(surf, (*accent, 52), r_card.inflate(10, 10), border_radius=20)
            pygame.draw.rect(surf, bg_hov if hov else bg_norm, r_card, border_radius=16)
            pygame.draw.rect(surf, accent if hov else (*accent, 185), r_card, width=3 if hov else 2, border_radius=16)

            bar = pygame.Rect(r_card.x + 16, r_card.y + 16, r_card.w - 32, 4)
            pygame.draw.rect(surf, accent, bar, border_radius=2)

            ht = font_lg.render(h_title, True, (255, 255, 255))
            hs = font_md.render(h_sub, True, accent)
            surf.blit(ht, (r_card.x + 18, r_card.y + 34))
            surf.blit(hs, (r_card.x + 18, r_card.y + 64))

            for bi, ln in enumerate(bullets):
                b_col = (255, 212, 145) if (h_title == "STORY MODE" and bi == 3 and story is not None and story.has_save) else (220, 232, 245)
                bs = font_sm.render("• " + ln, True, b_col)
                surf.blit(bs, (r_card.x + 18, r_card.y + 112 + bi * 34))

            cta_r = pygame.Rect(r_card.x + 16, r_card.bottom - 58, r_card.w - 32, 40)
            pygame.draw.rect(surf, accent if hov else (accent[0] // 2, accent[1] // 2, accent[2] // 2, 230), cta_r, border_radius=10)
            ct = font_md.render(cta, True, (12, 14, 20) if hov else (255, 255, 255))
            surf.blit(ct, (cta_r.centerx - ct.get_width() // 2, cta_r.centery - ct.get_height() // 2))

        foot = font_sm.render(
            "Click a mode card or press [1] Commercial  |  [2] Army Pilot  |  [3] Story Mode  |  [ESC] Back",
            True,
            (165, 186, 215),
        )
        surf.blit(foot, (WIDTH // 2 - foot.get_width() // 2, panel.bottom - 44))
        blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)
        return

    # -------------------------------------------------------------------------
    # PAGE 2C ("STORY"): CONTINUE & NEW GAME Sub-Menu + 4-Act Campaign Tracker
    # -------------------------------------------------------------------------
    if menu_page == "STORY":
        has_save = bool(story is not None and story.has_save)
        saved_act = story.saved_act if has_save else 1
        cleared = set(story.acts_cleared) if story is not None else set()

        title = font_title.render("FLIGHT 7500 -> AIR FORCE RECRUIT", True, (248, 128, 205))
        sub = font_md.render("4-ACT STORY CAMPAIGN  ·  AUTOMATIC CHECKPOINT SAVING (story_save.json)", True, (255, 198, 126))
        surf.blit(title, (WIDTH // 2 - title.get_width() // 2, panel.y + 24))
        surf.blit(sub, (WIDTH // 2 - sub.get_width() // 2, panel.y + 64))

        # 4-Act Campaign Progression Strip across top of panel (4 x 210px = 882px cleanly centered!)
        n_acts = len(STORY_ACTS)
        act_w = 210
        act_gap = 14
        act_x0 = panel.x + (panel.w - (act_w * n_acts + act_gap * (n_acts - 1))) // 2
        act_y = panel.y + 114
        for idx_a, a_info in enumerate(STORY_ACTS):
            anum = a_info["act"]
            ar = pygame.Rect(act_x0 + idx_a * (act_w + act_gap), act_y, act_w, 98)
            is_cur = has_save and (saved_act == anum)
            is_done = anum in cleared
            if is_done:
                a_bg, a_bd, st_txt, st_col = (18, 42, 34, 232), (82, 236, 152, 235), "CLEARED", (112, 250, 175)
            elif is_cur:
                a_bg, a_bd, st_txt, st_col = (52, 22, 58, 242), (248, 118, 202, 250), "SAVED", (255, 186, 232)
            else:
                a_bg, a_bd, st_txt, st_col = (20, 22, 34, 215), (84, 96, 124, 180), "LOCKED" if has_save and anum > saved_act else "UNPLAYED", (152, 168, 196)
            pygame.draw.rect(surf, a_bg, ar, border_radius=12)
            pygame.draw.rect(surf, a_bd, ar, width=2, border_radius=12)
            surf.blit(font_md.render(a_info["code"], True, st_col), (ar.x + 12, ar.y + 10))
            st_r = font_sm.render(st_txt, True, st_col)
            surf.blit(st_r, (ar.right - st_r.get_width() - 12, ar.y + 11))
            surf.blit(font_md.render(a_info["short_title"][:19], True, (246, 250, 255)), (ar.x + 12, ar.y + 38))
            surf.blit(font_sm.render(a_info["aircraft"][:24], True, (182, 204, 228)), (ar.x + 12, ar.y + 68))

        # Card 1: CONTINUE (Enabled & glowing when save exists; clearly NO SAVE DATA when empty)
        c_rect = rects["story_continue"]
        hov_c = has_save and c_rect.collidepoint(mouse_pos)
        c_draw = c_rect.move(0, -6) if hov_c else c_rect
        if has_save:
            c_acc = (74, 232, 168)
            if hov_c:
                pygame.draw.rect(surf, (*c_acc, 55), c_draw.inflate(10, 10), border_radius=20)
            pygame.draw.rect(surf, (22, 64, 52, 248) if hov_c else (16, 44, 38, 238), c_draw, border_radius=16)
            pygame.draw.rect(surf, c_acc if hov_c else (*c_acc, 195), c_draw, width=3 if hov_c else 2, border_radius=16)
            pygame.draw.rect(surf, c_acc, pygame.Rect(c_draw.x + 20, c_draw.y + 16, c_draw.w - 40, 4), border_radius=2)
            surf.blit(font_title.render("CONTINUE", True, (255, 255, 255)), (c_draw.x + 24, c_draw.y + 34))
            res_info = story.saved_act_info
            surf.blit(font_md.render(story.get_resume_label().upper(), True, c_acc), (c_draw.x + 24, c_draw.y + 74))
            surf.blit(font_sm.render("• Resumes directly at your saved Act checkpoint", True, (224, 244, 236)), (c_draw.x + 24, c_draw.y + 114))
            surf.blit(font_sm.render(f"• Aircraft: {res_info['aircraft']}", True, (206, 234, 224)), (c_draw.x + 24, c_draw.y + 142))
            surf.blit(font_sm.render("• Skips opening cutscene straight into action", True, (192, 224, 214)), (c_draw.x + 24, c_draw.y + 170))
            cta_c = pygame.Rect(c_draw.x + 24, c_draw.bottom - 56, c_draw.w - 48, 40)
            pygame.draw.rect(surf, c_acc if hov_c else (34, 128, 92, 235), cta_c, border_radius=10)
            ct = font_lg.render(f"RESUME ACT {saved_act}  >", True, (10, 18, 16) if hov_c else (255, 255, 255))
            surf.blit(ct, (cta_c.centerx - ct.get_width() // 2, cta_c.centery - ct.get_height() // 2))
        else:
            pygame.draw.rect(surf, (20, 22, 30, 210), c_draw, border_radius=16)
            pygame.draw.rect(surf, (82, 88, 108, 165), c_draw, width=2, border_radius=16)
            pygame.draw.rect(surf, (92, 98, 118, 170), pygame.Rect(c_draw.x + 20, c_draw.y + 16, c_draw.w - 40, 4), border_radius=2)
            surf.blit(font_title.render("CONTINUE", True, (132, 140, 158)), (c_draw.x + 24, c_draw.y + 34))
            surf.blit(font_md.render("NO SAVE DATA", True, (186, 120, 134)), (c_draw.x + 24, c_draw.y + 74))
            surf.blit(font_sm.render("• No Story Mode checkpoint found yet", True, (142, 150, 168)), (c_draw.x + 24, c_draw.y + 118))
            surf.blit(font_sm.render("• Start a NEW GAME to create your save", True, (142, 150, 168)), (c_draw.x + 24, c_draw.y + 148))
            cta_c = pygame.Rect(c_draw.x + 24, c_draw.bottom - 56, c_draw.w - 48, 40)
            pygame.draw.rect(surf, (38, 42, 54, 200), cta_c, border_radius=10)
            ct = font_md.render("NO SAVE DATA", True, (132, 140, 158))
            surf.blit(ct, (cta_c.centerx - ct.get_width() // 2, cta_c.centery - ct.get_height() // 2))

        # Card 2: NEW GAME (Resets progress to Act 1, stops menu music, plays opening MP4 cutscene -> Act 1)
        n_rect = rects["story_new_game"]
        hov_n = n_rect.collidepoint(mouse_pos)
        n_draw = n_rect.move(0, -6) if hov_n else n_rect
        n_acc = (242, 92, 178)
        if hov_n:
            pygame.draw.rect(surf, (*n_acc, 55), n_draw.inflate(10, 10), border_radius=20)
        pygame.draw.rect(surf, (76, 24, 68, 248) if hov_n else (48, 18, 48, 240), n_draw, border_radius=16)
        pygame.draw.rect(surf, n_acc if hov_n else (*n_acc, 195), n_draw, width=3 if hov_n else 2, border_radius=16)
        pygame.draw.rect(surf, n_acc, pygame.Rect(n_draw.x + 20, n_draw.y + 16, n_draw.w - 40, 4), border_radius=2)
        surf.blit(font_title.render("NEW GAME", True, (255, 255, 255)), (n_draw.x + 24, n_draw.y + 34))
        surf.blit(font_md.render("ACT 1 + OPENING CUTSCENE", True, n_acc), (n_draw.x + 24, n_draw.y + 74))
        surf.blit(font_sm.render("• Launches cinematic airplane hijack cutscene", True, (238, 224, 244)), (n_draw.x + 24, n_draw.y + 114))
        surf.blit(font_sm.render("• Resets checkpoint progress cleanly to Act 1", True, (226, 210, 236)), (n_draw.x + 24, n_draw.y + 142))
        surf.blit(font_sm.render("• Auto-saves automatically at Acts 1, 2, 3 & 4", True, (216, 200, 230)), (n_draw.x + 24, n_draw.y + 170))
        cta_n = pygame.Rect(n_draw.x + 24, n_draw.bottom - 56, n_draw.w - 48, 40)
        pygame.draw.rect(surf, n_acc if hov_n else (136, 44, 104, 235), cta_n, border_radius=10)
        nt = font_lg.render("START NEW CAMPAIGN  >", True, (18, 10, 20) if hov_n else (255, 255, 255))
        surf.blit(nt, (cta_n.centerx - nt.get_width() // 2, cta_n.centery - nt.get_height() // 2))

        foot = font_sm.render(
            "Click CONTINUE or NEW GAME   |   [C] Continue   |   [N] New Game   |   [ESC] Back",
            True,
            (182, 196, 224),
        )
        surf.blit(foot, (WIDTH // 2 - foot.get_width() // 2, panel.bottom - 44))
        blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)
        return

    # -------------------------------------------------------------------------
    # PAGE 3 ("SETTINGS"): Audio Volume Sliders, Flight Defaults & Key Binds
    # -------------------------------------------------------------------------
    if menu_page == "SETTINGS":
        cfg_s = settings if settings is not None else GameSettings()
        title = font_title.render("SIMULATOR SETTINGS", True, (255, 208, 96))
        sub = font_sm.render("Adjust Music & SFX Volumes, Camera Defaults, and Rebindable Flight Controls (Auto-Saved)", True, (192, 212, 236))
        surf.blit(title, (WIDTH // 2 - title.get_width() // 2, panel.y + 18))
        surf.blit(sub, (WIDTH // 2 - sub.get_width() // 2, panel.y + 56))

        # 1) Live Interactive Audio Volume Sliders (Music Volume & SFX Volume)
        slider_specs = [
            ("music", rects["music_card"], rects["music_slider"], "MUSIC VOLUME (Menu & FM Radio)", cfg_s.music_volume, (255, 128, 224)),
            ("sfx",   rects["sfx_card"],   rects["sfx_slider"],   "SFX VOLUME (Engines, Weather & Combat)", cfg_s.sfx_volume, (72, 224, 255)),
        ]
        for s_key, card_r, trk_r, s_lbl, s_val, s_acc in slider_specs:
            hov_s = card_r.collidepoint(mouse_pos) or (active_slider == s_key)
            pygame.draw.rect(surf, (22, 30, 50, 240) if hov_s else (16, 22, 38, 232), card_r, border_radius=12)
            pygame.draw.rect(surf, s_acc if hov_s else (72, 94, 130, 205), card_r, width=2, border_radius=12)
            surf.blit(font_sm.render(s_lbl, True, (218, 232, 248)), (card_r.x + 16, card_r.y + 12))
            pct_s = font_md.render(f"{int(round(s_val * 100))}%", True, s_acc)
            surf.blit(pct_s, (card_r.right - pct_s.get_width() - 16, card_r.y + 10))

            # Track background + glowing active fill + circular thumb handle
            pygame.draw.rect(surf, (32, 42, 66, 245), trk_r, border_radius=7)
            fill_w = max(8, int(round(trk_r.w * max(0.0, min(1.0, s_val)))))
            pygame.draw.rect(surf, s_acc, pygame.Rect(trk_r.x, trk_r.y, fill_w, trk_r.h), border_radius=7)
            knob_x = trk_r.x + int(round(trk_r.w * max(0.0, min(1.0, s_val))))
            knob_y = trk_r.centery
            pygame.draw.circle(surf, (*s_acc, 90), (knob_x, knob_y), 14 if hov_s else 11)
            pygame.draw.circle(surf, (255, 255, 255), (knob_x, knob_y), 9 if hov_s else 8)
            pygame.draw.circle(surf, s_acc, (knob_x, knob_y), 5)

        # 2) Quick Flight & Display Defaults Row (Default Camera, Invert Pitch & Fullscreen/Windowed)
        for btn_r, lbl_t, val_t, acc_t in [
            (rects["cam_default_btn"], "CAMERA:", cfg_s.default_camera, (112, 245, 185)),
            (rects["invert_pitch_btn"], "INVERT PITCH:", "ON" if cfg_s.invert_pitch else "OFF", (255, 212, 98) if cfg_s.invert_pitch else (155, 188, 224)),
            (rects["display_mode_btn"], "DISPLAY:", "FULLSCREEN" if cfg_s.fullscreen else "WINDOWED", (96, 226, 255) if cfg_s.fullscreen else (225, 198, 128)),
        ]:
            hov_t = btn_r.collidepoint(mouse_pos)
            pygame.draw.rect(surf, (26, 38, 62, 242) if hov_t else (18, 25, 42, 232), btn_r, border_radius=10)
            pygame.draw.rect(surf, acc_t if hov_t else (72, 94, 130, 200), btn_r, width=2, border_radius=10)
            surf.blit(font_sm.render(lbl_t, True, (182, 208, 236)), (btn_r.x + 12, btn_r.centery - 7))
            vt = font_md.render(val_t, True, acc_t)
            surf.blit(vt, (btn_r.right - vt.get_width() - 12, btn_r.centery - vt.get_height() // 2))

        # 3) 2-Column Rebindable Key Binds Grid
        kb_hdr = font_md.render(
            "KEY BINDS  (Click any action, then press a new key — [ESC] cancels)",
            True,
            (255, 224, 128) if rebinding_action else (130, 220, 255),
        )
        surf.blit(kb_hdr, (panel.x + 40, rects["cam_default_btn"].bottom + 14))

        for act_k, lbl_k in KEYBIND_ITEMS:
            kr = rects["keybind_rects"][act_k]
            is_wait = (rebinding_action == act_k)
            hov_k = kr.collidepoint(mouse_pos)
            bg_k = (74, 46, 18, 245) if is_wait else ((26, 40, 68, 240) if hov_k else (16, 23, 38, 228))
            bd_k = (255, 204, 64, 255) if is_wait else ((115, 225, 255, 235) if hov_k else (58, 76, 110, 195))
            pygame.draw.rect(surf, bg_k, kr, border_radius=8)
            pygame.draw.rect(surf, bd_k, kr, width=2 if (is_wait or hov_k) else 1, border_radius=8)

            surf.blit(font_sm.render(lbl_k, True, (226, 236, 248)), (kr.x + 12, kr.centery - 7))
            k_str = "PRESS KEY..." if is_wait else format_key_name(cfg_s.keybinds.get(act_k, 0))
            badge_r = pygame.Rect(kr.right - 122, kr.y + 4, 114, kr.h - 8)
            pygame.draw.rect(surf, (255, 184, 52, 240) if is_wait else (30, 48, 78, 240), badge_r, border_radius=6)
            kt = font_sm.render(k_str, True, (18, 14, 10) if is_wait else (142, 242, 255))
            surf.blit(kt, (badge_r.centerx - kt.get_width() // 2, badge_r.centery - kt.get_height() // 2))

        # 4) Reset to Default button
        rst_r = rects["reset_defaults_btn"]
        hov_rst = rst_r.collidepoint(mouse_pos)
        pygame.draw.rect(surf, (175, 58, 52, 248) if hov_rst else (112, 38, 42, 235), rst_r, border_radius=10)
        pygame.draw.rect(surf, (255, 162, 130, 245) if hov_rst else (210, 102, 92, 210), rst_r, width=2, border_radius=10)
        rt = font_md.render("RESET ALL TO DEFAULT", True, (255, 248, 244))
        surf.blit(rt, (rst_r.centerx - rt.get_width() // 2, rst_r.centery - rt.get_height() // 2))

        blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)
        return

    if menu_page == "ARMY":
        title = font_title.render("ARMY PILOT — F-15 EAGLE BRIEFING", True, (255, 188, 72))
        sub = font_sm.render("McDonnell Douglas F-15 Eagle · Historical Air Combat & Warzone Operations", True, (226, 206, 182))
        surf.blit(title, (WIDTH // 2 - title.get_width() // 2, panel.y + 20))
        surf.blit(sub, (WIDTH // 2 - sub.get_width() // 2, panel.y + 58))

        # Two clean tactical cards: Loadout + Combat Record (Highscore)
        row_x = panel.x + 36
        card_w = (panel.w - 92) // 2
        c1 = pygame.Rect(row_x, panel.y + 98, card_w, 218)
        c2 = pygame.Rect(row_x + card_w + 20, panel.y + 98, card_w, 218)

        pygame.draw.rect(surf, (32, 20, 16, 238), c1, border_radius=14)
        pygame.draw.rect(surf, (255, 168, 56, 225), c1, width=2, border_radius=14)
        surf.blit(font_lg.render("F-15 EAGLE LOADOUT", True, (255, 206, 98)), (c1.x + 18, c1.y + 16))
        for i, ln in enumerate([
            "Airframe: McDonnell Douglas F-15 Eagle (High-G)",
            "Cannon:   20mm M61 Vulcan [HOLD SPACE]",
            "Thrust:   Twin Afterburners [HOLD SHIFT]",
            "Avionics: Panoramic Fighter HUD + Lock Radar [C]",
            "Hostiles: 9 Red Fighter Bandits + Falling Bombs",
        ]):
            surf.blit(font_sm.render("• " + ln, True, (232, 226, 214)), (c1.x + 18, c1.y + 56 + i * 28))

        pygame.draw.rect(surf, (32, 18, 18, 238), c2, border_radius=14)
        pygame.draw.rect(surf, (255, 92, 76, 225), c2, width=2, border_radius=14)
        surf.blit(font_lg.render("COMBAT RECORD & RULES", True, (255, 118, 96)), (c2.x + 18, c2.y + 16))
        hs_big = font_title.render(f"BEST HIGHSCORE: {career.war_high_score} KILLS", True, (255, 232, 110))
        surf.blit(hs_big, (c2.x + 18, c2.y + 56))
        for i, ln in enumerate([
            "Destroy red enemy jets for Kills & Score (+500)",
            "Follow HUD lock brackets & off-screen red arrows",
            "Enemies launch forward attack passes & fight back",
            "Survive enemy fire — 0% Hull Armor = Mission Failed",
        ]):
            surf.blit(font_sm.render("• " + ln, True, (232, 222, 218)), (c2.x + 18, c2.y + 104 + i * 26))

        # Historical War Theater selector (< / >)
        wr = rects["war_row"]
        wp_r, wn_r = rects["war_prev"], rects["war_next"]
        pygame.draw.rect(surf, (28, 20, 18, 238), wr, border_radius=10)
        pygame.draw.rect(surf, (255, 188, 72, 235), wr, width=2, border_radius=10)
        surf.blit(font_md.render("HISTORICAL WAR THEATER", True, (255, 200, 105)), (wr.x + 18, wr.centery - 9))
        for btn_r, sym in ((wp_r, "<"), (wn_r, ">")):
            hov_s = btn_r.collidepoint(mouse_pos)
            pygame.draw.rect(surf, (135, 62, 32, 248) if hov_s else (68, 34, 24, 238), btn_r, border_radius=6)
            st = font_md.render(sym, True, (255, 248, 235))
            surf.blit(st, (btn_r.centerx - st.get_width() // 2, btn_r.centery - st.get_height() // 2))
        if selected_war_idx < 0:
            war_val = "RANDOM HISTORICAL WAR (SURPRISE)"
        else:
            ev = WAR_HISTORICAL_EVENTS[selected_war_idx % len(WAR_HISTORICAL_EVENTS)]
            war_val = f"{ev['title']}  —  {ev['date']}"
        vt = font_md.render(war_val[:44], True, (255, 244, 185))
        mid_wx = (wp_r.right + wn_r.left) // 2
        surf.blit(vt, (mid_wx - vt.get_width() // 2, wr.centery - vt.get_height() // 2))

        # Camera selector box
        wc = rects["war_cam"]
        hov_c = wc.collidepoint(mouse_pos)
        pygame.draw.rect(surf, (38, 26, 22, 242) if hov_c else (26, 18, 16, 235), wc, border_radius=10)
        pygame.draw.rect(surf, (255, 205, 95, 245) if hov_c else (165, 112, 65, 215), wc, width=2, border_radius=10)
        surf.blit(font_md.render("FIGHTER CAMERA VIEW [C] (Click to switch):", True, (235, 205, 168)), (wc.x + 18, wc.centery - 9))
        cv = font_lg.render(cam_mode_label, True, (130, 250, 175))
        surf.blit(cv, (wc.right - cv.get_width() - 24, wc.centery - cv.get_height() // 2))

        start_rect = rects["start"]
        hov_start = start_rect.collidepoint(mouse_pos)
        pygame.draw.rect(surf, (232, 72, 32, 252) if hov_start else (186, 48, 22, 242), start_rect, border_radius=12)
        pygame.draw.rect(surf, (255, 218, 120, 255), start_rect, width=2, border_radius=12)
        btn_txt = font_lg.render("LAUNCH SORTIE  [ENTER]", True, (255, 255, 255))
        surf.blit(btn_txt, (start_rect.centerx - btn_txt.get_width() // 2, start_rect.centery - btn_txt.get_height() // 2))

        blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)
        return

    # Page 2A: COMMERCIAL PILOT SETUP SCREEN
    title = font_title.render("COMMERCIAL PILOT — FLIGHT SETUP", True, (115, 225, 255))
    sub = font_sm.render(
        f"All {len(WORLD_AIRPORTS)} Countries · Nile River & World Landmarks · 3D PBR Cockpit · Dynamic Weather",
        True,
        (185, 208, 232),
    )
    surf.blit(title, (WIDTH // 2 - title.get_width() // 2, panel.y + 18))
    surf.blit(sub, (WIDTH // 2 - sub.get_width() // 2, panel.y + 56))

    selected_id = career.contract.id
    mode_cards = [
        ("free_flight", rects["free"], "FREE FLIGHT", ["No timer or game over", "Unlimited Fuel + 2X Boost", f"Explore all {len(WORLD_AIRPORTS)} nations"], (110, 245, 175)),
        ("medical_express", rects["medical"], "CAREER: MEDICAL", ["Beat countdown timer", "Recharging Boost Bar", "Earn CR + Upgrades"], (255, 118, 108)),
        ("vip_charter", rects["vip"], "CAREER: VIP CHARTER", ["Keep comfort > 0%", "Recharging Boost Bar", "High payout + Upgrades"], (110, 215, 255)),
    ]

    for cid, rect, heading_txt, bullets, accent in mode_cards:
        is_sel = selected_id == cid
        is_hov = rect.collidepoint(mouse_pos)
        is_focus = focus_row == 0 and is_sel
        bg = (26, 40, 68, 248) if is_sel else (18, 24, 40, 232)
        border_col = accent if (is_sel or is_hov) else (72, 90, 124, 200)
        pygame.draw.rect(surf, bg, rect, border_radius=12)
        pygame.draw.rect(surf, border_col, rect, width=3 if (is_sel or is_focus) else 2, border_radius=12)

        badge = " [ACTIVE]" if is_sel else ""
        h_surf = font_md.render(heading_txt + badge, True, accent if is_sel else (238, 244, 255))
        surf.blit(h_surf, (rect.x + 12, rect.y + 10))
        for bi, line in enumerate(bullets):
            b_surf = font_sm.render("• " + line, True, (206, 218, 236))
            surf.blit(b_surf, (rect.x + 12, rect.y + 38 + bi * 22))

    # Continent filter pills + live search bar for all 195 countries
    short_lbl = {
        "ALL": "ALL", "Africa": "AFRICA", "Asia": "ASIA", "Europe": "EUROPE",
        "North America": "N.AMER", "South America": "S.AMER", "Oceania": "OCEANIA",
    }
    for cname, crect in rects["continents"].items():
        is_c = continent_filter == cname
        hov = crect.collidepoint(mouse_pos)
        cbg = (32, 118, 185, 245) if is_c else ((32, 48, 76, 235) if hov else (18, 26, 44, 225))
        cbd = (125, 232, 255, 255) if is_c else (72, 95, 132, 195)
        pygame.draw.rect(surf, cbg, crect, border_radius=7)
        pygame.draw.rect(surf, cbd, crect, width=2 if is_c else 1, border_radius=7)
        ct = font_sm.render(short_lbl.get(cname, cname), True, (255, 255, 255) if is_c else (190, 212, 235))
        surf.blit(ct, (crect.centerx - ct.get_width() // 2, crect.centery - ct.get_height() // 2))

    srect = rects["search_box"]
    pygame.draw.rect(surf, (15, 24, 40, 242), srect, border_radius=7)
    pygame.draw.rect(surf, (115, 225, 255, 230) if search_query else (76, 102, 138, 200), srect, width=2 if search_query else 1, border_radius=7)
    s_txt = f"SEARCH: {search_query}_ ({filtered_count})" if search_query else f"TYPE TO SEARCH ({filtered_count})"
    st = font_sm.render(s_txt[:26], True, (255, 240, 155) if search_query else (142, 168, 202))
    surf.blit(st, (srect.x + 8, srect.centery - st.get_height() // 2))

    dep_ap = WORLD_AIRPORTS[dep_idx % len(WORLD_AIRPORTS)]
    dst_ap = WORLD_AIRPORTS[dst_idx % len(WORLD_AIRPORTS)]
    t_label, _ = TIME_PRESETS[time_idx % len(TIME_PRESETS)]
    w_label = WEATHER_PRESETS[weather_idx % len(WEATHER_PRESETS)]["label"]

    def draw_selector_row(row_rect, prev_rect, next_rect, label_txt, value_txt, focused):
        border = (255, 215, 95, 245) if focused else (72, 95, 132, 200)
        pygame.draw.rect(surf, (18, 25, 42, 235), row_rect, border_radius=10)
        pygame.draw.rect(surf, border, row_rect, width=2, border_radius=10)
        lbl = font_md.render(label_txt, True, (165, 205, 245))
        surf.blit(lbl, (row_rect.x + 16, row_rect.centery - lbl.get_height() // 2))

        for btn_r, sym in ((prev_rect, "<"), (next_rect, ">")):
            hov = btn_r.collidepoint(mouse_pos)
            pygame.draw.rect(surf, (52, 82, 128, 245) if hov else (30, 44, 72, 235), btn_r, border_radius=6)
            s_txt = font_md.render(sym, True, (245, 250, 255))
            surf.blit(s_txt, (btn_r.centerx - s_txt.get_width() // 2, btn_r.centery - s_txt.get_height() // 2))

        val = font_md.render(value_txt[:42], True, (255, 242, 170))
        mid_x = (prev_rect.right + next_rect.left) // 2
        surf.blit(val, (mid_x - val.get_width() // 2, row_rect.centery - val.get_height() // 2))

    draw_selector_row(
        rects["dep_row"], rects["dep_prev"], rects["dep_next"],
        "DEPARTURE AIRPORT",
        f"{dep_ap['country']} — {dep_ap['city']} ({dep_ap['code']})",
        focus_row == 1,
    )
    draw_selector_row(
        rects["dst_row"], rects["dst_prev"], rects["dst_next"],
        "ROUTE DESTINATION",
        f"{dst_ap['country']} — {dst_ap['city']} ({dst_ap['code']})",
        focus_row == 2,
    )

    for box_r, lbl_txt, val_txt, f_idx in [
        (rects["time_box"], "TIME [L]:", t_label, 3),
        (rects["weather_box"], "WEATHER [G]:", w_label, 4),
        (rects["cam_box"], "CAMERA [C]:", cam_mode_label, 5),
    ]:
        hov = box_r.collidepoint(mouse_pos)
        b_col = (255, 215, 95, 245) if focus_row == f_idx else ((115, 225, 255, 245) if hov else (72, 95, 132, 200))
        pygame.draw.rect(surf, (22, 32, 54, 238) if hov else (18, 25, 42, 235), box_r, border_radius=10)
        pygame.draw.rect(surf, b_col, box_r, width=2, border_radius=10)
        lt = font_sm.render(lbl_txt, True, (165, 205, 245))
        vt = font_md.render(val_txt, True, (135, 245, 200))
        surf.blit(lt, (box_r.x + 12, box_r.centery - lt.get_height() // 2))
        surf.blit(vt, (box_r.right - vt.get_width() - 12, box_r.centery - vt.get_height() // 2))

    start_rect = rects["start"]
    hov_start = start_rect.collidepoint(mouse_pos) or focus_row == 6
    pygame.draw.rect(surf, (42, 185, 255, 250) if hov_start else (26, 132, 215, 238), start_rect, border_radius=12)
    pygame.draw.rect(surf, (195, 242, 255, 255), start_rect, width=2, border_radius=12)
    btn_txt = font_lg.render("LAUNCH FLIGHT  [ENTER]", True, (255, 255, 255))
    surf.blit(btn_txt, (start_rect.centerx - btn_txt.get_width() // 2, start_rect.centery - btn_txt.get_height() // 2))

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_war_banner_and_targets_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    font_xs: pygame.font.Font,
    war_engine: WarModeEngine,
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    player_pos: np.ndarray,
    cam_mode: str,
    sim_time: float,
    story_wp: dict | None = None,
    story_obj_banner: str = "",
):
    """
    Renders crisp, non-obstructive Fighter Jet Combat & Story Navigation HUD layers in one RGBA pass:
      1) Top-center War Name + Date pill (War Mode) or Story Objective pill (Story Act 3)
      2) Act 3 Recon Waypoint on-screen diamond + off-screen cyan arrow with distance & altitude delta
      3) Screen-space Target Lock Brackets, distinct Escort/Boss tags, Lead-Aim Pipper (+),
         Enemy HP bars, Prominent Off-Screen Priority Arrow (distance + CLIMB/DIVE cue) & Crosshair!
    """
    if not war_engine.active:
        return

    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)

    # 1) Top-center War Name + Date banner (War Mode) OR crisp Story Act 3 Objective Cue
    if war_engine.show_briefing and war_engine.briefing_timer > 0.0:
        fade = min(1.0, war_engine.briefing_timer / 1.5)
        ev = war_engine.event
        banner_str = f"{ev['title']}  —  {ev['date']}"
        txt_s = font_md.render(banner_str, True, (255, 232, 160))
        pw = max(320, min(468, txt_s.get_width() + 36))
        ph = 32
        px = (WIDTH - pw) // 2
        py = 8
        pill = pygame.Rect(px, py, pw, ph)
        pygame.draw.rect(surf, (18, 14, 12, int(208 * fade)), pill, border_radius=9)
        pygame.draw.rect(surf, (255, 178, 56, int(238 * fade)), pill, width=2, border_radius=9)
        txt_s.set_alpha(int(255 * fade))
        surf.blit(txt_s, (pill.centerx - txt_s.get_width() // 2, pill.centery - txt_s.get_height() // 2))
    elif story_obj_banner:
        txt_s = font_sm.render(story_obj_banner, True, (130, 248, 255))
        pw = max(300, min(500, txt_s.get_width() + 34))
        pill = pygame.Rect((WIDTH - pw) // 2, 10, pw, 28)
        pygame.draw.rect(surf, (10, 20, 30, 212), pill, border_radius=8)
        pygame.draw.rect(surf, (82, 224, 255, 232), pill, width=2, border_radius=8)
        surf.blit(txt_s, (pill.centerx - txt_s.get_width() // 2, pill.centery - txt_s.get_height() // 2))

    # 2) Screen-Space Projection Helper
    vp = proj_mat @ view_mat
    cx_scr, cy_scr = WIDTH * 0.5, HEIGHT * 0.5

    def _proj_pt(pt3):
        clip = vp @ np.array([float(pt3[0]), float(pt3[1]), float(pt3[2]), 1.0], dtype=np.float32)
        w = float(clip[3])
        if w > 0.5:
            nx = float(clip[0]) / w
            ny = float(clip[1]) / w
            sx_o = (nx * 0.5 + 0.5) * WIDTH
            sy_o = (0.5 - ny * 0.5) * HEIGHT
            in_v = (24 <= sx_o <= WIDTH - 24) and (24 <= sy_o <= HEIGHT - 24)
            return sx_o, sy_o, nx, ny, in_v
        return -100.0, -100.0, -float(clip[0]), -float(clip[1]), False

    def _alt_tag(target_y: float) -> str:
        dy = float(target_y) - float(player_pos[1])
        if dy > 45.0:
            return f" ^+{int(dy)}m"
        if dy < -45.0:
            return f" v{int(dy)}m"
        return ""

    # 2A) Act 3 Active Recon Waypoint Marker (On-Screen Cyan Diamond + Off-Screen Directional Arrow!)
    if story_wp is not None:
        wpos = np.array([float(story_wp["x"]), float(story_wp.get("y", 240.0)), float(story_wp["z"])], dtype=np.float32)
        wsx, wsy, wnx, wny, win_v = _proj_pt(wpos)
        wdist = float(np.linalg.norm(wpos - player_pos))
        wname = str(story_wp.get("name", "WAYPOINT")).upper()
        if win_v:
            ix, iy = int(wsx), int(wsy)
            r_d = 20
            pts = [(ix, iy - r_d), (ix + r_d, iy), (ix, iy + r_d), (ix - r_d, iy)]
            pygame.draw.polygon(surf, (40, 236, 255, 240), pts, 2)
            pygame.draw.circle(surf, (180, 252, 255, 240), (ix, iy), 4)
            wl = font_xs.render(f"{wname} · {int(wdist)}m{_alt_tag(wpos[1])}", True, (118, 246, 255))
            surf.blit(wl, (ix - wl.get_width() // 2, iy + r_d + 6))
        else:
            ang_w = math.atan2(-wny, wnx)
            ring_r = 168.0
            ax = cx_scr + math.cos(ang_w) * ring_r
            ay = cy_scr + math.sin(ang_w) * ring_r
            tip = (int(ax + math.cos(ang_w) * 20), int(ay + math.sin(ang_w) * 20))
            wl_p = (int(ax + math.cos(ang_w + 2.35) * 14), int(ay + math.sin(ang_w + 2.35) * 14))
            wr_p = (int(ax + math.cos(ang_w - 2.35) * 14), int(ay + math.sin(ang_w - 2.35) * 14))
            notch = (int(ax - math.cos(ang_w) * 5), int(ay - math.sin(ang_w) * 5))
            pygame.draw.polygon(surf, (42, 224, 255, 235), [tip, wl_p, notch, wr_p])
            pygame.draw.polygon(surf, (220, 252, 255, 250), [tip, wl_p, notch, wr_p], 2)
            dl = font_xs.render(f"{wname} {int(wdist)}m{_alt_tag(wpos[1])}", True, (124, 246, 255))
            surf.blit(dl, (int(ax) - dl.get_width() // 2, int(ay) + 18))

    # 2B) Screen-Space Target Lock-On Markers on all Enemy Fighter Jets (Escorts, Boss, Scouts, Bandits)
    prio_e = war_engine.get_priority_target(player_pos)
    projected = []
    best_lock_idx = -1
    best_center_d = 215.0  # Generous lock cone matching soft aim-assist!
    for idx, e in enumerate(war_engine.enemies):
        ep = e["pos"]
        sx, sy, ndc_x, ndc_y, in_view = _proj_pt(ep)
        dist_m = float(np.linalg.norm(ep - player_pos))
        projected.append((idx, e, sx, sy, ndc_x, ndc_y, dist_m, in_view))
        if in_view and e["state"] == "ALIVE":
            cd = math.hypot(sx - cx_scr, sy - cy_scr)
            # Prioritize unshielded targets over shielded boss when locking
            eff_cd = cd + (95.0 if (e.get("is_boss") and war_engine.boss_shield_active) else 0.0)
            if eff_cd < best_center_d:
                best_center_d = eff_cd
                best_lock_idx = idx

    for idx, e, sx, sy, ndc_x, ndc_y, dist_m, in_view in projected:
        is_falling = e["state"] == "FALLING"
        is_locked = (idx == best_lock_idx) and not is_falling
        is_boss = bool(e.get("is_boss"))
        is_escort = bool(e.get("is_escort"))
        is_shielded_boss = is_boss and war_engine.boss_shield_active
        if in_view:
            ix, iy = int(sx), int(sy)
            rad = 26 if (is_boss or is_locked) else 18
            if is_falling:
                col = (255, 165, 48, 215)
            elif is_shielded_boss:
                col = (92, 224, 255, 225)
            elif is_locked:
                pulse = int(215 + 40 * math.sin(sim_time * 12.0))
                col = (255, 228, 65, pulse)
            elif is_boss:
                pulse = int(210 + 45 * math.sin(sim_time * 10.0))
                col = (255, 86, 48, pulse)
            elif is_escort:
                col = (255, 132, 52, 240)
            else:
                col = (255, 62, 62, 232)

            # Crisp corner target brackets + center diamond
            L = 10 if (is_locked or is_boss) else 7
            for dx_s in (-1, 1):
                for dy_s in (-1, 1):
                    bx = ix + dx_s * rad
                    by = iy + dy_s * rad
                    pygame.draw.line(surf, col, (bx, by), (bx - dx_s * L, by), 2)
                    pygame.draw.line(surf, col, (bx, by), (bx, by - dy_s * L), 2)
            d_r = 7 if is_locked else 5
            pygame.draw.polygon(surf, col, [(ix, iy - d_r), (ix + d_r, iy), (ix, iy + d_r), (ix - d_r, iy)], 1)

            # Lead-Aim Pipper (+) for locked target so player sees exact lead intercept point!
            if is_locked and not is_shielded_boss and dist_m < 2000.0:
                tof = min(1.8, dist_m / 860.0)
                lead_pt = e["pos"] + war_engine.get_enemy_velocity(e) * tof
                lsx, lsy, _, _, lin_v = _proj_pt(lead_pt)
                if lin_v:
                    lix, liy = int(lsx), int(lsy)
                    pygame.draw.line(surf, (255, 232, 90, 145), (ix, iy), (lix, liy), 1)
                    pygame.draw.circle(surf, (255, 238, 96, 235), (lix, liy), 9, 2)
                    pygame.draw.circle(surf, (255, 248, 180, 245), (lix, liy), 2)

            # Mini enemy HP bar above bracket
            if not is_falling:
                hp_r = max(0.0, min(1.0, e["hp"] / max(e["max_hp"], 1.0)))
                bw_hp = 46 if is_boss else 36
                pygame.draw.rect(surf, (24, 14, 14, 200), (ix - bw_hp // 2, iy - rad - 11, bw_hp, 5))
                hp_c = (82, 224, 255, 240) if is_shielded_boss else (
                    (75, 245, 130, 240) if hp_r > 0.6 else ((255, 198, 55, 240) if hp_r > 0.3 else (255, 62, 62, 245))
                )
                pygame.draw.rect(surf, hp_c, (ix - bw_hp // 2, iy - rad - 11, int(bw_hp * hp_r), 5))

            # Clear role + distance tag below bracket
            if is_falling:
                lbl_s = "DOWN!"
            elif is_shielded_boss:
                lbl_s = f"BOSS SHIELDED · {int(dist_m)}m"
            elif is_boss:
                lbl_s = f"BOSS · ATTACK! · {int(dist_m)}m"
            elif is_locked:
                lbl_s = f"LOCK {e['callsign']} · {int(dist_m)}m"
            elif is_escort:
                lbl_s = f"ESCORT · {int(dist_m)}m"
            else:
                lbl_s = f"{e['callsign']} · {int(dist_m)}m"
            lt = font_xs.render(lbl_s, True, col[:3])
            surf.blit(lt, (ix - lt.get_width() // 2, iy + rad + 4))
        elif not is_falling:
            # Edge pointer for EVERY off-screen alive enemy jet (no distance cutoff!)
            ang_e = math.atan2(-ndc_y, ndc_x)
            ex_p = int(cx_scr + math.cos(ang_e) * (WIDTH * 0.44))
            ey_p = int(cy_scr + math.sin(ang_e) * (HEIGHT * 0.40))
            ex_p = max(28, min(WIDTH - 28, ex_p))
            ey_p = max(170, min(HEIGHT - 36, ey_p))
            tip = (ex_p + int(math.cos(ang_e) * 11), ey_p + int(math.sin(ang_e) * 11))
            p1 = (ex_p + int(math.cos(ang_e + 2.4) * 8), ey_p + int(math.sin(ang_e + 2.4) * 8))
            p2 = (ex_p + int(math.cos(ang_e - 2.4) * 8), ey_p + int(math.sin(ang_e - 2.4) * 8))
            e_col = (88, 220, 255, 200) if is_shielded_boss else ((255, 146, 52, 225) if is_escort else (255, 64, 58, 220))
            pygame.draw.polygon(surf, e_col, [tip, p1, p2])

    # Prominent central-ring Off-Screen Directional Arrow pointing straight to the PRIORITY enemy target (when no recon WP)!
    if story_wp is None and prio_e is not None:
        prio_proj = next((item for item in projected if item[1] is prio_e), None)
        if prio_proj is not None and not prio_proj[7]:
            _, pe, _, _, pnx, pny, pdist, _ = prio_proj
            ang_n = math.atan2(-pny, pnx)
            ring_r = 172.0
            ax = cx_scr + math.cos(ang_n) * ring_r
            ay = cy_scr + math.sin(ang_n) * ring_r
            tip = (int(ax + math.cos(ang_n) * 20), int(ay + math.sin(ang_n) * 20))
            wing_l = (int(ax + math.cos(ang_n + 2.35) * 14), int(ay + math.sin(ang_n + 2.35) * 14))
            wing_r = (int(ax + math.cos(ang_n - 2.35) * 14), int(ay + math.sin(ang_n - 2.35) * 14))
            notch = (int(ax - math.cos(ang_n) * 5), int(ay - math.sin(ang_n) * 5))
            pulse_a = int(208 + 46 * math.sin(sim_time * 9.0))
            fill_c = (255, 138, 48, pulse_a) if pe.get("is_escort") else (255, 62, 52, pulse_a)
            pygame.draw.polygon(surf, fill_c, [tip, wing_l, notch, wing_r])
            pygame.draw.polygon(surf, (255, 234, 136, 250), [tip, wing_l, notch, wing_r], 2)
            role_tag = "BOSS" if pe.get("is_boss") else ("ESCORT" if pe.get("is_escort") else pe["callsign"])
            dir_lbl = font_xs.render(f"{role_tag} {int(pdist)}m{_alt_tag(pe['pos'][1])}", True, (255, 214, 128))
            surf.blit(dir_lbl, (int(ax) - dir_lbl.get_width() // 2, int(ay) + 18))

    # 3) Sleek Center 20mm Cannon Crosshair (in Chase / Wide views) + Soft-Lock Cue + Hit Confirmation X
    if cam_mode != "COCKPIT":
        cx_i, cy_i = int(cx_scr), int(cy_scr)
        c_col = (255, 232, 80, 225) if best_lock_idx >= 0 else (90, 255, 145, 180)
        pygame.draw.circle(surf, c_col, (cx_i, cy_i), 15, 1)
        pygame.draw.line(surf, c_col, (cx_i - 24, cy_i), (cx_i - 9, cy_i), 2)
        pygame.draw.line(surf, c_col, (cx_i + 9, cy_i), (cx_i + 24, cy_i), 2)
        pygame.draw.line(surf, c_col, (cx_i, cy_i - 24), (cx_i, cy_i - 9), 2)
        pygame.draw.line(surf, c_col, (cx_i, cy_i + 9), (cx_i, cy_i + 24), 2)
        if best_lock_idx >= 0:
            fire_tip = font_xs.render("TARGET LOCKED · [SPACE] FIRE", True, (255, 234, 108))
            surf.blit(fire_tip, (cx_i - fire_tip.get_width() // 2, cy_i + 28))

    if war_engine.hit_marker_timer > 0.0:
        cx_i, cy_i = int(cx_scr), int(cy_scr)
        hm_c = (255, 245, 120, 245)
        for dx_s, dy_s in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            pygame.draw.line(surf, hm_c, (cx_i + dx_s * 6, cy_i + dy_s * 6), (cx_i + dx_s * 14, cy_i + dy_s * 14), 2)

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_crash_or_gameover_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    career: CareerManager,
    aircraft_state: str,
    crash_reason: str,
    mouse_pos: tuple[int, int],
    war_engine: WarModeEngine | None = None,
):
    is_water = aircraft_state == "WATER_SINKING"
    is_war = career.is_war_mode
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    surf.fill((6, 18, 34, 175) if is_water else (18, 6, 10, 188))

    box_w, box_h = 560, 315
    box = pygame.Rect((WIDTH - box_w) // 2, (HEIGHT - box_h) // 2 - 15, box_w, box_h)
    border_col = (75, 215, 255, 255) if is_water else ((255, 165, 52, 255) if is_war else (255, 68, 98, 255))
    bg_col = (12, 26, 44, 242) if is_water else (26, 12, 18, 242)
    pygame.draw.rect(surf, bg_col, box, border_radius=14)
    pygame.draw.rect(surf, border_col, box, width=3, border_radius=14)

    if is_war:
        heading = "MISSION FAILED — SHOT DOWN"
        go_txt = font_title.render(heading, True, (255, 92, 72))
        reason_txt = font_md.render(crash_reason or "F-15 EAGLE DESTROYED IN COMBAT", True, (255, 222, 130))
        kills_now = war_engine.kills if war_engine is not None else 0
        score_now = war_engine.score if war_engine is not None else 0
        score_txt = font_lg.render(f"ENEMY JETS DESTROYED: {kills_now}   |   SCORE: {score_now}", True, (245, 248, 255))
        high_txt = font_lg.render(f"BEST HIGHSCORE (KILLS): {career.war_high_score}", True, (255, 205, 85))
        btn_label = "RETRY WAR SORTIE [R / ENTER]"
    else:
        heading = "WATER DITCHING" if is_water else ("AIRCRAFT CRASHED" if career.is_free_flight else "GAME OVER")
        go_txt = font_title.render(heading, True, (110, 230, 255) if is_water else (255, 85, 110))
        reason_txt = font_md.render(crash_reason or career.fail_reason or "FLIGHT ENDED", True, (255, 222, 130))
        score_txt = font_lg.render(f"LANDINGS COMPLETED: {career.flights_completed}", True, (240, 248, 255))
        high_txt = font_lg.render(
            "FREE FLIGHT SANDBOX — INSTANT RESET" if career.is_free_flight else f"HIGH SCORE: {career.high_score}   |   CREDITS: {career.credits}",
            True,
            (115, 235, 255),
        )
        btn_label = "RESET TO RUNWAY [R / ENTER]"

    surf.blit(go_txt, (WIDTH // 2 - go_txt.get_width() // 2, box.y + 24))
    surf.blit(reason_txt, (WIDTH // 2 - reason_txt.get_width() // 2, box.y + 72))
    surf.blit(score_txt, (WIDTH // 2 - score_txt.get_width() // 2, box.y + 118))
    surf.blit(high_txt, (WIDTH // 2 - high_txt.get_width() // 2, box.y + 158))

    retry_rect = get_gameover_retry_rect()
    hov = retry_rect.collidepoint(mouse_pos)
    btn_bg = ((42, 180, 245, 250) if hov else (24, 128, 196, 235)) if is_water else ((255, 68, 118, 250) if hov else (200, 42, 86, 235))
    pygame.draw.rect(surf, btn_bg, retry_rect, border_radius=10)
    btn_txt = font_md.render(btn_label, True, (255, 255, 255))
    surf.blit(btn_txt, (retry_rect.centerx - btn_txt.get_width() // 2, retry_rect.centery - btn_txt.get_height() // 2))

    menu_btn_rect = get_gameover_menu_rect()
    hov_m = menu_btn_rect.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (56, 78, 116, 248) if hov_m else (30, 42, 66, 235), menu_btn_rect, border_radius=10)
    pygame.draw.rect(surf, (130, 220, 255, 245) if hov_m else (90, 118, 158, 210), menu_btn_rect, width=2, border_radius=10)
    m_txt = font_md.render("MAIN MENU [M]", True, (245, 250, 255))
    surf.blit(m_txt, (menu_btn_rect.centerx - m_txt.get_width() // 2, menu_btn_rect.centery - m_txt.get_height() // 2))

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_top_right_status_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    status_vao: moderngl.VertexArray,
    status_tex: moderngl.Texture,
    font_timer: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    career: CareerManager,
    flaps: float,
    airbrake: bool,
    stall_warning: bool,
    aircraft_state: str,
    weather: dict,
    speed_boost: bool,
    mouse_pos: tuple[int, int],
    fps_val: float,
    engine_failed: bool = False,
    war_engine: WarModeEngine | None = None,
    story: StoryManager | None = None,
    dist_to_runway_m: float = 0.0,
):
    c = career.contract
    # Panel height 210 holds status card (166px) + gap (8px) + clickable Boost Bar/Button (36px)
    surf = pygame.Surface((336, 210), pygame.SRCALPHA)
    card_rect = pygame.Rect(0, 0, 336, 166)
    is_combat_card = (career.is_war_mode or (story is not None and story.is_fighter_act)) and war_engine is not None

    if career.is_story_mode and story is not None and story.active and not story.is_fighter_act:
        a_info = story.act_info
        is_fire = story.is_engine_fire_act
        border = (
            (84, 245, 168, 250) if story.campaign_victory
            else ((255, 76, 56, 252) if is_fire else (244, 102, 188, 246))
        )
        bg_c = (32, 12, 12, 228) if is_fire else (22, 12, 28, 224)
        pygame.draw.rect(surf, bg_c, card_rect, border_radius=12)
        pygame.draw.rect(surf, border, card_rect, width=3, border_radius=12)
        hdr_lbl = "CAMPAIGN COMPLETE!" if story.campaign_victory else f"STORY · {a_info['code']} OF 4"
        surf.blit(font_md.render(hdr_lbl, True, (118, 252, 186) if story.campaign_victory else ((255, 118, 86) if is_fire else (255, 142, 216))), (16, 10))
        surf.blit(font_md.render(a_info["short_title"].upper(), True, (248, 250, 255)), (16, 34))
        if is_fire:
            surf.blit(font_sm.render("!! ENGINE 2 FIRE — REDUCED THRUST !!", True, (255, 95, 72)), (16, 60))
        else:
            surf.blit(font_sm.render(f"Aircraft: {a_info['aircraft']}", True, (188, 212, 236)), (16, 60))
        if story.save_toast_timer > 0.0:
            surf.blit(font_sm.render("[SAVED] CHECKPOINT (story_save.json)", True, (110, 248, 175)), (16, 84))
        else:
            surf.blit(font_sm.render(f"Weather: {weather['label']}  |  {fps_val:0.0f} FPS", True, (192, 216, 238)), (16, 84))
    elif is_combat_card:
        hp = max(0.0, min(100.0, war_engine.player_hp))
        hp_ratio = hp / 100.0
        low_hp = hp <= 35.0
        is_story_jet = bool(story is not None and story.is_fighter_act)
        border = (255, 58, 58, 255) if (low_hp or war_engine.damage_flash > 0.1) else ((244, 102, 188, 248) if is_story_jet else (255, 178, 56, 245))
        pygame.draw.rect(surf, (22, 16, 14, 224), card_rect, border_radius=12)
        pygame.draw.rect(surf, border, card_rect, width=3, border_radius=12)
        hdr_combat = (
            f"STORY {story.act_info['code']} · F-15 EAGLE" if is_story_jet else "F-15 ARMOR / HEALTH"
        )
        surf.blit(font_md.render(hdr_combat, True, (255, 105, 95) if low_hp else ((255, 152, 220) if is_story_jet else (255, 198, 95))), (16, 10))
        surf.blit(font_timer.render(f"{int(round(hp))}%", True, (255, 72, 72) if low_hp else (120, 255, 160)), (16, 34))
        hp_col = (255, 55, 55, 255) if low_hp else ((255, 195, 55, 255) if hp < 65.0 else (72, 238, 138, 255))
        pygame.draw.rect(surf, (42, 28, 26, 255), pygame.Rect(16, 86, 304, 15), border_radius=6)
        pygame.draw.rect(surf, hp_col, pygame.Rect(16, 86, int(304 * hp_ratio), 15), border_radius=6)
        alive_e = sum(1 for e in war_engine.enemies if e["state"] == "ALIVE")
        if is_story_jet:
            rem_h = max(0, story.act_target_kills - story.act_kills_done)
            surf.blit(font_sm.render(f"HOSTILES LEFT: {rem_h}/{story.act_target_kills}  |  RADAR: {alive_e}", True, (255, 224, 158)), (16, 112))
        else:
            surf.blit(font_sm.render(f"KILLS: {war_engine.kills}  |  BEST: {career.war_high_score}  |  RED: {alive_e}", True, (255, 232, 170)), (16, 112))
        if low_hp:
            surf.blit(font_md.render("!! CRITICAL HULL DAMAGE !!", True, (255, 72, 72)), (16, 138))
        else:
            surf.blit(font_sm.render(f"[SPACE] 20mm Cannon  |  {fps_val:0.0f} FPS", True, (205, 225, 240)), (16, 140))
    elif career.is_free_flight:
        border = (255, 85, 85, 250) if (aircraft_state == "DAMAGED_SPIRAL" or engine_failed) else (95, 240, 175, 235)
        pygame.draw.rect(surf, (12, 20, 28, 215), card_rect, border_radius=12)
        pygame.draw.rect(surf, border, card_rect, width=2, border_radius=12)
        surf.blit(font_md.render("FREE FLIGHT SANDBOX", True, (115, 245, 185)), (16, 12))
        surf.blit(font_timer.render("OPEN SKY", True, (220, 252, 240)), (16, 36))
        surf.blit(font_sm.render(f"Unlimited Fuel · {fps_val:0.0f} FPS", True, (175, 220, 235)), (16, 88))
    elif c.kind == "MEDICAL":
        lim = max(1.0, career.active_time_limit_s)
        rem = max(0.0, lim - career.flight_timer)
        urgent = rem <= 30.0
        border = (255, 65, 65, 250) if urgent else (255, 175, 55, 240)
        pygame.draw.rect(surf, (16, 14, 24, 215), card_rect, border_radius=12)
        pygame.draw.rect(surf, border, card_rect, width=3, border_radius=12)
        surf.blit(font_md.render("MEDICAL TIME LEFT", True, (255, 120, 110) if urgent else (255, 195, 95)), (16, 10))
        surf.blit(font_timer.render(f"{rem:05.1f}s", True, (255, 75, 75) if urgent else (255, 242, 165)), (16, 34))
        ratio = max(0.0, min(1.0, rem / lim))
        pygame.draw.rect(surf, (40, 36, 52, 255), pygame.Rect(16, 88, 304, 14), border_radius=5)
        pygame.draw.rect(surf, (255, 65, 65, 255) if urgent else (255, 175, 55, 255), pygame.Rect(16, 88, int(304 * ratio), 14), border_radius=5)
    else:
        ratio = max(0.0, min(1.0, career.vip_comfort / 100.0))
        low = ratio <= 0.28
        border = (255, 65, 65, 250) if low else (85, 225, 255, 240)
        pygame.draw.rect(surf, (12, 16, 28, 215), card_rect, border_radius=12)
        pygame.draw.rect(surf, border, card_rect, width=3, border_radius=12)
        surf.blit(font_md.render("VIP COMFORT BAR", True, (255, 100, 100) if low else (115, 230, 255)), (16, 10))
        surf.blit(font_timer.render(f"{int(round(career.vip_comfort))}%", True, (255, 80, 80) if low else (140, 245, 210)), (16, 34))
        bar_col = (255, 65, 65, 255) if low else ((255, 205, 70, 255) if ratio < 0.60 else (80, 235, 165, 255))
        pygame.draw.rect(surf, (35, 42, 62, 255), pygame.Rect(16, 88, 304, 14), border_radius=6)
        pygame.draw.rect(surf, bar_col, pygame.Rect(16, 88, int(304 * ratio), 14), border_radius=6)

    # Weather icon badge in top-right of card
    draw_weather_icon(surf, weather["id"], 304, 34)
    w_lbl = font_sm.render(weather["label"].upper(), True, (220, 236, 255))
    surf.blit(w_lbl, (324 - w_lbl.get_width(), 54))

    if not is_combat_card:
        sys_txt = f"FLAPS: {int(flaps * 100)}% [V]  |  BRAKE: {'ON' if airbrake else 'OFF'} [B]"
        sys_col = (255, 210, 110) if (flaps > 0.0 or airbrake) else (195, 215, 235)
        surf.blit(font_sm.render(sys_txt, True, sys_col), (16, 114))

        if engine_failed or aircraft_state == "LIGHTNING_FALL":
            surf.blit(font_md.render("!! MAYDAY: LIGHTNING FALL !!", True, (255, 75, 75)), (16, 138))
        elif aircraft_state == "DAMAGED_SPIRAL":
            surf.blit(font_md.render("!! MAYDAY: WING DAMAGED !!", True, (255, 75, 75)), (16, 138))
        elif stall_warning:
            surf.blit(font_md.render("!! STALL WARNING !!", True, (255, 75, 75)), (16, 138))
        else:
            surf.blit(font_sm.render(f"Landings: {career.flights_completed}  |  [G] {weather['label']}  |  {fps_val:0.0f} FPS", True, (215, 228, 245)), (16, 140))

    # Boost Control Slot: Unrestricted in Free Flight | Recharging Boost Energy Bar (0..100%) in Career & War Mode!
    btn_local = pygame.Rect(0, 174, 336, 36)
    btn_screen = get_boost_button_rect()
    hov = btn_screen.collidepoint(mouse_pos)
    if career.is_free_flight:
        if speed_boost:
            btn_bg = (22, 165, 225, 245) if hov else (16, 130, 195, 238)
            btn_bd = (130, 245, 255, 255)
            btn_label = ">> 2X BOOST ACTIVE [SHIFT / X] <<"
            txt_col = (255, 255, 255)
        else:
            btn_bg = (30, 44, 68, 235) if hov else (16, 22, 36, 220)
            btn_bd = (105, 195, 255, 235) if hov else (70, 95, 130, 210)
            btn_label = "2X SPEED BOOST: OFF  [SHIFT / X]"
            txt_col = (195, 225, 250)
        pygame.draw.rect(surf, btn_bg, btn_local, border_radius=10)
        pygame.draw.rect(surf, btn_bd, btn_local, width=2, border_radius=10)
        b_txt = font_md.render(btn_label, True, txt_col)
        surf.blit(b_txt, (btn_local.centerx - b_txt.get_width() // 2, btn_local.centery - b_txt.get_height() // 2))
    else:
        b_pct = max(0.0, min(100.0, career.boost_energy))
        b_ratio = b_pct / 100.0
        pygame.draw.rect(surf, (18, 22, 34, 235), btn_local, border_radius=10)
        if career.boost_recharging:
            fill_col = (220, 105, 36, 220)
            bd_col = (255, 145, 65, 250)
            b_lbl = f"RECHARGING BOOST... {int(b_pct)}%"
            t_col = (255, 235, 190)
        elif speed_boost:
            fill_col = (255, 138, 32, 238) if career.is_war_mode else (28, 178, 235, 238)
            bd_col = (255, 230, 115, 255) if career.is_war_mode else (130, 245, 255, 255)
            b_lbl = f">> {'AFTERBURNER' if career.is_war_mode else '2X BOOST'} {int(b_pct)}% <<"
            t_col = (255, 255, 255)
        else:
            fill_col = (46, 178, 120, 210) if b_pct >= 99.0 else (56, 138, 195, 210)
            bd_col = (105, 235, 165, 245) if b_pct >= 99.0 else (105, 195, 255, 235)
            state_tag = "BOOST READY" if b_pct >= 99.0 else f"RECHARGING {int(b_pct)}%"
            b_lbl = f"{state_tag}  [SHIFT]"
            t_col = (235, 252, 245)
        fill_w = max(0, int((btn_local.w - 6) * b_ratio))
        if fill_w > 0:
            pygame.draw.rect(surf, fill_col, pygame.Rect(btn_local.x + 3, btn_local.y + 3, fill_w, btn_local.h - 6), border_radius=7)
        pygame.draw.rect(surf, bd_col, btn_local, width=2, border_radius=10)
        b_txt = font_md.render(b_lbl, True, t_col)
        surf.blit(b_txt, (btn_local.centerx - b_txt.get_width() // 2, btn_local.centery - b_txt.get_height() // 2))

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    status_tex.write(rgba)

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    status_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    status_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def draw_story_hud_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    hud_vao: moderngl.VertexArray,
    hud_tex: moderngl.Texture,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    story: StoryManager,
    dist_m: float,
    ias_kt: float,
    on_ground: bool,
    sim_time: float,
):
    """
    Dedicated Story-Focused Top-Left HUD (368x156) replacing generic sandbox telemetry during Story Mode.
    Displays: Chapter/Act title, live mission objective & progress bar, tactical radio/status line, and compact keys.
    """
    surf = pygame.Surface((368, 156), pygame.SRCALPHA)
    info = story.act_info
    is_fire = story.is_engine_fire_act
    is_jet = story.is_fighter_act
    pulse = 0.5 + 0.5 * math.sin(sim_time * 7.0)

    if story.campaign_victory:
        bg_c = (12, 26, 22, 224)
        acc = (88, 245, 172)
    elif is_fire:
        bg_c = (28, 12, 14, 228)
        acc = (255, int(92 + 52 * pulse), 68)
    elif is_jet:
        bg_c = (24, 16, 14, 226)
        acc = (255, 186, 68)
    else:
        bg_c = (18, 12, 28, 222)
        acc = (242, 108, 198)

    pygame.draw.rect(surf, bg_c, surf.get_rect(), border_radius=10)
    pygame.draw.rect(surf, (*acc, 242), surf.get_rect(), width=2, border_radius=10)
    pygame.draw.rect(surf, (*acc, 235), pygame.Rect(10, 8, 348, 3), border_radius=2)

    # 1) Chapter / Act Title
    ch_title = info["hud_title"][:39]
    surf.blit(font_md.render(ch_title, True, acc), (10, 16))

    # 2) Current Story Objective & Live Progress
    obj_str = story.get_objective_status(dist_m=dist_m, ias_kt=ias_kt, on_ground=on_ground)
    surf.blit(font_sm.render(obj_str[:46], True, (246, 250, 255)), (10, 42))

    # Compact visual mission progress bar
    bar_r = pygame.Rect(10, 64, 348, 10)
    pygame.draw.rect(surf, (32, 30, 44, 235), bar_r, border_radius=5)
    if story.campaign_victory:
        prog = 1.0
    elif story.current_act == 1:
        prog = max(0.05, min(1.0, 1.0 - dist_m / 4800.0))
    elif story.current_act == 2:
        if on_ground:
            prog = max(0.75, min(1.0, 1.0 - max(0.0, ias_kt - 15.0) / 140.0))
        else:
            prog = max(0.06, min(0.75, (1.0 - dist_m / 3600.0) * 0.75))
    else:
        prog = max(0.0, min(1.0, story.act_kills_done / max(1, story.act_target_kills)))
    fw = max(6, int(round((bar_r.w - 4) * prog)))
    pygame.draw.rect(surf, (*acc, 245), pygame.Rect(bar_r.x + 2, bar_r.y + 2, fw, bar_r.h - 4), border_radius=4)

    # 3) Live Tactical Radio / Story Status Line
    if story.save_toast_timer > 0.0:
        st_txt = "[SAVED] CHECKPOINT AUTO-SAVED"
        st_col = (118, 252, 182)
    else:
        st_txt = story.comms_line[:47]
        st_col = (255, 132, 96) if is_fire else (255, 224, 152)
    surf.blit(font_sm.render(st_txt, True, st_col), (10, 84))

    # Secondary situational line (compact narrative aid — no sandbox bloat!)
    if is_fire:
        sub_txt = f"RUNWAY 05 APPROACH · IAS {int(round(ias_kt))} kt (STOP < 15)"
    elif is_jet:
        sub_txt = f"F-15 EAGLE · {info['short_title'].upper()} · TARGETS LOCKED"
    elif story.campaign_victory:
        sub_txt = "ALL 4 ACTS CLEARED · PRESS [M] FOR MAIN MENU"
    else:
        sub_txt = "FLIGHT 7500 · FOLLOW CYAN GUIDE CHEVRONS"
    surf.blit(font_sm.render(sub_txt[:47], True, (186, 214, 240)), (10, 106))

    # 4) Compact key hints
    keys_hint = (
        "[SPACE] Guns · [SHIFT] Boost · [C] Cam · [M] Menu"
        if is_jet
        else "[C] Cam · [V] Flaps · [B] Brake · [M] Menu"
    )
    surf.blit(font_sm.render(keys_hint, True, (150, 166, 194)), (10, 130))

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    hud_tex.write(rgba)
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    hud_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    hud_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def draw_cutscene2_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cs_t: float,
    cs_dur: float,
    mouse_pos: tuple[int, int],
):
    """
    Cutscene 2 ("Pilot Down & Engine Failure") cinematic letterbox, red/amber emergency alert vignette,
    and timed tactical radio subtitles rendered over the live 3D aircraft/engine-fire scene (no 3D people!).
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(cs_t * 10.0)

    # Subtle red/amber cockpit warning edge tint (strongest when engine fire erupts at t >= 2.6s)
    warn_str = min(1.0, max(0.0, (cs_t - 1.2) / 1.8))
    if warn_str > 0.01:
        edge_a = int(round((28 + 38 * pulse) * warn_str))
        pygame.draw.rect(surf, (220, 38, 24, edge_a), pygame.Rect(0, 74, WIDTH, HEIGHT - 168), width=22)

    # Cinema letterbox bars
    pygame.draw.rect(surf, (4, 5, 10, 248), pygame.Rect(0, 0, WIDTH, 74))
    pygame.draw.rect(surf, (4, 5, 10, 248), pygame.Rect(0, HEIGHT - 104, WIDTH, 104))
    pygame.draw.rect(surf, (255, 86, 64, int(140 + 90 * pulse)), pygame.Rect(0, 73, WIDTH, 2))
    pygame.draw.rect(surf, (255, 86, 64, int(140 + 90 * pulse)), pygame.Rect(0, HEIGHT - 105, WIDTH, 2))

    # Top-left Cutscene header + Master Caution indicator
    hdr = font_md.render("CUTSCENE II  //  FLIGHT 7500 — PILOT DOWN & ENGINE FAILURE", True, (255, 152, 118))
    surf.blit(hdr, (34, 26))
    if cs_t >= 2.2:
        mc = font_md.render("!! MASTER WARNING: ENGINE 2 FIRE !!", True, (255, int(68 + 60 * pulse), 58))
        surf.blit(mc, (WIDTH - mc.get_width() - 34, 26))

    # Timed Radio Subtitles synced directly with cs2_copilot.wav (4.62s) & cs2_player.wav (3.22s)
    if cs_t < 5.0:
        spk, spk_col = "CO-PILOT / CABIN COMMS", (255, 118, 96)
        sub1 = "MAYDAY, MAYDAY! The captain is hit! Number two engine just blew—we're losing altitude!"
        sub2 = "Smoke and flames erupting from Engine 2 — Flight 7500 declaring emergency!"
    else:
        spk, spk_col = "PASSENGER-PILOT (PLAYER)", (112, 236, 255)
        sub1 = "Move aside—I'm a licensed pilot! I've got the yoke, hold on!"
        sub2 = "Cairo Tower, roll fire trucks & ambulances to Runway 05 — bringing her down now!"

    sp_lbl = font_md.render(f"[{spk}]", True, spk_col)
    s1_lbl = font_lg.render(sub1, True, (248, 250, 255))
    s2_lbl = font_sm.render(sub2, True, (206, 220, 238))
    surf.blit(sp_lbl, (WIDTH // 2 - sp_lbl.get_width() // 2, HEIGHT - 94))
    surf.blit(s1_lbl, (WIDTH // 2 - s1_lbl.get_width() // 2, HEIGHT - 68))
    surf.blit(s2_lbl, (WIDTH // 2 - s2_lbl.get_width() // 2, HEIGHT - 38))

    # Smooth fade-in / fade-out transitions
    if cs_t < 0.45:
        fade_a = int(round((1.0 - cs_t / 0.45) * 255))
        surf.fill((0, 0, 0, fade_a), special_flags=pygame.BLEND_RGBA_MAX)
    elif cs_t > cs_dur - 0.55:
        fade_a = int(round(min(1.0, (cs_t - (cs_dur - 0.55)) / 0.55) * 255))
        surf.fill((0, 0, 0, fade_a), special_flags=pygame.BLEND_RGBA_MAX)

    # Bottom-right Skip button
    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (68, 24, 34, 232) if hov else (22, 16, 26, 195), sk, border_radius=8)
    pygame.draw.rect(surf, (255, 128, 108, 235) if hov else (164, 112, 128, 185), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (248, 234, 240))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)



def draw_cutscene3_medal_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cs_t: float,
    cs_dur: float,
    mouse_pos: tuple[int, int],
):
    """
    Cutscene 3 ("National Medal of Valor"): Rendered over the live 3D camera orbiting the stopped
    smoking airliner & flashing Police / Ambulance / Fire Trucks on Cairo Runway 05.
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(cs_t * 5.0)
    # Cinema letterbox bars
    pygame.draw.rect(surf, (6, 8, 14, 245), pygame.Rect(0, 0, WIDTH, 74))
    pygame.draw.rect(surf, (6, 8, 14, 245), pygame.Rect(0, HEIGHT - 104, WIDTH, 104))
    pygame.draw.rect(surf, (255, 208, 86, 210), pygame.Rect(0, 73, WIDTH, 2))
    pygame.draw.rect(surf, (255, 208, 86, 210), pygame.Rect(0, HEIGHT - 105, WIDTH, 2))

    hdr = font_md.render("CUTSCENE III  //  NATIONAL MEDAL OF VALOR CEREMONY", True, (255, 216, 112))
    surf.blit(hdr, (34, 26))

    # Sleek Medal of Valor commendation plaque docked cleanly on right side so stopped plane & emergency trucks stay visible!
    card = pygame.Rect(WIDTH - 414, 106, 376, 274)
    pygame.draw.rect(surf, (14, 16, 26, 224), card, border_radius=16)
    pygame.draw.rect(surf, (255, 208, 86, int(190 + 60 * pulse)), card, width=2, border_radius=16)

    # Drawn gold Medal of Valor ribbon + star emblem
    mx, my = card.centerx, card.y + 84
    pygame.draw.polygon(surf, (24, 62, 138, 240), [(mx - 26, card.y + 22), (mx + 26, card.y + 22), (mx + 18, my - 16), (mx - 18, my - 16)])
    pygame.draw.rect(surf, (255, 206, 72, 235), pygame.Rect(mx - 4, card.y + 22, 8, my - 38 - card.y))
    pygame.draw.circle(surf, (255, 204, 64, int(55 + 45 * pulse)), (mx, my), 44)
    pygame.draw.circle(surf, (218, 162, 34, 255), (mx, my), 34)
    pygame.draw.circle(surf, (255, 222, 102, 255), (mx, my), 29, width=2)
    star_pts = _star_polygon(mx, my, 21, 9)
    pygame.draw.polygon(surf, (255, 248, 210, 255), star_pts)

    t1 = font_lg.render("NATIONAL MEDAL OF VALOR", True, (255, 224, 118))
    t2 = font_sm.render("AWARDED FOR SAVING FLIGHT 7500", True, (232, 242, 255))
    t3 = font_sm.render("186 PASSENGERS & CREW RESCUED", True, (132, 248, 186))
    t4 = font_sm.render("AIR FORCE COMMAND TAKES NOTICE...", True, (255, 178, 96))
    surf.blit(t1, (card.centerx - t1.get_width() // 2, card.y + 134))
    surf.blit(t2, (card.centerx - t2.get_width() // 2, card.y + 168))
    surf.blit(t3, (card.centerx - t3.get_width() // 2, card.y + 196))
    surf.blit(t4, (card.centerx - t4.get_width() // 2, card.y + 232))

    # Synced ceremony narration subtitles
    sp = font_md.render("[NATIONAL AVIATION HONOR GUARD]", True, (255, 218, 108))
    s1 = font_lg.render("For extraordinary heroism and saving every soul aboard Flight 7500,", True, (248, 250, 255))
    s2 = font_sm.render("we honor you with the National Medal of Valor.", True, (212, 226, 244))
    surf.blit(sp, (WIDTH // 2 - sp.get_width() // 2, HEIGHT - 94))
    surf.blit(s1, (WIDTH // 2 - s1.get_width() // 2, HEIGHT - 68))
    surf.blit(s2, (WIDTH // 2 - s2.get_width() // 2, HEIGHT - 38))

    if cs_t < 0.45:
        surf.fill((0, 0, 0, int(round((1.0 - cs_t / 0.45) * 255))), special_flags=pygame.BLEND_RGBA_MAX)
    elif cs_t > cs_dur - 0.55:
        surf.fill((0, 0, 0, int(round(min(1.0, (cs_t - (cs_dur - 0.55)) / 0.55) * 255))), special_flags=pygame.BLEND_RGBA_MAX)

    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (58, 48, 20, 232) if hov else (22, 20, 16, 195), sk, border_radius=8)
    pygame.draw.rect(surf, (255, 214, 96, 235) if hov else (164, 140, 82, 185), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (255, 246, 216))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


# Pure-Python Arabic Contextual Shaper (Presentation Forms-B) + RTL Visual Reorderer
# Ensures crisp, connected right-to-left Arabic subtitles in Pygame/OpenGL with zero external packages!
_ARABIC_FORMS: dict[str, tuple[str, str, str, str]] = {
    "\u0621": ("\uFE80", "\uFE80", "\uFE80", "\uFE80"),  # ء
    "\u0622": ("\uFE81", "\uFE82", "\uFE81", "\uFE82"),  # آ
    "\u0623": ("\uFE83", "\uFE84", "\uFE83", "\uFE84"),  # أ
    "\u0624": ("\uFE85", "\uFE86", "\uFE85", "\uFE86"),  # ؤ
    "\u0625": ("\uFE87", "\uFE88", "\uFE87", "\uFE88"),  # إ
    "\u0626": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),  # ئ
    "\u0627": ("\uFE8D", "\uFE8E", "\uFE8D", "\uFE8E"),  # ا
    "\u0628": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),  # ب
    "\u0629": ("\uFE93", "\uFE94", "\uFE93", "\uFE94"),  # ة
    "\u062A": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),  # ت
    "\u062B": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),  # ث
    "\u062C": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),  # ج
    "\u062D": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),  # ح
    "\u062E": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),  # خ
    "\u062F": ("\uFEA9", "\uFEAA", "\uFEA9", "\uFEAA"),  # د
    "\u0630": ("\uFEAB", "\uFEAC", "\uFEAB", "\uFEAC"),  # ذ
    "\u0631": ("\uFEAD", "\uFEAE", "\uFEAD", "\uFEAE"),  # ر
    "\u0632": ("\uFEAF", "\uFEB0", "\uFEAF", "\uFEB0"),  # ز
    "\u0633": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),  # س
    "\u0634": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),  # ش
    "\u0635": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),  # ص
    "\u0636": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),  # ض
    "\u0637": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),  # ط
    "\u0638": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),  # ظ
    "\u0639": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),  # ع
    "\u063A": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),  # غ
    "\u0641": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),  # ف
    "\u0642": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),  # ق
    "\u0643": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),  # ك
    "\u0644": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),  # ل
    "\u0645": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),  # م
    "\u0646": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),  # ن
    "\u0647": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),  # ه
    "\u0648": ("\uFEED", "\uFEEE", "\uFEED", "\uFEEE"),  # و
    "\u0649": ("\uFEEF", "\uFEF0", "\uFEEF", "\uFEF0"),  # ى
    "\u064A": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),  # ي
}
_ARABIC_RIGHT_ONLY = set("\u0621\u0622\u0623\u0624\u0625\u0627\u0629\u062F\u0630\u0631\u0632\u0648\u0649")
_LAM_ALEF_LIGS = {
    "\u0622": ("\uFEF5", "\uFEF6"),  # لآ
    "\u0623": ("\uFEF7", "\uFEF8"),  # لأ
    "\u0625": ("\uFEF9", "\uFEFA"),  # لإ
    "\u0627": ("\uFEFB", "\uFEFC"),  # لا
}
_ARABIC_FONT_CACHE: dict[tuple[int, bool], pygame.font.Font] = {}


def _get_arabic_font(size: int, bold: bool = True) -> pygame.font.Font:
    key = (int(size), bool(bold))
    if key in _ARABIC_FONT_CACHE:
        return _ARABIC_FONT_CACHE[key]
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    cands = ("tahomabd.ttf", "arialbd.ttf", "segoeuib.ttf", "tahoma.ttf", "arial.ttf") if bold else ("tahoma.ttf", "arial.ttf", "segoeui.ttf")
    fnt = None
    for fn in cands:
        fp = os.path.join(win_fonts, fn)
        if os.path.isfile(fp):
            try:
                fnt = pygame.font.Font(fp, int(size))
                break
            except Exception:
                pass
    if fnt is None:
        fnt = pygame.font.SysFont("tahoma", int(size), bold=bold)
    _ARABIC_FONT_CACHE[key] = fnt
    return fnt


def shape_arabic_rtl(text: str) -> str:
    """Shapes Arabic contextual glyphs (incl. Lam-Alef ligatures) and reverses into visual RTL order."""
    out_chars: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch not in _ARABIC_FORMS:
            out_chars.append(ch)
            i += 1
            continue
        prev_ch = text[i - 1] if i > 0 else ""
        conn_prev = (prev_ch in _ARABIC_FORMS) and (prev_ch not in _ARABIC_RIGHT_ONLY)
        # Check Lam-Alef ligature
        if ch == "\u0644" and (i + 1) < n and text[i + 1] in _LAM_ALEF_LIGS:
            iso_l, fin_l = _LAM_ALEF_LIGS[text[i + 1]]
            out_chars.append(fin_l if conn_prev else iso_l)
            i += 2
            continue
        next_ch = text[i + 1] if (i + 1) < n else ""
        conn_next = (next_ch in _ARABIC_FORMS) and (ch not in _ARABIC_RIGHT_ONLY)
        iso_f, fin_f, ini_f, med_f = _ARABIC_FORMS[ch]
        if conn_prev and conn_next:
            out_chars.append(med_f)
        elif conn_prev:
            out_chars.append(fin_f)
        elif conn_next:
            out_chars.append(ini_f)
        else:
            out_chars.append(iso_f)
        i += 1
    return "".join(reversed(out_chars))


def draw_cutscene4_briefing_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cs_t: float,
    cs_dur: float,
    mouse_pos: tuple[int, int],
):
    """
    30-Second Covert Espionage Briefing Cutscene (right before mounting the F-15 Eagle):
      - Plays rec.mp3 (30.15s) + ducked Raafat Al-Haggan theme fading smoothly at the end
      - Translucent cinema framing over live 3D pre-dawn F-15 Eagle, Cairo & Nile sweeps
      - Synchronized shaped RTL Arabic cinema subtitles + classified radar/comms HUD!
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(cs_t * 5.0)

    # Subtle classified espionage edge vignette (preserves full 3D pre-dawn F-15 & Cairo visuals in center!)
    pygame.draw.rect(surf, (4, 10, 14, 72), pygame.Rect(0, 64, WIDTH, HEIGHT - 178))

    # Sleek cinema letterbox bars
    pygame.draw.rect(surf, (4, 8, 12, 246), pygame.Rect(0, 0, WIDTH, 64))
    pygame.draw.rect(surf, (4, 8, 12, 248), pygame.Rect(0, HEIGHT - 114, WIDTH, 114))
    pygame.draw.rect(surf, (58, 224, 188, 215), pygame.Rect(0, 63, WIDTH, 2))
    pygame.draw.rect(surf, (238, 188, 86, 215), pygame.Rect(0, HEIGHT - 115, WIDTH, 2))

    # Top header + live elapsed mission timer (00:XX / 00:30)
    surf.blit(font_lg.render("CLASSIFIED BRIEFING  //  DAWN INTERCEPT", True, (92, 248, 212)), (32, 20))
    elap_s = min(int(cs_t), int(cs_dur))
    tot_s = int(cs_dur)
    rec_dot_a = int(145 + 110 * abs(math.sin(cs_t * 4.5)))
    cls_t = font_md.render(f"TOP SECRET  ·  00:{elap_s:02d} / 00:{tot_s:02d}", True, (255, 198, 108))
    cls_x = WIDTH - cls_t.get_width() - 32
    pygame.draw.circle(surf, (255, 74, 62, rec_dot_a), (cls_x - 16, 32), 6)
    surf.blit(cls_t, (cls_x, 22))

    # Compact translucent Classified Radar & Spy Target card docked on right side (never blocks center F-15!)
    card = pygame.Rect(WIDTH - 318, 82, 286, 316)
    pygame.draw.rect(surf, (6, 18, 22, 188), card, border_radius=12)
    pygame.draw.rect(surf, (58, 218, 188, 200), card, width=2, border_radius=12)
    surf.blit(font_sm.render("INTERCEPT CORRIDOR · PRE-DAWN", True, (112, 244, 216)), (card.x + 14, card.y + 10))

    rcx, rcy, rr = card.centerx, card.y + 118, 84
    pygame.draw.circle(surf, (4, 24, 28, 200), (rcx, rcy), rr)
    for ring_r in (rr, int(rr * 0.66), int(rr * 0.34)):
        pygame.draw.circle(surf, (42, 178, 152, 150), (rcx, rcy), ring_r, width=1)
    pygame.draw.line(surf, (38, 148, 132, 110), (rcx - rr, rcy), (rcx + rr, rcy), 1)
    pygame.draw.line(surf, (38, 148, 132, 110), (rcx, rcy - rr), (rcx, rcy + rr), 1)

    ang_s = cs_t * 1.45
    for ti in range(8):
        a_tr = ang_s - ti * 0.06
        ex = int(rcx + math.cos(a_tr) * rr)
        ey = int(rcy + math.sin(a_tr) * rr)
        pygame.draw.line(surf, (72, 255, 205, max(16, 170 - ti * 20)), (rcx, rcy), (ex, ey), 2)

    r_pts = [(rcx - 42, rcy + 46), (rcx - 10, rcy + 14), (rcx + 26, rcy - 12), (rcx + 14, rcy - 48)]
    prog_u = min(1.0, cs_t / 18.0)
    for pi in range(len(r_pts) - 1):
        seg_u = max(0.0, min(1.0, prog_u * 3.0 - pi))
        if seg_u > 0.0:
            x0, y0 = r_pts[pi]
            x1, y1 = r_pts[pi + 1]
            pygame.draw.line(surf, (92, 245, 255, 225), (x0, y0), (int(x0 + (x1 - x0) * seg_u), int(y0 + (y1 - y0) * seg_u)), 2)
    for px_w, py_w in r_pts:
        pygame.draw.circle(surf, (130, 255, 224, 245), (px_w, py_w), 4)

    # Pulsing hostile spy target blip
    sx_b, sy_b = rcx + 42, rcy - 50
    rp = int(6 + 8 * ((cs_t * 1.3) % 1.0))
    pygame.draw.circle(surf, (255, 72, 72, 175), (sx_b, sy_b), rp, width=2)
    pygame.draw.polygon(surf, (255, 72, 72, 255), [(sx_b, sy_b - 5), (sx_b + 5, sy_b), (sx_b, sy_b + 5), (sx_b - 5, sy_b)])

    # Compact dossier fields + live audio waveform
    d_rows = [
        ("ASSET:", "F-15 EAGLE · CAIRO BASE", (255, 214, 112)),
        ("WINDOW:", "TOMORROW AT DAWN", (118, 242, 255)),
        ("TARGET:", "HIGH-VALUE SPY INTERCEPT", (255, 112, 92)),
    ]
    for ri, (dk, dv, dc) in enumerate(d_rows):
        ry = card.y + 214 + ri * 20
        surf.blit(font_sm.render(f"{dk} {dv}", True, dc), (card.x + 14, ry))

    wf_r = pygame.Rect(card.x + 14, card.bottom - 36, card.w - 28, 24)
    pygame.draw.rect(surf, (4, 12, 16, 220), wf_r, border_radius=6)
    for wi in range(28):
        bx = wf_r.x + 7 + wi * 9
        amp = abs(math.sin(cs_t * 9.5 + wi * 0.55) * math.cos(cs_t * 3.1 - wi * 0.30))
        bh = max(3, int(amp * 18))
        pygame.draw.rect(surf, (78, 248, 208, 225), pygame.Rect(bx, wf_r.centery - bh // 2, 5, bh), border_radius=2)

    # Synchronized Cinema Arabic Subtitles (properly shaped RTL!) across the 30-second rec.mp3 briefing
    ar_font_lg = _get_arabic_font(26, bold=True)
    ar_font_md = _get_arabic_font(22, bold=True)
    if cs_t < 11.2:
        spk_lbl = "ENCRYPTED BRIEFING  ·  01 / 03"
        ar_l1 = "احنا محتاجين شخص بشجاعتك ويكون متمكن جدا ف سواقه الطيارات"
        ar_l2 = "محتاجينك في مهمه سريه"
    elif cs_t < 20.8:
        spk_lbl = "ENCRYPTED BRIEFING  ·  02 / 03"
        ar_l1 = "انت هتقبض على اكبر جاسوس اسرائيلي"
        ar_l2 = ""
    else:
        spk_lbl = "ENCRYPTED BRIEFING  ·  03 / 03"
        ar_l1 = "هتتحرك بكره الفجر بطيارتك ولازم توقفه قبل ما يوصل"
        ar_l2 = ""

    sp = font_sm.render(spk_lbl, True, (255, 204, 102))
    surf.blit(sp, (WIDTH // 2 - sp.get_width() // 2, HEIGHT - 106))

    if ar_l2:
        s1 = ar_font_md.render(shape_arabic_rtl(ar_l1), True, (255, 250, 236))
        s2 = ar_font_md.render(shape_arabic_rtl(ar_l2), True, (255, 218, 128))
        surf.blit(s1, (WIDTH // 2 - s1.get_width() // 2, HEIGHT - 82))
        surf.blit(s2, (WIDTH // 2 - s2.get_width() // 2, HEIGHT - 48))
    else:
        s1 = ar_font_lg.render(shape_arabic_rtl(ar_l1), True, (255, 248, 228))
        surf.blit(s1, (WIDTH // 2 - s1.get_width() // 2, HEIGHT - 72))

    # Subtle bottom progress hairline across the 30s briefing
    p_ratio = max(0.0, min(1.0, cs_t / max(0.1, cs_dur)))
    pygame.draw.rect(surf, (255, 198, 92, 225), pygame.Rect(0, HEIGHT - 4, int(WIDTH * p_ratio), 4))

    # Smooth cinema fade-in (0..1.2s) & pre-launch fade-out (final 1.5s)
    fade_alpha = 0
    if cs_t < 1.2:
        u = 1.0 - (cs_t / 1.2)
        fade_alpha = int(255 * (u * u))
    elif cs_t > (cs_dur - 1.5):
        u = min(1.0, (cs_t - (cs_dur - 1.5)) / 1.5)
        fade_alpha = int(255 * (u * u))
    if fade_alpha > 0:
        f_ov = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        f_ov.fill((0, 0, 0, fade_alpha))
        surf.blit(f_ov, (0, 0))

    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (22, 68, 66, 232) if hov else (10, 28, 30, 195), sk, border_radius=8)
    pygame.draw.rect(surf, (92, 248, 218, 235) if hov else (68, 168, 152, 185), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (230, 255, 248))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_cutscene_takeoff_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cs_t: float,
    cs_dur: float,
    mouse_pos: tuple[int, int],
):
    """
    Cinematic Fighter-Jet Takeoff Cutscene right before riding the F-15 Eagle,
    scored with Omar Khairat ('افتتاحية مصرية - عمر خيرت.mp3').
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    pygame.draw.rect(surf, (4, 6, 12, 244), pygame.Rect(0, 0, WIDTH, 68))
    pygame.draw.rect(surf, (4, 6, 12, 244), pygame.Rect(0, HEIGHT - 94, WIDTH, 94))
    pygame.draw.rect(surf, (255, 198, 92, 225), pygame.Rect(0, 67, WIDTH, 2))
    pygame.draw.rect(surf, (255, 198, 92, 225), pygame.Rect(0, HEIGHT - 95, WIDTH, 2))

    surf.blit(font_md.render("ACT III  //  DAWN SCRAMBLE — F-15 EAGLE LAUNCH", True, (255, 214, 118)), (32, 24))
    surf.blit(font_sm.render("CAIRO AIR BASE  ·  RUNWAY 05  ·  06:00 HRS", True, (176, 212, 238)), (WIDTH - 510, 28))

    if cs_t < 3.6:
        tag = "STAGE 01  ·  FULL AFTERBURNER ROLL"
        line = "Cleared for immediate dawn scramble — full military thrust on Runway 05."
    elif cs_t < 6.8:
        tag = "STAGE 02  ·  ROTATION & LIFTOFF"
        line = "V-Rotate achieved — F-15 Eagle airborne over Cairo."
    elif cs_t < 9.6:
        tag = "STAGE 03  ·  INTERCEPT CLIMB-OUT"
        line = "Climbing to intercept altitude — locking heading toward hostile sector."
    else:
        tag = "STAGE 04  ·  ENGAGEMENT CORRIDOR"
        line = "All systems green — closing on the enemy squadron."

    t_lbl = font_sm.render(tag, True, (118, 242, 255))
    t_msg = font_lg.render(line, True, (252, 248, 238))
    surf.blit(t_lbl, (WIDTH // 2 - t_lbl.get_width() // 2, HEIGHT - 82))
    surf.blit(t_msg, (WIDTH // 2 - t_msg.get_width() // 2, HEIGHT - 54))

    p_ratio = max(0.0, min(1.0, cs_t / max(0.1, cs_dur)))
    pygame.draw.rect(surf, (255, 204, 102, 225), pygame.Rect(0, HEIGHT - 4, int(WIDTH * p_ratio), 4))

    fade_alpha = 0
    if cs_t < 1.0:
        u = 1.0 - (cs_t / 1.0)
        fade_alpha = int(255 * (u * u))
    elif cs_t > (cs_dur - 1.0):
        u = min(1.0, (cs_t - (cs_dur - 1.0)) / 1.0)
        fade_alpha = int(255 * (u * u))
    if fade_alpha > 0:
        f_ov = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        f_ov.fill((0, 0, 0, fade_alpha))
        surf.blit(f_ov, (0, 0))

    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (58, 44, 18, 232) if hov else (20, 18, 14, 195), sk, border_radius=8)
    pygame.draw.rect(surf, (255, 212, 118, 235) if hov else (178, 148, 86, 185), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (255, 248, 226))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_boss_approach_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cs_t: float,
    cs_dur: float,
    dist_km: float,
    mouse_pos: tuple[int, int],
):
    """
    Smooth Cinematic Approach into the Final Boss Encounter — frames the F-15 closing on
    BOSS-IRON-1 & its 4 armoring escort jets with zero checkpoint grind or abrupt teleport!
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    # Smoothly retract cinema bars in final 1.2s for a seamless handoff into live combat HUD!
    bar_u = 1.0 if cs_t < (cs_dur - 1.2) else max(0.0, (cs_dur - cs_t) / 1.2)
    bar_s = bar_u * bar_u * (3.0 - 2.0 * bar_u)
    top_h = int(round(64 * bar_s))
    bot_h = int(round(90 * bar_s))
    if top_h > 2:
        pygame.draw.rect(surf, (6, 6, 12, 236), pygame.Rect(0, 0, WIDTH, top_h))
        pygame.draw.rect(surf, (255, 96, 72, 225), pygame.Rect(0, top_h - 2, WIDTH, 2))
    if bot_h > 2:
        pygame.draw.rect(surf, (6, 6, 12, 236), pygame.Rect(0, HEIGHT - bot_h, WIDTH, bot_h))
        pygame.draw.rect(surf, (255, 96, 72, 225), pygame.Rect(0, HEIGHT - bot_h, WIDTH, 2))

    if bar_s > 0.35:
        surf.blit(font_md.render("ACT IV  //  FINAL INTERCEPT APPROACH", True, (255, 134, 102)), (32, 22))
        d_txt = font_md.render(f"TARGET RANGE: {max(0.1, dist_km):.1f} km", True, (118, 242, 255))
        surf.blit(d_txt, (WIDTH - 490, 22))

        if cs_t < 3.2:
            sub1 = "OVERLORD: HOSTILE BOSS SQUADRON DETECTED DEAD AHEAD!"
            sub2 = "4 Armoring Escort Jets shielding BOSS-IRON-1 — closing at full speed."
        elif cs_t < 6.0:
            sub1 = "VISUAL CONTACT — BOSS-IRON-1 & ESCORTS IN SIGHT!"
            sub2 = "Destroy all 4 red armoring escorts first to strip the Boss Shield."
        else:
            sub1 = "ARRIVING AT COMBAT ZONE — WEAPONS FREE!"
            sub2 = "Engaging Boss Squadron — hold [SPACE] for 20mm Vulcan Cannon!"

        l1 = font_lg.render(sub1, True, (255, 244, 236))
        l2 = font_sm.render(sub2, True, (214, 224, 242))
        surf.blit(l1, (WIDTH // 2 - l1.get_width() // 2, HEIGHT - 76))
        surf.blit(l2, (WIDTH // 2 - l2.get_width() // 2, HEIGHT - 42))

    if cs_t < 0.85:
        u = 1.0 - (cs_t / 0.85)
        f_ov = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        f_ov.fill((0, 0, 0, int(255 * u * u)))
        surf.blit(f_ov, (0, 0))

    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (64, 24, 22, 230) if hov else (22, 14, 16, 195), sk, border_radius=8)
    pygame.draw.rect(surf, (255, 118, 92, 235) if hov else (168, 98, 86, 185), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (255, 238, 232))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_boss_health_bar_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    banner_vao: moderngl.VertexArray,
    banner_tex: moderngl.Texture,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    boss_hp: float,
    boss_max_hp: float,
    shield_active: bool,
    escorts_left: int,
    sim_time: float,
):
    """Prominent top-center Boss Health Bar & Armor Shield indicator for Story Mode Act 4 Boss Fight."""
    surf = pygame.Surface((500, 128), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(sim_time * 7.5)
    box = pygame.Rect(14, 6, 472, 74)
    if shield_active:
        bg_c = (10, 24, 38, 230)
        bd_c = (78, 224, 255, int(195 + 55 * pulse))
        esc_done = max(0, 4 - int(escorts_left))
        hdr = f"BOSS JET: IRON SHIELD  ·  SHIELD ACTIVE ({escorts_left} ESCORTS LEFT)"
        hdr_c = (112, 238, 255)
        bar_c = (56, 198, 255, 240)
        sub_s = f"DESTROY ESCORT JETS ({esc_done}/4) TO DROP BOSS SHIELD!"
    else:
        bg_c = (34, 10, 16, 236)
        bd_c = (255, 74, 74, int(195 + 55 * pulse))
        bpct = int(round(100.0 * max(0.0, boss_hp) / max(1.0, boss_max_hp)))
        hdr = f"BOSS JET: IRON SHIELD COMMANDER  ·  {bpct}% HP"
        hdr_c = (255, 118, 102)
        bar_c = (255, 62, 62, 248)
        sub_s = "SHIELD STRIPPED! FULL DAMAGE TO BOSS — FINISH HIM!"

    pygame.draw.rect(surf, bg_c, box, border_radius=11)
    pygame.draw.rect(surf, bd_c, box, width=2, border_radius=11)
    ht = font_sm.render(hdr, True, hdr_c)
    surf.blit(ht, (box.centerx - ht.get_width() // 2, box.y + 8))

    bar = pygame.Rect(box.x + 18, box.y + 30, box.w - 36, 16)
    pygame.draw.rect(surf, (24, 18, 28, 245), bar, border_radius=6)
    ratio = max(0.0, min(1.0, boss_hp / max(1.0, boss_max_hp)))
    fw = max(0, int(round((bar.w - 4) * ratio)))
    if fw > 0:
        pygame.draw.rect(surf, bar_c, pygame.Rect(bar.x + 2, bar.y + 2, fw, bar.h - 4), border_radius=5)
    pygame.draw.rect(surf, bd_c, bar, width=1, border_radius=6)

    st = font_sm.render(sub_s, True, (246, 240, 224))
    surf.blit(st, (box.centerx - st.get_width() // 2, box.y + 52))

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    banner_tex.write(rgba)
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    banner_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    banner_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def draw_cutscene5_sacrifice_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cs_t: float,
    cs_dur: float,
    mouse_pos: tuple[int, int],
    ram_impact_t: float = 16.84,
):
    """
    Cutscene 5 ("Rocket Hit, Final Call, Sacrifice Ram & Mid-Air Explosion"):
      0.0s..2.2s:         Hostile rocket strikes player F-15 engine
      2.2s..ram_impact_t: Pilot delivers final call (`tad7ya.mp3`) while steering burning F-15 into Boss Jet
      ram_impact_t..end:  Blinding mid-air collision fireball destroying both jets -> fade to black -> Funeral Scene!
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    pygame.draw.rect(surf, (4, 4, 8, 248), pygame.Rect(0, 0, WIDTH, 74))
    pygame.draw.rect(surf, (4, 4, 8, 248), pygame.Rect(0, HEIGHT - 104, WIDTH, 104))
    pygame.draw.rect(surf, (255, 92, 54, 225), pygame.Rect(0, 73, WIDTH, 2))
    pygame.draw.rect(surf, (255, 92, 54, 225), pygame.Rect(0, HEIGHT - 105, WIDTH, 2))

    surf.blit(font_md.render("FINALE  //  THE FINAL SACRIFICE", True, (255, 168, 108)), (34, 26))

    if cs_t < 2.2:
        spk, spk_col = "WARNING SYSTEM", (255, 78, 64)
        s1 = "MISSILE IMPACT! PORT & STARBOARD ENGINES CRITICAL — LOSS OF CONTROL!"
        s2 = "Ejection seat jammed! Boss Jet attempting final strike on Cairo!"
    elif cs_t < ram_impact_t:
        spk, spk_col = "PILOT (PLAYER)  •  FINAL CALL", (112, 236, 255)
        s1 = "Missile hit! Engine is gone! I'm not letting him escape—"
        s2 = "Locking course straight into the Boss Jet... Tell everyone I made it count!"
    else:
        spk, spk_col = "AIR FORCE COMMAND", (255, 224, 152)
        s1 = "DIRECT IMPACT! BOSS JET DESTROYED... SIGNAL LOST."
        s2 = "Godspeed, Flight 7500."

    sp = font_md.render(f"[{spk}]", True, spk_col)
    l1 = font_lg.render(s1, True, (250, 250, 255))
    l2 = font_sm.render(s2, True, (214, 224, 238))
    surf.blit(sp, (WIDTH // 2 - sp.get_width() // 2, HEIGHT - 94))
    surf.blit(l1, (WIDTH // 2 - l1.get_width() // 2, HEIGHT - 68))
    surf.blit(l2, (WIDTH // 2 - l2.get_width() // 2, HEIGHT - 38))

    # Impact flash at t=ram_impact_t transitioning cleanly into solemn fade to black!
    if (ram_impact_t - 0.15) <= cs_t <= (ram_impact_t + 0.85):
        fl = 1.0 - abs(cs_t - (ram_impact_t + 0.15)) / 0.70
        fl = max(0.0, min(1.0, fl))
        surf.fill((255, 225, 168, int(round(fl * 235))), special_flags=pygame.BLEND_RGBA_MAX)
    if cs_t > cs_dur - 1.6:
        fo = max(0.0, min(1.0, (cs_t - (cs_dur - 1.6)) / 1.6))
        surf.fill((0, 0, 0, int(round((fo * fo * (3.0 - 2.0 * fo)) * 255))), special_flags=pygame.BLEND_RGBA_MAX)

    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (68, 26, 22, 230) if hov else (22, 16, 20, 195), sk, border_radius=8)
    pygame.draw.rect(surf, (255, 128, 92, 235) if hov else (168, 112, 98, 185), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (255, 240, 234))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_ending_credits_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    cred_t: float,
    cred_dur: float,
    mouse_pos: tuple[int, int],
):
    """
    Theatrical Ending Credits backed by 'Doing It Wrong - Drake.mp3' at normal volume,
    featuring Abdallah Mohamed, 231005623, and Computer Graphics before the AM neon logo!
    """
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    surf.fill((6, 6, 11, 255))

    # Smooth fade-in and fade-out envelope
    fi = max(0.0, min(1.0, cred_t / 1.4))
    fo = max(0.0, min(1.0, (cred_dur - cred_t) / 1.4))
    env = fi * fi * (3.0 - 2.0 * fi) * fo * fo * (3.0 - 2.0 * fo)

    fg = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    scroll_y = int(round(36.0 - (cred_t / max(1.0, cred_dur)) * 72.0))

    items = [
        (font_sm,    "IN MEMORY OF FLIGHT 7500",             (188, 174, 214), 106),
        (font_md,    "GLOBAL EARTH FLIGHT SIMULATOR 3D",     (112, 224, 255), 148),
        (font_sm,    "CREATED & ENGINEERED BY",              (168, 182, 208), 214),
        (font_title, "Abdallah Mohamed",                     (255, 244, 232), 246),
        (font_lg,    "231005623",                            (255, 198, 122), 300),
        (font_lg,    "Computer Graphics",                    (248, 132, 212), 342),
        (font_sm,    "VOCALS BY",                            (168, 182, 208), 414),
        (font_lg,    "Youssef Ghoniem",                      (255, 232, 184), 444),
        (font_sm,    "Python  ·  Pygame  ·  OpenGL / GLSL ModernGL", (158, 176, 206), 516),
        (font_md,    "THANK YOU FOR PLAYING",                (224, 236, 250), 566),
    ]
    for fnt, txt, col, base_y in items:
        r_t = fnt.render(txt, True, col)
        fg.blit(r_t, (WIDTH // 2 - r_t.get_width() // 2, base_y + scroll_y))

    # Subtle glowing horizontal accent line separating creator block & vocals credit
    pygame.draw.rect(fg, (248, 128, 208, 190), pygame.Rect(WIDTH // 2 - 150, 392 + scroll_y, 300, 2), border_radius=1)

    if env < 0.999:
        fg.set_alpha(int(round(max(0.0, min(1.0, env)) * 255.0)))
    surf.blit(fg, (0, 0))

    sk = get_skip_intro_rect()
    hov = sk.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (44, 28, 64, 215) if hov else (20, 16, 34, 175), sk, border_radius=8)
    pygame.draw.rect(surf, (255, 160, 225, 220) if hov else (138, 102, 168, 170), sk, width=1, border_radius=8)
    sk_t = font_sm.render("[SPACE / ESC] SKIP", True, (240, 228, 255))
    surf.blit(sk_t, (sk.centerx - sk_t.get_width() // 2, sk.centery - sk_t.get_height() // 2))
    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)

def draw_story_victory_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_title: pygame.font.Font,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    story: StoryManager,
    mouse_pos: tuple[int, int],
):
    """Campaign Complete Debrief Screen shown after completing Act IV (Operation Iron Shield)."""
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    surf.fill((4, 8, 18, 188))
    card = pygame.Rect(WIDTH // 2 - 360, HEIGHT // 2 - 210, 720, 420)
    pygame.draw.rect(surf, (12, 22, 32, 244), card, border_radius=18)
    pygame.draw.rect(surf, (88, 246, 178, 245), card, width=3, border_radius=18)
    pygame.draw.rect(surf, (88, 246, 178, 240), pygame.Rect(card.x + 28, card.y + 18, card.w - 56, 4), border_radius=2)

    t1 = font_title.render("CAMPAIGN COMPLETE", True, (112, 255, 192))
    t2 = font_lg.render("FLIGHT 7500 HERO  ->  AIR FORCE ACE", True, (255, 214, 118))
    t3 = font_sm.render("OPERATION IRON SHIELD SECURED  ·  ALL 4 ACTS CLEARED & SAVED", True, (198, 226, 244))
    surf.blit(t1, (WIDTH // 2 - t1.get_width() // 2, card.y + 38))
    surf.blit(t2, (WIDTH // 2 - t2.get_width() // 2, card.y + 82))
    surf.blit(t3, (WIDTH // 2 - t3.get_width() // 2, card.y + 114))

    # 4 Act Cleared Debrief Rows
    for i, a_info in enumerate(STORY_ACTS):
        ry = card.y + 150 + i * 32
        row_r = pygame.Rect(card.x + 42, ry, card.w - 84, 26)
        pygame.draw.rect(surf, (18, 38, 34, 220), row_r, border_radius=6)
        surf.blit(font_sm.render(f"[OK]  {a_info['hud_title']}", True, (226, 250, 238)), (row_r.x + 12, row_r.y + 5))
        cl = font_sm.render("CLEARED", True, (98, 252, 176))
        surf.blit(cl, (row_r.right - cl.get_width() - 12, row_r.y + 5))

    stats = font_md.render(
        f"HOSTILES DESTROYED: {story.total_story_kills}   |   RANK: AIR FORCE ACE",
        True,
        (255, 224, 132),
    )
    surf.blit(stats, (WIDTH // 2 - stats.get_width() // 2, card.y + 290))

    retry_rect = get_gameover_retry_rect()
    hov_r = retry_rect.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (242, 92, 178, 248) if hov_r else (152, 46, 114, 235), retry_rect, border_radius=10)
    rt = font_md.render("REPLAY NEW GAME [R]", True, (255, 255, 255))
    surf.blit(rt, (retry_rect.centerx - rt.get_width() // 2, retry_rect.centery - rt.get_height() // 2))

    menu_btn_rect = get_gameover_menu_rect()
    hov_m = menu_btn_rect.collidepoint(mouse_pos)
    pygame.draw.rect(surf, (56, 86, 126, 248) if hov_m else (28, 42, 66, 235), menu_btn_rect, border_radius=10)
    pygame.draw.rect(surf, (112, 236, 255, 245) if hov_m else (88, 128, 168, 210), menu_btn_rect, width=2, border_radius=10)
    mt = font_md.render("MAIN MENU [M]", True, (245, 250, 255))
    surf.blit(mt, (menu_btn_rect.centerx - mt.get_width() // 2, menu_btn_rect.centery - mt.get_height() // 2))

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def draw_hud_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    hud_vao: moderngl.VertexArray,
    hud_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    mission: MissionManager,
    career: CareerManager,
    pos: np.ndarray,
    yaw: float,
    speed: float,
    climb_rate: float,
    time_of_day: float,
    cam_mode_label: str,
    weather_label: str,
    speed_boost: bool,
    territory_name: str = "EGYPT",
    war_engine: WarModeEngine | None = None,
):
    """Compact sleek top-left HUD (368x156) leaving full center clearance for alerts & banners."""
    surf = pygame.Surface((368, 156), pygame.SRCALPHA)
    is_war = career.is_war_mode and war_engine is not None and war_engine.active
    pygame.draw.rect(surf, (18, 14, 12, 214) if is_war else (10, 14, 26, 204), surf.get_rect(), border_radius=10)
    bd_c = (255, 178, 56, 240) if is_war else ((75, 225, 255, 240) if speed_boost else (75, 195, 255, 220))
    pygame.draw.rect(surf, bd_c, surf.get_rect(), width=2, border_radius=10)

    hrs = int(time_of_day) % 24
    mins = int((time_of_day - int(time_of_day)) * 60.0)
    tod_lbl = get_time_of_day_label(time_of_day)
    alt_m = max(0.0, float(pos[1]) - GROUND_Y)
    airspeed_kmh = max(0.0, speed * (6.4 if is_war else 5.0))

    if is_war:
        ev = war_engine.event
        line1 = font_md.render(f"{ev['title']} · {ev['date']}", True, (255, 192, 72))
        ab_tag = " AB" if speed_boost else ""
        line2 = font_sm.render(
            f"SPD {airspeed_kmh:0.0f}{ab_tag} km/h | ALT {alt_m:0.0f}m | VS {climb_rate:+0.1f}",
            True, (115, 248, 255) if speed_boost else (180, 255, 190),
        )
        line3 = font_sm.render(f"{ev['theater'][:34]}", True, (135, 225, 255))
        line4 = font_sm.render(
            f"HP {int(war_engine.player_hp)}% | KILLS {war_engine.kills} | BEST {career.war_high_score} | {cam_mode_label}",
            True, (255, 232, 145),
        )
        msg = (war_engine.status_alert if war_engine.status_alert_timer > 0.0 else "DESTROY RED BANDITS — DEFEND AIRSPACE")[:46]
        line5 = font_sm.render(msg, True, (255, 130, 95) if war_engine.damage_flash > 0.1 else (125, 255, 165))
        line6 = font_sm.render("[SPACE] Guns [SHIFT] Boost [C] F-15 Cam [M] Menu", True, (185, 180, 165))
    else:
        leg = mission.current_leg
        dest_km = mission.distance_to_destination_km(pos)
        bearing = mission.bearing_deg(pos, yaw)
        fuel_pct = int(round((career.fuel / max(career.upgrades.max_fuel, 1.0)) * 100.0))
        fuel_color = (115, 245, 185) if career.is_free_flight else (
            (255, 85, 85) if (career.low_fuel_warning or career.out_of_fuel) else (120, 235, 255)
        )

        route_str = f"{leg['from_code']} -> {leg['to_code']} ({dest_km:.0f}km) · {leg['to_country'][:12]}"
        line1 = font_md.render(route_str[:38], True, (115, 225, 255))

        boost_tag = " 2X" if speed_boost else ""
        turn_s = "R" if bearing > 7.0 else ("L" if bearing < -7.0 else "OK")
        line2 = font_sm.render(
            f"IAS {airspeed_kmh:0.0f}{boost_tag} | ALT {alt_m:0.0f}m | VS {climb_rate:+0.1f} | {turn_s}{bearing:+0.0f}°",
            True,
            (115, 248, 255) if speed_boost else (195, 240, 205),
        )
        line3 = font_sm.render(
            f"{territory_name[:18]} | {tod_lbl[:5]} {hrs:02d}:{mins:02d} | {cam_mode_label}",
            True,
            (255, 224, 145),
        )

        if career.is_free_flight:
            line4 = font_sm.render("FREE FLIGHT · UNLIMITED FUEL · [N] Next", True, fuel_color)
        else:
            line4 = font_sm.render(f"CR {career.credits} | FUEL {fuel_pct}% | [1/2/3] Upg | [F] Fuel", True, fuel_color)

        msg = (mission.status_banner or career.last_payout_msg)[:48]
        banner_col = (115, 255, 175) if mission.awaiting_next_leg else (255, 225, 95)
        line5 = font_sm.render(msg, True, banner_col)
        line6 = font_sm.render("[R] Radio [C] Cam [G] Wx [M] Menu [BKSP] Reset", True, (152, 168, 195))

    surf.blit(line1, (10, 8))
    surf.blit(line2, (10, 32))
    surf.blit(line3, (10, 54))
    surf.blit(line4, (10, 76))
    surf.blit(line5, (10, 102))
    surf.blit(line6, (10, 128))

    rgba = pygame.image.tobytes(surf, "RGBA", True)
    hud_tex.write(rgba)

    ctx.enable(moderngl.BLEND)
    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
    ctx.disable(moderngl.DEPTH_TEST)
    hud_tex.use(location=4)
    hud_prog["u_tex"].value = 4
    hud_vao.render(moderngl.TRIANGLE_STRIP)
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)


def _create_hud_quad(ctx: moderngl.Context, hud_prog: moderngl.Program, x0: float, y0: float, x1: float, y1: float, w: int, h: int):
    verts = np.array(
        [x0, y0, 0.0, 0.0, x1, y0, 1.0, 0.0, x0, y1, 0.0, 1.0, x1, y1, 1.0, 1.0],
        dtype=np.float32,
    )
    vbo = ctx.buffer(verts.tobytes())
    vao = ctx.vertex_array(hud_prog, [(vbo, "2f 2f", "in_pos", "in_uv")])
    tex = ctx.texture((w, h), 4)
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    return vao, tex


def enable_windows_dpi_awareness() -> None:
    """
    Opt into Per-Monitor Windows DPI awareness BEFORE pygame.init() so Windows 125%/150% display
    scaling never stretches a low-res virtual surface across a 1080p/1440p/4K monitor.
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _try_gl_set_mode(size: tuple[int, int], flags: int, msaa_samples: int):
    """Configures 24-bit depth + hardware MSAA attributes before creating the OpenGL display surface."""
    try:
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1 if msaa_samples > 0 else 0)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, int(msaa_samples))
    except Exception:
        pass
    return pygame.display.set_mode(size, flags)


def draw_startup_loading_overlay(
    ctx: moderngl.Context,
    hud_prog: moderngl.Program,
    menu_vao: moderngl.VertexArray,
    menu_tex: moderngl.Texture,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    progress: float,
    status_text: str,
    alpha_scale: float = 1.0,
):
    """
    Renders a crisp dark-studio fullscreen loading / settle screen while assets initialize
    and while Windows DWM/fullscreen swapchain settles before the opening animation starts.
    """
    a = max(0.0, min(1.0, float(alpha_scale)))
    p = max(0.0, min(1.0, float(progress)))
    surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    surf.fill((8, 8, 14, 255))
    if a > 0.01:
        fg = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        cx, cy = WIDTH // 2, HEIGHT // 2

        t_title = font_lg.render("GLOBAL EARTH FLIGHT SIMULATOR 3D", True, (238, 244, 255))
        fg.blit(t_title, (cx - t_title.get_width() // 2, cy - 58))

        t_sub = font_sm.render("ABDALLAH MOHAMED  ·  COMPUTER GRAPHICS", True, (186, 152, 214))
        fg.blit(t_sub, (cx - t_sub.get_width() // 2, cy - 26))

        bar_w, bar_h = 440, 12
        bar_rect = pygame.Rect(cx - bar_w // 2, cy + 12, bar_w, bar_h)
        pygame.draw.rect(fg, (24, 26, 40, 235), bar_rect, border_radius=6)
        fill_w = max(0, int(round(bar_w * p)))
        if fill_w > 2:
            # Smooth amber-orange to neon cyan/magenta progress bar
            for sx in range(0, fill_w, 4):
                u = sx / max(1.0, float(bar_w))
                r = int(round(68 + 182 * u))
                g = int(round(205 - 95 * u))
                b = int(round(255 - 35 * u))
                seg_w = min(4, fill_w - sx)
                pygame.draw.rect(fg, (r, g, b, 245), pygame.Rect(bar_rect.x + sx, bar_rect.y + 1, seg_w, bar_h - 2))
        pygame.draw.rect(fg, (130, 165, 225, 190), bar_rect, width=1, border_radius=6)

        pct_str = f"{int(round(p * 100.0)):3d}%  ·  {status_text}"
        t_st = font_md.render(pct_str, True, (195, 222, 248))
        fg.blit(t_st, (cx - t_st.get_width() // 2, cy + 38))

        if a < 0.999:
            fg.set_alpha(int(round(a * 255.0)))
        surf.blit(fg, (0, 0))

    blit_fullscreen_rgba(ctx, hud_prog, menu_vao, menu_tex, surf)


def init_display_window(fullscreen: bool = True) -> tuple[int, int, bool]:
    """
    Opens the OpenGL display at true native monitor resolution with 4x Hardware MSAA (falling back
    gracefully 4 -> 2 -> 0 if unsupported) and instant Borderless Fullscreen by default.
    Returns (win_w, win_h, is_fullscreen).
    """
    info = pygame.display.Info()
    desk_w = int(info.current_w) if info.current_w and info.current_w >= 640 else WIDTH
    desk_h = int(info.current_h) if info.current_h and info.current_h >= 480 else HEIGHT
    base_flags = pygame.OPENGL | pygame.DOUBLEBUF

    if fullscreen:
        # Borderless Fullscreen first: true native pixels + 4x MSAA + zero OS exclusive-mode blink!
        os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
        for samples in (4, 2, 0):
            try:
                surf = _try_gl_set_mode((desk_w, desk_h), base_flags | pygame.NOFRAME, samples)
                sw, sh = surf.get_size()
                if sw >= 640 and sh >= 480:
                    return sw, sh, True
            except Exception:
                continue
        for samples in (4, 2, 0):
            try:
                surf = _try_gl_set_mode((desk_w, desk_h), base_flags | pygame.FULLSCREEN, samples)
                sw, sh = surf.get_size()
                if sw >= 640 and sh >= 480:
                    return sw, sh, True
            except Exception:
                continue

    if "SDL_VIDEO_WINDOW_POS" in os.environ:
        del os.environ["SDL_VIDEO_WINDOW_POS"]
    for samples in (4, 2, 0):
        try:
            surf = _try_gl_set_mode((WIDTH, HEIGHT), base_flags, samples)
            sw, sh = surf.get_size()
            return sw, sh, False
        except Exception:
            continue
    surf = pygame.display.set_mode((WIDTH, HEIGHT), base_flags)
    sw, sh = surf.get_size()
    return sw, sh, False


def main():
    enable_windows_dpi_awareness()
    pygame.init()
    pygame.font.init()
    pygame.display.set_caption("Global Earth Flight Simulator 3D — 195 Countries, 3D PBR Cockpit & Ocean Wake")

    # Load user settings upfront so display launches in crisp native-DPI Borderless Fullscreen + 4x MSAA!
    settings = GameSettings()
    win_w, win_h, is_fullscreen = init_display_window(fullscreen=settings.fullscreen)
    pygame.event.pump()

    ctx = moderngl.create_context()
    ctx.enable(moderngl.DEPTH_TEST)
    try:
        ctx.multisample = True
    except Exception:
        pass
    ctx.viewport = (0, 0, win_w, win_h)
    # Present an immediate clean dark studio backdrop while heavy .obj/textures/buffers load
    ctx.screen.use()
    ctx.clear(0.032, 0.030, 0.052, 1.0)
    pygame.display.flip()

    def to_ui_pos(raw_pos: tuple[int, int]) -> tuple[int, int]:
        """Maps native fullscreen/window mouse pixels into virtual (WIDTH x HEIGHT) UI layout space."""
        return (
            int(round(raw_pos[0] * (float(WIDTH) / max(1, win_w)))),
            int(round(raw_pos[1] * (float(HEIGHT) / max(1, win_h)))),
        )

    # Create lightweight HUD shader + menu quad + fonts FIRST (<30ms) so live fullscreen visuals appear immediately!
    hud_prog = ctx.program(
        vertex_shader="""
        #version 330
        in vec2 in_pos;
        in vec2 in_uv;
        out vec2 v_uv;
        void main() {
            v_uv = in_uv;
            gl_Position = vec4(in_pos, 0.0, 1.0);
        }
        """,
        fragment_shader="""
        #version 330
        in vec2 v_uv;
        uniform sampler2D u_tex;
        uniform float u_sharpen;
        out vec4 fragColor;
        void main() {
            vec4 c = texture(u_tex, v_uv);
            if (u_sharpen > 0.001) {
                vec2 px = 1.0 / vec2(textureSize(u_tex, 0));
                vec4 n = texture(u_tex, v_uv + vec2(0.0,  px.y));
                vec4 s = texture(u_tex, v_uv + vec2(0.0, -px.y));
                vec4 e = texture(u_tex, v_uv + vec2( px.x, 0.0));
                vec4 w = texture(u_tex, v_uv + vec2(-px.x, 0.0));
                // Premultiplied alpha-safe unsharp filter: razor-sharp HUD/Menu glyphs at 1080p/1440p without edge halos!
                vec4 pc = vec4(c.rgb * c.a, c.a);
                vec4 pavg = 0.25 * (
                    vec4(n.rgb * n.a, n.a) +
                    vec4(s.rgb * s.a, s.a) +
                    vec4(e.rgb * e.a, e.a) +
                    vec4(w.rgb * w.a, w.a)
                );
                vec4 sp = pc + (pc - pavg) * u_sharpen;
                float out_a = clamp(sp.a, 0.0, 1.0);
                vec3 out_rgb = (out_a > 0.004) ? clamp(sp.rgb / out_a, 0.0, 1.0) : c.rgb;
                fragColor = vec4(out_rgb, out_a);
            } else {
                fragColor = c;
            }
        }
        """,
    )
    hud_prog["u_sharpen"].value = 0.32 if win_w > WIDTH else 0.0

    font_title = pygame.font.SysFont("consolas", 30, bold=True)
    font_timer = pygame.font.SysFont("consolas", 36, bold=True)
    font_lg = pygame.font.SysFont("consolas", 19, bold=True)
    font_md = pygame.font.SysFont("consolas", 15, bold=True)
    font_sm = pygame.font.SysFont("consolas", 13)
    font_xs = pygame.font.SysFont("consolas", 10, bold=True)

    hud_w, hud_h = 368, 156
    hud_vao, hud_tex = _create_hud_quad(ctx, hud_prog, -0.98, 0.97 - (hud_h / HEIGHT) * 2.0, -0.98 + (hud_w / WIDTH) * 2.0, 0.97, hud_w, hud_h)
    tr_w, tr_h = 336, 210
    tr_vao, tr_tex = _create_hud_quad(ctx, hud_prog, 0.97 - (tr_w / WIDTH) * 2.0, 0.97 - (tr_h / HEIGHT) * 2.0, 0.97, 0.97, tr_w, tr_h)
    mm_w, mm_h = 334, 232
    mm_vao, mm_tex = _create_hud_quad(ctx, hud_prog, 0.97 - (mm_w / WIDTH) * 2.0, -0.96, 0.97, -0.96 + (mm_h / HEIGHT) * 2.0, mm_w, mm_h)
    menu_vao, menu_tex = _create_hud_quad(ctx, hud_prog, -1.0, -1.0, 1.0, 1.0, WIDTH, HEIGHT)
    # Non-overlapping top-center banner strictly inside clear gap x=403..903 (left HUD ends at 381, right card starts at 925!)
    bn_w, bn_h = 500, 128
    bn_x0 = (403.0 / WIDTH) * 2.0 - 1.0
    bn_x1 = ((403.0 + bn_w) / WIDTH) * 2.0 - 1.0
    banner_vao, banner_tex = _create_hud_quad(ctx, hud_prog, bn_x0, 0.97 - (bn_h / HEIGHT) * 2.0, bn_x1, 0.97, bn_w, bn_h)
    # Bottom-center First-Person Cockpit FM Radio Tuner display (strictly centered clear of minimap!)
    rad_w, rad_h = 380, 62
    rad_x0 = ((WIDTH * 0.5 - rad_w * 0.5) / WIDTH) * 2.0 - 1.0
    rad_x1 = ((WIDTH * 0.5 + rad_w * 0.5) / WIDTH) * 2.0 - 1.0
    radio_vao, radio_tex = _create_hud_quad(ctx, hud_prog, rad_x0, -0.96, rad_x1, -0.96 + (rad_h / HEIGHT) * 2.0, rad_w, rad_h)

    def present_loading(progress: float, status: str, alpha_scale: float = 1.0):
        pygame.event.pump()
        ctx.screen.use()
        ctx.viewport = (0, 0, win_w, win_h)
        ctx.clear(0.032, 0.030, 0.052, 1.0)
        draw_startup_loading_overlay(ctx, hud_prog, menu_vao, menu_tex, font_lg, font_md, font_sm, progress, status, alpha_scale)
        pygame.display.flip()

    present_loading(0.08, "INITIALIZING SHADERS & GLOBAL WORLD ATLAS...")

    program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
    shadow_prog = ctx.program(vertex_shader=SHADOW_VERTEX_SHADER, fragment_shader=SHADOW_FRAGMENT_SHADER)
    upload_nearby_airport_uniforms(program, 0.0, 0.0)
    last_ap_upload_xz = (0.0, 0.0)
    world_map_tex = create_world_map_texture(ctx, get_earth_atlas_u8())

    present_loading(0.24, "PREPARING 3D COCKPIT & NEON GRAPHICS...")
    cockpit_3d = Cockpit3DRenderer(ctx)
    neon_splash = NeonSplashRenderer(ctx, out_w=win_w, out_h=win_h)
    minimap_basemap = build_minimap_basemap(314, 196, font_xs)

    present_loading(0.42, "BUILDING TERRAIN, SHADOWS & 195 AIRFIELDS...")
    shadow_tex, shadow_fbo = create_shadow_map(ctx, res=SHADOW_RES)
    dummy_tex = create_dummy_texture(ctx)
    _, asph_tex = create_procedural_ground_textures(ctx, size=1024)
    g_vao = terrain_grid_vao(ctx, program, size=WORLD_SIZE, grid_res=WORLD_GRID_RES)
    cloud_vao = terrain_grid_vao(ctx, program, size=WORLD_SIZE, grid_res=84)
    s_vao = sky_sphere_vao(ctx, program, radius=18000.0)
    runway_light_vaos = build_airport_runway_lighting_vaos(ctx, program, WORLD_AIRPORTS)

    present_loading(0.60, "LOADING AIRCRAFT & CITY ARCHITECTURES...")
    plane_parts = load_obj_asset(ctx, program, shadow_prog, PLANE_OBJ_PATH, target_span=PLANE_SPAN, ground_base=False)

    # Lazy-loaded Paris OBJ + dynamic per-building AABB registration on load
    paris_parts: list = []
    paris_models = build_paris_models()
    paris_loaded = False
    paris_pos = AIRPORTS_BY_ID["paris"]["pos"]

    city_parts = []
    world_city_models: list[tuple[np.ndarray, str]] = []
    city_local_aabbs: list[tuple[float, float, float, float, float, float]] = []
    if CITY_OBJ_PATH and os.path.exists(CITY_OBJ_PATH):
        pygame.event.pump()
        city_parts = load_obj_asset(
            ctx, program, shadow_prog, CITY_OBJ_PATH,
            target_span=CITY_OBJ_SPAN, ground_base=True, fallback_color=(0.58, 0.50, 0.42),
        )
        world_city_models = build_world_city_models()
        city_local_aabbs = extract_obj_building_aabbs(CITY_OBJ_PATH, CITY_OBJ_SPAN, ground_base=True)

    part_cache = {}
    base_buildings = []
    for spec in BUILDING_SPECS:
        pygame.event.pump()
        key = (spec["obj_path"], spec["span"], spec["ground_base"])
        if key not in part_cache:
            part_cache[key] = load_obj_asset(
                ctx, program, shadow_prog, spec["obj_path"],
                target_span=spec["span"], ground_base=spec["ground_base"], fallback_color=spec["fallback_color"],
            )
        parts = part_cache[key]
        if parts:
            base_buildings.append({
                "parts": parts,
                "rel_pos": spec["pos"],
                "rot_y": spec["rot_y"],
                "scale": spec.get("scale", 1.0),
                "glass_boost": spec["glass_boost"],
                "half_ext": spec["half_ext"],
                "height": spec["height"],
            })

    present_loading(0.76, "GENERATING LANDMARKS, FORESTS & OCEAN TRAFFIC...")
    all_terminal_instances = build_all_airport_terminals(base_buildings)
    regional_landmarks = build_regional_landmarks()

    arrow_arm_vao, _ = box_vao(ctx, program, shadow_prog, 1.5, 1.5, 16.0)
    unit_box_vao, unit_box_shadow_vao = box_vao(ctx, program, shadow_prog, 1.0, 1.0, 1.0)
    fx_sphere_vao = sphere_vao(ctx, program, radius=1.0, stacks=8, sectors=12)
    fx_ring_vao = foam_ring_vao(ctx, program, inner_r=0.72, outer_r=1.0, segments=28)
    aircraft_light_vao = billboard_light_vao(ctx, program)
    effects = EffectsManager(fx_sphere_vao, fx_ring_vao, unit_box_vao)
    weather_engine = WeatherEngine(unit_box_vao)

    city_cars = create_city_cars(count=CITY_CAR_COUNT)
    car_renderer = build_instanced_car_renderer(ctx, max_cars=CITY_CAR_COUNT + 20)
    city_billboards = create_city_billboards()
    city_bridges = create_city_bridges()
    city_fill_buildings, city_fill_trees = create_city_urban_fill()
    instanced_fill = build_instanced_fill_renderer(ctx, unit_box_vao, city_fill_buildings, city_fill_trees)
    night_lights_renderer = build_instanced_night_lights_renderer(ctx)
    forest_renderer = StreamingForestRenderer(ctx, max_instances=2400)
    ocean_ships = OceanShipsRenderer(ctx, max_ships=OCEAN_SHIP_COUNT)
    war_engine = WarModeEngine()
    emergency_vehicles = RunwayEmergencyVehicles()
    story = StoryManager(STORY_SAVE_PATH)
    cutscene_player = MP4CutscenePlayer(ctx)
    present_loading(0.90, "LOADING AUDIO ENGINE & FM RADIO...")
    sfx = SoundManager(SFX_PATHS)
    story_voices = StoryVoiceManager(STORY_VOICES_DIR)
    radio = RadioManager(RADIO_STATIONS, volume=0.56)
    radio.prewarm_boosted_stations()

    f15_parts: list = []
    f15_loaded = False

    def ensure_f15_loaded():
        nonlocal f15_parts, f15_loaded
        if f15_loaded:
            return
        f15_loaded = True
        if F15_OBJ_PATH and os.path.exists(F15_OBJ_PATH):
            pygame.event.pump()
            f15_parts = load_f15_asset(
                ctx, program, shadow_prog, F15_OBJ_PATH, F15_TEX_DIR, target_span=F15_SPAN
            )

    # Lightweight GPU electric-blue lightning flash quad (0 CPU overhead!)
    flash_prog = ctx.program(
        vertex_shader="#version 330\nin vec2 in_pos;\nvoid main(){ gl_Position = vec4(in_pos, 0.0, 1.0); }",
        fragment_shader="#version 330\nuniform vec4 u_flash_rgba;\nout vec4 fragColor;\nvoid main(){ fragColor = u_flash_rgba; }",
    )
    flash_vao = ctx.vertex_array(
        flash_prog,
        [(ctx.buffer(np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32).tobytes()), "2f", "in_pos")],
    )

    obstacle_grid = build_collision_obstacles(
        all_terminal_instances, regional_landmarks, city_fill_buildings, city_bridges,
    )
    registered_city_indices: set[int] = set()

    def ensure_nearby_city_collisions(px: float, pz: float):
        if not city_local_aabbs:
            return
        for ci, (cm, clbl) in enumerate(world_city_models):
            if ci in registered_city_indices:
                continue
            tx, tz = float(cm[0, 3]), float(cm[2, 3])
            if abs(tx - px) < 11500.0 and abs(tz - pz) < 11500.0:
                registered_city_indices.add(ci)
                obstacle_grid.add_many(transform_local_aabbs(city_local_aabbs, cm, clbl))

    def ensure_paris_loaded():
        nonlocal paris_parts, paris_loaded
        if paris_loaded:
            return
        paris_loaded = True
        if PARIS_OBJ_PATH and os.path.exists(PARIS_OBJ_PATH):
            paris_parts = load_obj_asset(
                ctx, program, shadow_prog, PARIS_OBJ_PATH,
                target_span=PARIS_OBJ_SPAN, ground_base=True, fallback_color=(0.74, 0.66, 0.56),
            )
            p_aabbs = extract_obj_building_aabbs(PARIS_OBJ_PATH, PARIS_OBJ_SPAN, ground_base=True)
            for pmat, plbl in paris_models:
                obstacle_grid.add_many(transform_local_aabbs(p_aabbs, pmat, plbl))

    # Game, Camera, Freelook, Territory, Storm Hazard & Crash State
    continent_filter = "ALL"
    search_query = ""
    filtered_indices = get_filtered_airport_indices(continent_filter, search_query)
    dep_idx = next((i for i, a in enumerate(WORLD_AIRPORTS) if a["id"] == "cairo"), 0)
    dst_idx = next((i for i, a in enumerate(WORLD_AIRPORTS) if a["id"] == "paris"), 1)
    time_idx = 0      # Morning (07:30)
    weather_idx = 0   # Clear
    menu_focus_row = 0

    mission = MissionManager(start_id="cairo", first_dest_id="paris")
    career = CareerManager()
    career.set_leg_time_limit(mission.current_leg["recommended_time_s"])

    flight_trail: list[tuple[float, float]] = []
    minimap_local_zoom = False
    cam_modes = ["CHASE", "WIDE", "COCKPIT"]
    cam_mode_idx = 0
    speed_boost = False
    boost_toggle = False
    gun_firing = False
    throttle_vis = 0.0
    head_turn_yaw = 0.0
    steer_input = 0.0
    pitch_input = 0.0

    # Mouse Freelook (Right-Click Drag or [ALT] toggle, [HOME] / Middle-Click reset)
    freelook_yaw = 0.0
    freelook_pitch = 0.0
    freelook_locked = False
    rmb_dragging = False

    # Territory & Ocean Border Announcement State
    current_territory, current_is_ocean = detect_territory(0.0, 0.0)
    pending_territory = current_territory
    pending_is_ocean = current_is_ocean
    pending_terr_timer = 0.0
    border_banner_text = ""
    border_banner_is_ocean = False
    border_banner_timer = 0.0

    # Thunderstorm ATC Safe Altitude & Direct Lightning Engine Failure State
    engine_failed = False
    storm_exposure = 0.0
    strike_cooldown = 0.0
    engine_smoke_accum = 0.0
    spray_accum = 0.0
    atc_banner_text = ""
    atc_is_hazard = False

    aircraft_state = "FLYING"
    crash_reason = ""
    crash_timer = 0.0
    spiral_dir = 1.0
    spiral_smoke_accum = 0.0
    water_sink_time = 0.0
    underwater_factor = 0.0

    def cycle_filtered_airport(cur_idx: int, step: int, avoid_idx: int) -> int:
        if not filtered_indices:
            return cur_idx
        if cur_idx in filtered_indices:
            pos_i = filtered_indices.index(cur_idx)
            nxt = filtered_indices[(pos_i + step) % len(filtered_indices)]
        else:
            nxt = filtered_indices[0 if step >= 0 else -1]
        if nxt == avoid_idx and len(filtered_indices) > 1:
            pos_i = filtered_indices.index(nxt)
            nxt = filtered_indices[(pos_i + (1 if step >= 0 else -1)) % len(filtered_indices)]
        return nxt

    def spawn_at_airport(airport_id: str, dest_id: str | None = None):
        nonlocal aircraft_state, crash_reason, crash_timer, water_sink_time, underwater_factor, throttle_vis
        nonlocal engine_failed, storm_exposure, strike_cooldown, freelook_yaw, freelook_pitch
        nonlocal current_territory, current_is_ocean, pending_territory, pending_is_ocean, pending_terr_timer
        nonlocal border_banner_text, border_banner_is_ocean, border_banner_timer, last_ap_upload_xz
        ap = AIRPORTS_BY_ID[airport_id]
        ax, az = ap["pos"]
        rhl = float(ap.get("rwy_half_len", 600.0))
        yaw_init = float(ap.get("spawn_yaw", math.pi))
        if dest_id and dest_id in AIRPORTS_BY_ID:
            dx, dz = AIRPORTS_BY_ID[dest_id]["pos"]
            yaw_init = math.pi if (dz < az) else 0.0
        spawn_z = az + (rhl * 0.58 if math.cos(yaw_init) < 0.0 else -rhl * 0.58)
        p = np.array([ax, GROUND_Y, spawn_z], dtype=np.float32)
        flight_trail.clear()
        flight_trail.append((float(p[0]), float(p[2])))
        aircraft_state = "FLYING"
        crash_reason = ""
        crash_timer = 0.0
        water_sink_time = 0.0
        underwater_factor = 0.0
        throttle_vis = 0.0
        engine_failed = False
        storm_exposure = 0.0
        strike_cooldown = 0.0
        freelook_yaw = 0.0
        freelook_pitch = 0.0
        current_territory, current_is_ocean = detect_territory(float(p[0]), float(p[2]))
        pending_territory, pending_is_ocean = current_territory, current_is_ocean
        pending_terr_timer = 0.0
        border_banner_text = f"ENTERING {current_territory}"
        border_banner_is_ocean = current_is_ocean
        border_banner_timer = 3.2
        upload_nearby_airport_uniforms(program, float(p[0]), float(p[2]))
        last_ap_upload_xz = (float(p[0]), float(p[2]))
        ensure_nearby_city_collisions(float(p[0]), float(p[2]))
        effects.clear()
        sfx.stop_sinking()
        return p, yaw_init, 0.0, 0.0, 0.0, 0.0, True

    def trigger_explosion(reason: str):
        nonlocal aircraft_state, crash_reason, crash_timer, speed, climb_rate, radio_wheel_open, gun_firing
        if aircraft_state == "EXPLODED":
            return
        aircraft_state = "EXPLODED"
        crash_reason = reason
        crash_timer = 0.0
        speed = 0.0
        climb_rate = 0.0
        radio_wheel_open = False
        gun_firing = False
        sfx.set_gun_firing(False)
        sfx.stop_crash_falling()
        radio.stop(force_stop_mixer=True)
        stop_boss_music(fade_ms=600)
        effects.spawn_explosion(pos)
        sfx.play_explosion(
            volume=0.76,
            distance_m=0.0,
            in_cockpit=(cam_modes[cam_mode_idx % len(cam_modes)] == "COCKPIT"),
        )
        if career.is_war_mode:
            career.record_war_kills(war_engine.kills)
            career.trigger_game_over(reason)
        else:
            career.report_crash(reason)

    def trigger_damage_spiral(reason: str, hit_x: float = 0.0):
        nonlocal aircraft_state, crash_reason, spiral_dir, climb_rate, speed
        if aircraft_state != "FLYING":
            return
        aircraft_state = "DAMAGED_SPIRAL"
        crash_reason = reason
        spiral_dir = 1.0 if (float(pos[0]) >= hit_x) else -1.0
        climb_rate = max(climb_rate, 6.0)
        speed = max(speed * 0.72, 34.0)
        effects.trigger_shake(0.9, 1.5)
        sfx.play_crash_falling()
        mission.status_banner = f"MAYDAY! {reason} — LOSING CONTROL!"
        mission.banner_timer = 5.0

    def trigger_water_ditching(reason: str):
        nonlocal aircraft_state, crash_reason, water_sink_time, on_ground, climb_rate, radio_wheel_open, gun_firing
        if aircraft_state == "WATER_SINKING":
            return
        aircraft_state = "WATER_SINKING"
        crash_reason = reason
        water_sink_time = 0.0
        on_ground = False
        climb_rate = 0.0
        radio_wheel_open = False
        gun_firing = False
        sfx.set_gun_firing(False)
        radio.stop(force_stop_mixer=True)
        stop_boss_music(fade_ms=600)
        pos[1] = SEA_LEVEL_Y + 0.8
        # Extinguish burning fire particles upon water impact (strictly water crash — NO fire explosion over water!)
        effects.particles = [pt for pt in effects.particles if pt.get("kind") != "fire"]
        effects.flash_intensity = 0.0
        effects.spawn_water_splash(pos, intensity=min(2.1, max(1.35, speed / 55.0)))
        sfx.play_water_crash()
        career.report_crash(reason)

    def launch_selected_flight():
        nonlocal pos, yaw, pitch, roll, speed, climb_rate, on_ground, weather_idx
        nonlocal flaps, airbrake, stall_warning, suspension_dip, time_of_day, in_start_menu, app_phase
        nonlocal boost_toggle, speed_boost, gun_firing, aircraft_state, crash_reason, crash_timer
        nonlocal water_sink_time, underwater_factor, throttle_vis, engine_failed, storm_exposure, strike_cooldown
        nonlocal current_territory, current_is_ocean, pending_territory, pending_is_ocean, pending_terr_timer
        nonlocal border_banner_text, border_banner_is_ocean, border_banner_timer, last_ap_upload_xz
        nonlocal radio_wheel_open, menu_music_active

        boost_toggle = False
        speed_boost = False
        gun_firing = False
        radio_wheel_open = False
        menu_music_active = False
        sfx.set_gun_firing(False)
        sfx.stop_sinking()
        stop_boss_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        radio.stop()
        sfx.fadeout_menu_music(fade_ms=850)
        app_phase = "PLAYING"

        if career.is_story_mode:
            start_story_act(story.current_act, auto_save=False)
            return

        story.stop_session()
        if career.is_war_mode:
            ensure_f15_loaded()
            chosen_ev = None if selected_war_idx < 0 else WAR_HISTORICAL_EVENTS[selected_war_idx % len(WAR_HISTORICAL_EVENTS)]
            ev = war_engine.start_sortie(chosen_ev)
            anchor_id = ev.get("anchor_airport", "egypt")
            mission.configure_tour(anchor_id, "france" if anchor_id != "france" else "egypt")
            pos, yaw, speed = war_engine.get_spawn_pose()
            pitch, roll, climb_rate, on_ground = 0.0, 0.0, 0.0, False
            flaps = 0.0
            airbrake = False
            stall_warning = False
            suspension_dip = 0.0
            aircraft_state = "FLYING"
            crash_reason = ""
            crash_timer = 0.0
            water_sink_time = 0.0
            underwater_factor = 0.0
            throttle_vis = 0.82
            engine_failed = False
            storm_exposure = 0.0
            strike_cooldown = 0.0
            time_of_day = float(ev.get("time_of_day", 14.0))
            ev_wx = ev.get("weather_id", "clear")
            for wi, wp_item in enumerate(WEATHER_PRESETS):
                if wp_item["id"] == ev_wx:
                    weather_idx = wi
                    break
            flight_trail.clear()
            flight_trail.append((float(pos[0]), float(pos[2])))
            current_territory, current_is_ocean = detect_territory(float(pos[0]), float(pos[2]))
            pending_territory, pending_is_ocean = current_territory, current_is_ocean
            pending_terr_timer = 0.0
            border_banner_text = ""
            border_banner_is_ocean = current_is_ocean
            border_banner_timer = 0.0
            upload_nearby_airport_uniforms(program, float(pos[0]), float(pos[2]))
            last_ap_upload_xz = (float(pos[0]), float(pos[2]))
            ensure_nearby_city_collisions(float(pos[0]), float(pos[2]))
            effects.clear()
            sfx.stop_sinking()
            career.start_new_run(leg_time_limit_s=mission.current_leg["recommended_time_s"])
            in_start_menu = False
            return

        war_engine.stop_sortie()
        dep_id = WORLD_AIRPORTS[dep_idx % len(WORLD_AIRPORTS)]["id"]
        dst_id = WORLD_AIRPORTS[dst_idx % len(WORLD_AIRPORTS)]["id"]
        if dst_id == dep_id:
            dst_id = WORLD_AIRPORTS[(dep_idx + 1) % len(WORLD_AIRPORTS)]["id"]

        mission.configure_tour(dep_id, dst_id)
        pos, yaw, pitch, roll, speed, climb_rate, on_ground = spawn_at_airport(dep_id, dst_id)
        flaps = 0.0
        airbrake = False
        stall_warning = False
        suspension_dip = 0.0
        time_of_day = TIME_PRESETS[time_idx % len(TIME_PRESETS)][1]
        career.start_new_run(leg_time_limit_s=mission.current_leg["recommended_time_s"])
        in_start_menu = False
        sfx.reset_pilot_voice_latch(stop_current=True)
        sfx.play_pilot_voice()

    def start_story_act(act_num: int, auto_save: bool = True, reuse_war_engine: bool = False):
        """Launches or resumes Story Mode directly at Act 1, 2, 3, or 4 with automatic story_save.json checkpointing."""
        nonlocal pos, yaw, pitch, roll, speed, climb_rate, on_ground, weather_idx, cam_mode_idx
        nonlocal flaps, airbrake, stall_warning, suspension_dip, time_of_day, in_start_menu, app_phase
        nonlocal boost_toggle, speed_boost, gun_firing, aircraft_state, crash_reason, crash_timer
        nonlocal water_sink_time, underwater_factor, throttle_vis, engine_failed, storm_exposure, strike_cooldown
        nonlocal current_territory, current_is_ocean, pending_territory, pending_is_ocean, pending_terr_timer
        nonlocal border_banner_text, border_banner_is_ocean, border_banner_timer, last_ap_upload_xz
        nonlocal radio_wheel_open, menu_music_active, boss_music_active, briefing_bg_music_active
        nonlocal medal_bg_music_active, takeoff_bg_music_active, freelook_yaw, freelook_pitch, story_fire_emit_t

        # Act 3 uses the cinematic F-15 Dawn Takeoff -> smooth Boss Approach (no checkpoint grind or teleport!)
        if int(act_num) == 3:
            start_story_jet_takeoff(auto_save=auto_save)
            return

        cutscene_player.stop()
        story_voices.stop_all()
        career.select_contract_by_id("story_mode")
        boost_toggle = False
        speed_boost = False
        gun_firing = False
        radio_wheel_open = False
        menu_music_active = False
        boss_music_active = False
        briefing_bg_music_active = False
        medal_bg_music_active = False
        takeoff_bg_music_active = False
        sfx.set_gun_firing(False)
        radio.stop(force_stop_mixer=True)
        if act_num == 2:
            # Preserve plane-falling alarm SFX seamlessly across Cutscene 2 -> Act 2 emergency approach & landing!
            sfx.stop_all_loops()
            sfx.stop_pilot_voice()
        else:
            sfx.stop_sinking()
            sfx.stop_all_flight_sfx()
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            sfx.menu_music_playing = False
            sfx.menu_music_loaded = False

        cairo_ap = AIRPORTS_BY_ID["egypt"]
        ax, az = float(cairo_ap["pos"][0]), float(cairo_ap["pos"][1])
        story.begin_act(act_num, anchor_xz=(ax, az), auto_save=auto_save)
        act_info = story.act_info

        # Set Act weather & time of day
        time_of_day = float(act_info.get("time_of_day", 18.0))
        act_wx = act_info.get("weather_id", "clear")
        for wi, wp_item in enumerate(WEATHER_PRESETS):
            if wp_item["id"] == act_wx:
                weather_idx = wi
                break

        flaps = 0.0
        airbrake = False
        stall_warning = False
        suspension_dip = 0.0
        aircraft_state = "FLYING"
        crash_reason = ""
        crash_timer = 0.0
        water_sink_time = 0.0
        underwater_factor = 0.0
        engine_failed = False
        storm_exposure = 0.0
        strike_cooldown = 0.0
        freelook_yaw = 0.0
        freelook_pitch = 0.0
        story_fire_emit_t = 0.0
        effects.clear()
        career.start_new_run()

        if story.current_act == 1:
            # Act 1 ("The Checkpoint"): Commercial airliner airborne heading north to Emergency Checkpoint ALPHA
            war_engine.stop_sortie()
            mission.configure_tour("egypt", "france")
            pos = np.array([ax - 80.0, GROUND_Y + 860.0, az - 5200.0], dtype=np.float32)
            yaw = 0.02
            pitch = -0.02
            roll = 0.0
            speed = 152.0
            climb_rate = -1.5
            on_ground = False
            throttle_vis = 0.72
            story_voices.play_hijacked_loop(volume=0.82)
            mission.status_banner = "ACT I: FLIGHT 7500 — FLY TO THE EMERGENCY CHECKPOINT AHEAD!"
            mission.banner_timer = 7.5
        elif story.current_act == 2:
            # Act 2 ("Emergency Touchdown on Fire"): Defaults to 3rd-Person Chase View ([C] still switches!) with burning Engine 2 & runway emergency vehicles!
            war_engine.stop_sortie()
            mission.configure_tour("france", "egypt")
            if "CHASE" in cam_modes:
                cam_mode_idx = cam_modes.index("CHASE")
            pos = np.array([ax, GROUND_Y + 255.0, az - 2850.0], dtype=np.float32)
            yaw = 0.0
            pitch = -0.045
            roll = 0.06
            speed = 98.0
            climb_rate = -3.8
            on_ground = False
            flaps = 0.5
            throttle_vis = 0.45
            effects.trigger_shake(0.55, 1.0)
            sfx.ensure_crash_falling_loop(True, volume=0.42)
            mission.status_banner = "ACT II: ENGINE 2 ON FIRE — LAND BETWEEN EMERGENCY TRUCKS & BRAKE < 15 IAS!"
            mission.banner_timer = 8.5
        else:
            # Act 4 ("Final Army Boss Fight"): Armored Boss Jet + 4 Armoring Escort Jets + Boss Health Bar!
            ensure_f15_loaded()
            if "CHASE" in cam_modes:
                cam_mode_idx = cam_modes.index("CHASE")
            if not (reuse_war_engine and war_engine.active and war_engine.story_mission_mode == "STORY_BOSS"):
                war_engine.start_story_boss_fight((ax, az))
            story.act_kills_start = war_engine.kills
            story.act_kills_done = 0
            story.boss_max_hp = war_engine.boss_max_hp
            story.boss_hp = war_engine.boss_hp
            story.boss_shield_active = war_engine.boss_shield_active
            story.boss_escorts_left = war_engine.boss_escorts_alive
            mission.configure_tour("egypt", "france")
            pos, yaw, speed = war_engine.get_spawn_pose()
            pitch, roll, climb_rate, on_ground = 0.0, 0.0, 0.0, False
            throttle_vis = 0.88
            # Play Boss Fight Music ("The End .mp3") during Act 4 Boss Fight!
            try:
                if pygame.mixer.get_init() and os.path.isfile(STORY_BOSS_MUSIC_PATH):
                    pygame.mixer.music.load(STORY_BOSS_MUSIC_PATH)
                    pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.62 * settings.music_volume)))
                    pygame.mixer.music.play(-1)
                    boss_music_active = True
                    menu_music_active = False
                    sfx.menu_music_playing = False
                    sfx.menu_music_loaded = False
            except Exception:
                boss_music_active = False
            mission.status_banner = "ACT IV: BOSS FIGHT — DESTROY 4 ARMORING ESCORT JETS TO STRIP BOSS SHIELD!"
            mission.banner_timer = 8.5

        flight_trail.clear()
        flight_trail.append((float(pos[0]), float(pos[2])))
        current_territory, current_is_ocean = detect_territory(float(pos[0]), float(pos[2]))
        pending_territory, pending_is_ocean = current_territory, current_is_ocean
        pending_terr_timer = 0.0
        border_banner_text = act_info["hud_title"]
        border_banner_is_ocean = False
        border_banner_timer = 4.2
        upload_nearby_airport_uniforms(program, float(pos[0]), float(pos[2]))
        last_ap_upload_xz = (float(pos[0]), float(pos[2]))
        ensure_nearby_city_collisions(float(pos[0]), float(pos[2]))
        app_phase = "PLAYING"
        in_start_menu = False

    def start_story_cutscene2():
        """Triggers in-engine 3D Cutscene 2 ('Pilot Down & Engine Failure') with radio voices after Act 1 checkpoint."""
        nonlocal app_phase, in_start_menu, cutscene2_t, cutscene2_emit_t, cutscene2_player_spoken, weather_idx, time_of_day
        nonlocal speed_boost, boost_toggle, gun_firing, radio_wheel_open
        story.mark_act_cleared(1)
        story.saved_act = 2
        story.save()
        speed_boost = False
        boost_toggle = False
        gun_firing = False
        radio_wheel_open = False
        sfx.set_gun_firing(False)
        radio.stop(force_stop_mixer=True)
        # Smoothly fade out Act 1 hijacked_sfx.mp3 as Cutscene 2 (Pilot Down & Engine Fire) begins!
        story_voices.stop_all(fade_hijack_ms=350)
        cutscene2_t = 0.0
        cutscene2_emit_t = 0.0
        cutscene2_player_spoken = False
        time_of_day = 18.85
        for wi, wp_item in enumerate(WEATHER_PRESETS):
            if wp_item["id"] == "rainy":
                weather_idx = wi
                break
        effects.trigger_shake(1.1, 2.2)
        sfx.play_crash_falling(loop=True, volume=0.28)
        story_voices.play("cs2_copilot", volume=1.0)
        app_phase = "STORY_CUTSCENE_2"
        in_start_menu = True

    def start_story_cutscene3():
        """
        Triggers Cutscene 3 ('National Medal of Valor') right after landing:
          - Plays Medal.mp3 on exclusive Channel(15)
          - Plays Omar Khairat ('افتتاحية مصرية - عمر خيرت.mp3') concurrently at ducked volume (0.30)
            and smoothly fades out as the Medal cutscene ends!
        """
        nonlocal app_phase, in_start_menu, cutscene3_t, cutscene3_emit_t, cs3_stopped_pos, cs3_stopped_yaw
        nonlocal medal_bg_music_active, menu_music_active
        story.mark_act_cleared(2)
        story.saved_act = 3
        story.save()
        sfx.stop_all_flight_sfx()
        sfx.stop_sinking()
        stop_boss_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        stop_takeoff_bg_music(fade_ms=0)
        radio.stop(force_stop_mixer=True)
        story_voices.stop_all()
        menu_music_active = False
        medal_bg_music_active = False
        cs3_stopped_pos = np.array([float(pos[0]), GROUND_Y, float(pos[2])], dtype=np.float32)
        cs3_stopped_yaw = float(yaw)
        cutscene3_t = 0.0
        cutscene3_emit_t = 0.0
        try:
            if pygame.mixer.get_init() and os.path.isfile(STORY_MEDAL_MUSIC_PATH):
                pygame.mixer.music.load(STORY_MEDAL_MUSIC_PATH)
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.30 * settings.music_volume)))
                pygame.mixer.music.play(-1)
                medal_bg_music_active = True
                sfx.menu_music_playing = False
                sfx.menu_music_loaded = False
        except Exception:
            medal_bg_music_active = False
        story_voices.play("cs3_medal", volume=1.0)
        app_phase = "STORY_CUTSCENE_3"
        in_start_menu = True

    def start_story_cutscene4():
        """
        Triggers the 30-second Covert Espionage Briefing Cutscene right before the Jet Takeoff Cutscene:
          - Plays rec.mp3 (30.15s) on exclusive Channel(15)
          - Plays Raafat Al-Haggan (رأفت الهجان .mp3) concurrently at ducked low volume (0.16), fading smoothly out at end!
        """
        nonlocal app_phase, in_start_menu, cutscene4_t, briefing_bg_music_active, menu_music_active
        ensure_f15_loaded()
        story_voices.stop_all()
        sfx.stop_all_flight_sfx()
        stop_boss_music(fade_ms=0)
        stop_medal_bg_music(fade_ms=0)
        stop_takeoff_bg_music(fade_ms=0)
        radio.stop(force_stop_mixer=True)
        menu_music_active = False
        cutscene4_t = 0.0
        briefing_bg_music_active = False
        # Start Raafat Al-Haggan theme at low ducked volume so rec.mp3 remains crystal clear!
        try:
            if pygame.mixer.get_init() and os.path.isfile(STORY_BRIEFING_BG_MUSIC_PATH):
                pygame.mixer.music.load(STORY_BRIEFING_BG_MUSIC_PATH)
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.16 * settings.music_volume)))
                pygame.mixer.music.play(-1)
                briefing_bg_music_active = True
                sfx.menu_music_playing = False
                sfx.menu_music_loaded = False
        except Exception:
            briefing_bg_music_active = False
        story_voices.play("cs4_briefing", volume=1.0)
        app_phase = "STORY_CUTSCENE_4"
        in_start_menu = True

    def start_story_jet_takeoff(auto_save: bool = True):
        """
        Triggers the Cinematic F-15 Fighter-Jet Takeoff Cutscene right before riding the jet,
        scored with Omar Khairat ('افتتاحية مصرية - عمر خيرت.mp3') with dynamic 3D runway,
        liftoff, flyby & climb-out camera angles, fading smoothly into the Boss Approach!
        """
        nonlocal app_phase, in_start_menu, cutscene_takeoff_t, takeoff_bg_music_active, menu_music_active
        nonlocal last_ap_upload_xz, weather_idx, time_of_day
        ensure_f15_loaded()
        career.select_contract_by_id("story_mode")
        story_voices.stop_all()
        sfx.stop_all_flight_sfx()
        sfx.stop_sinking()
        stop_boss_music(fade_ms=0)
        stop_medal_bg_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        radio.stop(force_stop_mixer=True)
        war_engine.stop_sortie()
        effects.clear()
        cairo_ap = AIRPORTS_BY_ID["egypt"]
        ax_t, az_t = float(cairo_ap["pos"][0]), float(cairo_ap["pos"][1])
        story.begin_act(3, anchor_xz=(ax_t, az_t), auto_save=auto_save)
        upload_nearby_airport_uniforms(program, ax_t, az_t)
        last_ap_upload_xz = (ax_t, az_t)
        time_of_day = 6.05
        weather_idx = 0
        menu_music_active = False
        takeoff_bg_music_active = False
        cutscene_takeoff_t = 0.0
        try:
            if pygame.mixer.get_init() and os.path.isfile(STORY_MEDAL_MUSIC_PATH):
                pygame.mixer.music.load(STORY_MEDAL_MUSIC_PATH)
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.72 * settings.music_volume)))
                pygame.mixer.music.play(-1)
                takeoff_bg_music_active = True
                sfx.menu_music_playing = False
                sfx.menu_music_loaded = False
        except Exception:
            takeoff_bg_music_active = False
        app_phase = "STORY_CUTSCENE_TAKEOFF"
        in_start_menu = True

    def start_story_boss_approach(auto_save: bool = True):
        """
        Replaces checkpoint-following & abrupt teleports before the Final Boss with a smooth
        Cinematic Approach framing the player's F-15 flying directly into the Boss Squadron zone,
        then seamlessly handing control into Act 4 Boss Fight ('The End .mp3' + escorts + Boss HP)!
        """
        nonlocal app_phase, in_start_menu, boss_approach_t, boss_approach_start_pos, boss_approach_end_pos
        nonlocal boss_approach_yaw, menu_music_active, last_ap_upload_xz, time_of_day, weather_idx, cam_mode_idx
        ensure_f15_loaded()
        career.select_contract_by_id("story_mode")
        story_voices.stop_all()
        sfx.stop_all_flight_sfx()
        sfx.stop_sinking()
        stop_boss_music(fade_ms=0)
        stop_medal_bg_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        stop_takeoff_bg_music(fade_ms=0)
        radio.stop(force_stop_mixer=True)
        effects.clear()
        menu_music_active = False
        cairo_ap = AIRPORTS_BY_ID["egypt"]
        ax_b, az_b = float(cairo_ap["pos"][0]), float(cairo_ap["pos"][1])
        story.mark_act_cleared(3)
        story.begin_act(4, anchor_xz=(ax_b, az_b), auto_save=auto_save)
        war_engine.start_story_boss_fight((ax_b, az_b))
        end_p, end_y, _end_spd = war_engine.get_spawn_pose()
        boss_approach_end_pos = end_p.astype(np.float32).copy()
        boss_approach_yaw = float(end_y)
        fwd_a = np.array([math.sin(boss_approach_yaw), 0.0, math.cos(boss_approach_yaw)], dtype=np.float32)
        boss_approach_start_pos = (boss_approach_end_pos - fwd_a * 1850.0 + np.array([0.0, 58.0, 0.0], dtype=np.float32)).astype(np.float32)
        if "CHASE" in cam_modes:
            cam_mode_idx = cam_modes.index("CHASE")
        time_of_day = float(story.act_info.get("time_of_day", 17.8))
        for wi, wp_item in enumerate(WEATHER_PRESETS):
            if wp_item["id"] == story.act_info.get("weather_id", "windy"):
                weather_idx = wi
                break
        upload_nearby_airport_uniforms(program, float(boss_approach_end_pos[0]), float(boss_approach_end_pos[2]))
        last_ap_upload_xz = (float(boss_approach_end_pos[0]), float(boss_approach_end_pos[2]))
        ensure_nearby_city_collisions(float(boss_approach_end_pos[0]), float(boss_approach_end_pos[2]))
        boss_approach_t = 0.0
        app_phase = "STORY_BOSS_APPROACH"
        in_start_menu = True

    def start_story_cutscene5(boss_pos_in: np.ndarray | None, boss_yaw_in: float):
        """Triggers Cutscene 5 ('Rocket Hit, Sacrifice Ram & Mid-Air Explosion') when Boss HP reaches zero!"""
        nonlocal app_phase, in_start_menu, cutscene5_t, cutscene5_emit_t, cs5_boss_pos, cs5_boss_yaw
        nonlocal cs5_player_start, cs5_voice_played, cs5_rocket_hit_fx, cs5_ram_exploded, gun_firing
        gun_firing = False
        sfx.set_gun_firing(False)
        sfx.stop_all_flight_sfx()
        had_boss_music = boss_music_active
        stop_boss_music(fade_ms=950)
        radio.stop(force_stop_mixer=not had_boss_music)
        story_voices.stop_all()
        war_engine.stop_sortie()
        effects.clear()
        cs5_boss_pos = (
            np.array(boss_pos_in, dtype=np.float32)
            if boss_pos_in is not None
            else (pos + np.array([0.0, 40.0, 380.0], dtype=np.float32))
        )
        cs5_boss_pos[1] = max(float(cs5_boss_pos[1]), 340.0)
        cs5_boss_yaw = float(boss_yaw_in)
        cs5_player_start = cs5_boss_pos + np.array([-85.0, -32.0, -340.0], dtype=np.float32)
        cutscene5_t = 0.0
        cutscene5_emit_t = 0.0
        cs5_voice_played = False
        cs5_rocket_hit_fx = False
        cs5_ram_exploded = False
        app_phase = "STORY_CUTSCENE_5"
        in_start_menu = True

    def start_story_ending_funeral():
        """Plays Funeral Scene.mp4 strictly 01:24..01:54 with smooth fade-out & Doing It Wrong - Drake.mp3 at normal volume!"""
        nonlocal app_phase, in_start_menu, menu_music_active, ending_music_vol_cur
        story.mark_act_cleared(4)
        story.completed = True
        story.campaign_victory = True
        story.saved_act = len(STORY_ACTS)
        story.save()
        story_voices.stop_all()
        sfx.stop_all_flight_sfx()
        sfx.stop_sinking()
        stop_boss_music(fade_ms=0)
        stop_medal_bg_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        stop_takeoff_bg_music(fade_ms=0)
        radio.stop(force_stop_mixer=True)
        war_engine.stop_sortie()
        menu_music_active = False
        # Play Doing It Wrong - Drake.mp3 at NORMAL volume (0.68 * music_volume) during Funeral Scene & Credits!
        ending_music_vol_cur = 0.68 * settings.music_volume
        try:
            if pygame.mixer.get_init() and os.path.isfile(STORY_ENDING_MUSIC_PATH):
                pygame.mixer.music.load(STORY_ENDING_MUSIC_PATH)
                pygame.mixer.music.set_volume(max(0.0, min(1.0, ending_music_vol_cur)))
                pygame.mixer.music.play(0)
                sfx.menu_music_playing = False
                sfx.menu_music_loaded = False
        except Exception:
            pass
        cutscene_player.start(
            STORY_FUNERAL_CUTSCENE_PATH,
            volume=0.0,
            start_s=STORY_FUNERAL_START_S,
            end_s=STORY_FUNERAL_END_S,
            mute_video_audio=True,
            fade_out_s=2.4,
        )
        app_phase = "STORY_ENDING_FUNERAL"
        in_start_menu = True

    def start_story_ending_credits():
        """Keeps Doing It Wrong - Drake.mp3 at normal volume and rolls Ending Credits!"""
        nonlocal app_phase, in_start_menu, ending_credits_t
        cutscene_player.stop()
        ending_credits_t = 0.0
        app_phase = "STORY_ENDING_CREDITS"
        in_start_menu = True

    def start_story_ending_am_logo():
        """Reuses the EXACT opening NeonSplashRenderer Rockstar-style AM emblem after credits -> Main Menu!"""
        nonlocal app_phase, in_start_menu, ending_am_t, ending_music_faded
        ending_am_t = 0.0
        ending_music_faded = False
        app_phase = "STORY_ENDING_AM_LOGO"
        in_start_menu = True

    def start_story_new_game():
        """Resets Story Mode to Act 1, stops Main Menu music, and launches the MP4 opening cutscene -> Act 1."""
        nonlocal app_phase, in_start_menu, menu_music_active, radio_wheel_open
        story.reset_new_game()
        career.select_contract_by_id("story_mode")
        radio_wheel_open = False
        menu_music_active = False
        sfx.set_gun_firing(False)
        sfx.stop_all_flight_sfx()
        story_voices.stop_all()
        stop_boss_music(fade_ms=0)
        stop_medal_bg_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        stop_takeoff_bg_music(fade_ms=0)
        radio.stop(force_stop_mixer=True)
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            sfx.menu_music_playing = False
            sfx.menu_music_loaded = False
        cutscene_player.start(STORY_CUTSCENE_PATH, volume=max(0.15, settings.music_volume * 0.88))
        app_phase = "STORY_CUTSCENE"
        in_start_menu = True

    def start_story_continue():
        """Resumes Story Mode directly from the saved Act in story_save.json without replaying earlier cutscenes."""
        story.load()
        if not story.has_save:
            return
        if story.saved_act == 3:
            start_story_jet_takeoff(auto_save=False)
        elif story.saved_act == 4:
            start_story_boss_approach(auto_save=False)
        else:
            start_story_act(story.saved_act, auto_save=False)

    def advance_to_next_leg():
        nonlocal flaps, airbrake, stall_warning
        mission.next_leg()
        leg = mission.current_leg
        career.reset_for_new_flight(
            keep_fuel_if_on_ground=True,
            on_ground=on_ground,
            leg_time_limit_s=leg["recommended_time_s"],
        )
        flaps = 0.0
        airbrake = False
        stall_warning = False

    pos, yaw, pitch, roll, speed, climb_rate, on_ground = spawn_at_airport("cairo", "paris")
    flaps = 0.0
    airbrake = False
    stall_warning = False
    suspension_dip = 0.0

    def rebuild_projections():
        nonlocal proj_mat, cockpit_ext_proj, cockpit_int_proj
        asp = float(win_w) / max(1.0, float(win_h))
        proj_mat = mat4_perspective(60.0, asp, 0.5, 22000.0)
        cockpit_ext_proj = mat4_perspective(64.0, asp, 0.5, 22000.0)
        cockpit_int_proj = mat4_perspective(64.0, asp, 0.04, 18.0)

    def apply_display_mode(want_fullscreen: bool):
        nonlocal win_w, win_h, is_fullscreen
        win_w, win_h, is_fullscreen = init_display_window(fullscreen=want_fullscreen)
        settings.fullscreen = is_fullscreen
        settings.save()
        ctx.viewport = (0, 0, win_w, win_h)
        try:
            ctx.multisample = True
        except Exception:
            pass
        hud_prog["u_sharpen"].value = 0.32 if win_w > WIDTH else 0.0
        rebuild_projections()

    proj_mat = mat4_perspective(60.0, float(win_w) / max(1.0, float(win_h)), 0.5, 22000.0)
    cockpit_ext_proj = mat4_perspective(64.0, float(win_w) / max(1.0, float(win_h)), 0.5, 22000.0)
    cockpit_int_proj = mat4_perspective(64.0, float(win_w) / max(1.0, float(win_h)), 0.04, 18.0)
    sim_time = 0.0
    time_of_day = TIME_PRESETS[time_idx][1]
    in_start_menu = True

    # Apply loaded Persistent User Settings (Audio, Default Camera, Display & Rebindable Key Binds)
    sfx.set_master_volumes(settings.music_volume, settings.sfx_volume)
    story_voices.set_master_volume(settings.sfx_volume)
    radio.set_master_volume(settings.music_volume)
    if settings.default_camera in cam_modes:
        cam_mode_idx = cam_modes.index(settings.default_camera)

    # Intro Pre-Opening Fullscreen Settle -> Splash -> Beat-Synced 3D Multi-Clip Cloud Trailer -> Interactive AAA Main Menu
    app_phase = "PRE_OPENING"  # "PRE_OPENING" -> "SPLASH" -> "TRAILER" -> "MENU" -> "PLAYING"
    menu_page = "ROOT"         # "ROOT" | "PLAY_ROLES" | "COMMERCIAL" | "ARMY" | "SETTINGS"
    root_focus_idx = 0         # 0=PLAY, 1=SETTINGS, 2=QUIT
    root_hover_anim = [0.0, 0.0, 0.0]
    rebinding_action: str | None = None
    active_slider: str | None = None
    selected_war_idx = -1      # -1 = Random Historical War, 0..len-1 = Specific War Theater
    pre_opening_t = 0.0
    PRE_OPENING_DUR = 2.6      # Explicit 2.6s post-load fullscreen settle delay so 100% of visuals are live before opening plays!
    splash_t = 0.0
    splash_frames = 0
    SPLASH_DUR = 6.2
    trailer_t = 0.0
    TRAILER_DUR = 24.0
    trailer_shot_idx = -1
    trailer_cut_flash = 0.0
    trailer_cloud_veil = 0.0
    trailer_war_setup = False
    cutscene2_t = 0.0
    CUTSCENE2_DUR = 11.2  # cs2_copilot (4.62s) + player_voice.mp3 (5.21s starting at 5.0s)
    cutscene2_emit_t = 0.0
    cutscene2_player_spoken = False
    cutscene3_t = 0.0
    CUTSCENE3_DUR = 9.4   # Medal.mp3 (7.18s) + Omar Khairat smooth fade-out!
    cutscene3_emit_t = 0.0
    cs3_stopped_pos = np.array([0.0, GROUND_Y, 0.0], dtype=np.float32)
    cs3_stopped_yaw = 0.0
    cutscene4_t = 0.0
    CUTSCENE4_DUR = 30.8  # Matches rec.mp3 (30.15s) + Raafat Al-Haggan smooth fade-out!
    cutscene_takeoff_t = 0.0
    CUTSCENE_TAKEOFF_DUR = 11.2  # Cinematic F-15 Dawn Takeoff scored with Omar Khairat!
    boss_approach_t = 0.0
    BOSS_APPROACH_DUR = 8.5      # Smooth cinematic approach into Boss Squadron (no checkpoints/teleport!)
    boss_approach_start_pos = np.array([0.0, 320.0, -2400.0], dtype=np.float32)
    boss_approach_end_pos = np.array([0.0, 265.0, -920.0], dtype=np.float32)
    boss_approach_yaw = 0.0
    cutscene5_t = 0.0
    CS5_VOICE_START_T = 1.6
    _cs5_voice_dur = story_voices.get_duration("cs5_sacrifice", 14.99)
    CS5_RAM_IMPACT_T = max(7.0, round(CS5_VOICE_START_T + _cs5_voice_dur + 0.25, 2))
    CUTSCENE5_DUR = round(CS5_RAM_IMPACT_T + 2.6, 2)  # Full tad7ya.mp3 final call -> ram impact -> fade to Funeral!
    cutscene5_emit_t = 0.0
    cs5_boss_pos = np.array([0.0, 380.0, 400.0], dtype=np.float32)
    cs5_boss_yaw = 0.0
    cs5_player_start = np.array([0.0, 350.0, 40.0], dtype=np.float32)
    cs5_voice_played = False
    cs5_rocket_hit_fx = False
    cs5_ram_exploded = False
    ending_credits_t = 0.0
    ENDING_CREDITS_DUR = 11.0
    ending_am_t = 0.0
    ENDING_AM_DUR = SPLASH_DUR  # Reuses the EXACT opening NeonSplashRenderer animation duration (6.2s)!
    ending_music_vol_cur = 0.68
    ending_music_faded = False
    story_fire_emit_t = 0.0
    menu_orbit_t = 0.0
    skip_rect = get_skip_intro_rect()

    # GTA-Style Hold-[R] Radio Wheel state
    radio_wheel_open = False
    radio_hover_slot = 0       # 0..3 stations, 4 = RADIO OFF
    radio_was_grabbed = False

    boss_music_active = False
    briefing_bg_music_active = False
    medal_bg_music_active = False
    takeoff_bg_music_active = False

    def stop_boss_music(fade_ms: int = 0):
        nonlocal boss_music_active
        if not boss_music_active:
            return
        boss_music_active = False
        try:
            if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                if fade_ms > 0:
                    pygame.mixer.music.fadeout(int(fade_ms))
                else:
                    pygame.mixer.music.stop()
        except Exception:
            pass

    def stop_briefing_bg_music(fade_ms: int = 0):
        nonlocal briefing_bg_music_active
        if not briefing_bg_music_active:
            return
        briefing_bg_music_active = False
        try:
            if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                if fade_ms > 0:
                    pygame.mixer.music.fadeout(int(fade_ms))
                else:
                    pygame.mixer.music.stop()
        except Exception:
            pass

    def stop_medal_bg_music(fade_ms: int = 0):
        nonlocal medal_bg_music_active
        if not medal_bg_music_active:
            return
        medal_bg_music_active = False
        try:
            if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                if fade_ms > 0:
                    pygame.mixer.music.fadeout(int(fade_ms))
                else:
                    pygame.mixer.music.stop()
        except Exception:
            pass

    def stop_takeoff_bg_music(fade_ms: int = 0):
        nonlocal takeoff_bg_music_active
        if not takeoff_bg_music_active:
            return
        takeoff_bg_music_active = False
        try:
            if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                if fade_ms > 0:
                    pygame.mixer.music.fadeout(int(fade_ms))
                else:
                    pygame.mixer.music.stop()
        except Exception:
            pass

    def apply_settings_audio():
        sfx.set_master_volumes(settings.music_volume, settings.sfx_volume)
        story_voices.set_master_volume(settings.sfx_volume)
        radio.set_master_volume(settings.music_volume)
        if boss_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            try:
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.62 * settings.music_volume)))
            except Exception:
                pass
        elif medal_bg_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            try:
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.30 * settings.music_volume)))
            except Exception:
                pass
        elif takeoff_bg_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            try:
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.72 * settings.music_volume)))
            except Exception:
                pass
        elif briefing_bg_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            try:
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.16 * settings.music_volume)))
            except Exception:
                pass
        elif app_phase in ("STORY_ENDING_FUNERAL", "STORY_ENDING_CREDITS", "STORY_ENDING_AM_LOGO") and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            try:
                pygame.mixer.music.set_volume(max(0.0, min(1.0, 0.68 * settings.music_volume)))
            except Exception:
                pass

    menu_music_active = False

    def begin_opening_splash():
        """Starts the Neon Studio Opening & Moth To A Flame strictly at t=0.00s AFTER fullscreen visuals have settled."""
        nonlocal app_phase, splash_t, splash_frames, menu_music_active
        app_phase = "SPLASH"
        splash_t = 0.0
        splash_frames = 0
        if not (menu_music_active and sfx.menu_music_playing and pygame.mixer.get_init() and pygame.mixer.music.get_busy()):
            menu_music_active = sfx.start_menu_music(MENU_SONG_PATH, volume=0.58, start_s=57.8)

    def enter_main_menu(page: str = "ROOT"):
        nonlocal app_phase, in_start_menu, menu_page, trailer_war_setup, radio_wheel_open
        nonlocal menu_music_active, rebinding_action, active_slider
        was_playing_flight = app_phase in (
            "PLAYING", "STORY_CUTSCENE", "STORY_CUTSCENE_2", "STORY_CUTSCENE_3",
            "STORY_CUTSCENE_4", "STORY_CUTSCENE_TAKEOFF", "STORY_BOSS_APPROACH",
            "STORY_CUTSCENE_5", "STORY_ENDING_FUNERAL",
            "STORY_ENDING_CREDITS", "STORY_ENDING_AM_LOGO",
        )
        cutscene_player.stop()
        story_voices.stop_all()
        sfx.stop_sinking()
        stop_boss_music(fade_ms=0)
        stop_medal_bg_music(fade_ms=0)
        stop_briefing_bg_music(fade_ms=0)
        stop_takeoff_bg_music(fade_ms=0)
        war_engine.stop_sortie()
        story.stop_session()
        story.load()
        app_phase = "MENU"
        in_start_menu = True
        menu_page = page
        radio_wheel_open = False
        rebinding_action = None
        active_slider = None
        if trailer_war_setup:
            war_engine.stop_sortie()
            effects.clear()
            trailer_war_setup = False
        # Strict menu-only audio: ALWAYS stop & unload any active FM radio track when entering any menu!
        if radio.active or was_playing_flight:
            sfx.stop_all_flight_sfx()
            sfx.menu_music_playing = False
            sfx.menu_music_loaded = False
            radio.stop(force_stop_mixer=True)
            menu_music_active = False
        # Seamless continuity: if Moth To A Flame is ALREADY playing from the splash/cutscene, DO NOT reload/restart!
        if menu_music_active and sfx.menu_music_playing and sfx.menu_music_loaded and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
            sfx.set_master_volumes(settings.music_volume, settings.sfx_volume)
        else:
            menu_music_active = sfx.start_menu_music(MENU_SONG_PATH, volume=0.56, start_s=57.8)

    menu_rects = get_menu_layout()
    retry_rect = get_gameover_retry_rect()
    gameover_menu_rect = get_gameover_menu_rect()
    boost_btn_rect = get_boost_button_rect()

    terrain_cell_size = WORLD_SIZE / WORLD_GRID_RES
    cloud_cell_size = WORLD_SIZE / 84.0

    # ALL heavy .obj, textures, shaders, world buffers & audio are now 100% loaded!
    # Silently pre-warm the splash/3D GPU shaders into VRAM, then show 100% ready screen and run
    # a 2.6-second fullscreen settle delay (PRE_OPENING) BEFORE starting Moth To A Flame & the Opening!
    ctx.screen.use()
    ctx.viewport = (0, 0, win_w, win_h)
    ctx.clear(0.032, 0.030, 0.052, 1.0)
    neon_splash.render(
        hud_prog, menu_vao, menu_tex,
        font_sm,
        0.0, SPLASH_DUR, (0, 0),
        program=program,
        dummy_tex=dummy_tex,
        plane_parts=plane_parts,
        unit_box_vao=unit_box_vao,
        proj_mat=proj_mat,
        aspect_ratio=float(win_w) / max(1.0, float(win_h)),
    )
    ctx.finish()
    present_loading(1.0, "FULLSCREEN VISUALS READY — STARTING OPENING...")
    pygame.event.clear()

    clock = pygame.time.Clock()
    clock.tick(60)  # Reset delta baseline AFTER asset loading & GPU pre-warm!
    warmup_frames = 0
    running = True

    while running:
        pygame.event.pump()
        raw_dt = clock.tick(60) / 1000.0
        # Clamp initial frames tightly so GPU/DWM fullscreen swap latency never jumps the timer!
        dt = min(raw_dt, 1.0 / 60.0) if warmup_frames < 5 else min(raw_dt, 0.05)
        warmup_frames += 1
        fps_val = clock.get_fps()
        sim_time += dt
        if app_phase == "PRE_OPENING":
            # Wait 2.6s of live 60-FPS fullscreen frames AFTER 100% load so visuals are 100% visible before opening starts!
            if warmup_frames > 2:
                pre_opening_t += dt
            if pre_opening_t >= PRE_OPENING_DUR:
                begin_opening_splash()
        elif app_phase == "SPLASH":
            # Frame 1 of SPLASH renders strictly at t=0.00s, advancing smoothly thereafter
            if splash_frames > 0:
                splash_t += dt
            splash_frames += 1
            if splash_t >= SPLASH_DUR:
                app_phase = "TRAILER"
                trailer_t = 0.0
                trailer_shot_idx = -1
                trailer_cut_flash = 0.9
        elif app_phase == "STORY_CUTSCENE_2":
            cutscene2_t += dt
            if cutscene2_t >= 5.0 and not cutscene2_player_spoken:
                cutscene2_player_spoken = True
                story_voices.play("cs2_player", volume=1.0)
            if cutscene2_t >= CUTSCENE2_DUR:
                story_voices.stop_all()
                start_story_act(2, auto_save=True)
        elif app_phase == "STORY_CUTSCENE_3":
            cutscene3_t += dt
            # Keep Omar Khairat ducked under Medal.mp3 (0.30) and fade out cleanly over final 2.2s!
            if medal_bg_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                base_m_v = 0.30 * settings.music_volume
                fade_span = 2.2
                rem_t = CUTSCENE3_DUR - cutscene3_t
                if rem_t <= fade_span:
                    u_fo = max(0.0, min(1.0, rem_t / fade_span))
                    vol_now = base_m_v * (u_fo * u_fo * (3.0 - 2.0 * u_fo))
                else:
                    vol_now = base_m_v
                try:
                    pygame.mixer.music.set_volume(max(0.0, min(1.0, vol_now)))
                except Exception:
                    pass
            if cutscene3_t >= CUTSCENE3_DUR:
                story_voices.stop_all()
                stop_medal_bg_music(fade_ms=0)
                start_story_cutscene4()
        elif app_phase == "STORY_CUTSCENE_4":
            cutscene4_t += dt
            # Smoothly fade out Raafat Al-Haggan theme over the final 3.4 seconds before Jet Takeoff!
            if briefing_bg_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                base_bg_v = 0.16 * settings.music_volume
                fade_span = 3.4
                rem_t = CUTSCENE4_DUR - cutscene4_t
                if rem_t <= fade_span:
                    u_fo = max(0.0, min(1.0, rem_t / fade_span))
                    vol_now = base_bg_v * (u_fo * u_fo * (3.0 - 2.0 * u_fo))
                else:
                    vol_now = base_bg_v
                try:
                    pygame.mixer.music.set_volume(max(0.0, min(1.0, vol_now)))
                except Exception:
                    pass
            if cutscene4_t >= CUTSCENE4_DUR:
                story_voices.stop_all()
                stop_briefing_bg_music(fade_ms=0)
                start_story_jet_takeoff(auto_save=True)
        elif app_phase == "STORY_CUTSCENE_TAKEOFF":
            cutscene_takeoff_t += dt
            # Score the F-15 Dawn Takeoff with Omar Khairat, fading cleanly over the final 2.2s!
            if takeoff_bg_music_active and pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                base_tk_v = 0.72 * settings.music_volume
                fade_span = 2.2
                rem_t = CUTSCENE_TAKEOFF_DUR - cutscene_takeoff_t
                if rem_t <= fade_span:
                    u_fo = max(0.0, min(1.0, rem_t / fade_span))
                    vol_now = base_tk_v * (u_fo * u_fo * (3.0 - 2.0 * u_fo))
                else:
                    vol_now = base_tk_v
                try:
                    pygame.mixer.music.set_volume(max(0.0, min(1.0, vol_now)))
                except Exception:
                    pass
            if cutscene_takeoff_t >= CUTSCENE_TAKEOFF_DUR:
                stop_takeoff_bg_music(fade_ms=0)
                start_story_boss_approach(auto_save=True)
        elif app_phase == "STORY_BOSS_APPROACH":
            boss_approach_t += dt
            if boss_approach_t >= BOSS_APPROACH_DUR:
                start_story_act(4, auto_save=True, reuse_war_engine=True)
        elif app_phase == "STORY_CUTSCENE_5":
            cutscene5_t += dt
            if cutscene5_t >= CS5_VOICE_START_T and not cs5_voice_played:
                cs5_voice_played = True
                story_voices.play("cs5_sacrifice", volume=1.0)
            if cutscene5_t >= CUTSCENE5_DUR:
                story_voices.stop_all()
                start_story_ending_funeral()
        elif app_phase == "STORY_ENDING_CREDITS":
            ending_credits_t += dt
            # Keep Doing It Wrong - Drake.mp3 at normal volume (0.68) across Funeral -> Credits!
            tgt_v = 0.68 * settings.music_volume
            ending_music_vol_cur += (tgt_v - ending_music_vol_cur) * min(1.0, 2.0 * dt)
            try:
                if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                    pygame.mixer.music.set_volume(max(0.0, min(1.0, ending_music_vol_cur)))
            except Exception:
                pass
            if ending_credits_t >= ENDING_CREDITS_DUR:
                start_story_ending_am_logo()
        elif app_phase == "STORY_ENDING_AM_LOGO":
            ending_am_t += dt
            if ending_am_t < (ENDING_AM_DUR - 1.8) and not ending_music_faded:
                tgt_v = 0.68 * settings.music_volume
                ending_music_vol_cur += (tgt_v - ending_music_vol_cur) * min(1.0, 1.8 * dt)
                try:
                    if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                        pygame.mixer.music.set_volume(max(0.0, min(1.0, ending_music_vol_cur)))
                except Exception:
                    pass
            if ending_am_t >= (ENDING_AM_DUR - 1.8) and not ending_music_faded:
                ending_music_faded = True
                try:
                    if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                        pygame.mixer.music.fadeout(1750)
                except Exception:
                    pass
            if ending_am_t >= ENDING_AM_DUR:
                enter_main_menu("ROOT")
        elif app_phase == "TRAILER":
            trailer_t += dt
            if trailer_cut_flash > 0.0:
                trailer_cut_flash = max(0.0, trailer_cut_flash - 4.2 * dt)
            if trailer_t >= TRAILER_DUR:
                enter_main_menu("ROOT")
        elif app_phase == "MENU":
            menu_orbit_t += dt
            # Hard menu-only audio invariant: radio is NEVER allowed to play in any menu screen!
            if radio.active:
                radio.stop(force_stop_mixer=True)
                sfx.menu_music_playing = False
                sfx.menu_music_loaded = False
                menu_music_active = sfx.start_menu_music(MENU_SONG_PATH, volume=0.56, start_s=57.8)
            if menu_page == "ROOT":
                m_now = to_ui_pos(pygame.mouse.get_pos())
                for ri, rk in enumerate(("root_play", "root_settings", "root_quit")):
                    tgt_h = 1.0 if (menu_rects[rk].collidepoint(m_now) or root_focus_idx == ri) else 0.0
                    root_hover_anim[ri] += (tgt_h - root_hover_anim[ri]) * min(1.0, 12.0 * dt)

        in_start_menu = app_phase != "PLAYING"

        show_crash_overlay = (
            app_phase == "PLAYING"
            and (
                career.game_over
                or (aircraft_state == "EXPLODED" and crash_timer >= 1.35)
                or (aircraft_state == "WATER_SINKING" and water_sink_time >= 3.2)
            )
        )
        if show_crash_overlay and radio.active:
            radio.stop(force_stop_mixer=True)

        def update_slider_from_x(sl_key: str, mx: int):
            tr = menu_rects["music_slider"] if sl_key == "music" else menu_rects["sfx_slider"]
            v_norm = max(0.0, min(1.0, (mx - tr.x) / max(1.0, float(tr.w))))
            if sl_key == "music":
                settings.music_volume = v_norm
            else:
                settings.sfx_volume = v_norm
            apply_settings_audio()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mpos = to_ui_pos(event.pos)
                if app_phase == "STORY_CUTSCENE":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        start_story_act(1, auto_save=True)
                elif app_phase == "STORY_CUTSCENE_2":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        story_voices.stop_all()
                        start_story_act(2, auto_save=True)
                elif app_phase == "STORY_CUTSCENE_3":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        story_voices.stop_all()
                        stop_medal_bg_music(fade_ms=0)
                        start_story_cutscene4()
                elif app_phase == "STORY_CUTSCENE_4":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        story_voices.stop_all()
                        stop_briefing_bg_music(fade_ms=0)
                        start_story_jet_takeoff(auto_save=True)
                elif app_phase == "STORY_CUTSCENE_TAKEOFF":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        stop_takeoff_bg_music(fade_ms=0)
                        start_story_boss_approach(auto_save=True)
                elif app_phase == "STORY_BOSS_APPROACH":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        start_story_act(4, auto_save=True, reuse_war_engine=True)
                elif app_phase == "STORY_CUTSCENE_5":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        story_voices.stop_all()
                        start_story_ending_funeral()
                elif app_phase == "STORY_ENDING_FUNERAL":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        start_story_ending_credits()
                elif app_phase == "STORY_ENDING_CREDITS":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        start_story_ending_am_logo()
                elif app_phase == "STORY_ENDING_AM_LOGO":
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        enter_main_menu("ROOT")
                elif app_phase in ("SPLASH", "TRAILER"):
                    if event.button == 1 and skip_rect.collidepoint(mpos):
                        enter_main_menu("ROOT")
                elif event.button == 3 and not in_start_menu and not show_crash_overlay:
                    rmb_dragging = True
                elif event.button == 2 and not in_start_menu:
                    freelook_yaw = 0.0
                    freelook_pitch = 0.0
                elif event.button == 1:
                    if app_phase == "MENU":
                        if menu_page == "ROOT":
                            if menu_rects["root_play"].collidepoint(mpos):
                                menu_page = "PLAY_ROLES"
                            elif menu_rects["root_settings"].collidepoint(mpos):
                                menu_page = "SETTINGS"
                                rebinding_action = None
                                active_slider = None
                            elif menu_rects["root_quit"].collidepoint(mpos):
                                running = False
                        elif menu_page == "SETTINGS":
                            if menu_rects["back_btn"].collidepoint(mpos):
                                rebinding_action = None
                                active_slider = None
                                settings.save()
                                menu_page = "ROOT"
                            elif menu_rects["music_slider"].inflate(16, 22).collidepoint(mpos):
                                active_slider = "music"
                                rebinding_action = None
                                update_slider_from_x("music", mpos[0])
                            elif menu_rects["sfx_slider"].inflate(16, 22).collidepoint(mpos):
                                active_slider = "sfx"
                                rebinding_action = None
                                update_slider_from_x("sfx", mpos[0])
                            elif menu_rects["cam_default_btn"].collidepoint(mpos):
                                rebinding_action = None
                                settings.default_camera = "COCKPIT" if settings.default_camera == "CHASE" else "CHASE"
                                if settings.default_camera in cam_modes:
                                    cam_mode_idx = cam_modes.index(settings.default_camera)
                                settings.save()
                            elif menu_rects["invert_pitch_btn"].collidepoint(mpos):
                                rebinding_action = None
                                settings.invert_pitch = not settings.invert_pitch
                                settings.save()
                            elif menu_rects["display_mode_btn"].collidepoint(mpos):
                                rebinding_action = None
                                apply_display_mode(not is_fullscreen)
                            elif menu_rects["reset_defaults_btn"].collidepoint(mpos):
                                rebinding_action = None
                                active_slider = None
                                settings.reset_defaults()
                                apply_settings_audio()
                                if settings.fullscreen != is_fullscreen:
                                    apply_display_mode(settings.fullscreen)
                                if settings.default_camera in cam_modes:
                                    cam_mode_idx = cam_modes.index(settings.default_camera)
                            else:
                                hit_kb = None
                                for act_k, kr in menu_rects["keybind_rects"].items():
                                    if kr.collidepoint(mpos):
                                        hit_kb = act_k
                                        break
                                rebinding_action = None if (hit_kb == rebinding_action) else hit_kb
                        elif menu_page in ("PLAY_ROLES", "HOME"):
                            if menu_rects["back_btn"].collidepoint(mpos):
                                menu_page = "ROOT"
                            elif menu_rects["home_commercial"].collidepoint(mpos):
                                if career.is_war_mode or career.is_story_mode:
                                    career.select_contract_by_id("free_flight")
                                menu_page = "COMMERCIAL"
                            elif menu_rects["home_army"].collidepoint(mpos):
                                career.select_contract_by_id("war_mode")
                                menu_page = "ARMY"
                            elif menu_rects["home_story"].collidepoint(mpos):
                                story.load()
                                menu_page = "STORY"
                        elif menu_rects["back_btn"].collidepoint(mpos):
                            menu_page = "PLAY_ROLES"
                        elif menu_page == "STORY":
                            if menu_rects["story_continue"].collidepoint(mpos) and story.has_save:
                                start_story_continue()
                            elif menu_rects["story_new_game"].collidepoint(mpos):
                                start_story_new_game()
                        elif menu_page == "ARMY":
                            if menu_rects["war_prev"].collidepoint(mpos):
                                n_ev = len(WAR_HISTORICAL_EVENTS)
                                selected_war_idx = (n_ev - 1) if selected_war_idx < 0 else (selected_war_idx - 1)
                            elif menu_rects["war_next"].collidepoint(mpos) or menu_rects["war_row"].collidepoint(mpos):
                                n_ev = len(WAR_HISTORICAL_EVENTS)
                                selected_war_idx = -1 if selected_war_idx >= (n_ev - 1) else (selected_war_idx + 1)
                            elif menu_rects["war_cam"].collidepoint(mpos):
                                cam_mode_idx = (cam_mode_idx + 1) % len(cam_modes)
                            elif menu_rects["start"].collidepoint(mpos):
                                career.select_contract_by_id("war_mode")
                                launch_selected_flight()
                        else:  # COMMERCIAL page
                            clicked_cont = False
                            for cname, crect in menu_rects["continents"].items():
                                if crect.collidepoint(mpos):
                                    continent_filter = cname
                                    filtered_indices = get_filtered_airport_indices(continent_filter, search_query)
                                    if dep_idx not in filtered_indices:
                                        dep_idx = filtered_indices[0]
                                    if dst_idx not in filtered_indices or dst_idx == dep_idx:
                                        dst_idx = cycle_filtered_airport(dep_idx, 1, dep_idx)
                                    clicked_cont = True
                                    break
                            if clicked_cont:
                                pass
                            elif menu_rects["free"].collidepoint(mpos):
                                career.select_contract_by_id("free_flight")
                                menu_focus_row = 0
                            elif menu_rects["medical"].collidepoint(mpos):
                                career.select_contract_by_id("medical_express")
                                menu_focus_row = 0
                            elif menu_rects["vip"].collidepoint(mpos):
                                career.select_contract_by_id("vip_charter")
                                menu_focus_row = 0
                            elif menu_rects["dep_prev"].collidepoint(mpos):
                                dep_idx = cycle_filtered_airport(dep_idx, -1, dst_idx)
                                menu_focus_row = 1
                            elif menu_rects["dep_next"].collidepoint(mpos) or menu_rects["dep_row"].collidepoint(mpos):
                                dep_idx = cycle_filtered_airport(dep_idx, 1, dst_idx)
                                menu_focus_row = 1
                            elif menu_rects["dst_prev"].collidepoint(mpos):
                                dst_idx = cycle_filtered_airport(dst_idx, -1, dep_idx)
                                menu_focus_row = 2
                            elif menu_rects["dst_next"].collidepoint(mpos) or menu_rects["dst_row"].collidepoint(mpos):
                                dst_idx = cycle_filtered_airport(dst_idx, 1, dep_idx)
                                menu_focus_row = 2
                            elif menu_rects["time_box"].collidepoint(mpos):
                                time_idx = (time_idx + 1) % len(TIME_PRESETS)
                                time_of_day = TIME_PRESETS[time_idx][1]
                                menu_focus_row = 3
                            elif menu_rects["weather_box"].collidepoint(mpos):
                                weather_idx = (weather_idx + 1) % len(WEATHER_PRESETS)
                                menu_focus_row = 4
                            elif menu_rects["cam_box"].collidepoint(mpos):
                                cam_mode_idx = (cam_mode_idx + 1) % len(cam_modes)
                                menu_focus_row = 5
                            elif menu_rects["start"].collidepoint(mpos):
                                if career.is_war_mode:
                                    career.select_contract_by_id("free_flight")
                                launch_selected_flight()
                    elif career.is_story_mode and story.campaign_victory and retry_rect.collidepoint(mpos):
                        start_story_new_game()
                    elif career.is_story_mode and story.campaign_victory and gameover_menu_rect.collidepoint(mpos):
                        enter_main_menu("ROOT")
                    elif show_crash_overlay and retry_rect.collidepoint(mpos):
                        launch_selected_flight()
                    elif show_crash_overlay and gameover_menu_rect.collidepoint(mpos):
                        enter_main_menu("ROOT")
                    elif radio_wheel_open and app_phase == "PLAYING" and not show_crash_overlay:
                        radio_hover_slot = compute_radio_wheel_hover(mpos, radio_hover_slot)
                        radio.select_station(radio_hover_slot if radio_hover_slot < 4 else -1)
                        if radio.active:
                            sfx.menu_music_playing = False
                            sfx.menu_music_loaded = False
                            menu_music_active = False
                            boss_music_active = False
                    elif war_engine.active and war_engine.show_briefing:
                        war_engine.show_briefing = False
                    elif not show_crash_overlay and boost_btn_rect.collidepoint(mpos):
                        if not engine_failed and not career.boost_recharging:
                            boost_toggle = not boost_toggle
                elif radio_wheel_open and event.button in (4, 5):
                    radio_hover_slot = (radio_hover_slot + (1 if event.button == 5 else -1)) % 5
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1 and active_slider is not None:
                    active_slider = None
                    settings.save()
                if event.button == 3:
                    rmb_dragging = False
            elif event.type == pygame.MOUSEMOTION:
                ui_mpos = to_ui_pos(event.pos)
                if app_phase == "MENU" and menu_page == "SETTINGS" and active_slider is not None:
                    update_slider_from_x(active_slider, ui_mpos[0])
                elif app_phase == "MENU" and menu_page == "ROOT":
                    for ri, rk in enumerate(("root_play", "root_settings", "root_quit")):
                        if menu_rects[rk].collidepoint(ui_mpos):
                            root_focus_idx = ri
                            break
                elif radio_wheel_open:
                    radio_hover_slot = compute_radio_wheel_hover(ui_mpos, radio_hover_slot)
                elif not in_start_menu and not show_crash_overlay and (rmb_dragging or freelook_locked):
                    dx_m, dy_m = event.rel
                    cur_mode = cam_modes[cam_mode_idx % len(cam_modes)]
                    sens = 0.0045
                    # Moving mouse LEFT (dx_m < 0) -> increase freelook_yaw (+X = LEFT); RIGHT -> decrease (-X = RIGHT)
                    if cur_mode == "COCKPIT":
                        freelook_yaw = max(-2.22, min(2.22, freelook_yaw - dx_m * sens))
                        freelook_pitch = max(-0.82, min(0.92, freelook_pitch - dy_m * sens))
                    else:
                        freelook_yaw = wrap_angle(freelook_yaw - dx_m * sens)
                        freelook_pitch = max(-0.48, min(0.95, freelook_pitch + dy_m * sens))
            elif event.type == pygame.KEYUP:
                if event.key == settings.keybinds["radio"] and radio_wheel_open:
                    radio_wheel_open = False
                    if app_phase == "PLAYING" and not show_crash_overlay and aircraft_state not in ("EXPLODED", "WATER_SINKING"):
                        radio.select_station(radio_hover_slot if radio_hover_slot < 4 else -1)
                        if radio.active:
                            sfx.menu_music_playing = False
                            sfx.menu_music_loaded = False
                            menu_music_active = False
                            boss_music_active = False
                            mission.status_banner = f"RADIO TUNED: {radio.station_name} ({radio.station_freq}) — {radio.track_title[:28]}"
                        else:
                            mission.status_banner = "FM RADIO TURNED OFF"
                        mission.banner_timer = 3.2
                    if radio_was_grabbed:
                        pygame.event.set_grab(True)
                        pygame.mouse.set_visible(False)
                        radio_was_grabbed = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN and (event.mod & pygame.KMOD_ALT):
                    apply_display_mode(not is_fullscreen)
                elif app_phase == "MENU" and menu_page == "SETTINGS" and rebinding_action is not None:
                    if event.key == pygame.K_ESCAPE:
                        rebinding_action = None
                    else:
                        settings.keybinds[rebinding_action] = int(event.key)
                        settings.save()
                        rebinding_action = None
                elif app_phase == "PRE_OPENING":
                    if event.key == pygame.K_ESCAPE:
                        enter_main_menu("ROOT")
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                        begin_opening_splash()
                elif app_phase == "STORY_CUTSCENE":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        start_story_act(1, auto_save=True)
                elif app_phase == "STORY_CUTSCENE_2":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        story_voices.stop_all()
                        start_story_act(2, auto_save=True)
                elif app_phase == "STORY_CUTSCENE_3":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        story_voices.stop_all()
                        stop_medal_bg_music(fade_ms=0)
                        start_story_cutscene4()
                elif app_phase == "STORY_CUTSCENE_4":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        story_voices.stop_all()
                        stop_briefing_bg_music(fade_ms=0)
                        start_story_jet_takeoff(auto_save=True)
                elif app_phase == "STORY_CUTSCENE_TAKEOFF":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        stop_takeoff_bg_music(fade_ms=0)
                        start_story_boss_approach(auto_save=True)
                elif app_phase == "STORY_BOSS_APPROACH":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        start_story_act(4, auto_save=True, reuse_war_engine=True)
                elif app_phase == "STORY_CUTSCENE_5":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        story_voices.stop_all()
                        start_story_ending_funeral()
                elif app_phase == "STORY_ENDING_FUNERAL":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        start_story_ending_credits()
                elif app_phase == "STORY_ENDING_CREDITS":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        start_story_ending_am_logo()
                elif app_phase == "STORY_ENDING_AM_LOGO":
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        enter_main_menu("ROOT")
                elif app_phase in ("SPLASH", "TRAILER"):
                    if event.key in (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_RETURN):
                        enter_main_menu("ROOT")
                elif event.key == pygame.K_ESCAPE:
                    if app_phase == "MENU" and menu_page == "COMMERCIAL" and search_query:
                        search_query = ""
                        filtered_indices = get_filtered_airport_indices(continent_filter, search_query)
                    elif app_phase == "MENU" and menu_page in ("COMMERCIAL", "ARMY", "STORY"):
                        menu_page = "PLAY_ROLES"
                    elif app_phase == "MENU" and menu_page in ("PLAY_ROLES", "HOME", "SETTINGS"):
                        if menu_page == "SETTINGS":
                            settings.save()
                        menu_page = "ROOT"
                    elif app_phase == "PLAYING":
                        freelook_locked = False
                        rmb_dragging = False
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)
                        enter_main_menu("ROOT")
                    else:
                        running = False
                elif event.key == pygame.K_m and not (app_phase == "MENU" and menu_page == "COMMERCIAL" and search_query):
                    if app_phase == "PLAYING":
                        freelook_locked = False
                        rmb_dragging = False
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)
                        enter_main_menu("ROOT")
                    elif menu_page != "SETTINGS":
                        app_phase = "PLAYING"
                        in_start_menu = False
                        menu_music_active = False
                        sfx.fadeout_menu_music(fade_ms=650)
                elif app_phase == "MENU":
                    if menu_page == "ROOT":
                        if event.key == pygame.K_UP:
                            root_focus_idx = (root_focus_idx - 1) % 3
                        elif event.key in (pygame.K_DOWN, pygame.K_TAB):
                            root_focus_idx = (root_focus_idx + 1) % 3
                        elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                            if root_focus_idx == 0:
                                menu_page = "PLAY_ROLES"
                            elif root_focus_idx == 1:
                                menu_page = "SETTINGS"
                            else:
                                running = False
                        elif event.key == pygame.K_1:
                            menu_page = "PLAY_ROLES"
                        elif event.key == pygame.K_2:
                            menu_page = "SETTINGS"
                        elif event.key == pygame.K_3:
                            running = False
                    elif menu_page == "SETTINGS":
                        if event.key == pygame.K_BACKSPACE:
                            settings.save()
                            menu_page = "ROOT"
                    elif menu_page in ("PLAY_ROLES", "HOME"):
                        if event.key in (pygame.K_1, pygame.K_LEFT):
                            if career.is_war_mode or career.is_story_mode:
                                career.select_contract_by_id("free_flight")
                            menu_page = "COMMERCIAL"
                        elif event.key == pygame.K_2:
                            career.select_contract_by_id("war_mode")
                            menu_page = "ARMY"
                        elif event.key in (pygame.K_3, pygame.K_RIGHT):
                            story.load()
                            menu_page = "STORY"
                        elif event.key == pygame.K_BACKSPACE:
                            menu_page = "ROOT"
                    elif menu_page == "STORY":
                        if event.key == pygame.K_BACKSPACE:
                            menu_page = "PLAY_ROLES"
                        elif event.key == pygame.K_c and story.has_save:
                            start_story_continue()
                        elif event.key == pygame.K_n:
                            start_story_new_game()
                        elif event.key == pygame.K_RETURN:
                            if story.has_save:
                                start_story_continue()
                            else:
                                start_story_new_game()
                    elif menu_page == "ARMY":
                        n_ev = len(WAR_HISTORICAL_EVENTS)
                        if event.key == pygame.K_LEFT:
                            selected_war_idx = (n_ev - 1) if selected_war_idx < 0 else (selected_war_idx - 1)
                        elif event.key == pygame.K_RIGHT:
                            selected_war_idx = -1 if selected_war_idx >= (n_ev - 1) else (selected_war_idx + 1)
                        elif event.key == pygame.K_c:
                            cam_mode_idx = (cam_mode_idx + 1) % len(cam_modes)
                        elif event.key == pygame.K_BACKSPACE:
                            menu_page = "PLAY_ROLES"
                        elif event.key == pygame.K_RETURN:
                            career.select_contract_by_id("war_mode")
                            launch_selected_flight()
                    else:  # COMMERCIAL page keyboard navigation
                        if event.key == pygame.K_BACKSPACE:
                            if search_query:
                                search_query = search_query[:-1]
                                filtered_indices = get_filtered_airport_indices(continent_filter, search_query)
                                if dep_idx not in filtered_indices:
                                    dep_idx = filtered_indices[0]
                            else:
                                menu_page = "PLAY_ROLES"
                        elif event.key == pygame.K_UP:
                            menu_focus_row = (menu_focus_row - 1) % 7
                        elif event.key in (pygame.K_DOWN, pygame.K_TAB):
                            menu_focus_row = (menu_focus_row + 1) % 7
                        elif event.key == pygame.K_LEFT:
                            if menu_focus_row == 0:
                                civil_ids = ["free_flight", "medical_express", "vip_charter"]
                                ci = civil_ids.index(career.contract.id) if career.contract.id in civil_ids else 0
                                career.select_contract_by_id(civil_ids[(ci - 1) % len(civil_ids)])
                            elif menu_focus_row == 1:
                                dep_idx = cycle_filtered_airport(dep_idx, -1, dst_idx)
                            elif menu_focus_row == 2:
                                dst_idx = cycle_filtered_airport(dst_idx, -1, dep_idx)
                            elif menu_focus_row == 3:
                                time_idx = (time_idx - 1) % len(TIME_PRESETS)
                                time_of_day = TIME_PRESETS[time_idx][1]
                            elif menu_focus_row == 4:
                                weather_idx = (weather_idx - 1) % len(WEATHER_PRESETS)
                            elif menu_focus_row == 5:
                                cam_mode_idx = (cam_mode_idx - 1) % len(cam_modes)
                        elif event.key == pygame.K_RIGHT:
                            if menu_focus_row == 0:
                                civil_ids = ["free_flight", "medical_express", "vip_charter"]
                                ci = civil_ids.index(career.contract.id) if career.contract.id in civil_ids else 0
                                career.select_contract_by_id(civil_ids[(ci + 1) % len(civil_ids)])
                            elif menu_focus_row == 1:
                                dep_idx = cycle_filtered_airport(dep_idx, 1, dst_idx)
                            elif menu_focus_row == 2:
                                dst_idx = cycle_filtered_airport(dst_idx, 1, dep_idx)
                            elif menu_focus_row == 3:
                                time_idx = (time_idx + 1) % len(TIME_PRESETS)
                                time_of_day = TIME_PRESETS[time_idx][1]
                            elif menu_focus_row == 4:
                                weather_idx = (weather_idx + 1) % len(WEATHER_PRESETS)
                            elif menu_focus_row == 5:
                                cam_mode_idx = (cam_mode_idx + 1) % len(cam_modes)
                        elif event.key == pygame.K_RETURN:
                            if career.is_war_mode:
                                career.select_contract_by_id("free_flight")
                            launch_selected_flight()
                        elif event.unicode and (event.unicode.isalnum() or event.unicode == " ") and len(search_query) < 16:
                            search_query += event.unicode
                            filtered_indices = get_filtered_airport_indices(continent_filter, search_query)
                            if filtered_indices:
                                if menu_focus_row == 2:
                                    dst_idx = filtered_indices[0]
                                else:
                                    dep_idx = filtered_indices[0]
                                    if dst_idx == dep_idx and len(filtered_indices) > 1:
                                        dst_idx = filtered_indices[1]
                elif career.is_story_mode and story.campaign_victory:
                    if event.key in (pygame.K_RETURN, pygame.K_r):
                        start_story_new_game()
                    elif event.key in (pygame.K_m, pygame.K_ESCAPE):
                        enter_main_menu("ROOT")
                elif show_crash_overlay:
                    if event.key in (pygame.K_RETURN, pygame.K_BACKSPACE, pygame.K_r):
                        launch_selected_flight()
                else:
                    is_ctrl = bool(event.mod & pygame.KMOD_CTRL)
                    if event.key == pygame.K_BACKSPACE or (event.key == pygame.K_r and is_ctrl):
                        radio_wheel_open = False
                        if career.is_story_mode:
                            start_story_act(story.current_act, auto_save=False)
                        elif career.is_war_mode:
                            launch_selected_flight()
                        else:
                            leg = mission.current_leg
                            pos, yaw, pitch, roll, speed, climb_rate, on_ground = spawn_at_airport(leg["from_id"], leg["to_id"])
                            flaps = 0.0
                            airbrake = False
                            stall_warning = False
                            boost_toggle = False
                            speed_boost = False
                            mission.reset_for_leg(mission.leg_index, "POSITION RESET TO RUNWAY")
                            career.reset_for_new_flight(keep_fuel_if_on_ground=False, leg_time_limit_s=leg["recommended_time_s"])
                    elif event.key == settings.keybinds["radio"] and not is_ctrl:
                        if not radio_wheel_open:
                            radio_wheel_open = True
                            radio_hover_slot = radio.station_idx if (radio.active and 0 <= radio.station_idx < 4) else 0
                            radio_was_grabbed = bool(freelook_locked)
                            if radio_was_grabbed:
                                pygame.event.set_grab(False)
                                pygame.mouse.set_visible(True)
                    elif radio_wheel_open and event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                        radio_hover_slot = event.key - pygame.K_1
                    elif radio_wheel_open and event.key == pygame.K_LEFT:
                        radio_hover_slot = (radio_hover_slot - 1) % 5
                    elif radio_wheel_open and event.key == pygame.K_RIGHT:
                        radio_hover_slot = (radio_hover_slot + 1) % 5
                    elif event.key == pygame.K_RETURN and war_engine.active and war_engine.show_briefing:
                        war_engine.show_briefing = False
                    elif event.key == settings.keybinds["boost"]:
                        if not engine_failed and not career.boost_recharging:
                            boost_toggle = not boost_toggle
                    elif event.key in (pygame.K_LSHIFT, pygame.K_RSHIFT):
                        if career.is_free_flight and not engine_failed:
                            boost_toggle = not boost_toggle
                    elif event.key in (pygame.K_LALT, pygame.K_RALT):
                        freelook_locked = not freelook_locked
                        pygame.event.set_grab(freelook_locked)
                        pygame.mouse.set_visible(not freelook_locked)
                    elif event.key == pygame.K_HOME:
                        freelook_yaw = 0.0
                        freelook_pitch = 0.0
                    elif event.key == pygame.K_n and aircraft_state == "FLYING":
                        advance_to_next_leg()
                    elif event.key == pygame.K_RETURN and mission.awaiting_next_leg and aircraft_state == "FLYING":
                        advance_to_next_leg()
                    elif event.key == pygame.K_l:
                        time_idx = (time_idx + 1) % len(TIME_PRESETS)
                        time_of_day = TIME_PRESETS[time_idx][1]
                    elif event.key == settings.keybinds["weather"]:
                        weather_idx = (weather_idx + 1) % len(WEATHER_PRESETS)
                    elif event.key == settings.keybinds["flaps"]:
                        flaps = 0.5 if flaps < 0.25 else (1.0 if flaps < 0.75 else 0.0)
                    elif event.key == settings.keybinds["brake"]:
                        airbrake = not airbrake
                    elif event.key == settings.keybinds["map"]:
                        minimap_local_zoom = not minimap_local_zoom
                    elif event.key == settings.keybinds["camera"]:
                        cam_mode_idx = (cam_mode_idx + 1) % len(cam_modes)
                        freelook_yaw = 0.0
                        freelook_pitch = 0.0
                    elif event.key == pygame.K_f:
                        # Disable mid-air repair while airborne or falling from a lightning strike!
                        if aircraft_state == "LIGHTNING_FALL" or not on_ground:
                            mission.status_banner = "CANNOT REPAIR IN MID-AIR — LAND SAFELY OR PRESS [BKSP] RESET"
                            mission.banner_timer = 4.0
                        else:
                            if engine_failed and abs(speed) <= 4.0:
                                engine_failed = False
                                storm_exposure = 0.0
                                mission.status_banner = "GROUND REPAIRS COMPLETE — ENGINES RESTORED"
                                mission.banner_timer = 5.0
                            career.refuel_on_ground(on_ground, speed)
                    elif event.key == pygame.K_1:
                        career.buy_upgrade("tank")
                    elif event.key == pygame.K_2:
                        career.buy_upgrade("engine")
                    elif event.key == pygame.K_3:
                        career.buy_upgrade("airframe")

        keys = pygame.key.get_pressed()
        weather = WEATHER_PRESETS[weather_idx % len(WEATHER_PRESETS)]
        light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(time_of_day)

        if not in_start_menu:
            effects.update(dt)
            weather_engine.update(dt, sim_time, weather, pos, on_ground, yaw=yaw)
            ocean_ships.update(dt, float(pos[0]), float(pos[2]))
            if weather_engine.just_flashed:
                if weather_engine.was_direct_strike:
                    sfx.queue_thunder(delay_s=0.05, volume=0.36)
                else:
                    dist_norm = max(0.0, min(1.0, weather_engine.last_bolt_dist / 1200.0))
                    sfx.queue_thunder(delay_s=0.24 + dist_norm * 0.50, volume=0.28 - dist_norm * 0.14)

        if not in_start_menu and aircraft_state == "EXPLODED":
            crash_timer += dt
            fwd_xz = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)

        elif not in_start_menu and aircraft_state == "WATER_SINKING":
            water_sink_time += dt
            speed = max(0.0, speed - (18.0 + speed * 1.65) * dt)
            fwd_xz = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            pos[0] += fwd_xz[0] * speed * dt
            pos[2] += fwd_xz[2] * speed * dt

            roll += (0.06 * math.sin(sim_time * 2.1) - roll) * min(1.0, 2.5 * dt)
            target_p = -0.14 if water_sink_time > 1.8 else (0.05 * math.sin(sim_time * 2.6))
            pitch += (target_p - pitch) * min(1.0, 2.0 * dt)

            if water_sink_time < 1.8:
                pos[1] = SEA_LEVEL_Y + 0.55 + math.sin(sim_time * 2.8) * 0.45 - water_sink_time * 0.45
                if speed > 8.0 and random.random() < 0.45:
                    effects.spawn_water_splash(pos, intensity=0.35)
            else:
                sink_vel = 3.2 + (water_sink_time - 1.8) * 0.8
                pos[1] = max(SEA_LEVEL_Y - 18.0, float(pos[1]) - sink_vel * dt)

        elif not in_start_menu and aircraft_state == "LIGHTNING_FALL":
            # Non-recoverable lightning-struck engine-out falling descent toward ground/water
            engine_failed = True
            speed_boost = False
            throttle_vis += (0.0 - throttle_vis) * min(1.0, 4.0 * dt)
            # Progressive nose-down pitch & damaged-wing roll with aerodynamic buffeting
            target_fall_roll = spiral_dir * 0.42 + 0.14 * math.sin(sim_time * 3.8)
            roll += (target_fall_roll - roll) * min(1.0, 1.8 * dt)
            yaw = wrap_angle(yaw + math.sin(roll) * 0.28 * dt)
            pitch = max(-0.56, pitch - 0.18 * dt)
            climb_rate = max(-36.0, climb_rate - 10.5 * dt)
            speed = max(36.0, min(135.0, speed - math.sin(pitch) * 14.0 * dt - 3.2 * dt))

            fwd_xz = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            pos[0] += fwd_xz[0] * speed * dt
            pos[2] += fwd_xz[2] * speed * dt
            pos[1] += climb_rate * dt

            engine_smoke_accum += dt
            if engine_smoke_accum >= 0.055:
                engine_smoke_accum = 0.0
                m_cur = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                effects.emit_damage_smoke(pos, yaw, roll, spiral_dir, m_plane=m_cur)

            pt_geo = evaluate_world_point(float(pos[0]), float(pos[2]))
            is_water_impact = pt_geo["water_mask"] > 0.40
            if is_water_impact:
                # Over water: strictly water splash + gradual sinking (NEVER fire explosion!)
                if float(pos[1]) <= SEA_LEVEL_Y + 2.8:
                    trigger_water_ditching("LIGHTNING STRIKE — WATER CRASH & SINKING")
            elif float(pos[1]) <= max(pt_geo["land_height"], 0.0) + GROUND_Y:
                pos[1] = max(pt_geo["land_height"], 0.0) + GROUND_Y
                trigger_explosion("CRASHED AFTER LIGHTNING STRIKE")

        elif not in_start_menu and aircraft_state == "DAMAGED_SPIRAL":
            roll = wrap_angle(roll + spiral_dir * 1.75 * dt)
            yaw = wrap_angle(yaw + spiral_dir * 0.62 * dt)
            pitch = max(-0.68, pitch - 0.34 * dt)
            climb_rate = max(-42.0, climb_rate - 14.0 * dt)
            speed = max(32.0, min(145.0, speed - math.sin(pitch) * 18.0 * dt - 4.0 * dt))

            fwd_xz = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            pos[0] += fwd_xz[0] * speed * dt
            pos[2] += fwd_xz[2] * speed * dt
            pos[1] += climb_rate * dt

            spiral_smoke_accum += dt
            if spiral_smoke_accum >= 0.04:
                spiral_smoke_accum = 0.0
                effects.emit_damage_smoke(pos, yaw, roll, spiral_dir)

            pt_geo = evaluate_world_point(float(pos[0]), float(pos[2]))
            is_water_spiral = pt_geo["water_mask"] > 0.40
            if is_water_spiral:
                if float(pos[1]) <= SEA_LEVEL_Y + 2.8:
                    trigger_water_ditching("SPIRALED INTO OCEAN")
            elif float(pos[1]) <= max(pt_geo["land_height"], 0.0) + GROUND_Y:
                pos[1] = max(pt_geo["land_height"], 0.0) + GROUND_Y
                trigger_explosion("CRASHED AFTER LOSS OF CONTROL")

        elif not in_start_menu and not career.game_over:
            cycle_rate = 1.6 if keys[pygame.K_t] else 0.015
            time_of_day = (time_of_day + cycle_rate * dt) % 24.0
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(time_of_day)

            kb = settings.keybinds
            throttle = 0.0
            if keys[kb["throttle_up"]]:
                throttle += 1.0
            if keys[kb["throttle_down"]]:
                throttle -= 1.0
            if career.out_of_fuel and not on_ground:
                throttle = min(throttle, 0.0)
            if engine_failed:
                speed_boost = False
                throttle = min(throttle, 0.14)

            target_t_vis = 1.0 if throttle > 0.0 else (0.0 if throttle < 0.0 else min(1.0, max(0.0, speed / max(MAX_SPEED, 1.0))))
            if engine_failed:
                target_t_vis = min(target_t_vis, 0.15)
            throttle_vis += (target_t_vis - throttle_vis) * min(1.0, 5.0 * dt)

            steer_input = 0.0
            if keys[kb["steer_left"]] or keys[pygame.K_LEFT]:
                steer_input += 1.0
            if keys[kb["steer_right"]] or keys[pygame.K_RIGHT]:
                steer_input -= 1.0

            pitch_input = 0.0
            if keys[kb["pitch_up"]]:
                pitch_input += 1.0
            if keys[kb["pitch_down"]]:
                pitch_input -= 1.0
            if settings.invert_pitch:
                pitch_input = -pitch_input

            is_combat_jet = career.is_war_mode or story.is_fighter_act
            level_assist = False if is_combat_jet else bool(keys[kb["fire"]])

            # Recharging Boost / Afterburner Energy Bar (Free Flight = unrestricted; Career, War & Story = drain + recharge!)
            shift_held = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] or keys[kb["boost"]])
            wants_boost = boost_toggle if career.is_free_flight else (shift_held or boost_toggle)
            speed_boost = career.update_boost(dt, wants_boost, engine_failed=engine_failed)
            if career.boost_recharging:
                boost_toggle = False

            was_on_ground = on_ground
            prev_climb_rate = climb_rate
            # Controlled, enjoyable F-15 fighter speed (afterburner SHIFT = controlled burst); Act 2 Engine Fire = reduced thrust!
            war_spd_bonus = 0.94 if is_combat_jet else (0.74 if story.is_engine_fire_act else 1.0)
            boost_mult = (1.42 if is_combat_jet else 2.0) if (speed_boost and not engine_failed and not story.is_engine_fire_act) else 1.0
            effective_max_speed = MAX_SPEED * war_spd_bonus * career.upgrades.speed_mult * boost_mult * (1.0 - flaps * 0.22)
            if engine_failed:
                effective_max_speed = min(effective_max_speed, 56.0)
            handling = career.upgrades.handling_mult * (1.24 if is_combat_jet else (0.86 if story.is_engine_fire_act else 1.0))
            brake_grip = float(weather["brake_grip"])

            # War Mode / Story Act 2: [SPACE] (or rebound Fire key) 20mm Vulcan Cannon Firing + Combat AI
            if is_combat_jet and war_engine.active:
                gun_firing = bool(keys[kb["fire"]]) and aircraft_state == "FLYING"
                if gun_firing:
                    war_engine.fire_player_gun(pos, yaw, pitch, roll, dt)
                war_res = war_engine.update(dt, sim_time, pos, yaw, aircraft_state == "FLYING", effects)
                if career.is_war_mode and war_engine.kills > career.war_high_score:
                    career.record_war_kills(war_engine.kills)
                for e_dist in war_res.get("explosion_dists", []):
                    sfx.play_explosion(
                        volume=0.68,
                        distance_m=e_dist,
                        in_cockpit=(cam_modes[cam_mode_idx % len(cam_modes)] == "COCKPIT"),
                    )
                if war_res.get("boss_defeated") and career.is_story_mode and story.current_act == 4:
                    story.boss_hp = 0.0
                    story.boss_defeated = True
                    story.total_story_kills += 1
                    start_story_cutscene5(war_res.get("boss_pos"), float(war_res.get("boss_yaw", 0.0)))
                    continue
                if war_res["player_killed"]:
                    pt_w = evaluate_world_point(float(pos[0]), float(pos[2]))
                    if pt_w["water_mask"] > 0.40:
                        if career.is_war_mode:
                            career.record_war_kills(war_engine.kills)
                        trigger_water_ditching("SHOT DOWN OVER SEA — F-15 LOST")
                        career.trigger_game_over("SHOT DOWN OVER SEA — F-15 LOST")
                    else:
                        trigger_explosion("SHOT DOWN IN COMBAT — F-15 DESTROYED")
            else:
                gun_firing = False

            pt_geo = evaluate_world_point(float(pos[0]), float(pos[2]))
            ground_elev = pt_geo["land_height"]
            over_water = pt_geo["water_mask"] > 0.50
            surface_y = (SEA_LEVEL_Y if over_water else max(ground_elev, 0.0)) + GROUND_Y

            # --- Thunderstorm ATC Safe Altitude + Windy Weather Landing Advisory ---
            alt_m_now = max(0.0, float(pos[1]) - GROUND_Y)
            if strike_cooldown > 0.0:
                strike_cooldown = max(0.0, strike_cooldown - dt)
            if not career.is_war_mode and weather["id"] == "thunderstorm" and not on_ground:
                in_band = ATC_STORM_HAZARD_MIN_M <= alt_m_now <= ATC_STORM_HAZARD_MAX_M
                atc_is_hazard = in_band
                if in_band:
                    storm_exposure += dt
                    rem_s = max(0.0, 6.5 - storm_exposure)
                    atc_banner_text = (
                        f"!! STORM HAZARD ({int(ATC_STORM_HAZARD_MIN_M)}-{int(ATC_STORM_HAZARD_MAX_M)}m) — CLIMB >{int(ATC_STORM_HAZARD_MAX_M)}m OR DESCEND <{int(ATC_STORM_HAZARD_MIN_M)}m ({rem_s:.1f}s) !!"
                    )
                    if storm_exposure >= 6.5 and strike_cooldown <= 0.0:
                        weather_engine.spawn_direct_strike(pos, yaw=yaw)
                        sfx.queue_thunder(delay_s=0.05, volume=0.36)
                        sfx.play_crash_falling()
                        effects.trigger_shake(1.3, 2.4)
                        engine_failed = True
                        speed_boost = False
                        boost_toggle = False
                        storm_exposure = 0.0
                        strike_cooldown = 20.0
                        spiral_dir = 1.0 if random.random() >= 0.5 else -1.0
                        aircraft_state = "LIGHTNING_FALL"
                        climb_rate = min(climb_rate, -5.0)
                        mission.status_banner = "MAYDAY! LIGHTNING STRIKE — ENGINE FIRE & FALLING! ([BKSP] RESET)"
                        mission.banner_timer = 10.0
                else:
                    storm_exposure = max(0.0, storm_exposure - dt * 1.4)
                    if alt_m_now < 340.0 and not over_water:
                        atc_is_hazard = True
                        atc_banner_text = "ADVISORY: STRONG CROSSWINDS — LANDING IS DIFFICULT, CONSIDER WAITING FOR CALM WEATHER"
                    else:
                        atc_banner_text = f"ATC STORM CLEARANCE OK — STAY ABOVE {int(ATC_STORM_HAZARD_MAX_M)}m OR BELOW {int(ATC_STORM_HAZARD_MIN_M)}m"
            elif not career.is_war_mode and weather["id"] == "windy" and not on_ground:
                storm_exposure = max(0.0, storm_exposure - dt * 2.0)
                nearest_aps = get_nearest_airports(float(pos[0]), float(pos[2]), limit=1)
                near_rwy = bool(nearest_aps) and math.hypot(float(pos[0]) - nearest_aps[0]["pos"][0], float(pos[2]) - nearest_aps[0]["pos"][1]) < 4600.0
                if near_rwy or alt_m_now < 340.0 or climb_rate < -2.5:
                    atc_is_hazard = True
                    atc_banner_text = "ADVISORY: STRONG CROSSWINDS — LANDING IS DIFFICULT, CONSIDER WAITING FOR CALM WEATHER"
                else:
                    atc_is_hazard = False
                    atc_banner_text = ""
            elif career.is_war_mode and war_engine.active and war_engine.status_alert_timer > 0.0 and not war_engine.show_briefing:
                storm_exposure = 0.0
                atc_is_hazard = war_engine.damage_flash > 0.1 or war_engine.player_hp <= 35.0
                atc_banner_text = war_engine.status_alert
            else:
                storm_exposure = max(0.0, storm_exposure - dt * 2.0)
                atc_banner_text = ""
                atc_is_hazard = False

            # Trailing dark smoke & occasional sparks while engines are damaged from lightning
            if engine_failed:
                engine_smoke_accum += dt
                if engine_smoke_accum >= 0.075:
                    engine_smoke_accum = 0.0
                    effects.emit_damage_smoke(pos, yaw, roll, 0.35)

            # Low-altitude plane-to-water downwash spray particles
            if over_water and not on_ground:
                alt_over_sea = max(0.0, float(pos[1]) - SEA_LEVEL_Y)
                if alt_over_sea < 58.0 and speed > 18.0:
                    spray_accum += dt
                    if spray_accum >= 0.05:
                        spray_accum = 0.0
                        effects.emit_water_downwash_spray(pos, alt_over_sea)

            suspension_dip += (0.0 - suspension_dip) * min(1.0, 7.5 * dt)

            if on_ground:
                stall_warning = False
                roll += (0.0 - roll) * min(1.0, 10.0 * dt)

                brake_mult = (2.15 if airbrake else 1.0) * brake_grip
                if throttle > 0.0:
                    accel_g = throttle * 26.0 * boost_mult * (1.0 - 0.35 * float(airbrake))
                    speed = min(effective_max_speed, speed + accel_g * dt)
                elif throttle < 0.0:
                    if speed > 0.8:
                        # Realistic wheel brakes + spoilers/reverse thrust deceleration on landing rollout
                        speed = max(0.0, speed - 42.0 * brake_mult * dt)
                    else:
                        speed = max(MIN_SPEED, speed - 16.0 * dt)
                else:
                    roll_drag = (8.5 * brake_grip + (28.0 * brake_grip if airbrake else 0.0) + flaps * 6.5) * dt
                    if abs(speed) <= roll_drag:
                        speed = 0.0
                    else:
                        speed -= math.copysign(roll_drag, speed)

                steer_auth = min(1.0, abs(speed) / 16.0) if abs(speed) > 0.2 else 0.0
                turn_dir = 1.0 if speed >= 0.0 else -1.0
                yaw = wrap_angle(yaw + steer_input * 0.42 * handling * steer_auth * turn_dir * dt)
                # Gentle runway centerline alignment & crab straightening on rollout when pilot isn't actively steering
                if abs(steer_input) < 0.05 and abs(speed) > 8.0 and pt_geo["air_flat"] > 0.98:
                    rwy_axis = 0.0 if math.cos(yaw) >= 0.0 else math.pi
                    rwy_err = wrap_angle(rwy_axis - yaw)
                    if abs(rwy_err) < 0.36:
                        yaw = wrap_angle(yaw + rwy_err * min(1.0, 1.35 * brake_grip * dt))

                vr_speed = TAKEOFF_SPEED * (1.0 - flaps * 0.14)
                # Smooth nose rotation on the runway — zero sudden pitch snap or vertical hop!
                if speed >= vr_speed * 0.78 and pitch_input > 0.0:
                    target_pitch = 0.14
                    pitch += (target_pitch - pitch) * min(1.0, 2.6 * dt)
                elif speed >= vr_speed * 1.45 and pitch_input >= 0.0:
                    target_pitch = 0.08
                    pitch += (target_pitch - pitch) * min(1.0, 1.8 * dt)
                else:
                    pitch += (0.0 - pitch) * min(1.0, 5.0 * dt)

                can_rotate_liftoff = (speed >= vr_speed and pitch_input > 0.0 and pitch >= 0.05)
                can_auto_liftoff = (speed >= vr_speed * 1.50 and pitch_input >= 0.0 and pitch >= 0.035)
                if can_rotate_liftoff or can_auto_liftoff:
                    on_ground = False
                    # Continuous, zero-jump initial climb rate (ramped smoothly by airborne aerodynamics)
                    climb_rate = max(0.6, math.sin(pitch) * speed * 0.16)
                    if mission.awaiting_next_leg:
                        advance_to_next_leg()
                    elif career.flight_timer < 1.0:
                        career.reset_for_new_flight(
                            keep_fuel_if_on_ground=True,
                            on_ground=False,
                            leg_time_limit_s=mission.current_leg["recommended_time_s"],
                        )
                else:
                    climb_rate = 0.0
                    if pt_geo["air_flat"] > 0.98:
                        pos[1] = GROUND_Y
                    else:
                        pos[1] += (surface_y - float(pos[1])) * min(1.0, 12.0 * dt)
            else:
                if career.is_war_mode:
                    # Smooth, Natural F-15 Fighter Jet Handling (authoritative bank & turn, never twitchy!)
                    target_roll = steer_input * 0.94
                    roll_rate = (3.4 if steer_input != 0.0 else 2.8) * handling
                    roll += (target_roll - roll) * min(1.0, roll_rate * dt)
                    roll = max(-1.02, min(1.02, roll + weather_engine.turb_roll * dt))

                    ab_turn_mult = 1.16 if speed_boost else 1.0
                    speed_turn = max(0.72, min(1.22, speed / 90.0))
                    clamped_r = max(-0.88, min(0.88, roll))
                    turn_rate = (math.tan(clamped_r) * 0.44 + steer_input * 0.12) * speed_turn * ab_turn_mult
                    yaw = wrap_angle(yaw + turn_rate * dt)

                    eff_stall = STALL_SPEED * 0.85
                    stall_warning = (speed < eff_stall) and (float(pos[1]) > surface_y + 8.0)
                    if stall_warning:
                        desired_pitch = -0.18
                    elif pitch_input != 0.0:
                        desired_pitch = pitch_input * 0.58
                    else:
                        desired_pitch = 0.0
                    pitch += (desired_pitch - pitch) * min(1.0, 3.2 * handling * dt)
                    pitch = max(-0.64, min(0.64, pitch + weather_engine.turb_pitch * dt))

                    lift_ratio = min(1.45, max(0.0, (speed / max(TAKEOFF_SPEED, 1.0)) ** 1.55))
                    gravity_sink = max(0.0, (1.0 - lift_ratio) * 14.0)
                    bank_sink = (1.0 - math.cos(roll)) * 2.0
                    target_climb = math.sin(pitch) * min(speed, MAX_SPEED * 1.35) * 0.62 - gravity_sink - bank_sink + weather_engine.turb_bump_y
                    climb_rate += (target_climb - climb_rate) * min(1.0, 3.8 * dt)
                else:
                    target_roll = 0.0 if level_assist else (steer_input * 0.56)
                    roll_rate = (2.6 if steer_input != 0.0 else 2.2) * handling
                    roll += (target_roll - roll) * min(1.0, roll_rate * dt)
                    roll = max(-0.68, min(0.68, roll + weather_engine.turb_roll * dt))

                    speed_turn = max(0.55, min(1.18, speed / 78.0))
                    turn_rate = (math.tan(roll) * 0.36 + steer_input * 0.07 * handling) * speed_turn
                    yaw = wrap_angle(yaw + turn_rate * dt)

                    eff_stall = STALL_SPEED * (1.0 - flaps * 0.26)
                    stall_warning = (speed < eff_stall) and (float(pos[1]) > surface_y + 8.0)

                    if stall_warning:
                        desired_pitch = -0.18
                    elif level_assist:
                        desired_pitch = 0.0
                    elif pitch_input != 0.0:
                        desired_pitch = pitch_input * 0.38
                    else:
                        desired_pitch = 0.025 if (speed >= eff_stall * 1.15 and not career.out_of_fuel and not engine_failed) else -0.09

                    pitch += (desired_pitch - pitch) * min(1.0, 2.8 * handling * dt)
                    pitch = max(-0.52, min(0.52, pitch + weather_engine.turb_pitch * dt))

                    lift_ratio = min(1.35, max(0.0, ((speed / max(TAKEOFF_SPEED, 1.0)) ** 1.55) * (1.0 + flaps * 0.30)))
                    gravity_sink = max(0.0, (1.0 - lift_ratio) * 18.0)
                    if career.out_of_fuel or engine_failed:
                        gravity_sink += 4.2

                    bank_sink = (1.0 - math.cos(roll)) * 6.0
                    # Realistic aerodynamic ground-effect cushion during low flare (< 18m AGL over land/runway)
                    agl_now = max(0.0, float(pos[1]) - surface_y)
                    ground_effect = (1.0 - agl_now / 18.0) * 3.4 if (not over_water and agl_now < 18.0 and climb_rate < 0.0 and pitch >= -0.04) else 0.0
                    target_climb = math.sin(pitch) * min(speed, MAX_SPEED * 1.35) * 0.54 + flaps * 2.2 + ground_effect - gravity_sink - bank_sink + weather_engine.turb_bump_y
                    if level_assist and not stall_warning:
                        target_climb = weather_engine.turb_bump_y * 0.35

                    climb_rate += (target_climb - climb_rate) * min(1.0, 3.2 * dt)

                drag = 1.35 + (speed * speed) * (0.000045 if speed_boost else 0.00016) + flaps * 8.5 + (28.0 if airbrake else 0.0)
                if career.out_of_fuel or engine_failed:
                    drag += 3.6
                pitch_gravity = -math.sin(pitch) * 16.0
                accel = throttle * (56.0 if career.is_war_mode else 45.0) * boost_mult + pitch_gravity - drag
                speed = max(18.0, min(effective_max_speed, speed + accel * dt))

            fwd_xz = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            fn_xz = float(np.linalg.norm(fwd_xz))
            if fn_xz > 1e-6:
                fwd_xz /= fn_xz

            # Apply forward velocity + crosswind drift when airborne
            wind_dx = float(weather_engine.wind_vec_xz[0]) * dt if not on_ground else 0.0
            wind_dz = float(weather_engine.wind_vec_xz[1]) * dt if not on_ground else 0.0
            pos[0] += fwd_xz[0] * speed * dt + wind_dx
            pos[2] += fwd_xz[2] * speed * dt + wind_dz
            pos[1] += climb_rate * dt

            # --- Live Territory & Ocean Border Crossing Detection (1.0s debounce) ---
            det_terr, det_ocean = detect_territory(float(pos[0]), float(pos[2]))
            if det_terr != current_territory:
                if det_terr == pending_territory:
                    pending_terr_timer += dt
                    if pending_terr_timer >= 1.0:
                        current_territory = det_terr
                        current_is_ocean = det_ocean
                        border_banner_text = f"ENTERING {current_territory}"
                        border_banner_is_ocean = current_is_ocean
                        border_banner_timer = 4.2
                        pending_terr_timer = 0.0
                        play_border_chime()
                else:
                    pending_territory = det_terr
                    pending_is_ocean = det_ocean
                    pending_terr_timer = 0.0
            else:
                pending_territory = current_territory
                pending_terr_timer = 0.0
            if border_banner_timer > 0.0:
                border_banner_timer = max(0.0, border_banner_timer - dt)

            # --- Per-Building OBJ, Terminal, Landmark, Water & Terrain Collisions ---
            hit_obs, is_glancing, obs_lbl = obstacle_grid.check_collision(pos)
            if hit_obs and (not on_ground or speed > 18.0):
                if is_glancing and speed <= 75.0 and not on_ground:
                    trigger_damage_spiral(f"WING CLIPPED {obs_lbl.upper()}", float(pos[0]))
                else:
                    trigger_explosion(f"COLLIDED WITH {obs_lbl.upper()}")

            if aircraft_state == "FLYING":
                new_geo = evaluate_world_point(float(pos[0]), float(pos[2]))
                new_over_water = new_geo["water_mask"] > 0.50
                new_surface_y = (SEA_LEVEL_Y if new_over_water else max(new_geo["land_height"], 0.0)) + GROUND_Y

                if new_over_water and float(pos[1]) <= SEA_LEVEL_Y + 2.2:
                    trigger_water_ditching("DITCHED IN OCEAN WATER")
                elif not new_over_water and float(pos[1]) <= new_surface_y and (on_ground or climb_rate <= 0.0):
                    sink = abs(min(0.0, prev_climb_rate))
                    landed_ap = find_airport_at_runway(float(pos[0]), float(pos[2]))
                    if not on_ground and landed_ap is None:
                        steep_or_fast = (pitch < -0.22) or (sink > 18.5) or (speed > 95.0) or (new_geo["land_height"] > 22.0 and speed > 50.0)
                        if steep_or_fast:
                            pos[1] = new_surface_y
                            trigger_explosion("HIGH-ENERGY TERRAIN IMPACT")
                        elif sink > 10.5 or speed > 58.0:
                            pos[1] = new_surface_y + 4.0
                            trigger_damage_spiral("HARD OFF-RUNWAY IMPACT", float(pos[0]))
                        else:
                            pos[1] = new_surface_y
                            on_ground = True
                            climb_rate = 0.0
                            pitch = max(0.0, min(pitch, 0.07))
                    elif not on_ground and landed_ap is not None:
                        if pitch < -0.34 or sink > 25.0:
                            pos[1] = new_surface_y
                            trigger_explosion(f"HARD CRASH ON {landed_ap['code']} RUNWAY")
                        else:
                            # Smooth damped landing gear compression & crab-to-runway touchdown (zero bounce glitch!)
                            pos[1] = GROUND_Y if new_geo["air_flat"] > 0.98 else new_surface_y
                            on_ground = True
                            suspension_dip = min(0.62, max(0.08, sink * 0.046))
                            climb_rate = 0.0
                            pitch = max(0.0, min(pitch * 0.55, 0.055))
                            roll *= 0.25
                            stall_warning = False
                    else:
                        if new_geo["air_flat"] > 0.98:
                            pos[1] = GROUND_Y
                        else:
                            pos[1] += (new_surface_y - float(pos[1])) * min(1.0, 12.0 * dt)

            if not flight_trail or math.hypot(float(pos[0]) - flight_trail[-1][0], float(pos[2]) - flight_trail[-1][1]) > 180.0:
                flight_trail.append((float(pos[0]), float(pos[2])))
                if len(flight_trail) > 360:
                    flight_trail.pop(0)

            if aircraft_state == "FLYING":
                career.step(dt, speed, climb_rate, pitch, roll, on_ground)

                # --- Story Mode 4-Act Progression ("FLIGHT 7500 -> AIR FORCE RECRUIT") & Automatic story_save.json ---
                if career.is_story_mode and story.active and not story.campaign_victory:
                    story.tick_timers(dt)
                    if story.current_act == 1:
                        swp = story.active_waypoint
                        if swp is not None:
                            swx = float(swp["x"]) if isinstance(swp, dict) else float(swp[0])
                            swy = float(swp["y"]) if isinstance(swp, dict) else float(swp[1])
                            swz = float(swp["z"]) if isinstance(swp, dict) else float(swp[2])
                            d_wp = math.hypot(float(pos[0]) - swx, float(pos[2]) - swz)
                            if d_wp < 460.0 and abs(float(pos[1]) - swy) < 520.0:
                                story.act1_wp_idx += 1
                                play_border_chime()
                                if story.act1_wp_idx >= len(story.act1_waypoints):
                                    # Act 1 Checkpoint Reached -> Trigger Cutscene 2 ("Pilot Down & Engine Failure") -> Act 2!
                                    start_story_cutscene2()
                                    continue
                    elif story.current_act == 2:
                        # Continuous localized Engine 2 fire + smoke + sparks (right engine nacelle, never blocks windshield!)
                        story_fire_emit_t += dt
                        if story_fire_emit_t >= 0.075:
                            story_fire_emit_t = 0.0
                            m_cur_fire = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                            effects.emit_damage_smoke(pos, yaw, roll, 1.0, m_plane=m_cur_fire)
                        ias_kt_now = speed * 2.7
                        if on_ground:
                            landed_ap = find_airport_at_runway(float(pos[0]), float(pos[2]))
                            if landed_ap is not None:
                                if ias_kt_now < 15.0:
                                    # Act 2 Cleared (Safe Stop IAS < 15 on Runway 05) -> Cutscene 3 (Medal of Valor) -> Cutscene 4 -> Act 3!
                                    play_border_chime()
                                    start_story_cutscene3()
                                    continue
                                else:
                                    story.comms_line = f"TOUCHDOWN! HOLD BRAKE [B] TO STOP — IAS {int(round(ias_kt_now))} kt!"
                    elif story.current_act == 3 and war_engine.active:
                        # Act 3: Low-altitude stealth recon (ALT < 500m) through 3 waypoints + destroy lone SCOUT-1 jet!
                        alt_now_m = max(0.0, float(pos[1]) - GROUND_Y)
                        story.act3_alt_warning = (alt_now_m >= 500.0) and (story.act3_recon_idx < len(story.act3_recon_waypoints))
                        if story.act3_alt_warning:
                            story.comms_line = f"!! RADAR WARNING: ALT {int(alt_now_m)}m — DESCEND UNDER 500m !!"
                        elif story.act3_recon_idx < len(story.act3_recon_waypoints):
                            rwp = story.act3_recon_waypoints[story.act3_recon_idx]
                            d_r = math.hypot(float(pos[0]) - float(rwp["x"]), float(pos[2]) - float(rwp["z"]))
                            if d_r < 420.0 and alt_now_m < 500.0:
                                story.act3_recon_idx += 1
                                play_border_chime()
                                if story.act3_recon_idx >= len(story.act3_recon_waypoints):
                                    story.comms_line = "RECON DATA CAPTURED — INTERCEPT & DOWN SCOUT-1 NOW!"
                                else:
                                    story.comms_line = f"RECON POINT {story.act3_recon_idx}/3 LOGGED — STAY BELOW 500m!"
                        new_k = max(0, war_engine.kills - story.act_kills_start)
                        if new_k > story.act_kills_done:
                            story.total_story_kills += (new_k - story.act_kills_done)
                            story.act_kills_done = new_k
                            story.act3_scout_down = True
                            story.comms_line = "ENEMY SCOUT NEUTRALIZED! COMPLETE REMAINING RECON POINTS!" if story.act3_recon_idx < len(story.act3_recon_waypoints) else "SCOUT DOWN! PREPARING FOR WAR ESCALATION..."
                        if story.act3_recon_idx >= len(story.act3_recon_waypoints) and story.act3_scout_down:
                            play_border_chime()
                            cairo_ap = AIRPORTS_BY_ID["egypt"]
                            nxt_act = story.advance_to_next_act(anchor_xz=cairo_ap["pos"])
                            if nxt_act is not None:
                                start_story_act(nxt_act, auto_save=True)
                                continue
                    elif story.current_act == 4 and war_engine.active:
                        # Act 4: Sync Boss Shield / Escorts / Boss Health Bar with WarModeEngine
                        story.boss_hp = war_engine.boss_hp
                        story.boss_max_hp = war_engine.boss_max_hp
                        story.boss_shield_active = war_engine.boss_shield_active
                        story.boss_escorts_left = war_engine.boss_escorts_alive
                        new_k = max(0, war_engine.kills - story.act_kills_start)
                        if new_k > story.act_kills_done:
                            story.total_story_kills += (new_k - story.act_kills_done)
                            story.act_kills_done = new_k
                        if story.boss_shield_active:
                            story.comms_line = f"BOSS SHIELD ACTIVE — DESTROY {story.boss_escorts_left} ARMORING ESCORTS!"
                        else:
                            story.comms_line = "SHIELD STRIPPED! FOCUS ALL FIRE ON THE BOSS JET!"

                if not career.is_story_mode and not career.game_over and not was_on_ground and on_ground and career.flight_timer > 5.0:
                    touchdown_sink = abs(min(0.0, prev_climb_rate))
                    landed_ap = find_airport_at_runway(float(pos[0]), float(pos[2]))
                    if landed_ap is not None:
                        on_time = (career.contract.kind != "MEDICAL") or (career.flight_timer <= career.active_time_limit_s)
                        grade, earned = career.score_landing(touchdown_sink, on_time)
                        if not career.game_over:
                            if landed_ap["id"] == mission.current_leg["to_id"]:
                                mission.mark_arrived(grade, earned, free_flight=career.is_free_flight)
                            else:
                                mission.status_banner = f"LANDED AT {landed_ap['airport'].upper()} (GRADE {grade}) — PRESS [N] FOR NEXT LEG"
                                mission.banner_timer = 8.0

                mission.update(pos, speed, on_ground, GROUND_Y, dt)

            update_city_cars(city_cars, dt)
        else:
            fwd_xz = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            steer_input = 0.0
            pitch_input = 0.0
            gun_firing = False

        is_combat_jet_now = career.is_war_mode or story.is_fighter_act

        # Exact SPACE gun SFX sync (immediate stop on release / menu / crash; seamless loop while held)
        sfx.set_gun_firing(
            bool(gun_firing and is_combat_jet_now and not in_start_menu and not show_crash_overlay and aircraft_state == "FLYING"),
            in_cockpit=(cam_modes[cam_mode_idx % len(cam_modes)] == "COCKPIT"),
        )

        # Smooth cockpit head-turn look-ahead into turns (LEFT steer/roll -> +yaw LEFT, RIGHT -> -yaw RIGHT)
        target_head_turn = max(-0.22, min(0.22, steer_input * 0.11 + roll * 0.22))
        head_turn_yaw += (target_head_turn - head_turn_yaw) * min(1.0, 6.0 * dt)

        # Dynamically stream nearest 32 airports (out of 195) to GPU + lazy city collisions
        if math.hypot(float(pos[0]) - last_ap_upload_xz[0], float(pos[2]) - last_ap_upload_xz[1]) > 450.0:
            upload_nearby_airport_uniforms(program, float(pos[0]), float(pos[2]))
            last_ap_upload_xz = (float(pos[0]), float(pos[2]))
            ensure_nearby_city_collisions(float(pos[0]), float(pos[2]))

        if not paris_loaded and math.hypot(float(pos[0]) - paris_pos[0], float(pos[2]) - paris_pos[1]) < 11500.0:
            ensure_paris_loaded()

        forest_renderer.update(float(pos[0]), float(pos[2]))

        # Centered aircraft transform (F-15 Eagle in War Mode vs Civil Airliner in Civil Mode)
        visual_pos = pos.copy()
        if aircraft_state == "FLYING":
            visual_pos[1] = max(GROUND_Y - 0.3, float(pos[1]) - suspension_dip)
        m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
        if is_combat_jet_now and f15_parts:
            active_aircraft_parts = f15_parts
            m_plane_mesh = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
        else:
            active_aircraft_parts = plane_parts
            m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)

        # Story Mode Opening Cutscene (Full-Motion MP4 via Windows Media Foundation -> auto-launches Act 1!)
        if app_phase == "STORY_CUTSCENE":
            ctx.screen.use()
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.clear(0.02, 0.02, 0.04, 1.0)
            still_playing = cutscene_player.update_and_render(
                dt, hud_prog, menu_vao, menu_tex,
                font_title, font_md, font_sm,
                to_ui_pos(pygame.mouse.get_pos()),
            )
            pygame.display.flip()
            if not still_playing:
                start_story_act(1, auto_save=True)
            continue

        # Ending Phase 1: Funeral Scene.mp4 strictly 01:24..01:54 with smooth fade-out & Drake ducked -> Credits!
        if app_phase == "STORY_ENDING_FUNERAL":
            ctx.screen.use()
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.clear(0.0, 0.0, 0.0, 1.0)
            still_playing = cutscene_player.update_and_render(
                dt, hud_prog, menu_vao, menu_tex,
                font_title, font_md, font_sm,
                to_ui_pos(pygame.mouse.get_pos()),
            )
            pygame.display.flip()
            if not still_playing:
                start_story_ending_credits()
            continue

        # Ending Phase 2: Credits (Abdallah Mohamed / 231005623 / Computer Graphics) with Drake raised to normal volume!
        if app_phase == "STORY_ENDING_CREDITS":
            ctx.screen.use()
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.clear(0.02, 0.02, 0.04, 1.0)
            draw_ending_credits_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_title, font_lg, font_md, font_sm,
                ending_credits_t, ENDING_CREDITS_DUR,
                to_ui_pos(pygame.mouse.get_pos()),
            )
            pygame.display.flip()
            continue

        # Ending Phase 3: Reuses the EXACT opening NeonSplashRenderer Rockstar-style AM logo animation -> Main Menu!
        if app_phase == "STORY_ENDING_AM_LOGO":
            ctx.screen.use()
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.clear(0.032, 0.030, 0.052, 1.0)
            neon_splash.render(
                hud_prog, menu_vao, menu_tex,
                font_sm,
                ending_am_t, ENDING_AM_DUR, to_ui_pos(pygame.mouse.get_pos()),
                program=program,
                dummy_tex=dummy_tex,
                plane_parts=plane_parts,
                unit_box_vao=unit_box_vao,
                proj_mat=proj_mat,
                aspect_ratio=float(win_w) / max(1.0, float(win_h)),
            )
            pygame.display.flip()
            continue

        # Post-load fullscreen settle phase (2.6s): keeps live 60-FPS flips while fullscreen display settles before opening starts!
        if app_phase == "PRE_OPENING":
            hold_end = PRE_OPENING_DUR - 0.72
            if pre_opening_t <= hold_end:
                fade_a = 1.0
            else:
                u_f = max(0.0, min(1.0, (pre_opening_t - hold_end) / 0.72))
                fade_a = 1.0 - (u_f * u_f * (3.0 - 2.0 * u_f))
            present_loading(1.0, "FULLSCREEN VISUALS READY — STARTING OPENING...", alpha_scale=fade_a)
            continue

        # High-resolution 2-stage GLSL neon opening: Full "ABDALLAH MOHAMED" -> 3D Plane Fly-Through Wipe -> Neon "AM"!
        if app_phase == "SPLASH":
            ctx.screen.use()
            ctx.viewport = (0, 0, win_w, win_h)
            ctx.clear(0.032, 0.030, 0.052, 1.0)
            neon_splash.render(
                hud_prog, menu_vao, menu_tex,
                font_sm,
                splash_t, SPLASH_DUR, to_ui_pos(pygame.mouse.get_pos()),
                program=program,
                dummy_tex=dummy_tex,
                plane_parts=plane_parts,
                unit_box_vao=unit_box_vao,
                proj_mat=proj_mat,
                aspect_ratio=float(win_w) / max(1.0, float(win_h)),
            )
            pygame.display.flip()
            continue

        # Beat-Synced 8-Shot High-Impact 3D Cinematic Trailer (~24s: Downtown Cairo, Clouds, Night Approach, Rainstorm, F-15 Dogfight & Ground War!)
        trailer_caption = ""
        trailer_sub = ""
        trailer_cloud_veil = 0.0
        render_trailer_f15 = False
        if app_phase == "TRAILER":
            # 8 vibrant beat-synced clips (3.0s each = 6 beats at 120 BPM = 24.0s total!)
            shot_len = TRAILER_DUR / 8.0
            shot_i = min(7, int(trailer_t / shot_len))
            shot_u = max(0.0, min(1.0, (trailer_t - shot_i * shot_len) / shot_len))
            if shot_i != trailer_shot_idx:
                trailer_shot_idx = shot_i
                trailer_cut_flash = 0.78
                if shot_i == 4:
                    ensure_f15_loaded()
                    oct_ev = WAR_HISTORICAL_EVENTS[0]
                    war_engine.start_sortie(oct_ev)
                    trailer_war_setup = True
                elif shot_i not in (4, 5, 6) and trailer_war_setup:
                    war_engine.stop_sortie()
                    effects.clear()
                    trailer_war_setup = False

            if shot_i == 0:
                # Shot 1: Golden Sunrise Low Pass Over Glistening Nile River, Downtown Cairo, Cairo Tower & Giza Pyramids!
                trailer_caption = "EGYPT  ·  NILE RIVER, CAIRO TOWER & PYRAMIDS"
                trailer_sub = "DOWNTOWN CAIRO (WEST EL BALAD) · ALL 195 COUNTRIES & LANDMARKS"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(6.75)
                weather = WEATHER_PRESETS[0]
                pos = np.array([-540.0 - shot_u * 380.0, 145.0 + math.sin(shot_u * 3.0) * 10.0, 140.0 + shot_u * 360.0], dtype=np.float32)
                yaw, pitch, roll = -0.78, 0.03, -0.24
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
                active_aircraft_parts = plane_parts
                cam_pos = pos + np.array([22.0 - shot_u * 12.0, 8.5, -26.0], dtype=np.float32)
                cam_target = np.array([-1020.0, 72.0, 520.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
                if shot_u > 0.78:
                    trailer_cloud_veil = (shot_u - 0.78) / 0.22
            elif shot_i == 1:
                # Shot 2: Cloud-Layer Punch-Through & Close Sunlit Wingtip Bank Above the Clouds!
                trailer_caption = "BREAKING THROUGH THE CLOUD LAYER"
                trailer_sub = "VOLUMETRIC CLOUDS · TRUE 3D PBR COCKPIT & ATMOSPHERE"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(8.2)
                weather = WEATHER_PRESETS[1]
                c_alt = CLOUD_ALTITUDE - 48.0 + shot_u * 140.0
                pos = np.array([-420.0 + shot_u * 300.0, c_alt, -420.0 + shot_u * 420.0], dtype=np.float32)
                yaw, pitch, roll = 0.58, 0.14, 0.44 * math.sin(shot_u * math.pi)
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
                active_aircraft_parts = plane_parts
                cam_pos = pos + np.array([-16.0 + shot_u * 26.0, 4.0 + shot_u * 6.0, -22.0 + shot_u * 8.0], dtype=np.float32)
                cam_target = pos + np.array([10.0, 1.0, 28.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
                dist_cloud = abs(float(cam_pos[1]) - CLOUD_ALTITUDE)
                trailer_cloud_veil = max(max(0.0, 1.0 - dist_cloud / 38.0) * 0.90, max(0.0, 1.0 - shot_u / 0.24) * 0.88)
            elif shot_i == 2:
                # Shot 3: Dusk/Night Runway Approach with Dotted Approach Lights & Glowing Aircraft Nav/Strobe Beacons!
                trailer_caption = "NIGHT APPROACH  ·  RUNWAY & NAVIGATION LIGHTS"
                trailer_sub = "ICAO DOTTED APPROACH BARRETTES · RED/GREEN NAV & STROBE BEACONS"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(20.15)
                weather = WEATHER_PRESETS[0]
                # Descending smoothly straight down Cairo's glowing dotted approach path (+Z toward runway 0,0)
                pos = np.array([0.0, 74.0 - shot_u * 52.0, -1180.0 + shot_u * 520.0], dtype=np.float32)
                yaw, pitch, roll = 0.0, -0.05, 0.06 * math.sin(shot_u * 3.0)
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
                active_aircraft_parts = plane_parts
                # Sweeping 3/4 side-aft camera showing BOTH aircraft beacons/strobes AND the glowing runway dots ahead!
                cam_pos = pos + np.array([17.0 - shot_u * 10.0, 4.8, -22.0], dtype=np.float32)
                cam_target = np.array([0.0, 4.0, -150.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
            elif shot_i == 3:
                # Shot 4: Mediterranean Thunderstorm with ACTIVE FALLING 3D RAIN, Lightning Bolts & 3D Cargo Ships!
                trailer_caption = "MEDITERRANEAN THUNDERSTORM FRONT"
                trailer_sub = "ACTIVE FALLING RAIN · LIGHTNING STRIKES · 3D OCEAN SHIPS"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(18.65)
                weather = WEATHER_PRESETS[4]
                mx_c, mz_c = latlon_to_xz(32.5, 29.8)
                pos = np.array([mx_c, 92.0 + math.sin(shot_u * 3.5) * 8.0, mz_c - shot_u * 360.0], dtype=np.float32)
                yaw, pitch, roll = math.pi, 0.02, -0.20
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
                active_aircraft_parts = plane_parts
                cam_pos = pos + np.array([20.0 - shot_u * 12.0, 7.5, 24.0], dtype=np.float32)
                cam_target = pos + np.array([-28.0, -14.0, -180.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
                # Actively update weather_engine so heavy 3D RAIN STREAKS visibly pour across the camera + 3D lightning bolt!
                weather_engine.update(dt, sim_time, weather, cam_pos, False, yaw=yaw)
                ocean_ships.update(dt, float(pos[0]), float(pos[2]))
                if 0.34 < shot_u < 0.42 and weather_engine.bolt_timer <= 0.0:
                    weather_engine._spawn_lightning_bolt(pos, direct_hit=False, yaw=yaw)
                if 0.34 < shot_u < 0.54:
                    weather_engine.lightning_flash = min(0.52, max(weather_engine.lightning_flash, 0.48))
                if shot_u > 0.78:
                    trailer_cloud_veil = (shot_u - 0.78) / 0.22 * 0.90
            elif shot_i == 4:
                # Shot 5 (Replaces weak image_ceecb5.jpg!): Hero F-15 Eagle Plunging Through Clouds With Twin Afterburners!
                trailer_caption = "ARMY PILOT  ·  F-15 EAGLE INTERCEPT"
                trailer_sub = "MCDONNELL DOUGLAS F-15 EAGLE · TWIN AFTERBURNERS · HIGH-G COMBAT"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(17.45)
                weather = WEATHER_PRESETS[0]
                weather_engine.lightning_flash = 0.0
                weather_engine.bolt_segments.clear()
                render_trailer_f15 = True
                sx_w, sz_w = float(war_engine.theater_center[0]), float(war_engine.theater_center[1])
                dive_y = (CLOUD_ALTITUDE + 25.0) * (1.0 - shot_u) + 210.0 * shot_u
                pos = np.array([sx_w - 40.0 + shot_u * 40.0, dive_y, sz_w - 780.0 + shot_u * 460.0], dtype=np.float32)
                yaw, pitch, roll = 0.05, -0.22 * (1.0 - shot_u), -0.46 * math.sin(shot_u * math.pi)
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
                active_aircraft_parts = f15_parts if f15_parts else plane_parts
                war_engine.update(dt, sim_time, pos, yaw, True, effects)
                effects.update(dt)
                # Tight dramatic hero close-up right off the F-15's wingtip showing the sleek jet & blazing afterburners!
                cam_pos = pos + np.array([15.5 - shot_u * 26.0, 5.2, -16.5], dtype=np.float32)
                cam_target = pos + np.array([0.0, 0.5, 22.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
                dist_cloud = abs(float(cam_pos[1]) - CLOUD_ALTITUDE)
                trailer_cloud_veil = max(max(0.0, 1.0 - shot_u / 0.22) * 0.88, max(0.0, 1.0 - dist_cloud / 40.0) * 0.80)
            elif shot_i == 5:
                # Shot 6: F-15 Eagle Air-to-Air Dogfight Firing 20mm Vulcan Cannon at Red Enemy Jets!
                trailer_caption = "6 OCTOBER 1973  ·  AIR SUPERIORITY DOGFIGHT"
                trailer_sub = "RED ENEMY SQUADRONS · 20MM VULCAN CANNON · LOCK-ON HUD"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(16.9)
                weather = WEATHER_PRESETS[0]
                render_trailer_f15 = True
                sx_w, sz_w = float(war_engine.theater_center[0]), float(war_engine.theater_center[1])
                pos = np.array([sx_w + math.sin(shot_u * 2.5) * 45.0, 210.0, sz_w - 320.0 + shot_u * 420.0], dtype=np.float32)
                yaw, pitch, roll = 0.0, 0.02, 0.38 * math.sin(shot_u * math.pi * 2.0)
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
                active_aircraft_parts = f15_parts if f15_parts else plane_parts
                war_engine.fire_player_gun(pos, yaw, pitch, roll, dt)
                war_engine.update(dt, sim_time, pos, yaw, True, effects)
                effects.update(dt)
                cam_pos = pos + np.array([-14.0 + shot_u * 28.0, 5.0, -18.5], dtype=np.float32)
                cam_target = pos + np.array([0.0, 1.0, 110.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
            elif shot_i == 6:
                # Shot 7: Low-Altitude Combined-Arms Warzone Pass Over Moving 3D Tanks & Fighting Soldiers!
                trailer_caption = "GROUND WARZONE  ·  TANKS, INFANTRY & ARTILLERY"
                trailer_sub = "MOVING ARMORED COLUMNS · FIGHTING SQUADS · FALLING BOMBS"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(17.65)
                weather = WEATHER_PRESETS[0]
                render_trailer_f15 = True
                sx_w, sz_w = float(war_engine.theater_center[0]), float(war_engine.theater_center[1])
                pos = np.array([sx_w - 180.0 + shot_u * 360.0, 68.0 + math.sin(shot_u * 3.0) * 8.0, sz_w - 220.0 + shot_u * 340.0], dtype=np.float32)
                yaw, pitch, roll = 0.72, -0.02, -0.32
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = plane_model(visual_pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
                active_aircraft_parts = f15_parts if f15_parts else plane_parts
                war_engine.fire_player_gun(pos, yaw, pitch, roll, dt)
                war_engine.update(dt, sim_time, pos, yaw, True, effects)
                effects.update(dt)
                cam_pos = pos + np.array([-16.0, 14.0, -20.0], dtype=np.float32)
                cam_target = np.array([sx_w + 40.0, 6.0, sz_w + 40.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
                if shot_u > 0.78:
                    trailer_cloud_veil = (shot_u - 0.78) / 0.22 * 0.90
            else:
                # Shot 8: Smooth Ascending Cloud Pull-Back into the Live Rotating 3D Main Menu Backdrop!
                trailer_caption = "GLOBAL EARTH FLIGHT SIMULATOR 3D"
                trailer_sub = "CHOOSE COMMERCIAL AVIATION OR ARMY FIGHTER COMMAND"
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(7.8)
                weather = WEATHER_PRESETS[0]
                weather_engine.lightning_flash = 0.0
                weather_engine.bolt_segments.clear()
                ang_m = shot_u * 0.45
                pos = np.array([-880.0, 260.0 + shot_u * 90.0, 720.0], dtype=np.float32)
                visual_pos = pos.copy()
                m_plane = plane_model(visual_pos, 0.0, 0.0, 0.0, nose_fix_yaw=NOSE_FIX_YAW)
                m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
                active_aircraft_parts = plane_parts
                cam_pos = np.array([-880.0 + math.sin(ang_m) * 760.0, 290.0 + shot_u * 70.0, 720.0 + math.cos(ang_m) * 760.0], dtype=np.float32)
                cam_target = np.array([-1020.0, 55.0, 560.0], dtype=np.float32)
                up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                m_cockpit_world = None
                trailer_cloud_veil = max(0.0, 1.0 - shot_u / 0.26) * 0.85

            if math.hypot(float(pos[0]) - last_ap_upload_xz[0], float(pos[2]) - last_ap_upload_xz[1]) > 450.0:
                upload_nearby_airport_uniforms(program, float(pos[0]), float(pos[2]))
                last_ap_upload_xz = (float(pos[0]), float(pos[2]))
        elif app_phase == "STORY_CUTSCENE_2":
            # Cutscene 2 ("Pilot Down & Engine Failure"): In-Engine 3D Cinematography (NO 3D person models!)
            #   0.0s..5.8s: Dramatic wing/engine close-up as airliner shudders, rolls/dips & Engine 2 ignites with fire+smoke+sparks
            #   5.8s..10.5s: Cuts into the shaking 3D Cockpit looking through windshield as passenger-pilot stabilizes the yoke!
            cairo_ap = AIRPORTS_BY_ID["egypt"]
            ax_c, az_c = float(cairo_ap["pos"][0]), float(cairo_ap["pos"][1])
            pos = np.array([ax_c - 60.0, GROUND_Y + 620.0 - cutscene2_t * 14.0, az_c - 3200.0 + cutscene2_t * 125.0], dtype=np.float32)
            yaw = 0.04
            if cutscene2_t < 5.8:
                dip_u = min(1.0, cutscene2_t / 3.4)
                pitch = -0.15 * math.sin(dip_u * math.pi * 0.85)
                roll = 0.28 * math.sin(cutscene2_t * 1.45) + 0.14
            else:
                rec_u = min(1.0, (cutscene2_t - 5.8) / 3.2)
                pitch = -0.11 * (1.0 - rec_u) - 0.03 * rec_u
                roll = 0.24 * (1.0 - rec_u) + 0.04 * math.sin(cutscene2_t * 3.0)
            m_plane = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
            m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
            active_aircraft_parts = plane_parts
            # Emit dramatic localized Engine 2 flames, smoke & glowing sparks after t >= 1.6s
            cutscene2_emit_t += dt
            if cutscene2_t >= 1.6 and cutscene2_emit_t >= 0.055:
                cutscene2_emit_t = 0.0
                effects.emit_damage_smoke(pos, yaw, roll, 1.0, m_plane=m_plane)
                if random.random() < 0.25:
                    effects.trigger_shake(0.28, 0.72)
            effects.update(dt)
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(18.85)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            if cutscene2_t < 5.8:
                # Exterior sweeping close-up locked on starboard burning Engine 2 & wing
                sweep_a = -0.55 + (cutscene2_t / 5.8) * 0.75
                cam_local = np.array([11.5 * math.cos(sweep_a) + 3.5, 1.8 + math.sin(cutscene2_t * 1.8) * 0.6, -12.5 + cutscene2_t * 0.9, 1.0], dtype=np.float32)
                tgt_local = np.array([2.2, -1.2, -1.5, 1.0], dtype=np.float32)
                cam_pos = (m_plane @ cam_local)[0:3]
                cam_target = (m_plane @ tgt_local)[0:3]
                m_cockpit_world = None
            else:
                # Cuts inside the 3D Cockpit looking out through the shaking rain-streaked windshield!
                cam_pos, cam_target, up_world, m_cockpit_world = compute_cockpit_camera_3d(
                    m_plane, 0.0, math.sin(cutscene2_t * 1.1) * 0.08, -0.04,
                )
        elif app_phase == "STORY_CUTSCENE_3":
            # Cutscene 3 ("National Medal of Valor"): Orbiting stopped smoking airliner & flashing emergency trucks!
            pos = cs3_stopped_pos.copy()
            yaw, pitch, roll = cs3_stopped_yaw, 0.0, 0.0
            m_plane = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=NOSE_FIX_YAW)
            m_plane_mesh = m_plane @ mat4_translate(PLANE_CENTER_X_FIX, 0.0, 0.0)
            active_aircraft_parts = plane_parts
            cutscene3_emit_t += dt
            if cutscene3_emit_t >= 0.14:
                cutscene3_emit_t = 0.0
                effects.emit_damage_smoke(pos, yaw, 0.0, 1.0, m_plane=m_plane)
            effects.update(dt)
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(19.55)
            orb_a = 0.6 + cutscene3_t * 0.32
            cam_pos = pos + np.array([math.sin(orb_a) * 44.0, 11.5 + math.sin(cutscene3_t * 0.6) * 2.5, math.cos(orb_a) * 44.0], dtype=np.float32)
            cam_target = pos + np.array([0.0, 2.5, 0.0], dtype=np.float32)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            m_cockpit_world = None
        elif app_phase == "STORY_CUTSCENE_4":
            # 30-Second Covert Espionage Briefing ("Dawn Intercept"):
            #   0.0..11.2s: Pre-dawn hero orbit around the F-15 Eagle gleaming on Cairo's lit Runway 05
            #  11.2..20.8s: Dramatic classified sweep over Cairo Tower, Downtown & the Nile toward the spy corridor
            #  20.8..30.8s: Pre-dawn scramble close-up along the F-15 Eagle on Runway 05 as afterburners ignite at dawn!
            ensure_f15_loaded()
            cairo_ap = AIRPORTS_BY_ID["egypt"]
            ax_b, az_b = float(cairo_ap["pos"][0]), float(cairo_ap["pos"][1])
            f15_rwy_pos = np.array([ax_b, GROUND_Y + 0.4, az_b - 240.0], dtype=np.float32)
            pos = f15_rwy_pos.copy()
            yaw, pitch, roll = 0.0, 0.0, 0.0
            m_plane = plane_model(f15_rwy_pos, 0.0, 0.0, 0.0, nose_fix_yaw=NOSE_FIX_YAW)
            m_plane_mesh = plane_model(f15_rwy_pos, 0.0, 0.0, 0.0, nose_fix_yaw=F15_NOSE_FIX_YAW)
            active_aircraft_parts = f15_parts if f15_parts else plane_parts
            if cutscene4_t < 11.2:
                # Shot A: Sweeping low hero dolly around the F-15 Eagle on the pre-dawn lit runway
                u_a = cutscene4_t / 11.2
                ang_a = -0.65 + u_a * 1.45
                rad_a = 27.0 - u_a * 4.5
                cam_pos = f15_rwy_pos + np.array([math.sin(ang_a) * rad_a, 5.2 + math.sin(u_a * math.pi) * 2.4, math.cos(ang_a) * rad_a], dtype=np.float32)
                cam_target = f15_rwy_pos + np.array([0.0, 1.8, 1.5], dtype=np.float32)
                tod_b = 5.05 + u_a * 0.15
            elif cutscene4_t < 20.8:
                # Shot B: Dramatic espionage sweep across Cairo, Cairo Tower & the glistening Nile toward northern border
                u_b = (cutscene4_t - 11.2) / 9.6
                ang_b = 0.25 + u_b * 0.85
                ox_b, oz_b = ax_b - 680.0, az_b + 160.0
                cam_pos = np.array([ox_b + math.sin(ang_b) * 760.0, 240.0 + u_b * 70.0, oz_b + math.cos(ang_b) * 760.0], dtype=np.float32)
                cam_target = np.array([ax_b - 580.0 + u_b * 420.0, 48.0, az_b + 80.0 - u_b * 480.0], dtype=np.float32)
                tod_b = 5.20 + u_b * 0.25
            else:
                # Shot C: Pre-dawn scramble push-in along the F-15 Eagle down Runway 05 as dawn breaks & burners light!
                u_c = min(1.0, (cutscene4_t - 20.8) / max(0.1, CUTSCENE4_DUR - 20.8))
                cam_pos = f15_rwy_pos + np.array([-13.5 + u_c * 24.0, 3.6 + u_c * 3.8, -22.0 + u_c * 6.0], dtype=np.float32)
                cam_target = f15_rwy_pos + np.array([0.0, 1.6, 48.0], dtype=np.float32)
                tod_b = 5.45 + u_c * 0.42
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(tod_b)
            weather = WEATHER_PRESETS[0]
            m_cockpit_world = None
        elif app_phase == "STORY_CUTSCENE_TAKEOFF":
            # Cinematic Fighter-Jet Takeoff Cutscene scored with Omar Khairat ('افتتاحية مصرية - عمر خيرت.mp3'):
            #   0.0..3.6s: Low dramatic runway tracking roll with full afterburners
            #   3.6..6.8s: Dynamic liftoff chase as the F-15 Eagle pitches up & climbs over Cairo
            #   6.8..9.6s: Sweeping hero flyby & climb-out banking toward the intercept sector
            #   9.6..11.2s: Over-canopy cockpit-transition -> rear-chase handoff
            ensure_f15_loaded()
            cairo_ap = AIRPORTS_BY_ID["egypt"]
            ax_tk, az_tk = float(cairo_ap["pos"][0]), float(cairo_ap["pos"][1])
            t_tk = cutscene_takeoff_t
            z_off = -340.0 + 18.0 * t_tk + 14.5 * (t_tk ** 1.82)
            u_lift = max(0.0, min(1.0, (t_tk - 3.6) / max(0.1, CUTSCENE_TAKEOFF_DUR - 3.6)))
            alt_off = 0.4 + 285.0 * (u_lift ** 1.55)
            pitch_tk = 0.0 if t_tk < 3.4 else min(0.24, (t_tk - 3.4) * 0.14) * (1.0 - 0.35 * max(0.0, (t_tk - 7.5) / 3.7))
            bank_u = max(0.0, min(1.0, (t_tk - 6.8) / 3.6))
            yaw_tk = 0.32 * (bank_u * bank_u * (3.0 - 2.0 * bank_u))
            roll_tk = -0.34 * math.sin(bank_u * math.pi)
            x_off = 140.0 * (bank_u ** 2.0)
            pos = np.array([ax_tk + x_off, GROUND_Y + alt_off, az_tk + z_off], dtype=np.float32)
            yaw, pitch, roll = yaw_tk, pitch_tk, roll_tk
            m_plane = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=0.0)
            m_plane_mesh = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
            active_aircraft_parts = f15_parts if f15_parts else plane_parts
            fwd_tk = np.array([math.sin(yaw_tk), 0.0, math.cos(yaw_tk)], dtype=np.float32)
            right_tk = np.array([math.cos(yaw_tk), 0.0, -math.sin(yaw_tk)], dtype=np.float32)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            if t_tk < 3.6:
                u1 = t_tk / 3.6
                cam_pos = pos + right_tk * (18.5 - 3.5 * u1) + fwd_tk * (10.0 - 22.0 * u1) + np.array([0.0, 3.0 + 0.8 * u1, 0.0], dtype=np.float32)
                cam_target = pos + fwd_tk * 6.0 + np.array([0.0, 1.4, 0.0], dtype=np.float32)
            elif t_tk < 6.8:
                u2 = (t_tk - 3.6) / 3.2
                cam_pos = pos - fwd_tk * (20.0 + 4.0 * u2) - right_tk * (9.5 - 6.0 * u2) + np.array([0.0, 4.2 + 2.4 * u2, 0.0], dtype=np.float32)
                cam_target = pos + fwd_tk * 14.0 + np.array([0.0, 2.2, 0.0], dtype=np.float32)
            elif t_tk < 9.6:
                u3 = (t_tk - 6.8) / 2.8
                cam_pos = pos + fwd_tk * (26.0 - 48.0 * u3) + right_tk * (17.0 - 7.0 * u3) + np.array([0.0, 6.2 - 1.8 * u3, 0.0], dtype=np.float32)
                cam_target = pos + fwd_tk * 4.0 + np.array([0.0, 1.2, 0.0], dtype=np.float32)
            else:
                u4 = min(1.0, (t_tk - 9.6) / max(0.1, CUTSCENE_TAKEOFF_DUR - 9.6))
                s4 = u4 * u4 * (3.0 - 2.0 * u4)
                c_cockpit_ov = pos - fwd_tk * 5.8 + np.array([0.0, 2.9, 0.0], dtype=np.float32)
                c_chase_ov = pos - fwd_tk * 18.5 + np.array([0.0, 5.6, 0.0], dtype=np.float32)
                cam_pos = (c_cockpit_ov * (1.0 - s4) + c_chase_ov * s4).astype(np.float32)
                cam_target = pos + fwd_tk * (28.0 * (1.0 - s4) + 16.0 * s4) + np.array([0.0, 1.8, 0.0], dtype=np.float32)
            tod_tk = 5.95 + 0.35 * (t_tk / max(0.1, CUTSCENE_TAKEOFF_DUR))
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(tod_tk)
            weather = WEATHER_PRESETS[0]
            m_cockpit_world = None
        elif app_phase == "STORY_BOSS_APPROACH":
            # Smooth Cinematic Approach directly into the Final Boss Encounter (no checkpoints / no abrupt teleport!):
            # Frames the F-15 closing on BOSS-IRON-1 & its 4 armoring escorts, converging cleanly to Act 4 CHASE view!
            ensure_f15_loaded()
            u_ap = max(0.0, min(1.0, boss_approach_t / max(0.1, BOSS_APPROACH_DUR)))
            pos = (boss_approach_start_pos * (1.0 - u_ap) + boss_approach_end_pos * u_ap).astype(np.float32)
            settle = max(0.0, 1.0 - max(0.0, (u_ap - 0.65) / 0.35))
            yaw = boss_approach_yaw
            pitch = -0.025 * settle
            roll = 0.14 * math.sin(boss_approach_t * 1.1) * settle
            m_plane = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=0.0)
            m_plane_mesh = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
            active_aircraft_parts = f15_parts if f15_parts else plane_parts
            fwd_ap = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
            right_ap = np.array([math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float32)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            chase_cam = pos - fwd_ap * 18.5 + up_world * 5.6
            chase_tgt = pos + fwd_ap * 16.0 + up_world * 1.7
            if boss_approach_t < 3.2:
                u_s1 = boss_approach_t / 3.2
                cam_pos = pos - fwd_ap * (24.0 - 4.0 * u_s1) + right_ap * (15.0 - 4.0 * u_s1) + np.array([0.0, 8.5 - 1.5 * u_s1, 0.0], dtype=np.float32)
                cam_target = pos + fwd_ap * 110.0 + np.array([0.0, 2.0, 0.0], dtype=np.float32)
            elif boss_approach_t < 5.8:
                u_s2 = (boss_approach_t - 3.2) / 2.6
                ang_s2 = -0.65 + u_s2 * 2.55
                cam_pos = pos + right_ap * (math.sin(ang_s2) * 21.0) + fwd_ap * (math.cos(ang_s2) * 21.0) + np.array([0.0, 4.0 + 2.2 * u_s2, 0.0], dtype=np.float32)
                cam_target = pos + fwd_ap * (6.0 + 18.0 * u_s2) + np.array([0.0, 1.8, 0.0], dtype=np.float32)
            else:
                u_s3 = min(1.0, (boss_approach_t - 5.8) / max(0.1, BOSS_APPROACH_DUR - 5.8))
                s3 = u_s3 * u_s3 * (3.0 - 2.0 * u_s3)
                cam_prev = pos + right_ap * (math.sin(1.90) * 21.0) + fwd_ap * (math.cos(1.90) * 21.0) + np.array([0.0, 6.2, 0.0], dtype=np.float32)
                tgt_prev = pos + fwd_ap * 24.0 + np.array([0.0, 1.8, 0.0], dtype=np.float32)
                cam_pos = (cam_prev * (1.0 - s3) + chase_cam * s3).astype(np.float32)
                cam_target = (tgt_prev * (1.0 - s3) + chase_tgt * s3).astype(np.float32)
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(float(story.act_info.get("time_of_day", 17.8)))
            weather = WEATHER_PRESETS[weather_idx % len(WEATHER_PRESETS)]
            m_cockpit_world = None
        elif app_phase == "STORY_CUTSCENE_5":
            # Cutscene 5 ("Rocket Hit, Final Call, Sacrifice Ram & Mid-Air Explosion"):
            #   0.0..1.6s:              Hostile rocket strikes player's F-15 engine
            #   1.6..CS5_RAM_IMPACT_T:  Pilot delivers final call (`tad7ya.mp3`) while ramming crippled Boss Jet
            #   CS5_RAM_IMPACT_T..end:  Massive mid-air explosion destroys both aircraft -> Funeral Scene!
            ensure_f15_loaded()
            boss_p = cs5_boss_pos + np.array([0.0, -cutscene5_t * 1.8, cutscene5_t * 24.0], dtype=np.float32)
            if cutscene5_t < CS5_RAM_IMPACT_T:
                ram_u = max(0.0, min(1.0, (cutscene5_t - 1.5) / max(1.0, CS5_RAM_IMPACT_T - 1.5)))
                ram_ease = ram_u * ram_u * (3.0 - 2.0 * ram_u) if cutscene5_t >= 1.5 else 0.0
                p_cur = cs5_player_start * (1.0 - ram_ease) + boss_p * ram_ease
                to_b = boss_p - p_cur
                yaw_r = math.atan2(float(to_b[0]), float(to_b[2]))
                pitch_r = math.atan2(float(to_b[1]), max(1.0, math.hypot(float(to_b[0]), float(to_b[2]))))
                roll_r = 0.35 * math.sin(cutscene5_t * 3.2) if cutscene5_t >= 1.2 else 0.05
                pos = p_cur.astype(np.float32)
                yaw, pitch, roll = yaw_r, pitch_r, roll_r
                m_plane = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=0.0)
                m_plane_mesh = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=F15_NOSE_FIX_YAW)
                active_aircraft_parts = f15_parts if f15_parts else plane_parts
                if cutscene5_t >= 1.2 and not cs5_rocket_hit_fx:
                    cs5_rocket_hit_fx = True
                    effects.spawn_explosion(pos + np.array([0.0, -1.0, -4.0], dtype=np.float32))
                    effects.trigger_shake(1.2, 2.6)
                    sfx.play_explosion(volume=0.80, distance_m=0.0, in_cockpit=False)
                cutscene5_emit_t += dt
                if cutscene5_t >= 1.2 and cutscene5_emit_t >= 0.05:
                    cutscene5_emit_t = 0.0
                    effects.emit_damage_smoke(pos, yaw, roll, 1.0, m_plane=m_plane)
                    effects.emit_damage_smoke(boss_p, cs5_boss_yaw, 0.2, -1.0)
            else:
                pos = boss_p.astype(np.float32)
                if not cs5_ram_exploded:
                    cs5_ram_exploded = True
                    story_voices.stop_all()
                    effects.spawn_explosion(boss_p)
                    effects.spawn_explosion(boss_p + np.array([12.0, 6.0, -8.0], dtype=np.float32))
                    effects.trigger_shake(1.8, 3.8)
                    sfx.play_explosion(volume=0.95, distance_m=0.0, in_cockpit=False)
            effects.update(dt)
            light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(18.1)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            # Dynamic side-chase dramatic camera watching both F-15 and Boss Jet collide!
            u_cam5 = max(0.0, min(1.0, cutscene5_t / max(1.0, CS5_RAM_IMPACT_T)))
            cam_pos = pos + np.array([34.0 - u_cam5 * 14.0, 14.0 - u_cam5 * 2.5, -32.0 + u_cam5 * 16.0], dtype=np.float32)
            cam_target = (pos * 0.55 + boss_p * 0.45) if cutscene5_t < CS5_RAM_IMPACT_T else boss_p
            m_cockpit_world = None
        elif app_phase == "MENU":
            # Live rotating 3D aerial camera backdrop behind the Two-Tier Main Menu!
            ang_o = 0.45 + menu_orbit_t * 0.11
            if menu_page == "ARMY":
                ev_p = WAR_HISTORICAL_EVENTS[0 if selected_war_idx < 0 else (selected_war_idx % len(WAR_HISTORICAL_EVENTS))]
                ox_m, oz_m = latlon_to_xz(float(ev_p["lat"]), float(ev_p["lon"]))
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(float(ev_p.get("time_of_day", 14.5)))
            else:
                ox_m, oz_m = -1120.0, 840.0  # Orbiting Giza Pyramids, Sphinx & winding Nile River!
                light_dir, moon_dir, night_factor, twilight_factor, dyn_exposure = compute_celestial_state(TIME_PRESETS[time_idx % len(TIME_PRESETS)][1])
            pos = np.array([ox_m, 340.0, oz_m], dtype=np.float32)
            cam_pos = np.array([ox_m + math.sin(ang_o) * 860.0, 320.0, oz_m + math.cos(ang_o) * 860.0], dtype=np.float32)
            cam_target = np.array([ox_m - 120.0, 35.0, oz_m], dtype=np.float32)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            m_cockpit_world = None
            if math.hypot(float(pos[0]) - last_ap_upload_xz[0], float(pos[2]) - last_ap_upload_xz[1]) > 450.0:
                upload_nearby_airport_uniforms(program, float(pos[0]), float(pos[2]))
                last_ap_upload_xz = (float(pos[0]), float(pos[2]))
        else:
            # Camera Positioning (3D Cockpit + Side Windows Freelook, Chase/Wide 360° Orbit, Crash, Ditching)
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            cam_mode = cam_modes[cam_mode_idx % len(cam_modes)]
            m_cockpit_world = None
            if aircraft_state == "EXPLODED":
                orb = sim_time * 0.45
                cam_pos = pos + np.array([math.sin(orb) * 38.0, 18.0, math.cos(orb) * 38.0], dtype=np.float32)
                cam_target = pos + up_world * 4.0
            elif aircraft_state == "WATER_SINKING":
                cam_h = max(SEA_LEVEL_Y - 5.0, float(pos[1]) + 6.5 - water_sink_time * 2.2)
                cam_pos = np.array([float(pos[0]) - fwd_xz[0] * 24.0, cam_h, float(pos[2]) - fwd_xz[2] * 24.0], dtype=np.float32)
                cam_target = pos + up_world * 1.0
            elif cam_mode in ("CHASE", "WIDE"):
                dist_cam = 18.5 if cam_mode == "CHASE" else 34.0
                base_h = 5.6 if cam_mode == "CHASE" else 11.5
                if abs(freelook_yaw) > 0.005 or abs(freelook_pitch) > 0.005:
                    orb_yaw = yaw + math.pi + freelook_yaw
                    orb_pitch = max(-0.28, min(1.05, 0.24 + freelook_pitch))
                    cp_r = dist_cam * math.cos(orb_pitch)
                    cam_pos = pos + np.array([math.sin(orb_yaw) * cp_r, math.sin(orb_pitch) * dist_cam + 2.0, math.cos(orb_yaw) * cp_r], dtype=np.float32)
                    cam_target = pos + up_world * 1.6
                else:
                    cam_pos = pos - fwd_xz * dist_cam + up_world * base_h
                    cam_target = pos + fwd_xz * (16.0 if cam_mode == "CHASE" else 22.0) + up_world * 1.7
            else:  # True 3D Cockpit with accurate left/right bank & mouse freelook out front/side windows!
                cam_pos, cam_target, up_world, m_cockpit_world = compute_cockpit_camera_3d(
                    m_plane, head_turn_yaw, freelook_yaw, freelook_pitch,
                )
        cam_mode = cam_modes[cam_mode_idx % len(cam_modes)]

        shake_off = effects.get_camera_shake_offset(sim_time)
        cam_pos = cam_pos + shake_off
        if m_cockpit_world is not None:
            cam_target = cam_target + shake_off
        if aircraft_state != "WATER_SINKING" and m_cockpit_world is None:
            cam_terrain_h = get_terrain_height(float(cam_pos[0]), float(cam_pos[2]))
            cam_pos[1] = max(float(cam_pos[1]), max(cam_terrain_h, SEA_LEVEL_Y + 2.0) + 2.2)
            underwater_factor = 0.0
        elif aircraft_state == "WATER_SINKING":
            underwater_factor = max(0.0, min(1.0, (SEA_LEVEL_Y + 1.5 - float(cam_pos[1])) / 4.5))
        else:
            underwater_factor = 0.0

        view_mat = mat4_look_at(cam_pos, cam_target, up_world)
        active_world_proj = cockpit_ext_proj if (m_cockpit_world is not None and aircraft_state != "EXPLODED") else proj_mat

        # Shadow Map Pass
        shadow_dir = light_dir if light_dir[1] > 0.08 else moon_dir
        shadow_half_ext = 640.0
        texel_world = (shadow_half_ext * 2.0) / SHADOW_RES
        sc_x = math.floor(float(pos[0]) / texel_world) * texel_world
        sc_z = math.floor(float(pos[2]) / texel_world) * texel_world
        shadow_center = np.array([sc_x, 0.0, sc_z], dtype=np.float32)
        light_eye = shadow_center + shadow_dir * 780.0
        light_view = mat4_look_at(light_eye, shadow_center, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        light_proj = mat4_ortho(-shadow_half_ext, shadow_half_ext, -shadow_half_ext, shadow_half_ext, 40.0, 1850.0)
        light_vp = light_proj @ light_view

        wp = mission.active_waypoint

        shadow_fbo.use()
        ctx.clear()
        shadow_prog["u_light_vp"].write(light_vp.T.tobytes())

        for term in all_terminal_instances:
            if abs(term["x"] - sc_x) < 1600.0 and abs(term["z"] - sc_z) < 1600.0:
                render_shadow_parts(shadow_prog, term["model"], term["parts"])

        for lm in regional_landmarks:
            if abs(lm["x"] - sc_x) < 1400.0 and abs(lm["z"] - sc_z) < 1400.0:
                shadow_prog["u_model"].write(lm["model"].T.tobytes())
                unit_box_shadow_vao.render()

        if aircraft_state != "EXPLODED":
            render_shadow_parts(shadow_prog, m_plane_mesh, active_aircraft_parts)

        # Main Scene Pass
        ctx.screen.use()
        ctx.viewport = (0, 0, win_w, win_h)
        ctx.clear(SEA_COLOR_RGB[0], SEA_COLOR_RGB[1], SEA_COLOR_RGB[2], 1.0)
        program["u_view"].write(view_mat.T.tobytes())
        program["u_proj"].write(active_world_proj.T.tobytes())
        program["u_light_vp"].write(light_vp.T.tobytes())
        program["u_light_dir"].value = tuple(float(x) for x in light_dir)
        program["u_moon_dir"].value = tuple(float(x) for x in moon_dir)
        program["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        program["u_plane_pos"].value = (float(pos[0]), float(pos[1]), float(pos[2]))
        program["u_plane_alt"].value = max(0.0, float(pos[1]) - SEA_LEVEL_Y)
        program["u_time"].value = sim_time
        program["u_cloud_speed"].value = float(weather["cloud_speed"])
        program["u_night_factor"].value = night_factor
        program["u_twilight_factor"].value = twilight_factor
        program["u_weather_haze"].value = float(weather["haze"])
        program["u_fog_density"].value = float(weather["fog_density"])
        program["u_storm_dark"].value = float(weather["storm_dark"])
        program["u_wetness"].value = float(weather["wetness"])
        program["u_lightning_flash"].value = float(weather_engine.lightning_flash)
        program["u_cloud_cover"].value = float(weather["cloud_cover"])
        program["u_sun_dim"].value = float(weather["sun_dim"])
        program["u_underwater_factor"].value = underwater_factor
        program["u_flash_pos"].value = tuple(float(x) for x in effects.flash_pos)
        program["u_flash_intensity"].value = float(effects.flash_intensity)
        program["u_exposure"].value = dyn_exposure
        program["u_terrain_scale"].value = WORLD_TERRAIN_SCALE
        program["u_mountain_height"].value = MOUNTAIN_HEIGHT
        program["u_cloud_alt"].value = CLOUD_ALTITUDE
        program["u_wave_amp"].value = WAVE_AMPLITUDE
        program["u_light_beacon_mode"].value = 0.0
        if "u_runway_light_mode" in program:
            program["u_runway_light_mode"].value = 0.0
        program["u_neon_mode"].value = 0.0
        program["u_cloud_mode"].value = 0.0
        program["u_alpha"].value = 1.0
        program["u_tex"].value = 0
        program["u_rough_tex"].value = 1
        program["u_shadow_map"].value = 2
        program["u_world_map"].value = 3
        shadow_tex.use(location=2)
        world_map_tex.use(location=3)

        # Sky dome
        ctx.depth_mask = False
        program["u_sky_mode"].value = 1.0
        program["u_ground_mode"].value = 0.0
        program["u_cloud_mode"].value = 0.0
        program["u_neon_mode"].value = 0.0
        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        program["u_glass_boost"].value = 0.0
        program["u_metallic_boost"].value = 0.0
        program["u_color"].value = (0.3, 0.5, 0.7)
        program["u_model"].write(mat4_translate(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])).T.tobytes())
        s_vao.render()
        ctx.depth_mask = True

        # Terrain grid
        snap_x = math.floor(float(pos[0]) / terrain_cell_size) * terrain_cell_size
        snap_z = math.floor(float(pos[2]) / terrain_cell_size) * terrain_cell_size
        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 1.0
        program["u_cloud_mode"].value = 0.0
        program["u_neon_mode"].value = 0.0
        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 1.0
        program["u_glass_boost"].value = 0.0
        program["u_metallic_boost"].value = 0.0
        program["u_color"].value = (0.64, 0.52, 0.36)
        dummy_tex.use(location=0)
        asph_tex.use(location=1)
        program["u_model"].write(mat4_translate(snap_x, 0.0, snap_z).T.tobytes())
        g_vao.render()

        render_runway_lighting(
            ctx, program, runway_light_vaos, night_factor, twilight_factor, sim_time,
            fog_density=float(weather["fog_density"]),
        )
        forest_renderer.render(
            view_mat, active_world_proj, light_vp, light_dir, cam_pos, shadow_tex,
            night_factor, twilight_factor, dyn_exposure, weather_haze=float(weather["haze"]),
            world_map_tex=world_map_tex,
        )
        ocean_ships.render(
            view_mat, active_world_proj, light_vp, light_dir, cam_pos, shadow_tex,
            night_factor, twilight_factor, dyn_exposure, sim_time, weather_haze=float(weather["haze"]),
        )

        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        program["u_metallic_boost"].value = 0.0
        if city_parts:
            program["u_glass_boost"].value = 0.14
            for cm, _ in world_city_models:
                tx, tz = float(cm[0, 3]), float(cm[2, 3])
                if math.hypot(tx - float(pos[0]), tz - float(pos[2])) < 9000.0:
                    program["u_model"].write(cm.T.tobytes())
                    render_parts(program, dummy_tex, city_parts)

        if paris_parts:
            program["u_glass_boost"].value = 0.22
            for pm, _ in paris_models:
                tx, tz = float(pm[0, 3]), float(pm[2, 3])
                if math.hypot(tx - float(pos[0]), tz - float(pos[2])) < 9500.0:
                    program["u_model"].write(pm.T.tobytes())
                    render_parts(program, dummy_tex, paris_parts)

        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        for lm in regional_landmarks:
            if math.hypot(lm["x"] - float(pos[0]), lm["z"] - float(pos[2])) < 10000.0:
                program["u_glass_boost"].value = lm["glass"]
                program["u_metallic_boost"].value = lm["metal"]
                program["u_color"].value = lm["color"]
                program["u_model"].write(lm["model"].T.tobytes())
                unit_box_vao.render()
        program["u_metallic_boost"].value = 0.0

        render_instanced_night_lights(
            night_lights_renderer, view_mat, active_world_proj, cam_pos, night_factor, twilight_factor, dyn_exposure
        )

        if math.hypot(float(pos[0]) - 1350.0, float(pos[2]) - 200.0) < 7500.0:
            render_instanced_fill(
                instanced_fill, view_mat, active_world_proj, light_vp, light_dir, moon_dir, cam_pos,
                shadow_tex, 0.08, night_factor, twilight_factor, dyn_exposure, weather_haze=float(weather["haze"]),
            )
            render_instanced_cars(
                car_renderer, city_cars, view_mat, active_world_proj, light_vp, light_dir, cam_pos,
                shadow_tex, night_factor, twilight_factor, dyn_exposure, weather_haze=float(weather["haze"]),
            )
            program["u_use_tex"].value = 0.0
            program["u_use_rough_tex"].value = 0.0
            program["u_glass_boost"].value = 0.0
            render_city_billboards(program, shadow_prog, False, city_billboards, unit_box_vao, unit_box_shadow_vao)
            render_city_bridges(program, shadow_prog, False, city_bridges, unit_box_vao, unit_box_shadow_vao)

        for term in all_terminal_instances:
            if math.hypot(term["x"] - float(pos[0]), term["z"] - float(pos[2])) < 8500.0:
                program["u_glass_boost"].value = term["glass_boost"]
                program["u_model"].write(term["model"].T.tobytes())
                render_parts(program, dummy_tex, term["parts"])

        # Render 3D Runway Emergency Vehicles (Police, Ambulances, Fire Trucks with flashing lights!) in Act 2 & Cutscene 3
        if (app_phase == "PLAYING" and career.is_story_mode and story.active and story.current_act == 2) or app_phase == "STORY_CUTSCENE_3":
            emergency_vehicles.render(program, unit_box_vao, sim_time, AIRPORTS_BY_ID["egypt"]["pos"])

        # Render player aircraft in external views & flying cutscene/trailer shots!
        show_ext_plane = (
            (app_phase == "PLAYING" and aircraft_state != "EXPLODED" and cam_mode != "COCKPIT")
            or (app_phase == "STORY_CUTSCENE_2" and m_cockpit_world is None)
            or (app_phase == "STORY_CUTSCENE_3")
            or (app_phase == "STORY_CUTSCENE_4")
            or (app_phase in ("STORY_CUTSCENE_TAKEOFF", "STORY_BOSS_APPROACH"))
            or (app_phase == "STORY_CUTSCENE_5" and cutscene5_t < CS5_RAM_IMPACT_T)
            or (app_phase == "TRAILER" and trailer_shot_idx in (0, 1, 2, 3, 4, 5, 6))
        )
        if show_ext_plane:
            is_f15_now = (
                (is_combat_jet_now and app_phase == "PLAYING")
                or (app_phase in ("STORY_CUTSCENE_4", "STORY_CUTSCENE_TAKEOFF", "STORY_BOSS_APPROACH", "STORY_CUTSCENE_5"))
                or render_trailer_f15
            )
            program["u_glass_boost"].value = 0.14 if is_f15_now else 0.0
            program["u_metallic_boost"].value = 0.85 if is_f15_now else 1.0
            program["u_model"].write(m_plane_mesh.T.tobytes())
            render_parts(program, dummy_tex, active_aircraft_parts)
            if (
                (speed_boost and not engine_failed and speed > 28.0)
                or render_trailer_f15
                or (app_phase == "STORY_CUTSCENE_5")
                or (app_phase == "STORY_CUTSCENE_4" and cutscene4_t >= 23.5)
                or (app_phase == "STORY_CUTSCENE_TAKEOFF" and cutscene_takeoff_t >= 0.7)
                or (app_phase == "STORY_BOSS_APPROACH")
            ):
                render_afterburner_glow(program, fx_sphere_vao, m_plane, sim_time, is_f15=is_f15_now)
            # Crisp night/dusk aircraft nav (red/green), flashing red beacons, white strobes & landing headlights
            # anchored strictly to `m_plane_mesh` (EXACT same matrix rendered for the aircraft mesh!)
            render_aircraft_night_lights(
                ctx, program, aircraft_light_vao, m_plane_mesh, cam_pos,
                sim_time, night_factor, twilight_factor, is_f15=is_f15_now,
            )

        # Render the crippled Boss Jet + incoming rocket during Cutscene 5 ("Rocket Hit & Sacrifice Ram")!
        if app_phase == "STORY_CUTSCENE_5" and cutscene5_t < CS5_RAM_IMPACT_T:
            boss_p5 = cs5_boss_pos + np.array([0.0, -cutscene5_t * 1.8, cutscene5_t * 24.0], dtype=np.float32)
            m_b5 = plane_model(boss_p5, cs5_boss_yaw, -0.06, 0.24 * math.sin(cutscene5_t * 2.1), nose_fix_yaw=F15_NOSE_FIX_YAW) @ mat4_scale(1.48, 1.48, 1.48)
            program["u_model"].write(m_b5.T.tobytes())
            if f15_parts:
                render_parts(program, dummy_tex, f15_parts, color_override=(0.58, 0.06, 0.14))
            # Incoming glowing hostile rocket streaking toward player's F-15 engine between t=0.0..1.2s
            if cutscene5_t < 1.2:
                ru = cutscene5_t / 1.2
                r_start = pos + np.array([65.0, -28.0, 95.0], dtype=np.float32)
                r_cur = r_start * (1.0 - ru) + pos * ru
                program["u_neon_mode"].value = 1.0
                program["u_use_tex"].value = 0.0
                program["u_color"].value = (4.0, 1.35, 0.25)
                program["u_model"].write((mat4_translate(float(r_cur[0]), float(r_cur[1]), float(r_cur[2])) @ mat4_scale(1.4, 1.4, 7.5)).T.tobytes())
                unit_box_vao.render()
                program["u_neon_mode"].value = 0.0

        if (is_combat_jet_now or render_trailer_f15 or app_phase == "STORY_BOSS_APPROACH") and war_engine.active:
            war_engine.render(program, dummy_tex, f15_parts, unit_box_vao)

        effects.render(program, ctx)
        weather_engine.render(program, cam_pos, weather)

        if app_phase == "PLAYING" and aircraft_state == "FLYING" and not mission.awaiting_next_leg:
            if career.is_story_mode and story.active:
                if story.active_waypoint is not None:
                    render_guide_arrows(program, arrow_arm_vao, pos, story.active_waypoint, sim_time)
                elif is_combat_jet_now and war_engine.active:
                    prio_tgt = war_engine.get_priority_target(pos)
                    if prio_tgt is not None:
                        render_guide_arrows(program, arrow_arm_vao, pos, prio_tgt["pos"], sim_time)
            elif is_combat_jet_now and war_engine.active:
                prio_tgt = war_engine.get_priority_target(pos)
                if prio_tgt is not None:
                    render_guide_arrows(program, arrow_arm_vao, pos, prio_tgt["pos"], sim_time)
            elif not is_combat_jet_now:
                render_guide_arrows(program, arrow_arm_vao, pos, wp, sim_time)

        # Endless snapped 3D cloud deck
        csnap_x = math.floor(float(pos[0]) / cloud_cell_size) * cloud_cell_size
        csnap_z = math.floor(float(pos[2]) / cloud_cell_size) * cloud_cell_size
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_mask = False
        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 0.0
        program["u_cloud_mode"].value = 1.0
        program["u_metallic_boost"].value = 0.0
        program["u_glass_boost"].value = 0.0
        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        program["u_model"].write(mat4_translate(csnap_x, 0.0, csnap_z).T.tobytes())
        cloud_vao.render()
        ctx.depth_mask = True
        ctx.disable(moderngl.BLEND)

        # True 3D PBR-Style Cockpit Interior Pass (active in COCKPIT flight AND Cutscene 2 interior shot!)
        render_3d_cockpit_now = (
            (not in_start_menu and cam_mode == "COCKPIT" and aircraft_state != "EXPLODED" and m_cockpit_world is not None)
            or (app_phase == "STORY_CUTSCENE_2" and m_cockpit_world is not None)
        )
        if render_3d_cockpit_now:
            ctx.fbo.color_mask = (False, False, False, False)
            ctx.fbo.use()
            ctx.clear(depth=1.0)
            ctx.fbo.color_mask = (True, True, True, True)
            ctx.fbo.use()
            leg_c = mission.current_leg
            hdg_c = MissionManager.compass_heading_deg(yaw)
            brg_c = (hdg_c + mission.bearing_deg(pos, yaw)) % 360.0
            fuel_pct_c = (career.fuel / max(career.upgrades.max_fuel, 1.0)) * 100.0
            pfd_atc = (
                f"HAZARD! CLIMB >{int(ATC_STORM_HAZARD_MAX_M)}m" if atc_is_hazard
                else (f"ATC SAFE >{int(ATC_STORM_HAZARD_MAX_M)}m / <{int(ATC_STORM_HAZARD_MIN_M)}m" if weather["id"] == "thunderstorm" else "")
            )
            cockpit_3d.render(
                cockpit_world_mat=m_cockpit_world,
                view_mat=view_mat,
                proj_mat=cockpit_int_proj,
                cam_pos=cam_pos,
                light_dir=light_dir,
                night_factor=night_factor,
                sim_time=sim_time,
                telemetry={
                    "pitch": pitch,
                    "roll": roll,
                    "yaw": yaw,
                    "speed_kt": speed * 2.7,
                    "alt_m": max(0.0, float(pos[1]) - GROUND_Y),
                    "climb_rate": climb_rate,
                    "flaps": flaps,
                    "throttle": throttle_vis,
                    "fuel_pct": 100.0 if career.is_free_flight else fuel_pct_c,
                    "speed_boost": speed_boost,
                    "engine_failed": engine_failed,
                    "weather_name": weather["label"],
                    "dest_code": leg_c["to_code"],
                    "dist_km": mission.distance_to_destination_km(pos),
                    "bearing_deg": brg_c,
                    "heading_deg": hdg_c,
                    "territory": current_territory,
                    "atc_hazard": atc_is_hazard,
                    "atc_text": pfd_atc,
                    "fighter_mode": is_combat_jet_now,
                    "enemy_blips": war_engine.get_enemy_radar_blips(pos, yaw) if (is_combat_jet_now and war_engine.active) else [],
                    "war_hp": war_engine.player_hp if war_engine.active else 100.0,
                    "war_kills": war_engine.kills if war_engine.active else 0,
                    "gun_firing": gun_firing,
                    "radio_active": radio.active,
                    "radio_station": radio.station_name,
                    "radio_freq": radio.station_freq,
                    "radio_track": radio.track_title,
                },
                pitch_input=pitch_input,
                steer_input=steer_input,
                throttle_vis=throttle_vis,
                flaps=flaps,
                speed_boost=speed_boost,
                engine_failed=engine_failed,
                rain_intensity=float(weather["rain_intensity"]),
                airspeed_norm=max(0.0, min(1.0, speed / max(MAX_SPEED, 1.0))),
                lightning_flash=float(weather_engine.lightning_flash),
                fighter_mode=is_combat_jet_now,
            )

        # Electric cyan-blue / white lightning flash OR War Mode / Story Act 2 crimson hit-damage flash
        if app_phase in ("PLAYING", "TRAILER") and weather_engine.lightning_flash > 0.08:
            f_a = min(0.24, (weather_engine.lightning_flash - 0.08) * 0.16)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ctx.disable(moderngl.DEPTH_TEST)
            flash_prog["u_flash_rgba"].value = (0.52, 0.82, 1.0, float(f_a))
            flash_vao.render(moderngl.TRIANGLE_STRIP)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND)
        elif not in_start_menu and is_combat_jet_now and war_engine.damage_flash > 0.02:
            d_a = min(0.32, war_engine.damage_flash * 0.34)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ctx.disable(moderngl.DEPTH_TEST)
            flash_prog["u_flash_rgba"].value = (0.95, 0.10, 0.08, float(d_a))
            flash_vao.render(moderngl.TRIANGLE_STRIP)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND)
        elif not in_start_menu and is_combat_jet_now and war_engine.blast_flash > 0.02:
            b_a = min(0.22, war_engine.blast_flash * 0.42)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            ctx.disable(moderngl.DEPTH_TEST)
            flash_prog["u_flash_rgba"].value = (1.0, 0.56, 0.18, float(b_a))
            flash_vao.render(moderngl.TRIANGLE_STRIP)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND)

        # Update all dynamic flight SFX channels (Civil Cabin vs War Mode / Story Act 2 Jet + Ambience + Rain + Wind)
        sfx.update(
            dt=dt,
            in_menu=in_start_menu,
            aircraft_state=aircraft_state,
            speed=speed,
            max_speed=MAX_SPEED,
            throttle_vis=throttle_vis,
            alt_m=max(0.0, float(pos[1]) - GROUND_Y),
            on_ground=on_ground,
            speed_boost=speed_boost,
            engine_failed=engine_failed,
            weather=weather,
            cam_mode=cam_mode,
            paused=show_crash_overlay,
            war_mode=is_combat_jet_now,
        )

        if app_phase == "PLAYING" and aircraft_state not in ("EXPLODED", "WATER_SINKING") and not career.game_over and not show_crash_overlay:
            radio.update(dt, paused=False)
            if career.is_story_mode and story.active and story.is_engine_fire_act and aircraft_state == "FLYING":
                # Keep plane-falling / emergency descent SFX active through approach, touchdown & runway braking roll until stopped!
                sfx.ensure_crash_falling_loop(True, volume=0.36 if on_ground else 0.44)
        elif show_crash_overlay:
            sfx.stop_crash_falling()
            story_voices.stop_hijacked_loop(fade_ms=0)

        # Strict audio invariant: hijacked_sfx.mp3 may ONLY play during Act 1 flight toward the checkpoint
        # (with a 0.45s fade-out grace window when entering Cutscene 2). Stop immediately in all other states!
        if story_voices.is_hijacked_playing():
            in_act1_flight = (
                app_phase == "PLAYING"
                and career.is_story_mode
                and story.active
                and story.current_act == 1
                and aircraft_state == "FLYING"
                and not show_crash_overlay
                and not in_start_menu
            )
            in_cs2_fade = (app_phase == "STORY_CUTSCENE_2" and cutscene2_t < 0.45)
            if not (in_act1_flight or in_cs2_fade):
                story_voices.stop_hijacked_loop(fade_ms=0)

        ui_mouse_now = to_ui_pos(pygame.mouse.get_pos())
        if app_phase == "STORY_CUTSCENE_2":
            draw_cutscene2_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_lg, font_md, font_sm,
                cutscene2_t, CUTSCENE2_DUR, ui_mouse_now,
            )
        elif app_phase == "STORY_CUTSCENE_3":
            draw_cutscene3_medal_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_title, font_lg, font_md, font_sm,
                cutscene3_t, CUTSCENE3_DUR, ui_mouse_now,
            )
        elif app_phase == "STORY_CUTSCENE_4":
            draw_cutscene4_briefing_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_title, font_lg, font_md, font_sm,
                cutscene4_t, CUTSCENE4_DUR, ui_mouse_now,
            )
        elif app_phase == "STORY_CUTSCENE_TAKEOFF":
            draw_cutscene_takeoff_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_title, font_lg, font_md, font_sm,
                cutscene_takeoff_t, CUTSCENE_TAKEOFF_DUR, ui_mouse_now,
            )
        elif app_phase == "STORY_BOSS_APPROACH":
            boss_app_dist_km = float(np.linalg.norm(boss_approach_end_pos - pos)) / 1000.0 + 0.9
            draw_boss_approach_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_lg, font_md, font_sm,
                boss_approach_t, BOSS_APPROACH_DUR, boss_app_dist_km, ui_mouse_now,
            )
        elif app_phase == "STORY_CUTSCENE_5":
            draw_cutscene5_sacrifice_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_lg, font_md, font_sm,
                cutscene5_t, CUTSCENE5_DUR, ui_mouse_now,
                ram_impact_t=CS5_RAM_IMPACT_T,
            )
        elif app_phase == "TRAILER":
            draw_trailer_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_lg, font_md, font_sm,
                trailer_t, TRAILER_DUR, trailer_caption, trailer_sub,
                trailer_cut_flash, ui_mouse_now,
                cloud_veil=trailer_cloud_veil,
            )
        elif app_phase == "MENU":
            draw_start_menu_overlay(
                ctx, hud_prog, menu_vao, menu_tex,
                font_title, font_lg, font_md, font_sm,
                career, dep_idx, dst_idx, time_idx, weather_idx, cam_mode, menu_focus_row,
                ui_mouse_now,
                continent_filter=continent_filter,
                search_query=search_query,
                filtered_count=len(filtered_indices),
                menu_page=menu_page,
                selected_war_idx=selected_war_idx,
                settings=settings,
                sim_time=sim_time,
                root_hover_anim=root_hover_anim,
                root_focus_idx=root_focus_idx,
                rebinding_action=rebinding_action,
                active_slider=active_slider,
                story=story,
            )
        else:
            # Smooth fade-in/out Territory Border Entry Banner + ATC Storm Clearance / Windy Advisory / War Alerts
            if border_banner_timer > 0.0:
                if border_banner_timer > 3.6:
                    b_alpha = (4.2 - border_banner_timer) / 0.6
                elif border_banner_timer < 0.8:
                    b_alpha = border_banner_timer / 0.8
                else:
                    b_alpha = 1.0
            else:
                b_alpha = 0.0
            cairo_pos_now = AIRPORTS_BY_ID["egypt"]["pos"]
            dist_to_cai_m = math.hypot(float(pos[0]) - float(cairo_pos_now[0]), float(pos[2]) - float(cairo_pos_now[1]))
            ias_kt = float(speed) * 2.7
            swp_hud = story.active_waypoint if (career.is_story_mode and story.active) else None
            if isinstance(swp_hud, dict):
                dist_to_dest = math.hypot(float(pos[0]) - float(swp_hud["x"]), float(pos[2]) - float(swp_hud["z"]))
            elif is_combat_jet_now and war_engine.active:
                _ptgt_d = war_engine.get_priority_target(pos)
                dist_to_dest = float(np.linalg.norm(_ptgt_d["pos"] - pos)) if _ptgt_d is not None else dist_to_cai_m
            else:
                dist_to_dest = dist_to_cai_m
            story_dist_m = dist_to_dest

            if is_combat_jet_now and war_engine.active and not show_crash_overlay:
                story_wp_hud = story.active_waypoint if (career.is_story_mode and story.active and story.current_act == 3) else None
                story_obj_top = ""
                if career.is_story_mode and story.active and story.current_act == 3:
                    story_obj_top = story.get_objective_status(dist_m=dist_to_dest, ias_kt=ias_kt, on_ground=on_ground)
                draw_war_banner_and_targets_overlay(
                    ctx, hud_prog, menu_vao, menu_tex,
                    font_md, font_sm, font_xs,
                    war_engine, view_mat, active_world_proj, pos, cam_mode, sim_time,
                    story_wp=story_wp_hud,
                    story_obj_banner=story_obj_top,
                )
            if career.is_story_mode and story.active and story.current_act == 4 and not story.boss_defeated and not show_crash_overlay:
                draw_boss_health_bar_overlay(
                    ctx, hud_prog, banner_vao, banner_tex,
                    font_md, font_sm,
                    story.boss_hp, story.boss_max_hp,
                    story.boss_shield_active, story.boss_escorts_left, sim_time,
                )
            else:
                draw_border_and_atc_overlay(
                    ctx, hud_prog, banner_vao, banner_tex,
                    font_lg, font_md, font_sm,
                    "" if (is_combat_jet_now and war_engine.show_briefing) else border_banner_text,
                    border_banner_is_ocean,
                    0.0 if (is_combat_jet_now and war_engine.show_briefing) else b_alpha,
                    atc_banner_text, atc_is_hazard, engine_failed,
                    (freelook_locked or rmb_dragging), sim_time,
                )

            if career.is_story_mode and story.active:
                # Dedicated Story-Focused Top-Left HUD (replaces generic sandbox flight telemetry in Story Mode!)
                draw_story_hud_overlay(
                    ctx, hud_prog, hud_vao, hud_tex,
                    font_md, font_sm,
                    story, story_dist_m, ias_kt, on_ground, sim_time,
                )
            else:
                draw_hud_overlay(
                    ctx, hud_prog, hud_vao, hud_tex,
                    font_lg, font_md, font_sm,
                    mission, career, pos, yaw, speed, climb_rate, time_of_day, cam_mode, weather["label"], speed_boost,
                    territory_name=current_territory,
                    war_engine=war_engine,
                )
            draw_top_right_status_overlay(
                ctx, hud_prog, tr_vao, tr_tex,
                font_timer, font_md, font_sm,
                career, flaps, airbrake, stall_warning, aircraft_state, weather, speed_boost,
                ui_mouse_now, fps_val,
                engine_failed=engine_failed,
                war_engine=war_engine,
                story=story,
                dist_to_runway_m=dist_to_cai_m,
            )
            draw_minimap_overlay(
                ctx, hud_prog, mm_vao, mm_tex,
                minimap_basemap, font_sm, font_xs,
                mission, pos, yaw, flight_trail, minimap_local_zoom,
            )
            if cam_mode == "COCKPIT" and not show_crash_overlay and not (career.is_story_mode and story.campaign_victory):
                draw_cockpit_radio_tuner_overlay(
                    ctx, hud_prog, radio_vao, radio_tex,
                    font_md, font_sm, radio, sim_time,
                )
            if radio_wheel_open and not show_crash_overlay:
                draw_gta_radio_wheel_overlay(
                    ctx, hud_prog, menu_vao, menu_tex,
                    font_lg, font_md, font_sm,
                    radio, radio_hover_slot, sim_time,
                )
            if career.is_story_mode and story.campaign_victory:
                draw_story_victory_overlay(
                    ctx, hud_prog, menu_vao, menu_tex,
                    font_title, font_lg, font_md, font_sm,
                    story, ui_mouse_now,
                )
            elif show_crash_overlay:
                draw_crash_or_gameover_overlay(
                    ctx, hud_prog, menu_vao, menu_tex,
                    font_title, font_lg, font_md,
                    career, aircraft_state, crash_reason, ui_mouse_now,
                    war_engine=war_engine,
                )

        pygame.display.flip()

    # Clean shutdown on QUIT: stop all audio/radio/cutscene/voices/mixer & release OpenGL context cleanly
    try:
        cutscene_player.stop()
        story_voices.stop_all()
        settings.save()
        radio.stop(force_stop_mixer=True)
        sfx.stop_all_flight_sfx()
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.quit()
    except Exception:
        pass
    try:
        ctx.release()
    except Exception:
        pass
    pygame.quit()


if __name__ == "__main__":
    main()
