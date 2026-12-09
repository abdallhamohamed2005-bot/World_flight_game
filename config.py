import math
import os
import numpy as np

WIDTH, HEIGHT = 1280, 720
SHADOW_RES = 2048

BASE_DIR = r"C:\GAMAGM\Computer Graphics"

PLANE_OBJ_PATH = os.path.join(BASE_DIR, "assets", "plane", "PLANE.obj")
PLANE_SPAN = 18.0
NOSE_FIX_YAW = 0.0
# Exact centerline offset found from PLANE.obj vertices (fuselage median x = -2.63)
PLANE_CENTER_X_FIX = 2.63
COCKPIT_PNG_PATH = os.path.join(BASE_DIR, "assets", "plane", "cockpit.png")

# Army Fighter Jet (McDonnell Douglas F-15 Eagle) asset & textures
F15_DIR = os.path.join(BASE_DIR, "assets", "mcdonnell-douglas-f-15-eagle-fighter-jet")
F15_OBJ_PATH = os.path.join(
    F15_DIR, "source", "McDonnell Douglas F-15 Eagle Fighter Jet", "McDonnell Douglas F-15 Eagle Fighter Jet.obj"
)
F15_TEX_DIR = os.path.join(F15_DIR, "textures")
F15_SPAN = 19.5
F15_NOSE_FIX_YAW = math.pi  # OBJ nose points along -Z; rotate 180 deg to align with +Z forward

# Audio SFX directory and assets (Civil + Army War Mode)
SFX_DIR = os.path.join(BASE_DIR, "assets", "sfx")
SFX_PATHS = {
    "pilot_voice": os.path.join(SFX_DIR, "pilot voice.WAV"),
    "sinking": os.path.join(SFX_DIR, "sinking.WAV"),
    "crash_falling": os.path.join(SFX_DIR, "Plane Crashing Sounds With Alarms.mp3"),
    "water_crash": os.path.join(SFX_DIR, "Waterside Explosion Water Sound Effects.mp3"),
    "airplane": os.path.join(SFX_DIR, "Airplane Sound Effect (inside the airplane).mp3"),
    "rain": os.path.join(SFX_DIR, "Rain Sounds 15 seconds soundtrack.mp3"),
    "thunder": os.path.join(SFX_DIR, "Thunder Sound effect.mp3"),
    "wind": os.path.join(SFX_DIR, "Wind Sound FX.mp3"),
    "jet_engine": os.path.join(SFX_DIR, "Ace Combat 7 Distant Jet Ambient Noise.mp3"),
    "war_ambience": os.path.join(SFX_DIR, "War Ambience with Gunfire, Explosions & Fighter Jet and Helicopter Fly Bys.mp3"),
    "gun_shot": os.path.join(SFX_DIR, "gun shot.WAV"),
    "explosion": os.path.join(SFX_DIR, "Big Explosion Sound Effect.mp3"),
}
MENU_SONG_PATH = os.path.join(SFX_DIR, "menu song", "The Weeknd - Moth To A Flame .mp3")
MENU_SONG_BPM = 120.0

# GTA-Style In-Flight Radio Stations (Hold [R] to tune)
RADIO_DIR = os.path.join(SFX_DIR, "Radio")
RADIO_STATIONS = [
    {
        "id": "radio_9090",
        "name": "Radio 9090",
        "freq": "90.9 FM",
        "genre": "Talk & Cairo Live",
        "color": (255, 168, 52),
        "tracks": [
            (os.path.join(RADIO_DIR, "التعامل مع دور البرد المنتظر.mp3"), "Radio 9090 Live Broadcast", 737.0),
        ],
    },
    {
        "id": "on_sport_fm",
        "name": "On Sport FM",
        "freq": "93.7 FM",
        "genre": "Sports Radio",
        "color": (64, 218, 128),
        "volume_mult": 1.65,
        "boost_gain_db": 10.5,
        "tracks": [
            (os.path.join(RADIO_DIR, "الحلقة المنتظرة .mp3"), "On Sport FM Special Episode", 867.0),
        ],
    },
    {
        "id": "sha3by_fm",
        "name": "Sha3by FM",
        "freq": "95.0 FM",
        "genre": "Egyptian Rap & Pop",
        "color": (255, 78, 168),
        "tracks": [
            (os.path.join(RADIO_DIR, "sha3by fm", "SHOFT KALAM - MARWAN PABLO x LEGE-CY .mp3"), "Marwan Pablo x Lege-Cy - Shoft Kalam", 150.0),
            (os.path.join(RADIO_DIR, "sha3by fm", "Karim Osama Ymkn 3la Bali.mp3"), "Karim Osama - Ymkn 3la Bali", 171.0),
            (os.path.join(RADIO_DIR, "sha3by fm", "Lege-Cy - AMARA LIVE.mp3"), "Lege-Cy - Amara Live", 162.0),
            (os.path.join(RADIO_DIR, "sha3by fm", "ZIAD ZAZA - MATEEGY NGRAB TANI  .mp3"), "Ziad Zaza - Mateegy Ngrab Tani", 197.0),
            (os.path.join(RADIO_DIR, "sha3by fm", "Haramt Ahebak - Warda حرمت أحبك - وردة.mp3"), "Warda - Haramt Ahebak", 329.0),
            (os.path.join(RADIO_DIR, "sha3by fm", "Nasser - Leh Official Audio - 2025 ناصر - ليه.mp3"), "Nasser - Leh (2025)", 160.0),
            (os.path.join(RADIO_DIR, "sha3by fm", "Amr Diab - Bayen Habeit (Audio عمرو دياب - باين حبيت (كلمات.mp3"), "Amr Diab - Bayen Habeit", 187.0),
        ],
    },
    {
        "id": "hits_radio",
        "name": "Hits Radio",
        "freq": "104.2 FM",
        "genre": "Global Hits",
        "color": (82, 198, 255),
        "tracks": [
            (os.path.join(RADIO_DIR, "Hits Radio", "The Weeknd - Blinding Lights (Official Audio).mp3"), "The Weeknd - Blinding Lights", 203.0),
            (os.path.join(RADIO_DIR, "Hits Radio", "Travis Scott - SICKO MODE ft. Drake.mp3"), "Travis Scott - SICKO MODE ft. Drake", 322.0),
            (os.path.join(RADIO_DIR, "Hits Radio", "WHERE ARE YOU.mp3"), "Where Are You", 180.0),
            (os.path.join(RADIO_DIR, "Hits Radio", "Hugel - Morenita - feat. Cumbiafrica.mp3"), "Hugel - Morenita ft. Cumbiafrica", 176.0),
            (MENU_SONG_PATH, "The Weeknd - Moth To A Flame", 234.0),
        ],
    },
]
WAR_HIGHSCORE_PATH = os.path.join(BASE_DIR, "war_highscore.json")
STORY_SAVE_PATH = os.path.join(BASE_DIR, "story_save.json")
STORY_CUTSCENE_PATH = os.path.join(
    BASE_DIR, "assets", "cut scenes", "No Russian Airplane Hijack Post-Credit Stinger Cutscene.mp4"
)
STORY_FUNERAL_CUTSCENE_PATH = os.path.join(
    BASE_DIR, "assets", "cut scenes", "Funeral Scene.mp4"
)
STORY_FUNERAL_START_S = 84.0   # Strictly 01:24
STORY_FUNERAL_END_S = 114.0    # Strictly 01:54
STORY_BOSS_MUSIC_PATH = os.path.join(SFX_DIR, "cutscene music", "The End .mp3")
STORY_ENDING_MUSIC_PATH = os.path.join(SFX_DIR, "cutscene music", "Doing It Wrong - Drake.mp3")
STORY_VOICES_DIR = os.path.join(SFX_DIR, "story_voices")
STORY_HIJACKED_SFX_PATH = os.path.join(STORY_VOICES_DIR, "hijacked_sfx.mp3")
STORY_MEDAL_MUSIC_PATH = os.path.join(STORY_VOICES_DIR, "افتتاحية مصرية - عمر خيرت.mp3")
STORY_BRIEFING_BG_MUSIC_PATH = os.path.join(STORY_VOICES_DIR, "رأفت الهجان .mp3")
STORY_ACTS = [
    {
        "act": 1,
        "code": "ACT I",
        "hud_title": "ACT I // FLIGHT 7500 — THE CHECKPOINT",
        "title": "Act 1: Flight 7500 — The Checkpoint",
        "short_title": "The Checkpoint",
        "aircraft": "COMMERCIAL AIRLINER",
        "weather_id": "windy",
        "time_of_day": 18.25,
        "summary": "Fly Flight 7500 toward the emergency navigation checkpoint as crisis unfolds aboard the cabin.",
        "objective": "Fly to the Emergency Navigation Checkpoint",
        "target_kills": 0,
    },
    {
        "act": 2,
        "code": "ACT II",
        "hud_title": "ACT II // MAYDAY — ENGINE ON FIRE",
        "title": "Act 2: Emergency Touchdown on Fire",
        "short_title": "Engine On Fire",
        "aircraft": "AIRLINER (ENGINE 2 FIRE)",
        "weather_id": "rainy",
        "time_of_day": 19.45,
        "summary": "Engine 2 is burning. Land safely between emergency vehicles on Runway 05 and stop (IAS < 15).",
        "objective": "Land safely on Runway 05 & stop (IAS < 15)",
        "target_kills": 0,
    },
    {
        "act": 3,
        "code": "ACT III",
        "hud_title": "ACT III // DAWN SCRAMBLE — BOSS APPROACH",
        "title": "Act 3: Dawn Scramble & Boss Approach",
        "short_title": "Dawn Scramble",
        "aircraft": "F-15 EAGLE STRIKE",
        "weather_id": "clear",
        "time_of_day": 6.1,
        "summary": "Launch in the F-15 Eagle at dawn and fly the cinematic intercept approach into the Boss Fighter zone.",
        "objective": "Launch F-15 Eagle & close in on the Boss Squadron",
        "target_kills": 0,
    },
    {
        "act": 4,
        "code": "ACT IV",
        "hud_title": "ACT IV // IRON SHIELD — BOSS FIGHT",
        "title": "Act 4: Final Army Boss Fight",
        "short_title": "Iron Shield Boss",
        "aircraft": "F-15 EAGLE STRIKE",
        "weather_id": "windy",
        "time_of_day": 17.8,
        "summary": "Destroy the armoring escort jets to strip the Boss Jet's shield, then destroy the Boss Fighter.",
        "objective": "Destroy armoring escorts & defeat the Boss Jet",
        "target_kills": 5,
    },
]
OCEAN_SHIP_COUNT = 140

CITY_OBJ_PATH = os.path.join(BASE_DIR, "assets", "city", "OBJ", "city_new.obj")
CITY_OBJ_SPAN = 1850.0
CITY_OBJ_POS = (1350.0, 0.0, 200.0)
CITY_OBJ_ROT_Y = 0.0


def _resolve_paris_obj_path() -> str:
    candidates = [
        os.path.join(BASE_DIR, "assets", "city", "paris", "paris.obj"),
        os.path.join(BASE_DIR, "assets", "city", "paris", "textures", "paris.obj"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


PARIS_OBJ_PATH = _resolve_paris_obj_path()
PARIS_OBJ_SPAN = 1350.0

CITY_TILE_SPACING = 1350.0
CITY_TILE_GRID = 5

CITY_ROAD_CENTER_X = 1350.0
CITY_ROAD_CENTER_Z = 200.0
CITY_ROAD_HALF_EXTENT = 1400.0
CITY_BLOCK_CELL = 200.0
CITY_ROAD_HALF_W = 12.0
CITY_CAR_COUNT = 120

# Full-Earth Equirectangular World Projection anchored at Cairo (30.1 N, 31.4 E) -> (0, 0)
EARTH_ORIGIN_LON = 31.4
EARTH_ORIGIN_LAT = 30.1
EARTH_DEG_X = 780.0
EARTH_DEG_Z = 840.0
WORLD_UNITS_PER_KM = 7.6


def latlon_to_xz(lat: float, lon: float) -> tuple[float, float]:
    x = (lon - EARTH_ORIGIN_LON) * EARTH_DEG_X
    z = -(lat - EARTH_ORIGIN_LAT) * EARTH_DEG_Z
    return (round(float(x), 1), round(float(z), 1))


def xz_to_latlon(x: float, z: float) -> tuple[float, float]:
    lon = EARTH_ORIGIN_LON + (float(x) / EARTH_DEG_X)
    lat = EARTH_ORIGIN_LAT - (float(z) / EARTH_DEG_Z)
    return lat, lon


_MIN_X, _MIN_Z = latlon_to_xz(85.0, -180.0)
_MAX_X, _MAX_Z = latlon_to_xz(-85.0, 180.0)
WORLD_MAP_BOUNDS = (_MIN_X, _MAX_X, _MIN_Z, _MAX_Z)

# Complete 195 Recognized Countries (193 UN Member States + Palestine & Vatican City)
# Format: (id, code, country, city, lat, lon, continent)
_RAW_195_COUNTRIES = [
    # Flagship / Primary Hubs first for immediate selection convenience
    ("egypt", "CAI", "Egypt", "Cairo", 30.10, 31.40, "Africa"),
    ("france", "CDG", "France", "Paris", 49.01, 2.55, "Europe"),
    ("russia", "SVO", "Russia", "Moscow", 55.97, 37.41, "Europe"),
    ("saudi_arabia", "RUH", "Saudi Arabia", "Riyadh", 24.96, 46.70, "Asia"),
    ("united_states", "JFK", "United States", "New York", 40.64, -73.78, "North America"),
    ("united_kingdom", "LHR", "United Kingdom", "London", 51.47, -0.45, "Europe"),
    ("japan", "HND", "Japan", "Tokyo", 35.55, 139.78, "Asia"),
    ("brazil", "GRU", "Brazil", "Brasilia", -15.87, -47.92, "South America"),
    ("australia", "SYD", "Australia", "Sydney", -33.95, 151.18, "Oceania"),
    ("united_arab_emirates", "DXB", "United Arab Emirates", "Dubai", 25.25, 55.36, "Asia"),
    ("cyprus", "LCA", "Cyprus", "Larnaca", 34.88, 33.62, "Europe"),
    ("lebanon", "BEY", "Lebanon", "Beirut", 33.82, 35.49, "Asia"),
    ("jordan", "AMM", "Jordan", "Amman", 31.72, 35.99, "Asia"),
    # Africa (remaining 53 countries = 54 total Africa)
    ("algeria", "ALG", "Algeria", "Algiers", 36.69, 3.22, "Africa"),
    ("angola", "LAD", "Angola", "Luanda", -8.86, 13.23, "Africa"),
    ("benin", "COO", "Benin", "Cotonou", 6.36, 2.38, "Africa"),
    ("botswana", "GBE", "Botswana", "Gaborone", -24.56, 25.92, "Africa"),
    ("burkina_faso", "OUA", "Burkina Faso", "Ouagadougou", 12.35, -1.51, "Africa"),
    ("burundi", "BJM", "Burundi", "Bujumbura", -3.32, 29.32, "Africa"),
    ("cabo_verde", "RAI", "Cabo Verde", "Praia", 14.94, -23.48, "Africa"),
    ("cameroon", "NSI", "Cameroon", "Yaounde", 3.72, 11.55, "Africa"),
    ("central_african_republic", "BGF", "Central African Republic", "Bangui", 4.40, 18.52, "Africa"),
    ("chad", "NDJ", "Chad", "N'Djamena", 12.13, 15.03, "Africa"),
    ("comoros", "HAH", "Comoros", "Moroni", -11.53, 43.27, "Africa"),
    ("congo_republic", "BZV", "Republic of the Congo", "Brazzaville", -4.25, 15.25, "Africa"),
    ("congo_dr", "FIH", "DR Congo", "Kinshasa", -4.39, 15.44, "Africa"),
    ("cote_divoire", "ABJ", "Cote d'Ivoire", "Abidjan", 5.26, -3.93, "Africa"),
    ("djibouti", "JIB", "Djibouti", "Djibouti", 11.55, 43.16, "Africa"),
    ("equatorial_guinea", "SSG", "Equatorial Guinea", "Malabo", 3.76, 8.71, "Africa"),
    ("eritrea", "ASM", "Eritrea", "Asmara", 15.29, 38.91, "Africa"),
    ("eswatini", "SHO", "Eswatini", "Mbabane", -26.36, 31.72, "Africa"),
    ("ethiopia", "ADD", "Ethiopia", "Addis Ababa", 8.98, 38.80, "Africa"),
    ("gabon", "LBV", "Gabon", "Libreville", 0.46, 9.41, "Africa"),
    ("gambia", "BJL", "Gambia", "Banjul", 13.34, -16.65, "Africa"),
    ("ghana", "ACC", "Ghana", "Accra", 5.61, -0.17, "Africa"),
    ("guinea", "CKY", "Guinea", "Conakry", 9.58, -13.61, "Africa"),
    ("guinea_bissau", "OXB", "Guinea-Bissau", "Bissau", 11.89, -15.65, "Africa"),
    ("kenya", "NBO", "Kenya", "Nairobi", -1.32, 36.93, "Africa"),
    ("lesotho", "MSU", "Lesotho", "Maseru", -29.46, 27.55, "Africa"),
    ("liberia", "ROB", "Liberia", "Monrovia", 6.23, -10.36, "Africa"),
    ("libya", "TIP", "Libya", "Tripoli", 32.66, 13.16, "Africa"),
    ("madagascar", "TNR", "Madagascar", "Antananarivo", -18.80, 47.48, "Africa"),
    ("malawi", "LLW", "Malawi", "Lilongwe", -13.79, 33.78, "Africa"),
    ("mali", "BKO", "Mali", "Bamako", 12.53, -7.95, "Africa"),
    ("mauritania", "NKC", "Mauritania", "Nouakchott", 18.31, -15.97, "Africa"),
    ("mauritius", "MRU", "Mauritius", "Port Louis", -20.43, 57.68, "Africa"),
    ("morocco", "CMN", "Morocco", "Casablanca", 33.37, -7.59, "Africa"),
    ("mozambique", "MPM", "Mozambique", "Maputo", -25.92, 32.57, "Africa"),
    ("namibia", "WDH", "Namibia", "Windhoek", -22.48, 17.47, "Africa"),
    ("niger", "NIM", "Niger", "Niamey", 13.48, 2.18, "Africa"),
    ("nigeria", "LOS", "Nigeria", "Lagos", 6.58, 3.32, "Africa"),
    ("rwanda", "KGL", "Rwanda", "Kigali", -1.97, 30.14, "Africa"),
    ("sao_tome", "TMS", "Sao Tome and Principe", "Sao Tome", 0.38, 6.71, "Africa"),
    ("senegal", "DSS", "Senegal", "Dakar", 14.67, -17.07, "Africa"),
    ("seychelles", "SEZ", "Seychelles", "Victoria", -4.67, 55.52, "Africa"),
    ("sierra_leone", "FNA", "Sierra Leone", "Freetown", 8.62, -13.20, "Africa"),
    ("somalia", "MGQ", "Somalia", "Mogadishu", 2.01, 45.30, "Africa"),
    ("south_africa", "JNB", "South Africa", "Johannesburg", -26.14, 28.25, "Africa"),
    ("south_sudan", "JUB", "South Sudan", "Juba", 4.87, 31.60, "Africa"),
    ("sudan", "KRT", "Sudan", "Khartoum", 15.59, 32.55, "Africa"),
    ("tanzania", "DAR", "Tanzania", "Dar es Salaam", -6.88, 39.20, "Africa"),
    ("togo", "LFW", "Togo", "Lome", 6.17, 1.25, "Africa"),
    ("tunisia", "TUN", "Tunisia", "Tunis", 36.85, 10.23, "Africa"),
    ("uganda", "EBB", "Uganda", "Kampala", 0.04, 32.44, "Africa"),
    ("zambia", "LUN", "Zambia", "Lusaka", -15.33, 28.45, "Africa"),
    ("zimbabwe", "HRE", "Zimbabwe", "Harare", -17.93, 31.09, "Africa"),
    # Asia (remaining 43 countries = 48 total Asia including Saudi/Japan/UAE/Lebanon/Jordan)
    ("afghanistan", "KBL", "Afghanistan", "Kabul", 34.57, 69.21, "Asia"),
    ("armenia", "EVN", "Armenia", "Yerevan", 40.15, 44.40, "Asia"),
    ("azerbaijan", "GYD", "Azerbaijan", "Baku", 40.47, 50.05, "Asia"),
    ("bahrain", "BAH", "Bahrain", "Manama", 26.27, 50.63, "Asia"),
    ("bangladesh", "DAC", "Bangladesh", "Dhaka", 23.84, 90.40, "Asia"),
    ("bhutan", "PBH", "Bhutan", "Thimphu", 27.40, 89.42, "Asia"),
    ("brunei", "BWN", "Brunei", "Bandar Seri Begawan", 4.94, 114.93, "Asia"),
    ("cambodia", "PNH", "Cambodia", "Phnom Penh", 11.55, 104.84, "Asia"),
    ("china", "PEK", "China", "Beijing", 40.08, 116.58, "Asia"),
    ("georgia", "TBS", "Georgia", "Tbilisi", 41.67, 44.95, "Asia"),
    ("india", "DEL", "India", "New Delhi", 28.56, 77.10, "Asia"),
    ("indonesia", "CGK", "Indonesia", "Jakarta", -6.13, 106.66, "Asia"),
    ("iran", "IKA", "Iran", "Tehran", 35.42, 51.15, "Asia"),
    ("iraq", "BGW", "Iraq", "Baghdad", 33.26, 44.23, "Asia"),
    ("israel", "TLV", "Israel", "Tel Aviv", 32.01, 34.89, "Asia"),
    ("kazakhstan", "NQZ", "Kazakhstan", "Astana", 51.02, 71.47, "Asia"),
    ("kuwait", "KWI", "Kuwait", "Kuwait City", 29.23, 47.97, "Asia"),
    ("kyrgyzstan", "FRU", "Kyrgyzstan", "Bishkek", 43.06, 74.48, "Asia"),
    ("laos", "VTE", "Laos", "Vientiane", 17.99, 102.56, "Asia"),
    ("malaysia", "KUL", "Malaysia", "Kuala Lumpur", 2.75, 101.71, "Asia"),
    ("maldives", "MLE", "Maldives", "Male", 4.19, 73.53, "Asia"),
    ("mongolia", "UBN", "Mongolia", "Ulaanbaatar", 47.65, 106.82, "Asia"),
    ("myanmar", "RGN", "Myanmar", "Yangon", 16.91, 96.13, "Asia"),
    ("nepal", "KTM", "Nepal", "Kathmandu", 27.70, 85.36, "Asia"),
    ("north_korea", "FNJ", "North Korea", "Pyongyang", 39.22, 125.67, "Asia"),
    ("oman", "MCT", "Oman", "Muscat", 23.59, 58.28, "Asia"),
    ("pakistan", "ISB", "Pakistan", "Islamabad", 33.56, 72.85, "Asia"),
    ("palestine", "GZA", "Palestine", "Ramallah", 31.90, 35.20, "Asia"),
    ("philippines", "MNL", "Philippines", "Manila", 14.51, 121.02, "Asia"),
    ("qatar", "DOH", "Qatar", "Doha", 25.27, 51.61, "Asia"),
    ("singapore", "SIN", "Singapore", "Singapore", 1.36, 103.99, "Asia"),
    ("south_korea", "ICN", "South Korea", "Seoul", 37.46, 126.44, "Asia"),
    ("sri_lanka", "CMB", "Sri Lanka", "Colombo", 7.18, 79.88, "Asia"),
    ("syria", "DAM", "Syria", "Damascus", 33.41, 36.52, "Asia"),
    ("tajikistan", "DYU", "Tajikistan", "Dushanbe", 38.54, 68.83, "Asia"),
    ("thailand", "BKK", "Thailand", "Bangkok", 13.69, 100.75, "Asia"),
    ("timor_leste", "DIL", "Timor-Leste", "Dili", -8.55, 125.52, "Asia"),
    ("turkey", "IST", "Turkey", "Istanbul", 41.27, 28.75, "Asia"),
    ("turkmenistan", "ASB", "Turkmenistan", "Ashgabat", 37.99, 58.36, "Asia"),
    ("uzbekistan", "TAS", "Uzbekistan", "Tashkent", 41.26, 69.28, "Asia"),
    ("vietnam", "HAN", "Vietnam", "Hanoi", 21.22, 105.81, "Asia"),
    ("yemen", "SAH", "Yemen", "Sanaa", 15.48, 44.22, "Asia"),
    # Europe (remaining 41 countries = 45 total Europe including France/Russia/UK/Cyprus)
    ("albania", "TIA", "Albania", "Tirana", 41.41, 19.72, "Europe"),
    ("andorra", "LEU", "Andorra", "Andorra la Vella", 42.51, 1.52, "Europe"),
    ("austria", "VIE", "Austria", "Vienna", 48.11, 16.57, "Europe"),
    ("belarus", "MSQ", "Belarus", "Minsk", 53.88, 28.03, "Europe"),
    ("belgium", "BRU", "Belgium", "Brussels", 50.90, 4.48, "Europe"),
    ("bosnia", "SJJ", "Bosnia and Herzegovina", "Sarajevo", 43.82, 18.33, "Europe"),
    ("bulgaria", "SOF", "Bulgaria", "Sofia", 42.70, 23.41, "Europe"),
    ("croatia", "ZAG", "Croatia", "Zagreb", 45.74, 16.07, "Europe"),
    ("czechia", "PRG", "Czechia", "Prague", 50.10, 14.26, "Europe"),
    ("denmark", "CPH", "Denmark", "Copenhagen", 55.62, 12.66, "Europe"),
    ("estonia", "TLL", "Estonia", "Tallinn", 59.41, 24.83, "Europe"),
    ("finland", "HEL", "Finland", "Helsinki", 60.32, 24.96, "Europe"),
    ("germany", "FRA", "Germany", "Berlin", 52.37, 13.50, "Europe"),
    ("greece", "ATH", "Greece", "Athens", 37.94, 23.94, "Europe"),
    ("hungary", "BUD", "Hungary", "Budapest", 47.44, 19.26, "Europe"),
    ("iceland", "KEF", "Iceland", "Reykjavik", 63.98, -22.61, "Europe"),
    ("ireland", "DUB", "Ireland", "Dublin", 53.42, -6.27, "Europe"),
    ("italy", "FCO", "Italy", "Rome", 41.80, 12.24, "Europe"),
    ("latvia", "RIX", "Latvia", "Riga", 56.92, 23.97, "Europe"),
    ("liechtenstein", "ACH", "Liechtenstein", "Vaduz", 47.14, 9.52, "Europe"),
    ("lithuania", "VNO", "Lithuania", "Vilnius", 54.63, 25.29, "Europe"),
    ("luxembourg", "LUX", "Luxembourg", "Luxembourg", 49.62, 6.20, "Europe"),
    ("malta", "MLA", "Malta", "Valletta", 35.86, 14.48, "Europe"),
    ("moldova", "KIV", "Moldova", "Chisinau", 46.93, 28.93, "Europe"),
    ("monaco", "MCM", "Monaco", "Monaco", 43.73, 7.42, "Europe"),
    ("montenegro", "TGD", "Montenegro", "Podgorica", 42.36, 19.25, "Europe"),
    ("netherlands", "AMS", "Netherlands", "Amsterdam", 52.31, 4.76, "Europe"),
    ("north_macedonia", "SKP", "North Macedonia", "Skopje", 41.96, 21.62, "Europe"),
    ("norway", "OSL", "Norway", "Oslo", 60.19, 11.10, "Europe"),
    ("poland", "WAW", "Poland", "Warsaw", 52.17, 20.97, "Europe"),
    ("portugal", "LIS", "Portugal", "Lisbon", 38.78, -9.14, "Europe"),
    ("romania", "OTP", "Romania", "Bucharest", 44.57, 26.08, "Europe"),
    ("san_marino", "RMI", "San Marino", "San Marino", 43.94, 12.46, "Europe"),
    ("serbia", "BEG", "Serbia", "Belgrade", 44.82, 20.31, "Europe"),
    ("slovakia", "BTS", "Slovakia", "Bratislava", 48.17, 17.21, "Europe"),
    ("slovenia", "LJU", "Slovenia", "Ljubljana", 46.22, 14.46, "Europe"),
    ("spain", "MAD", "Spain", "Madrid", 40.47, -3.56, "Europe"),
    ("sweden", "ARN", "Sweden", "Stockholm", 59.65, 17.92, "Europe"),
    ("switzerland", "ZRH", "Switzerland", "Zurich", 47.46, 8.55, "Europe"),
    ("ukraine", "KBP", "Ukraine", "Kyiv", 50.35, 30.89, "Europe"),
    ("vatican_city", "VAT", "Vatican City", "Vatican City", 41.90, 12.45, "Europe"),
    # North America (remaining 22 countries = 23 total North America including USA)
    ("antigua_barbuda", "ANU", "Antigua and Barbuda", "St. John's", 17.14, -61.79, "North America"),
    ("bahamas", "NAS", "Bahamas", "Nassau", 25.04, -77.47, "North America"),
    ("barbados", "BGI", "Barbados", "Bridgetown", 13.07, -59.49, "North America"),
    ("belize", "BZE", "Belize", "Belize City", 17.54, -88.31, "North America"),
    ("canada", "YYZ", "Canada", "Toronto", 43.68, -79.63, "North America"),
    ("costa_rica", "SJO", "Costa Rica", "San Jose", 9.99, -84.21, "North America"),
    ("cuba", "HAV", "Cuba", "Havana", 22.99, -82.41, "North America"),
    ("dominica", "DOM", "Dominica", "Roseau", 15.55, -61.30, "North America"),
    ("dominican_republic", "SDQ", "Dominican Republic", "Santo Domingo", 18.43, -69.67, "North America"),
    ("el_salvador", "SAL", "El Salvador", "San Salvador", 13.44, -89.06, "North America"),
    ("grenada", "GND", "Grenada", "St. George's", 12.00, -61.79, "North America"),
    ("guatemala", "GUA", "Guatemala", "Guatemala City", 14.58, -90.53, "North America"),
    ("haiti", "PAP", "Haiti", "Port-au-Prince", 18.58, -72.29, "North America"),
    ("honduras", "TGU", "Honduras", "Tegucigalpa", 14.06, -87.22, "North America"),
    ("jamaica", "KIN", "Jamaica", "Kingston", 17.94, -76.79, "North America"),
    ("mexico", "MEX", "Mexico", "Mexico City", 19.44, -99.07, "North America"),
    ("nicaragua", "MGA", "Nicaragua", "Managua", 12.14, -86.17, "North America"),
    ("panama", "PTY", "Panama", "Panama City", 9.07, -79.38, "North America"),
    ("saint_kitts", "SKB", "Saint Kitts and Nevis", "Basseterre", 17.31, -62.72, "North America"),
    ("saint_lucia", "UVF", "Saint Lucia", "Castries", 13.73, -60.95, "North America"),
    ("saint_vincent", "SVD", "Saint Vincent and the Grenadines", "Kingstown", 13.16, -61.15, "North America"),
    ("trinidad_tobago", "POS", "Trinidad and Tobago", "Port of Spain", 10.60, -61.34, "North America"),
    # South America (remaining 11 countries = 12 total South America including Brazil)
    ("argentina", "EZE", "Argentina", "Buenos Aires", -34.82, -58.54, "South America"),
    ("bolivia", "LPB", "Bolivia", "La Paz", -16.51, -68.19, "South America"),
    ("chile", "SCL", "Chile", "Santiago", -33.39, -70.79, "South America"),
    ("colombia", "BOG", "Colombia", "Bogota", 4.70, -74.15, "South America"),
    ("ecuador", "UIO", "Ecuador", "Quito", -0.13, -78.36, "South America"),
    ("guyana", "GEO", "Guyana", "Georgetown", 6.50, -58.25, "South America"),
    ("paraguay", "ASU", "Paraguay", "Asuncion", -25.24, -57.52, "South America"),
    ("peru", "LIM", "Peru", "Lima", -12.02, -77.11, "South America"),
    ("suriname", "PBM", "Suriname", "Paramaribo", 5.45, -55.19, "South America"),
    ("uruguay", "MVD", "Uruguay", "Montevideo", -34.84, -56.03, "South America"),
    ("venezuela", "CCS", "Venezuela", "Caracas", 10.60, -66.99, "South America"),
    # Oceania (remaining 13 countries = 14 total Oceania including Australia)
    ("fiji", "NAN", "Fiji", "Suva", -17.76, 177.44, "Oceania"),
    ("kiribati", "TRW", "Kiribati", "Tarawa", 1.38, 173.15, "Oceania"),
    ("marshall_islands", "MAJ", "Marshall Islands", "Majuro", 7.06, 171.27, "Oceania"),
    ("micronesia", "PNI", "Micronesia", "Palikir", 6.99, 158.21, "Oceania"),
    ("nauru", "INU", "Nauru", "Yaren", -0.55, 166.92, "Oceania"),
    ("new_zealand", "AKL", "New Zealand", "Auckland", -37.01, 174.79, "Oceania"),
    ("palau", "ROR", "Palau", "Ngerulmud", 7.37, 134.54, "Oceania"),
    ("papua_new_guinea", "POM", "Papua New Guinea", "Port Moresby", -9.44, 147.22, "Oceania"),
    ("samoa", "APW", "Samoa", "Apia", -13.83, -172.01, "Oceania"),
    ("solomon_islands", "HIR", "Solomon Islands", "Honiara", -9.43, 160.05, "Oceania"),
    ("tonga", "TBU", "Tonga", "Nuku'alofa", -21.24, -175.15, "Oceania"),
    ("tuvalu", "FUN", "Tuvalu", "Funafuti", -8.53, 179.20, "Oceania"),
    ("vanuatu", "VLI", "Vanuatu", "Port Vila", -17.70, 168.32, "Oceania"),
]

# Ensure exactly 195 recognized countries
assert len(_RAW_195_COUNTRIES) == 195, f"Expected 195 countries, got {len(_RAW_195_COUNTRIES)}"

WORLD_AIRPORTS = []
for aid, code, country, city, lat, lon, continent in _RAW_195_COUNTRIES:
    px, pz = latlon_to_xz(lat, lon)
    rhl = 620.0 if aid in ("egypt", "france", "russia", "saudi_arabia", "united_states", "united_kingdom", "japan", "brazil", "australia", "united_arab_emirates") else 520.0
    city_dx = 1200.0 if aid == "egypt" else 960.0
    city_dz = 200.0 if aid == "egypt" else 0.0
    WORLD_AIRPORTS.append({
        "id": aid,
        "code": code,
        "country": country,
        "city": city,
        "airport": f"{city} International ({code})",
        "lat": float(lat),
        "lon": float(lon),
        "continent": continent,
        "pos": (px, pz),
        "city_pos": (round(px + city_dx, 1), round(pz + city_dz, 1)),
        "rwy_half_len": rhl,
        "rwy_half_w": 28.0,
        "spawn_yaw": math.pi if lat >= 0.0 else 0.0,
        "landing_radius": 880.0,
    })

AIRPORTS_BY_ID = {a["id"]: a for a in WORLD_AIRPORTS}
# Convenient backward-compatible aliases
AIRPORTS_BY_ID.setdefault("cairo", AIRPORTS_BY_ID["egypt"])
AIRPORTS_BY_ID.setdefault("paris", AIRPORTS_BY_ID["france"])
AIRPORTS_BY_ID.setdefault("moscow", AIRPORTS_BY_ID["russia"])
AIRPORTS_BY_ID.setdefault("riyadh", AIRPORTS_BY_ID["saudi_arabia"])
AIRPORTS_BY_ID.setdefault("dubai", AIRPORTS_BY_ID["united_arab_emirates"])
AIRPORTS_BY_ID.setdefault("new_york", AIRPORTS_BY_ID["united_states"])
AIRPORTS_BY_ID.setdefault("london", AIRPORTS_BY_ID["united_kingdom"])
AIRPORTS_BY_ID.setdefault("tokyo", AIRPORTS_BY_ID["japan"])

CONTINENT_FILTERS = ["ALL", "Africa", "Asia", "Europe", "North America", "South America", "Oceania"]

DEFAULT_TOUR_ORDER = [
    "egypt", "france", "united_kingdom", "united_states", "canada", "mexico",
    "brazil", "argentina", "south_africa", "kenya", "united_arab_emirates",
    "saudi_arabia", "india", "china", "japan", "singapore", "australia",
    "new_zealand", "russia", "turkey", "italy", "spain", "cyprus", "lebanon", "jordan",
]

CORRIDOR_WAYPOINTS = {
    ("egypt", "france"): [
        ("Nile Delta Coast", *latlon_to_xz(31.8, 29.8), 240.0),
        ("Mediterranean Sea Crossing", *latlon_to_xz(37.5, 18.0), 340.0),
        ("French Alps Corridor", *latlon_to_xz(45.6, 7.2), 400.0),
    ],
    ("egypt", "russia"): [
        ("Eastern Mediterranean", *latlon_to_xz(34.5, 32.2), 260.0),
        ("Anatolian Highlands", *latlon_to_xz(39.2, 34.0), 360.0),
        ("Black Sea Crossing", *latlon_to_xz(43.5, 35.5), 340.0),
        ("Russian Winter Plains", *latlon_to_xz(50.5, 36.8), 320.0),
    ],
    ("egypt", "saudi_arabia"): [
        ("Red Sea Crossing", *latlon_to_xz(27.6, 35.8), 280.0),
        ("Arabian Golden Dunes", *latlon_to_xz(26.1, 41.8), 320.0),
    ],
    ("france", "united_kingdom"): [
        ("English Channel Crossing", *latlon_to_xz(50.4, 1.1), 240.0),
    ],
    ("united_kingdom", "united_states"): [
        ("North Atlantic East", *latlon_to_xz(50.0, -25.0), 380.0),
        ("Mid-Atlantic Ridge", *latlon_to_xz(46.5, -50.0), 380.0),
    ],
}

REGIONAL_DESTINATIONS = [
    {"from_id": "egypt", "to_id": "france", "country": "France", "airport": "Paris International (CDG)"},
    {"from_id": "france", "to_id": "russia", "country": "Russia", "airport": "Moscow International (SVO)"},
    {"from_id": "russia", "to_id": "saudi_arabia", "country": "Saudi Arabia", "airport": "Riyadh International (RUH)"},
]

# Flight & rendering constants
GROUND_Y = 1.65
TAKEOFF_SPEED = 46.0
STALL_SPEED = 32.0
MIN_SPEED = -12.0
MAX_SPEED = 215.0
EXPOSURE = 0.86

# Thunderstorm ATC Safe Altitude hazard band (meters AGL)
ATC_STORM_HAZARD_MIN_M = 420.0
ATC_STORM_HAZARD_MAX_M = 1250.0

WORLD_SIZE = 22000.0
WORLD_GRID_RES = 240
WORLD_TERRAIN_SCALE = 0.00042
MOUNTAIN_HEIGHT = 560.0
CLOUD_ALTITUDE = 420.0
WAVE_AMPLITUDE = 1.95

SEA_LEVEL_Y = -12.0
SEA_COLOR_RGB = (0.01, 0.11, 0.22)

LIGHT_DIR = np.array([0.48, 0.74, 0.47], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

TIME_PRESETS = [
    ("Morning", 7.5),
    ("Afternoon", 13.0),
    ("Sunset", 18.0),
    ("Night", 0.5),
]

WEATHER_PRESETS = [
    {
        "id": "clear", "label": "Clear",
        "haze": 0.0, "fog_density": 0.0, "cloud_cover": 0.36, "cloud_speed": 1.0,
        "sun_dim": 1.0, "storm_dark": 0.0, "wetness": 0.0, "rain_intensity": 0.0,
        "wind_strength": 0.0, "turbulence": 0.0, "lightning_rate": 0.0, "brake_grip": 1.0,
    },
    {
        "id": "windy", "label": "Windy",
        "haze": 0.16, "fog_density": 0.10, "cloud_cover": 0.56, "cloud_speed": 2.8,
        "sun_dim": 0.90, "storm_dark": 0.12, "wetness": 0.0, "rain_intensity": 0.0,
        "wind_strength": 21.0, "turbulence": 0.72, "lightning_rate": 0.0, "brake_grip": 0.96,
    },
    {
        "id": "fog", "label": "Fog",
        "haze": 0.75, "fog_density": 0.92, "cloud_cover": 0.84, "cloud_speed": 0.7,
        "sun_dim": 0.54, "storm_dark": 0.22, "wetness": 0.30, "rain_intensity": 0.0,
        "wind_strength": 3.5, "turbulence": 0.10, "lightning_rate": 0.0, "brake_grip": 0.90,
    },
    {
        "id": "rainy", "label": "Rainy",
        "haze": 0.52, "fog_density": 0.48, "cloud_cover": 0.90, "cloud_speed": 1.9,
        "sun_dim": 0.52, "storm_dark": 0.52, "wetness": 0.88, "rain_intensity": 0.75,
        "wind_strength": 13.0, "turbulence": 0.45, "lightning_rate": 0.0, "brake_grip": 0.72,
    },
    {
        "id": "thunderstorm", "label": "Thunderstorm",
        "haze": 0.72, "fog_density": 0.68, "cloud_cover": 0.97, "cloud_speed": 3.4,
        "sun_dim": 0.36, "storm_dark": 0.84, "wetness": 1.0, "rain_intensity": 1.0,
        "wind_strength": 28.0, "turbulence": 1.15, "lightning_rate": 0.32, "brake_grip": 0.56,
    },
]

BUILDING_SPECS = [
    {
        "name": "concourse_east",
        "obj_path": os.path.join(BASE_DIR, "assets", "Airport", "terminal.obj"),
        "span": 310.0, "scale": 1.0, "ground_base": True,
        "fallback_color": (0.68, 0.58, 0.46), "glass_boost": 0.24,
        "pos": (210.0, 0.0, -40.0), "rot_y": -math.pi * 0.5,
        "half_ext": (65.0, 130.0), "height": 42.0,
    },
    {
        "name": "concourse_west",
        "obj_path": os.path.join(BASE_DIR, "assets", "Airport", "terminal2.obj"),
        "span": 260.0, "scale": 1.0, "ground_base": True,
        "fallback_color": (0.58, 0.48, 0.38), "glass_boost": 0.22,
        "pos": (-185.0, 0.0, 30.0), "rot_y": math.pi * 0.5,
        "half_ext": (58.0, 115.0), "height": 36.0,
    },
]

CHECKPOINTS = []

# Historical War Mode Events (randomly selected at the start of every Army Fighter sortie)
WAR_HISTORICAL_EVENTS = [
    {
        "id": "october_1973_sinai",
        "title": "6 OCTOBER WAR",
        "date": "OCT 6, 1973",
        "theater": "Sinai & Suez Canal, Egypt",
        "anchor_airport": "egypt",
        "lat": 30.52,
        "lon": 32.92,
        "time_of_day": 14.0,
        "weather_id": "clear",
    },
    {
        "id": "ww2_el_alamein_1942",
        "title": "BATTLE OF EL ALAMEIN",
        "date": "OCT–NOV 1942",
        "theater": "El Alamein, Egypt",
        "anchor_airport": "egypt",
        "lat": 30.82,
        "lon": 28.95,
        "time_of_day": 16.8,
        "weather_id": "windy",
    },
    {
        "id": "sinai_1967_air_theater",
        "title": "SIX-DAY WAR (SINAI)",
        "date": "JUN 5, 1967",
        "theater": "Sinai Peninsula, Egypt",
        "anchor_airport": "egypt",
        "lat": 29.92,
        "lon": 33.42,
        "time_of_day": 8.5,
        "weather_id": "clear",
    },
    {
        "id": "suez_1956_campaign",
        "title": "SUEZ CAMPAIGN",
        "date": "OCT 29, 1956",
        "theater": "Suez Canal & Sinai, Egypt",
        "anchor_airport": "egypt",
        "lat": 30.92,
        "lon": 32.35,
        "time_of_day": 11.5,
        "weather_id": "clear",
    },
    {
        "id": "ww2_battle_of_britain_1940",
        "title": "BATTLE OF BRITAIN",
        "date": "SEP 15, 1940",
        "theater": "English Channel & Normandy",
        "anchor_airport": "united_kingdom",
        "lat": 50.65,
        "lon": 0.45,
        "time_of_day": 15.2,
        "weather_id": "windy",
    },
    {
        "id": "gulf_war_1991_desert_storm",
        "title": "GULF WAR (DESERT STORM)",
        "date": "JAN 17, 1991",
        "theater": "Kuwait & Arabian Gulf",
        "anchor_airport": "kuwait",
        "lat": 29.35,
        "lon": 47.65,
        "time_of_day": 17.6,
        "weather_id": "clear",
    },
]

# -----------------------------------------------------------------------------
# PERSISTENT USER SETTINGS (Audio Volumes, Camera Defaults & Rebindable Keys)
# -----------------------------------------------------------------------------
SETTINGS_FILE_PATH = os.path.join(BASE_DIR, "user_settings.json")

KEYBIND_ITEMS = [
    ("throttle_up",   "Throttle Up"),
    ("throttle_down", "Throttle Down"),
    ("steer_left",    "Bank / Steer Left"),
    ("steer_right",   "Bank / Steer Right"),
    ("pitch_up",      "Pitch Up"),
    ("pitch_down",    "Pitch Down"),
    ("boost",         "2X Boost / Turbo"),
    ("camera",        "Switch Camera"),
    ("flaps",         "Cycle Flaps"),
    ("brake",         "Airbrake / Brake"),
    ("radio",         "FM Radio Wheel"),
    ("fire",          "Cannon / Level"),
    ("map",           "Earth Map / Radar"),
    ("weather",       "Cycle Weather"),
]


def get_default_keybinds() -> dict[str, int]:
    import pygame
    return {
        "throttle_up":   pygame.K_w,
        "throttle_down": pygame.K_s,
        "steer_left":    pygame.K_a,
        "steer_right":   pygame.K_d,
        "pitch_up":      pygame.K_UP,
        "pitch_down":    pygame.K_DOWN,
        "boost":         pygame.K_x,
        "camera":        pygame.K_c,
        "flaps":         pygame.K_v,
        "brake":         pygame.K_b,
        "radio":         pygame.K_r,
        "fire":          pygame.K_SPACE,
        "map":           pygame.K_TAB,
        "weather":       pygame.K_g,
    }


def format_key_name(keycode: int) -> str:
    import pygame
    name = pygame.key.name(int(keycode)).upper()
    mapping = {
        "SPACE": "SPACE",
        "TAB": "TAB",
        "UP": "UP ARROW",
        "DOWN": "DOWN ARROW",
        "LEFT": "LEFT ARROW",
        "RIGHT": "RIGHT ARROW",
        "LEFT SHIFT": "L-SHIFT",
        "RIGHT SHIFT": "R-SHIFT",
        "LEFT CTRL": "L-CTRL",
        "RIGHT CTRL": "R-CTRL",
        "BACKSPACE": "BKSP",
        "RETURN": "ENTER",
    }
    return mapping.get(name, name[:10])


class GameSettings:
    """Manages Music Volume, SFX Volume, Flight Defaults, and Rebindable Key Binds."""

    def __init__(self, path: str = SETTINGS_FILE_PATH):
        self.path = path
        self.music_volume: float = 1.0
        self.sfx_volume: float = 1.0
        self.default_camera: str = "CHASE"
        self.invert_pitch: bool = False
        self.fullscreen: bool = True
        self.keybinds: dict[str, int] = get_default_keybinds()
        self.load()

    def reset_defaults(self):
        self.music_volume = 1.0
        self.sfx_volume = 1.0
        self.default_camera = "CHASE"
        self.invert_pitch = False
        self.fullscreen = True
        self.keybinds = get_default_keybinds()
        self.save()

    def load(self):
        import json
        defaults = get_default_keybinds()
        if not os.path.isfile(self.path):
            self.keybinds = defaults
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.music_volume = max(0.0, min(1.0, float(data.get("music_volume", 1.0))))
            self.sfx_volume = max(0.0, min(1.0, float(data.get("sfx_volume", 1.0))))
            cam = str(data.get("default_camera", "CHASE")).upper()
            self.default_camera = cam if cam in ("CHASE", "COCKPIT") else "CHASE"
            self.invert_pitch = bool(data.get("invert_pitch", False))
            self.fullscreen = bool(data.get("fullscreen", True))
            kb = data.get("keybinds", {})
            merged = dict(defaults)
            if isinstance(kb, dict):
                for k in defaults:
                    if k in kb and isinstance(kb[k], int):
                        merged[k] = int(kb[k])
            self.keybinds = merged
        except Exception:
            self.keybinds = defaults

    def save(self):
        import json
        try:
            payload = {
                "music_volume": round(float(self.music_volume), 3),
                "sfx_volume": round(float(self.sfx_volume), 3),
                "default_camera": self.default_camera,
                "invert_pitch": bool(self.invert_pitch),
                "fullscreen": bool(self.fullscreen),
                "keybinds": {k: int(v) for k, v in self.keybinds.items()},
            }
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass

