import math
import random
import moderngl
import numpy as np
from config import (
    CITY_BLOCK_CELL,
    CITY_CAR_COUNT,
    CITY_ROAD_CENTER_X,
    CITY_ROAD_CENTER_Z,
    CITY_ROAD_HALF_EXTENT,
    CITY_ROAD_HALF_W,
    F15_NOSE_FIX_YAW,
    GROUND_Y,
    OCEAN_SHIP_COUNT,
    SEA_LEVEL_Y,
    WAR_HISTORICAL_EVENTS,
    WORLD_AIRPORTS,
    WORLD_GRID_RES,
    WORLD_SIZE,
    WORLD_TERRAIN_SCALE,
    MOUNTAIN_HEIGHT,
    latlon_to_xz,
)
from math3d import mat4_rot_x, mat4_rot_y, mat4_rot_z, mat4_scale, mat4_translate, plane_model, wrap_angle
from missions import (
    evaluate_world_grid,
    evaluate_world_point,
    get_nearest_airports,
    is_in_runway_exclusion_zone,
    is_ocean_xz,
    is_runway_or_spawn_xz,
    is_water_or_nile,
    nile_river_clearance_m,
)


CAR_PALETTE = [
    (0.85, 0.18, 0.16),
    (0.16, 0.46, 0.82),
    (0.88, 0.88, 0.90),
    (0.92, 0.70, 0.14),
    (0.20, 0.60, 0.34),
    (0.24, 0.26, 0.30),
]

URBAN_FILL_PALETTE = [
    (0.62, 0.58, 0.52),
    (0.50, 0.52, 0.55),
    (0.70, 0.61, 0.48),
    (0.42, 0.44, 0.48),
    (0.58, 0.53, 0.46),
]

TREE_PALETTE = [
    (0.12, 0.28, 0.10),
    (0.16, 0.34, 0.13),
    (0.10, 0.24, 0.09),
]

BILLBOARD_COLORS = [
    (0.92, 0.34, 0.16),
    (0.16, 0.62, 0.88),
    (0.95, 0.78, 0.20),
    (0.24, 0.74, 0.46),
]

INSTANCED_VERTEX_SHADER = """
#version 330

in vec3 in_position;
in vec3 in_normal;

in vec4 i_col0;
in vec4 i_col1;
in vec4 i_col2;
in vec4 i_col3;
in vec3 i_color;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_vp;

out vec3 v_normal;
out vec3 v_world_pos;
out vec4 v_light_pos;
out vec3 v_inst_color;
out float v_local_y;

void main() {
    mat4 inst_model = mat4(i_col0, i_col1, i_col2, i_col3);
    vec4 wp = inst_model * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(inst_model) * in_normal);
    v_light_pos = u_light_vp * wp;
    v_inst_color = i_color;
    v_local_y = in_position.y;
    gl_Position = u_proj * u_view * wp;
}
"""

# Dedicated GPU-grounded Forest Vertex Shader: samples the EXACT same u_world_map + fbm3 terrain
# height & exact barycentric terrain-grid triangle elevation as VERTEX_SHADER so ZERO trees ever
# float on hills, ridges, or steep mountain slopes!
FOREST_VERTEX_SHADER = """
#version 330

const int MAX_AIRPORTS = 36;

in vec3 in_position;
in vec3 in_normal;

in vec4 i_col0;
in vec4 i_col1;
in vec4 i_col2;
in vec4 i_col3;
in vec3 i_color;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_vp;
uniform int u_num_airports;
uniform vec2 u_airport_xz[MAX_AIRPORTS];
uniform vec2 u_city_xz[MAX_AIRPORTS];
uniform float u_airport_rwy_len[MAX_AIRPORTS];
uniform float u_terrain_scale;
uniform float u_mountain_height;
uniform float u_cell_size;
uniform sampler2D u_world_map;

out vec3 v_normal;
out vec3 v_world_pos;
out vec4 v_light_pos;
out vec3 v_inst_color;
out float v_local_y;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm3(vec2 p) {
    float val = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; i++) {
        val += amp * noise2(p);
        p = rot * p * 2.05 + vec2(11.3, 7.9);
        amp *= 0.5;
    }
    return val;
}

vec2 xz_to_earth_uv(vec2 xz) {
    float lon = 31.4 + xz.x / 780.0;
    float lat = 30.1 - xz.y / 840.0;
    float u = fract((lon + 180.0) / 360.0);
    float v = clamp((90.0 - lat) / 180.0, 0.001, 0.999);
    return vec2(u, v);
}

float flat_box_mask(vec2 xz, vec2 center, vec2 half_ext, float blend) {
    vec2 d = max(abs(xz - center) - half_ext, vec2(0.0));
    return 1.0 - smoothstep(0.0, blend, length(d));
}

void compute_all_hub_masks(vec2 xz, out float air_flat, out float city_flat, out float hub_land) {
    air_flat = 0.0;
    city_flat = 0.0;
    hub_land = 0.0;
    for (int i = 0; i < MAX_AIRPORTS; i++) {
        if (i >= u_num_airports) break;
        vec2 ap = u_airport_xz[i];
        vec2 da = abs(xz - ap);
        if (da.x < 1700.0 && da.y < 2100.0) {
            float rhl = u_airport_rwy_len[i];
            air_flat = max(air_flat, flat_box_mask(xz, ap, vec2(360.0, rhl + 220.0), 210.0));
            hub_land = max(hub_land, 1.0 - smoothstep(780.0, 1280.0, length(da)));
        }
        vec2 cp = u_city_xz[i];
        vec2 dc = abs(xz - cp);
        if (dc.x < 1800.0 && dc.y < 1800.0) {
            city_flat = max(city_flat, flat_box_mask(xz, cp, vec2(820.0, 820.0), 240.0));
            hub_land = max(hub_land, 1.0 - smoothstep(860.0, 1380.0, length(dc)));
        }
    }
    air_flat = clamp(air_flat, 0.0, 1.0);
    city_flat = clamp(city_flat, 0.0, 1.0);
    hub_land = clamp(hub_land, 0.0, 1.0);
}

float eval_gpu_terrain_y(vec2 xz, out float w_mask_out, out float hub_out) {
    float air_flat = 0.0;
    float city_flat = 0.0;
    float hub_land = 0.0;
    compute_all_hub_masks(xz, air_flat, city_flat, hub_land);
    float keep_flat = clamp(max(air_flat, city_flat), 0.0, 1.0);
    hub_out = keep_flat;

    vec4 atlas = texture(u_world_map, xz_to_earth_uv(xz));
    float land_raw = atlas.r;
    float range_env = atlas.g;

    float sea_out = (1.0 - smoothstep(0.32, 0.56, land_raw)) * (1.0 - hub_land);
    float land_h = 0.0;
    if (keep_flat <= 0.999) {
        vec2 uv = xz * u_terrain_scale;
        float rolling = (fbm3(uv * 1.15 + vec2(1.7, -2.9)) - 0.42) * 18.0;

        vec2 warp = vec2(fbm3(uv * 1.5 + vec2(3.1, 7.4)), fbm3(uv * 1.5 + vec2(8.2, 1.9)));
        vec2 m_uv = uv * 2.0 + (warp - 0.5) * 0.72;
        float massif = fbm3(m_uv * 0.85);
        float r1 = 1.0 - abs(noise2(m_uv * 2.3) * 2.0 - 1.0);
        float r2 = 1.0 - abs(noise2(m_uv * 4.8 + vec2(4.2, 1.6)) * 2.0 - 1.0);
        float ridge = pow(clamp(r1 * 0.65 + r2 * 0.35, 0.0, 1.0), 1.6);

        float mtn_h = range_env * smoothstep(0.14, 0.72, massif) * (0.38 + 0.62 * ridge) * u_mountain_height;
        mtn_h *= (1.0 - sea_out);
        land_h = mix(max(rolling, 1.2) + mtn_h, -44.0, sea_out) * (1.0 - keep_flat);
    }

    float sea_level = -12.0;
    float submerged = max(0.0, sea_level - land_h);
    w_mask_out = smoothstep(0.0, 5.0, submerged) * (1.0 - keep_flat);
    float final_y = max(land_h, sea_level);
    final_y = mix(final_y, -0.14, city_flat * (1.0 - air_flat));
    final_y *= (1.0 - air_flat);
    return final_y;
}

void main() {
    mat4 inst_model = mat4(i_col0, i_col1, i_col2, i_col3);
    vec2 txz = i_col3.xz;

    // Exact barycentric height of the rendered terrain_grid_vao triangle directly beneath (txz)!
    float cs = max(u_cell_size, 1.0);
    vec2 g0 = floor(txz / cs) * cs;
    vec2 f = clamp((txz - g0) / cs, 0.0, 1.0);

    float w00, w10, w01, w11, w_c;
    float hb00, hb10, hb01, hb11, hb_c;
    float h00 = eval_gpu_terrain_y(g0, w00, hb00);
    float h10 = eval_gpu_terrain_y(g0 + vec2(cs, 0.0), w10, hb10);
    float h01 = eval_gpu_terrain_y(g0 + vec2(0.0, cs), w01, hb01);
    float h11 = eval_gpu_terrain_y(g0 + vec2(cs, cs), w11, hb11);
    float h_exact = eval_gpu_terrain_y(txz, w_c, hb_c);

    // Matches terrain_grid_vao diagonal (x0,z0) -> (x1,z1)
    float y_tri = (f.y >= f.x)
        ? (h00 + (h01 - h00) * f.y + (h11 - h01) * f.x)
        : (h00 + (h10 - h00) * f.x + (h11 - h10) * f.y);

    // Exclude water & airport/city pads cleanly on GPU as well!
    float max_w = max(w_c, max(max(w00, w10), max(w01, w11)));
    if (max_w > 0.25 || hb_c > 0.08 || y_tri < -0.5) {
        v_normal = vec3(0.0, 1.0, 0.0);
        v_world_pos = vec3(0.0);
        v_light_pos = vec4(0.0);
        v_inst_color = i_color;
        v_local_y = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    // Sink trunk base -0.85m into the exact rendered terrain triangle so ZERO trees float on slopes!
    float ground_y = min(y_tri, h_exact) - 0.85;
    mat4 grounded_model = inst_model;
    grounded_model[3].y = ground_y;

    vec4 wp = grounded_model * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(grounded_model) * in_normal);
    v_light_pos = u_light_vp * wp;
    v_inst_color = i_color;
    v_local_y = in_position.y;
    gl_Position = u_proj * u_view * wp;
}
"""

INSTANCED_FRAGMENT_SHADER = """
#version 330

in vec3 v_normal;
in vec3 v_world_pos;
in vec4 v_light_pos;
in vec3 v_inst_color;
in float v_local_y;

uniform vec3 u_light_dir;
uniform vec3 u_cam_pos;
uniform float u_glass_boost;
uniform float u_tree_mode;
uniform float u_night_factor;
uniform float u_twilight_factor;
uniform float u_weather_haze;
uniform float u_exposure;
uniform sampler2DShadow u_shadow_map;

out vec4 fragColor;

vec3 aces_tone_map(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
}

vec3 shade_sky_horizon(vec3 dir) {
    vec3 d = normalize(dir);
    float h = clamp(d.y, 0.0, 1.0);
    float day_w = clamp(1.0 - u_night_factor * 0.92 - u_twilight_factor * 0.45, 0.0, 1.0);
    float sunset_w = clamp(u_twilight_factor, 0.0, 1.0);
    float night_w = clamp(u_night_factor, 0.0, 1.0);

    vec3 day_sky = mix(vec3(0.62, 0.74, 0.86), vec3(0.04, 0.16, 0.48), smoothstep(0.0, 0.86, h));
    day_sky = mix(day_sky, vec3(0.55, 0.59, 0.65), u_weather_haze * 0.65);
    vec3 sunset_sky = mix(vec3(0.96, 0.44, 0.20), vec3(0.07, 0.11, 0.30), smoothstep(0.0, 0.85, h));
    vec3 night_sky = mix(vec3(0.03, 0.06, 0.13), vec3(0.004, 0.009, 0.028), smoothstep(0.0, 0.88, h));

    float w_sum = max(day_w + sunset_w + night_w, 1e-4);
    return (day_sky * day_w + sunset_sky * sunset_w + night_sky * night_w) / w_sum;
}

float compute_shadow(vec4 light_pos, vec3 N, vec3 L) {
    vec3 proj = light_pos.xyz / max(light_pos.w, 1e-5);
    proj = proj * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) {
        return 1.0;
    }
    float edge = max(abs(proj.x - 0.5), abs(proj.y - 0.5));
    float edge_fade = smoothstep(0.42, 0.50, edge);
    float bias = max(0.0022 * (1.0 - max(dot(N, L), 0.0)), 0.00055);
    float sh = texture(u_shadow_map, vec3(proj.xy, proj.z - bias));
    return mix(sh, 1.0, edge_fade);
}

void main() {
    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 L = normalize(u_light_dir);
    vec3 fill_L = normalize(vec3(-0.65, 0.32, -0.55));
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 H = normalize(L + V);

    vec3 base_col = v_inst_color;
    vec3 night_emissive = vec3(0.0);

    if (u_tree_mode > 0.5) {
        // Trunk is lower 28% of local tree height; crown gets organic height AO
        float is_crown = smoothstep(0.22, 0.32, v_local_y);
        vec3 bark_col = vec3(0.24, 0.16, 0.10);
        float crown_ao = mix(0.68, 1.12, clamp((v_local_y - 0.25) / 0.75, 0.0, 1.0));
        base_col = mix(bark_col, v_inst_color * crown_ao, is_crown);
    } else if (u_glass_boost > 0.01) {
        vec3 solid_col = clamp(base_col, 0.16, 0.74);
        float win_row = step(0.44, fract(v_world_pos.y * 0.24));
        float win_col = step(0.40, fract((v_world_pos.x + v_world_pos.z) * 0.22));
        float win_hash = hash21(floor(vec2((v_world_pos.x + v_world_pos.z) * 0.22, v_world_pos.y * 0.24)));
        float is_win = win_row * win_col * (1.0 - smoothstep(0.25, 0.85, abs(N.y)));
        float lit_chance = mix(0.18, 0.62, u_night_factor);
        float is_lit = step(1.0 - lit_chance, win_hash);
        vec3 win_col_rgb = mix(vec3(0.06, 0.14, 0.24), vec3(1.0, 0.78, 0.32), is_lit);
        base_col = mix(solid_col, win_col_rgb, is_win * clamp(u_glass_boost + u_night_factor * 0.50, 0.0, 0.90));
        night_emissive += is_win * is_lit * vec3(1.0, 0.74, 0.28) * (u_night_factor * 1.15 + u_twilight_factor * 0.30) * 0.75;
    }

    float ground_ao = (u_tree_mode > 0.5) ? 1.0 : mix(0.65, 1.0, smoothstep(0.0, 8.0, max(v_world_pos.y, 0.0)));
    base_col *= ground_ao;

    float shadow = (u_tree_mode > 0.5) ? 1.0 : compute_shadow(v_light_pos, N, L);
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky_amb = mix(vec3(0.22, 0.33, 0.48), vec3(0.03, 0.05, 0.11), u_night_factor);
    vec3 gnd_amb = mix(vec3(0.09, 0.11, 0.13), vec3(0.012, 0.018, 0.032), u_night_factor);
    vec3 ambient = mix(gnd_amb, sky_amb, hemi);

    float sun_power = clamp(smoothstep(-0.08, 0.22, L.y), 0.0, 1.0) * (1.0 - u_night_factor * 0.88);
    float diff = max(dot(N, L), 0.0) * shadow * sun_power;
    float fill_diff = max(dot(N, fill_L), 0.0) * 0.16 * (1.0 - u_night_factor * 0.75);
    float spec = (u_tree_mode > 0.5) ? 0.0 : pow(max(dot(N, H), 0.0), 48.0) * 0.12 * shadow * sun_power;

    vec3 sun_tint = mix(vec3(1.04, 0.98, 0.90), vec3(1.18, 0.56, 0.24), u_twilight_factor);
    vec3 col = base_col * (ambient * 0.62 + sun_tint * diff * 0.88 + vec3(fill_diff * 0.45))
             + sun_tint * spec
             + night_emissive;

    vec3 to_frag = v_world_pos - u_cam_pos;
    float dist = length(to_frag);
    float fog_start = mix(5200.0, 2200.0, u_weather_haze);
    float fog_end = mix(13500.0, 8600.0, u_weather_haze);
    float fog_factor = smoothstep(fog_start, fog_end, dist);
    vec3 horizon_dir = normalize(vec3(to_frag.x, 0.03, to_frag.z));
    vec3 horizon_col = shade_sky_horizon(horizon_dir);
    col = mix(col, horizon_col, fog_factor);

    col = pow(aces_tone_map(col * u_exposure), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
"""

EMISSIVE_INSTANCED_VERTEX_SHADER = """
#version 330

in vec3 in_position;
in vec3 in_normal;

in vec4 i_col0;
in vec4 i_col1;
in vec4 i_col2;
in vec4 i_col3;
in vec3 i_color;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_color;
out vec3 v_world_pos;
out vec2 v_local_xz;

void main() {
    mat4 inst_model = mat4(i_col0, i_col1, i_col2, i_col3);
    vec4 wp = inst_model * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    v_color = i_color;
    v_local_xz = in_position.xz;
    gl_Position = u_proj * u_view * wp;
}
"""

EMISSIVE_INSTANCED_FRAGMENT_SHADER = """
#version 330

in vec3 v_color;
in vec3 v_world_pos;
in vec2 v_local_xz;

uniform vec3 u_cam_pos;
uniform float u_glow_strength;
uniform float u_exposure;
uniform float u_alpha;

out vec4 fragColor;

vec3 aces_tone_map(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    float dist = length(v_world_pos - u_cam_pos);
    float fade = 1.0 - smoothstep(5500.0, 11000.0, dist);
    if (fade < 0.02) discard;
    vec3 col = v_color * u_glow_strength * fade;
    col = pow(aces_tone_map(col * u_exposure), vec3(1.0 / 2.2));
    float alpha = 1.0;
    if (u_alpha < 0.99) {
        float z_t = clamp((-v_local_xz.y - 0.45) / 2.20, 0.0, 1.0);
        float half_w = mix(0.34, 1.05, z_t);
        float edge_x = abs(v_local_xz.x) / max(half_w, 0.01);
        float v_arm = smoothstep(0.32, 0.78, edge_x) * (1.0 - smoothstep(0.84, 1.0, edge_x));
        float prop_wash = exp(-edge_x * edge_x * 4.8) * (1.0 - z_t * 0.78);
        float ripple = 0.80 + 0.20 * sin(v_world_pos.x * 0.18 + v_world_pos.z * 0.18);
        float tail_fade = pow(1.0 - z_t, 1.35);
        alpha = clamp((v_arm * 0.82 + prop_wash * 0.92) * tail_fade * ripple * u_alpha * fade, 0.0, 0.85);
        if (alpha < 0.015) discard;
    }
    fragColor = vec4(col, alpha);
}
"""


def _is_forbidden_xz(x: float, z: float, pad: float = 0.0) -> bool:
    """Prevents city fill, buildings, trees, cars, billboards & bridges from spawning on ANY runway, approach, water, coast, or Nile."""
    if is_water_or_nile(x, z, water_thresh=0.18, nile_pad=165.0, pad_r=max(32.0, pad)):
        return True
    if is_in_runway_exclusion_zone(x, z, half_w=pad, half_d=pad):
        return True
    if abs(x - 0.0) < (460.0 + pad) and (-950.0 - pad) < z < (950.0 + pad):
        return True
    return False


def _road_line_positions(center: float, half_extent: float, cell: float):
    start_k = math.floor((-half_extent) / cell) - 1
    end_k = math.ceil((half_extent) / cell) + 1
    lines = []
    for k in range(start_k, end_k + 1):
        val = center + k * cell
        if abs(val - center) <= half_extent - CITY_ROAD_HALF_W:
            lines.append(float(val))
    return lines


def is_on_city_road(x: float, z: float, margin: float = 0.0) -> bool:
    if _is_forbidden_xz(x, z, pad=margin):
        return False
    if abs(x - CITY_ROAD_CENTER_X) > CITY_ROAD_HALF_EXTENT:
        return False
    if abs(z - CITY_ROAD_CENTER_Z) > CITY_ROAD_HALF_EXTENT:
        return False

    rel_x = x - CITY_ROAD_CENTER_X
    rel_z = z - CITY_ROAD_CENTER_Z
    gx = abs(((rel_x + CITY_BLOCK_CELL * 0.5) % CITY_BLOCK_CELL) - CITY_BLOCK_CELL * 0.5)
    gz = abs(((rel_z + CITY_BLOCK_CELL * 0.5) % CITY_BLOCK_CELL) - CITY_BLOCK_CELL * 0.5)
    hw = CITY_ROAD_HALF_W + margin
    return (gx <= hw) or (gz <= hw)


def create_city_cars(count: int = CITY_CAR_COUNT, seed: int = 101):
    rng = np.random.default_rng(seed)
    x_roads = _road_line_positions(CITY_ROAD_CENTER_X, CITY_ROAD_HALF_EXTENT, CITY_BLOCK_CELL)
    z_roads = _road_line_positions(CITY_ROAD_CENTER_Z, CITY_ROAD_HALF_EXTENT, CITY_BLOCK_CELL)

    if not x_roads or not z_roads:
        return []

    min_x = CITY_ROAD_CENTER_X - CITY_ROAD_HALF_EXTENT + CITY_ROAD_HALF_W
    max_x = CITY_ROAD_CENTER_X + CITY_ROAD_HALF_EXTENT - CITY_ROAD_HALF_W
    min_z = CITY_ROAD_CENTER_Z - CITY_ROAD_HALF_EXTENT + CITY_ROAD_HALF_W
    max_z = CITY_ROAD_CENTER_Z + CITY_ROAD_HALF_EXTENT - CITY_ROAD_HALF_W

    cars = []
    for i in range(count):
        axis = int(i % 2)
        direction = 1.0 if (i // 2) % 2 == 0 else -1.0
        lane_offset = direction * 4.6
        speed = float(rng.uniform(22.0, 38.0))
        color = CAR_PALETTE[i % len(CAR_PALETTE)]

        if axis == 0:
            road_x = float(rng.choice(x_roads))
            x = road_x + lane_offset
            z = float(rng.uniform(min_z, max_z))
            yaw = 0.0 if direction > 0.0 else math.pi
        else:
            road_z = float(rng.choice(z_roads))
            x = float(rng.uniform(min_x, max_x))
            z = road_z + lane_offset
            yaw = math.pi * 0.5 if direction > 0.0 else -math.pi * 0.5

        if _is_forbidden_xz(x, z, pad=20.0):
            continue

        cars.append({
            "axis": axis,
            "dir": direction,
            "speed": speed,
            "x": x,
            "z": z,
            "yaw": yaw,
            "color": color,
        })
    return cars


def update_city_cars(cars, dt: float):
    min_x = CITY_ROAD_CENTER_X - CITY_ROAD_HALF_EXTENT + CITY_ROAD_HALF_W
    max_x = CITY_ROAD_CENTER_X + CITY_ROAD_HALF_EXTENT - CITY_ROAD_HALF_W
    min_z = CITY_ROAD_CENTER_Z - CITY_ROAD_HALF_EXTENT + CITY_ROAD_HALF_W
    max_z = CITY_ROAD_CENTER_Z + CITY_ROAD_HALF_EXTENT - CITY_ROAD_HALF_W

    for car in cars:
        step = car["dir"] * car["speed"] * dt
        if car["axis"] == 0:
            car["z"] += step
            if car["z"] > max_z:
                car["z"] = min_z
            elif car["z"] < min_z:
                car["z"] = max_z
        else:
            car["x"] += step
            if car["x"] > max_x:
                car["x"] = min_x
            elif car["x"] < min_x:
                car["x"] = max_x


def create_city_urban_fill(seed: int = 404):
    rng = np.random.default_rng(seed)
    start_k = math.floor((-CITY_ROAD_HALF_EXTENT) / CITY_BLOCK_CELL)
    end_k = math.ceil((CITY_ROAD_HALF_EXTENT) / CITY_BLOCK_CELL) - 1

    buildings = []
    trees = []
    usable_half = (CITY_BLOCK_CELL * 0.5) - (CITY_ROAD_HALF_W + 14.0)
    if usable_half < 16.0:
        return buildings, trees

    idx = 0
    for kx in range(start_k, end_k + 1):
        bx = CITY_ROAD_CENTER_X + (kx + 0.5) * CITY_BLOCK_CELL
        for kz in range(start_k, end_k + 1):
            bz = CITY_ROAD_CENTER_Z + (kz + 0.5) * CITY_BLOCK_CELL

            if _is_forbidden_xz(bx, bz, pad=80.0):
                continue

            roll_type = float(rng.random())
            if roll_type < 0.22:
                for _ in range(4):
                    tx = bx + float(rng.uniform(-usable_half, usable_half))
                    tz = bz + float(rng.uniform(-usable_half, usable_half))
                    if _is_forbidden_xz(tx, tz, pad=40.0) or is_on_city_road(tx, tz, margin=5.0):
                        continue
                    trees.append({
                        "x": tx,
                        "z": tz,
                        "w": float(rng.uniform(10.0, 17.0)),
                        "h": float(rng.uniform(6.0, 13.0)),
                        "d": float(rng.uniform(10.0, 17.0)),
                        "color": TREE_PALETTE[idx % len(TREE_PALETTE)],
                    })
                    idx += 1
            else:
                count_b = 2 if roll_type < 0.72 else 1
                for _ in range(count_b):
                    ox = float(rng.uniform(-usable_half * 0.60, usable_half * 0.60))
                    oz = float(rng.uniform(-usable_half * 0.60, usable_half * 0.60))
                    sx = bx + ox
                    sz = bz + oz
                    w = float(rng.uniform(32.0, 62.0))
                    d = float(rng.uniform(32.0, 62.0))
                    h = float(rng.uniform(16.0, 64.0))
                    if (
                        _is_forbidden_xz(sx, sz, pad=max(w, d) * 0.5 + 16.0)
                        or is_on_city_road(sx, sz, margin=max(w, d) * 0.25 + 6.0)
                    ):
                        continue
                    yaw = float(rng.choice([0.0, math.pi * 0.5]))
                    col = URBAN_FILL_PALETTE[idx % len(URBAN_FILL_PALETTE)]

                    buildings.append({
                        "x": sx,
                        "z": sz,
                        "w": w,
                        "h": h,
                        "d": d,
                        "yaw": yaw,
                        "color": col,
                    })
                    idx += 1

    return buildings, trees


def create_city_billboards(seed: int = 303):
    rng = np.random.default_rng(seed)
    x_roads = _road_line_positions(CITY_ROAD_CENTER_X, CITY_ROAD_HALF_EXTENT, CITY_BLOCK_CELL)
    z_roads = _road_line_positions(CITY_ROAD_CENTER_Z, CITY_ROAD_HALF_EXTENT, CITY_BLOCK_CELL)

    billboards = []
    if not x_roads or not z_roads:
        return billboards

    edge_offset = CITY_ROAD_HALF_W + 6.0
    idx = 0
    for rx in x_roads[::5]:
        for rz in z_roads[::5]:
            for side in (-1.0, 1.0):
                bx = rx + side * edge_offset
                bz = rz + float(rng.uniform(-45.0, 45.0))
                if _is_forbidden_xz(bx, bz, pad=50.0) or is_on_city_road(bx, bz, margin=1.5):
                    continue
                if abs(bx - CITY_ROAD_CENTER_X) > CITY_ROAD_HALF_EXTENT - 40.0:
                    continue
                if abs(bz - CITY_ROAD_CENTER_Z) > CITY_ROAD_HALF_EXTENT - 40.0:
                    continue

                pole_h = float(rng.uniform(16.0, 24.0))
                board_w = float(rng.uniform(18.0, 28.0))
                board_h = float(rng.uniform(7.0, 10.0))
                yaw = math.pi * 0.5 if side < 0.0 else -math.pi * 0.5
                panel_col = BILLBOARD_COLORS[idx % len(BILLBOARD_COLORS)]
                trim_col = BILLBOARD_COLORS[(idx + 1) % len(BILLBOARD_COLORS)]

                billboards.append({
                    "x": bx,
                    "z": bz,
                    "pole_h": pole_h,
                    "board_w": board_w,
                    "board_h": board_h,
                    "yaw": yaw,
                    "panel_col": panel_col,
                    "trim_col": trim_col,
                })
                idx += 1

    return billboards


def create_city_bridges():
    bridges = []
    for offset_z in (-800.0, 0.0, 800.0):
        cz = float(CITY_ROAD_CENTER_Z + offset_z)
        if _is_forbidden_xz(CITY_ROAD_CENTER_X, cz, pad=60.0):
            continue
        bridges.append({
            "cx": CITY_ROAD_CENTER_X + 200.0,
            "cy": 7.5,
            "cz": cz,
            "length": 1000.0,
            "width": 24.0,
            "yaw": math.pi * 0.5,
        })
    return bridges


def _unit_box_vertices() -> np.ndarray:
    faces = [
        ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
        ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, -0.5, 0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
        ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
        ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ]
    rows = []
    for (nx, ny, nz), verts in faces:
        for px, py, pz in verts:
            rows.append((px, py, pz, nx, ny, nz))
    return np.array(rows, dtype=np.float32)


def _conifer_tree_vertices() -> np.ndarray:
    """
    Low-poly 3D layered conifer/pine tree mesh normalized to height [0.0, 1.0].
    Trunk sits in [0.0, 0.28], three tapered 5-sided foliage cones sit in [0.24, 1.0].
    """
    rows = []

    def add_tri(p0, p1, p2):
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        v2 = np.array(p2, dtype=np.float32)
        n = np.cross(v1 - v0, v2 - v0)
        ln = float(np.linalg.norm(n))
        n = n / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        for p in (v0, v1, v2):
            rows.append((float(p[0]), float(p[1]), float(p[2]), float(n[0]), float(n[1]), float(n[2])))

    # Trunk (4-sided tapered prism)
    sides_t = 4
    r_bot, r_top = 0.085, 0.055
    for i in range(sides_t):
        a0 = 2.0 * math.pi * (i / sides_t)
        a1 = 2.0 * math.pi * ((i + 1) / sides_t)
        b0 = (r_bot * math.cos(a0), 0.0, r_bot * math.sin(a0))
        b1 = (r_bot * math.cos(a1), 0.0, r_bot * math.sin(a1))
        t0 = (r_top * math.cos(a0), 0.30, r_top * math.sin(a0))
        t1 = (r_top * math.cos(a1), 0.30, r_top * math.sin(a1))
        add_tri(b0, b1, t1)
        add_tri(b0, t1, t0)

    # 3 layered pine foliage tiers
    tiers = [
        (0.24, 0.62, 0.44),
        (0.46, 0.82, 0.34),
        (0.68, 1.00, 0.23),
    ]
    sides_c = 5
    for y_base, y_tip, rad in tiers:
        tip = (0.0, y_tip, 0.0)
        for i in range(sides_c):
            a0 = 2.0 * math.pi * (i / sides_c)
            a1 = 2.0 * math.pi * ((i + 1) / sides_c)
            p0 = (rad * math.cos(a0), y_base, rad * math.sin(a0))
            p1 = (rad * math.cos(a1), y_base, rad * math.sin(a1))
            add_tri(p0, p1, tip)

    return np.array(rows, dtype=np.float32)


def _palm_tree_vertices() -> np.ndarray:
    """
    Low-poly 3D palm / tropical canopy tree mesh normalized to height [0.0, 1.0].
    Slender trunk in [0.0, 0.72] + 6 splayed arched fronds in [0.68, 1.0].
    """
    rows = []

    def add_tri(p0, p1, p2):
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        v2 = np.array(p2, dtype=np.float32)
        n = np.cross(v1 - v0, v2 - v0)
        ln = float(np.linalg.norm(n))
        n = n / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        for p in (v0, v1, v2):
            rows.append((float(p[0]), float(p[1]), float(p[2]), float(n[0]), float(n[1]), float(n[2])))

    # Slender trunk (slightly leaning)
    for i in range(4):
        a0 = 2.0 * math.pi * (i / 4)
        a1 = 2.0 * math.pi * ((i + 1) / 4)
        b0 = (0.075 * math.cos(a0), 0.0, 0.075 * math.sin(a0))
        b1 = (0.075 * math.cos(a1), 0.0, 0.075 * math.sin(a1))
        t0 = (0.05 + 0.045 * math.cos(a0), 0.72, 0.045 * math.sin(a0))
        t1 = (0.05 + 0.045 * math.cos(a1), 0.72, 0.045 * math.sin(a1))
        add_tri(b0, b1, t1)
        add_tri(b0, t1, t0)

    # 6 lush splayed palm fronds
    top_c = (0.05, 0.76, 0.0)
    for i in range(6):
        ang = 2.0 * math.pi * (i / 6.0)
        ca, sa = math.cos(ang), math.sin(ang)
        px, pz = -sa, ca
        mid = (0.05 + 0.28 * ca, 0.94, 0.28 * sa)
        tip = (0.05 + 0.56 * ca, 0.66, 0.56 * sa)
        side_l = (mid[0] + px * 0.13, mid[1], mid[2] + pz * 0.13)
        side_r = (mid[0] - px * 0.13, mid[1], mid[2] - pz * 0.13)
        add_tri(top_c, side_l, tip)
        add_tri(top_c, tip, side_r)

    return np.array(rows, dtype=np.float32)


class StreamingForestRenderer:
    """
    Fast GPU-instanced 3D Forest & Palm Tree streamer (radius 220m - 4400m around aircraft).
    Spawns layered conifers in Europe/Russia/North America and palms/tropical canopies in
    Egypt Nile/Levant/Amazon/SE Asia — automatically excluding oceans, runways, aprons, and cities.
    """

    def __init__(self, ctx: moderngl.Context, max_instances: int = 2400):
        self.ctx = ctx
        self.max_instances = max_instances
        self.chunk_step = 320.0
        self.last_chunk: tuple[int, int] | None = None
        self.conifer_count = 0
        self.palm_count = 0

        self.prog = ctx.program(vertex_shader=FOREST_VERTEX_SHADER, fragment_shader=INSTANCED_FRAGMENT_SHADER)
        self._last_ap_xz = (1e9, 1e9)
        self.cell_size = float(WORLD_SIZE) / float(WORLD_GRID_RES)
        self._upload_nearby_airports(0.0, 0.0)
        conifer_vbo = ctx.buffer(_conifer_tree_vertices().tobytes())
        palm_vbo = ctx.buffer(_palm_tree_vertices().tobytes())

        self.conifer_inst_vbo = ctx.buffer(reserve=max_instances * 19 * 4)
        self.palm_inst_vbo = ctx.buffer(reserve=max_instances * 19 * 4)

        self.conifer_vao = ctx.vertex_array(
            self.prog,
            [
                (conifer_vbo, "3f 3f", "in_position", "in_normal"),
                (self.conifer_inst_vbo, "4f 4f 4f 4f 3f /i", "i_col0", "i_col1", "i_col2", "i_col3", "i_color"),
            ],
        )
        self.palm_vao = ctx.vertex_array(
            self.prog,
            [
                (palm_vbo, "3f 3f", "in_position", "in_normal"),
                (self.palm_inst_vbo, "4f 4f 4f 4f 3f /i", "i_col0", "i_col1", "i_col2", "i_col3", "i_color"),
            ],
        )

    def _upload_nearby_airports(self, pos_x: float, pos_z: float):
        nearby = get_nearest_airports(pos_x, pos_z, limit=32)
        n = min(len(nearby), 36)
        ap_arr = np.zeros((36, 2), dtype=np.float32)
        city_arr = np.zeros((36, 2), dtype=np.float32)
        rwy_arr = np.full((36,), 600.0, dtype=np.float32)
        for i in range(n):
            ap = nearby[i]
            ap_arr[i, 0], ap_arr[i, 1] = ap["pos"]
            city_arr[i, 0], city_arr[i, 1] = ap["city_pos"]
            rwy_arr[i] = float(ap.get("rwy_half_len", 600.0))
        self.prog["u_num_airports"].value = n
        self.prog["u_airport_xz"].write(ap_arr.tobytes())
        self.prog["u_city_xz"].write(city_arr.tobytes())
        self.prog["u_airport_rwy_len"].write(rwy_arr.tobytes())
        self._last_ap_xz = (pos_x, pos_z)

    def update(self, pos_x: float, pos_z: float):
        if math.hypot(pos_x - self._last_ap_xz[0], pos_z - self._last_ap_xz[1]) > 450.0:
            self._upload_nearby_airports(pos_x, pos_z)
        cx_idx = int(math.floor(pos_x / self.chunk_step))
        cz_idx = int(math.floor(pos_z / self.chunk_step))
        if self.last_chunk == (cx_idx, cz_idx):
            return
        self.last_chunk = (cx_idx, cz_idx)

        # Sample a deterministic jittered grid in [-4400, +4400] around snapped chunk center
        spacing = 155.0
        half_n = 28  # 57x57 = 3249 candidate points
        gx0 = int(math.floor(pos_x / spacing))
        gz0 = int(math.floor(pos_z / spacing))
        ix = np.arange(gx0 - half_n, gx0 + half_n + 1, dtype=np.int32)
        iz = np.arange(gz0 - half_n, gz0 + half_n + 1, dtype=np.int32)
        gxx, gzz = np.meshgrid(ix, iz)

        # Deterministic per-cell hash jitter so trees stay anchored to world spots as you fly!
        h1 = np.mod(np.sin(gxx * 127.1 + gzz * 311.7) * 43758.5453, 1.0)
        h2 = np.mod(np.sin(gxx * 269.5 + gzz * 183.3) * 43758.5453, 1.0)
        h3 = np.mod(np.sin(gxx * 419.2 + gzz * 371.9) * 43758.5453, 1.0)

        wx = (gxx.astype(np.float32) + 0.15 + h1.astype(np.float32) * 0.70) * spacing
        wz = (gzz.astype(np.float32) + 0.15 + h2.astype(np.float32) * 0.70) * spacing

        dist = np.hypot(wx - pos_x, wz - pos_z)
        ring_mask = (dist >= 200.0) & (dist <= 4450.0)
        if not np.any(ring_mask):
            self.conifer_count = 0
            self.palm_count = 0
            return

        geo = evaluate_world_grid(wx, wz)
        valid = (
            ring_mask
            & (geo["water_mask"] < 0.04)
            & (geo["air_flat"] < 0.04)
            & (geo["city_flat"] < 0.04)
            & (geo["land_height"] >= 0.5)
            & (geo["land_height"] <= 290.0)
            & (geo["aridity"] < 0.62)
            & ((geo["forest"] > 0.16) | ((np.abs(geo["lat"]) > 35.0) & (np.abs(geo["lat"]) < 64.0) & (h3 > 0.45)))
        )

        # Density gate based on forest richness
        density_ok = h3 < np.clip(geo["forest"] * 1.15 + 0.22, 0.0, 0.92)
        valid = valid & density_ok

        ys = np.where(valid)
        if ys[0].size == 0:
            self.conifer_count = 0
            self.palm_count = 0
            return

        vx = wx[ys]
        vz = wz[ys]
        vy = geo["land_height"][ys]
        vlat = geo["lat"][ys]
        vlon = geo["lon"][ys]
        vh1 = h1[ys].astype(np.float32)
        vh2 = h2[ys].astype(np.float32)

        # Keep streaming trees strictly out of the meandering Nile River water channel!
        in_nile_box = (vlat >= -1.6) & (vlat <= 32.0) & (vlon >= 27.0) & (vlon <= 36.0)
        if np.any(in_nile_box):
            keep = np.ones(vx.shape[0], dtype=bool)
            for ti in np.where(in_nile_box)[0]:
                if nile_river_clearance_m(float(vx[ti]), float(vz[ti])) < 38.0:
                    keep[ti] = False
            vx, vz, vy = vx[keep], vz[keep], vy[keep]
            vlat, vlon = vlat[keep], vlon[keep]
            vh1, vh2 = vh1[keep], vh2[keep]
            if vx.size == 0:
                self.conifer_count = 0
                self.palm_count = 0
                return

        is_conifer = np.abs(vlat) >= 34.0
        self.conifer_count = self._pack_instances(
            self.conifer_inst_vbo,
            vx[is_conifer], vy[is_conifer], vz[is_conifer],
            vlat[is_conifer], vlon[is_conifer],
            vh1[is_conifer], vh2[is_conifer],
            conifer=True,
        )
        is_palm = ~is_conifer
        self.palm_count = self._pack_instances(
            self.palm_inst_vbo,
            vx[is_palm], vy[is_palm], vz[is_palm],
            vlat[is_palm], vlon[is_palm],
            vh1[is_palm], vh2[is_palm],
            conifer=False,
        )

    def _pack_instances(self, vbo, vx, vy, vz, vlat, vlon, vh1, vh2, conifer: bool) -> int:
        n = min(int(vx.size), self.max_instances)
        if n == 0:
            return 0
        vx, vy, vz = vx[:n], vy[:n], vz[:n]
        vlat, vlon, vh1, vh2 = vlat[:n], vlon[:n], vh1[:n], vh2[:n]

        heights = (24.0 + vh1 * 24.0) if conifer else (18.0 + vh1 * 18.0)
        radii = heights * (0.58 + vh2 * 0.22)
        ang = vh2 * (2.0 * math.pi)
        ca = np.cos(ang).astype(np.float32)
        sa = np.sin(ang).astype(np.float32)

        data = np.zeros((n, 19), dtype=np.float32)
        # Column-major 4x4 transform: Translate(vx, vy - 1.0, vz) * RotY(ang) * Scale(radii, heights, radii)
        data[:, 0] = ca * radii
        data[:, 2] = -sa * radii
        data[:, 5] = heights
        data[:, 8] = sa * radii
        data[:, 10] = ca * radii
        data[:, 12] = vx
        data[:, 13] = vy - 1.2
        data[:, 14] = vz
        data[:, 15] = 1.0

        if conifer:
            # Frosted snow-pine tint in Russia / Canada / high latitudes
            frost = np.clip((np.abs(vlat) - 52.0) / 10.0, 0.0, 1.0)
            frost = np.where((vlat > 51.0) & (vlon > 24.0), np.maximum(frost, 0.62), frost)
            base_r = 0.08 + vh1 * 0.07
            base_g = 0.22 + vh2 * 0.14
            base_b = 0.09 + vh1 * 0.05
            data[:, 16] = base_r * (1.0 - frost * 0.72) + 0.74 * (frost * 0.72)
            data[:, 17] = base_g * (1.0 - frost * 0.65) + 0.84 * (frost * 0.65)
            data[:, 18] = base_b * (1.0 - frost * 0.75) + 0.90 * (frost * 0.75)
        else:
            data[:, 16] = 0.12 + vh1 * 0.09
            data[:, 17] = 0.34 + vh2 * 0.15
            data[:, 18] = 0.10 + vh1 * 0.06

        vbo.write(data.tobytes())
        return n

    def render(
        self,
        view_mat,
        proj_mat,
        light_vp,
        light_dir,
        cam_pos,
        shadow_tex,
        night_factor: float,
        twilight_factor: float,
        exposure: float,
        weather_haze: float = 0.0,
        world_map_tex=None,
    ):
        if self.conifer_count == 0 and self.palm_count == 0:
            return
        prog = self.prog
        prog["u_view"].write(view_mat.T.tobytes())
        prog["u_proj"].write(proj_mat.T.tobytes())
        prog["u_light_vp"].write(light_vp.T.tobytes())
        prog["u_light_dir"].value = tuple(float(x) for x in light_dir)
        prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        prog["u_glass_boost"].value = 0.0
        prog["u_tree_mode"].value = 1.0
        prog["u_night_factor"].value = float(night_factor)
        prog["u_twilight_factor"].value = float(twilight_factor)
        prog["u_weather_haze"].value = float(weather_haze)
        prog["u_exposure"].value = float(exposure)
        prog["u_terrain_scale"].value = float(WORLD_TERRAIN_SCALE)
        prog["u_mountain_height"].value = float(MOUNTAIN_HEIGHT)
        prog["u_cell_size"].value = float(self.cell_size)
        prog["u_shadow_map"].value = 2
        prog["u_world_map"].value = 3
        shadow_tex.use(location=2)
        if world_map_tex is not None:
            world_map_tex.use(location=3)

        if self.conifer_count > 0:
            self.conifer_vao.render(instances=self.conifer_count)
        if self.palm_count > 0:
            self.palm_vao.render(instances=self.palm_count)


def build_instanced_night_lights_renderer(ctx: moderngl.Context):
    """
    Batches ALL night city skyline window strips & airport boulevard street lamps across
    all global hubs into a SINGLE GPU-instanced VBO (1 draw call total, skipped in daytime!).
    """
    instances = []
    warm_win = (2.45, 1.82, 0.74)
    cool_win = (1.25, 1.92, 2.55)
    lamp_col = (2.75, 2.10, 0.96)

    for idx, ap in enumerate(WORLD_AIRPORTS):
        cx, cz = ap["city_pos"]
        ax, az = ap["pos"]

        # Skip procedural night skyscraper blocks in Paris so paris.obj stays uncluttered
        if ap["id"] != "paris":
            for gx in (-1, 0, 1):
                for gz in (-1, 0, 1):
                    if gx == 0 and gz == 0:
                        continue
                    bx = cx + gx * 260.0
                    bz = cz + gz * 260.0
                    h_seed = abs(math.sin(bx * 0.017 + gz * 2.1 + idx))
                    bh = 38.0 + h_seed * 88.0
                    bw = 38.0 + ((abs(gx * 13 + gz * 7)) % 3) * 14.0
                    bd = 38.0 + ((abs(gx * 5 + gz * 11)) % 3) * 14.0
                    if (
                        is_in_runway_exclusion_zone(bx, bz, half_w=bw * 0.5 + 12.0, half_d=bd * 0.5 + 12.0)
                        or is_water_or_nile(bx, bz, water_thresh=0.25, nile_pad=155.0, pad_r=50.0)
                    ):
                        continue
                    col = warm_win if ((gx + gz + idx) % 3 != 0) else cool_win
                    for f in range(2):
                        wy = 16.0 + f * 30.0
                        m = mat4_translate(bx, wy, bz) @ mat4_scale(bw + 1.0, 3.0, bd + 1.0)
                        instances.append((m, col))

        # Access boulevard lamp line between apron edge and city (strictly clear of ALL runways & water!)
        start_x = ax + 340.0
        end_x = cx + 220.0
        lx = start_x
        post_i = 0
        while lx <= end_x:
            side_z = az + (24.0 if (post_i % 2 == 0) else -24.0)
            if (
                not is_in_runway_exclusion_zone(lx, side_z, half_w=10.0, half_d=10.0, exclude_apron=False)
                and not is_water_or_nile(lx, side_z, water_thresh=0.25, nile_pad=140.0, pad_r=8.0)
            ):
                m = mat4_translate(lx, 7.5, side_z) @ mat4_scale(2.2, 2.2, 2.2)
                instances.append((m, lamp_col))
            lx += 220.0
            post_i += 1

    # Downtown Cairo (West El Balad & Zamalek) warm night street lamps along Nile Corniche & cross streets!
    for rx_l in (-385.0, -295.0, -1435.0, -1325.0, -1215.0, -1105.0, -995.0):
        for rz_l in range(-180, 720, 75):
            if not is_water_or_nile(rx_l, float(rz_l), water_thresh=0.25, nile_pad=122.0, pad_r=10.0):
                m_sl = mat4_translate(rx_l, 6.5, float(rz_l)) @ mat4_scale(2.0, 2.0, 2.0)
                instances.append((m_sl, lamp_col))

    if not instances:
        return None

    data = np.zeros((len(instances), 19), dtype=np.float32)
    for i, (m, col) in enumerate(instances):
        data[i, 0:16] = m.T.reshape(-1)
        data[i, 16:19] = col

    prog = ctx.program(
        vertex_shader=EMISSIVE_INSTANCED_VERTEX_SHADER,
        fragment_shader=EMISSIVE_INSTANCED_FRAGMENT_SHADER,
    )
    box_vbo = ctx.buffer(_unit_box_vertices().tobytes())
    inst_vbo = ctx.buffer(data.tobytes())
    vao = ctx.vertex_array(
        prog,
        [
            (box_vbo, "3f 3x4", "in_position"),
            (inst_vbo, "4f 4f 4f 4f 3f /i", "i_col0", "i_col1", "i_col2", "i_col3", "i_color"),
        ],
    )
    return {"prog": prog, "vao": vao, "count": len(instances)}


def render_instanced_night_lights(
    renderer,
    view_mat,
    proj_mat,
    cam_pos,
    night_factor: float,
    twilight_factor: float,
    exposure: float,
):
    """Skips completely during daytime; 1 single draw call at dusk/night."""
    if renderer is None or renderer["count"] == 0:
        return
    if night_factor <= 0.05 and twilight_factor <= 0.05:
        return
    glow = max(night_factor, twilight_factor * 0.52)
    prog = renderer["prog"]
    prog["u_view"].write(view_mat.T.tobytes())
    prog["u_proj"].write(proj_mat.T.tobytes())
    prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
    prog["u_glow_strength"].value = float(glow)
    prog["u_exposure"].value = float(exposure)
    if "u_alpha" in prog:
        prog["u_alpha"].value = 1.0
    renderer["vao"].render(instances=renderer["count"])


def build_instanced_car_renderer(ctx: moderngl.Context, max_cars: int = 200):
    """Renders all moving Cairo traffic cars in ONE single GPU-instanced draw call."""
    prog = ctx.program(vertex_shader=INSTANCED_VERTEX_SHADER, fragment_shader=INSTANCED_FRAGMENT_SHADER)
    box_vbo = ctx.buffer(_unit_box_vertices().tobytes())
    inst_vbo = ctx.buffer(reserve=max_cars * 19 * 4)
    vao = ctx.vertex_array(
        prog,
        [
            (box_vbo, "3f 3f", "in_position", "in_normal"),
            (inst_vbo, "4f 4f 4f 4f 3f /i", "i_col0", "i_col1", "i_col2", "i_col3", "i_color"),
        ],
    )
    return {"prog": prog, "vao": vao, "vbo": inst_vbo, "max": max_cars}


def render_instanced_cars(
    car_renderer,
    cars,
    view_mat,
    proj_mat,
    light_vp,
    light_dir,
    cam_pos,
    shadow_tex,
    night_factor: float,
    twilight_factor: float,
    exposure: float,
    weather_haze: float = 0.0,
):
    if car_renderer is None or not cars:
        return
    n = min(len(cars), car_renderer["max"])
    data = np.zeros((n, 19), dtype=np.float32)
    valid = 0
    for car in cars[:n]:
        if not is_on_city_road(car["x"], car["z"], margin=0.0):
            continue
        m = (
            mat4_translate(car["x"], 1.05, car["z"])
            @ mat4_rot_y(car["yaw"])
            @ mat4_scale(2.8, 1.85, 5.4)
        )
        data[valid, 0:16] = m.T.reshape(-1)
        data[valid, 16:19] = car["color"]
        valid += 1
    if valid == 0:
        return

    car_renderer["vbo"].write(data[:valid].tobytes())
    prog = car_renderer["prog"]
    prog["u_view"].write(view_mat.T.tobytes())
    prog["u_proj"].write(proj_mat.T.tobytes())
    prog["u_light_vp"].write(light_vp.T.tobytes())
    prog["u_light_dir"].value = tuple(float(x) for x in light_dir)
    prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
    prog["u_glass_boost"].value = 0.0
    prog["u_tree_mode"].value = 0.0
    prog["u_night_factor"].value = float(night_factor)
    prog["u_twilight_factor"].value = float(twilight_factor)
    prog["u_weather_haze"].value = float(weather_haze)
    prog["u_exposure"].value = float(exposure)
    prog["u_shadow_map"].value = 2
    shadow_tex.use(location=2)
    car_renderer["vao"].render(instances=valid)


def build_instanced_fill_renderer(ctx: moderngl.Context, unit_box_vao, buildings, trees):
    all_items = [
        item for item in (buildings + trees)
        if not _is_forbidden_xz(float(item["x"]), float(item["z"]), pad=40.0)
    ]
    if not all_items:
        return None

    data = np.zeros((len(all_items), 19), dtype=np.float32)
    for i, item in enumerate(all_items):
        yaw = item.get("yaw", 0.0)
        m = (
            mat4_translate(item["x"], item["h"] * 0.5, item["z"])
            @ mat4_rot_y(yaw)
            @ mat4_scale(item["w"], item["h"], item["d"])
        )
        data[i, 0:16] = m.T.reshape(-1)
        data[i, 16:19] = item["color"]

    inst_prog = ctx.program(vertex_shader=INSTANCED_VERTEX_SHADER, fragment_shader=INSTANCED_FRAGMENT_SHADER)
    box_vbo = ctx.buffer(_unit_box_vertices().tobytes())
    inst_vbo = ctx.buffer(data.tobytes())

    vao = ctx.vertex_array(
        inst_prog,
        [
            (box_vbo, "3f 3f", "in_position", "in_normal"),
            (inst_vbo, "4f 4f 4f 4f 3f /i", "i_col0", "i_col1", "i_col2", "i_col3", "i_color"),
        ],
    )
    return {
        "prog": inst_prog,
        "vao": vao,
        "count": len(all_items),
    }


def render_instanced_fill(
    fill_renderer,
    view_mat,
    proj_mat,
    light_vp,
    light_dir,
    moon_dir,
    cam_pos,
    shadow_tex,
    glass_boost,
    night_factor,
    twilight_factor,
    exposure,
    weather_haze: float = 0.0,
):
    if fill_renderer is None or fill_renderer["count"] == 0:
        return
    prog = fill_renderer["prog"]
    prog["u_view"].write(view_mat.T.tobytes())
    prog["u_proj"].write(proj_mat.T.tobytes())
    prog["u_light_vp"].write(light_vp.T.tobytes())
    prog["u_light_dir"].value = tuple(float(x) for x in light_dir)
    prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
    prog["u_glass_boost"].value = float(glass_boost)
    prog["u_tree_mode"].value = 0.0
    prog["u_night_factor"].value = float(night_factor)
    prog["u_twilight_factor"].value = float(twilight_factor)
    prog["u_weather_haze"].value = float(weather_haze)
    prog["u_exposure"].value = float(exposure)
    prog["u_shadow_map"].value = 2
    shadow_tex.use(location=2)
    fill_renderer["vao"].render(instances=fill_renderer["count"])


def render_city_bridges(program, shadow_prog, shadow_mode: bool, bridges, unit_box_vao, unit_box_shadow_vao):
    for br in bridges:
        base_m = mat4_translate(br["cx"], br["cy"], br["cz"]) @ mat4_rot_y(br["yaw"])
        deck_m = base_m @ mat4_scale(br["width"], 1.5, br["length"])
        rail_l_m = base_m @ mat4_translate(-br["width"] * 0.46, 1.4, 0.0) @ mat4_scale(0.7, 1.5, br["length"])
        rail_r_m = base_m @ mat4_translate(br["width"] * 0.46, 1.4, 0.0) @ mat4_scale(0.7, 1.5, br["length"])

        pier_offsets = (-420.0, -210.0, 0.0, 210.0, 420.0)
        pier_mats = [
            base_m @ mat4_translate(0.0, -4.0, pz) @ mat4_scale(br["width"] * 0.85, 8.0, 3.6)
            for pz in pier_offsets
        ]

        if shadow_mode:
            for m in (deck_m, rail_l_m, rail_r_m, *pier_mats):
                shadow_prog["u_model"].write(m.T.tobytes())
                unit_box_shadow_vao.render()
        else:
            program["u_color"].value = (0.20, 0.22, 0.26)
            program["u_model"].write(deck_m.T.tobytes())
            unit_box_vao.render()

            program["u_color"].value = (0.72, 0.74, 0.78)
            program["u_model"].write(rail_l_m.T.tobytes())
            unit_box_vao.render()
            program["u_model"].write(rail_r_m.T.tobytes())
            unit_box_vao.render()

            program["u_color"].value = (0.44, 0.46, 0.50)
            for pm in pier_mats:
                program["u_model"].write(pm.T.tobytes())
                unit_box_vao.render()


def render_city_billboards(program, shadow_prog, shadow_mode: bool, billboards, unit_box_vao, unit_box_shadow_vao):
    for bb in billboards:
        ph = bb["pole_h"]
        bw = bb["board_w"]
        bh = bb["board_h"]
        base_m = mat4_translate(bb["x"], 0.0, bb["z"]) @ mat4_rot_y(bb["yaw"])

        pole_l = base_m @ mat4_translate(-bw * 0.35, ph * 0.5, 0.0) @ mat4_scale(0.65, ph, 0.65)
        pole_r = base_m @ mat4_translate(bw * 0.35, ph * 0.5, 0.0) @ mat4_scale(0.65, ph, 0.65)
        frame_m = base_m @ mat4_translate(0.0, ph + bh * 0.5, 0.0) @ mat4_scale(bw + 0.9, bh + 0.9, 0.9)
        panel_m = base_m @ mat4_translate(0.0, ph + bh * 0.5, 0.52) @ mat4_scale(bw, bh, 0.22)
        stripe_m = base_m @ mat4_translate(0.0, ph + bh * 0.22, 0.65) @ mat4_scale(bw * 0.92, bh * 0.24, 0.14)

        if shadow_mode:
            for m in (pole_l, pole_r, frame_m):
                shadow_prog["u_model"].write(m.T.tobytes())
                unit_box_shadow_vao.render()
        else:
            program["u_color"].value = (0.28, 0.30, 0.34)
            for pm in (pole_l, pole_r, frame_m):
                program["u_model"].write(pm.T.tobytes())
                unit_box_vao.render()

            program["u_color"].value = bb["panel_col"]
            program["u_model"].write(panel_m.T.tobytes())
            unit_box_vao.render()

            program["u_color"].value = bb["trim_col"]
            program["u_model"].write(stripe_m.T.tobytes())
            unit_box_vao.render()


# ---------------------------------------------------------------------------
# GPU-Instanced 3D Ocean & Coastal Ships (Cargo Vessels, Tankers, Ferries)
# ---------------------------------------------------------------------------

def _ship_hull_vertices() -> np.ndarray:
    """
    Builds a crisp 3D pointed-bow ship hull centered at x=0, y=[0..1], z=[-0.5..+0.5]
    with +Z pointing toward the tapered bow and -Z toward the flat transom stern.
    """
    # Bottom keel ring (narrower) & top gunwale deck ring (wider)
    b_fl = (-0.36, 0.0,  0.22); b_fr = ( 0.36, 0.0,  0.22); b_bow = (0.0, 0.08, 0.50)
    b_bl = (-0.36, 0.0, -0.50); b_br = ( 0.36, 0.0, -0.50)
    t_fl = (-0.50, 1.0,  0.25); t_fr = ( 0.50, 1.0,  0.25); t_bow = (0.0, 1.15, 0.54)
    t_bl = (-0.48, 1.0, -0.50); t_br = ( 0.48, 1.0, -0.50)

    tris = []

    def add_tri(p0, p1, p2):
        v0 = np.array(p0, dtype=np.float32)
        v1 = np.array(p1, dtype=np.float32)
        v2 = np.array(p2, dtype=np.float32)
        n = np.cross(v1 - v0, v2 - v0)
        nl = float(np.linalg.norm(n))
        n = (n / nl) if nl > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        for v in (v0, v1, v2):
            tris.extend([v[0], v[1], v[2], n[0], n[1], n[2]])

    def add_quad(a, b, c, d):
        add_tri(a, b, c)
        add_tri(a, c, d)

    # Main deck (top)
    add_quad(t_bl, t_fl, t_fr, t_br)
    add_tri(t_fl, t_bow, t_fr)
    # Port & starboard hull sides + bow cheeks + stern transom
    add_quad(b_bl, t_bl, t_fl, b_fl)
    add_quad(b_fl, t_fl, t_bow, b_bow)
    add_quad(b_fr, t_fr, t_br, b_br)
    add_quad(b_bow, t_bow, t_fr, b_fr)
    add_quad(b_br, t_br, t_bl, b_bl)
    return np.array(tris, dtype=np.float32)


def _ship_wake_vertices() -> np.ndarray:
    """Flat V-shaped ocean wake ribbon extending behind the stern (-Z from -0.5 to -2.6)."""
    p0 = (-0.34, 0.0, -0.45)
    p1 = ( 0.34, 0.0, -0.45)
    p2 = ( 1.05, 0.0, -2.65)
    p3 = (-1.05, 0.0, -2.65)
    verts = []
    for p in (p0, p3, p2, p0, p2, p1):
        verts.extend([p[0], p[1], p[2], 0.0, 1.0, 0.0])
    return np.array(verts, dtype=np.float32)


class OceanShipsRenderer:
    """
    Spawns & renders GPU-instanced 3D cargo container ships, oil tankers, and coastal ferries
    strictly on open ocean/coastal water (water_mask > 0.72, clear of all 195 airports & land).
    Uses just 4 GPU-instanced draw calls total (hull, bridge/funnel, cargo/deck, white sea wake).
    """

    # Real-world maritime shipping corridors: (name, lat0, lon0, lat1, lon1, count)
    SHIPPING_LANES = [
        ("Mediterranean East (Cairo/Alexandria/Cyprus)", 32.0, 26.5, 34.8, 34.2, 22),
        ("Mediterranean Central (Crete/Italy/Malta)",    33.6, 12.0, 38.2, 24.5, 20),
        ("Mediterranean West (France/Spain/Algeria)",    37.2, -1.5, 42.6, 9.5,  16),
        ("Red Sea & Suez Approach",                      15.5, 34.0, 27.6, 41.5, 16),
        ("Persian Gulf & Arabian Sea",                   16.0, 50.5, 27.2, 62.5, 12),
        ("Black Sea",                                    41.8, 29.0, 44.6, 39.2, 8),
        ("English Channel & North Atlantic",             48.8, -6.5, 51.6, 2.2,  10),
        ("North Atlantic Transoceanic",                  34.0, -68.0, 46.0, -14.0, 14),
        ("Indian Ocean Lane",                            -22.0, 48.0, 8.0, 88.0,  12),
        ("Pacific Coastal Lanes (Japan/US/Australia)",   24.0, 136.0, 38.0, 152.0, 10),
    ]

    CARGO_COLORS = [
        (0.76, 0.20, 0.14),
        (0.14, 0.44, 0.72),
        (0.84, 0.62, 0.16),
        (0.16, 0.56, 0.44),
    ]

    def __init__(self, ctx: moderngl.Context, max_ships: int = OCEAN_SHIP_COUNT):
        self.ctx = ctx
        self.ships = self._spawn_world_ships(max_ships)
        self.max_vis = max(64, len(self.ships))

        self.prog = ctx.program(vertex_shader=INSTANCED_VERTEX_SHADER, fragment_shader=INSTANCED_FRAGMENT_SHADER)
        self.wake_prog = ctx.program(vertex_shader=EMISSIVE_INSTANCED_VERTEX_SHADER, fragment_shader=EMISSIVE_INSTANCED_FRAGMENT_SHADER)

        hull_vbo = ctx.buffer(_ship_hull_vertices().tobytes())
        box_vbo = ctx.buffer(_unit_box_vertices().tobytes())
        wake_vbo = ctx.buffer(_ship_wake_vertices().tobytes())

        self.hull_inst_vbo = ctx.buffer(reserve=self.max_vis * 19 * 4)
        self.bridge_inst_vbo = ctx.buffer(reserve=self.max_vis * 19 * 4)
        self.cargo_inst_vbo = ctx.buffer(reserve=self.max_vis * 2 * 19 * 4)
        self.wake_inst_vbo = ctx.buffer(reserve=self.max_vis * 19 * 4)

        inst_fmt = "4f 4f 4f 4f 3f /i"
        inst_attrs = ("i_col0", "i_col1", "i_col2", "i_col3", "i_color")

        self.hull_vao = ctx.vertex_array(self.prog, [(hull_vbo, "3f 3f", "in_position", "in_normal"), (self.hull_inst_vbo, inst_fmt, *inst_attrs)])
        self.bridge_vao = ctx.vertex_array(self.prog, [(box_vbo, "3f 3f", "in_position", "in_normal"), (self.bridge_inst_vbo, inst_fmt, *inst_attrs)])
        self.cargo_vao = ctx.vertex_array(self.prog, [(box_vbo, "3f 3f", "in_position", "in_normal"), (self.cargo_inst_vbo, inst_fmt, *inst_attrs)])
        self.wake_vao = ctx.vertex_array(self.wake_prog, [(wake_vbo, "3f 3x4", "in_position"), (self.wake_inst_vbo, inst_fmt, *inst_attrs)])

    @staticmethod
    def _is_safe_open_water(x: float, z: float, pad: float = 110.0) -> bool:
        if is_runway_or_spawn_xz(x, z):
            return False
        for ox, oz in ((0.0, 0.0), (pad, 0.0), (-pad, 0.0), (0.0, pad), (0.0, -pad)):
            geo = evaluate_world_point(x + ox, z + oz)
            if geo["water_mask"] < 0.72 or geo["land_height"] > SEA_LEVEL_Y + 0.5:
                return False
        nearest = get_nearest_airports(x, z, limit=1)
        if nearest:
            ax, az = nearest[0]["pos"]
            if math.hypot(x - ax, z - az) < 1400.0:
                return False
        return True

    def _spawn_world_ships(self, max_ships: int) -> list[dict]:
        rng = np.random.default_rng(707)
        ships: list[dict] = []
        kinds = ("cargo", "tanker", "ferry")

        for lane_idx, (_, lat0, lon0, lat1, lon1, target_n) in enumerate(self.SHIPPING_LANES):
            placed = 0
            attempts = 0
            while placed < target_n and attempts < target_n * 18 and len(ships) < max_ships:
                attempts += 1
                lat = float(rng.uniform(min(lat0, lat1), max(lat0, lat1)))
                lon = float(rng.uniform(min(lon0, lon1), max(lon0, lon1)))
                wx, wz = latlon_to_xz(lat, lon)
                if not self._is_safe_open_water(wx, wz, pad=120.0):
                    continue
                # Avoid spawning two ships right on top of each other
                too_close = False
                for ex in ships[-24:]:
                    if abs(ex["x"] - wx) < 320.0 and abs(ex["z"] - wz) < 320.0:
                        too_close = True
                        break
                if too_close:
                    continue

                kind = kinds[(len(ships) + lane_idx) % 3]
                yaw = float(rng.uniform(0.0, 2.0 * math.pi))
                if kind == "cargo":
                    length = float(rng.uniform(115.0, 165.0))
                    width = length * 0.20
                    hull_h = 11.5
                    hull_col = (0.56, 0.14, 0.12) if (len(ships) % 2 == 0) else (0.10, 0.22, 0.36)
                    cargo_col = self.CARGO_COLORS[len(ships) % len(self.CARGO_COLORS)]
                    spd = float(rng.uniform(6.0, 9.2))
                elif kind == "tanker":
                    length = float(rng.uniform(135.0, 185.0))
                    width = length * 0.21
                    hull_h = 12.5
                    hull_col = (0.16, 0.17, 0.20)
                    cargo_col = (0.64, 0.22, 0.18)
                    spd = float(rng.uniform(4.8, 7.5))
                else:  # coastal ferry
                    length = float(rng.uniform(68.0, 96.0))
                    width = length * 0.25
                    hull_h = 8.5
                    hull_col = (0.14, 0.38, 0.66)
                    cargo_col = (0.90, 0.92, 0.95)
                    spd = float(rng.uniform(7.5, 11.5))

                ships.append({
                    "kind": kind,
                    "x": wx,
                    "z": wz,
                    "yaw": yaw,
                    "speed": spd,
                    "length": length,
                    "width": width,
                    "hull_h": hull_h,
                    "hull_col": hull_col,
                    "cargo_col": cargo_col,
                    "phase": float(rng.uniform(0.0, 6.28)),
                })
                placed += 1
        return ships

    def update(self, dt: float, plane_x: float, plane_z: float):
        """Cruises nearby ocean ships smoothly along open water, turning gently before shallow coasts."""
        for s in self.ships:
            if abs(s["x"] - plane_x) > 13000.0 or abs(s["z"] - plane_z) > 13000.0:
                continue
            step = s["speed"] * dt
            nx = s["x"] + math.sin(s["yaw"]) * step
            nz = s["z"] + math.cos(s["yaw"]) * step
            # Probe ahead along bow to keep vessels strictly in deep open water
            probe_x = nx + math.sin(s["yaw"]) * (s["length"] * 0.8 + 80.0)
            probe_z = nz + math.cos(s["yaw"]) * (s["length"] * 0.8 + 80.0)
            geo = evaluate_world_point(probe_x, probe_z)
            if geo["water_mask"] < 0.68 or is_runway_or_spawn_xz(probe_x, probe_z):
                s["yaw"] = (s["yaw"] + 1.15 * dt + 0.35) % (2.0 * math.pi)
            else:
                s["x"] = nx
                s["z"] = nz

    def render(
        self,
        view_mat,
        proj_mat,
        light_vp,
        light_dir,
        cam_pos,
        shadow_tex,
        night_factor: float,
        twilight_factor: float,
        exposure: float,
        sim_time: float,
        weather_haze: float = 0.0,
    ):
        if not self.ships:
            return
        cx, cz = float(cam_pos[0]), float(cam_pos[2])
        visible = [s for s in self.ships if abs(s["x"] - cx) < 11000.0 and abs(s["z"] - cz) < 11000.0]
        if not visible:
            return

        n = min(len(visible), self.max_vis)
        hull_data = np.zeros((n, 19), dtype=np.float32)
        bridge_data = np.zeros((n, 19), dtype=np.float32)
        cargo_data = np.zeros((n * 2, 19), dtype=np.float32)
        wake_data = np.zeros((n, 19), dtype=np.float32)
        cargo_n = 0

        for i in range(n):
            s = visible[i]
            L = s["length"]
            W = s["width"]
            H = s["hull_h"]
            ph = s["phase"]

            # Gentle ocean wave heave, pitch & roll bobbing synchronized to sea swells
            bob_y = SEA_LEVEL_Y - 1.2 + math.sin(sim_time * 1.45 + ph) * 0.85
            pitch_w = math.sin(sim_time * 1.2 + ph) * 0.028
            roll_w = math.cos(sim_time * 1.55 + ph * 1.3) * 0.042

            base = (
                mat4_translate(s["x"], bob_y, s["z"])
                @ mat4_rot_y(s["yaw"])
                @ mat4_rot_x(pitch_w)
                @ mat4_rot_z(roll_w)
            )

            # 1) Pointed-bow hull
            m_hull = base @ mat4_scale(W, H, L)
            hull_data[i, 0:16] = m_hull.T.reshape(-1)
            hull_data[i, 16:19] = s["hull_col"]

            # 2) White bridge superstructure (aft for cargo/tanker, mid-forward for coastal ferry)
            br_z = -L * 0.30 if s["kind"] != "ferry" else L * 0.05
            br_l = L * (0.18 if s["kind"] != "ferry" else 0.56)
            br_h = H * (1.35 if s["kind"] != "ferry" else 1.05)
            m_br = base @ mat4_translate(0.0, H + br_h * 0.5, br_z) @ mat4_scale(W * 0.84, br_h, br_l)
            bridge_data[i, 0:16] = m_br.T.reshape(-1)
            bridge_data[i, 16:19] = (0.86, 0.88, 0.92)

            # 3) Cargo container stacks / tanker deck manifold + painted smokestack funnel
            if s["kind"] == "cargo":
                m_c1 = base @ mat4_translate(0.0, H + H * 0.42, L * 0.06) @ mat4_scale(W * 0.78, H * 0.82, L * 0.44)
                cargo_data[cargo_n, 0:16] = m_c1.T.reshape(-1)
                cargo_data[cargo_n, 16:19] = s["cargo_col"]
                cargo_n += 1
            elif s["kind"] == "tanker":
                m_c1 = base @ mat4_translate(0.0, H + H * 0.16, L * 0.05) @ mat4_scale(W * 0.52, H * 0.30, L * 0.54)
                cargo_data[cargo_n, 0:16] = m_c1.T.reshape(-1)
                cargo_data[cargo_n, 16:19] = s["cargo_col"]
                cargo_n += 1
            # Funnel / smokestack atop bridge
            m_fun = base @ mat4_translate(0.0, H + br_h + H * 0.32, br_z - br_l * 0.22) @ mat4_scale(W * 0.26, H * 0.65, W * 0.32)
            cargo_data[cargo_n, 0:16] = m_fun.T.reshape(-1)
            cargo_data[cargo_n, 16:19] = (0.84, 0.24, 0.14) if (i % 2 == 0) else (0.14, 0.32, 0.56)
            cargo_n += 1

            # 4) White trailing sea-foam V-wake flat on ocean surface
            m_wake = mat4_translate(s["x"], SEA_LEVEL_Y + 0.42, s["z"]) @ mat4_rot_y(s["yaw"]) @ mat4_scale(W * 1.15, 1.0, L * 0.95)
            wake_data[i, 0:16] = m_wake.T.reshape(-1)
            wake_data[i, 16:19] = (0.88, 0.95, 1.00)

        self.hull_inst_vbo.write(hull_data.tobytes())
        self.bridge_inst_vbo.write(bridge_data.tobytes())
        if cargo_n > 0:
            self.cargo_inst_vbo.write(cargo_data[:cargo_n].tobytes())
        self.wake_inst_vbo.write(wake_data.tobytes())

        prog = self.prog
        prog["u_view"].write(view_mat.T.tobytes())
        prog["u_proj"].write(proj_mat.T.tobytes())
        prog["u_light_vp"].write(light_vp.T.tobytes())
        prog["u_light_dir"].value = tuple(float(x) for x in light_dir)
        prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        prog["u_tree_mode"].value = 0.0
        prog["u_night_factor"].value = float(night_factor)
        prog["u_twilight_factor"].value = float(twilight_factor)
        prog["u_weather_haze"].value = float(weather_haze)
        prog["u_exposure"].value = float(exposure)
        prog["u_shadow_map"].value = 2
        shadow_tex.use(location=2)

        # Hulls & cargo containers (matte marine paint)
        prog["u_glass_boost"].value = 0.0
        self.hull_vao.render(instances=n)
        if cargo_n > 0:
            self.cargo_vao.render(instances=cargo_n)

        # Superstructure / bridge towers (warm lit cabin windows at dusk & night!)
        prog["u_glass_boost"].value = 0.35
        self.bridge_vao.render(instances=n)

        # Subtle translucent foaming V-wakes behind every cruising vessel
        wp = self.wake_prog
        wp["u_view"].write(view_mat.T.tobytes())
        wp["u_proj"].write(proj_mat.T.tobytes())
        wp["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        wp["u_glow_strength"].value = float(1.05 * (1.0 - night_factor * 0.52))
        wp["u_exposure"].value = float(exposure)
        if "u_alpha" in wp:
            wp["u_alpha"].value = 0.58
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = False
        self.wake_vao.render(instances=n)
        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)


# -----------------------------------------------------------------------------
# ARMY FIGHTER JET WAR MODE ENGINE (Historical Events, Warzone Chaos & Dogfights)
# -----------------------------------------------------------------------------
class WarModeEngine:
    """
    Manages the Army Fighter Pilot War Mode:
      - Random historical war event selection & briefing card (6 October 1973 Sinai, WWII El Alamein, etc.)
      - Player Health Bar (100%..0%) + hit damage flash & alerts
      - 20mm Vulcan cannon tracer fire ([SPACE]) hitting enemy jets & ground targets
      - Enemy fighter squadrons with active maneuvers, hostile tracers & FALLING spin/fire crash animations
      - Ground warzone chaos: battlefield fires, rising dark smoke columns, periodic artillery blasts & AA flak
    """

    TARGET_ACTIVE_ENEMIES = 9

    def __init__(self):
        self.active = False
        self.event: dict = WAR_HISTORICAL_EVENTS[0]
        self.theater_center = np.array([0.0, 0.0], dtype=np.float32)
        self.briefing_timer = 0.0
        self.show_briefing = False

        self.player_hp = 100.0
        self.damage_flash = 0.0
        self.blast_flash = 0.0
        self.hit_marker_timer = 0.0
        self.kills = 0
        self.ground_kills = 0
        self.score = 0
        self.status_alert = ""
        self.status_alert_timer = 0.0

        self.gun_cooldown = 0.0
        self.gun_barrel_side = 1.0
        self.projectiles: list[dict] = []
        self.bombs: list[dict] = []
        self.enemies: list[dict] = []
        self.ground_sites: list[dict] = []
        self.tanks: list[dict] = []
        self.soldiers: list[dict] = []
        self._respawn_timer = 0.0
        self._bomb_spawn_cd = 1.8
        self._crossfire_cd = 1.2
        self._callsign_seq = 1
        self.story_mission_mode = ""
        self.boss_shield_active = False
        self.boss_escorts_alive = 0
        self.boss_hp = 0.0
        self._last_event_id = ""
        # Story Mode covert recon & armored boss extensions (empty string = standard War Mode)
        self.story_mission_mode: str = ""
        self.boss_shield_active: bool = False
        self.boss_escorts_alive: int = 0
        self.boss_hp: float = 0.0
        self.boss_max_hp: float = 520.0

    def start_sortie(self, event: dict | None = None) -> dict:
        """Picks a random historical war event (avoiding immediate repeat) and spawns an intense chaotic warzone."""
        if event is None:
            pool = [e for e in WAR_HISTORICAL_EVENTS if e["id"] != self._last_event_id] or WAR_HISTORICAL_EVENTS
            event = random.choice(pool)
        self.event = dict(event)
        self._last_event_id = self.event["id"]
        self.active = True
        self.show_briefing = True
        self.briefing_timer = 6.5

        tx, tz = latlon_to_xz(float(self.event["lat"]), float(self.event["lon"]))
        self.theater_center = np.array([tx, tz], dtype=np.float32)

        self.player_hp = 100.0
        self.damage_flash = 0.0
        self.blast_flash = 0.0
        self.hit_marker_timer = 0.0
        self.kills = 0
        self.ground_kills = 0
        self.score = 0
        self.status_alert = ""
        self.status_alert_timer = 0.0

        self.gun_cooldown = 0.0
        self.projectiles.clear()
        self.bombs.clear()
        self.enemies.clear()
        self.ground_sites.clear()
        self.tanks.clear()
        self.soldiers.clear()
        self._respawn_timer = 0.0
        self._bomb_spawn_cd = 1.4
        self._crossfire_cd = 0.9
        self._callsign_seq = 1
        self.story_mission_mode = ""
        self.boss_shield_active = False
        self.boss_escorts_alive = 0
        self.boss_hp = 0.0

        # Spawn 24 intense battlefield fire, towering dark smoke & AA flak chaos sites across the theater
        for i in range(24):
            ang = (i / 24.0) * 2.0 * math.pi + random.uniform(-0.16, 0.16)
            dist = random.uniform(180.0, 2400.0)
            gx = tx + math.cos(ang) * dist
            gz = tz + math.sin(ang) * dist
            geo = evaluate_world_point(gx, gz)
            gy = SEA_LEVEL_Y + 0.5 if geo["water_mask"] > 0.5 else max(geo["land_height"], 0.0) + 1.0
            self.ground_sites.append({
                "pos": np.array([gx, gy, gz], dtype=np.float32),
                "is_water": geo["water_mask"] > 0.5,
                "smoke_cd": random.uniform(0.04, 0.30),
                "blast_cd": random.uniform(1.2, 5.5),
                "flak_cd": random.uniform(0.8, 3.0),
                "hp": 40.0,
                "alive": True,
            })

        # Spawn 20 Armored Ground Tanks (2 opposing desert/olive armor columns strictly on dry inland desert!)
        for ti in range(20):
            side_t = 0 if (ti < 10) else 1
            for _try in range(18):
                base_x = tx + (-260.0 if side_t == 0 else 280.0) + random.uniform(-360.0, 360.0)
                base_z = tz + random.uniform(-580.0, 580.0)
                geo_t = evaluate_world_point(base_x, base_z)
                if geo_t["water_mask"] < 0.04 and not is_water_or_nile(base_x, base_z, water_thresh=0.05, nile_pad=145.0, pad_r=36.0):
                    ty = max(geo_t["land_height"], 0.0)
                    yaw_t = (math.pi * 0.5 if side_t == 0 else -math.pi * 0.5) + random.uniform(-0.35, 0.35)
                    self.tanks.append({
                        "pos": np.array([base_x, ty, base_z], dtype=np.float32),
                        "yaw": yaw_t,
                        "turret_yaw": yaw_t,
                        "speed": random.uniform(4.5, 9.5),
                        "side": side_t,  # 0 = desert-sand armor, 1 = hostile olive-grey armor
                        "hp": 60.0,
                        "alive": True,
                        "fire_cd": random.uniform(1.0, 3.8),
                        "muzzle_t": 0.0,
                        "smoke_cd": 0.0,
                    })
                    break

        # Spawn 64 Ground Infantry / Fighting Soldiers in opposing combat squads strictly on dry land!
        for si in range(64):
            side_s = 0 if (si < 32) else 1
            squad_idx = (si % 32) // 4
            for _try in range(14):
                sx_c = tx + (-160.0 if side_s == 0 else 180.0) + (squad_idx - 3.5) * 85.0 + random.uniform(-42.0, 42.0)
                sz_c = tz + ((squad_idx % 3) - 1) * 230.0 + random.uniform(-65.0, 65.0)
                geo_s = evaluate_world_point(sx_c, sz_c)
                if geo_s["water_mask"] < 0.04 and not is_water_or_nile(sx_c, sz_c, water_thresh=0.05, nile_pad=140.0, pad_r=22.0):
                    sy_c = max(geo_s["land_height"], 0.0)
                    yaw_s = (math.pi * 0.5 if side_s == 0 else -math.pi * 0.5) + random.uniform(-0.45, 0.45)
                    self.soldiers.append({
                        "pos": np.array([sx_c, sy_c, sz_c], dtype=np.float32),
                        "yaw": yaw_s,
                        "speed": random.uniform(1.4, 3.2),
                        "side": side_s,
                        "phase": random.uniform(0.0, 6.28),
                        "fire_cd": random.uniform(0.25, 2.2),
                        "muzzle_t": 0.0,
                    })
                    break

        # Spawn 9 crimson/red enemy fighter jets actively patrolling & engaging in the theater
        for i in range(self.TARGET_ACTIVE_ENEMIES):
            self._spawn_enemy_jet(tx, tz, idx=i)

        return self.event

    def stop_sortie(self):
        self.active = False
        self.show_briefing = False
        self.story_mission_mode = ""
        self.boss_shield_active = False
        self.boss_escorts_alive = 0
        self.boss_hp = 0.0
        self.projectiles.clear()
        self.bombs.clear()
        self.enemies.clear()
        self.ground_sites.clear()
        self.tanks.clear()
        self.soldiers.clear()
        self.damage_flash = 0.0
        self.blast_flash = 0.0

    def start_story_covert_recon(self, anchor_xz: tuple[float, float]) -> dict:
        """Story Act 3: Quiet covert F-15 recon theater with 1 lone enemy scout jet (no infinite respawns)."""
        self.stop_sortie()
        self.active = True
        self.show_briefing = False
        self.story_mission_mode = "STORY_RECON"
        self.event = dict(WAR_HISTORICAL_EVENTS[0])
        tx, tz = float(anchor_xz[0]), float(anchor_xz[1])
        self.theater_center = np.array([tx + 950.0, tz + 150.0], dtype=np.float32)
        self.player_hp = 100.0
        self.kills = 0
        self.score = 0
        self._callsign_seq = 1

        # Spawn 1 lone patrolling enemy scout jet ahead of the 3rd recon waypoint (same altitude band!)
        self.enemies.append({
            "pos": np.array([tx + 1080.0, 265.0, tz + 1350.0], dtype=np.float32),
            "yaw": math.pi * 0.85,
            "pitch": 0.0,
            "roll": 0.0,
            "speed": 68.0,
            "hp": 95.0,
            "max_hp": 95.0,
            "state": "ALIVE",
            "ai_phase": "CROSSOVER",
            "ai_timer": 5.5,
            "fall_time": 0.0,
            "spin_dir": 1.0,
            "climb_rate": 0.0,
            "fire_cd": 2.8,
            "smoke_cd": 0.0,
            "orbit_dir": 1.0,
            "target_alt": 260.0,
            "callsign": "SCOUT-1",
            "is_boss": False,
            "is_escort": False,
        })
        return self.event

    def start_story_boss_fight(self, anchor_xz: tuple[float, float]) -> dict:
        """
        Story Act 4: Final Army Boss Fight — 1 Heavy Armored Boss Jet (1400 HP, per-hit armor cap so it
        cannot be melted in 1 second!) guarded by 4 Armoring Escort Jets (75 HP each).
        """
        ev = self.start_sortie(WAR_HISTORICAL_EVENTS[0])
        self.show_briefing = False
        self.story_mission_mode = "STORY_BOSS"
        tx, tz = float(self.theater_center[0]), float(self.theater_center[1])
        self.enemies.clear()

        # 1) Massive Heavy-Armored Boss Jet ("BOSS-IRON-1") — full multi-pass dogfight!
        self.boss_max_hp = 1400.0
        self.boss_hp = 1400.0
        self.boss_shield_active = True
        self.boss_escorts_alive = 4
        self._boss_hit_cd = 0.0
        self._boss_half_announced = False
        self.enemies.append({
            "pos": np.array([tx, 295.0, tz + 760.0], dtype=np.float32),
            "yaw": math.pi,
            "pitch": 0.0,
            "roll": 0.0,
            "speed": 74.0,
            "hp": self.boss_max_hp,
            "max_hp": self.boss_max_hp,
            "state": "ALIVE",
            "ai_phase": "CROSSOVER",
            "ai_timer": 5.2,
            "fall_time": 0.0,
            "spin_dir": 1.0,
            "climb_rate": 0.0,
            "fire_cd": 2.4,
            "smoke_cd": 0.0,
            "orbit_dir": 1.0,
            "target_alt": 285.0,
            "callsign": "BOSS-IRON-1",
            "is_boss": True,
            "is_escort": False,
        })

        # 2) 4 Armoring Escort Jets flanking right ahead in the player's combat band
        for idx_e in range(4):
            ang = idx_e * (math.pi * 0.5) + 0.4
            ex = tx + math.sin(ang) * 380.0
            ez = tz + 540.0 + math.cos(ang) * 360.0
            self.enemies.append({
                "pos": np.array([ex, 265.0 + (idx_e % 2) * 28.0, ez], dtype=np.float32),
                "yaw": wrap_angle(ang + math.pi * 0.65),
                "pitch": 0.0,
                "roll": 0.0,
                "speed": 66.0,
                "hp": 75.0,
                "max_hp": 75.0,
                "state": "ALIVE",
                "ai_phase": "CROSSOVER",
                "ai_timer": 4.8 + idx_e * 0.4,
                "fall_time": 0.0,
                "spin_dir": 1.0 if (idx_e % 2 == 0) else -1.0,
                "climb_rate": 0.0,
                "fire_cd": 2.6 + idx_e * 0.35,
                "smoke_cd": 0.0,
                "orbit_dir": 1.0 if (idx_e % 2 == 0) else -1.0,
                "target_alt": 275.0,
                "callsign": f"ARMOR-{idx_e + 1}",
                "is_boss": False,
                "is_escort": True,
            })
        return ev

    def _spawn_enemy_jet(self, cx: float, cz: float, idx: int = 0):
        ang = (idx / float(max(1, self.TARGET_ACTIVE_ENEMIES))) * 2.0 * math.pi + random.uniform(-0.35, 0.35)
        dist = random.uniform(460.0, 1550.0)
        ex = cx + math.sin(ang) * dist
        ez = cz + math.cos(ang) * dist
        geo = evaluate_world_point(ex, ez)
        floor_y = max(geo["land_height"], SEA_LEVEL_Y) + 120.0
        ey = max(floor_y, random.uniform(215.0, 470.0))
        cs_num = self._callsign_seq
        self._callsign_seq += 1
        self.enemies.append({
            "pos": np.array([ex, ey, ez], dtype=np.float32),
            "yaw": wrap_angle(ang + math.pi * 0.72),
            "pitch": 0.0,
            "roll": 0.0,
            "speed": random.uniform(76.0, 96.0),
            "hp": 90.0,
            "max_hp": 90.0,
            "state": "ALIVE",  # "ALIVE" -> "FALLING" -> removed on crash explosion
            "ai_phase": random.choice(("CROSSOVER", "ATTACK_PASS", "FLANK_ARC")),
            "ai_timer": random.uniform(4.2, 7.2),
            "fall_time": 0.0,
            "spin_dir": 1.0 if (cs_num % 2 == 0) else -1.0,
            "climb_rate": 0.0,
            "fire_cd": random.uniform(1.5, 3.4),
            "smoke_cd": 0.0,
            "orbit_dir": 1.0 if (cs_num % 2 == 0) else -1.0,
            "target_alt": random.uniform(210.0, 440.0),
            "callsign": f"RED-{cs_num}",
        })

    def get_spawn_pose(self) -> tuple[np.ndarray, float, float]:
        """Returns airborne combat entry (pos, yaw, speed) directly overlooking the active war theater."""
        tx, tz = float(self.theater_center[0]), float(self.theater_center[1])
        sx = tx
        sz = tz - 920.0
        geo = evaluate_world_point(sx, sz)
        sy = max(max(geo["land_height"], 0.0) + 220.0, 265.0)
        return np.array([sx, sy, sz], dtype=np.float32), 0.0, 108.0

    def get_enemy_velocity(self, e: dict) -> np.ndarray:
        """Returns approximate 3D velocity vector (m/s) of an enemy jet for target leading & soft aim-assist."""
        spd = float(e.get("speed", 68.0))
        yw = float(e.get("yaw", 0.0))
        pt = float(e.get("pitch", 0.0))
        return np.array([
            math.sin(yw) * math.cos(pt) * spd,
            math.sin(pt) * spd,
            math.cos(yw) * math.cos(pt) * spd,
        ], dtype=np.float32)

    def get_priority_target(self, player_pos: np.ndarray) -> dict | None:
        """
        Returns the highest-priority alive enemy jet for 3D guide arrows & HUD off-screen guidance:
          - Story Act 4 with Boss Shield UP: nearest alive Armoring Escort Jet
          - Story Act 4 with Boss Shield DOWN: the Boss Jet
          - Otherwise (Act 3 Scout / War Mode): nearest alive enemy jet
        """
        alive = [e for e in self.enemies if e["state"] == "ALIVE"]
        if not alive:
            return None
        if self.story_mission_mode == "STORY_BOSS":
            if self.boss_shield_active:
                escorts = [e for e in alive if e.get("is_escort")]
                if escorts:
                    return min(escorts, key=lambda e: float(np.linalg.norm(e["pos"] - player_pos)))
            boss = next((e for e in alive if e.get("is_boss")), None)
            if boss is not None:
                return boss
        return min(alive, key=lambda e: float(np.linalg.norm(e["pos"] - player_pos)))

    def fire_player_gun(self, pos: np.ndarray, yaw: float, pitch: float, roll: float, dt: float) -> bool:
        """
        Fires high-velocity 20mm Vulcan cannon rounds with smooth soft aim-assist & target velocity lead
        so lining up on escort/boss/enemy jets connects reliably without frustration.
        """
        if self.gun_cooldown > 0.0:
            return False
        self.gun_cooldown = 0.060
        bullet_spd = 860.0
        m_p = plane_model(pos, yaw, pitch, roll, nose_fix_yaw=0.0)
        fwd = np.array([float(m_p[0, 2]), float(m_p[1, 2]), float(m_p[2, 2])], dtype=np.float32)
        fn = float(np.linalg.norm(fwd))
        if fn > 1e-6:
            fwd /= fn
        side = self.gun_barrel_side * 1.45
        self.gun_barrel_side *= -1.0
        muzzle = (m_p @ np.array([side, -0.35, 9.2, 1.0], dtype=np.float32))[0:3]

        # Soft aim-assist + predictive velocity lead inside generous 16-degree forward cone!
        best_e = None
        best_score = -1.0
        best_lead_dir = None
        for e in self.enemies:
            if e["state"] != "ALIVE":
                continue
            to_e = e["pos"] - muzzle
            dist = float(np.linalg.norm(to_e))
            if dist < 25.0 or dist > 2050.0:
                continue
            e_dir = to_e / dist
            dot_v = float(np.dot(fwd, e_dir))
            if dot_v < 0.956:  # ~17-degree soft lock cone
                continue
            # Prefer unshielded / escort priority targets over shielded boss
            prio_bonus = -0.025 if (e.get("is_boss") and self.boss_shield_active) else 0.015
            sc = dot_v + prio_bonus
            if sc > best_score:
                best_score = sc
                best_e = e
                tof = min(1.8, dist / bullet_spd)
                lead_pt = e["pos"] + self.get_enemy_velocity(e) * tof
                ld = lead_pt - muzzle
                ldn = float(np.linalg.norm(ld))
                best_lead_dir = (ld / ldn) if ldn > 1e-6 else e_dir

        if best_lead_dir is not None:
            # Blend 94% toward exact lead intercept for snappy, rewarding arcade-sim gunplay
            v_dir = fwd * 0.06 + best_lead_dir * 0.94
        else:
            spread = np.array([random.uniform(-0.004, 0.004), random.uniform(-0.004, 0.004), random.uniform(-0.004, 0.004)], dtype=np.float32)
            v_dir = fwd + spread
        v_dir /= max(float(np.linalg.norm(v_dir)), 1e-6)
        self.projectiles.append({
            "pos": muzzle.astype(np.float32),
            "vel": (v_dir * bullet_spd).astype(np.float32),
            "owner": "player",
            "target_ref": best_e,
            "life": 2.5,
            "color": (3.8, 3.2, 0.85),
            "scale": (0.48, 0.48, 15.0),
        })
        return True

    def get_enemy_radar_blips(self, player_pos: np.ndarray, player_yaw: float, max_range: float = 2600.0) -> list[tuple[float, float]]:
        """Returns normalized (right, forward) radar blips in [-1, 1] for alive enemy fighters."""
        blips = []
        sy, cy = math.sin(player_yaw), math.cos(player_yaw)
        for e in self.enemies:
            if e["state"] != "ALIVE":
                continue
            dx = float(e["pos"][0] - player_pos[0])
            dz = float(e["pos"][2] - player_pos[2])
            fwd_d = dx * sy + dz * cy
            right_d = -dx * cy + dz * sy
            blips.append((right_d / max_range, fwd_d / max_range))
        return blips

    def update(
        self,
        dt: float,
        sim_time: float,
        player_pos: np.ndarray,
        player_yaw: float,
        player_alive: bool,
        effects,
    ) -> dict:
        """
        Advances warzone chaos, enemy dogfight AI, falling/crashing enemy jets, and cannon bullets.
        Returns event summary dict: {"player_killed": bool, "enemy_destroyed": bool}.
        """
        out = {
            "player_killed": False,
            "enemy_destroyed": False,
            "explosion_dists": [],
            "boss_defeated": False,
            "boss_pos": None,
            "boss_yaw": 0.0,
        }
        if not self.active:
            return out

        if self.briefing_timer > 0.0:
            self.briefing_timer = max(0.0, self.briefing_timer - dt)
            if self.briefing_timer <= 0.0:
                self.show_briefing = False
        if self.damage_flash > 0.0:
            self.damage_flash = max(0.0, self.damage_flash - 2.2 * dt)
        if self.blast_flash > 0.0:
            self.blast_flash = max(0.0, self.blast_flash - 2.8 * dt)
        if self.hit_marker_timer > 0.0:
            self.hit_marker_timer = max(0.0, self.hit_marker_timer - dt)
        if self.status_alert_timer > 0.0:
            self.status_alert_timer = max(0.0, self.status_alert_timer - dt)
        if self.gun_cooldown > 0.0:
            self.gun_cooldown = max(0.0, self.gun_cooldown - dt)
        if getattr(self, "_boss_hit_cd", 0.0) > 0.0:
            self._boss_hit_cd = max(0.0, self._boss_hit_cd - dt)

        # 1) Warzone Ground Chaos: 24 burning fire/smoke columns, artillery blasts, AA flak & falling aerial bombs!
        px, py, pz = float(player_pos[0]), float(player_pos[1]), float(player_pos[2])

        # Spawn falling aerial bombs / artillery strikes across the combat zone (skip in quiet covert recon!)
        if self.story_mission_mode != "STORY_RECON":
            self._bomb_spawn_cd -= dt
            if self._bomb_spawn_cd <= 0.0:
                self._bomb_spawn_cd = random.uniform(1.8, 3.6)
                bang = random.uniform(0.0, 2.0 * math.pi)
                bdist = random.uniform(260.0, 1450.0)
                bx = px + math.sin(bang) * bdist
                bz = pz + math.cos(bang) * bdist
                by = max(py + 120.0, 340.0)
                self.bombs.append({
                    "pos": np.array([bx, by, bz], dtype=np.float32),
                    "vel": np.array([random.uniform(-32.0, 32.0), -35.0, random.uniform(-32.0, 32.0)], dtype=np.float32),
                    "trail_cd": 0.0,
                })

        # Advance falling bombs & detonate massive fireballs + smoke columns on impact
        next_bombs = []
        for b in self.bombs:
            b["vel"][1] -= 42.0 * dt
            b["pos"] = b["pos"] + b["vel"] * dt
            b["trail_cd"] -= dt
            if b["trail_cd"] <= 0.0:
                b["trail_cd"] = 0.07
                effects.particles.append({
                    "kind": "smoke",
                    "pos": b["pos"].copy(),
                    "vel": np.array([random.uniform(-2, 2), 4.0, random.uniform(-2, 2)], dtype=np.float32),
                    "size": 2.4, "grow": 3.5, "life": 0.65, "max_life": 0.65,
                    "color": (0.18, 0.16, 0.15), "grav": 0.5, "neon": False, "alpha": 0.45,
                })
            bp = b["pos"]
            b_geo = evaluate_world_point(float(bp[0]), float(bp[2]))
            b_is_water = b_geo["water_mask"] > 0.45
            b_surf = SEA_LEVEL_Y + 1.0 if b_is_water else max(b_geo["land_height"], 0.0) + 1.5
            if float(bp[1]) <= b_surf:
                bp[1] = b_surf
                dist_b = float(np.linalg.norm(bp - player_pos))
                if b_is_water:
                    effects.spawn_water_splash(bp, intensity=1.55)
                else:
                    # Massive ground bomb fireball + towering black smoke column + shockwave ring
                    effects.flash_pos = bp.copy()
                    effects.flash_intensity = max(effects.flash_intensity, 3.6)
                    for _ in range(14):
                        ang_f = random.uniform(0.0, 2.0 * math.pi)
                        spd_f = random.uniform(8.0, 38.0)
                        effects.particles.append({
                            "kind": "fire",
                            "pos": bp + np.array([random.uniform(-6, 6), 3.0, random.uniform(-6, 6)], dtype=np.float32),
                            "vel": np.array([math.cos(ang_f) * spd_f, random.uniform(18.0, 48.0), math.sin(ang_f) * spd_f], dtype=np.float32),
                            "size": random.uniform(5.5, 12.5), "grow": 11.0,
                            "life": random.uniform(0.75, 1.35), "max_life": 1.35,
                            "color": (3.8, 1.85, 0.30), "grav": -8.0, "neon": True, "alpha": 0.96,
                        })
                    for _ in range(10):
                        ang_s = random.uniform(0.0, 2.0 * math.pi)
                        effects.particles.append({
                            "kind": "smoke",
                            "pos": bp + np.array([random.uniform(-8, 8), 8.0, random.uniform(-8, 8)], dtype=np.float32),
                            "vel": np.array([math.cos(ang_s) * 10.0, random.uniform(22.0, 44.0), math.sin(ang_s) * 10.0], dtype=np.float32),
                            "size": random.uniform(8.0, 15.0), "grow": 10.0,
                            "life": random.uniform(2.2, 3.6), "max_life": 3.6,
                            "color": (0.10, 0.10, 0.11), "grav": 2.0, "neon": False, "alpha": 0.62,
                        })
                    effects.rings.append({
                        "pos": bp.copy(), "radius": 10.0, "expand": 56.0, "life": 1.4, "max_life": 1.4,
                    })
                if dist_b < 1450.0:
                    prox = 1.0 - dist_b / 1450.0
                    effects.trigger_shake(0.45, 1.6 * prox)
                    self.blast_flash = max(self.blast_flash, 0.45 * prox)
                if dist_b < 2200.0:
                    out["explosion_dists"].append(dist_b)
            else:
                next_bombs.append(b)
        self.bombs = next_bombs[-10:]

        # Occasional aerial tracer crossfire streaks across the dogfight sky
        self._crossfire_cd -= dt
        if self._crossfire_cd <= 0.0 and len(self.enemies) >= 2:
            self._crossfire_cd = random.uniform(0.65, 1.45)
            src_e = random.choice(self.enemies)
            if src_e["state"] == "ALIVE":
                ang_c = random.uniform(0.0, 2.0 * math.pi)
                v_cf = np.array([math.sin(ang_c) * 420.0, random.uniform(-55.0, 65.0), math.cos(ang_c) * 420.0], dtype=np.float32)
                self.projectiles.append({
                    "pos": src_e["pos"].copy(),
                    "vel": v_cf,
                    "owner": "ambient",
                    "life": 1.5,
                    "color": (4.0, 1.25, 0.25),
                    "scale": (0.42, 0.42, 14.0),
                })
        for site in self.ground_sites:
            sp = site["pos"]
            dist_p = math.hypot(float(sp[0]) - px, float(sp[2]) - pz)
            if dist_p > 5200.0:
                continue

            site["smoke_cd"] -= dt
            if site["smoke_cd"] <= 0.0 and not site["is_water"]:
                site["smoke_cd"] = random.uniform(0.32, 0.58)
                # Rising battlefield dark smoke plume + glowing ground fire ember
                effects.particles.append({
                    "kind": "smoke",
                    "pos": sp + np.array([random.uniform(-8, 8), random.uniform(2, 12), random.uniform(-8, 8)], dtype=np.float32),
                    "vel": np.array([random.uniform(-3, 3), random.uniform(16.0, 28.0), random.uniform(-3, 3)], dtype=np.float32),
                    "size": random.uniform(5.5, 11.0), "grow": 7.5,
                    "life": random.uniform(2.0, 3.4), "max_life": 3.4,
                    "color": (0.12, 0.11, 0.11), "grav": 1.5, "neon": False, "alpha": 0.56,
                })
                if random.random() < 0.65:
                    effects.particles.append({
                        "kind": "fire",
                        "pos": sp + np.array([random.uniform(-6, 6), random.uniform(1, 5), random.uniform(-6, 6)], dtype=np.float32),
                        "vel": np.array([random.uniform(-2, 2), random.uniform(8.0, 18.0), random.uniform(-2, 2)], dtype=np.float32),
                        "size": random.uniform(3.0, 6.2), "grow": 2.0,
                        "life": random.uniform(0.45, 0.85), "max_life": 0.85,
                        "color": (3.5, 1.45, 0.22), "grav": 1.0, "neon": True, "alpha": 0.92,
                    })

            site["blast_cd"] -= dt
            if site["blast_cd"] <= 0.0 and not site["is_water"]:
                site["blast_cd"] = random.uniform(4.5, 11.0)
                if dist_p < 3600.0:
                    for _ in range(5):
                        ang = random.uniform(0.0, 2.0 * math.pi)
                        spd = random.uniform(6.0, 22.0)
                        effects.particles.append({
                            "kind": "fire",
                            "pos": sp + np.array([random.uniform(-12, 12), 4.0, random.uniform(-12, 12)], dtype=np.float32),
                            "vel": np.array([math.cos(ang) * spd, random.uniform(14.0, 34.0), math.sin(ang) * spd], dtype=np.float32),
                            "size": random.uniform(4.5, 9.5), "grow": 9.0,
                            "life": random.uniform(0.6, 1.15), "max_life": 1.15,
                            "color": (3.8, 1.95, 0.35), "grav": -6.0, "neon": True, "alpha": 0.95,
                        })

            site["flak_cd"] -= dt
            if site["flak_cd"] <= 0.0 and site["alive"] and dist_p < 2800.0:
                site["flak_cd"] = random.uniform(1.8, 4.6)
                # Anti-aircraft tracer streaking skyward from battlefield
                to_p = player_pos - sp + np.array([random.uniform(-110, 110), random.uniform(-40, 80), random.uniform(-110, 110)], dtype=np.float32)
                dn = float(np.linalg.norm(to_p))
                if dn > 20.0:
                    v_aa = (to_p / dn) * 340.0
                    self.projectiles.append({
                        "pos": sp + np.array([0.0, 6.0, 0.0], dtype=np.float32),
                        "vel": v_aa.astype(np.float32),
                        "owner": "enemy",
                        "life": 2.8,
                        "color": (3.8, 0.85, 0.25),
                        "scale": (0.48, 0.48, 12.0),
                    })

        # 2) Update Enemy Fighter Jets (Forward Crossovers, Attack Passes, Breakoffs & FALLING Crash Animation!)
        p_fwd_x, p_fwd_z = math.sin(player_yaw), math.cos(player_yaw)
        p_rgt_x, p_rgt_z = -p_fwd_z, p_fwd_x
        surviving_enemies = []
        alive_count = 0
        for e in self.enemies:
            if e["state"] == "ALIVE":
                alive_count += 1
                ep = e["pos"]
                to_player = player_pos - ep
                dist_p = float(np.linalg.norm(to_player))
                # Positive rel_fwd => enemy is IN FRONT of player; negative => behind player's tail
                rel_x = float(ep[0]) - px
                rel_z = float(ep[2]) - pz
                rel_fwd = rel_x * p_fwd_x + rel_z * p_fwd_z

                e["ai_timer"] = e.get("ai_timer", 4.0) - dt
                phase = e.get("ai_phase", "CROSSOVER")

                # NEVER camp behind the player's tail blind spot: sweep forward back in FRONT right away!
                if rel_fwd < -30.0 and dist_p < 1350.0 and phase != "BREAKOFF":
                    phase = "BREAKOFF"
                    e["ai_phase"] = phase
                    e["ai_timer"] = random.uniform(3.8, 5.2)
                    rel_rgt = rel_x * p_rgt_x + rel_z * p_rgt_z
                    if abs(rel_rgt) > 25.0:
                        e["orbit_dir"] = 1.0 if rel_rgt > 0.0 else -1.0
                elif dist_p < 210.0 and phase == "ATTACK_PASS":
                    phase = "BREAKOFF"
                    e["ai_phase"] = phase
                    e["ai_timer"] = random.uniform(3.0, 4.4)
                    e["orbit_dir"] = -e["orbit_dir"]
                elif e["ai_timer"] <= 0.0:
                    if phase == "BREAKOFF":
                        if rel_fwd < 170.0 and dist_p < 1300.0:
                            e["ai_timer"] = 1.8
                        else:
                            phase = random.choice(("CROSSOVER", "FLANK_ARC"))
                            e["ai_phase"] = phase
                            e["ai_timer"] = random.uniform(4.2, 6.2)
                    elif phase == "ATTACK_PASS":
                        phase = "CROSSOVER"
                        e["ai_phase"] = phase
                        e["ai_timer"] = random.uniform(4.0, 5.8)
                    else:
                        phase = random.choice(("CROSSOVER", "FLANK_ARC", "ATTACK_PASS"))
                        e["ai_phase"] = phase
                        e["ai_timer"] = random.uniform(4.0, 6.2)

                # Smooth, readable combat passes staying right near player's altitude band (NO high vertical climbing!)
                side = float(e["orbit_dir"])
                if phase == "BREAKOFF":
                    tgt_x = px + p_fwd_x * 620.0 + p_rgt_x * side * 210.0
                    tgt_z = pz + p_fwd_z * 620.0 + p_rgt_z * side * 210.0
                    des_alt_off = 14.0
                    spd_mult = 1.32 if rel_fwd < 100.0 else 1.02
                elif phase == "CROSSOVER":
                    sweep = math.sin(sim_time * 0.28 + side * 1.4) * 230.0
                    tgt_x = px + p_fwd_x * 460.0 + p_rgt_x * (sweep + side * 105.0)
                    tgt_z = pz + p_fwd_z * 460.0 + p_rgt_z * (sweep + side * 105.0)
                    des_alt_off = math.sin(sim_time * 0.22 + side) * 18.0
                    spd_mult = 0.88
                elif phase == "FLANK_ARC":
                    tgt_x = px + p_fwd_x * 390.0 + p_rgt_x * side * 235.0
                    tgt_z = pz + p_fwd_z * 390.0 + p_rgt_z * side * 235.0
                    des_alt_off = 12.0 * side
                    spd_mult = 0.88
                else:  # ATTACK_PASS
                    tgt_x = px + p_fwd_x * 210.0 + p_rgt_x * side * 85.0
                    tgt_z = pz + p_fwd_z * 210.0 + p_rgt_z * side * 85.0
                    des_alt_off = 6.0
                    spd_mult = 0.86

                # If drifted far (> 1550m), smoothly rejoin straight in front of the player's nose
                if dist_p > 1550.0:
                    tgt_x = px + p_fwd_x * 520.0 + p_rgt_x * side * 180.0
                    tgt_z = pz + p_fwd_z * 520.0 + p_rgt_z * side * 180.0
                    spd_mult = 1.24

                des_yaw = math.atan2(tgt_x - float(ep[0]), tgt_z - float(ep[2]))
                yaw_err = wrap_angle(des_yaw - e["yaw"])
                # Smooth, steady fighter turns so targets stay readable and fun to line up
                turn_step = max(-0.68, min(0.68, yaw_err * 0.88))
                e["yaw"] = wrap_angle(e["yaw"] + turn_step * dt)
                target_roll = max(-0.65, min(0.65, turn_step * 0.72))
                e["roll"] += (target_roll - e["roll"]) * min(1.0, 2.5 * dt)

                # Strict player-band altitude tracking (NEVER climb far above player!)
                geo_e = evaluate_world_point(float(ep[0]), float(ep[2]))
                min_safe_y = max(geo_e["land_height"], SEA_LEVEL_Y) + 85.0
                des_y = max(min_safe_y, min(py + 38.0, max(py - 32.0, py + des_alt_off)))
                y_err = des_y - float(ep[1])
                des_pitch = max(-0.26, min(0.26, y_err * 0.0065))
                e["pitch"] += (des_pitch - e["pitch"]) * min(1.0, 2.6 * dt)

                spd = e["speed"] * spd_mult
                if phase == "BREAKOFF" and rel_fwd < 100.0:
                    spd = max(spd, 126.0)
                ep[0] += math.sin(e["yaw"]) * math.cos(e["pitch"]) * spd * dt
                ep[1] += math.sin(e["pitch"]) * spd * dt
                ep[2] += math.cos(e["yaw"]) * math.cos(e["pitch"]) * spd * dt
                ep[1] = max(min_safe_y, float(ep[1]))

                # Enemy fires back fairly (balanced cooldown & scatter so dogfights feel intense, not frustrating)
                e["fire_cd"] -= dt
                if player_alive and e["fire_cd"] <= 0.0 and 160.0 < dist_p < 1350.0:
                    fwd_e = np.array([math.sin(e["yaw"]), math.sin(e["pitch"]), math.cos(e["yaw"])], dtype=np.float32)
                    fwd_e /= max(float(np.linalg.norm(fwd_e)), 1e-6)
                    aim_dot = float(np.dot(fwd_e, to_player / max(dist_p, 1.0)))
                    if aim_dot > 0.74:
                        e["fire_cd"] = random.uniform(1.75, 3.10)
                        for burst_i in range(2):
                            aim_dir = (to_player / max(dist_p, 1.0)) + np.array([
                                random.uniform(-0.062, 0.062), random.uniform(-0.048, 0.048), random.uniform(-0.062, 0.062)
                            ], dtype=np.float32)
                            aim_dir /= max(float(np.linalg.norm(aim_dir)), 1e-6)
                            self.projectiles.append({
                                "pos": ep + fwd_e * (11.0 + burst_i * 7.0),
                                "vel": (aim_dir * 450.0).astype(np.float32),
                                "owner": "enemy",
                                "life": 2.6,
                                "color": (4.0, 0.25, 0.14),
                                "scale": (0.50, 0.50, 14.0),
                            })
                # Damaged Boss Jet trails visible battle smoke once below 65% HP!
                if e.get("is_boss") and not self.boss_shield_active and e["hp"] < e["max_hp"] * 0.65:
                    e["smoke_cd"] = e.get("smoke_cd", 0.0) - dt
                    if e["smoke_cd"] <= 0.0:
                        e["smoke_cd"] = 0.075
                        effects.particles.append({
                            "kind": "smoke",
                            "pos": ep.copy() + np.array([random.uniform(-3, 3), random.uniform(-1, 2), random.uniform(-3, 3)], dtype=np.float32),
                            "vel": np.array([random.uniform(-3, 3), random.uniform(2, 6), random.uniform(-3, 3)], dtype=np.float32),
                            "size": random.uniform(3.2, 5.8), "grow": 3.5,
                            "life": 1.1, "max_life": 1.1,
                            "color": (0.14, 0.14, 0.15), "grav": 0.6, "neon": False, "alpha": 0.60,
                        })
                surviving_enemies.append(e)

            elif e["state"] == "FALLING":
                # Dramatic damaged death-spiral falling animation with continuous smoke & fire!
                e["fall_time"] += dt
                e["roll"] = wrap_angle(e["roll"] + e["spin_dir"] * 3.1 * dt)
                e["yaw"] = wrap_angle(e["yaw"] + e["spin_dir"] * 0.95 * dt)
                e["pitch"] = max(-1.05, e["pitch"] - 0.58 * dt)
                e["climb_rate"] = max(-82.0, e["climb_rate"] - 26.0 * dt)
                e["speed"] = max(48.0, e["speed"] - 12.0 * dt)

                ep = e["pos"]
                ep[0] += math.sin(e["yaw"]) * e["speed"] * dt
                ep[2] += math.cos(e["yaw"]) * e["speed"] * dt
                ep[1] += e["climb_rate"] * dt

                e["smoke_cd"] -= dt
                if e["smoke_cd"] <= 0.0:
                    e["smoke_cd"] = 0.045
                    # Heavy fire core + thick trailing black smoke spiral behind doomed enemy jet
                    effects.particles.append({
                        "kind": "fire",
                        "pos": ep.copy() + np.array([random.uniform(-2, 2), random.uniform(-1, 2), random.uniform(-2, 2)], dtype=np.float32),
                        "vel": np.array([random.uniform(-3, 3), random.uniform(2, 7), random.uniform(-3, 3)], dtype=np.float32),
                        "size": random.uniform(2.2, 4.2), "grow": 1.8,
                        "life": random.uniform(0.30, 0.55), "max_life": 0.55,
                        "color": (4.0, 1.8, 0.25), "grav": 1.0, "neon": True, "alpha": 0.95,
                    })
                    effects.particles.append({
                        "kind": "smoke",
                        "pos": ep.copy() + np.array([random.uniform(-2, 2), random.uniform(-1, 2), random.uniform(-2, 2)], dtype=np.float32),
                        "vel": np.array([random.uniform(-2, 2), random.uniform(3, 9), random.uniform(-2, 2)], dtype=np.float32),
                        "size": random.uniform(2.8, 5.2), "grow": 4.2,
                        "life": random.uniform(1.1, 1.8), "max_life": 1.8,
                        "color": (0.10, 0.10, 0.11), "grav": 1.2, "neon": False, "alpha": 0.65,
                    })

                geo_e = evaluate_world_point(float(ep[0]), float(ep[2]))
                is_water = geo_e["water_mask"] > 0.45
                hit_surface = (float(ep[1]) <= SEA_LEVEL_Y + 2.5) if is_water else (float(ep[1]) <= max(geo_e["land_height"], 0.0) + 4.0)
                if hit_surface or e["fall_time"] >= 4.2:
                    dist_e = float(np.linalg.norm(ep - player_pos))
                    if is_water and hit_surface:
                        effects.spawn_water_splash(ep, intensity=1.6)
                    else:
                        effects.spawn_explosion(ep)
                    out["enemy_destroyed"] = True
                    out["explosion_dists"].append(dist_e)
                    self.status_alert = f"CONFIRMED KILL: {e['callsign']} DESTROYED! (KILLS: {self.kills})"
                    self.status_alert_timer = 3.8
                else:
                    surviving_enemies.append(e)

        self.enemies = surviving_enemies

        # Track Boss Escort Armor Shield state in Story Act 4
        if self.story_mission_mode == "STORY_BOSS":
            esc_alive = sum(1 for e in self.enemies if e.get("is_escort") and e["state"] == "ALIVE")
            prev_shield = self.boss_shield_active
            self.boss_escorts_alive = esc_alive
            self.boss_shield_active = esc_alive > 0
            if prev_shield and not self.boss_shield_active:
                self.status_alert = "ARMORING ESCORTS DOWN — BOSS SHIELD STRIPPED! FULL DAMAGE!"
                self.status_alert_timer = 5.0
            boss_e = next((e for e in self.enemies if e.get("is_boss")), None)
            self.boss_hp = float(boss_e["hp"]) if boss_e is not None else 0.0

        # Continuously spawn replacement red enemy jets in standard War Mode ONLY (NOT in Story Recon / Story Boss!)
        if self.story_mission_mode == "" and alive_count < (self.TARGET_ACTIVE_ENEMIES - 1):
            self._respawn_timer += dt
            if self._respawn_timer >= 1.6:
                self._respawn_timer = 0.0
                self._spawn_enemy_jet(px, pz, idx=random.randint(0, self.TARGET_ACTIVE_ENEMIES - 1))

        # 3) Advance Cannon Projectiles & Check Hits (Player -> Enemy/Ground, Enemy -> Player)
        next_projs = []
        for pr in self.projectiles:
            pr["life"] -= dt
            if pr["life"] <= 0.0:
                continue
            p_old = pr["pos"]
            # Gentle arcade-sim soft tracking toward locked target so lined-up bursts connect smoothly
            if pr["owner"] == "player":
                tgt_e = pr.get("target_ref")
                if tgt_e is not None and tgt_e.get("state") == "ALIVE":
                    to_t = tgt_e["pos"] - p_old
                    d_t = float(np.linalg.norm(to_t))
                    if 8.0 < d_t < 1550.0:
                        v_mag = float(np.linalg.norm(pr["vel"])) + 1e-6
                        cur_d = pr["vel"] / v_mag
                        des_d = to_t / d_t
                        if float(np.dot(cur_d, des_d)) > 0.80:
                            new_d = cur_d + (des_d - cur_d) * min(1.0, 9.0 * dt)
                            new_d /= max(float(np.linalg.norm(new_d)), 1e-6)
                            pr["vel"] = (new_d * v_mag).astype(np.float32)
            p_new = p_old + pr["vel"] * dt
            pr["pos"] = p_new
            hit_done = False

            if pr["owner"] == "player":
                for e in self.enemies:
                    if e["state"] != "ALIVE":
                        continue
                    # Distance to segment check with generous hit radius so bursts connect reliably!
                    seg = p_new - p_old
                    seg_len2 = float(np.dot(seg, seg)) + 1e-6
                    t_cl = max(0.0, min(1.0, float(np.dot(e["pos"] - p_old, seg)) / seg_len2))
                    closest = p_old + seg * t_cl
                    hit_rad = 54.0 if e.get("is_boss") else 42.0
                    if float(np.linalg.norm(e["pos"] - closest)) <= hit_rad:
                        if e.get("is_boss") and self.boss_shield_active:
                            # Boss Armor Shield deflects fire while armoring escort jets remain alive!
                            self.hit_marker_timer = 0.16
                            for _ in range(4):
                                effects.particles.append({
                                    "kind": "fire",
                                    "pos": e["pos"].copy(),
                                    "vel": np.array([random.uniform(-22, 22), random.uniform(-12, 18), random.uniform(-22, 22)], dtype=np.float32),
                                    "size": random.uniform(2.0, 3.8), "grow": 3.0,
                                    "life": 0.28, "max_life": 0.28,
                                    "color": (0.35, 3.2, 4.0), "grav": 0.0, "neon": True, "alpha": 0.92,
                                })
                            self.status_alert = f"BOSS SHIELD ACTIVE! DESTROY {self.boss_escorts_alive} ARMORING ESCORTS FIRST!"
                            self.status_alert_timer = 2.6
                            hit_done = True
                            break

                        if e.get("is_boss"):
                            # Heavy-armor Boss Jet: capped damage rate (0.085s min tick) & 16 HP/hit so stacked
                            # multi-bullet bursts or high-dt spikes can NEVER instant-melt the boss!
                            if getattr(self, "_boss_hit_cd", 0.0) > 0.0:
                                hit_done = True
                                break
                            self._boss_hit_cd = 0.085
                            e["hp"] -= 16.0
                            self.boss_hp = max(0.0, float(e["hp"]))
                            if not getattr(self, "_boss_half_announced", False) and self.boss_hp <= self.boss_max_hp * 0.5:
                                self._boss_half_announced = True
                                self.status_alert = "BOSS ARMOR AT 50% — KEEP PRESSING THE ATTACK!"
                                self.status_alert_timer = 4.2
                        else:
                            e["hp"] -= 34.0
                        self.hit_marker_timer = 0.25
                        # Sparks/fire burst on hit
                        for _ in range(4):
                            effects.particles.append({
                                "kind": "fire",
                                "pos": e["pos"].copy(),
                                "vel": np.array([random.uniform(-16, 16), random.uniform(-8, 16), random.uniform(-16, 16)], dtype=np.float32),
                                "size": random.uniform(1.6, 3.2), "grow": 2.5,
                                "life": 0.35, "max_life": 0.35,
                                "color": (4.0, 2.5, 0.45), "grav": -4.0, "neon": True, "alpha": 0.95,
                            })
                        if e["hp"] <= 0.0:
                            e["hp"] = 0.0
                            if e.get("is_boss"):
                                self.boss_hp = 0.0
                                self.kills += 1
                                self.score += 2500
                                out["boss_defeated"] = True
                                out["boss_pos"] = e["pos"].copy()
                                out["boss_yaw"] = float(e["yaw"])
                                e["state"] = "FALLING"
                                e["fall_time"] = 0.0
                                self.status_alert = "BOSS JET CRIPPLED! INCOMING HOSTILE MISSILE!"
                                self.status_alert_timer = 4.5
                            else:
                                e["state"] = "FALLING"
                                e["fall_time"] = 0.0
                                e["climb_rate"] = -14.0
                                self.kills += 1
                                self.score += 500
                                self.status_alert = f"SPLASH ONE! {e['callsign']} GOING DOWN IN FLAMES! (+500)"
                                self.status_alert_timer = 4.0
                        hit_done = True
                        break

                if not hit_done:
                    for tk in self.tanks:
                        if not tk["alive"]:
                            continue
                        if float(np.linalg.norm(tk["pos"] + np.array([0.0, 3.0, 0.0], dtype=np.float32) - p_new)) <= 24.0:
                            tk["hp"] -= 35.0
                            self.hit_marker_timer = 0.25
                            if tk["hp"] <= 0.0:
                                tk["alive"] = False
                                self.ground_kills += 1
                                self.score += 200
                                effects.spawn_explosion(tk["pos"] + np.array([0.0, 3.0, 0.0], dtype=np.float32))
                                out["explosion_dists"].append(float(np.linalg.norm(tk["pos"] - player_pos)))
                                self.status_alert = "ENEMY ARMORED TANK DESTROYED! (+200)"
                                self.status_alert_timer = 3.2
                            hit_done = True
                            break

                if not hit_done:
                    for site in self.ground_sites:
                        if not site["alive"]:
                            continue
                        if float(np.linalg.norm(site["pos"] - p_new)) <= 26.0:
                            site["hp"] -= 25.0
                            self.hit_marker_timer = 0.22
                            if site["hp"] <= 0.0:
                                site["alive"] = False
                                self.ground_kills += 1
                                self.score += 250
                                effects.spawn_explosion(site["pos"])
                                out["explosion_dists"].append(float(np.linalg.norm(site["pos"] - player_pos)))
                                self.status_alert = "GROUND AA BATTERY DESTROYED! (+250)"
                                self.status_alert_timer = 3.5
                            hit_done = True
                            break
            elif pr["owner"] == "enemy":
                # Hostile tracer hitting player F-15 (balanced damage for fun, winnable combat)
                if player_alive and float(np.linalg.norm(player_pos - p_new)) <= 14.5:
                    self.player_hp = max(0.0, self.player_hp - 4.0)
                    self.damage_flash = 0.88
                    effects.trigger_shake(0.38, 1.35)
                    self.status_alert = f"WARNING: UNDER ENEMY FIRE! HULL {int(self.player_hp)}%"
                    self.status_alert_timer = 2.6
                    if self.player_hp <= 0.0:
                        out["player_killed"] = True
                    hit_done = True

            if not hit_done:
                next_projs.append(pr)

        self.projectiles = next_projs[-240:]

        # 4) Advance Moving Ground Tanks & Fighting Infantry Squads (cannon shells, muzzle flashes & crossfire!)
        for tk in self.tanks:
            if tk["muzzle_t"] > 0.0:
                tk["muzzle_t"] = max(0.0, tk["muzzle_t"] - dt)
            tp = tk["pos"]
            if not tk["alive"]:
                # Destroyed tank wreck emits persistent dark battlefield smoke!
                tk["smoke_cd"] -= dt
                if tk["smoke_cd"] <= 0.0 and float(np.linalg.norm(tp - player_pos)) < 2800.0:
                    tk["smoke_cd"] = random.uniform(0.18, 0.36)
                    effects.particles.append({
                        "kind": "smoke",
                        "pos": tp + np.array([random.uniform(-2, 2), 3.5, random.uniform(-2, 2)], dtype=np.float32),
                        "vel": np.array([random.uniform(-1.5, 1.5), random.uniform(6.0, 12.0), random.uniform(-1.5, 1.5)], dtype=np.float32),
                        "size": random.uniform(3.2, 5.8), "grow": 4.5,
                        "life": 1.6, "max_life": 1.6,
                        "color": (0.11, 0.11, 0.12), "grav": 1.0, "neon": False, "alpha": 0.56,
                    })
                continue

            nx = float(tp[0]) + math.sin(tk["yaw"]) * tk["speed"] * dt
            nz = float(tp[2]) + math.cos(tk["yaw"]) * tk["speed"] * dt
            geo_n = evaluate_world_point(nx, nz)
            if geo_n["water_mask"] < 0.04 and not is_water_or_nile(nx, nz, water_thresh=0.05, nile_pad=140.0, pad_r=28.0) and math.hypot(nx - float(self.theater_center[0]), nz - float(self.theater_center[1])) < 1650.0:
                tp[0] = nx
                tp[2] = nz
                tp[1] = max(geo_n["land_height"], 0.0)
            else:
                tk["yaw"] = wrap_angle(tk["yaw"] + math.pi * 0.78)

            tk["turret_yaw"] = wrap_angle(tk["yaw"] + math.sin(sim_time * 0.45 + tk["side"] * 2.0) * 0.55)
            tk["fire_cd"] -= dt
            if tk["fire_cd"] <= 0.0:
                tk["fire_cd"] = random.uniform(2.2, 5.0)
                tk["muzzle_t"] = 0.22
                ty = tk["turret_yaw"]
                dir_t = np.array([math.sin(ty), random.uniform(0.06, 0.18), math.cos(ty)], dtype=np.float32)
                dir_t /= max(float(np.linalg.norm(dir_t)), 1e-5)
                muzzle_p = tp + np.array([math.sin(ty) * 7.5, 4.4, math.cos(ty) * 7.5], dtype=np.float32)
                self.projectiles.append({
                    "pos": muzzle_p,
                    "vel": (dir_t * 285.0).astype(np.float32),
                    "owner": "ground",
                    "life": 2.2,
                    "color": (4.0, 2.2, 0.45) if tk["side"] == 0 else (4.0, 0.55, 0.20),
                    "scale": (0.65, 0.65, 11.0),
                })
                if float(np.linalg.norm(tp - player_pos)) < 2600.0:
                    effects.particles.append({
                        "kind": "fire",
                        "pos": muzzle_p.copy(),
                        "vel": (dir_t * 14.0 + np.array([0.0, 4.0, 0.0], dtype=np.float32)).astype(np.float32),
                        "size": 3.4, "grow": 6.5, "life": 0.28, "max_life": 0.28,
                        "color": (4.0, 2.2, 0.45), "grav": -1.0, "neon": True, "alpha": 0.95,
                    })

        for sol in self.soldiers:
            if sol["muzzle_t"] > 0.0:
                sol["muzzle_t"] = max(0.0, sol["muzzle_t"] - dt)
            sp_s = sol["pos"]
            step_x = float(sp_s[0]) + math.sin(sol["yaw"]) * sol["speed"] * dt
            step_z = float(sp_s[2]) + math.cos(sol["yaw"]) * sol["speed"] * dt
            geo_s = evaluate_world_point(step_x, step_z)
            if geo_s["water_mask"] < 0.25 and math.hypot(step_x - float(self.theater_center[0]), step_z - float(self.theater_center[1])) < 1450.0:
                sp_s[0] = step_x
                sp_s[2] = step_z
                sp_s[1] = max(geo_s["land_height"], 0.0)
            else:
                sol["yaw"] = wrap_angle(sol["yaw"] + math.pi * 0.85)
            sol["fire_cd"] -= dt
            if sol["fire_cd"] <= 0.0:
                sol["fire_cd"] = random.uniform(0.55, 2.10)
                sol["muzzle_t"] = 0.14
                if len(self.projectiles) < 220:
                    sy_a = sol["yaw"] + random.uniform(-0.18, 0.18)
                    v_bul = np.array([math.sin(sy_a) * 210.0, random.uniform(2.0, 14.0), math.cos(sy_a) * 210.0], dtype=np.float32)
                    self.projectiles.append({
                        "pos": sp_s + np.array([0.0, 2.4, 0.0], dtype=np.float32),
                        "vel": v_bul,
                        "owner": "ground",
                        "life": 1.15,
                        "color": (3.8, 3.0, 0.65) if sol["side"] == 0 else (4.0, 0.40, 0.25),
                        "scale": (0.28, 0.28, 6.2),
                    })

        return out

    def render(self, program: moderngl.Program, dummy_tex, f15_parts: list, unit_box_vao):
        """Renders all RED hostile enemy fighter jets, falling bombs, and glowing 3D cannon/AA tracers."""
        if not self.active:
            return
        from assets import render_parts

        # 1) Render Enemy Fighter Jets in distinct bright CRIMSON/RED hostile livery!
        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 0.0
        program["u_cloud_mode"].value = 0.0
        program["u_neon_mode"].value = 0.0
        program["u_alpha"].value = 1.0
        program["u_glass_boost"].value = 0.0
        program["u_metallic_boost"].value = 0.35

        enemy_red = (0.86, 0.11, 0.11)
        boss_crimson = (0.58, 0.06, 0.14)
        escort_amber = (0.94, 0.32, 0.10)
        for e in self.enemies:
            is_b = bool(e.get("is_boss"))
            is_esc = bool(e.get("is_escort"))
            sc = 1.48 if is_b else 1.0
            m_e = plane_model(e["pos"], e["yaw"], e["pitch"], e["roll"], nose_fix_yaw=F15_NOSE_FIX_YAW)
            if is_b:
                m_e = m_e @ mat4_scale(sc, sc, sc)
            livery = boss_crimson if is_b else (escort_amber if is_esc else enemy_red)
            program["u_model"].write(m_e.T.tobytes())
            if f15_parts:
                render_parts(program, dummy_tex, f15_parts, color_override=livery)
            else:
                program["u_use_tex"].value = 0.0
                program["u_use_rough_tex"].value = 0.0
                program["u_color"].value = livery
                program["u_model"].write((m_e @ mat4_scale(14.0, 2.6, 18.0)).T.tobytes())
                unit_box_vao.render()

            # Glowing hostile engine nozzles & cyan Boss Armor Shield halo when escorts are still alive!
            program["u_neon_mode"].value = 1.0
            program["u_use_tex"].value = 0.0
            program["u_use_rough_tex"].value = 0.0
            m_raw = plane_model(e["pos"], e["yaw"], e["pitch"], e["roll"], nose_fix_yaw=0.0)
            program["u_color"].value = (0.40, 3.2, 4.0) if (is_b and self.boss_shield_active) else ((4.0, 0.25, 0.14) if e["state"] == "ALIVE" else (4.0, 1.4, 0.2))
            for sx in (-1.35 * sc, 1.35 * sc):
                m_noz = m_raw @ mat4_translate(sx, -0.1, -9.8 * sc) @ mat4_scale(0.95 * sc, 0.95 * sc, 5.2 * sc)
                program["u_model"].write(m_noz.T.tobytes())
                unit_box_vao.render()
            if is_b and self.boss_shield_active:
                program["u_color"].value = (0.28, 2.8, 4.0)
                for ang_sh in (0.0, 1.05, 2.09):
                    m_sh = m_raw @ mat4_rot_y(ang_sh) @ mat4_scale(28.0, 0.75, 0.75)
                    program["u_model"].write(m_sh.T.tobytes())
                    unit_box_vao.render()
            program["u_neon_mode"].value = 0.0

        # 2) Render Falling Aerial Bombs / Artillery Shells with glowing red fins
        if self.bombs:
            program["u_use_tex"].value = 0.0
            program["u_use_rough_tex"].value = 0.0
            for b in self.bombs:
                bp = b["pos"]
                m_b = mat4_translate(float(bp[0]), float(bp[1]), float(bp[2])) @ mat4_scale(1.6, 4.8, 1.6)
                program["u_neon_mode"].value = 0.0
                program["u_color"].value = (0.16, 0.16, 0.18)
                program["u_model"].write(m_b.T.tobytes())
                unit_box_vao.render()
                program["u_neon_mode"].value = 1.0
                program["u_color"].value = (4.0, 0.45, 0.14)
                m_tip = mat4_translate(float(bp[0]), float(bp[1]) + 2.8, float(bp[2])) @ mat4_scale(2.2, 1.2, 2.2)
                program["u_model"].write(m_tip.T.tobytes())
                unit_box_vao.render()
            program["u_neon_mode"].value = 0.0

        # 3) Render High-Speed 3D Cannon & Anti-Aircraft Tracer Streaks
        if self.projectiles:
            program["u_neon_mode"].value = 1.0
            program["u_use_tex"].value = 0.0
            program["u_use_rough_tex"].value = 0.0
            program["u_glass_boost"].value = 0.0
            program["u_metallic_boost"].value = 0.0
            for pr in self.projectiles:
                v = pr["vel"]
                horiz = max(math.hypot(float(v[0]), float(v[2])), 1e-4)
                tyaw = math.atan2(float(v[0]), float(v[2]))
                tpitch = -math.atan2(float(v[1]), horiz)
                sx, sy, sz = pr["scale"]
                m_pr = (
                    mat4_translate(float(pr["pos"][0]), float(pr["pos"][1]), float(pr["pos"][2]))
                    @ mat4_rot_y(tyaw)
                    @ mat4_rot_x(tpitch)
                    @ mat4_scale(sx, sy, sz)
                )
                program["u_color"].value = pr["color"]
                program["u_model"].write(m_pr.T.tobytes())
                unit_box_vao.render()
            program["u_neon_mode"].value = 0.0

        # 4) Render Moving 3D Armored Ground Tanks (hull, dark treads, rotating turret, long gun barrel & muzzle flash!)
        if self.tanks:
            program["u_use_tex"].value = 0.0
            program["u_use_rough_tex"].value = 0.0
            program["u_glass_boost"].value = 0.0
            program["u_metallic_boost"].value = 0.22
            for tk in self.tanks:
                tp = tk["pos"]
                base_m = mat4_translate(float(tp[0]), float(tp[1]), float(tp[2])) @ mat4_rot_y(tk["yaw"])
                if tk["alive"]:
                    hull_col = (0.72, 0.62, 0.40) if tk["side"] == 0 else (0.34, 0.39, 0.28)
                    tur_col = (0.64, 0.54, 0.35) if tk["side"] == 0 else (0.28, 0.33, 0.24)
                else:
                    hull_col = (0.14, 0.13, 0.13)
                    tur_col = (0.10, 0.10, 0.11)
                program["u_neon_mode"].value = 0.0
                # Armored tank hull
                program["u_color"].value = hull_col
                program["u_model"].write((base_m @ mat4_translate(0.0, 2.0, 0.0) @ mat4_scale(6.8, 2.4, 11.2)).T.tobytes())
                unit_box_vao.render()
                # Left & right armored treads
                program["u_color"].value = (0.14, 0.14, 0.15)
                for sx_t in (-3.2, 3.2):
                    program["u_model"].write((base_m @ mat4_translate(sx_t, 1.1, 0.0) @ mat4_scale(1.3, 2.0, 11.8)).T.tobytes())
                    unit_box_vao.render()
                # Rotating sloped turret + long main cannon barrel
                tur_m = mat4_translate(float(tp[0]), float(tp[1]) + 4.0, float(tp[2])) @ mat4_rot_y(tk["turret_yaw"])
                program["u_color"].value = tur_col
                program["u_model"].write((tur_m @ mat4_scale(4.6, 2.1, 5.8)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (0.20, 0.21, 0.22)
                program["u_model"].write((tur_m @ mat4_translate(0.0, 0.2, 5.4) @ mat4_scale(0.65, 0.65, 7.6)).T.tobytes())
                unit_box_vao.render()
                # Bright tank cannon muzzle flash when firing!
                if tk["alive"] and tk["muzzle_t"] > 0.0:
                    program["u_neon_mode"].value = 1.0
                    program["u_color"].value = (4.0, 2.4, 0.55)
                    program["u_model"].write((tur_m @ mat4_translate(0.0, 0.2, 9.8) @ mat4_scale(2.8, 2.8, 4.2)).T.tobytes())
                    unit_box_vao.render()
                    program["u_neon_mode"].value = 0.0

        # 5) Render Ground Fighting Infantry / Soldiers (opposing squads + rifle muzzle flashes!)
        if self.soldiers:
            program["u_use_tex"].value = 0.0
            program["u_use_rough_tex"].value = 0.0
            program["u_glass_boost"].value = 0.0
            program["u_metallic_boost"].value = 0.0
            for sol in self.soldiers:
                sp_s = sol["pos"]
                sm = mat4_translate(float(sp_s[0]), float(sp_s[1]), float(sp_s[2])) @ mat4_rot_y(sol["yaw"])
                uni_col = (0.76, 0.66, 0.44) if sol["side"] == 0 else (0.28, 0.36, 0.24)
                helm_col = (0.58, 0.50, 0.34) if sol["side"] == 0 else (0.20, 0.26, 0.18)
                program["u_neon_mode"].value = 0.0
                # Soldier torso & legs silhouette (scaled slightly so clearly visible from low-pass F-15!)
                program["u_color"].value = uni_col
                program["u_model"].write((sm @ mat4_translate(0.0, 1.5, 0.0) @ mat4_scale(1.25, 2.6, 0.85)).T.tobytes())
                unit_box_vao.render()
                # Helmet
                program["u_color"].value = helm_col
                program["u_model"].write((sm @ mat4_translate(0.0, 3.2, 0.0) @ mat4_scale(0.88, 0.88, 0.88)).T.tobytes())
                unit_box_vao.render()
                # Rifle barrel
                program["u_color"].value = (0.14, 0.14, 0.16)
                program["u_model"].write((sm @ mat4_translate(0.35, 2.1, 1.1) @ mat4_scale(0.24, 0.24, 2.1)).T.tobytes())
                unit_box_vao.render()
                # Flickering rifle muzzle flash!
                if sol["muzzle_t"] > 0.0:
                    program["u_neon_mode"].value = 1.0
                    program["u_color"].value = (4.0, 2.8, 0.65)
                    program["u_model"].write((sm @ mat4_translate(0.35, 2.1, 2.4) @ mat4_scale(0.95, 0.95, 1.5)).T.tobytes())
                    unit_box_vao.render()
                    program["u_neon_mode"].value = 0.0


class RunwayEmergencyVehicles:
    """
    Renders 3D emergency response vehicles (Fire Trucks, Ambulances, and Police Interceptors)
    with flashing red/blue/amber emergency lightbars parked safely along BOTH sides of the
    target landing runway (x = ax ± 56m, strictly clear of the ±28m touchdown strip!) during
    Story Mode Act 2 ("Emergency Touchdown on Fire") and Cutscene 3 ("Medal of Valor").
    """

    def __init__(self):
        # (kind, side_sign, z_offset_from_center, yaw_face_runway)
        self.slots = [
            ("fire",      -1.0, -340.0,  math.pi * 0.38),
            ("police",     1.0, -310.0, -math.pi * 0.36),
            ("ambulance", -1.0, -180.0,  math.pi * 0.44),
            ("fire",       1.0, -140.0, -math.pi * 0.42),
            ("police",    -1.0,  -30.0,  math.pi * 0.48),
            ("ambulance",  1.0,   10.0, -math.pi * 0.46),
            ("fire",      -1.0,  140.0,  math.pi * 0.44),
            ("police",     1.0,  180.0, -math.pi * 0.40),
            ("ambulance", -1.0,  300.0,  math.pi * 0.36),
            ("fire",       1.0,  330.0, -math.pi * 0.38),
            ("police",    -1.0,  430.0,  math.pi * 0.32),
            ("ambulance",  1.0,  450.0, -math.pi * 0.32),
        ]

    def render(self, program: moderngl.Program, unit_box_vao, sim_time: float, anchor_xz: tuple[float, float]):
        ax, az = float(anchor_xz[0]), float(anchor_xz[1])
        program["u_sky_mode"].value = 0.0
        program["u_ground_mode"].value = 0.0
        program["u_cloud_mode"].value = 0.0
        program["u_use_tex"].value = 0.0
        program["u_use_rough_tex"].value = 0.0
        program["u_alpha"].value = 1.0
        program["u_glass_boost"].value = 0.15
        program["u_metallic_boost"].value = 0.25

        for idx, (kind, side, z_off, yaw_v) in enumerate(self.slots):
            vx = ax + side * 56.0
            vz = az + z_off
            vm = mat4_translate(vx, 0.0, vz) @ mat4_rot_y(yaw_v)
            flash_a = ((int(sim_time * 8.5) + idx) % 2) == 0

            program["u_neon_mode"].value = 0.0
            if kind == "fire":
                # Heavy Crimson Fire Truck + silver water tank & roof ladder
                program["u_color"].value = (0.86, 0.10, 0.08)
                program["u_model"].write((vm @ mat4_translate(0.0, 2.0, 0.0) @ mat4_scale(3.6, 3.2, 11.2)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (0.84, 0.86, 0.90)
                program["u_model"].write((vm @ mat4_translate(0.0, 3.85, -1.2) @ mat4_scale(1.4, 0.65, 8.2)).T.tobytes())
                unit_box_vao.render()
                # Flashing red / amber roof beacons
                program["u_neon_mode"].value = 1.0
                program["u_color"].value = (4.0, 0.18, 0.12) if flash_a else (4.0, 2.35, 0.25)
                program["u_model"].write((vm @ mat4_translate(-1.1, 3.9, 4.2) @ mat4_scale(1.0, 0.7, 0.8)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (4.0, 2.35, 0.25) if flash_a else (4.0, 0.18, 0.12)
                program["u_model"].write((vm @ mat4_translate(1.1, 3.9, 4.2) @ mat4_scale(1.0, 0.7, 0.8)).T.tobytes())
                unit_box_vao.render()
            elif kind == "ambulance":
                # White Ambulance box van with red emergency stripe
                program["u_color"].value = (0.94, 0.95, 0.97)
                program["u_model"].write((vm @ mat4_translate(0.0, 1.8, 0.0) @ mat4_scale(3.0, 2.9, 7.8)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (0.90, 0.12, 0.12)
                program["u_model"].write((vm @ mat4_translate(0.0, 1.9, -0.4) @ mat4_scale(3.08, 0.55, 6.4)).T.tobytes())
                unit_box_vao.render()
                program["u_neon_mode"].value = 1.0
                program["u_color"].value = (4.0, 0.16, 0.16) if flash_a else (3.6, 3.8, 4.0)
                program["u_model"].write((vm @ mat4_translate(-0.9, 3.45, 2.5) @ mat4_scale(0.85, 0.6, 0.75)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (3.6, 3.8, 4.0) if flash_a else (4.0, 0.16, 0.16)
                program["u_model"].write((vm @ mat4_translate(0.9, 3.45, 2.5) @ mat4_scale(0.85, 0.6, 0.75)).T.tobytes())
                unit_box_vao.render()
            else:
                # Black & White Police Interceptor with alternating red / blue lightbar!
                program["u_color"].value = (0.10, 0.12, 0.16)
                program["u_model"].write((vm @ mat4_translate(0.0, 1.0, 0.0) @ mat4_scale(2.5, 1.45, 6.2)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (0.94, 0.95, 0.98)
                program["u_model"].write((vm @ mat4_translate(0.0, 1.9, -0.2) @ mat4_scale(2.25, 0.95, 3.0)).T.tobytes())
                unit_box_vao.render()
                program["u_neon_mode"].value = 1.0
                program["u_color"].value = (4.0, 0.14, 0.18) if flash_a else (0.16, 0.85, 4.0)
                program["u_model"].write((vm @ mat4_translate(-0.75, 2.55, -0.1) @ mat4_scale(0.95, 0.55, 0.65)).T.tobytes())
                unit_box_vao.render()
                program["u_color"].value = (0.16, 0.85, 4.0) if flash_a else (4.0, 0.14, 0.18)
                program["u_model"].write((vm @ mat4_translate(0.75, 2.55, -0.1) @ mat4_scale(0.95, 0.55, 0.65)).T.tobytes())
                unit_box_vao.render()

            # Headlights facing runway
            program["u_color"].value = (3.8, 3.6, 2.8)
            z_hd = 5.65 if kind == "fire" else (3.95 if kind == "ambulance" else 3.15)
            for hx in (-0.85, 0.85):
                program["u_model"].write((vm @ mat4_translate(hx, 1.0, z_hd) @ mat4_scale(0.45, 0.35, 0.25)).T.tobytes())
                unit_box_vao.render()
        program["u_neon_mode"].value = 0.0
