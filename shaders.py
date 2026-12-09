SHADOW_VERTEX_SHADER = """
#version 330

in vec3 in_position;

uniform mat4 u_model;
uniform mat4 u_light_vp;

void main() {
    gl_Position = u_light_vp * u_model * vec4(in_position, 1.0);
}
"""

SHADOW_FRAGMENT_SHADER = """
#version 330

void main() {
}
"""

VERTEX_SHADER = """
#version 330

const int MAX_AIRPORTS = 36;

in vec3 in_position;
in vec3 in_normal;
in vec2 in_texcoord;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_vp;
uniform int u_num_airports;
uniform vec2 u_airport_xz[MAX_AIRPORTS];
uniform vec2 u_city_xz[MAX_AIRPORTS];
uniform float u_airport_rwy_len[MAX_AIRPORTS];
uniform float u_time;
uniform float u_cloud_speed;
uniform float u_ground_mode;
uniform float u_cloud_mode;
uniform float u_runway_light_mode;
uniform float u_cloud_alt;
uniform float u_terrain_scale;
uniform float u_mountain_height;
uniform float u_wave_amp;
uniform vec3 u_cam_pos;
uniform vec3 u_plane_pos;
uniform float u_plane_alt;
uniform sampler2D u_world_map;

out vec3 v_normal;
out vec3 v_world_pos;
out vec2 v_texcoord;
out vec4 v_light_pos;
out float v_terrain_h;
out float v_water_mask;
out float v_wave_crest;
out float v_sea_channel;
out float v_hub_mask;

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

float raw_land_height(vec2 xz, out float sea_out, out float air_flat_out, out float city_flat_out) {
    float hub_land = 0.0;
    compute_all_hub_masks(xz, air_flat_out, city_flat_out, hub_land);
    float keep_flat = clamp(max(air_flat_out, city_flat_out), 0.0, 1.0);

    vec4 atlas = texture(u_world_map, xz_to_earth_uv(xz));
    float land_raw = atlas.r;
    float range_env = atlas.g;

    sea_out = (1.0 - smoothstep(0.32, 0.56, land_raw)) * (1.0 - hub_land);
    if (keep_flat > 0.999) {
        sea_out = 0.0;
        return 0.0;
    }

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

    float land_h = mix(max(rolling, 1.2) + mtn_h, -44.0, sea_out);
    return land_h * (1.0 - keep_flat);
}

float ocean_wave_height(vec2 xz, float t, out float crest_out) {
    // 4 cross-directional Gerstner-style steepened ocean swells
    float p1 = dot(xz, vec2(0.022, 0.013)) + t * 1.55;
    float p2 = dot(xz, vec2(-0.036, 0.027)) - t * 1.92 + 1.3;
    float p3 = dot(xz, vec2(0.014, -0.041)) + t * 1.38 + 2.6;
    float p4 = dot(xz, vec2(0.058, 0.044)) - t * 2.45 + 0.7;

    float g1 = pow(sin(p1) * 0.5 + 0.5, 1.55) * 2.0 - 1.0;
    float g2 = pow(sin(p2) * 0.5 + 0.5, 1.45) * 2.0 - 1.0;
    float g3 = pow(sin(p3) * 0.5 + 0.5, 1.35) * 2.0 - 1.0;
    float g4 = sin(p4);
    float raw_w = g1 * 0.42 + g2 * 0.30 + g3 * 0.18 + g4 * 0.10;

    // Plane-to-water low-altitude jet/rotor downwash concentric ripple displacement
    float wake_disp = 0.0;
    if (u_plane_alt < 120.0) {
        float wake_env = smoothstep(120.0, 6.0, u_plane_alt);
        float d_w = length(xz - u_plane_pos.xz);
        float ring = sin(d_w * 0.36 - t * 11.0) * exp(-d_w * 0.018) * smoothstep(3.0, 14.0, d_w);
        float depression = -0.65 * exp(-d_w * d_w * 0.0022);
        wake_disp = (ring * 1.45 + depression) * wake_env;
    }

    crest_out = clamp(raw_w * 0.5 + 0.5, 0.0, 1.0);
    return raw_w * u_wave_amp + wake_disp;
}

float eval_final_terrain_y(vec2 xz, out float w_mask_out, out float crest_out, out float sea_out, out float hub_mask_out) {
    float air_flat = 0.0;
    float city_flat = 0.0;
    float sea_level = -12.0;
    float land_h = raw_land_height(xz, sea_out, air_flat, city_flat);
    hub_mask_out = clamp(max(air_flat, city_flat), 0.0, 1.0);

    float submerged = max(0.0, sea_level - land_h);
    w_mask_out = smoothstep(0.0, 5.0, submerged) * (1.0 - hub_mask_out);

    float waves = ocean_wave_height(xz, u_time, crest_out) * w_mask_out;
    float final_y = max(land_h, sea_level) + waves;
    final_y = mix(final_y, -0.14, city_flat * (1.0 - air_flat));
    final_y *= (1.0 - air_flat);
    return final_y;
}

void main() {
    vec3 local_pos = in_position;
    vec3 local_norm = in_normal;
    float h_out = 0.0;
    float w_mask = 0.0;
    float crest_out = 0.5;
    float sea_ch = 0.0;
    float hub_m = 0.0;

    if (u_runway_light_mode > 0.5) {
        // Distance-adaptive optical starburst sizing anchored strictly at light center `in_normal`
        // (with bottom clamped >= +0.04m above runway asphalt so low grazing views NEVER clip!)
        vec3 lc = in_normal;
        vec3 loff = in_position - lc;
        float cam_d = length(u_cam_pos - lc);
        float d_scale = clamp(1.0 + cam_d * 0.0020, 1.0, 3.65);
        float vy_off = loff.y * min(d_scale, 1.45);
        local_pos = vec3(lc.x + loff.x * d_scale, max(lc.y + vy_off, 0.04), lc.z + loff.z * d_scale);
        local_norm = vec3(0.0, 1.0, 0.0);
    } else if (u_cloud_mode > 0.5) {
        vec2 wp_xz = (u_model * vec4(in_position, 1.0)).xz;
        float puff = fbm3(wp_xz * 0.00075 + vec2(u_time * 0.010, -u_time * 0.006) * u_cloud_speed);
        local_pos.y = u_cloud_alt + (puff - 0.5) * 44.0;
        local_norm = vec3(0.0, 1.0, 0.0);
    } else if (u_ground_mode > 0.5) {
        vec2 xz = (u_model * vec4(in_position, 1.0)).xz;
        float final_y = eval_final_terrain_y(xz, w_mask, crest_out, sea_ch, hub_m);
        local_pos.y = final_y;
        h_out = final_y;

        float eps = 28.0;
        float dw, dc, ds, dh;
        float hx = eval_final_terrain_y(xz + vec2(eps, 0.0), dw, dc, ds, dh);
        float hz = eval_final_terrain_y(xz + vec2(0.0, eps), dw, dc, ds, dh);
        local_norm = normalize(vec3(final_y - hx, eps, final_y - hz));
    }

    vec4 wp = u_model * vec4(local_pos, 1.0);
    v_world_pos = wp.xyz;
    v_terrain_h = h_out;
    v_water_mask = w_mask;
    v_wave_crest = crest_out;
    v_sea_channel = sea_ch;
    v_hub_mask = hub_m;
    v_normal = normalize(mat3(transpose(inverse(u_model))) * local_norm);
    v_texcoord = in_texcoord;
    v_light_pos = u_light_vp * wp;
    vec4 clip_p = u_proj * u_view * wp;
    if (u_runway_light_mode > 0.5) {
        // Subtle clip-space depth bias prevents mid-runway asphalt depth occlusion at grazing angles
        // while keeping proper depth-testing behind aircraft & airport buildings!
        clip_p.z -= 0.00045 * clip_p.w;
    }
    gl_Position = clip_p;
}
"""

FRAGMENT_SHADER = """
#version 330

const int MAX_AIRPORTS = 36;

in vec3 v_normal;
in vec3 v_world_pos;
in vec2 v_texcoord;
in vec4 v_light_pos;
in float v_terrain_h;
in float v_water_mask;
in float v_wave_crest;
in float v_sea_channel;
in float v_hub_mask;

uniform vec3 u_color;
uniform vec3 u_light_dir;
uniform vec3 u_moon_dir;
uniform vec3 u_cam_pos;
uniform int u_num_airports;
uniform vec2 u_airport_xz[MAX_AIRPORTS];
uniform vec2 u_city_xz[MAX_AIRPORTS];
uniform float u_airport_rwy_len[MAX_AIRPORTS];
uniform float u_time;
uniform float u_cloud_speed;
uniform float u_night_factor;
uniform float u_twilight_factor;
uniform float u_weather_haze;
uniform float u_fog_density;
uniform float u_storm_dark;
uniform float u_wetness;
uniform float u_lightning_flash;
uniform float u_cloud_cover;
uniform float u_sun_dim;
uniform float u_underwater_factor;
uniform vec3 u_flash_pos;
uniform float u_flash_intensity;
uniform float u_ground_mode;
uniform float u_sky_mode;
uniform float u_cloud_mode;
uniform float u_light_beacon_mode;
uniform float u_neon_mode;
uniform float u_use_tex;
uniform float u_use_rough_tex;
uniform float u_glass_boost;
uniform float u_metallic_boost;
uniform float u_alpha;
uniform float u_exposure;
uniform float u_terrain_scale;
uniform float u_mountain_height;
uniform float u_wave_amp;
uniform vec3 u_plane_pos;
uniform float u_plane_alt;
uniform sampler2D u_tex;
uniform sampler2D u_rough_tex;
uniform sampler2DShadow u_shadow_map;
uniform sampler2D u_world_map;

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

vec2 hash22(vec2 p) {
    p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
    return fract(sin(p) * 43758.5453);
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

float fbm(vec2 p) {
    float val = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; i++) {
        val += amp * noise2(p);
        p = rot * p * 2.03 + vec2(11.3, 7.9);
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

void compute_earth_climate(vec2 xz, out float snow_climate, out float desert_w, out float forest_w, out float tropical_w, out float lat_out) {
    float lon = 31.4 + xz.x / 780.0;
    float lat = 30.1 - xz.y / 840.0;
    lat_out = lat;

    vec4 atlas = texture(u_world_map, xz_to_earth_uv(xz));
    desert_w = atlas.b;
    forest_w = atlas.a;

    float polar = smoothstep(61.0, 70.0, abs(lat));
    float russia_boost = smoothstep(22.0, 34.0, lon) * smoothstep(51.5, 58.0, lat);
    float canada_boost = (1.0 - smoothstep(-145.0, -55.0, lon) * 0.15) * smoothstep(54.0, 62.0, lat);
    snow_climate = clamp(max(polar, max(russia_boost * 0.96, canada_boost * 0.78)), 0.0, 1.0);
    tropical_w = (1.0 - smoothstep(10.0, 24.0, abs(lat))) * clamp(forest_w * 1.15, 0.0, 1.0);
}

vec3 get_sun_tint() {
    float sun_h = clamp(u_light_dir.y, -0.25, 1.0);
    float low_sun = 1.0 - smoothstep(-0.06, 0.30, sun_h);
    vec3 day_sun = vec3(0.98, 0.95, 0.90);
    vec3 golden_sun = vec3(1.06, 0.62, 0.32);
    vec3 tint = mix(day_sun, golden_sun, low_sun);
    return mix(tint, vec3(0.82, 0.86, 0.92), clamp(u_weather_haze * 0.50 + u_storm_dark * 0.35, 0.0, 0.85));
}

float gerstner_detail_h(vec2 p, float t) {
    float w1 = pow(sin(dot(p, vec2(0.044, 0.028)) + t * 1.85) * 0.5 + 0.5, 1.5) * 0.48;
    float w2 = pow(cos(dot(p, vec2(-0.074, 0.058)) - t * 2.25) * 0.5 + 0.5, 1.4) * 0.34;
    float w3 = sin(dot(p, vec2(0.115, -0.088)) + t * 2.85) * 0.18;
    float cap = (noise2(p * 0.16 + vec2(t * 0.52, -t * 0.40)) - 0.5) * 0.46;
    float wake = 0.0;
    if (u_plane_alt < 120.0) {
        float wake_env = smoothstep(120.0, 6.0, u_plane_alt);
        float d_w = length(p - u_plane_pos.xz);
        wake = sin(d_w * 0.46 - t * 12.0) * exp(-d_w * 0.017) * wake_env * 1.35;
    }
    return w1 + w2 + w3 + cap + wake;
}

vec3 water_surface_normal(vec2 xz, float t) {
    float eps = 0.36;
    float h0 = gerstner_detail_h(xz, t);
    float hx = gerstner_detail_h(xz + vec2(eps, 0.0), t);
    float hz = gerstner_detail_h(xz + vec2(0.0, eps), t);
    float strength = clamp(0.82 + u_wave_amp * 0.24, 0.65, 2.0);
    return normalize(vec3((h0 - hx) * strength * 2.6, 1.0, (h0 - hz) * strength * 2.6));
}

vec3 nile_river_normal(vec2 xz, float t) {
    // High-definition 3-octave flowing Nile wave normals (matches Mediterranean sea crispness!)
    vec2 flow = vec2(0.0, -t * 2.4);
    vec2 p1 = xz * 1.15 + flow;
    float eps = 0.42;
    float h0 = gerstner_detail_h(p1, t * 1.15) + (noise2(xz * 0.42 + flow * 0.8) - 0.5) * 0.55;
    float hx = gerstner_detail_h(p1 + vec2(eps, 0.0), t * 1.15) + (noise2((xz + vec2(eps, 0.0)) * 0.42 + flow * 0.8) - 0.5) * 0.55;
    float hz = gerstner_detail_h(p1 + vec2(0.0, eps), t * 1.15) + (noise2((xz + vec2(0.0, eps)) * 0.42 + flow * 0.8) - 0.5) * 0.55;
    float strength = 0.82 + u_weather_haze * 0.18;
    return normalize(vec3((h0 - hx) * strength * 3.1, 1.0, (h0 - hz) * strength * 3.1));
}

vec3 render_stars(vec3 dir) {
    if (dir.y <= 0.02 || u_night_factor < 0.02) {
        return vec3(0.0);
    }
    vec2 star_uv = dir.xz / (dir.y + 0.32) * 44.0;
    vec2 cell = floor(star_uv);
    vec2 f = fract(star_uv) - 0.5;
    vec2 rnd = hash22(cell);
    float star_present = step(0.85, rnd.x);
    float dist = length(f - (rnd - 0.5) * 0.45);
    float dot_s = smoothstep(0.09, 0.01, dist) * star_present;
    float twinkle = 0.65 + 0.35 * sin(u_time * (2.2 + rnd.y * 4.0) + rnd.x * 60.0);
    float horizon_fade = smoothstep(0.02, 0.28, dir.y);
    vec3 star_tint = mix(vec3(0.78, 0.88, 1.0), vec3(1.0, 0.92, 0.78), rnd.y);
    return star_tint * dot_s * twinkle * horizon_fade * u_night_factor * (1.0 - u_weather_haze * 0.75) * 1.35;
}

vec3 shade_sky(vec3 dir, vec3 sun_dir) {
    vec3 d = normalize(dir);
    vec3 s = normalize(sun_dir);
    vec3 m = normalize(u_moon_dir);
    float h = clamp(d.y, 0.0, 1.0);

    float cam_snow, cam_des, cam_for, cam_trop, cam_lat;
    compute_earth_climate(u_cam_pos.xz, cam_snow, cam_des, cam_for, cam_trop, cam_lat);

    float day_w = clamp(1.0 - u_night_factor * 0.92 - u_twilight_factor * 0.45, 0.0, 1.0);
    float sunset_w = clamp(u_twilight_factor, 0.0, 1.0);
    float night_w = clamp(u_night_factor, 0.0, 1.0);

    vec3 d_hor = vec3(0.56, 0.69, 0.83);
    d_hor = mix(d_hor, vec3(0.76, 0.68, 0.56), cam_des * 0.42);
    d_hor = mix(d_hor, vec3(0.64, 0.74, 0.86), cam_snow * 0.52);

    vec3 d_mid = mix(vec3(0.15, 0.41, 0.76), vec3(0.22, 0.45, 0.72), cam_snow * 0.45);
    vec3 d_zen = mix(vec3(0.03, 0.13, 0.44), vec3(0.06, 0.17, 0.42), cam_snow * 0.40);

    vec3 day_sky = mix(d_hor, d_mid, smoothstep(0.0, 0.26, h));
    day_sky = mix(day_sky, d_zen, smoothstep(0.22, 0.86, h));

    // Fog / overcast / storm darkening
    vec3 overcast_sky = mix(vec3(0.54, 0.58, 0.64), vec3(0.30, 0.35, 0.42), smoothstep(0.0, 0.75, h));
    day_sky = mix(day_sky, overcast_sky, clamp(u_weather_haze * 0.72 + u_fog_density * 0.30, 0.0, 0.92));
    vec3 storm_sky = mix(vec3(0.14, 0.17, 0.23), vec3(0.05, 0.07, 0.12), smoothstep(0.0, 0.75, h));
    day_sky = mix(day_sky, storm_sky, u_storm_dark * 0.82);

    vec3 s_hor = vec3(0.88, 0.44, 0.22);
    vec3 s_mid = vec3(0.42, 0.24, 0.40);
    vec3 s_zen = vec3(0.06, 0.10, 0.28);
    vec3 sunset_sky = mix(s_hor, s_mid, smoothstep(0.0, 0.26, h));
    sunset_sky = mix(sunset_sky, s_zen, smoothstep(0.22, 0.85, h));
    sunset_sky = mix(sunset_sky, storm_sky, u_storm_dark * 0.72);

    vec3 n_hor = vec3(0.030, 0.058, 0.125);
    vec3 n_mid = vec3(0.012, 0.025, 0.072);
    vec3 n_zen = vec3(0.004, 0.009, 0.026);
    vec3 night_sky = mix(n_hor, n_mid, smoothstep(0.0, 0.25, h));
    night_sky = mix(night_sky, n_zen, smoothstep(0.22, 0.88, h));

    float w_sum = max(day_w + sunset_w + night_w, 1e-4);
    vec3 sky = (day_sky * day_w + sunset_sky * sunset_w + night_sky * night_w) / w_sum;

    float sun_vis = smoothstep(-0.10, 0.14, s.y) * (1.0 - u_storm_dark * 0.85);
    float sun_cos = max(dot(d, s), 0.0);
    float mie_horizon = pow(sun_cos, 3.8) * (1.0 - smoothstep(0.0, 0.42, h)) * 0.22;
    float halo = pow(sun_cos, 11.0) * 0.14 + pow(sun_cos, 160.0) * 0.30;
    float disc = smoothstep(0.9991, 0.99965, sun_cos) * 1.85 * (1.0 - clamp(u_weather_haze * 0.75 + u_fog_density * 0.5, 0.0, 0.95));
    sky += get_sun_tint() * (mie_horizon + halo + disc) * sun_vis * u_sun_dim;

    // Vivid electric cyan-blue & bright white lightning sky illumination burst during Thunderstorm!
    if (u_lightning_flash > 0.01) {
        float bolt_arc = smoothstep(0.0, 0.55, h) * (0.65 + 0.35 * sin(d.x * 9.0 + u_time * 18.0));
        vec3 elec_blue = vec3(0.42, 0.84, 1.48);
        vec3 white_core = vec3(1.65, 1.95, 2.45);
        vec3 flash_sky = mix(elec_blue, white_core, clamp(u_lightning_flash * 0.72, 0.0, 1.0));
        sky += flash_sky * u_lightning_flash * (0.72 + 0.68 * bolt_arc);
    }

    float moon_vis = smoothstep(-0.08, 0.15, m.y) * clamp(night_w + sunset_w * 0.35, 0.0, 1.0);
    float moon_cos = max(dot(d, m), 0.0);
    float moon_halo = pow(moon_cos, 14.0) * 0.11 + pow(moon_cos, 180.0) * 0.24;
    float moon_disc = smoothstep(0.99945, 0.99982, moon_cos) * 1.55 * (1.0 - u_weather_haze * 0.60);
    sky += vec3(0.78, 0.86, 1.0) * (moon_halo + moon_disc) * moon_vis;

    sky += render_stars(d);

    if (d.y < 0.0) {
        vec3 deep_sea = mix(vec3(0.01, 0.12, 0.24), vec3(0.004, 0.012, 0.028), night_w);
        sky = mix(sky, deep_sea, clamp(-d.y * 4.5, 0.0, 1.0));
    }
    return sky;
}

float compute_shadow(vec4 light_pos, vec3 N, vec3 L) {
    vec3 proj = light_pos.xyz / max(light_pos.w, 1e-5);
    proj = proj * 0.5 + 0.5;
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) {
        return 1.0;
    }

    float edge = max(abs(proj.x - 0.5), abs(proj.y - 0.5));
    float edge_fade = smoothstep(0.42, 0.50, edge);

    float ndotl = clamp(dot(N, L), 0.0, 1.0);
    float bias = max(0.0022 * (1.0 - ndotl), 0.00055);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float sum = 0.0;

    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            vec2 offset = vec2(float(x), float(y)) * texel;
            sum += texture(u_shadow_map, vec3(proj.xy + offset, proj.z - bias));
        }
    }
    float shadow = sum / 9.0;
    return mix(shadow, 1.0, edge_fade);
}

float single_runway_mask(vec2 xz, float cx, float z_min, float z_max, float half_w) {
    vec2 rel = xz - vec2(cx, 0.5 * (z_min + z_max));
    float half_len = 0.5 * (z_max - z_min);
    float in_x = 1.0 - smoothstep(half_w - 0.6, half_w + 0.6, abs(rel.x));
    float in_z = smoothstep(-half_len - 2.0, -half_len + 2.0, rel.y)
               * (1.0 - smoothstep(half_len - 2.0, half_len + 2.0, rel.y));
    return clamp(in_x * in_z, 0.0, 1.0);
}

vec3 shade_single_runway(vec2 xz, vec3 asphalt_tex, float cx, float z_min, float z_max, float half_w, float snow_w, out vec3 rw_emissive_out) {
    vec2 rel = xz - vec2(cx, 0.5 * (z_min + z_max));
    float half_len = 0.5 * (z_max - z_min);

    float macro_wear = 0.78 + 0.32 * noise2(xz * 0.022) + 0.14 * (asphalt_tex.r - 0.5);
    float micro_grain = 0.90 + 0.20 * noise2(xz * 0.35);
    vec3 base_asphalt = vec3(0.085, 0.092, 0.108) * macro_wear * micro_grain;

    float td_zone = smoothstep(half_len - 210.0, half_len - 110.0, abs(rel.y))
                  * (1.0 - smoothstep(half_len - 95.0, half_len - 35.0, abs(rel.y)))
                  * (1.0 - smoothstep(3.0, 11.0, abs(rel.x)));
    base_asphalt *= (1.0 - td_zone * 0.38);

    float edge_frost = smoothstep(half_w * 0.62, half_w, abs(rel.x)) * snow_w * 0.45;
    base_asphalt = mix(base_asphalt, vec3(0.68, 0.74, 0.82), edge_frost);

    float edge_dist = abs(abs(rel.x) - (half_w - 1.5));
    float edge_line = 1.0 - smoothstep(0.35, 1.15, edge_dist);

    float dash = step(0.24, fract(rel.y / 34.0)) - step(0.76, fract(rel.y / 34.0));
    float center_line = (1.0 - smoothstep(0.25, 0.95, abs(rel.x))) * dash;

    float thresh_z = step(half_len - 56.0, abs(rel.y)) * step(abs(rel.y), half_len - 12.0);
    float key_x = abs(fract((rel.x + half_w * 0.85) / 5.2) - 0.5);
    float piano_keys = thresh_z * (1.0 - smoothstep(0.18, 0.28, key_x)) * step(abs(rel.x), half_w * 0.82);

    float aim_z = step(half_len - 185.0, abs(rel.y)) * step(abs(rel.y), half_len - 140.0);
    float aim_x = step(5.0, abs(rel.x)) * step(abs(rel.x), 11.5);
    float aim_bars = aim_z * aim_x;

    float paint = clamp(max(max(edge_line, center_line), max(piano_keys, aim_bars)), 0.0, 1.0);
    vec3 paint_col = vec3(0.90, 0.91, 0.93) * (0.88 + 0.12 * micro_grain);

    // Full-length surface-embedded HDR ICAO runway lights (synced 1:1 with assets.py 18m CL / 22m Edge spacing!)
    rw_emissive_out = vec3(0.0);
    float l_vis = clamp(max(max(u_night_factor, u_twilight_factor * 0.96), u_fog_density * 0.72), 0.0, 1.0);
    if (l_vis > 0.04) {
        float l_pow = (0.88 + u_night_factor * 2.35 + u_twilight_factor * 1.45) * l_vis;
        float px_sz = clamp(length(fwidth(rel)) * 0.44, 0.38, 1.45);
        float core_s2 = max(px_sz * px_sz * 0.90, 0.65);
        float halo_s2 = max(px_sz * px_sz * 2.65, 2.50);

        // 1) Full-length centerline dotted lights every 18m from -half_len+12 to +half_len-12!
        float cl_step = 18.0;
        float cl_z = abs(mod(rel.y + cl_step * 0.5, cl_step) - cl_step * 0.5);
        float cl_in = step(abs(rel.y), half_len - 12.0);
        float cl_d2 = rel.x * rel.x + cl_z * cl_z;
        float cl_dot = (exp(-cl_d2 / core_s2) + 0.26 * exp(-cl_d2 / halo_s2)) * cl_in;
        float end_rem = half_len - abs(rel.y);
        float alt_red = step(0.5, fract(floor((rel.y + half_len) / cl_step) * 0.5));
        float is_cl_red = max(1.0 - step(90.0, end_rem), (1.0 - step(216.0, end_rem)) * alt_red);
        vec3 cl_col = mix(vec3(1.0, 0.94, 0.78), vec3(1.0, 0.16, 0.10), is_cl_red);
        rw_emissive_out += cl_col * cl_dot * l_pow * 1.45;

        // 2) Full-length left & right runway edge dotted lights every 22m from -half_len to +half_len!
        float ed_step = 22.0;
        float ed_z = abs(mod(rel.y + ed_step * 0.5, ed_step) - ed_step * 0.5);
        float ed_x = abs(abs(rel.x) - (half_w - 0.50));
        float ed_d2 = ed_x * ed_x + ed_z * ed_z;
        float ed_dot = exp(-ed_d2 / (core_s2 * 1.18)) + 0.28 * exp(-ed_d2 / (halo_s2 * 1.18));
        float is_caution = 1.0 - step(180.0, end_rem);
        vec3 ed_col = mix(vec3(1.0, 0.90, 0.68), vec3(1.0, 0.62, 0.14), is_caution);
        rw_emissive_out += ed_col * ed_dot * l_pow * 1.58;

        // 3) Full-width emerald-green threshold light bar at BOTH runway ends!
        float th_z = abs(abs(rel.y) - (half_len - 2.0));
        float th_step = 5.45;
        float th_x = abs(mod(rel.x + th_step * 0.5, th_step) - th_step * 0.5);
        float th_in = step(abs(rel.x), half_w - 0.4);
        float th_d2 = th_x * th_x + th_z * th_z;
        float th_dot = (exp(-th_d2 / (core_s2 * 1.08)) + 0.26 * exp(-th_d2 / halo_s2)) * th_in;
        rw_emissive_out += vec3(0.10, 1.0, 0.34) * th_dot * l_pow * 1.72;

        // 4) Twin Touchdown Zone (TDZ) 3-dot white barrettes at BOTH ends!
        float tdz_in = step(half_len - 220.0, abs(rel.y)) * step(abs(rel.y), half_len - 24.0)
                     * step(6.0, abs(rel.x)) * step(abs(rel.x), 14.5);
        float tdz_z = abs(mod(abs(rel.y) - (half_len - 30.0) + 15.0, 30.0) - 15.0);
        float tdz_x = abs(mod(abs(rel.x) - 6.8 + 1.6, 3.2) - 1.6);
        float tdz_d2 = tdz_x * tdz_x + tdz_z * tdz_z;
        float tdz_dot = (exp(-tdz_d2 / (core_s2 * 0.76)) + 0.18 * exp(-tdz_d2 / (halo_s2 * 0.76))) * tdz_in;
        rw_emissive_out += vec3(1.0, 0.92, 0.74) * tdz_dot * l_pow * 1.25;
    }

    return mix(base_asphalt, paint_col, paint);
}

vec3 shade_airport_apron_at(vec2 xz, vec2 center, float rhl, vec3 col, vec3 asphalt_tex, float snow_w) {
    vec2 rel = xz - center;
    float ap_x = smoothstep(-290.0, -260.0, rel.x) * (1.0 - smoothstep(290.0, 320.0, rel.x));
    float ap_z = smoothstep(-(rhl * 0.62), -(rhl * 0.56), rel.y) * (1.0 - smoothstep(rhl * 0.56, rhl * 0.62, rel.y));
    float apron_mask = clamp(ap_x * ap_z, 0.0, 1.0);
    if (apron_mask < 0.001) return col;

    vec2 slab_uv = xz * 0.14;
    vec2 slab_f = abs(fract(slab_uv) - 0.5);
    float slab_joint = 1.0 - smoothstep(0.475, 0.498, max(slab_f.x, slab_f.y));
    float slab_tone = 0.88 + 0.24 * hash21(floor(slab_uv));
    vec3 concrete = vec3(0.28, 0.29, 0.31) * slab_tone * (0.85 + 0.25 * asphalt_tex.g);
    concrete = mix(concrete, vec3(0.56, 0.62, 0.70), snow_w * 0.42);
    concrete = mix(concrete, vec3(0.11, 0.12, 0.13), slab_joint * 0.55);

    float taxi_x = (1.0 - smoothstep(0.6, 1.4, abs(abs(rel.x) - 110.0))) * step(abs(rel.y), rhl * 0.52);
    concrete = mix(concrete, vec3(0.86, 0.68, 0.16), taxi_x * 0.85);

    return mix(col, concrete, apron_mask);
}

vec3 shade_city_streets(vec2 xz, vec3 base_col, vec3 asphalt_tex, float snow_w, out float city_mask_out) {
    float best_c = 0.0;
    vec2 best_rel = vec2(0.0);
    for (int i = 0; i < MAX_AIRPORTS; i++) {
        if (i >= u_num_airports) break;
        vec2 cp = u_city_xz[i];
        vec2 d = abs(xz - cp);
        if (d.x < 1050.0 && d.y < 1050.0) {
            float c_mask = 1.0 - smoothstep(760.0, 1020.0, length(d));
            if (c_mask > best_c) {
                best_c = c_mask;
                best_rel = xz - cp;
            }
        }
    }

    float combined_city = clamp(best_c, 0.0, 1.0) * (1.0 - v_water_mask);
    city_mask_out = combined_city;

    if (combined_city < 0.001) {
        return base_col;
    }

    float cell = 145.0;
    float base_half_w = 10.5;
    float gx = abs(mod(best_rel.x + cell * 0.5, cell) - cell * 0.5);
    float gz = abs(mod(best_rel.y + cell * 0.5, cell) - cell * 0.5);
    float fw_x = max(fwidth(gx), 0.85);
    float fw_z = max(fwidth(gz), 0.85);

    float road_x = 1.0 - smoothstep(base_half_w - fw_x, base_half_w + fw_x, gx);
    float road_z = 1.0 - smoothstep(base_half_w - fw_z, base_half_w + fw_z, gz);
    float road_mask = clamp(max(road_x, road_z), 0.0, 1.0);

    vec3 block_col = mix(vec3(0.32, 0.30, 0.28), vec3(0.62, 0.67, 0.74), snow_w * 0.65)
                   * (0.86 + 0.24 * asphalt_tex.g);
    vec3 road_asphalt = vec3(0.085, 0.095, 0.115) * (0.78 + 0.42 * asphalt_tex.r);
    vec3 urban_col = mix(block_col, road_asphalt, road_mask);

    float lamp_cell_x = abs(fract(best_rel.y / 42.0) - 0.5);
    float lamp_cell_z = abs(fract(best_rel.x / 42.0) - 0.5);
    float street_lamps = (1.0 - smoothstep(0.04, 0.16, lamp_cell_x)) * road_x
                       + (1.0 - smoothstep(0.04, 0.16, lamp_cell_z)) * road_z;
    street_lamps = clamp(street_lamps, 0.0, 1.0) * (u_night_factor * 0.98 + u_twilight_factor * 0.38);
    urban_col += vec3(1.0, 0.74, 0.34) * street_lamps * 0.90;

    return mix(base_col, urban_col, combined_city);
}

vec3 shade_world_terrain(vec3 world_pos, vec3 geo_N, vec3 V, vec3 L, out float out_rough, out vec3 out_N, out float out_ice_spec, out float out_nile_water, out vec3 out_rw_emissive) {
    vec2 xz = world_pos.xz;
    float slope = clamp(1.0 - max(geo_N.y, 0.0), 0.0, 1.0);
    float alt_norm = clamp(v_terrain_h / max(u_mountain_height, 1.0), 0.0, 1.40);
    out_rw_emissive = vec3(0.0);

    float snow_climate, desert_w, forest_w, tropical_w, lat_deg;
    compute_earth_climate(xz, snow_climate, desert_w, forest_w, tropical_w, lat_deg);

    vec3 land_col = vec3(0.45, 0.42, 0.34);
    vec3 land_N = geo_N;
    vec3 nile_norm = geo_N;
    float city_mask = 0.0;
    float rw_total = 0.0;
    float rock_w = 0.0;
    float snow_w = 0.0;
    float mtn_region = 0.0;
    float nile_water_m = 0.0;
    float shore_dist = abs(v_terrain_h + 12.0);
    if (v_water_mask < 0.995) {
        // Multi-octave organic FBM detail (ZERO grid tiling on natural terrain!)
        vec2 warp = vec2(fbm(xz * 0.0011 + vec2(2.3, -4.1)), fbm(xz * 0.0011 + vec2(-5.7, 3.4)));
        float macro_n = fbm(xz * 0.0014 + warp * 1.4);
        float mid_n = fbm(xz * 0.0095 + warp * 0.8);
        float fine_n = fbm(xz * 0.048);
        float micro_grain = noise2(xz * 0.22);

        // 1) Temperate Countryside & Organic Meadows (NO square hash grid!)
        vec3 meadow_a = vec3(0.21, 0.39, 0.16);
        vec3 meadow_b = vec3(0.32, 0.48, 0.21);
        vec3 woodland = vec3(0.11, 0.25, 0.12);
        vec3 temp_land = mix(meadow_a, meadow_b, smoothstep(0.28, 0.72, macro_n));
        temp_land = mix(temp_land, woodland, smoothstep(0.35, 0.78, mid_n) * clamp(0.35 + forest_w * 0.65, 0.0, 1.0));
        temp_land *= (0.86 + 0.22 * fine_n + 0.08 * (micro_grain - 0.5));

        // 2) Tropical Rainforest (Amazon, Congo, SE Asia)
        vec3 jungle_a = vec3(0.06, 0.22, 0.09);
        vec3 jungle_b = vec3(0.13, 0.34, 0.13);
        vec3 jungle_land = mix(jungle_a, jungle_b, smoothstep(0.25, 0.75, mid_n)) * (0.88 + 0.24 * fine_n);

        // 3) Bright Golden-Yellow Deserts (Egypt Sahara, Arabian Dunes, Outback) with sunlit dune ripples
        float dune_warp = fbm(xz * 0.0018) * 5.6;
        float dune_wave = sin(dot(xz, vec2(0.011, 0.0075)) + dune_warp) * 0.5 + 0.5;
        float dune_ridge = smoothstep(0.18, 0.88, dune_wave);
        float wind_ripple = sin(dot(xz, vec2(0.085, 0.055)) + fine_n * 3.2) * 0.5 + 0.5;
        vec3 sand_bright = vec3(1.00, 0.88, 0.48);   // Sunlit golden-yellow dune crest
        vec3 sand_gold   = vec3(0.94, 0.78, 0.36);   // Warm Sahara yellow sand
        vec3 sand_shadow = vec3(0.76, 0.58, 0.26);   // Soft warm ochre dune trough
        vec3 desert_land = mix(sand_shadow, sand_gold, 0.35 + 0.65 * dune_ridge);
        desert_land = mix(desert_land, sand_bright, smoothstep(0.42, 0.92, dune_ridge * 0.72 + macro_n * 0.28));
        desert_land *= (0.93 + 0.10 * wind_ripple + 0.08 * fine_n + 0.05 * (micro_grain - 0.5));

        // 4) Winter Snow, Taiga & Polar Ice (Russia, Canada, Arctic, Antarctica)
        vec3 snow_plain = mix(vec3(0.78, 0.85, 0.93), vec3(0.95, 0.97, 1.00), smoothstep(0.25, 0.78, mid_n));
        vec3 pine_taiga = vec3(0.14, 0.24, 0.22);
        vec3 snow_land = mix(snow_plain, pine_taiga, smoothstep(0.62, 0.88, macro_n) * forest_w * 0.52);
        snow_land *= (0.94 + 0.10 * fine_n);

        // Smooth global biome blend
        vec3 base_land = mix(temp_land, jungle_land, tropical_w);
        base_land = mix(base_land, desert_land, clamp(desert_w, 0.0, 1.0));
        base_land = mix(base_land, snow_land, snow_climate);

        // Crisp organic mountain rock, strata & snow/ice peaks
        float fine_crag = abs(noise2(xz * 0.036) * 2.0 - 1.0);
        float strata = sin(v_terrain_h * 0.24 + fbm(xz * 0.015) * 6.0) * 0.5 + 0.5;
        vec3 warm_rock = mix(vec3(0.68, 0.52, 0.32), vec3(0.84, 0.68, 0.42), fine_crag);
        vec3 alpine_rock = mix(vec3(0.24, 0.26, 0.30), vec3(0.48, 0.49, 0.52), clamp(strata * 0.55 + fine_crag * 0.45, 0.0, 1.0));
        vec3 ice_cliff = mix(vec3(0.42, 0.66, 0.84), vec3(0.80, 0.92, 1.00), clamp(strata * 0.5 + fine_crag * 0.5, 0.0, 1.0));

        vec3 rock_col = mix(alpine_rock, warm_rock, desert_w);
        rock_col = mix(rock_col, ice_cliff, snow_climate);

        rock_w = clamp(smoothstep(0.06, 0.22, slope) * 1.25 + smoothstep(0.18, 0.56, alt_norm) * 0.62, 0.0, 1.0);
        vec3 mtn_shaded = mix(base_land * 0.94, rock_col, rock_w);

        float snow_thresh = mix(0.42, 0.78, desert_w);
        snow_thresh = mix(snow_thresh, 0.06, snow_climate);
        snow_w = smoothstep(snow_thresh, snow_thresh + 0.22, alt_norm + fbm(xz * 0.024) * 0.12 - slope * 0.38);
        vec3 snow_cap = mix(vec3(0.93, 0.96, 1.00), vec3(0.84, 0.94, 1.00), snow_climate * 0.55);
        mtn_shaded = mix(mtn_shaded, snow_cap, snow_w);

        mtn_region = smoothstep(0.04, 0.16, alt_norm);
        land_col = mix(base_land, mtn_shaded, mtn_region);

        // Realistic Sandy Ocean Beaches along ALL coastlines (wet shoreline sand -> warm golden dry beach!)
        float atlas_land = texture(u_world_map, xz_to_earth_uv(xz)).r;
        float coast_prox = smoothstep(0.36, 0.52, atlas_land) * (1.0 - smoothstep(0.58, 0.80, atlas_land));
        float elev_beach = (1.0 - smoothstep(0.0, 20.0, shore_dist)) * (1.0 - smoothstep(14.0, 28.0, v_terrain_h));
        float beach_raw = max(elev_beach, coast_prox * (1.0 - smoothstep(10.0, 24.0, v_terrain_h)));
        float beach_band = clamp(beach_raw * (1.0 - v_water_mask) * (1.0 - v_hub_mask * 0.85), 0.0, 1.0);
        if (beach_band > 0.005) {
            float wet_shore = 1.0 - smoothstep(0.0, 7.5, shore_dist);
            float sand_ripple = 0.93 + 0.14 * micro_grain + 0.06 * sin(shore_dist * 0.85 + fine_n * 4.0);
            vec3 dry_beach = mix(vec3(0.98, 0.88, 0.58), vec3(0.76, 0.84, 0.92), snow_climate);
            vec3 wet_beach = mix(vec3(0.74, 0.62, 0.38), vec3(0.56, 0.66, 0.76), snow_climate);
            vec3 beach_col = mix(dry_beach, wet_beach, wet_shore * 0.75) * sand_ripple;
            land_col = mix(land_col, beach_col, clamp(beach_band * 0.96, 0.0, 0.96));
        }

        // Natural sinuous meandering Nile River + fertile green Nile Valley cutting through Egypt & Sudan!
        float nile_bank_clear = 1.0;
        {
            float n_lon = 31.4 + xz.x / 780.0;
            float n_lat = 30.1 - xz.y / 840.0;
            if (n_lat >= -1.5 && n_lat <= 31.90 && n_lon >= 27.2 && n_lon <= 35.8) {
                float d_lat = 30.1 - n_lat;
                // Multi-octave organic sinuous river bends (west of Cairo runway, winding past Giza & Upper Egypt)
                float main_lon = 30.44
                    - 0.38 * sin(d_lat * 0.42 + 0.35)
                    + 0.86 * sin(d_lat * 0.19)
                    + 0.28 * sin(d_lat * 0.92 + 1.1)
                    + 0.14 * sin(d_lat * 2.15 + 0.6)
                    + 0.06 * sin(d_lat * 4.40)
                    + 0.55 * clamp((18.0 - n_lat) / 18.0, 0.0, 1.0);
                // Smooth domain-warped organic meander at local scale so the river NEVER looks straight/artificial
                float local_bend = (fbm(vec2(xz.y * 0.00055, xz.x * 0.00018 + 3.7)) - 0.5) * 195.0
                                 + (fbm(vec2(xz.y * 0.0019, 11.4)) - 0.5) * 78.0;
                float dist_x_w = abs((n_lon - main_lon) * 780.0 - local_bend);
                float width_scale = 1.0;
                float in_delta_fan = 0.0;
                if (n_lat > 30.38) {
                    // C1-seamless curved S-bend Rosetta & Damietta Nile Delta branches north of Cairo!
                    float dt_n = clamp((n_lat - 30.38) / 1.42, 0.0, 1.0);
                    float s_curve = dt_n * dt_n * (3.0 - 2.0 * dt_n);
                    float d_anc = 30.1 - 30.38;
                    float anchor_lon = 30.44
                        - 0.38 * sin(d_anc * 0.42 + 0.35)
                        + 0.86 * sin(d_anc * 0.19)
                        + 0.28 * sin(d_anc * 0.92 + 1.1)
                        + 0.14 * sin(d_anc * 2.15 + 0.6)
                        + 0.06 * sin(d_anc * 4.40);
                    float lon_ros = anchor_lon - s_curve * 0.92 - 0.12 * sin(dt_n * 3.14159) * dt_n;
                    float lon_dam = anchor_lon + s_curve * 1.08 + 0.14 * sin(dt_n * 3.14159) * dt_n;
                    float bend_ros = local_bend * (1.0 - 0.35 * s_curve);
                    float bend_dam = local_bend * (1.0 - 0.35 * s_curve);
                    float d_ros = abs((n_lon - lon_ros) * 780.0 - bend_ros);
                    float d_dam = abs((n_lon - lon_dam) * 780.0 - bend_dam);
                    dist_x_w = min(d_ros, d_dam);
                    width_scale = mix(1.0, 0.64, s_curve);
                    in_delta_fan = smoothstep(lon_ros - 0.18, lon_ros + 0.05, n_lon)
                                 * (1.0 - smoothstep(lon_dam - 0.05, lon_dam + 0.18, n_lon))
                                 * smoothstep(0.0, 0.18, dt_n)
                                 * (1.0 - smoothstep(31.42, 31.82, n_lat));
                }
                // Organic varying width + soft natural riverbank wobble
                float w_var = 0.84 + 0.32 * fbm(vec2(xz.y * 0.0009, 2.3));
                float bank_j = (fbm(xz * 0.0055) - 0.5) * 26.0;
                float river_d = max(0.0, dist_x_w + bank_j);
                float half_w = 56.0 * width_scale * w_var;
                float lat_env = smoothstep(-1.45, -0.75, n_lat) * (1.0 - smoothstep(31.48, 31.88, n_lat));
                // Keep runways clear of river without erasing the Nile near Cairo/Giza
                float rwy_clear = 1.0;
                for (int ai = 0; ai < MAX_AIRPORTS; ai++) {
                    if (ai >= u_num_airports) break;
                    vec2 ap = u_airport_xz[ai];
                    float rhl = u_airport_rwy_len[ai];
                    if (abs(xz.x - ap.x) < 230.0 && abs(xz.y - ap.y) < (rhl + 95.0)) {
                        rwy_clear = 0.0;
                    }
                }
                float safe_land = rwy_clear * (1.0 - v_water_mask);
                float valley_m = max(1.0 - smoothstep(half_w + 35.0, half_w + 230.0, river_d), in_delta_fan * 0.82) * lat_env * safe_land;
                float bank_mud = (1.0 - smoothstep(half_w - 8.0, half_w + 32.0, river_d)) * lat_env * safe_land;
                nile_water_m = (1.0 - smoothstep(half_w - 10.0, half_w + 14.0, river_d)) * lat_env * safe_land;
                nile_bank_clear = mix(1.0, smoothstep(half_w + 48.0, half_w + 92.0, river_d), lat_env);

                if (valley_m > 0.005) {
                    vec3 valley_a = vec3(0.11, 0.42, 0.14);
                    vec3 valley_b = vec3(0.24, 0.50, 0.18);
                    vec3 palm_patch = vec3(0.08, 0.31, 0.11);
                    vec3 lush_col = mix(valley_a, valley_b, smoothstep(0.22, 0.78, mid_n));
                    lush_col = mix(lush_col, palm_patch, smoothstep(0.60, 0.86, fine_n) * 0.45);
                    lush_col *= (0.88 + 0.18 * micro_grain);
                    land_col = mix(land_col, lush_col, clamp(valley_m * 0.90, 0.0, 0.90));
                }
                if (bank_mud > 0.005) {
                    // Soft sandy/reedy riverbank edge blending naturally between water & fertile valley
                    vec3 bank_col = mix(vec3(0.42, 0.39, 0.24), vec3(0.28, 0.38, 0.19), fine_n);
                    land_col = mix(land_col, bank_col, clamp(bank_mud * 0.65, 0.0, 0.65));
                }
                if (nile_water_m > 0.005) {
                    // Ocean-grade realistic Nile River water matching the Mediterranean Sea:
                    // crisp multi-octave animated wave normals, bright grazing sky reflection, depth tint & shoreline ripples!
                    nile_norm = normalize(mix(geo_N, nile_river_normal(xz, u_time), 0.92));
                    float r_ndotv = max(dot(nile_norm, V), 0.0);
                    float r_fresnel = pow(1.0 - r_ndotv, 3.4);
                    vec3 r_refl = reflect(-V, nile_norm);
                    vec3 r_sky_refl = shade_sky(vec3(r_refl.x, abs(r_refl.y) + 0.035, r_refl.z), L);

                    // Natural Mediterranean-matched water body (deep cool blue-teal core -> subtle jade/silt shallow banks)
                    float r_depth = smoothstep(0.0, 1.0, 1.0 - river_d / max(half_w, 1.0));
                    vec3 nile_shallow = vec3(0.055, 0.31, 0.40);
                    vec3 nile_deep = vec3(0.012, 0.095, 0.195);
                    vec3 nile_body = mix(nile_shallow, nile_deep, clamp(r_depth * 1.20, 0.0, 1.0));

                    // Visible animated surface ripple shading (catches sky & sun just like the ocean waves!)
                    float wave_hi = clamp(dot(nile_norm, normalize(L + vec3(0.0, 0.45, 0.0))) * 0.5 + 0.5, 0.0, 1.0);
                    float cap_ripple = fbm(xz * 0.14 - vec2(u_time * 0.12, u_time * 0.72));
                    vec3 r_sea_refl = mix(nile_deep, r_sky_refl * vec3(0.72, 0.80, 0.92), 0.78);
                    float refl_w = clamp(0.24 + 0.62 * r_fresnel + (cap_ripple - 0.45) * 0.22, 0.12, 0.84);

                    // Soft natural shoreline water-lap & subtle sandy-foam edge (zero painted hard stripe!)
                    float edge_band = smoothstep(0.03, 0.32, nile_water_m) * (1.0 - smoothstep(0.45, 0.86, nile_water_m));
                    float r_lap = 0.5 + 0.5 * sin(river_d * 0.48 - u_time * 2.5 + cap_ripple * 4.2);
                    float r_shore_foam = clamp(edge_band * (0.24 + 0.48 * r_lap) * smoothstep(0.36, 0.82, cap_ripple), 0.0, 0.46);
                    float crest_sparkle = smoothstep(0.68, 0.92, cap_ripple * wave_hi) * 0.22;

                    vec3 nile_col = mix(nile_body, r_sea_refl, refl_w);
                    nile_col = mix(nile_col, vec3(0.86, 0.93, 0.98), clamp(r_shore_foam + crest_sparkle, 0.0, 0.62));
                    land_col = mix(land_col, nile_col, clamp(nile_water_m, 0.0, 1.0));
                }
            }

            // Downtown Cairo (West El Balad & Zamalek) — Crisp Surface-Matched Street Grid & Night Streetlights!
            float dt_west = smoothstep(-1565.0, -1535.0, xz.x) * (1.0 - smoothstep(-905.0, -875.0, xz.x))
                          * smoothstep(-245.0, -215.0, xz.y) * (1.0 - smoothstep(735.0, 765.0, xz.y));
            float dt_east = smoothstep(-420.0, -395.0, xz.x) * (1.0 - smoothstep(-265.0, -245.0, xz.x))
                          * smoothstep(-280.0, -255.0, xz.y) * (1.0 - smoothstep(695.0, 720.0, xz.y));
            float dt_mask = clamp(max(dt_west, dt_east), 0.0, 1.0) * nile_bank_clear * (1.0 - clamp(nile_water_m * 1.4, 0.0, 1.0)) * (1.0 - v_water_mask);
            if (dt_mask > 0.005) {
                float cell_x = (dt_west > dt_east) ? 110.0 : 85.0;
                float off_x = (dt_west > dt_east) ? 995.0 : 407.5;
                float cell_z = 110.0;
                float off_z = (dt_west > dt_east) ? 15.0 : 55.0;
                float dgx = abs(mod(xz.x + off_x + cell_x * 0.5, cell_x) - cell_x * 0.5);
                float dgz = abs(mod(xz.y + off_z + cell_z * 0.5, cell_z) - cell_z * 0.5);
                float dfwx = max(fwidth(dgx), 0.75);
                float dfwz = max(fwidth(dgz), 0.75);
                float road_hw = 10.0;
                float r_x = 1.0 - smoothstep(road_hw - dfwx, road_hw + dfwx, dgx);
                float r_z = 1.0 - smoothstep(road_hw - dfwz, road_hw + dfwz, dgz);
                float r_m = clamp(max(r_x, r_z), 0.0, 1.0);
                // Sidewalk border + warm paved Cairo limestone plaza + dark asphalt avenues + dashed lane markings
                float sw_m = clamp(max(1.0 - smoothstep(13.0 - dfwx, 13.0 + dfwx, dgx), 1.0 - smoothstep(13.0 - dfwz, 13.0 + dfwz, dgz)), 0.0, 1.0);
                vec3 dt_plaza = vec3(0.46, 0.43, 0.37) * (0.90 + 0.16 * micro_grain);
                vec3 dt_sw = vec3(0.56, 0.53, 0.46);
                vec3 dt_asph = vec3(0.10, 0.11, 0.13) * (0.86 + 0.24 * micro_grain);
                float dash_x = (1.0 - smoothstep(0.55, 1.25, dgx)) * step(0.42, fract(xz.y * 0.045));
                float dash_z = (1.0 - smoothstep(0.55, 1.25, dgz)) * step(0.42, fract(xz.x * 0.045));
                vec3 dt_col = mix(dt_plaza, dt_sw, sw_m * 0.75);
                dt_col = mix(dt_col, dt_asph, r_m);
                dt_col = mix(dt_col, vec3(0.76, 0.74, 0.64), clamp(max(dash_x, dash_z), 0.0, 1.0) * r_m * 0.62);
                // Warm golden Cairo street-lamp glow along avenues at dusk & night
                float lp_x = (1.0 - smoothstep(0.05, 0.22, abs(fract(xz.y / 38.0) - 0.5))) * r_x;
                float lp_z = (1.0 - smoothstep(0.05, 0.22, abs(fract(xz.x / 38.0) - 0.5))) * r_z;
                float dt_lamps = clamp(lp_x + lp_z, 0.0, 1.0) * (u_night_factor * 1.15 + u_twilight_factor * 0.48);
                dt_col += vec3(1.0, 0.76, 0.34) * dt_lamps * 0.95;
                land_col = mix(land_col, dt_col, dt_mask * 0.94);
            }
        }

        // Only sample asphalt_tex & run airport/city loops near actual hubs (huge FPS win & zero grid artifacts on land!)
        if (v_hub_mask > 0.001) {
            vec3 asphalt_tex = texture(u_rough_tex, xz * 0.08).rgb;
            vec3 city_st_col = shade_city_streets(xz, land_col, asphalt_tex, snow_climate, city_mask);
            land_col = mix(land_col, city_st_col, nile_bank_clear);
            city_mask *= nile_bank_clear;

            for (int i = 0; i < MAX_AIRPORTS; i++) {
                if (i >= u_num_airports) break;
                vec2 ap = u_airport_xz[i];
                float rhl = u_airport_rwy_len[i];
                if (abs(xz.x - ap.x) < 380.0 && abs(xz.y - ap.y) < (rhl + 120.0)) {
                    land_col = shade_airport_apron_at(xz, ap, rhl, land_col, asphalt_tex, snow_climate);
                    float rw_m = single_runway_mask(xz, ap.x, ap.y - rhl, ap.y + rhl, 28.0);
                    if (rw_m > 0.001) {
                        vec3 rw_em = vec3(0.0);
                        vec3 r_col = shade_single_runway(xz, asphalt_tex, ap.x, ap.y - rhl, ap.y + rhl, 28.0, snow_climate, rw_em);
                        land_col = mix(land_col, r_col, rw_m);
                        out_rw_emissive += rw_em * rw_m;
                        rw_total = max(rw_total, rw_m);
                    }
                }
            }
        }
    }

    // Ocean water shading (skipped completely on dry inland pixels -> 2x faster!)
    vec3 w_norm = geo_N;
    vec3 water_col = vec3(0.01, 0.08, 0.18);
    float foam = 0.0;
    if (v_water_mask > 0.005) {
        w_norm = normalize(mix(geo_N, water_surface_normal(xz, u_time), 0.84));
        float fresnel = pow(1.0 - max(dot(w_norm, V), 0.0), 4.2);
        vec3 refl_dir = reflect(-V, w_norm);
        vec3 sky_refl = shade_sky(vec3(refl_dir.x, abs(refl_dir.y) + 0.04, refl_dir.z), L);

        float cold_sea = smoothstep(45.0, 68.0, abs(lat_deg));
        vec3 shallow_water = mix(vec3(0.04, 0.36, 0.48), vec3(0.05, 0.22, 0.34), cold_sea);
        vec3 deep_water = mix(vec3(0.008, 0.075, 0.175), vec3(0.007, 0.048, 0.115), cold_sea);
        float depth_t = smoothstep(0.0, 1.0, v_sea_channel);
        vec3 water_body = mix(shallow_water, deep_water, clamp(depth_t * 1.15, 0.0, 1.0));

        vec3 dark_refl = mix(deep_water, sky_refl * vec3(0.45, 0.58, 0.78), 0.55);
        float foam_noise = fbm(xz * 0.065 - vec2(u_time * 0.32, -u_time * 0.22));
        float crest_foam = smoothstep(0.66, 0.94, v_wave_crest) * smoothstep(0.48, 0.84, foam_noise);
        float surf_wave = 0.5 + 0.5 * sin(shore_dist * 1.25 - u_time * 2.6 + foam_noise * 3.5);
        float surf_line = (1.0 - smoothstep(0.0, 7.5, shore_dist)) * (0.45 + 0.55 * surf_wave) * v_water_mask;

        // Low-altitude plane downwash concentric white spray & foam wake ring!
        float wake_foam = 0.0;
        if (u_plane_alt < 120.0 && v_water_mask > 0.35) {
            float wake_env = smoothstep(120.0, 5.0, u_plane_alt);
            float d_w = length(xz - u_plane_pos.xz);
            float ring_rad = mix(18.0, 34.0, wake_env);
            float ring_band = exp(-pow((d_w - ring_rad) / 11.0, 2.0));
            float ripples = (sin(d_w * 0.46 - u_time * 12.0) * 0.5 + 0.5) * exp(-d_w * 0.016);
            float core_churn = exp(-d_w * d_w * 0.0018);
            wake_foam = wake_env * (ring_band * 0.78 + ripples * 0.45 + core_churn * 0.55) * (0.55 + 0.65 * foam_noise);
        }

        foam = clamp(crest_foam * 0.32 + surf_line * 0.72 + wake_foam, 0.0, 0.92);

        water_col = mix(water_body, dark_refl, clamp(0.12 + 0.52 * fresnel, 0.0, 0.62));
        water_col = mix(water_col, vec3(0.88, 0.95, 1.00), foam);
    }

    vec3 col = mix(land_col, water_col, v_water_mask);

    // Smooth multi-scale natural normal perturbation only on land pixels (skips 16 noise octaves over ocean!)
    float urban_flat = clamp(max(city_mask, rw_total), 0.0, 1.0);
    if (v_water_mask < 0.995 && urban_flat < 0.98) {
        float eps_n = 0.35;
        float nx_d = (fbm((xz + vec2(eps_n, 0.0)) * 0.042) - fbm((xz - vec2(eps_n, 0.0)) * 0.042))
                   + 0.45 * (noise2((xz + vec2(0.15, 0.0)) * 0.22) - noise2((xz - vec2(0.15, 0.0)) * 0.22));
        float nz_d = (fbm((xz + vec2(0.0, eps_n)) * 0.042) - fbm((xz - vec2(0.0, eps_n)) * 0.042))
                   + 0.45 * (noise2((xz + vec2(0.0, 0.15)) * 0.22) - noise2((xz - vec2(0.0, 0.15)) * 0.22));
        float detail_strength = mix(0.65, 1.15, rock_w) * (1.0 - urban_flat);
        land_N = normalize(geo_N + vec3(-nx_d * detail_strength, 0.0, -nz_d * detail_strength));
    }

    out_N = normalize(mix(land_N, nile_norm, nile_water_m));
    out_N = normalize(mix(out_N, w_norm, v_water_mask));
    out_nile_water = nile_water_m;
    float snow_rough = mix(0.84, 0.30, snow_w * (0.45 + 0.55 * snow_climate));
    out_rough = mix(mix(snow_rough, 0.54, rock_w), 0.09, v_water_mask);
    out_rough = mix(out_rough, 0.50, city_mask);
    out_rough = mix(out_rough, 0.38, rw_total);
    out_rough = mix(out_rough, 0.085, nile_water_m);

    // Wet glossy runway, apron & damp ground specular sheen during Rainy / Thunderstorm
    if (u_wetness > 0.01 && v_water_mask < 0.5) {
        float wet_tarmac = clamp(max(rw_total, city_mask * 0.75), 0.0, 1.0);
        col *= mix(1.0, 0.72, u_wetness * (0.35 + 0.65 * wet_tarmac));
        float wet_fresnel = pow(1.0 - max(dot(out_N, V), 0.0), 3.6);
        vec3 wet_sky_r = shade_sky(reflect(-V, out_N), L);
        col = mix(col, wet_sky_r * 0.62, u_wetness * wet_fresnel * (0.14 + 0.42 * wet_tarmac));
        out_rough = mix(out_rough, mix(0.28, 0.08, wet_tarmac), u_wetness * 0.85);
    }

    out_ice_spec = clamp(snow_climate * (snow_w * 0.55 + mtn_region * 0.45) * (1.0 - v_water_mask) * (1.0 - urban_flat), 0.0, 1.0);
    return col;
}

void main() {
    if (u_sky_mode > 0.5) {
        vec3 view_dir = normalize(v_world_pos - u_cam_pos);
        vec3 sky_col = shade_sky(view_dir, u_light_dir) * u_exposure;
        sky_col = mix(sky_col, vec3(0.02, 0.16, 0.30), u_underwater_factor * 0.85);
        sky_col = pow(aces_tone_map(sky_col), vec3(1.0 / 2.2));
        fragColor = vec4(sky_col, 1.0);
        return;
    }

    if (u_cloud_mode > 0.5) {
        vec2 uv = v_world_pos.xz * 0.00075 + vec2(u_time * 0.010, -u_time * 0.006) * u_cloud_speed;
        float c1 = fbm(uv);
        float c2 = noise2(uv * 2.8 - vec2(u_time * 0.015 * u_cloud_speed, 0.0));
        float density = c1 * 0.72 + c2 * 0.28;
        float lo = mix(0.55, 0.26, u_cloud_cover);
        float hi = mix(0.80, 0.58, u_cloud_cover);
        float alpha = smoothstep(lo, hi, density);
        float dist = length(v_world_pos.xz - u_cam_pos.xz);
        float dist_fade = (1.0 - smoothstep(4800.0, 10800.0, dist)) * smoothstep(260.0, 950.0, dist);
        alpha *= dist_fade * mix(0.68, 0.94, u_cloud_cover) * (1.0 - u_underwater_factor);
        if (alpha < 0.02) {
            discard;
        }
        float top_lit = clamp(0.36 + 0.64 * c1, 0.0, 1.0);
        vec3 day_c = mix(vec3(0.46, 0.53, 0.62), vec3(0.96, 0.94, 0.91), top_lit);
        day_c = mix(day_c, vec3(0.44, 0.48, 0.54), u_weather_haze * 0.52);
        vec3 storm_c = mix(vec3(0.08, 0.10, 0.14), vec3(0.24, 0.28, 0.36), top_lit);
        day_c = mix(day_c, storm_c, u_storm_dark * 0.88);
        vec3 sunset_c = mix(vec3(0.24, 0.15, 0.26), vec3(0.96, 0.48, 0.24), top_lit);
        sunset_c = mix(sunset_c, storm_c, u_storm_dark * 0.75);
        vec3 night_c = mix(vec3(0.015, 0.024, 0.052), vec3(0.055, 0.082, 0.150), top_lit);
        vec3 lit_cloud = mix(day_c, sunset_c, u_twilight_factor);
        lit_cloud = mix(lit_cloud, night_c, u_night_factor);
        vec3 cloud_elec = mix(vec3(0.48, 0.88, 1.55), vec3(1.85, 2.15, 2.65), clamp(u_lightning_flash * 0.65, 0.0, 1.0));
        lit_cloud += cloud_elec * u_lightning_flash * (0.65 + 0.85 * top_lit);
        vec3 final_c = pow(aces_tone_map(lit_cloud * u_exposure), vec3(1.0 / 2.2));
        fragColor = vec4(final_c, alpha);
        return;
    }

    if (u_neon_mode > 0.5) {
        float pulse = 0.90 + 0.10 * sin(u_time * 4.5);
        vec3 neon_col = u_color * pulse * (1.0 + u_night_factor * 0.65);
        vec3 final_c = pow(aces_tone_map(neon_col * u_exposure), vec3(1.0 / 2.2));
        fragColor = vec4(final_c, clamp(u_alpha, 0.0, 1.0));
        return;
    }

    if (u_light_beacon_mode > 0.5) {
        // Real aviation point-light starburst (hot white core + colored bloom + 4-point optical diffraction rays)
        vec2 c = v_texcoord * 2.0 - 1.0;
        float r = length(c);
        float core_dot = exp(-r * r * 18.0);
        float inner_halo = exp(-r * r * 8.0) * 0.82;
        float outer_halo = exp(-r * r * 3.4) * 0.40;
        float ray_h = exp(-abs(c.y) * 20.0) * exp(-abs(c.x) * 3.0);
        float ray_v = exp(-abs(c.x) * 20.0) * exp(-abs(c.y) * 3.0);
        float diag1 = exp(-abs(c.x + c.y) * 18.0) * exp(-r * 3.8) * 0.48;
        float diag2 = exp(-abs(c.x - c.y) * 18.0) * exp(-r * 3.8) * 0.48;
        float star_rays = (ray_h + ray_v + diag1 + diag2) * 0.58;

        float glow_scale = 0.95 + u_night_factor * 2.45 + u_twilight_factor * 1.65;
        vec3 hot_col = mix(u_color, vec3(1.0, 0.98, 0.96), clamp(core_dot * 0.45, 0.0, 0.45));
        vec3 beacon_col = hot_col * (core_dot * 2.5 + inner_halo * 0.85 + outer_halo * 0.55 + star_rays * 0.72) * glow_scale * u_exposure;
        beacon_col = pow(aces_tone_map(beacon_col), vec3(1.0 / 2.2));
        float alpha = clamp(core_dot + inner_halo * 0.75 + outer_halo * 0.45 + star_rays * 0.65, 0.0, 1.0) * clamp(u_alpha, 0.0, 1.0);
        if (alpha < 0.02) {
            discard;
        }
        fragColor = vec4(beacon_col, alpha);
        return;
    }

    vec3 N = normalize(v_normal);
    if (u_ground_mode > 0.5) {
        // Terrain normals must always face upward (+Y) so flat deserts/beaches never flip dark!
        if (N.y < 0.0) {
            N = -N;
        }
    } else if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 L = normalize(u_light_dir);
    vec3 M = normalize(u_moon_dir);
    vec3 fill_L = normalize(vec3(-0.65, 0.34, -0.55));
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 H = normalize(L + V);
    vec3 Hm = normalize(M + V);

    vec3 base_col;
    float roughness = 0.55;
    float ice_spec = 0.0;
    float nile_water_w = 0.0;
    vec3 night_emissive = vec3(0.0);

    if (u_ground_mode > 0.5) {
        base_col = shade_world_terrain(v_world_pos, N, V, L, roughness, N, ice_spec, nile_water_w, night_emissive);
    } else {
        base_col = u_color;
        if (u_use_tex > 0.5) {
            vec3 tex_sample = texture(u_tex, v_texcoord).rgb;
            base_col = pow(clamp(tex_sample, 0.0, 1.0), vec3(1.18)) * 1.15;
        } else if (u_glass_boost > 0.01) {
            vec3 solid_col = clamp(base_col, 0.16, 0.78);
            float win_row = step(0.44, fract(v_world_pos.y * 0.24));
            float win_col = step(0.40, fract((v_world_pos.x + v_world_pos.z) * 0.22));
            float win_hash = hash21(floor(vec2((v_world_pos.x + v_world_pos.z) * 0.22, v_world_pos.y * 0.24)));
            float is_win = win_row * win_col * (1.0 - smoothstep(0.25, 0.85, abs(N.y)));

            float lit_chance = mix(0.22, 0.68, u_night_factor);
            float is_lit = step(1.0 - lit_chance, win_hash);
            vec3 win_col_rgb = mix(vec3(0.05, 0.12, 0.22), vec3(1.0, 0.78, 0.32), is_lit);
            base_col = mix(solid_col, win_col_rgb, is_win * clamp(u_glass_boost + u_night_factor * 0.55, 0.0, 0.92));

            float emit_strength = clamp(u_night_factor * 1.25 + u_twilight_factor * 0.35, 0.0, 1.5);
            night_emissive += is_win * is_lit * vec3(1.0, 0.76, 0.30) * emit_strength * 0.85;
        } else {
            float panel_seam = (1.0 - smoothstep(0.02, 0.06, abs(fract(v_world_pos.y * 0.18) - 0.5))) * 0.12;
            float surface_grime = (noise2(v_world_pos.xz * 0.09 + vec2(v_world_pos.y * 0.05)) - 0.5) * 0.14;
            base_col *= (1.0 - panel_seam + surface_grime);
        }

        float ground_ao = mix(0.62, 1.0, smoothstep(0.0, 9.0, max(v_world_pos.y, 0.0)));
        base_col *= ground_ao;

        if (u_use_rough_tex > 0.5) {
            roughness = clamp(texture(u_rough_tex, v_texcoord).r, 0.25, 0.96);
        } else if (u_metallic_boost > 0.5) {
            roughness = 0.22;
        } else {
            roughness = 0.56;
        }
    }

    vec3 R = reflect(-V, N);
    float shadow = compute_shadow(v_light_pos, N, L);

    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 day_sky_amb = vec3(0.24, 0.35, 0.50);
    vec3 sunset_sky_amb = vec3(0.34, 0.19, 0.25);
    vec3 night_sky_amb = vec3(0.035, 0.058, 0.125);
    vec3 sky_amb = mix(day_sky_amb, sunset_sky_amb, u_twilight_factor);
    sky_amb = mix(sky_amb, night_sky_amb, u_night_factor);

    vec3 gnd_amb = mix(vec3(0.09, 0.11, 0.13), vec3(0.014, 0.020, 0.035), u_night_factor);
    vec3 ambient = mix(gnd_amb, sky_amb, hemi);

    float sun_power = clamp(smoothstep(-0.08, 0.26, L.y), 0.0, 1.0) * (1.0 - u_night_factor * 0.88) * u_sun_dim * (1.0 - u_storm_dark * 0.62);
    float moon_power = clamp(smoothstep(-0.05, 0.20, M.y), 0.0, 1.0) * u_night_factor * 0.30;

    float diff = max(dot(N, L), 0.0) * shadow * sun_power;
    float moon_diff = max(dot(N, M), 0.0) * moon_power;
    float fill_diff = max(dot(N, fill_L), 0.0) * 0.12 * (1.0 - u_night_factor * 0.72);

    float shininess = mix(240.0, 22.0, roughness);
    float spec_weight = mix(0.58, 0.02, roughness) * shadow * sun_power;
    float spec = pow(max(dot(N, H), 0.0), shininess) * spec_weight;

    float moon_spec = pow(max(dot(N, Hm), 0.0), mix(180.0, 32.0, roughness))
                    * (max(v_water_mask, nile_water_w) * 0.65 + ice_spec * 0.25) * moon_power;
    float ice_glint = pow(max(dot(N, H), 0.0), 96.0) * ice_spec * 0.26 * sun_power;

    // Dynamic explosion point-light flash + electric cyan-blue Thunderstorm lightning illumination
    vec3 flash_light = vec3(0.55, 0.96, 1.65) * u_lightning_flash * (0.55 + 0.65 * max(N.y * 0.5 + 0.5, 0.25));
    if (u_flash_intensity > 0.01) {
        vec3 to_f = u_flash_pos - v_world_pos;
        float fd = length(to_f);
        float atten = 1.0 / (1.0 + 0.00018 * fd * fd);
        float ndf = max(dot(N, normalize(to_f)), 0.15);
        flash_light += vec3(2.8, 1.25, 0.35) * u_flash_intensity * atten * ndf;
    }

    vec3 sun_tint = get_sun_tint();
    vec3 col = base_col * (ambient * 0.52 + sun_tint * diff * 0.78 + vec3(0.58, 0.72, 0.95) * moon_diff + vec3(fill_diff * 0.36) + flash_light)
             + sun_tint * (spec + ice_glint)
             + vec3(0.75, 0.86, 1.0) * moon_spec
             + night_emissive;

    if (u_metallic_boost > 0.5) {
        float fresnel_m = pow(1.0 - max(dot(N, V), 0.0), 3.0);
        vec3 env_refl = shade_sky(R, L);
        float refl_amt = clamp(0.16 + 0.34 * fresnel_m, 0.0, 0.46) * mix(0.45, 1.0, shadow);
        col = mix(col, env_refl, refl_amt);
    }

    // Aerial perspective, volumetric-style low-altitude ground fog & underwater blue-tint damping
    vec3 to_frag = v_world_pos - u_cam_pos;
    float dist = length(to_frag);
    float fog_start = mix(5600.0, 380.0, clamp(max(u_weather_haze * 0.65, u_fog_density), 0.0, 1.0));
    float fog_end = mix(14200.0, 3200.0, clamp(max(u_weather_haze * 0.55, u_fog_density), 0.0, 1.0));
    float dist_fog = smoothstep(fog_start, fog_end, dist);
    float ground_mist = u_fog_density * exp(-max(v_world_pos.y, 0.0) * 0.0075) * smoothstep(120.0, 1500.0, dist) * 0.85;
    float fog_factor = clamp(max(dist_fog, ground_mist), 0.0, 0.98);
    vec3 horizon_dir = normalize(vec3(to_frag.x, 0.03, to_frag.z));
    vec3 horizon_col = shade_sky(horizon_dir, L);
    col = mix(col, horizon_col, fog_factor);

    if (u_underwater_factor > 0.01) {
        float uw_fog = smoothstep(8.0, 140.0, dist);
        vec3 uw_col = vec3(0.02, 0.18, 0.32);
        col = mix(col * vec3(0.45, 0.82, 1.05), uw_col, clamp(uw_fog * 0.8 + u_underwater_factor * 0.45, 0.0, 0.92));
    }

    col = pow(aces_tone_map(col * u_exposure), vec3(1.0 / 2.2));
    fragColor = vec4(col, clamp(u_alpha, 0.0, 1.0));
}
"""

NEON_SPLASH_VERTEX_SHADER = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

NEON_SPLASH_FRAGMENT_SHADER = """
#version 330
in vec2 v_uv;

uniform float u_time;
uniform float u_env;         // Overall fade-in * fade-out envelope [0..1]
uniform float u_text_env;    // Subtitle reveal envelope after AM appears [0..1]
uniform float u_beat_pulse;  // 120 BPM beat pulse [0..1]
uniform float u_aspect;      // WIDTH / HEIGHT
uniform float u_wipe_x;      // Screen X of 3D fly-through aircraft (-0.5 = Stage 1 full name, 0..1 = wiping into AM, 1.5 = Stage 2 AM hold)
uniform float u_wipe_glow;   // Luminous jet-wake ribbon intensity during the 3D plane fly-through [0..1]
uniform sampler2D u_text_tex;
uniform sampler2D u_bloom_tex;
uniform sampler2D u_fullname_tex;
uniform sampler2D u_fullname_bloom;

out vec4 fragColor;

float sdRoundedBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

// Analytical 5-point star SDF (Inigo Quilez exact formula — zero aliasing at any resolution)
float sdStar5(vec2 p, float r, float rf) {
    const vec2 k1 = vec2(0.809016994375, -0.587785252292);
    const vec2 k2 = vec2(-k1.x, k1.y);
    p.x = abs(p.x);
    p -= 2.0 * max(dot(k1, p), 0.0) * k1;
    p -= 2.0 * max(dot(k2, p), 0.0) * k2;
    p.x = abs(p.x);
    p.y -= r;
    vec2 ba = rf * vec2(-k1.y, k1.x) - vec2(0.0, 1.0);
    float h = clamp(dot(p, ba) / dot(ba, ba), 0.0, r);
    return length(p - ba * h) * sign(p.y * ba.x - p.x * ba.y);
}

void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec2 p = vec2((uv.x - 0.5) * u_aspect, (0.5 - uv.y));

    // Smooth velvety midnight-slate studio backdrop with soft radial vignette
    float bg_r = length(p * vec2(0.75, 1.0));
    vec3 bg = mix(vec3(0.112, 0.106, 0.162), vec3(0.038, 0.035, 0.064), smoothstep(0.0, 0.85, bg_r));

    // Soft feathered wipe mask driven directly by the 3D aircraft streaking left -> right across screen!
    // reveal_am = 1.0 behind the plane (left of u_wipe_x); show_full = 1.0 ahead of the plane (right of u_wipe_x)
    float reveal_am = 1.0 - smoothstep(u_wipe_x - 0.075, u_wipe_x + 0.035, uv.x);
    float show_full = smoothstep(u_wipe_x - 0.020, u_wipe_x + 0.075, uv.x);

    vec3 col = bg;

    // -------------------------------------------------------------------------
    // STAGE 1: Full "ABDALLAH MOHAMED" Neon Reveal + Smooth Diagonal Light Sweep
    // -------------------------------------------------------------------------
    if (show_full > 0.002) {
        vec4 fn_core = texture(u_fullname_tex, uv);
        vec4 fn_bloom = texture(u_fullname_bloom, uv);
        float fn_grad = clamp(uv.x * 1.15 - 0.08, 0.0, 1.0);
        vec3 fn_neon = mix(vec3(1.00, 0.62, 0.14), vec3(1.00, 0.16, 0.84), fn_grad);

        // Soft background studio aura behind full name
        float fn_aura = exp(-length(p * vec2(0.55, 2.2)) * 3.4) * (0.28 + 0.12 * u_beat_pulse);
        col += fn_neon * fn_aura * show_full;

        // Animated diagonal light sweep across "ABDALLAH MOHAMED"
        float sw_x = mod(u_time * 0.72, 1.8) - 0.4;
        float sw_band = exp(-abs((uv.x - uv.y * 0.25) - sw_x) * 14.0);
        vec3 fn_lit = fn_core.rgb + vec3(1.0, 0.94, 0.86) * sw_band * 0.55;

        col += (fn_bloom.rgb * fn_bloom.a) * fn_neon * (1.28 + 0.36 * u_beat_pulse) * show_full;
        col = mix(col, fn_lit, clamp(fn_core.a * show_full, 0.0, 1.0));
    }

    // -------------------------------------------------------------------------
    // STAGE 2: Smooth Rockstar-Style Neon "AM" Rounded-Square + Star Emblem
    // -------------------------------------------------------------------------
    if (reveal_am > 0.002) {
        float scale_b = 1.0 + u_beat_pulse * 0.022;
        vec2 badge_center = vec2(0.0, 0.068);
        vec2 bp = (p - badge_center) / scale_b;

        float d_box = sdRoundedBox(bp, vec2(0.188, 0.188), 0.044);
        float abs_box = abs(d_box);

        float grad_t = clamp((-bp.x * 0.72 + bp.y * 0.88) / 0.36 + 0.50, 0.0, 1.0);
        vec3 col_magenta = vec3(1.00, 0.12, 0.84);
        vec3 col_purple  = vec3(0.66, 0.14, 1.00);
        vec3 col_amber   = vec3(1.00, 0.62, 0.12);
        vec3 neon_col = mix(mix(col_purple, col_magenta, smoothstep(0.0, 0.55, grad_t)), col_amber, smoothstep(0.32, 0.92, grad_t));

        float aura_wide = exp(-max(d_box, 0.0) * 7.2) * (0.56 + 0.24 * u_beat_pulse);
        float aura_mid  = exp(-abs_box * 22.0) * (0.72 + 0.28 * u_beat_pulse);
        float aura_hot  = exp(-abs_box * 68.0) * (0.85 + 0.25 * u_beat_pulse);

        vec3 am_col = bg + neon_col * aura_wide * 0.62;

        float inside_box = smoothstep(0.003, -0.003, d_box);
        vec3 interior = mix(vec3(0.095, 0.088, 0.135), vec3(0.145, 0.132, 0.195), smoothstep(-0.20, 0.20, bp.y - bp.x * 0.4));
        float sweep_c = mod(u_time * 0.62, 1.65) - 0.82;
        float sweep_d = abs((bp.x * 0.78 + bp.y * 0.62) - sweep_c);
        float sheen = exp(-sweep_d * 24.0) * 0.22 * inside_box;
        am_col = mix(am_col, interior + neon_col * aura_mid * 0.22 + vec3(1.0, 0.92, 0.86) * sheen, inside_box);

        float tube_core = smoothstep(0.0085, 0.0022, abs_box);
        am_col += neon_col * (aura_mid * 0.68 + aura_hot * 0.95);
        am_col = mix(am_col, vec3(1.0, 0.97, 0.98), clamp(tube_core * 0.96, 0.0, 1.0));

        vec4 t_core = texture(u_text_tex, uv);
        vec4 t_bloom = texture(u_bloom_tex, uv);
        float is_sub = smoothstep(0.62, 0.67, uv.y);
        float t_fade = mix(1.0, u_text_env, is_sub);
        vec3 text_glow_tint = mix(neon_col, vec3(1.0, 0.36, 0.86), is_sub * 0.65);
        am_col += (t_bloom.rgb * t_bloom.a) * text_glow_tint * (1.25 + 0.40 * u_beat_pulse) * t_fade;
        am_col = mix(am_col, t_core.rgb, clamp(t_core.a * t_fade, 0.0, 1.0));

        vec2 sp = (bp - vec2(0.118, -0.106));
        float ang = -0.10;
        mat2 srot = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));
        sp = srot * sp;
        float d_star = sdStar5(sp, 0.066, 0.42);
        float abs_star = abs(d_star);
        float star_in = smoothstep(0.003, -0.003, d_star);
        vec3 star_neon = vec3(1.00, 0.16, 0.88);
        am_col = mix(am_col, vec3(0.13, 0.09, 0.18), star_in * 0.84);
        am_col += star_neon * (exp(-abs_star * 26.0) * (0.78 + 0.30 * u_beat_pulse) + exp(-abs_star * 78.0) * 0.95);
        float star_core = smoothstep(0.0062, 0.0014, abs_star);
        am_col = mix(am_col, vec3(1.0, 0.96, 1.0), clamp(star_core * 0.98, 0.0, 1.0));

        col = mix(col, am_col, reveal_am);
    }

    // Luminous neon jet-wake energy sweep right along the 3D aircraft fly-through edge!
    if (u_wipe_glow > 0.01) {
        float dx_w = uv.x - u_wipe_x;
        // Soft vertical luminous wipe curtain + dual silk-smooth jet contrail beams behind the 3D aircraft!
        float wake_core = exp(-abs(dx_w) * 28.0) * exp(-abs(uv.y - 0.44) * 2.4);
        float trail_env = smoothstep(0.02, -0.06, dx_w) * exp(-max(-dx_w, 0.0) * 5.2);
        float trail_top = exp(-abs(uv.y - 0.415) * 85.0) * trail_env;
        float trail_bot = exp(-abs(uv.y - 0.468) * 85.0) * trail_env;
        float trail_halo = exp(-abs(uv.y - 0.442) * 18.0) * trail_env * 0.42;
        vec3 wake_col = mix(vec3(1.00, 0.65, 0.18), vec3(1.00, 0.22, 0.86), clamp(abs(dx_w) * 4.5, 0.0, 1.0));
        col += wake_col * (wake_core * 0.82 + trail_halo) * u_wipe_glow;
        col += vec3(1.00, 0.45, 0.92) * trail_top * 0.95 * u_wipe_glow;
        col += vec3(1.00, 0.82, 0.36) * trail_bot * 0.95 * u_wipe_glow;
    }

    // Filmic soft tone-mapping + smooth fade-in/fade-out
    col = col / (vec3(1.0) + col * 0.22);
    col *= clamp(u_env, 0.0, 1.0);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
