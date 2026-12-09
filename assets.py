import math
import os
import moderngl
import numpy as np
from PIL import Image, ImageFilter

_TEXTURE_CACHE = {}


def _is_sky_or_env_name(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("sky", "hdri", "lookout", "panorama", "env"))


def _is_road_name(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in ("road", "street", "highway", "aerial"))


def box_vao(ctx, main_prog, shadow_prog, sx: float, sy: float, sz: float):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    p = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz),  (hx, -hy, hz),  (hx, hy, hz),  (-hx, hy, hz),
    ]
    # Strictly counter-clockwise outward-facing winding for every face
    faces = [
        (1, 0, 3, 2, (0.0, 0.0, -1.0)),
        (4, 5, 6, 7, (0.0, 0.0, 1.0)),
        (0, 4, 7, 3, (-1.0, 0.0, 0.0)),
        (5, 1, 2, 6, (1.0, 0.0, 0.0)),
        (3, 7, 6, 2, (0.0, 1.0, 0.0)),
        (0, 1, 5, 4, (0.0, -1.0, 0.0)),
    ]
    verts = []
    for a, b, c, d, n in faces:
        for idx in (a, b, c, a, c, d):
            vx, vy, vz = p[idx]
            verts.extend([vx, vy, vz, n[0], n[1], n[2], 0.0, 0.0])
    vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
    main_vao = ctx.vertex_array(main_prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])
    shadow_vao = ctx.vertex_array(shadow_prog, [(vbo, "3f 3x4 2x4", "in_position")])
    return main_vao, shadow_vao


def build_runway_lights_vao(ctx, program, runways):
    """Builds a single batched VBO of 3D runway edge light fixtures."""
    verts = []
    hw, hh, hl = 0.45, 0.35, 0.45

    def add_cube(cx, cy, cz):
        corners = [
            (cx - hw, cy - hh, cz - hl), (cx + hw, cy - hh, cz - hl),
            (cx + hw, cy + hh, cz - hl), (cx - hw, cy + hh, cz - hl),
            (cx - hw, cy - hh, cz + hl), (cx + hw, cy - hh, cz + hl),
            (cx + hw, cy + hh, cz + hl), (cx - hw, cy + hh, cz + hl),
        ]
        f_idx = [
            (0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7),
            (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0),
        ]
        for a, b, c, d in f_idx:
            for idx in (a, b, c, a, c, d):
                px, py, pz = corners[idx]
                verts.extend([px, py, pz, 0.0, 1.0, 0.0, 0.0, 0.0])

    for r_cx, z_min, z_max, half_w, ang in runways:
        c = math.cos(ang)
        s = math.sin(ang)
        z_mid = 0.5 * (z_min + z_max)
        half_len = 0.5 * (z_max - z_min)

        z_val = -half_len
        while z_val <= half_len + 0.01:
            for side in (-1.0, 1.0):
                lx = side * (half_w + 1.4)
                lz = z_val
                wx = r_cx + (c * lx - s * lz)
                wz = z_mid + (s * lx + c * lz)
                add_cube(wx, 0.35, wz)
            z_val += 30.0

    if not verts:
        return None
    vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
    return ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])


def terrain_grid_vao(ctx, program, size: float = 8000.0, grid_res: int = 360):
    """Subdivided world grid so the vertex shader can displace 3D mountains and waves."""
    hs = size * 0.5
    xs = np.linspace(-hs, hs, grid_res + 1, dtype=np.float32)
    zs = np.linspace(-hs, hs, grid_res + 1, dtype=np.float32)

    x0 = xs[:-1][:, None]
    x1 = xs[1:][:, None]
    z0 = zs[:-1][None, :]
    z1 = zs[1:][None, :]

    u0 = np.linspace(0.0, 1.0, grid_res + 1, dtype=np.float32)[:-1][:, None]
    u1 = np.linspace(0.0, 1.0, grid_res + 1, dtype=np.float32)[1:][:, None]
    v0 = np.linspace(0.0, 1.0, grid_res + 1, dtype=np.float32)[:-1][None, :]
    v1 = np.linspace(0.0, 1.0, grid_res + 1, dtype=np.float32)[1:][None, :]

    xx0, zz0 = np.broadcast_arrays(x0, z0)
    xx1, zz1 = np.broadcast_arrays(x1, z1)
    uu0, vv0 = np.broadcast_arrays(u0, v0)
    uu1, vv1 = np.broadcast_arrays(u1, v1)

    quads = np.empty((grid_res, grid_res, 6, 8), dtype=np.float32)

    # Strictly CCW winding when viewed from above (+Y normal front-facing!)
    quads[:, :, 0, 0:3] = np.stack([xx0, np.zeros_like(xx0), zz0], axis=-1)
    quads[:, :, 0, 3:6] = (0.0, 1.0, 0.0)
    quads[:, :, 0, 6:8] = np.stack([uu0, vv0], axis=-1)

    quads[:, :, 1, 0:3] = np.stack([xx0, np.zeros_like(xx0), zz1], axis=-1)
    quads[:, :, 1, 3:6] = (0.0, 1.0, 0.0)
    quads[:, :, 1, 6:8] = np.stack([uu0, vv1], axis=-1)

    quads[:, :, 2, 0:3] = np.stack([xx1, np.zeros_like(xx1), zz1], axis=-1)
    quads[:, :, 2, 3:6] = (0.0, 1.0, 0.0)
    quads[:, :, 2, 6:8] = np.stack([uu1, vv1], axis=-1)

    quads[:, :, 3, 0:3] = np.stack([xx0, np.zeros_like(xx0), zz0], axis=-1)
    quads[:, :, 3, 3:6] = (0.0, 1.0, 0.0)
    quads[:, :, 3, 6:8] = np.stack([uu0, vv0], axis=-1)

    quads[:, :, 4, 0:3] = np.stack([xx1, np.zeros_like(xx1), zz1], axis=-1)
    quads[:, :, 4, 3:6] = (0.0, 1.0, 0.0)
    quads[:, :, 4, 6:8] = np.stack([uu1, vv1], axis=-1)

    quads[:, :, 5, 0:3] = np.stack([xx1, np.zeros_like(xx1), zz0], axis=-1)
    quads[:, :, 5, 3:6] = (0.0, 1.0, 0.0)
    quads[:, :, 5, 6:8] = np.stack([uu1, vv0], axis=-1)

    vbo = ctx.buffer(quads.tobytes())
    return ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])


def sky_sphere_vao(ctx, program, radius: float = 4600.0, stacks: int = 24, sectors: int = 36):
    verts = []
    for i in range(stacks):
        phi0 = math.pi * (i / stacks) - math.pi * 0.5
        phi1 = math.pi * ((i + 1) / stacks) - math.pi * 0.5
        for j in range(sectors):
            th0 = 2.0 * math.pi * (j / sectors)
            th1 = 2.0 * math.pi * ((j + 1) / sectors)

            pts = []
            for ph, th in ((phi0, th0), (phi1, th0), (phi1, th1), (phi0, th1)):
                x = radius * math.cos(ph) * math.cos(th)
                y = radius * math.sin(ph)
                z = radius * math.cos(ph) * math.sin(th)
                pts.append((x, y, z))

            for idx in (0, 1, 2, 0, 2, 3):
                px, py, pz = pts[idx]
                verts.extend([px, py, pz, 0.0, 1.0, 0.0, 0.0, 0.0])

    vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
    return ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])


def create_dummy_texture(ctx):
    tex = ctx.texture((1, 1), 4, b"\xff\xff\xff\xff")
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    return tex


def create_world_map_texture(ctx, atlas_u8: np.ndarray):
    """Uploads the 512x256 RGBA Full-Earth geography atlas to OpenGL."""
    h, w, _ = atlas_u8.shape
    tex = ctx.texture((w, h), 4, np.ascontiguousarray(atlas_u8).tobytes())
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = True
    tex.repeat_y = False
    return tex


def process_cockpit_chroma_key(png_path: str, width: int, height: int) -> np.ndarray | None:
    """
    Loads cockpit.png and applies surgical green-screen chroma-keying with edge feathering
    and green spill suppression strictly on the windshield region (protecting all lower
    illuminated green Airbus ND/EICAS instruments). Returns RGBA uint8 array (H, W, 4).
    """
    if not png_path or not os.path.isfile(png_path):
        return None
    with Image.open(png_path) as raw_img:
        img = raw_img.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32).copy()

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    h, w = r.shape
    yy = np.arange(h)[:, None]
    g_excess = g - np.maximum(r, b)

    # Identify pure chroma-screen windshield core in upper 62% of frame
    core = (g > 165.0) & (g_excess > 85.0) & (yy < int(h * 0.62))

    # Dilate windshield core for alpha keying (5px) and wider green bounce-spill suppression (9px)
    core_img = Image.fromarray((core.astype(np.uint8) * 255), mode="L")
    zone = np.asarray(core_img.filter(ImageFilter.MaxFilter(11))) > 0
    spill_zone = (np.asarray(core_img.filter(ImageFilter.MaxFilter(19))) > 0) & (yy < int(h * 0.62))

    # Smooth feathered alpha ramp inside windshield zone
    key_a = np.clip((42.0 - g_excess) / 32.0, 0.0, 1.0) * 255.0
    alpha = np.where(zone, key_a, 255.0)

    # Green spill suppression along pillar & glareshield borders (zero green halo!)
    max_rb = np.maximum(r, b)
    spill = spill_zone & (g > max_rb)
    arr[:, :, 1] = np.where(spill, np.minimum(g, max_rb * 0.96 + 2.0), g)
    arr[:, :, 3] = alpha
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def load_cockpit_photo_texture(ctx, png_path: str, width: int, height: int):
    """Loads & chroma-keys cockpit.png ONCE at startup into a GPU OpenGL texture."""
    rgba = process_cockpit_chroma_key(png_path, width, height)
    if rgba is None:
        return None
    # Flip top-to-bottom for OpenGL bottom-left UV origin
    flipped = np.ascontiguousarray(rgba[::-1, :, :])
    tex = ctx.texture((width, height), 4, flipped.tobytes())
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    return tex


def sphere_vao(ctx, program, radius: float = 1.0, stacks: int = 8, sectors: int = 12):
    """Low-poly 3D sphere VAO for explosion fireballs, smoke plumes, and water splashes."""
    verts = []
    for i in range(stacks):
        phi0 = math.pi * (i / stacks) - math.pi * 0.5
        phi1 = math.pi * ((i + 1) / stacks) - math.pi * 0.5
        for j in range(sectors):
            th0 = 2.0 * math.pi * (j / sectors)
            th1 = 2.0 * math.pi * ((j + 1) / sectors)
            pts = []
            for ph, th in ((phi0, th0), (phi1, th0), (phi1, th1), (phi0, th1)):
                nx = math.cos(ph) * math.cos(th)
                ny = math.sin(ph)
                nz = math.cos(ph) * math.sin(th)
                pts.append((radius * nx, radius * ny, radius * nz, nx, ny, nz))
            for idx in (0, 1, 2, 0, 2, 3):
                px, py, pz, nx, ny, nz = pts[idx]
                verts.extend([px, py, pz, nx, ny, nz, 0.0, 0.0])
    vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
    return ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])


def foam_ring_vao(ctx, program, inner_r: float = 0.70, outer_r: float = 1.0, segments: int = 28):
    """Flat horizontal ring VAO for expanding ocean ditching foam ripples."""
    verts = []
    for i in range(segments):
        a0 = 2.0 * math.pi * (i / segments)
        a1 = 2.0 * math.pi * ((i + 1) / segments)
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p0 = (inner_r * c0, 0.0, inner_r * s0)
        p1 = (outer_r * c0, 0.0, outer_r * s0)
        p2 = (outer_r * c1, 0.0, outer_r * s1)
        p3 = (inner_r * c1, 0.0, inner_r * s1)
        for px, py, pz in (p0, p1, p2, p0, p2, p3):
            verts.extend([px, py, pz, 0.0, 1.0, 0.0, 0.0, 0.0])
    vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
    return ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])


def billboard_light_vao(ctx, program):
    """Unit UV-mapped billboard quad in XY centered at origin for aviation starburst lights (u_light_beacon_mode=1)."""
    verts = np.array([
        -0.5, -0.5, 0.0,  0.0, 0.0, 1.0,  0.0, 0.0,
         0.5, -0.5, 0.0,  0.0, 0.0, 1.0,  1.0, 0.0,
         0.5,  0.5, 0.0,  0.0, 0.0, 1.0,  1.0, 1.0,
        -0.5, -0.5, 0.0,  0.0, 0.0, 1.0,  0.0, 0.0,
         0.5,  0.5, 0.0,  0.0, 0.0, 1.0,  1.0, 1.0,
        -0.5,  0.5, 0.0,  0.0, 0.0, 1.0,  0.0, 1.0,
    ], dtype=np.float32)
    vbo = ctx.buffer(verts.tobytes())
    return ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])


def build_airport_runway_lighting_vaos(ctx, program, airports: list[dict]) -> dict:
    """
    Builds realistic ICAO/FAA night dotted runway centerline, touchdown zone, edge, green threshold,
    extended ALSF-2 approach crossbars, red side-row/PAPI, and blue-green taxiway lights across
    all 195 world airports snapped FLUSH onto exact runway/ground elevation (y = ground_y + eps)
    with crisp tight starburst quads (zero floating or misaligned dots!).
    """
    from missions import evaluate_world_point

    # 3 orthogonal crossed quads per point light, lifted cleanly above runway_y so bottom NEVER dips below y = 0!
    q_xy = np.array([
        (-1, -0.22, 0, 0, 0), (1, -0.22, 0, 1, 0), (1, 1.02, 0, 1, 1),
        (-1, -0.22, 0, 0, 0), (1,  1.02, 0, 1, 1), (-1, 1.02, 0, 0, 1),
    ], dtype=np.float32)
    q_zy = np.array([
        (0, -0.22, -1, 0, 0), (0, -0.22, 1, 1, 0), (0, 1.02, 1, 1, 1),
        (0, -0.22, -1, 0, 0), (0,  1.02, 1, 1, 1), (0, 1.02, -1, 0, 1),
    ], dtype=np.float32)
    q_xz = np.array([
        (-1, 0.04, -1, 0, 0), (1, 0.04, -1, 1, 0), (1, 0.04, 1, 1, 1),
        (-1, 0.04, -1, 0, 0), (1, 0.04,  1, 1, 1), (-1, 0.04, 1, 0, 1),
    ], dtype=np.float32)
    star_template = np.concatenate([q_xy, q_zy, q_xz], axis=0)  # (18, 5): dx, dy, dz, u, v

    centers = {
        "centerline": [],
        "centerline_red": [],
        "edge": [],
        "edge_amber": [],
        "threshold": [],
        "approach_white": [],
        "approach_red": [],
        "tdz": [],
        "taxiway": [],
    }
    radii = {
        "centerline": 2.25,
        "centerline_red": 2.35,
        "edge": 2.45,
        "edge_amber": 2.45,
        "threshold": 2.55,
        "approach_white": 2.75,
        "approach_red": 2.60,
        "tdz": 2.15,
        "taxiway": 1.90,
    }
    per_airport_stats = []

    for ap in airports:
        ax, az = float(ap["pos"][0]), float(ap["pos"][1])
        rhl = float(ap.get("rwy_half_len", 620.0))
        rhw = float(ap.get("rwy_half_w", 28.0))
        # Flat runway surface is strictly y = 0.0; lift lights to +0.62m (+0.45m..+0.75m band) so bottom never clips asphalt!
        ry_flat = 0.62
        cl_cnt = 0
        ed_cnt = 0

        # 1) Dense full-length runway centerline dotted lights from -rhl+12 all the way to +rhl-12 every 18m!
        cl_step = 18.0
        n_cl = max(2, int(round((2.0 * rhl - 24.0) / cl_step)))
        for ci in range(n_cl + 1):
            t_u = ci / float(n_cl)
            z_off = (-rhl + 12.0) + t_u * (2.0 * rhl - 24.0)
            end_rem = rhl - abs(z_off)
            if end_rem < 90.0 or (end_rem < 216.0 and (ci % 2 == 1)):
                centers["centerline_red"].append((ax, ry_flat, az + z_off))
            else:
                centers["centerline"].append((ax, ry_flat, az + z_off))
            cl_cnt += 1

        # 2) Dense full-length left & right runway edge lights from -rhl to +rhl every 22m (exact 0.0 -> 1.0 span!)
        ed_step = 22.0
        n_ed = max(2, int(round((2.0 * rhl) / ed_step)))
        for ei in range(n_ed + 1):
            t_u = ei / float(n_ed)
            z_off = -rhl + t_u * (2.0 * rhl)
            end_rem = rhl - abs(z_off)
            bucket = "edge_amber" if end_rem < 180.0 else "edge"
            centers[bucket].append((ax - (rhw - 0.45), ry_flat + 0.04, az + z_off))
            centers[bucket].append((ax + (rhw - 0.45), ry_flat + 0.04, az + z_off))
            ed_cnt += 2

        # 3) Parallel blue/cyan taxiway edge lights snapped directly along BOTH apron taxiway lines (x = ax ± 110m)!
        tx_half_len = rhl * 0.52
        n_tx = max(2, int(round((2.0 * tx_half_len) / 36.0)))
        for side_tx in (-1.0, 1.0):
            tx_x = ax + side_tx * 110.0
            for ti in range(n_tx + 1):
                z_off = -tx_half_len + (ti / float(n_tx)) * (2.0 * tx_half_len)
                centers["taxiway"].append((tx_x - 8.5, ry_flat, az + z_off))
                centers["taxiway"].append((tx_x + 8.5, ry_flat, az + z_off))

        # 4) Threshold green bars, Touchdown Zone barrettes, PAPI, & Extended ALSF-2 Approach lights at BOTH ends!
        for end_sign in (-1.0, 1.0):
            tz = az + end_sign * (rhl - 2.0)
            # 11 crisp emerald-green threshold dots spanning exact full runway width (-rhw .. +rhw)
            for k in range(-5, 6):
                centers["threshold"].append((ax + k * (rhw * 0.195), ry_flat + 0.06, tz))

            # PAPI glide slope lights (2 red, 2 white flush on left side of each threshold)
            papi_z = az + end_sign * (rhl - 62.0)
            centers["approach_red"].append((ax - rhw - 12.0, ry_flat + 0.07, papi_z))
            centers["approach_red"].append((ax - rhw - 17.5, ry_flat + 0.07, papi_z))
            centers["approach_white"].append((ax - rhw - 23.0, ry_flat + 0.07, papi_z))
            centers["approach_white"].append((ax - rhw - 28.5, ry_flat + 0.07, papi_z))

            # Touchdown Zone (TDZ) twin parallel 3-dot white barrettes flush on runway (7 rows per end)
            for tdz_i in range(1, 8):
                tdz_z = az + end_sign * (rhl - tdz_i * 30.0)
                for side in (-1.0, 1.0):
                    for bx in (6.8, 10.0, 13.2):
                        centers["tdz"].append((ax + side * bx, ry_flat, tdz_z))

            # Extended ALSF-2 Approach Lights (12 rows = 336m outside BOTH thresholds, aligned to centerline!)
            for step_i in range(1, 13):
                ap_z = az + end_sign * (rhl + step_i * 28.0)
                if step_i * 28.0 <= 210.0:
                    ap_y = ry_flat + 0.06
                else:
                    g_ap = evaluate_world_point(ax, ap_z)
                    if g_ap["water_mask"] > 0.35:
                        continue
                    ap_y = max(float(g_ap["land_height"]), 0.0) + 0.65
                for cx_o in (-3.2, 0.0, 3.2):
                    centers["approach_white"].append((ax + cx_o, ap_y, ap_z))
                if step_i <= 6:
                    for side in (-1.0, 1.0):
                        for rx_o in (11.0, 14.8):
                            centers["approach_red"].append((ax + side * rx_o, ap_y, ap_z))
                if step_i in (4, 7, 10):
                    span_k = 5 if step_i == 7 else 3
                    for side in (-1.0, 1.0):
                        for wk in range(2, span_k + 2):
                            centers["approach_white"].append((ax + side * (wk * 4.8), ap_y, ap_z))

        per_airport_stats.append({
            "code": ap.get("code", "???"),
            "rhl": rhl,
            "centerline_count": cl_cnt,
            "edge_count": ed_cnt,
        })

    vaos = {"_stats": per_airport_stats}
    for key, pts_list in centers.items():
        if pts_list:
            c_arr = np.asarray(pts_list, dtype=np.float32)
            n = c_arr.shape[0]
            r = radii[key]
            offs = star_template[:, 0:3] * r
            uvs = star_template[:, 3:5]
            pos_all = c_arr[:, None, :] + offs[None, :, :]
            verts = np.zeros((n, 18, 8), dtype=np.float32)
            verts[:, :, 0:3] = pos_all
            # Store exact light bulb world center in in_normal (3:6) for distance-adaptive GPU sizing!
            verts[:, :, 3:6] = c_arr[:, None, :]
            verts[:, :, 6:8] = uvs[None, :, :]
            vbo = ctx.buffer(verts.tobytes())
            vaos[key] = ctx.vertex_array(program, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])
        else:
            vaos[key] = None
    return vaos


def create_shadow_map(ctx, res: int):
    depth_tex = ctx.depth_texture((res, res))
    depth_tex.compare_func = "le"
    depth_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    depth_tex.repeat_x = False
    depth_tex.repeat_y = False
    try:
        depth_tex.border_color = (1.0, 1.0, 1.0, 1.0)
    except Exception:
        pass
    fbo = ctx.framebuffer(depth_attachment=depth_tex)
    return depth_tex, fbo


def _apply_aniso(ctx, tex, max_aniso: float = 8.0):
    """Enables hardware anisotropic filtering on a texture for razor-sharp grazing angles in fullscreen."""
    try:
        ma = float(getattr(ctx, "max_anisotropy", 1.0))
        if ma > 1.0:
            tex.anisotropy = min(float(max_aniso), ma)
    except Exception:
        pass


def create_procedural_ground_textures(ctx, size: int = 1024):
    rng = np.random.default_rng(42)

    noise_small = Image.fromarray((rng.random((64, 64)) * 255).astype(np.uint8), mode="L")
    blobby = noise_small.resize((size, size), resample=Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=3)
    )
    fine = Image.fromarray((rng.random((size, size)) * 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=0.6)
    )

    arr_b = np.asarray(blobby, dtype=np.float32) / 255.0
    arr_f = np.asarray(fine, dtype=np.float32) / 255.0
    grass_r = np.clip((arr_b * 0.6 + arr_f * 0.4) * 255.0, 0, 255).astype(np.uint8)
    grass_g = np.clip((0.55 + 0.35 * arr_b + 0.15 * arr_f) * 255.0, 0, 255).astype(np.uint8)
    grass_h = np.clip((arr_b * 0.45 + arr_f * 0.55) * 255.0, 0, 255).astype(np.uint8)
    grass_a = np.full((size, size), 255, dtype=np.uint8)
    grass_rgba = np.stack([grass_r, grass_g, grass_h, grass_a], axis=-1).tobytes()

    grass_tex = ctx.texture((size, size), 4, grass_rgba)
    grass_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    grass_tex.repeat_x = True
    grass_tex.repeat_y = True
    grass_tex.build_mipmaps()
    _apply_aniso(ctx, grass_tex, 8.0)

    asph_fine = np.asarray(
        Image.fromarray((rng.random((size, size)) * 255).astype(np.uint8), mode="L"),
        dtype=np.float32,
    ) / 255.0
    asph_med = np.asarray(
        Image.fromarray((rng.random((128, 128)) * 255).astype(np.uint8), mode="L").resize(
            (size, size), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    coords = np.arange(size, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords)
    seam_x = (np.mod(gx, 64.0) < 1.5).astype(np.float32)
    seam_y = (np.mod(gy, 64.0) < 1.5).astype(np.float32)
    seam = np.maximum(seam_x, seam_y)

    asph_r = np.clip((0.45 + 0.35 * asph_fine + 0.20 * asph_med - 0.18 * seam) * 255.0, 0, 255).astype(np.uint8)
    asph_g = np.clip((0.45 + 0.30 * asph_fine + 0.25 * asph_med - 0.18 * seam) * 255.0, 0, 255).astype(np.uint8)
    asph_h = np.clip((asph_fine * 0.65 + asph_med * 0.35 - 0.25 * seam) * 255.0, 0, 255).astype(np.uint8)
    asph_a = np.full((size, size), 255, dtype=np.uint8)
    asph_rgba = np.stack([asph_r, asph_g, asph_h, asph_a], axis=-1).tobytes()

    asph_tex = ctx.texture((size, size), 4, asph_rgba)
    asph_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    asph_tex.repeat_x = True
    asph_tex.repeat_y = True
    asph_tex.build_mipmaps()
    _apply_aniso(ctx, asph_tex, 8.0)

    return grass_tex, asph_tex


def _load_texture_from_path(ctx, path: str):
    norm_path = os.path.abspath(path).lower()
    if norm_path in _TEXTURE_CACHE:
        return _TEXTURE_CACHE[norm_path]
    if not os.path.isfile(path):
        _TEXTURE_CACHE[norm_path] = None
        return None
    try:
        with Image.open(path) as img:
            img = img.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if max(img.size) > 1024:
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            tex = ctx.texture(img.size, 4, img.tobytes())
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.repeat_x = True
            tex.repeat_y = True
            tex.build_mipmaps()
            _apply_aniso(ctx, tex, 8.0)
            _TEXTURE_CACHE[norm_path] = tex
            return tex
    except Exception:
        _TEXTURE_CACHE[norm_path] = None
        return None


def _find_folder_textures(ctx, folder: str, max_files: int = 8):
    found = []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp"}
    search_dirs = [folder]
    sub_tex = os.path.join(folder, "textures")
    if os.path.isdir(sub_tex):
        search_dirs.append(sub_tex)

    seen_files = set()
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if len(found) >= max_files:
                return found
            full = os.path.join(d, fn)
            key = os.path.abspath(full).lower()
            if key in seen_files:
                continue
            if os.path.isfile(full) and os.path.splitext(fn)[1].lower() in exts:
                seen_files.add(key)
                tex = _load_texture_from_path(ctx, full)
                if tex is not None:
                    found.append((fn.lower(), tex))
    return found


def _pick_building_textures(folder_textures):
    skip_keywords = (
        "normal", "roughness", "metallic", "metalness",
        "ao", "ambient", "height", "bump", "spec",
        "water", "sea", "river",
        "cockpit", "overlay", "hud", "chroma", "greenscreen", "ui",
    )
    facade_texs = []
    for fn_low, tex in folder_textures:
        if _is_sky_or_env_name(fn_low) or _is_road_name(fn_low):
            continue
        if any(s in fn_low for s in skip_keywords):
            continue
        facade_texs.append(tex)
    return facade_texs


def _pick_roughness_texture(folder_textures):
    rough_keywords = ("roughness", "rough", "specular", "gloss")
    for fn_low, tex in folder_textures:
        if _is_sky_or_env_name(fn_low):
            continue
        if any(k in fn_low for k in rough_keywords):
            return tex
    return None


def _parse_mtl(mtl_path: str, max_kd: float = 0.78):
    materials = {}
    current = None
    if not os.path.exists(mtl_path):
        return materials
    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "newmtl" and len(parts) >= 2:
                current = "_".join(parts[1:])
                materials[current] = {"color": (0.52, 0.56, 0.62), "map_kd": ""}
            elif parts[0] == "Kd" and len(parts) >= 4 and current:
                r = max(0.06, min(max_kd, float(parts[1])))
                g = max(0.06, min(max_kd, float(parts[2])))
                b = max(0.06, min(max_kd, float(parts[3])))
                materials[current]["color"] = (r, g, b)
            elif parts[0] == "map_Kd" and len(parts) >= 2 and current:
                materials[current]["map_kd"] = parts[-1]
    return materials


def _face_normal(p0, p1, p2):
    n = np.cross(p1 - p0, p2 - p0)
    norm = float(np.linalg.norm(n))
    return (n / norm) if norm > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _is_harbor_water_part(arr: np.ndarray, target_span: float, mat_name: str) -> bool:
    m_low = mat_name.lower()
    if any(k in m_low for k in ("water", "sea", "ocean", "bay", "river", "canal")):
        return True
    pts_3d = arr.reshape(-1, 8)[:, 0:3]
    norms_3d = arr.reshape(-1, 8)[:, 3:6]
    span_x = float(pts_3d[:, 0].max() - pts_3d[:, 0].min())
    span_y = float(pts_3d[:, 1].max() - pts_3d[:, 1].min())
    span_z = float(pts_3d[:, 2].max() - pts_3d[:, 2].min())
    up_ratio = float(np.mean(np.abs(norms_3d[:, 1]) > 0.92))
    return max(span_x, span_z) > target_span * 0.25 and span_y < 4.0 and up_ratio > 0.80


def load_obj_asset(
    ctx,
    main_prog,
    shadow_prog,
    obj_path: str,
    target_span: float = 18.0,
    ground_base: bool = False,
    fallback_color=(0.52, 0.56, 0.62),
    use_cache: bool = True,
):
    if not os.path.exists(obj_path):
        return []

    obj_dir = os.path.dirname(obj_path)
    mtl_path = os.path.splitext(obj_path)[0] + ".mtl"
    if not os.path.exists(mtl_path):
        alt_mtl = os.path.join(obj_dir, "CIT.mtl")
        if os.path.exists(alt_mtl):
            mtl_path = alt_mtl

    mtl_info = _parse_mtl(mtl_path, max_kd=(0.94 if not ground_base else 0.78))
    folder_textures = _find_folder_textures(ctx, obj_dir)
    facade_texs = _pick_building_textures(folder_textures)
    rough_folder_tex = _pick_roughness_texture(folder_textures)

    def pick_texture(mat_name: str, part_index: int, is_water: bool = False):
        if is_water:
            return None

        info = mtl_info.get(mat_name, {})
        rel = info.get("map_kd", "")
        if rel:
            cleaned = rel.strip().strip('"').replace("\\", "/")
            if not _is_sky_or_env_name(cleaned):
                for cand in (
                    os.path.join(obj_dir, cleaned),
                    os.path.join(obj_dir, "textures", os.path.basename(cleaned)),
                ):
                    tex = _load_texture_from_path(ctx, cand)
                    if tex is not None:
                        return tex
                for fn_low, f_tex in folder_textures:
                    if fn_low == os.path.basename(cleaned).lower():
                        return f_tex

        m_low = mat_name.lower()
        for fn_low, f_tex in folder_textures:
            if _is_sky_or_env_name(fn_low) or "cockpit" in fn_low:
                continue
            for tok in m_low.replace("_", " ").split():
                if len(tok) >= 3 and tok in fn_low:
                    return f_tex

        # Only assign fallback building facade textures to grounded architecture (never to aircraft!)
        if ground_base and facade_texs:
            return facade_texs[part_index % len(facade_texs)]
        return None

    cache_path = f"{obj_path}.span{target_span:.1f}.g{int(ground_base)}.v8.npz"
    if use_cache and os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(obj_path):
        data = np.load(cache_path, allow_pickle=True)
        mat_names = list(data["mat_names"])
        parts = []
        for idx, mat_name in enumerate(mat_names):
            arr = data[f"part_{idx}"]
            if arr.size == 0:
                continue
            is_water = ground_base and target_span >= 500.0 and _is_harbor_water_part(arr, target_span, mat_name)
            vbo = ctx.buffer(arr.tobytes())
            vao = ctx.vertex_array(main_prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])
            s_vao = ctx.vertex_array(shadow_prog, [(vbo, "3f 3x4 2x4", "in_position")])
            parts.append({
                "name": mat_name,
                "vao": vao,
                "shadow_vao": s_vao,
                "color": (0.0, 0.14, 0.28) if is_water else mtl_info.get(mat_name, {}).get("color", fallback_color),
                "texture": pick_texture(mat_name, idx, is_water=is_water),
                "rough_tex": None if is_water else rough_folder_tex,
            })
        return parts

    positions = []
    normals = []
    texcoords = []
    current_mat = "default"
    mat_tris = {"default": []}

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts_l = line.strip().split()
            if not parts_l or parts_l[0].startswith("#"):
                continue
            tag = parts_l[0]
            if tag == "v" and len(parts_l) >= 4:
                positions.append((float(parts_l[1]), float(parts_l[2]), float(parts_l[3])))
            elif tag == "vn" and len(parts_l) >= 4:
                n_vec = np.array([float(parts_l[1]), float(parts_l[2]), float(parts_l[3])], dtype=np.float32)
                n_len = float(np.linalg.norm(n_vec))
                normals.append(tuple(n_vec / n_len) if n_len > 1e-8 else (0.0, 1.0, 0.0))
            elif tag == "vt" and len(parts_l) >= 3:
                texcoords.append((float(parts_l[1]), float(parts_l[2])))
            elif tag == "usemtl" and len(parts_l) >= 2:
                current_mat = "_".join(parts_l[1:])
                mat_tris.setdefault(current_mat, [])
            elif tag == "f" and len(parts_l) >= 4:
                face = []
                for tok in parts_l[1:]:
                    idx_s = tok.split("/")
                    vi = int(idx_s[0]) - 1 if len(idx_s) > 0 and idx_s[0] else -1
                    ti = int(idx_s[1]) - 1 if len(idx_s) > 1 and idx_s[1] else -1
                    ni = int(idx_s[2]) - 1 if len(idx_s) > 2 and idx_s[2] else -1
                    face.append((vi, ti, ni))
                for i in range(1, len(face) - 1):
                    mat_tris[current_mat].append((face[0], face[i], face[i + 1]))

    if not positions:
        return []

    all_pos = np.array(positions, dtype=np.float32)
    mins = all_pos.min(axis=0)
    maxs = all_pos.max(axis=0)
    extents = maxs - mins
    max_dim = max(float(extents.max()), 1e-6)
    scale = target_span / max_dim
    center = 0.5 * (mins + maxs)
    base_offset = np.array([center[0], mins[1] if ground_base else center[1], center[2]], dtype=np.float32)

    parts = []
    cache_payload = {}
    valid_names = []

    for mat_name, tris in mat_tris.items():
        if not tris:
            continue
        verts = []
        for tri in tris:
            pts = []
            for vi, _, _ in tri:
                raw_p = all_pos[vi] if 0 <= vi < len(all_pos) else np.zeros(3, dtype=np.float32)
                pts.append((raw_p - base_offset) * scale)
            fn = _face_normal(pts[0], pts[1], pts[2])
            for idx_in_tri, (_, ti, ni) in enumerate(tri):
                p = pts[idx_in_tri]
                if 0 <= ni < len(normals):
                    nx, ny, nz = normals[ni]
                    if abs(nx) + abs(ny) + abs(nz) < 1e-6:
                        nx, ny, nz = float(fn[0]), float(fn[1]), float(fn[2])
                else:
                    nx, ny, nz = float(fn[0]), float(fn[1]), float(fn[2])

                if 0 <= ti < len(texcoords):
                    u, v = texcoords[ti]
                else:
                    if abs(ny) > 0.7:
                        u, v = float(p[0]) * 0.05, float(p[2]) * 0.05
                    elif abs(nx) > abs(nz):
                        u, v = float(p[2]) * 0.05, float(p[1]) * 0.05
                    else:
                        u, v = float(p[0]) * 0.05, float(p[1]) * 0.05

                verts.extend([p[0], p[1], p[2], nx, ny, nz, u, v])

        arr = np.array(verts, dtype=np.float32)
        if arr.size == 0:
            continue

        is_water = ground_base and target_span >= 500.0 and _is_harbor_water_part(arr, target_span, mat_name)
        p_idx = len(valid_names)
        valid_names.append(mat_name)
        cache_payload[f"part_{p_idx}"] = arr

        vbo = ctx.buffer(arr.tobytes())
        vao = ctx.vertex_array(main_prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])
        s_vao = ctx.vertex_array(shadow_prog, [(vbo, "3f 3x4 2x4", "in_position")])
        parts.append({
            "name": mat_name,
            "vao": vao,
            "shadow_vao": s_vao,
            "color": (0.0, 0.14, 0.28) if is_water else mtl_info.get(mat_name, {}).get("color", fallback_color),
            "texture": pick_texture(mat_name, p_idx, is_water=is_water),
            "rough_tex": None if is_water else rough_folder_tex,
        })

    if use_cache and valid_names:
        try:
            cache_payload["mat_names"] = np.array(valid_names, dtype=object)
            np.savez(cache_path, **cache_payload)
        except Exception:
            pass

    return parts


def _pick_f15_texture_and_color(mat_name: str, tex_map: dict, idx: int) -> tuple[object, tuple[float, float, float]]:
    """Maps F-15 Eagle OBJ material names directly to the textures in assets/.../textures/."""
    m = mat_name.lower()
    if "hud" in m:
        return tex_map.get("hud.png"), (0.15, 0.92, 0.35)
    if "screen" in m or "mfd" in m:
        return tex_map.get("screens.png") or tex_map.get("left_mfd.png"), (0.28, 0.42, 0.36)
    if "rpm" in m:
        return tex_map.get("rpm.png"), (0.22, 0.25, 0.28)
    if "compass" in m:
        return tex_map.get("compass.png"), (0.24, 0.28, 0.32)
    if "glass" in m:
        return tex_map.get("glass_t.png"), (0.28, 0.46, 0.62)
    if "engine" in m or "burner" in m or "exhaust" in m:
        return tex_map.get("burners.png") or tex_map.get("holeexhaust.png"), (0.24, 0.25, 0.28)
    if "tire" in m or "gear" in m:
        return tex_map.get("tire_side.png") or tex_map.get("landgear2.png"), (0.16, 0.16, 0.18)
    if "seat" in m or "cock" in m:
        return tex_map.get("left_mfd.png") or tex_map.get("screens.png"), (0.18, 0.20, 0.22)
    if "pod" in m or "poly" in m:
        return tex_map.get("f15_10_c.png") or tex_map.get("f15_11_c.png"), (0.50, 0.54, 0.58)
    # Airframe fuselage / wings / tail: map body1.0..11 -> F15_1_C.png..F15_11_C.png
    num = (idx % 11) + 1
    if "." in m:
        try:
            num = (int(m.split(".")[-1]) % 11) + 1
        except ValueError:
            pass
    tex = tex_map.get(f"f15_{num}_c.png") or tex_map.get("f15_1_c.png")
    return tex, (0.56, 0.60, 0.66)


def load_f15_asset(
    ctx,
    main_prog,
    shadow_prog,
    obj_path: str,
    tex_dir: str,
    target_span: float = 19.5,
    max_total_tris: int = 42000,
    use_cache: bool = True,
):
    """
    Loads the McDonnell Douglas F-15 Eagle Fighter Jet OBJ + its textures from tex_dir,
    caching a crisp ~42k-triangle GPU-optimized .f15.v1.npz file so War Mode loads fast
    and renders both player & enemy F-15 fighters at 60+ FPS.
    """
    if not obj_path or not os.path.exists(obj_path):
        return []

    tex_map: dict[str, object] = {}
    if tex_dir and os.path.isdir(tex_dir):
        priority_tex = [
            "HUD.png", "screens.png", "rpm.png", "compass.png", "glass_t.png",
            "burners.png", "holeexhaust.png", "left_mfd.png", "tire_side.png", "landgear2.png",
        ] + [f"F15_{i}_C.png" for i in range(1, 12)]
        for fn in priority_tex:
            fp = os.path.join(tex_dir, fn)
            if os.path.isfile(fp):
                t = _load_texture_from_path(ctx, fp)
                if t is not None:
                    tex_map[fn.lower()] = t

    cache_path = f"{obj_path}.span{target_span:.1f}.f15.v2.npz"
    if use_cache and os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(obj_path):
        data = np.load(cache_path, allow_pickle=True)
        mat_names = list(data["mat_names"])
        parts = []
        for idx, mat_name in enumerate(mat_names):
            arr = data[f"part_{idx}"]
            if arr.size == 0:
                continue
            vbo = ctx.buffer(arr.tobytes())
            vao = ctx.vertex_array(main_prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])
            s_vao = ctx.vertex_array(shadow_prog, [(vbo, "3f 3x4 2x4", "in_position")])
            tex, col = _pick_f15_texture_and_color(str(mat_name), tex_map, idx)
            parts.append({
                "name": str(mat_name),
                "vao": vao,
                "shadow_vao": s_vao,
                "color": col,
                "texture": tex,
                "rough_tex": None,
            })
        return parts

    positions = []
    normals = []
    texcoords = []
    current_mat = "body1.0"
    mat_tris: dict[str, list] = {current_mat: []}
    total_tris = 0

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts_l = line.split()
            if not parts_l:
                continue
            tag = parts_l[0]
            if tag == "v" and len(parts_l) >= 4:
                positions.append((float(parts_l[1]), float(parts_l[2]), float(parts_l[3])))
            elif tag == "vn" and len(parts_l) >= 4:
                normals.append((float(parts_l[1]), float(parts_l[2]), float(parts_l[3])))
            elif tag == "vt" and len(parts_l) >= 3:
                texcoords.append((float(parts_l[1]), float(parts_l[2])))
            elif tag == "usemtl" and len(parts_l) >= 2:
                current_mat = "_".join(parts_l[1:])
                mat_tris.setdefault(current_mat, [])
            elif tag == "f" and len(parts_l) >= 4:
                face = []
                for tok in parts_l[1:]:
                    idx_s = tok.split("/")
                    vi = int(idx_s[0]) - 1 if len(idx_s) > 0 and idx_s[0] else -1
                    ti = int(idx_s[1]) - 1 if len(idx_s) > 1 and idx_s[1] else -1
                    ni = int(idx_s[2]) - 1 if len(idx_s) > 2 and idx_s[2] else -1
                    face.append((vi, ti, ni))
                for i in range(1, len(face) - 1):
                    mat_tris[current_mat].append((face[0], face[i], face[i + 1]))
                    total_tris += 1

    if not positions:
        return []

    pos_arr = np.array(positions, dtype=np.float32)
    norm_arr = np.array(normals, dtype=np.float32) if normals else np.zeros((1, 3), dtype=np.float32)
    if normals:
        nlen = np.linalg.norm(norm_arr, axis=1, keepdims=True)
        norm_arr = np.where(nlen > 1e-6, norm_arr / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    uv_arr = np.array(texcoords, dtype=np.float32) if texcoords else np.zeros((1, 2), dtype=np.float32)

    mins = pos_arr.min(axis=0)
    maxs = pos_arr.max(axis=0)
    scale = float(target_span / max(float((maxs - mins).max()), 1e-6))
    center = 0.5 * (mins + maxs)
    pos_scaled = (pos_arr - center) * scale

    parts = []
    cache_payload = {}
    valid_names = []

    for mat_name, tris in mat_tris.items():
        if not tris:
            continue
        # Keep 100% of triangles so the F-15 airframe is completely solid & watertight (no Swiss-cheese gaps!)
        tri_idx = np.array(tris, dtype=np.int32)  # (T, 3, 3) -> [tri, corner, (vi, ti, ni)]
        vi = np.clip(tri_idx[:, :, 0], 0, len(pos_scaled) - 1)
        ti = tri_idx[:, :, 1]
        ni = tri_idx[:, :, 2]

        pts = pos_scaled[vi]  # (T, 3, 3)
        # Fallback face normals
        e1 = pts[:, 1] - pts[:, 0]
        e2 = pts[:, 2] - pts[:, 0]
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(fn_len > 1e-6, fn / np.maximum(fn_len, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        fn_exp = np.broadcast_to(fn[:, None, :], pts.shape)

        if len(normals) > 0:
            ni_safe = np.clip(ni, 0, len(norm_arr) - 1)
            nrms = np.where((ni >= 0)[:, :, None], norm_arr[ni_safe], fn_exp)
        else:
            nrms = fn_exp

        if len(texcoords) > 0:
            ti_safe = np.clip(ti, 0, len(uv_arr) - 1)
            uvs = np.where((ti >= 0)[:, :, None], uv_arr[ti_safe], pts[:, :, [0, 2]] * 0.08)
        else:
            uvs = pts[:, :, [0, 2]] * 0.08

        arr = np.concatenate([pts, nrms, uvs], axis=2).reshape(-1).astype(np.float32)
        if arr.size == 0:
            continue

        p_idx = len(valid_names)
        valid_names.append(mat_name)
        cache_payload[f"part_{p_idx}"] = arr

        vbo = ctx.buffer(arr.tobytes())
        vao = ctx.vertex_array(main_prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_texcoord")])
        s_vao = ctx.vertex_array(shadow_prog, [(vbo, "3f 3x4 2x4", "in_position")])
        tex, col = _pick_f15_texture_and_color(mat_name, tex_map, p_idx)
        parts.append({
            "name": mat_name,
            "vao": vao,
            "shadow_vao": s_vao,
            "color": col,
            "texture": tex,
            "rough_tex": None,
        })

    if use_cache and valid_names:
        try:
            cache_payload["mat_names"] = np.array(valid_names, dtype=object)
            np.savez(cache_path, **cache_payload)
        except Exception:
            pass

    return parts


def extract_obj_building_aabbs(
    obj_path: str,
    target_span: float,
    ground_base: bool = True,
    cell_size: float = 44.0,
    min_height: float = 10.0,
) -> list[tuple[float, float, float, float, float, float]]:
    """
    Extracts tight per-building local 3D AABBs (min_x, min_y, min_z, max_x, max_y, max_z)
    directly from the cached normalized .v8.npz vertex data of a city/building OBJ mesh.
    Subdividing into spatial XZ cells lets the aircraft fly cleanly between skyscrapers
    while accurately colliding with any building wall or roof.
    """
    cache_path = f"{obj_path}.span{target_span:.1f}.g{int(ground_base)}.v8.npz"
    if not os.path.isfile(cache_path):
        return []

    try:
        data = np.load(cache_path, allow_pickle=True)
    except Exception:
        return []

    pts_list = []
    for k in data.files:
        if k.startswith("part_"):
            arr = data[k]
            if arr.size >= 24:
                pts = arr.reshape(-1, 8)[:, 0:3]
                above = pts[pts[:, 1] >= 4.0]
                if above.shape[0] > 0:
                    pts_list.append(above)
    if not pts_list:
        return []

    all_pts = np.concatenate(pts_list, axis=0)
    # Vectorized spatial cell grouping in XZ
    cx = np.floor(all_pts[:, 0] / cell_size).astype(np.int64)
    cz = np.floor(all_pts[:, 2] / cell_size).astype(np.int64)
    # Pack 2D cell keys into 64-bit integer keys
    keys = (cx + 1_000_000) * 2_000_000 + (cz + 1_000_000)

    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_pts = all_pts[order]

    uniq_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    aabbs = []
    for s, c in zip(starts, counts):
        if c < 6:
            continue
        block = sorted_pts[s : s + c]
        max_y = float(np.max(block[:, 1]))
        if max_y < min_height:
            continue
        min_x = float(np.min(block[:, 0]))
        max_x = float(np.max(block[:, 0]))
        min_y = float(np.min(block[:, 1]))
        min_z = float(np.min(block[:, 2]))
        max_z = float(np.max(block[:, 2]))
        # Guard against paper-thin slivers
        if (max_x - min_x) < 2.0 or (max_z - min_z) < 2.0:
            continue
        aabbs.append((min_x, min_y, min_z, max_x, max_y, max_z))
    return aabbs


def transform_local_aabbs(
    local_aabbs: list[tuple[float, float, float, float, float, float]],
    model_mat: np.ndarray,
    label: str,
) -> list[tuple[float, float, float, float, float, str]]:
    """
    Transforms local OBJ building AABBs by a 4x4 world model matrix (translate, rot_y, scale)
    into compact world collision tuples (cx, cz, hx, hz, top_y, label).
    """
    if not local_aabbs:
        return []
    m = np.asarray(model_mat, dtype=np.float32)
    out = []
    for x0, y0, z0, x1, y1, z1 in local_aabbs:
        corners = np.array([
            [x0, y0, z0, 1.0], [x1, y0, z0, 1.0], [x0, y0, z1, 1.0], [x1, y0, z1, 1.0],
            [x0, y1, z0, 1.0], [x1, y1, z0, 1.0], [x0, y1, z1, 1.0], [x1, y1, z1, 1.0],
        ], dtype=np.float32)
        world_c = corners @ m.T
        wx0 = float(world_c[:, 0].min())
        wx1 = float(world_c[:, 0].max())
        wz0 = float(world_c[:, 2].min())
        wz1 = float(world_c[:, 2].max())
        wy1 = float(world_c[:, 1].max())
        out.append((
            0.5 * (wx0 + wx1),
            0.5 * (wz0 + wz1),
            max(2.0, 0.5 * (wx1 - wx0)),
            max(2.0, 0.5 * (wz1 - wz0)),
            wy1,
            label,
        ))
    return out


def render_shadow_parts(shadow_prog, model_mat: np.ndarray, parts):
    shadow_prog["u_model"].write(model_mat.T.tobytes())
    for part in parts:
        part["shadow_vao"].render()


def render_parts(program, dummy_tex, parts, color_override: tuple[float, float, float] | None = None):
    program["u_tex"].value = 0
    program["u_rough_tex"].value = 1
    for part in parts:
        if color_override is not None:
            pname = str(part.get("name", "")).lower()
            if "glass" in pname:
                program["u_color"].value = (0.10, 0.12, 0.16)
            elif "burner" in pname or "engine" in pname or "exhaust" in pname:
                program["u_color"].value = (0.24, 0.22, 0.24)
            elif "pod" in pname or "poly" in pname or "cock" in pname:
                program["u_color"].value = (color_override[0] * 0.68, color_override[1] * 0.68, color_override[2] * 0.68)
            else:
                program["u_color"].value = color_override
            dummy_tex.use(location=0)
            program["u_use_tex"].value = 0.0
            dummy_tex.use(location=1)
            program["u_use_rough_tex"].value = 0.0
            part["vao"].render()
            continue

        program["u_color"].value = part["color"]

        tex = part.get("texture")
        if tex is not None:
            tex.use(location=0)
            program["u_use_tex"].value = 1.0
        else:
            dummy_tex.use(location=0)
            program["u_use_tex"].value = 0.0

        r_tex = part.get("rough_tex")
        if r_tex is not None:
            r_tex.use(location=1)
            program["u_use_rough_tex"].value = 1.0
        else:
            dummy_tex.use(location=1)
            program["u_use_rough_tex"].value = 0.0

        part["vao"].render()


# -----------------------------------------------------------------------------
# FULL 3D PBR-STYLE AIRLINER COCKPIT + SIDE WINDOWS + 3D GLASS DISPLAYS & RAIN
# -----------------------------------------------------------------------------
COCKPIT_3D_VERT = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_local_pos;

void main() {
    vec4 wp = u_model * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_uv = in_uv;
    v_local_pos = in_position;
    gl_Position = u_proj * u_view * wp;
}
"""

COCKPIT_3D_FRAG = """
#version 330
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_local_pos;

uniform vec3 u_color;
uniform vec3 u_emissive;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_tex_mode;   // 0=matte/anodized, 1=carbon-fiber, 2=brushed metal
uniform vec3 u_light_dir;
uniform vec3 u_cam_pos;
uniform float u_night_factor;
uniform float u_lightning_flash;

out vec4 fragColor;

vec3 aces_tm(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_light_dir);
    vec3 H = normalize(L + V);

    vec3 base = u_color;
    float rough = clamp(u_roughness, 0.08, 0.96);

    if (u_tex_mode > 0.5 && u_tex_mode < 1.5) {
        // Procedural woven carbon-fiber glareshield texture
        vec2 g = floor(v_uv * 90.0);
        float checker = mod(g.x + g.y, 2.0);
        float fiber = sin(v_uv.x * 280.0 + checker * 1.57) * 0.5 + 0.5;
        float weave = mix(0.84, 1.18, checker * 0.55 + fiber * 0.45);
        base *= weave;
        rough = mix(0.32, 0.52, checker);
    } else if (u_tex_mode >= 1.5) {
        // Brushed anodized aluminum micro-grain
        float streak = sin(v_uv.x * 320.0 + sin(v_uv.y * 28.0) * 1.6) * 0.5 + 0.5;
        base *= mix(0.90, 1.09, streak);
    }

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.02);
    float NdotH = max(dot(N, H), 0.0);

    // Recessed beveled edge AO + subtle hairline panel seam framing
    vec2 edge_d = abs(v_uv - 0.5) * 2.0;
    float max_e = max(edge_d.x, edge_d.y);
    float bevel_ao = 1.0 - smoothstep(0.84, 1.0, max_e) * 0.62;
    float bezel_hi = smoothstep(0.86, 0.93, max_e) * (1.0 - smoothstep(0.93, 0.99, max_e)) * u_metallic * 0.025;
    base *= bevel_ao;

    // Soft cockpit overhead & instrument bounce fill (neutral warm, never chalky blue)
    vec3 dome_L = normalize(vec3(0.0, 1.0, 0.25));
    float dome_diff = max(dot(N, dome_L), 0.0) * mix(0.24, 0.14, u_night_factor);
    vec3 dome_col = mix(vec3(0.92, 0.90, 0.88), vec3(1.0, 0.62, 0.28), u_night_factor);

    // Controlled dark metallic / leather-carbon specular highlight
    vec3 F0 = mix(vec3(0.025), base * 1.6 + vec3(0.015), u_metallic);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
    float spec_exp = mix(140.0, 18.0, rough * rough);
    float sun_pow = mix(1.0, 0.12, u_night_factor);
    vec3 spec = F * pow(NdotH, spec_exp) * ((spec_exp + 2.0) * 0.014) * sun_pow;

    vec3 amb = base * mix(vec3(0.20, 0.20, 0.22), vec3(0.06, 0.07, 0.09), u_night_factor);
    vec3 diff = base * (1.0 - u_metallic * 0.50) * (NdotL * 0.72 * sun_pow + dome_diff * dome_col);
    vec3 flash = base * vec3(0.75, 0.85, 1.0) * u_lightning_flash * 1.1;

    vec3 col = amb + diff + spec + vec3(bezel_hi) + flash + u_emissive;
    col = pow(aces_tm(col * 0.95), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
"""

COCKPIT_SCREEN_VERT = """
#version 330
in vec3 in_position;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
}
"""

COCKPIT_SCREEN_FRAG = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_brightness;
out vec4 fragColor;

void main() {
    vec4 t = texture(u_tex, v_uv);
    // Crisp glass-display subtle vignette & anti-glare sheen
    vec2 edge = abs(v_uv - 0.5) * 2.0;
    float vig = 1.0 - smoothstep(0.88, 1.0, max(edge.x, edge.y)) * 0.25;
    fragColor = vec4(t.rgb * u_brightness * vig, t.a);
}
"""

COCKPIT_GLASS_VERT = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    vec4 wp = u_model * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_uv = in_uv;
    gl_Position = u_proj * u_view * wp;
}
"""

COCKPIT_GLASS_FRAG = """
#version 330
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;

uniform vec3 u_cam_pos;
uniform vec3 u_light_dir;
uniform float u_time;
uniform float u_rain_intensity;   // 0..1
uniform float u_airspeed_norm;    // 0..1
uniform float u_is_side_window;   // 0=front, 1=left, -1=right
uniform float u_night_factor;
uniform float u_lightning_flash;

out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

// Procedural animated 3D raindrops + streaming rivulets reacting to airspeed & gravity
vec2 rain_layer(vec2 uv, float scale_x, float scale_y, float speed, float t) {
    vec2 st = uv * vec2(scale_x, scale_y);
    float col_id = floor(st.x);
    float h = hash21(vec2(col_id, scale_x));
    float y_shift = t * speed * (0.65 + 0.70 * h) + h * 17.3;
    st.y += y_shift;

    vec2 cell_id = floor(st);
    vec2 gv = fract(st) - 0.5;
    float r = hash21(cell_id + vec2(scale_y * 1.7, 3.1));

    // Wiggle drop horizontally as it streaks down/back
    float wiggle = sin(st.y * 2.2 + r * 6.28) * 0.16;
    float drop_y = sin(t * (1.2 + r * 2.0) + r * 6.28) * 0.22;
    vec2 drop_pos = vec2(wiggle, drop_y);

    float d = length((gv - drop_pos) * vec2(1.0, 0.52));
    float main_drop = smoothstep(0.11, 0.03, d) * step(0.62, r);

    // Thin glistening rivulet trail behind moving droplet
    float trail_mask = smoothstep(0.065, 0.015, abs(gv.x - wiggle))
                     * smoothstep(-0.46, drop_y, gv.y)
                     * smoothstep(drop_y + 0.04, drop_y - 0.03, gv.y);
    float beads = smoothstep(0.09, 0.02, length(vec2(gv.x - wiggle, fract(gv.y * 5.0) - 0.5) * vec2(1.0, 0.5)));
    float trail = trail_mask * (0.22 + 0.48 * beads) * step(0.62, r);

    float mask = clamp(main_drop + trail * 0.65, 0.0, 1.0);
    float spec = smoothstep(0.065, 0.015, length((gv - drop_pos - vec2(0.02, 0.03)) * vec2(1.0, 0.55))) * step(0.62, r);
    return vec2(mask, spec);
}

void main() {
    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_light_dir);
    vec3 H = normalize(L + V);

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    float sun_glint = pow(max(dot(N, H), 0.0), 110.0) * (1.0 - u_night_factor * 0.85) * 0.24;

    // Ultra-clear aviation windshield glass with subtle edge bezel tint (100% see-through!)
    vec2 edge_d = abs(v_uv - 0.5) * 2.0;
    float edge_tint = smoothstep(0.90, 1.0, max(edge_d.x, edge_d.y));
    vec3 glass_col = mix(vec3(0.42, 0.60, 0.78), vec3(0.08, 0.14, 0.24), u_night_factor);
    glass_col += vec3(1.0, 0.96, 0.88) * sun_glint;
    float alpha = 0.02 + fresnel * 0.08 + edge_tint * 0.10 + sun_glint * 0.18;

    // Crisp realistic 3D windshield & side-window raindrops when rainy/thunderstorm
    if (u_rain_intensity > 0.02) {
        vec2 r_uv = v_uv;
        if (abs(u_is_side_window) > 0.5) {
            float flow_dir = (u_is_side_window > 0.0) ? -1.0 : 1.0;
            r_uv = vec2(v_uv.y + v_uv.x * 0.25 * (1.0 - u_airspeed_norm), v_uv.x * flow_dir);
        } else {
            float dir_flip = mix(1.0, -1.0, smoothstep(0.15, 0.45, u_airspeed_norm));
            float radial = (v_uv.x - 0.5) * 0.30 * u_airspeed_norm;
            r_uv = vec2(v_uv.x + radial * v_uv.y, v_uv.y * dir_flip);
        }

        float spd = mix(0.85, 3.4, u_airspeed_norm) * (0.75 + 0.5 * u_rain_intensity);
        vec2 l1 = rain_layer(r_uv, 18.0, 8.0, spd, u_time);
        vec2 l2 = rain_layer(r_uv + vec2(0.37, 0.19), 30.0, 12.0, spd * 1.35, u_time + 4.2);

        float drop_mask = clamp((l1.x + l2.x * 0.65) * u_rain_intensity, 0.0, 1.0);
        float drop_spec = clamp((l1.y + l2.y) * u_rain_intensity, 0.0, 1.0);

        vec3 drop_col = mix(vec3(0.62, 0.74, 0.88), vec3(0.24, 0.36, 0.54), u_night_factor);
        drop_col += vec3(0.95, 0.98, 1.0) * (drop_spec * 0.78 + u_lightning_flash * 1.1);

        glass_col = mix(glass_col, drop_col, clamp(drop_mask * 0.85, 0.0, 1.0));
        alpha = clamp(alpha + drop_mask * 0.30 + drop_spec * 0.24, 0.0, 0.58);
    }

    fragColor = vec4(glass_col, alpha);
}
"""


COCKPIT_3D_BATCH_VERT = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;

in vec4 i_col0;
in vec4 i_col1;
in vec4 i_col2;
in vec4 i_col3;
in vec3 i_color;
in vec3 i_emissive;
in vec3 i_mat;  // (metallic, roughness, tex_mode)

uniform mat4 u_cockpit_world;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec3 v_emissive;
out vec3 v_mat;

void main() {
    mat4 local_m = mat4(i_col0, i_col1, i_col2, i_col3);
    mat4 full_m = u_cockpit_world * local_m;
    vec4 wp = full_m * vec4(in_position, 1.0);
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(full_m) * in_normal);
    v_uv = in_uv;
    v_color = i_color;
    v_emissive = i_emissive;
    v_mat = i_mat;
    gl_Position = u_proj * u_view * wp;
}
"""

COCKPIT_3D_BATCH_FRAG = """
#version 330
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;
in vec3 v_emissive;
in vec3 v_mat;

uniform vec3 u_light_dir;
uniform vec3 u_cam_pos;
uniform float u_night_factor;
uniform float u_lightning_flash;

out vec4 fragColor;

vec3 aces_tm(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_light_dir);
    vec3 H = normalize(L + V);

    vec3 base = v_color;
    float metallic = v_mat.x;
    float rough = clamp(v_mat.y, 0.08, 0.96);
    float tex_mode = v_mat.z;

    if (tex_mode > 0.5 && tex_mode < 1.5) {
        vec2 g = floor(v_uv * 90.0);
        float checker = mod(g.x + g.y, 2.0);
        float fiber = sin(v_uv.x * 280.0 + checker * 1.57) * 0.5 + 0.5;
        base *= mix(0.84, 1.18, checker * 0.55 + fiber * 0.45);
        rough = mix(0.32, 0.52, checker);
    } else if (tex_mode >= 1.5) {
        float streak = sin(v_uv.x * 320.0 + sin(v_uv.y * 28.0) * 1.6) * 0.5 + 0.5;
        base *= mix(0.90, 1.09, streak);
    }

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.02);
    float NdotH = max(dot(N, H), 0.0);

    vec2 edge_d = abs(v_uv - 0.5) * 2.0;
    float max_e = max(edge_d.x, edge_d.y);
    float bevel_ao = 1.0 - smoothstep(0.84, 1.0, max_e) * 0.62;
    float bezel_hi = smoothstep(0.86, 0.93, max_e) * (1.0 - smoothstep(0.93, 0.99, max_e)) * metallic * 0.025;
    base *= bevel_ao;

    vec3 dome_L = normalize(vec3(0.0, 1.0, 0.25));
    float dome_diff = max(dot(N, dome_L), 0.0) * mix(0.24, 0.14, u_night_factor);
    vec3 dome_col = mix(vec3(0.92, 0.90, 0.88), vec3(1.0, 0.62, 0.28), u_night_factor);

    vec3 F0 = mix(vec3(0.025), base * 1.6 + vec3(0.015), metallic);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
    float spec_exp = mix(140.0, 18.0, rough * rough);
    float sun_pow = mix(1.0, 0.12, u_night_factor);
    vec3 spec = F * pow(NdotH, spec_exp) * ((spec_exp + 2.0) * 0.014) * sun_pow;

    vec3 amb = base * mix(vec3(0.20, 0.20, 0.22), vec3(0.06, 0.07, 0.09), u_night_factor);
    vec3 diff = base * (1.0 - metallic * 0.50) * (NdotL * 0.72 * sun_pow + dome_diff * dome_col);
    vec3 flash = base * vec3(0.75, 0.85, 1.0) * u_lightning_flash * 1.1;

    vec3 col = amb + diff + spec + vec3(bezel_hi) + flash + v_emissive;
    col = pow(aces_tm(col * 0.95), vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
"""


def _make_uv_box_vbo(ctx):
    """Unit box (1x1x1) VBO with proper face normals and per-face UVs for PBR cockpit parts."""
    p = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5),
    ]
    faces = [
        (0, 1, 2, 3, (0.0, 0.0, -1.0)),
        (5, 4, 7, 6, (0.0, 0.0,  1.0)),
        (4, 0, 3, 7, (-1.0, 0.0, 0.0)),
        (1, 5, 6, 2, ( 1.0, 0.0, 0.0)),
        (3, 2, 6, 7, (0.0,  1.0, 0.0)),
        (4, 5, 1, 0, (0.0, -1.0, 0.0)),
    ]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    verts = []
    for a, b, c, d, n in faces:
        f_pts = (a, b, c, d)
        for tri_i in (0, 1, 2, 0, 2, 3):
            vx, vy, vz = p[f_pts[tri_i]]
            u, v = uvs[tri_i]
            verts.extend([vx, vy, vz, n[0], n[1], n[2], u, v])
    return ctx.buffer(np.array(verts, dtype=np.float32).tobytes())


def _make_uv_box_vao(ctx, prog):
    vbo = _make_uv_box_vbo(ctx)
    return ctx.vertex_array(prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")])


def _make_3d_quad_vao(ctx, prog, corners_xyz, uvs, normal=None):
    """Builds a 2-triangle 3D quad VAO from 4 corners (BL, BR, TR, TL)."""
    verts = []
    for idx in (0, 1, 2, 0, 2, 3):
        x, y, z = corners_xyz[idx]
        u, v = uvs[idx]
        if normal is not None:
            verts.extend([x, y, z, normal[0], normal[1], normal[2], u, v])
        else:
            verts.extend([x, y, z, u, v])
    vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
    if normal is not None:
        return ctx.vertex_array(prog, [(vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")])
    return ctx.vertex_array(prog, [(vbo, "3f 2f", "in_position", "in_uv")])


class Cockpit3DRenderer:
    """
    Full 3D PBR-Style Airliner Flight Deck rendered in cockpit-local 3D space around the pilot:
      - Angled front windshield frame, slim center post & large LEFT / RIGHT side windows
      - Real translucent tinted 3D front & side glass panes with GPU-animated 3D raindrops/rivulets
      - Woven carbon-fiber glareshield & MCP autopilot panel with illuminated amber/cyan LEDs
      - Overhead switch & circuit-breaker panel with glowing indicator LEDs
      - Center pedestal with moving 3D dual throttle levers & flaps lever
      - Dual animated 3D control yokes pitching & rolling in real time with player inputs
      - Crisp live-textured 3D Glass-Cockpit screens: PFD (horizon + ATC alt), ND (radar), EICAS
    """

    def __init__(self, ctx: moderngl.Context):
        import pygame
        from math3d import mat4_rot_x, mat4_rot_y, mat4_rot_z, mat4_scale, mat4_translate

        self.ctx = ctx
        self._mt = mat4_translate
        self._ms = mat4_scale
        self._rx = mat4_rot_x
        self._ry = mat4_rot_y
        self._rz = mat4_rot_z

        self.solid_prog = ctx.program(vertex_shader=COCKPIT_3D_VERT, fragment_shader=COCKPIT_3D_FRAG)
        self.batch_prog = ctx.program(vertex_shader=COCKPIT_3D_BATCH_VERT, fragment_shader=COCKPIT_3D_BATCH_FRAG)
        self.screen_prog = ctx.program(vertex_shader=COCKPIT_SCREEN_VERT, fragment_shader=COCKPIT_SCREEN_FRAG)
        self.glass_prog = ctx.program(vertex_shader=COCKPIT_GLASS_VERT, fragment_shader=COCKPIT_GLASS_FRAG)
        self._box_vbo = _make_uv_box_vbo(ctx)
        self.box_vao = ctx.vertex_array(self.solid_prog, [(self._box_vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")])

        # Live 768x256 Pygame surface split into 3 glass displays (PFD | ND | EICAS)
        self.disp_w, self.disp_h = 768, 256
        self.disp_surf = pygame.Surface((self.disp_w, self.disp_h), pygame.SRCALPHA)
        self.disp_tex = ctx.texture((self.disp_w, self.disp_h), 4)
        self.disp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.disp_tex.repeat_x = False
        self.disp_tex.repeat_y = False
        self._last_disp_t = -1.0

        self.font_lg = pygame.font.SysFont("consolas", 17, bold=True)
        self.font_md = pygame.font.SysFont("consolas", 13, bold=True)
        self.font_sm = pygame.font.SysFont("consolas", 11, bold=True)

        # Build 3 angled 3D screen quads sitting cleanly IN FRONT of the dark instrument panel (100% unobstructed!)
        def _screen_quad(x_left, x_right, u0, u1):
            corners = [
                (x_left,  -0.44, 0.832),  # BL (screen left -> +X)
                (x_right, -0.44, 0.832),  # BR (screen right -> -X)
                (x_right, -0.20, 0.868),  # TR (tilted cleanly back +8.5 deg!)
                (x_left,  -0.20, 0.868),  # TL
            ]
            uvs = [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]
            return _make_3d_quad_vao(ctx, self.screen_prog, corners, uvs)

        self.pfd_vao = _screen_quad(0.67, 0.23, 0.0, 1.0 / 3.0)
        self.nd_vao = _screen_quad(0.20, -0.20, 1.0 / 3.0, 2.0 / 3.0)
        self.eicas_vao = _screen_quad(-0.23, -0.67, 2.0 / 3.0, 1.0)

        # Build 4 translucent 3D window glass panes (front-left, front-right, left-side, right-side)
        glass_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.front_l_glass = _make_3d_quad_vao(
            ctx, self.glass_prog,
            [(0.86, -0.13, 0.96), (0.025, -0.13, 1.04), (0.025, 0.50, 0.68), (0.78, 0.50, 0.60)],
            glass_uvs, normal=(0.0, -0.45, -0.89),
        )
        self.front_r_glass = _make_3d_quad_vao(
            ctx, self.glass_prog,
            [(-0.025, -0.13, 1.04), (-0.86, -0.13, 0.96), (-0.78, 0.50, 0.60), (-0.025, 0.50, 0.68)],
            glass_uvs, normal=(0.0, -0.45, -0.89),
        )
        self.side_l_glass = _make_3d_quad_vao(
            ctx, self.glass_prog,
            [(0.90, -0.18, -0.32), (0.87, -0.14, 0.92), (0.78, 0.49, 0.58), (0.81, 0.49, -0.30)],
            glass_uvs, normal=(-1.0, -0.12, 0.0),
        )
        self.side_r_glass = _make_3d_quad_vao(
            ctx, self.glass_prog,
            [(-0.87, -0.14, 0.92), (-0.90, -0.18, -0.32), (-0.81, 0.49, -0.30), (-0.78, 0.49, 0.58)],
            glass_uvs, normal=(1.0, -0.12, 0.0),
        )

        # Batch ALL static cockpit structural parts into ONE single GPU-instanced VAO (1 draw call!)
        self.static_parts = self._build_static_parts()
        self.static_vao, self.static_inst_vbo, self.static_count = self._pack_static_vao(ctx, self.static_parts)

        # Fighter Jet (F-15 Eagle) panoramic canopy static VAO (NO center windshield pillar blocking gunsight!)
        self.fighter_static_parts = self._build_fighter_static_parts()
        self.fighter_static_vao, self.fighter_inst_vbo, self.fighter_static_count = self._pack_static_vao(ctx, self.fighter_static_parts)

        # Fighter HUD Combiner Glass Quad (holographic green reticle + pitch ladder + target lock right in front of pilot!)
        hud_corners = [
            (0.24, -0.05, 0.80),
            (-0.24, -0.05, 0.80),
            (-0.22,  0.34, 0.72),
            (0.22,   0.34, 0.72),
        ]
        hud_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.fighter_hud_vao = _make_3d_quad_vao(ctx, self.screen_prog, hud_corners, hud_uvs)
        self.fighter_hud_surf = pygame.Surface((320, 280), pygame.SRCALPHA)
        self.fighter_hud_tex = ctx.texture((320, 280), 4)
        self.fighter_hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fighter_hud_tex.repeat_x = False
        self.fighter_hud_tex.repeat_y = False
        self._last_fhud_t = -1.0

        # Load optional F-15 texture overlays from F15_TEX_DIR if present
        self.f15_hud_img = None
        try:
            from config import F15_TEX_DIR
            hp = os.path.join(F15_TEX_DIR, "HUD.png")
            if os.path.isfile(hp):
                raw_hud = pygame.image.load(hp).convert_alpha()
                self.f15_hud_img = pygame.transform.smoothscale(raw_hud, (320, 280))
                self.f15_hud_img.set_alpha(90)
        except Exception:
            self.f15_hud_img = None

    def _pack_static_vao(self, ctx, parts_list):
        n_st = len(parts_list)
        st_data = np.zeros((n_st, 25), dtype=np.float32)
        for i, (local_m, col, metal, rough, tex_mode, em) in enumerate(parts_list):
            st_data[i, 0:16] = local_m.T.reshape(-1)
            st_data[i, 16:19] = col
            st_data[i, 19:22] = em
            st_data[i, 22:25] = (metal, rough, tex_mode)
        vbo = ctx.buffer(st_data.tobytes())
        vao = ctx.vertex_array(
            self.batch_prog,
            [
                (self._box_vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv"),
                (vbo, "4f 4f 4f 4f 3f 3f 3f /i", "i_col0", "i_col1", "i_col2", "i_col3", "i_color", "i_emissive", "i_mat"),
            ],
        )
        return vao, vbo, n_st

    def _build_fighter_static_parts(self):
        """F-15 Eagle Fighter Jet 3D Cockpit: panoramic bubble canopy (no center bar), HUD combiner posts & tactical consoles."""
        parts = []
        dark_gun = (0.012, 0.014, 0.016)
        carbon_col = (0.008, 0.010, 0.012)
        panel_col = (0.016, 0.018, 0.022)
        bezel_col = (0.006, 0.008, 0.010)
        trim_metal = (0.10, 0.11, 0.12)
        f15_grey = (0.48, 0.52, 0.58)
        f15_dark = (0.20, 0.23, 0.27)
        zero_em = (0.0, 0.0, 0.0)

        # 1. Tactical F-15 Instrument Panel & Glareshield
        parts.append((self._box(0.0, -0.34, 0.95, 1.66, 0.42, 0.14, rx=0.15), panel_col, 0.38, 0.50, 2.0, zero_em))
        parts.append((self._box(0.0, -0.60, 0.92, 1.66, 0.26, 0.30), dark_gun, 0.28, 0.65, 0.0, zero_em))
        parts.append((self._box(0.0, -0.118, 0.95, 1.64, 0.040, 0.32, rx=0.04), carbon_col, 0.30, 0.38, 1.0, zero_em))
        # Up-Front Controller (UFC) tactical keypad + twin green/amber master caution LEDs
        parts.append((self._box(0.0, -0.142, 0.85, 0.44, 0.055, 0.05), bezel_col, 0.50, 0.35, 2.0, zero_em))
        for bx, em in [(0.16, (0.05, 1.0, 0.30)), (0.08, (0.05, 1.0, 0.30)), (-0.08, (1.0, 0.65, 0.06)), (-0.16, (1.0, 0.18, 0.10))]:
            parts.append((self._box(bx, -0.140, 0.822, 0.028, 0.016, 0.012), bezel_col, 0.15, 0.3, 0.0, em))

        # 2. Twin slim metallic HUD combiner side posts (leave center 100% open & transparent!)
        for sx in (0.245, -0.245):
            parts.append((self._box(sx, 0.13, 0.77, 0.016, 0.38, 0.020, rx=-0.22), trim_metal, 0.85, 0.25, 2.0, zero_em))
        parts.append((self._box(0.0, -0.065, 0.82, 0.48, 0.018, 0.045), dark_gun, 0.55, 0.34, 2.0, zero_em))

        # 3. Recessed MFD bezels behind screen quads
        for sx in (0.45, 0.0, -0.45):
            parts.append((self._box(sx, -0.32, 0.862, 0.465, 0.265, 0.018, rx=0.15), bezel_col, 0.75, 0.28, 2.0, zero_em))

        # 4. Wide Panoramic F-15 Bubble Canopy Bow (LEFT & RIGHT angled arches ONLY — ZERO center bar!)
        parts.append((self._box(0.79, 0.19, 0.72, 0.048, 0.76, 0.058, rx=-0.42, rz=-0.16), dark_gun, 0.60, 0.32, 2.0, zero_em))
        parts.append((self._box(-0.79, 0.19, 0.72, 0.048, 0.76, 0.058, rx=-0.42, rz=0.16), dark_gun, 0.60, 0.32, 2.0, zero_em))
        parts.append((self._box(0.0, 0.54, 0.54, 1.48, 0.052, 0.075), dark_gun, 0.58, 0.32, 2.0, zero_em))
        # Side canopy sills + rear canopy arch
        for side in (1.0, -1.0):
            parts.append((self._box(side * 0.84, -0.18, 0.26, 0.12, 0.065, 1.38), carbon_col, 0.32, 0.38, 1.0, zero_em))
            parts.append((self._box(side * 0.86, -0.46, 0.22, 0.16, 0.48, 1.44), dark_gun, 0.28, 0.56, 0.0, zero_em))
            parts.append((self._box(side * 0.82, 0.18, -0.38, 0.068, 0.82, 0.078, rz=side * -0.14), dark_gun, 0.52, 0.38, 2.0, zero_em))
            for sz_i, sz in enumerate((0.62, 0.44, 0.26, 0.08)):
                em = (0.06, 0.95, 0.34) if (sz_i % 2 == 0) else (1.0, 0.62, 0.08)
                parts.append((self._box(side * 0.77, -0.20, sz, 0.014, 0.014, 0.032), bezel_col, 0.1, 0.3, 0.0, em))

        # 5. Floor, ejection seat headrest bulkhead & F-15 tactical side wings/intakes visible out side canopy!
        parts.append((self._box(0.0, -0.78, 0.20, 1.80, 0.06, 1.80), dark_gun, 0.20, 0.80, 0.0, zero_em))
        parts.append((self._box(0.0, -0.04, -0.52, 0.62, 1.24, 0.10), dark_gun, 0.32, 0.58, 1.0, zero_em))
        parts.append((self._box(0.0, 0.42, -0.47, 0.34, 0.18, 0.06), (0.68, 0.52, 0.08), 0.2, 0.45, 0.0, (0.28, 0.22, 0.02)))
        for side in (1.0, -1.0):
            # Swept delta-trapezoid F-15 Eagle wing & twin vertical tail fins (strictly aft & outside canopy!)
            parts.append((self._box(side * 3.8, -0.65, -2.25, 5.2, 0.14, 2.15, ry=side * -0.34), f15_grey, 0.72, 0.28, 2.0, zero_em))
            parts.append((self._box(side * 1.45, -0.42, -0.95, 0.72, 0.62, 1.85), f15_dark, 0.68, 0.32, 2.0, zero_em))
            parts.append((self._box(side * 1.15, 0.85, -4.40, 0.12, 1.85, 1.45), f15_grey, 0.72, 0.28, 2.0, zero_em))
        return parts

    def _box(self, tx, ty, tz, sx, sy, sz, rx=0.0, ry=0.0, rz=0.0):
        m = self._mt(tx, ty, tz)
        if ry:
            m = m @ self._ry(ry)
        if rx:
            m = m @ self._rx(rx)
        if rz:
            m = m @ self._rz(rz)
        return m @ self._ms(sx, sy, sz)

    def _build_static_parts(self):
        parts = []
        # Authentic deep neutral charcoal / matte black / gunmetal airliner cockpit linear PBR palette
        dark_frame = (0.011, 0.012, 0.014)
        carbon_col = (0.008, 0.009, 0.010)
        panel_col = (0.015, 0.016, 0.019)
        bezel_col = (0.006, 0.007, 0.008)
        trim_metal = (0.09, 0.095, 0.105)
        side_console = (0.013, 0.014, 0.017)
        bulkhead = (0.010, 0.011, 0.013)
        wing_silver = (0.62, 0.64, 0.68)
        engine_navy = (0.05, 0.12, 0.26)
        zero_em = (0.0, 0.0, 0.0)

        # 1. Main Instrument Panel backing (tilted +0.15 to match screens and placed cleanly behind at z=0.95!)
        parts.append((self._box(0.0, -0.34, 0.95, 1.84, 0.42, 0.14, rx=0.15), panel_col, 0.32, 0.56, 2.0, zero_em))
        parts.append((self._box(0.0, -0.60, 0.92, 1.84, 0.26, 0.30), dark_frame, 0.22, 0.72, 0.0, zero_em))

        # 2. Carbon-Fiber Glareshield coaming hood + slim brushed-metal trim lip
        parts.append((self._box(0.0, -0.118, 0.96, 1.88, 0.042, 0.34, rx=0.04), carbon_col, 0.25, 0.38, 1.0, zero_em))
        parts.append((self._box(0.0, -0.098, 0.80, 1.82, 0.008, 0.026), trim_metal, 0.82, 0.28, 2.0, zero_em))
        # Recessed MCP Autopilot panel cleanly positioned ABOVE the displays (y=-0.158, z=0.845)
        parts.append((self._box(0.0, -0.158, 0.865, 0.94, 0.040, 0.046), bezel_col, 0.45, 0.38, 2.0, zero_em))
        # Crisp illuminated MCP autopilot LED buttons & metallic rotary knobs IN FRONT of MCP face (z=0.835)
        for bx, em in [
            (0.34, (0.06, 0.92, 0.38)), (0.23, (1.0, 0.58, 0.08)), (0.12, (0.10, 0.82, 1.0)),
            (0.00, (1.0, 0.62, 0.10)), (-0.12, (0.10, 0.82, 1.0)), (-0.23, (0.06, 0.92, 0.38)),
            (-0.34, (1.0, 0.52, 0.08)),
        ]:
            parts.append((self._box(bx, -0.158, 0.836, 0.032, 0.013, 0.012), bezel_col, 0.15, 0.3, 0.0, em))
        for kx in (0.41, 0.06, -0.06, -0.41):
            parts.append((self._box(kx, -0.158, 0.828, 0.020, 0.020, 0.026), trim_metal, 0.88, 0.25, 2.0, zero_em))

        # 3. Recessed beveled metallic screen bezels cleanly behind screen quads (z=0.862, rx=+0.15!)
        for sx in (0.45, 0.0, -0.45):
            parts.append((self._box(sx, -0.32, 0.862, 0.465, 0.265, 0.018, rx=0.15), bezel_col, 0.72, 0.30, 2.0, zero_em))
            parts.append((self._box(sx, -0.192, 0.870, 0.470, 0.009, 0.024, rx=0.15), trim_metal, 0.82, 0.26, 2.0, zero_em))
            parts.append((self._box(sx, -0.448, 0.832, 0.470, 0.009, 0.024, rx=0.15), trim_metal, 0.82, 0.26, 2.0, zero_em))

        # 4. Sleek Angled Dark Metallic Windshield Mullions & Pillars
        # Slim center post with inner bevel trim
        parts.append((self._box(0.0, 0.19, 0.86, 0.044, 0.78, 0.056, rx=-0.50), dark_frame, 0.55, 0.36, 2.0, zero_em))
        parts.append((self._box(0.0, 0.19, 0.832, 0.016, 0.74, 0.014, rx=-0.50), trim_metal, 0.75, 0.30, 2.0, zero_em))
        # Left & Right A-pillars
        parts.append((self._box(0.84, 0.18, 0.78, 0.062, 0.78, 0.072, rx=-0.46, rz=-0.12), dark_frame, 0.52, 0.38, 2.0, zero_em))
        parts.append((self._box(-0.84, 0.18, 0.78, 0.062, 0.78, 0.072, rx=-0.46, rz=0.12), dark_frame, 0.52, 0.38, 2.0, zero_em))
        # Left & Right B-pillars behind side windows
        parts.append((self._box(0.87, 0.14, -0.34, 0.092, 0.84, 0.105, rz=-0.12), dark_frame, 0.42, 0.46, 2.0, zero_em))
        parts.append((self._box(-0.87, 0.14, -0.34, 0.092, 0.84, 0.105, rz=0.12), dark_frame, 0.42, 0.46, 2.0, zero_em))

        # 5. Upper Windshield Header & Side Window Upper Rails
        parts.append((self._box(0.0, 0.52, 0.64, 1.66, 0.078, 0.12), dark_frame, 0.42, 0.42, 2.0, zero_em))
        parts.append((self._box(0.80, 0.52, 0.14, 0.088, 0.078, 1.02), dark_frame, 0.42, 0.42, 2.0, zero_em))
        parts.append((self._box(-0.80, 0.52, 0.14, 0.088, 0.078, 1.02), dark_frame, 0.42, 0.42, 2.0, zero_em))

        # 6. Lower Side Window Sills, Carbon Armrests & Illuminated Side Consoles
        for side in (1.0, -1.0):
            parts.append((self._box(side * 0.90, -0.20, 0.30, 0.12, 0.07, 1.36), carbon_col, 0.28, 0.40, 1.0, zero_em))
            parts.append((self._box(side * 0.91, -0.48, 0.24, 0.16, 0.48, 1.48), side_console, 0.25, 0.60, 0.0, zero_em))
            for sz_i, sz in enumerate((0.68, 0.48, 0.28, 0.08)):
                em = (0.10, 0.72, 0.95) if (sz_i % 2 == 0) else (0.95, 0.56, 0.10)
                parts.append((self._box(side * 0.83, -0.22, sz, 0.014, 0.014, 0.034), bezel_col, 0.1, 0.3, 0.0, em))

        # 7. 3D Overhead Switch & Autopilot Panel (visible when looking UP with mouse freelook!)
        parts.append((self._box(0.0, 0.58, 0.14, 1.56, 0.075, 1.04, rx=0.12), panel_col, 0.42, 0.46, 2.0, zero_em))
        for row_i, oz in enumerate((0.46, 0.30, 0.14, -0.02)):
            oy = 0.52 + (0.46 - oz) * 0.11
            for col_i in range(-5, 6):
                ox = col_i * 0.115
                if (row_i + col_i) % 3 == 0:
                    em = (0.12, 0.82, 0.34)
                elif (row_i + col_i) % 3 == 1:
                    em = (0.92, 0.56, 0.10)
                else:
                    em = (0.14, 0.72, 0.95)
                parts.append((self._box(ox, oy, oz, 0.028, 0.014, 0.022, rx=0.12), bezel_col, 0.3, 0.35, 0.0, em))
            parts.append((self._box(0.0, oy - 0.008, oz - 0.06, 1.24, 0.010, 0.010, rx=0.12), trim_metal, 0.85, 0.26, 2.0, zero_em))

        # 8. Center Pedestal Console (Throttle Quadrant Base + Radio Stack)
        parts.append((self._box(0.0, -0.62, 0.42, 0.36, 0.28, 0.92), panel_col, 0.38, 0.48, 2.0, zero_em))
        parts.append((self._box(0.0, -0.475, 0.48, 0.24, 0.03, 0.30), bezel_col, 0.55, 0.34, 2.0, zero_em))
        for rz_pos, em in [(0.24, (0.92, 0.56, 0.10)), (0.14, (0.14, 0.78, 0.95)), (0.04, (0.12, 0.85, 0.38))]:
            parts.append((self._box(0.0, -0.476, rz_pos, 0.24, 0.010, 0.026), bezel_col, 0.2, 0.3, 0.0, em))

        # 9. Floor & Rear Cabin Bulkhead + Flight-Deck Door (enclosed 360° freelook)
        parts.append((self._box(0.0, -0.78, 0.20, 1.96, 0.06, 1.85), bulkhead, 0.15, 0.85, 0.0, zero_em))
        parts.append((self._box(0.0, -0.06, -0.58, 1.92, 1.44, 0.08), bulkhead, 0.22, 0.68, 0.0, zero_em))
        parts.append((self._box(0.0, -0.08, -0.535, 0.66, 1.28, 0.03), panel_col, 0.35, 0.52, 2.0, zero_em))
        parts.append((self._box(0.90, 0.06, -0.48, 0.10, 1.22, 0.32), bulkhead, 0.22, 0.65, 0.0, zero_em))
        parts.append((self._box(-0.90, 0.06, -0.48, 0.10, 1.22, 0.32), bulkhead, 0.22, 0.65, 0.0, zero_em))

        # 10. Exterior Swept 3D Wings + Underwing Jet Engine Nacelles (strictly aft & outside side windows!)
        # Visible ONLY when looking LEFT/RIGHT out side windows — NEVER enters front windshield!
        for side in (1.0, -1.0):
            parts.append((self._box(side * 4.6, -0.95, -2.55, 6.2, 0.18, 1.75, ry=side * -0.28, rz=side * 0.04), wing_silver, 0.72, 0.26, 2.0, zero_em))
            # Winglet tip
            parts.append((self._box(side * 7.55, -0.55, -3.45, 0.12, 0.92, 0.65, rz=side * -0.22), engine_navy, 0.55, 0.30, 2.0, zero_em))
            # Underwing jet engine cowling & metallic intake ring
            parts.append((self._box(side * 3.15, -1.32, -1.65, 0.88, 0.88, 2.05), engine_navy, 0.65, 0.28, 2.0, zero_em))
            parts.append((self._box(side * 3.15, -1.32, -0.60, 0.92, 0.92, 0.14), wing_silver, 0.90, 0.20, 2.0, zero_em))
        return parts

    def _update_displays(self, sim_time: float, telemetry: dict):
        """Draws crisp live PFD (left), ND Radar (center), and EICAS (right) onto the 768x256 GPU texture."""
        if (sim_time - self._last_disp_t) < 0.045 and self._last_disp_t >= 0.0:
            return
        self._last_disp_t = sim_time

        import pygame

        surf = self.disp_surf
        surf.fill((8, 13, 22, 255))

        pitch = float(telemetry.get("pitch", 0.0))
        roll = float(telemetry.get("roll", 0.0))
        yaw = float(telemetry.get("yaw", 0.0))
        speed_kt = float(telemetry.get("speed_kt", 0.0))
        alt_m = float(telemetry.get("alt_m", 0.0))
        climb_rate = float(telemetry.get("climb_rate", 0.0))
        flaps = float(telemetry.get("flaps", 0.0))
        throttle = float(telemetry.get("throttle", 0.0))
        fuel_pct = float(telemetry.get("fuel_pct", 100.0))
        speed_boost = bool(telemetry.get("speed_boost", False))
        engine_failed = bool(telemetry.get("engine_failed", False))
        weather_name = str(telemetry.get("weather_name", "Clear"))
        dest_code = str(telemetry.get("dest_code", "CDG"))
        dist_km = float(telemetry.get("dist_km", 0.0))
        bearing_deg = float(telemetry.get("bearing_deg", 0.0))
        heading_deg = float(telemetry.get("heading_deg", 0.0))
        territory = str(telemetry.get("territory", "EGYPT"))
        atc_hazard = bool(telemetry.get("atc_hazard", False))
        atc_text = str(telemetry.get("atc_text", ""))

        # --- PANEL 1: PFD (0..256) ---
        pfd_rect = pygame.Rect(4, 4, 248, 248)
        pygame.draw.rect(surf, (10, 16, 26), pfd_rect)

        # Rotating artificial horizon clipped inside (44, 34, 168, 164)
        ah_rect = pygame.Rect(46, 36, 164, 164)
        cx, cy = ah_rect.centerx, ah_rect.centery
        old_clip = surf.get_clip()
        surf.set_clip(ah_rect)
        # Horizon tilts opposite to roll so left bank (+roll) tilts horizon CW (left wing down)
        cr, sr = math.cos(roll), math.sin(roll)
        pitch_px = max(-72.0, min(72.0, math.degrees(pitch) * 2.8))
        hx = cx - sr * pitch_px
        hy = cy + cr * pitch_px
        span = 220.0
        dx, dy = cr * span, sr * span
        nx, ny = -sr * span, cr * span
        sky_poly = [(hx - dx, hy - dy), (hx + dx, hy + dy), (hx + dx - nx, hy + dy - ny), (hx - dx - nx, hy - dy - ny)]
        gnd_poly = [(hx - dx, hy - dy), (hx + dx, hy + dy), (hx + dx + nx, hy + dy + ny), (hx - dx + nx, hy - dy + ny)]
        pygame.draw.polygon(surf, (24, 110, 195), sky_poly)
        pygame.draw.polygon(surf, (124, 78, 36), gnd_poly)
        pygame.draw.line(surf, (240, 248, 255), (hx - dx, hy - dy), (hx + dx, hy + dy), 2)
        # Pitch ladder ticks
        for deg in (-20, -10, 10, 20):
            off = -deg * 2.8
            px = hx - sr * off
            py = hy + cr * off
            w_tick = 24 if abs(deg) == 10 else 36
            pygame.draw.line(surf, (235, 245, 255), (px - cr * w_tick, py - sr * w_tick), (px + cr * w_tick, py + sr * w_tick), 1)
        surf.set_clip(old_clip)
        pygame.draw.rect(surf, (70, 120, 165), ah_rect, 1)

        # Fixed aircraft flight director chevron
        pygame.draw.line(surf, (255, 210, 40), (cx - 26, cy), (cx - 8, cy), 3)
        pygame.draw.line(surf, (255, 210, 40), (cx + 8, cy), (cx + 26, cy), 3)
        pygame.draw.rect(surf, (255, 210, 40), (cx - 3, cy - 3, 6, 6))

        # Left Speed Tape & Right Altitude Tape
        pygame.draw.rect(surf, (14, 22, 34), (6, 36, 38, 164))
        pygame.draw.rect(surf, (14, 22, 34), (212, 36, 40, 164))
        surf.blit(self.font_sm.render("IAS", True, (140, 210, 255)), (10, 22))
        surf.blit(self.font_md.render(f"{int(speed_kt):03d}", True, (90, 255, 160)), (10, 110))
        surf.blit(self.font_sm.render("ALT", True, (140, 210, 255)), (218, 22))
        surf.blit(self.font_md.render(f"{int(alt_m):04d}", True, (90, 255, 160)), (214, 110))
        vs_col = (120, 255, 160) if climb_rate >= -4.0 else (255, 130, 90)
        surf.blit(self.font_sm.render(f"VS {climb_rate:+.0f}", True, vs_col), (186, 206))
        surf.blit(self.font_sm.render(f"HDG {int(heading_deg):03d}", True, (120, 230, 255)), (96, 206))
        if speed_boost:
            surf.blit(self.font_md.render("2X AFTERBURNER", True, (65, 235, 255)), (58, 8))
        else:
            surf.blit(self.font_md.render("PFD  A/T  FD", True, (120, 255, 175)), (76, 8))
        if atc_text:
            atc_col = (255, 75, 70) if atc_hazard else (105, 255, 165)
            pygame.draw.rect(surf, (45, 12, 16) if atc_hazard else (12, 34, 28), (8, 226, 240, 22))
            surf.blit(self.font_sm.render(atc_text[:34], True, atc_col), (12, 231))
        pygame.draw.rect(surf, (58, 92, 128), pfd_rect, 2)

        # --- PANEL 2: ND NAVIGATION & WEATHER RADAR (256..512) ---
        nd_rect = pygame.Rect(260, 4, 248, 248)
        pygame.draw.rect(surf, (7, 13, 21), nd_rect)
        ncx, ncy = 384, 152
        for rad in (36, 72, 106):
            pygame.draw.circle(surf, (32, 74, 96), (ncx, ncy), rad, 1)
        pygame.draw.line(surf, (36, 90, 112), (ncx, ncy - 110), (ncx, ncy + 20), 1)
        pygame.draw.line(surf, (36, 90, 112), (ncx - 108, ncy), (ncx + 108, ncy), 1)

        # Weather radar storm cells when Rainy or Thunderstorm
        if weather_name in ("Rainy", "Thunderstorm"):
            storm_r = 38 if weather_name == "Thunderstorm" else 24
            pulse = int(6 * math.sin(sim_time * 3.0))
            pygame.draw.circle(surf, (25, 125, 52), (ncx - 32, ncy - 54), storm_r + pulse)
            pygame.draw.circle(surf, (215, 170, 28), (ncx - 28, ncy - 56), int(storm_r * 0.65))
            if weather_name == "Thunderstorm":
                pygame.draw.circle(surf, (220, 42, 42), (ncx - 25, ncy - 58), int(storm_r * 0.36))
                pygame.draw.circle(surf, (190, 36, 48), (ncx + 36, ncy - 44), 16)

        # Enemy fighter blips on radar in Fighter/War Mode!
        enemy_blips = telemetry.get("enemy_blips") or []
        if enemy_blips:
            sweep_ang = (sim_time * 2.2) % (2.0 * math.pi)
            pygame.draw.line(surf, (40, 235, 110), (ncx, ncy), (ncx + math.sin(sweep_ang) * 102, ncy - math.cos(sweep_ang) * 102), 2)
            for bx_rel, bz_rel in enemy_blips[:12]:
                px_b = int(ncx + max(-98, min(98, bx_rel * 96)))
                py_b = int(ncy - max(-98, min(98, bz_rel * 96)))
                pygame.draw.rect(surf, (255, 62, 62), (px_b - 4, py_b - 4, 8, 8))
                pygame.draw.rect(surf, (255, 220, 120), (px_b - 2, py_b - 2, 4, 4))

        # Destination magenta course line & waypoint diamond
        rel_rad = math.radians(bearing_deg - heading_deg)
        wx = ncx + math.sin(rel_rad) * 86.0
        wy = ncy - math.cos(rel_rad) * 86.0
        pygame.draw.line(surf, (235, 85, 255), (ncx, ncy), (wx, wy), 2)
        pygame.draw.polygon(surf, (255, 120, 255), [(wx, wy - 6), (wx + 6, wy), (wx, wy + 6), (wx - 6, wy)])
        # Ownship triangle
        pygame.draw.polygon(surf, (255, 225, 65), [(ncx, ncy - 9), (ncx - 7, ncy + 7), (ncx + 7, ncy + 7)])

        if telemetry.get("fighter_mode"):
            kills = int(telemetry.get("war_kills", 0))
            surf.blit(self.font_md.render(f"F-15 RADAR · KILLS:{kills}", True, (70, 255, 120)), (270, 10))
        else:
            surf.blit(self.font_md.render(f"ND  WPT:{dest_code}", True, (235, 130, 255)), (270, 10))
        surf.blit(self.font_sm.render(f"DIST {dist_km:.1f} KM", True, (130, 235, 255)), (270, 28))
        surf.blit(self.font_sm.render(f"HDG {int(heading_deg):03d}", True, (120, 255, 165)), (442, 10))
        surf.blit(self.font_sm.render(f"TERR: {territory[:19]}", True, (255, 225, 125)), (270, 226))
        pygame.draw.rect(surf, (58, 92, 128), nd_rect, 2)

        # --- PANEL 3: EICAS ENGINE & SYSTEMS (512..768) ---
        ei_rect = pygame.Rect(516, 4, 248, 248)
        pygame.draw.rect(surf, (9, 14, 22), ei_rect)
        surf.blit(self.font_md.render("EICAS  ENG / SYS", True, (120, 220, 255)), (528, 10))

        n1_pct = 14.0 if engine_failed else min(112.0, throttle * (110.0 if speed_boost else 94.0))
        for ei, ex in enumerate((568, 696)):
            col_ring = (255, 62, 62) if engine_failed else ((70, 235, 255) if speed_boost else (95, 255, 155))
            pygame.draw.circle(surf, (38, 52, 70), (ex, 84), 36, 4)
            arc_ang = min(1.0, n1_pct / 112.0) * math.pi * 1.45
            end_x = ex + math.cos(math.pi * 0.78 + arc_ang) * 32
            end_y = 84 + math.sin(math.pi * 0.78 + arc_ang) * 32
            pygame.draw.line(surf, col_ring, (ex, 84), (end_x, end_y), 3)
            surf.blit(self.font_sm.render(f"ENG {ei + 1}", True, (185, 210, 235)), (ex - 18, 30))
            surf.blit(self.font_md.render(f"{n1_pct:4.0f}%", True, col_ring), (ex - 22, 92))

        # Fuel & Flaps bars
        surf.blit(self.font_sm.render(f"FUEL  {fuel_pct:3.0f}%", True, (235, 240, 250)), (530, 144))
        pygame.draw.rect(surf, (28, 36, 48), (618, 144, 130, 12))
        f_col = (95, 245, 145) if fuel_pct > 25.0 else (255, 90, 75)
        pygame.draw.rect(surf, f_col, (618, 144, int(130 * max(0.0, min(1.0, fuel_pct / 100.0))), 12))

        surf.blit(self.font_sm.render(f"FLAPS {int(flaps * 100):3d}%", True, (235, 240, 250)), (530, 166))
        pygame.draw.rect(surf, (28, 36, 48), (618, 166, 130, 12))
        pygame.draw.rect(surf, (110, 200, 255), (618, 166, int(130 * max(0.0, min(1.0, flaps))), 12))

        surf.blit(self.font_sm.render(f"WX: {weather_name.upper()}", True, (215, 230, 250)), (530, 188))
        if engine_failed:
            blink = int(sim_time * 6.0) % 2 == 0
            pygame.draw.rect(surf, (165, 20, 24) if blink else (95, 12, 16), (526, 210, 228, 32))
            surf.blit(self.font_md.render("!! LIGHTNING ENG FAIL !!", True, (255, 240, 160)), (534, 218))
        else:
            r_active = bool(telemetry.get("radio_active", False))
            r_name = str(telemetry.get("radio_station", "RADIO OFF"))
            r_freq = str(telemetry.get("radio_freq", ""))
            if r_active:
                pygame.draw.rect(surf, (16, 36, 56), (524, 212, 232, 32), border_radius=4)
                surf.blit(self.font_sm.render(f"{r_freq}  {r_name[:15]}", True, (110, 238, 255)), (530, 220))
            else:
                surf.blit(self.font_sm.render("HYD OK  ELEC OK  [R] FM", True, (95, 245, 150)), (530, 222))
        pygame.draw.rect(surf, (58, 92, 128), ei_rect, 2)

        raw = pygame.image.tostring(surf, "RGBA", True)
        self.disp_tex.write(raw)

    def _update_fighter_hud(self, sim_time: float, telemetry: dict):
        """Draws crisp see-through green F-15 Eagle holographic HUD combiner reticle + pitch ladder."""
        if (sim_time - self._last_fhud_t) < 0.035 and self._last_fhud_t >= 0.0:
            return
        self._last_fhud_t = sim_time
        import pygame

        surf = self.fighter_hud_surf
        surf.fill((0, 0, 0, 0))
        if self.f15_hud_img is not None:
            surf.blit(self.f15_hud_img, (0, 0))

        g_col = (55, 255, 120, 230)
        g_dim = (40, 210, 95, 155)
        cx, cy = 160, 140

        pitch = float(telemetry.get("pitch", 0.0))
        roll = float(telemetry.get("roll", 0.0))
        speed_kt = float(telemetry.get("speed_kt", 0.0))
        alt_m = float(telemetry.get("alt_m", 0.0))
        heading_deg = float(telemetry.get("heading_deg", 0.0))
        hp = float(telemetry.get("war_hp", 100.0))
        gun_firing = bool(telemetry.get("gun_firing", False))

        # Rotating green pitch ladder ticks
        cr, sr = math.cos(roll), math.sin(roll)
        pitch_px = max(-65.0, min(65.0, math.degrees(pitch) * 2.4))
        for deg in (-10, 0, 10):
            off = pitch_px - deg * 2.4
            px = cx - sr * off
            py = cy + cr * off
            w_in, w_out = 22, (58 if deg == 0 else 44)
            pygame.draw.line(surf, g_dim, (px - cr * w_out, py - sr * w_out), (px - cr * w_in, py - sr * w_in), 2)
            pygame.draw.line(surf, g_dim, (px + cr * w_in, py + sr * w_in), (px + cr * w_out, py + sr * w_out), 2)

        # Center 20mm Vulcan gun piper reticle
        ret_col = (255, 240, 80, 245) if gun_firing else g_col
        pygame.draw.circle(surf, ret_col, (cx, cy), 18, 2)
        pygame.draw.circle(surf, ret_col, (cx, cy), 3)
        pygame.draw.line(surf, ret_col, (cx - 28, cy), (cx - 12, cy), 2)
        pygame.draw.line(surf, ret_col, (cx + 12, cy), (cx + 28, cy), 2)
        pygame.draw.line(surf, ret_col, (cx, cy - 28), (cx, cy - 12), 2)
        pygame.draw.line(surf, ret_col, (cx, cy + 12), (cx, cy + 28), 2)

        # Crisp speed, altitude, heading, and weapon/HP readouts
        surf.blit(self.font_md.render(f"SPD {int(speed_kt):03d}", True, g_col), (12, 128))
        surf.blit(self.font_md.render(f"ALT {int(alt_m):04d}", True, g_col), (236, 128))
        surf.blit(self.font_md.render(f"HDG {int(heading_deg):03d}", True, g_col), (128, 18))
        w_txt = "20MM FIRING" if gun_firing else f"GUN RDY · HP {int(hp)}%"
        w_col = (255, 235, 95, 245) if gun_firing else ((255, 85, 85, 245) if hp < 35 else g_col)
        wt = self.font_sm.render(w_txt, True, w_col)
        surf.blit(wt, (cx - wt.get_width() // 2, 246))

        raw = pygame.image.tostring(surf, "RGBA", True)
        self.fighter_hud_tex.write(raw)

    def render(
        self,
        cockpit_world_mat: np.ndarray,
        view_mat: np.ndarray,
        proj_mat: np.ndarray,
        cam_pos: np.ndarray,
        light_dir: np.ndarray,
        night_factor: float,
        sim_time: float,
        telemetry: dict,
        pitch_input: float = 0.0,
        steer_input: float = 0.0,
        throttle_vis: float = 0.0,
        flaps: float = 0.0,
        speed_boost: bool = False,
        engine_failed: bool = False,
        rain_intensity: float = 0.0,
        airspeed_norm: float = 0.0,
        lightning_flash: float = 0.0,
        fighter_mode: bool = False,
    ):
        self._update_displays(sim_time, telemetry)
        if fighter_mode:
            self._update_fighter_hud(sim_time, telemetry)

        sp = self.solid_prog
        sp["u_view"].write(view_mat.T.tobytes())
        sp["u_proj"].write(proj_mat.T.tobytes())
        sp["u_light_dir"].value = (float(light_dir[0]), float(light_dir[1]), float(light_dir[2]))
        sp["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        sp["u_night_factor"].value = float(night_factor)
        sp["u_lightning_flash"].value = float(lightning_flash)

        def draw_part(local_m, col, metal, rough, tex_mode=0.0, emissive=(0.0, 0.0, 0.0)):
            m = cockpit_world_mat @ local_m
            sp["u_model"].write(m.T.tobytes())
            sp["u_color"].value = col
            sp["u_metallic"].value = metal
            sp["u_roughness"].value = rough
            sp["u_tex_mode"].value = tex_mode
            sp["u_emissive"].value = emissive
            self.box_vao.render()

        # 1. Static PBR cockpit shell (Airliner vs F-15 Panoramic Fighter Canopy)
        bp = self.batch_prog
        bp["u_cockpit_world"].write(cockpit_world_mat.T.tobytes())
        bp["u_view"].write(view_mat.T.tobytes())
        bp["u_proj"].write(proj_mat.T.tobytes())
        bp["u_light_dir"].value = (float(light_dir[0]), float(light_dir[1]), float(light_dir[2]))
        bp["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        bp["u_night_factor"].value = float(night_factor)
        bp["u_lightning_flash"].value = float(lightning_flash)
        if fighter_mode:
            self.fighter_static_vao.render(instances=self.fighter_static_count)
        else:
            self.static_vao.render(instances=self.static_count)

        # 2. Animated Controls (Fighter Center Stick + Left Afterburner Throttle vs Airliner Dual Yokes)
        thr_ang = -0.58 + max(0.0, min(1.15, throttle_vis)) * 1.10
        handle_em = (1.1, 0.14, 0.10) if engine_failed else ((0.18, 0.92, 1.15) if speed_boost else (0.04, 0.06, 0.08))
        if fighter_mode:
            # Left-hand twin F-15 throttle grip
            fpiv = self._mt(0.68, -0.44, 0.42) @ self._rx(thr_ang)
            draw_part(fpiv @ self._mt(0.0, 0.09, 0.0) @ self._ms(0.020, 0.18, 0.022), (0.50, 0.54, 0.60), 0.85, 0.28, 2.0)
            draw_part(fpiv @ self._mt(0.0, 0.18, 0.0) @ self._ms(0.075, 0.036, 0.044), (0.10, 0.12, 0.14), 0.35, 0.36, 1.0, handle_em)
            # Center fighter HOTAS joystick
            stick_p = max(-0.28, min(0.28, -pitch_input * 0.24))
            stick_r = max(-0.32, min(0.32, steer_input * 0.26))
            spiv = self._mt(0.0, -0.78, 0.54) @ self._rx(stick_p) @ self._rz(-stick_r)
            draw_part(spiv @ self._mt(0.0, 0.16, 0.0) @ self._ms(0.034, 0.32, 0.034), (0.05, 0.055, 0.065), 0.72, 0.32, 2.0)
            draw_part(spiv @ self._mt(0.0, 0.32, 0.0) @ self._ms(0.048, 0.085, 0.056), (0.02, 0.022, 0.026), 0.30, 0.42, 1.0)
            draw_part(spiv @ self._mt(0.0, 0.36, -0.026) @ self._ms(0.018, 0.018, 0.014), (0.78, 0.06, 0.04), 0.2, 0.3, 0.0, (0.85, 0.08, 0.04))
        else:
            for tx in (0.055, -0.055):
                piv = self._mt(tx, -0.49, 0.48) @ self._rx(thr_ang)
                draw_part(piv @ self._mt(0.0, 0.10, 0.0) @ self._ms(0.016, 0.20, 0.018), (0.55, 0.58, 0.64), 0.88, 0.25, 2.0)
                draw_part(piv @ self._mt(0.0, 0.20, 0.0) @ self._ms(0.052, 0.032, 0.036), (0.12, 0.13, 0.15), 0.35, 0.38, 1.0, handle_em)

            flp_ang = -0.45 + max(0.0, min(1.0, flaps)) * 0.95
            fpiv = self._mt(-0.13, -0.49, 0.44) @ self._rx(flp_ang)
            draw_part(fpiv @ self._mt(0.0, 0.08, 0.0) @ self._ms(0.012, 0.16, 0.014), (0.72, 0.74, 0.78), 0.85, 0.28, 2.0)
            draw_part(fpiv @ self._mt(0.0, 0.16, 0.0) @ self._ms(0.036, 0.022, 0.026), (0.90, 0.88, 0.84), 0.2, 0.35, 0.0, (0.25, 0.22, 0.12))

            yoke_pitch = max(-0.24, min(0.24, -pitch_input * 0.20))
            yoke_roll = max(-0.75, min(0.75, steer_input * 0.62))
            yoke_col = (0.018, 0.020, 0.024)
            yoke_hub = (0.055, 0.060, 0.072)
            for yx in (0.44, -0.44):
                base_piv = self._mt(yx, -0.82, 0.56) @ self._rx(yoke_pitch)
                draw_part(base_piv @ self._mt(0.0, 0.18, 0.0) @ self._ms(0.038, 0.36, 0.038), yoke_hub, 0.72, 0.32, 2.0)
                head = base_piv @ self._mt(0.0, 0.35, -0.02) @ self._rz(-yoke_roll)
                draw_part(head @ self._ms(0.22, 0.038, 0.036), yoke_col, 0.28, 0.40, 1.0)
                draw_part(head @ self._mt(0.0, 0.0, -0.020) @ self._ms(0.056, 0.056, 0.018), yoke_hub, 0.75, 0.28, 2.0)
                draw_part(head @ self._mt(0.105, 0.058, 0.0) @ self._ms(0.030, 0.125, 0.032), yoke_col, 0.22, 0.44, 1.0)
                draw_part(head @ self._mt(-0.105, 0.058, 0.0) @ self._ms(0.030, 0.125, 0.032), yoke_col, 0.22, 0.44, 1.0)
                draw_part(head @ self._mt(0.105, 0.120, -0.016) @ self._ms(0.014, 0.014, 0.012), (0.55, 0.04, 0.04), 0.2, 0.3, 0.0, (0.35, 0.04, 0.03))

        # 4. Crisp Live-Textured 3D Glass-Cockpit Displays (PFD, ND/Radar, EICAS)
        scp = self.screen_prog
        scp["u_model"].write(cockpit_world_mat.T.tobytes())
        scp["u_view"].write(view_mat.T.tobytes())
        scp["u_proj"].write(proj_mat.T.tobytes())
        scp["u_tex"].value = 0
        scp["u_brightness"].value = 1.08 if night_factor < 0.5 else 0.96
        self.disp_tex.use(location=0)
        self.pfd_vao.render()
        self.nd_vao.render()
        self.eicas_vao.render()

        # 5. Translucent Tinted 3D Front & Side Canopy Windows + Fighter HUD Combiner Glass
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = False

        if fighter_mode:
            scp["u_brightness"].value = 1.25
            self.fighter_hud_tex.use(location=0)
            self.fighter_hud_vao.render()

        gp = self.glass_prog
        gp["u_model"].write(cockpit_world_mat.T.tobytes())
        gp["u_view"].write(view_mat.T.tobytes())
        gp["u_proj"].write(proj_mat.T.tobytes())
        gp["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        gp["u_light_dir"].value = (float(light_dir[0]), float(light_dir[1]), float(light_dir[2]))
        gp["u_time"].value = float(sim_time)
        gp["u_rain_intensity"].value = float(rain_intensity)
        gp["u_airspeed_norm"].value = float(airspeed_norm)
        gp["u_night_factor"].value = float(night_factor)
        gp["u_lightning_flash"].value = float(lightning_flash)

        gp["u_is_side_window"].value = 0.0
        self.front_l_glass.render()
        self.front_r_glass.render()
        gp["u_is_side_window"].value = 1.0
        self.side_l_glass.render()
        gp["u_is_side_window"].value = -1.0
        self.side_r_glass.render()

        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)


# -----------------------------------------------------------------------------
# FULL FLIGHT SIMULATOR AUDIO MANAGER (assets\sfx\ — 6 Audio Files)
# -----------------------------------------------------------------------------
class SoundManager:
    """
    Loads and dynamically mixes all 6 flight-simulator SFX files from assets\\sfx\\:
      - pilot voice.WAV                                 : One-shot latched playback on takeoff / flight start
      - sinking.WAV                                     : Played on lightning hit / falling / ditching
      - Airplane Sound Effect (inside the airplane).mp3 : Smooth cabin engine loop scaled by airspeed & thrust
      - Rain Sounds 15 seconds soundtrack.mp3           : Continuous rain loop during Rainy & Thunderstorm
      - Thunder Sound effect.mp3                        : Comfortable distance-scaled thunder on lightning flashes
      - Wind Sound FX.mp3                               : Continuous wind loop scaled by wind, airspeed & altitude
    Gracefully handles headless / no-audio-device environments without ever crashing.
    """

    MAX_THUNDER_VOL = 0.40

    def __init__(self, sfx_paths: dict[str, str]):
        import pygame

        self.paths = dict(sfx_paths)
        self.enabled = False
        self.sounds: dict[str, object] = {}
        self.loaded_keys: list[str] = []
        self.channels: dict[str, object] = {}
        self._pending_thunders: list[tuple[float, float]] = []
        self._pilot_voice_played = False
        self.pilot_voice_play_count = 0
        self._sinking_played = False
        self._crash_falling_played = False
        self._water_crash_played = False
        self.crash_falling_play_count = 0
        self.water_crash_play_count = 0
        self._eng_vol_smooth = 0.0
        self._jet_vol_smooth = 0.0
        self.last_engine_volume = 0.0
        self.last_jet_volume = 0.0
        self.last_war_amb_volume = 0.0
        self.last_thunder_volume = 0.0
        self.last_explosion_volume = 0.0
        self.explosion_play_count = 0
        self.gun_is_playing = False
        self.menu_music_loaded = False
        self.menu_music_playing = False
        self.menu_music_path = ""
        self.music_master = 1.0
        self.sfx_master = 1.0
        self._menu_music_base_vol = 0.56

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
            pygame.mixer.set_num_channels(20)
            self.enabled = True
        except Exception:
            self.enabled = False

        if self.enabled:
            for key, path in self.paths.items():
                if path and os.path.isfile(path):
                    try:
                        self.sounds[key] = pygame.mixer.Sound(path)
                        self.loaded_keys.append(key)
                    except Exception:
                        pass
            self.channels = {
                "airplane": pygame.mixer.Channel(0),
                "rain": pygame.mixer.Channel(1),
                "wind": pygame.mixer.Channel(2),
                "pilot_voice": pygame.mixer.Channel(3),
                "sinking": pygame.mixer.Channel(4),
                "thunder": pygame.mixer.Channel(5),
                "thunder_alt": pygame.mixer.Channel(6),
                "jet_engine": pygame.mixer.Channel(7),
                "war_ambience": pygame.mixer.Channel(8),
                "gun_shot": pygame.mixer.Channel(9),
                "explosion": pygame.mixer.Channel(10),
                "explosion_alt": pygame.mixer.Channel(11),
                "crash_falling": pygame.mixer.Channel(12),
                "water_crash": pygame.mixer.Channel(13),
            }

    def set_master_volumes(self, music_vol: float, sfx_vol: float):
        """Updates master Music (0..1) and SFX (0..1) multipliers in real time from Settings."""
        self.music_master = max(0.0, min(1.0, float(music_vol)))
        self.sfx_master = max(0.0, min(1.0, float(sfx_vol)))
        if self.enabled and self.menu_music_playing:
            import pygame
            try:
                if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                    pygame.mixer.music.set_volume(max(0.0, min(1.0, self._menu_music_base_vol * self.music_master)))
            except Exception:
                pass

    def _ensure_loop(self, key: str, target_vol: float):
        if not self.enabled or key not in self.sounds:
            return
        ch = self.channels.get(key)
        snd = self.sounds[key]
        if ch is None:
            return
        vol = max(0.0, min(1.0, float(target_vol) * self.sfx_master))
        try:
            if vol <= 0.008:
                if ch.get_busy():
                    ch.set_volume(0.0)
                    ch.stop()
            else:
                if not ch.get_busy():
                    ch.play(snd, loops=-1, fade_ms=260)
                ch.set_volume(vol)
        except Exception:
            pass

    def reset_pilot_voice_latch(self, stop_current: bool = False):
        """Resets the one-shot pilot voice latch when launching a brand-new flight."""
        self._pilot_voice_played = False
        if stop_current and self.enabled:
            try:
                ch = self.channels.get("pilot_voice")
                if ch is not None and ch.get_busy():
                    ch.stop()
            except Exception:
                pass

    def play_pilot_voice(self) -> bool:
        """Plays pilot voice.WAV strictly ONCE per flight via a one-shot latch flag."""
        if self._pilot_voice_played:
            return False
        self._pilot_voice_played = True
        self.pilot_voice_play_count += 1
        if not self.enabled or "pilot_voice" not in self.sounds:
            return True
        try:
            ch = self.channels["pilot_voice"]
            if not ch.get_busy():
                ch.set_volume(max(0.0, min(1.0, 0.82 * self.sfx_master)))
                ch.play(self.sounds["pilot_voice"])
        except Exception:
            pass
        return True

    def stop_pilot_voice(self):
        """Immediately stops pilot voice.WAV (e.g. when returning to the Main Menu)."""
        if not self.enabled:
            return
        try:
            ch = self.channels.get("pilot_voice")
            if ch is not None and ch.get_busy():
                ch.stop()
        except Exception:
            pass

    def play_crash_falling(self, loop: bool = False, volume: float = 0.84) -> bool:
        """Plays Plane Crashing Sounds With Alarms.mp3 when entering a falling / emergency descent sequence."""
        key = "crash_falling" if "crash_falling" in self.sounds else "sinking"
        if not self.enabled or key not in self.sounds:
            return False
        try:
            ch = self.channels["crash_falling"]
            eff_vol = max(0.0, min(1.0, float(volume) * self.sfx_master))
            if self._crash_falling_played and ch.get_busy():
                ch.set_volume(eff_vol)
                return True
            self._crash_falling_played = True
            self.crash_falling_play_count += 1
            ch.set_volume(eff_vol)
            ch.play(self.sounds[key], loops=(-1 if loop else 0))
            return True
        except Exception:
            return False

    def ensure_crash_falling_loop(self, active: bool, volume: float = 0.42) -> bool:
        """
        Keeps Plane Crashing Sounds With Alarms.mp3 looping smoothly throughout an active emergency
        descent / approach / landing roll until stopped cleanly upon landing-stop, pause, crash, or menu return.
        """
        if not active:
            self.stop_crash_falling()
            return False
        key = "crash_falling" if "crash_falling" in self.sounds else "sinking"
        if not self.enabled or key not in self.sounds:
            return False
        try:
            ch = self.channels["crash_falling"]
            eff_vol = max(0.0, min(1.0, float(volume) * self.sfx_master))
            ch.set_volume(eff_vol)
            if not ch.get_busy():
                self._crash_falling_played = True
                self.crash_falling_play_count += 1
                ch.play(self.sounds[key], loops=-1)
            return True
        except Exception:
            return False

    def is_crash_falling_playing(self) -> bool:
        if not self.enabled:
            return False
        try:
            ch = self.channels.get("crash_falling")
            return bool(ch is not None and ch.get_busy())
        except Exception:
            return False

    def stop_crash_falling(self):
        self._crash_falling_played = False
        if not self.enabled:
            return
        try:
            ch = self.channels.get("crash_falling")
            if ch is not None and ch.get_busy():
                ch.stop()
        except Exception:
            pass

    def play_water_crash(self) -> bool:
        """Plays Waterside Explosion Water Sound Effects.mp3 when impacting/ditching into water."""
        self.stop_crash_falling()
        if self._water_crash_played:
            return False
        self._water_crash_played = True
        self.water_crash_play_count += 1
        key = "water_crash" if "water_crash" in self.sounds else "sinking"
        if not self.enabled or key not in self.sounds:
            return False
        try:
            ch = self.channels["water_crash"]
            ch.set_volume(max(0.0, min(1.0, 0.88 * self.sfx_master)))
            ch.play(self.sounds[key])
            return True
        except Exception:
            return False

    def stop_water_crash(self):
        self._water_crash_played = False
        if not self.enabled:
            return
        try:
            ch = self.channels.get("water_crash")
            if ch is not None and ch.get_busy():
                ch.stop()
        except Exception:
            pass

    def play_sinking(self):
        """Legacy helper mapped to water crash audio when ditching into water."""
        self.play_water_crash()

    def stop_sinking(self):
        self._sinking_played = False
        self.stop_crash_falling()
        self.stop_water_crash()
        if not self.enabled:
            return
        try:
            ch = self.channels.get("sinking")
            if ch is not None and ch.get_busy():
                ch.stop()
        except Exception:
            pass

    def stop_all_flight_sfx(self):
        """Immediately silences pilot voice, crash alarms, water splash, gun, explosions & all flight loops."""
        self.stop_all_loops()
        self.stop_pilot_voice()
        self.stop_sinking()
        if not self.enabled:
            return
        for k in ("thunder", "thunder_alt", "explosion", "explosion_alt"):
            try:
                ch = self.channels.get(k)
                if ch is not None and ch.get_busy():
                    ch.stop()
            except Exception:
                pass

    def queue_thunder(self, delay_s: float = 0.30, volume: float = 0.28):
        """Schedules Thunder Sound effect.mp3 at a comfortable, non-ear-piercing volume."""
        if not self.enabled or "thunder" not in self.sounds:
            return
        clamped_vol = max(0.08, min(self.MAX_THUNDER_VOL, float(volume)))
        self._pending_thunders.append((max(0.0, float(delay_s)), clamped_vol))

    def start_menu_music(self, music_path: str, volume: float = 0.56, start_s: float = 0.0) -> bool:
        """
        Loads & plays The Weeknd - Moth To A Flame .mp3 continuously across the Neon Studio Splash,
        3D Beat-Synced Trailer, and Two-Tier Main Menu without restarting if already playing.
        """
        if not self.enabled or not music_path or not os.path.isfile(music_path):
            return False
        import pygame
        try:
            self._menu_music_base_vol = max(0.0, min(1.0, float(volume)))
            eff_vol = max(0.0, min(1.0, self._menu_music_base_vol * self.music_master))
            if self.menu_music_playing and self.menu_music_loaded and pygame.mixer.music.get_busy():
                pygame.mixer.music.set_volume(eff_vol)
                return True
            # Always stop & reload music_path cleanly (in case RadioManager loaded another MP3 into mixer.music!)
            try:
                pygame.mixer.music.stop()
                if hasattr(pygame.mixer.music, "unload"):
                    pygame.mixer.music.unload()
            except Exception:
                pass
            pygame.mixer.music.load(music_path)
            self.menu_music_loaded = True
            self.menu_music_path = music_path
            pygame.mixer.music.set_volume(eff_vol)
            try:
                if start_s > 0.1:
                    pygame.mixer.music.play(loops=-1, start=float(start_s), fade_ms=450)
                else:
                    pygame.mixer.music.play(loops=-1, fade_ms=450)
            except Exception:
                pygame.mixer.music.play(loops=-1)
            self.menu_music_playing = True
            return True
        except Exception:
            self.menu_music_playing = False
            return False

    def fadeout_menu_music(self, fade_ms: int = 850):
        """Smoothly fades out the menu song when launching a Civil Flight or War Mode sortie."""
        if not self.enabled:
            self.menu_music_playing = False
            return
        import pygame
        try:
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.fadeout(max(50, int(fade_ms)))
        except Exception:
            pass
        self.menu_music_playing = False

    def play_explosion(self, volume: float = 0.68, distance_m: float = 0.0, in_cockpit: bool = False) -> bool:
        """Plays Big Explosion Sound Effect.mp3 with natural distance falloff for war & civil crashes."""
        if not self.enabled or "explosion" not in self.sounds:
            return False
        dist_atten = max(0.18, 1.0 - max(0.0, float(distance_m)) / 2800.0)
        cockpit_atten = 0.82 if in_cockpit else 1.0
        play_vol = max(0.0, min(0.76, float(volume) * dist_atten * cockpit_atten * self.sfx_master))
        self.last_explosion_volume = play_vol
        self.explosion_play_count += 1
        try:
            ch = self.channels["explosion"] if not self.channels["explosion"].get_busy() else self.channels["explosion_alt"]
            ch.set_volume(play_vol)
            ch.play(self.sounds["explosion"])
            return True
        except Exception:
            return False

    def set_gun_firing(self, is_firing: bool, in_cockpit: bool = False):
        """
        Exact SPACE gun audio control for gun shot.WAV:
          - Plays immediately when SPACE is pressed
          - Loops seamlessly if SPACE is held longer than clip duration
          - Stops IMMEDIATELY the instant SPACE is released!
        """
        if not self.enabled or "gun_shot" not in self.sounds:
            self.gun_is_playing = False
            return
        ch = self.channels.get("gun_shot")
        if ch is None:
            self.gun_is_playing = False
            return
        try:
            if is_firing:
                vol = max(0.0, min(1.0, (0.42 if in_cockpit else 0.54) * self.sfx_master))
                ch.set_volume(vol)
                if not ch.get_busy():
                    ch.play(self.sounds["gun_shot"], loops=-1)
                self.gun_is_playing = True
            else:
                if ch.get_busy() or self.gun_is_playing:
                    ch.stop()
                self.gun_is_playing = False
        except Exception:
            self.gun_is_playing = False

    def stop_all_loops(self):
        self._eng_vol_smooth = 0.0
        self._jet_vol_smooth = 0.0
        self.last_engine_volume = 0.0
        self.last_jet_volume = 0.0
        self.last_war_amb_volume = 0.0
        self.set_gun_firing(False)
        for k in ("airplane", "rain", "wind", "jet_engine", "war_ambience"):
            self._ensure_loop(k, 0.0)
        self._pending_thunders.clear()

    def update(
        self,
        dt: float,
        in_menu: bool,
        aircraft_state: str,
        speed: float,
        max_speed: float,
        throttle_vis: float,
        alt_m: float,
        on_ground: bool,
        speed_boost: bool,
        engine_failed: bool,
        weather: dict,
        cam_mode: str,
        paused: bool = False,
        war_mode: bool = False,
    ):
        if not self.enabled:
            return

        if in_menu or paused:
            self.stop_all_loops()
            return

        in_cockpit = cam_mode == "COCKPIT"

        # 1) Fire any due queued thunderclaps at comfortable capped volume (attenuated further inside cockpit)
        still_pending = []
        thunder_muffle = 0.78 if in_cockpit else 1.0
        for rem_t, vol in self._pending_thunders:
            rem_t -= dt
            if rem_t <= 0.0:
                play_vol = max(0.0, min(self.MAX_THUNDER_VOL, vol * thunder_muffle * self.sfx_master))
                self.last_thunder_volume = play_vol
                try:
                    ch = self.channels["thunder"] if not self.channels["thunder"].get_busy() else self.channels["thunder_alt"]
                    ch.set_volume(play_vol)
                    ch.play(self.sounds["thunder"])
                except Exception:
                    pass
            else:
                still_pending.append((rem_t, vol))
        self._pending_thunders = still_pending

        # 2) Engine Audio: Civil Cabin Engine vs War Mode Ace Combat 7 Fighter Jet Engine
        if war_mode:
            self._eng_vol_smooth = 0.0
            self.last_engine_volume = 0.0
            self._ensure_loop("airplane", 0.0)

            if aircraft_state in ("EXPLODED", "WATER_SINKING"):
                target_jet_vol = 0.0
            elif aircraft_state == "LIGHTNING_FALL" or engine_failed:
                target_jet_vol = 0.16
            else:
                spd_norm = max(0.0, min(1.0, abs(speed) / max(max_speed, 1.0)))
                thr_norm = max(0.0, min(1.0, throttle_vis))
                if on_ground and abs(speed) < 1.5 and thr_norm < 0.06:
                    target_jet_vol = 0.0
                else:
                    jet_bal = 0.86 if in_cockpit else 1.0
                    ab_add = 0.22 if speed_boost else 0.0
                    target_jet_vol = min(0.84, (0.18 + spd_norm * 0.34 + thr_norm * 0.18 + ab_add) * jet_bal)

            ramp_j = 6.5 if target_jet_vol <= 0.005 else 4.8
            self._jet_vol_smooth += (target_jet_vol - self._jet_vol_smooth) * min(1.0, ramp_j * max(dt, 1e-3))
            if target_jet_vol == 0.0 and self._jet_vol_smooth < 0.012:
                self._jet_vol_smooth = 0.0
            self.last_jet_volume = self._jet_vol_smooth
            self._ensure_loop("jet_engine", self._jet_vol_smooth)

            # War Ambience (gunfire, explosions, jet & heli flybys)
            war_amb_vol = 0.0 if aircraft_state in ("EXPLODED", "WATER_SINKING") else (0.34 if in_cockpit else 0.46)
            self.last_war_amb_volume = war_amb_vol
            self._ensure_loop("war_ambience", war_amb_vol)
        else:
            self._jet_vol_smooth = 0.0
            self.last_jet_volume = 0.0
            self.last_war_amb_volume = 0.0
            self._ensure_loop("jet_engine", 0.0)
            self._ensure_loop("war_ambience", 0.0)
            if self.gun_is_playing:
                self.set_gun_firing(False)

            if aircraft_state in ("EXPLODED", "WATER_SINKING"):
                target_eng_vol = 0.0
            elif aircraft_state == "LIGHTNING_FALL" or engine_failed:
                target_eng_vol = 0.14
            else:
                spd_norm = max(0.0, min(1.0, abs(speed) / max(max_speed, 1.0)))
                thr_norm = max(0.0, min(1.0, throttle_vis))
                if on_ground and abs(speed) < 1.5 and thr_norm < 0.06:
                    target_eng_vol = 0.0
                else:
                    cabin_bal = 0.90 if in_cockpit else 0.96
                    boost_add = 0.14 if speed_boost else 0.0
                    target_eng_vol = min(0.76, (0.12 + spd_norm * 0.34 + thr_norm * 0.20 + boost_add) * cabin_bal)

            ramp_rate = 6.5 if target_eng_vol <= 0.005 else 4.2
            self._eng_vol_smooth += (target_eng_vol - self._eng_vol_smooth) * min(1.0, ramp_rate * max(dt, 1e-3))
            if target_eng_vol == 0.0 and self._eng_vol_smooth < 0.012:
                self._eng_vol_smooth = 0.0
            self.last_engine_volume = self._eng_vol_smooth
            self._ensure_loop("airplane", self._eng_vol_smooth)

        # 3) Rain Sounds 15 seconds soundtrack.mp3 — loops in Rainy & Thunderstorm
        rain_int = float(weather.get("rain_intensity", 0.0))
        rain_vol = (rain_int * (0.38 if in_cockpit else 0.52)) if rain_int > 0.02 else 0.0
        self._ensure_loop("rain", rain_vol)

        # 4) Wind Sound FX.mp3 — loops in Windy/Thunderstorm OR high-speed / high-altitude airflow / falling dive
        wind_str = float(weather.get("wind_strength", 0.0))
        wind_wx = min(1.0, wind_str / 26.0)
        speed_air = max(0.0, min(1.0, (abs(speed) - 55.0) / 150.0)) if not on_ground else 0.0
        alt_air = max(0.0, min(0.45, (alt_m - 260.0) / 1400.0)) if not on_ground else 0.0
        fall_rush = 0.50 if aircraft_state == "LIGHTNING_FALL" else 0.0
        wind_level = max(wind_wx * 0.58, speed_air * 0.48 + alt_air * 0.32, fall_rush)
        if wind_level < 0.06:
            wind_vol = 0.0
        else:
            wind_vol = min(0.68, wind_level * (0.74 if in_cockpit else 0.92))
        self._ensure_loop("wind", wind_vol)


# -----------------------------------------------------------------------------
# GTA-STYLE IN-FLIGHT RADIO MANAGER (4 Stations + Real-Radio Seek & Auto-Next)
# -----------------------------------------------------------------------------
class RadioManager:
    """
    Real-radio broadcast controller for Hold-[R] GTA Radio Wheel:
      - Radio 9090, On Sport FM, Sha3by FM, Hits Radio (plus OFF)
      - Selecting a station picks a random track & random timestamp offset inside the audio
      - When a track ends naturally, advances to the next track starting cleanly from 0:00
      - Gracefully handles Unicode/Arabic/space filenames and non-MP3 containers without crashing
    """

    BOOST_CHANNEL_IDX = 14

    def __init__(self, stations: list[dict], volume: float = 0.56):
        self.stations = list(stations)
        self.volume = max(0.0, min(1.0, float(volume)))
        self.base_volume = self.volume
        self.station_idx: int = -1      # -1 = RADIO OFF
        self.track_idx: int = 0
        self.active: bool = False
        self.last_start_s: float = 0.0
        self.last_track_path: str = ""
        self._advance_guard_t: float = 0.0
        self._bad_paths: set[str] = set()
        self._boost_channel = None
        self._boost_playing: bool = False
        self._boost_snd_ref = None
        self._boost_pcm_cache: dict[tuple[str, float], tuple[np.ndarray, int]] = {}

    def _get_effective_volume(self, station_idx: int) -> float:
        mult = 1.0
        if 0 <= station_idx < len(self.stations):
            mult = float(self.stations[station_idx].get("volume_mult", 1.0))
        return max(0.0, min(1.0, float(self.volume) * max(0.1, mult)))

    def _stop_boost_channel(self):
        self._boost_playing = False
        if self._boost_channel is not None:
            try:
                self._boost_channel.stop()
            except Exception:
                pass
        self._boost_snd_ref = None

    def _get_boosted_pcm(self, path: str, gain_db: float):
        import pygame
        cache_key = (path, round(float(gain_db), 2))
        cached = self._boost_pcm_cache.get(cache_key)
        if cached is not None:
            return cached
        raw_snd = pygame.mixer.Sound(path)
        arr = pygame.sndarray.array(raw_snd)
        sr_info = pygame.mixer.get_init()
        sr = int(sr_info[0]) if sr_info else 44100
        is_stereo = (arr.ndim == 2)
        m = (arr.mean(axis=1) if is_stereo else arr).astype(np.float32) * (1.0 / 32768.0)
        gain = float(10.0 ** (float(gain_db) / 20.0))
        m *= gain
        # Smooth tanh soft-limiter so loud Sport FM boost never clips harshly
        lim = 0.78
        over = np.abs(m) > lim
        if np.any(over):
            mo = m[over]
            m[over] = np.sign(mo) * (lim + (1.0 - lim) * np.tanh((np.abs(mo) - lim) / (1.0 - lim)))
        pk = float(np.max(np.abs(m))) + 1e-6
        if pk > 0.92:
            m *= (0.92 / pk)
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
        pcm = np.round(np.clip(m, -0.96, 0.96) * 32767.0).astype(np.int16)
        if is_stereo:
            pcm = np.column_stack((pcm, pcm))
        self._boost_pcm_cache[cache_key] = (pcm, sr)
        return pcm, sr

    def prewarm_boosted_stations(self):
        """Pre-computes soft-limited loudness boost buffers (e.g. On Sport FM) so in-flight tuning is instant."""
        import pygame
        if not pygame.mixer.get_init():
            return
        for st in self.stations:
            gdb = float(st.get("boost_gain_db", 0.0))
            if gdb <= 0.0:
                continue
            for path, _title, _dur in st.get("tracks", []):
                if path and os.path.isfile(path) and path not in self._bad_paths:
                    try:
                        self._get_boosted_pcm(path, gdb)
                    except Exception:
                        pass

    @property
    def station_name(self) -> str:
        if not self.active or self.station_idx < 0 or self.station_idx >= len(self.stations):
            return "RADIO OFF"
        return str(self.stations[self.station_idx]["name"])

    @property
    def station_freq(self) -> str:
        if not self.active or self.station_idx < 0 or self.station_idx >= len(self.stations):
            return "---"
        return str(self.stations[self.station_idx]["freq"])

    @property
    def station_color(self) -> tuple[int, int, int]:
        if not self.active or self.station_idx < 0 or self.station_idx >= len(self.stations):
            return (145, 165, 190)
        return tuple(self.stations[self.station_idx]["color"])

    @property
    def track_title(self) -> str:
        if not self.active or self.station_idx < 0 or self.station_idx >= len(self.stations):
            return "Hold [R] to tune FM Radio"
        tracks = self.stations[self.station_idx]["tracks"]
        if not tracks:
            return self.station_name
        return str(tracks[self.track_idx % len(tracks)][1])

    def _play_track(self, station_idx: int, track_idx: int, start_s: float) -> bool:
        import pygame
        if not pygame.mixer.get_init():
            return False
        st = self.stations[station_idx]
        tracks = st.get("tracks", [])
        if not tracks:
            return False
        self._stop_boost_channel()
        eff_vol = self._get_effective_volume(station_idx)
        boost_gain_db = float(st.get("boost_gain_db", 0.0))
        n = len(tracks)
        for attempt in range(n):
            idx = (track_idx + attempt) % n
            path, _title, dur_s = tracks[idx]
            if not path or not os.path.isfile(path) or path in self._bad_paths:
                continue
            safe_start = max(0.0, min(float(start_s if attempt == 0 else 0.0), max(0.0, float(dur_s) - 20.0)))
            if boost_gain_db > 0.0:
                try:
                    if pygame.mixer.music.get_busy():
                        pygame.mixer.music.stop()
                    pcm, sr = self._get_boosted_pcm(path, boost_gain_db)
                    s0 = min(max(0, int(safe_start * sr)), max(0, len(pcm) - max(1, sr)))
                    snd_slice = pygame.sndarray.make_sound(pcm[s0:])
                    if pygame.mixer.get_num_channels() <= self.BOOST_CHANNEL_IDX:
                        pygame.mixer.set_num_channels(max(20, self.BOOST_CHANNEL_IDX + 6))
                    self._boost_channel = pygame.mixer.Channel(self.BOOST_CHANNEL_IDX)
                    snd_slice.set_volume(1.0)
                    self._boost_channel.set_volume(eff_vol)
                    self._boost_channel.play(snd_slice)
                    self._boost_snd_ref = snd_slice
                    self._boost_playing = True
                    self.station_idx = station_idx
                    self.track_idx = idx
                    self.active = True
                    self.last_start_s = safe_start
                    self.last_track_path = path
                    self._advance_guard_t = 0.65
                    return True
                except Exception:
                    self._stop_boost_channel()
            try:
                pygame.mixer.music.load(path)
                pygame.mixer.music.set_volume(eff_vol)
                try:
                    pygame.mixer.music.play(loops=0, start=safe_start)
                except Exception:
                    safe_start = 0.0
                    pygame.mixer.music.play(loops=0)
                self._boost_playing = False
                self.station_idx = station_idx
                self.track_idx = idx
                self.active = True
                self.last_start_s = safe_start
                self.last_track_path = path
                self._advance_guard_t = 0.65
                return True
            except Exception:
                self._bad_paths.add(path)
                continue
        return False

    def select_station(self, station_idx: int) -> bool:
        """
        Tunes to station_idx (0..N-1) at a random track & random timestamp offset,
        or turns radio OFF if station_idx < 0.
        """
        import random as _rnd
        if station_idx < 0 or station_idx >= len(self.stations):
            self.stop()
            return True
        st = self.stations[station_idx]
        tracks = st.get("tracks", [])
        if not tracks:
            self.stop()
            return False
        playable_indices = [
            i for i, (p, _, _) in enumerate(tracks)
            if p and os.path.isfile(p) and p not in self._bad_paths
        ]
        pick_idx = _rnd.choice(playable_indices) if playable_indices else 0
        _p, _t, dur_s = tracks[pick_idx]
        max_seek = max(5.0, float(dur_s) - 30.0)
        rand_offset = _rnd.uniform(0.0, max_seek)
        return self._play_track(station_idx, pick_idx, start_s=rand_offset)

    def advance_next_track_from_start(self) -> bool:
        """Advances to the next track in the active station starting strictly from 0:00."""
        if not self.active or self.station_idx < 0 or self.station_idx >= len(self.stations):
            return False
        tracks = self.stations[self.station_idx].get("tracks", [])
        if not tracks:
            return False
        next_idx = (self.track_idx + 1) % len(tracks)
        return self._play_track(self.station_idx, next_idx, start_s=0.0)

    def set_master_volume(self, music_vol: float):
        """Scales active FM radio volume immediately from Settings Music Volume slider."""
        self.base_volume = getattr(self, "base_volume", self.volume)
        self.volume = max(0.0, min(1.0, float(self.base_volume) * max(0.0, min(1.0, float(music_vol)))))
        if self.active:
            import pygame
            eff_vol = self._get_effective_volume(self.station_idx)
            try:
                if self._boost_playing and self._boost_channel is not None:
                    self._boost_channel.set_volume(eff_vol)
                elif pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                    pygame.mixer.music.set_volume(eff_vol)
            except Exception:
                pass

    def stop(self, force_stop_mixer: bool = False):
        """
        Stops active FM Radio playback cleanly (both mixer music & boosted Channel 14).
        When `force_stop_mixer=False` and radio was NOT active, leaves menu music untouched
        so Splash -> Trailer -> Menu stays seamless.
        When `force_stop_mixer=True` (death/crash/returning from flight), ALWAYS halts mixer music!
        """
        import pygame
        was_active = self.active
        self._stop_boost_channel()
        self.active = False
        self.station_idx = -1
        self.last_start_s = 0.0
        self.last_track_path = ""
        if not was_active and not force_stop_mixer:
            return
        try:
            if pygame.mixer.get_init():
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()
                if hasattr(pygame.mixer.music, "unload"):
                    pygame.mixer.music.unload()
        except Exception:
            pass

    def update(self, dt: float, paused: bool = False):
        """Monitors natural track completion and advances to the next track from 0:00."""
        if not self.active or paused:
            return
        if self._advance_guard_t > 0.0:
            self._advance_guard_t = max(0.0, self._advance_guard_t - dt)
            return
        import pygame
        try:
            if self._boost_playing:
                if self._boost_channel is None or not self._boost_channel.get_busy():
                    self.advance_next_track_from_start()
            elif pygame.mixer.get_init() and not pygame.mixer.music.get_busy():
                self.advance_next_track_from_start()
        except Exception:
            pass


class StoryVoiceManager:
    """
    Loads & plays Story Mode voice lines from STORY_VOICES_DIR on an EXCLUSIVE dedicated
    pygame.mixer channel (Channel 15), completely isolated from SoundManager's channels (0..13)
    and pygame.mixer.music so SFX loop cleanup or background music NEVER interrupts dialogue.
    Uses user-provided MP3s (`player_voice.mp3`, `Medal.mp3`, `rec.mp3`) with clean in-memory
    situational DSP (cockpit presence, ceremonial space, briefing clarity) & loudness normalization.
    """

    VOICE_FILE_CANDIDATES = {
        "cs2_copilot": ("cs2_copilot.wav", "cs2_copilot.mp3"),
        "cs2_player": ("player_voice.mp3", "cs2_player.wav"),
        "cs3_medal": ("Medal.mp3", "cs3_medal.wav"),
        "cs4_briefing": ("rec.mp3", "cs4_briefing.wav"),
        "cs5_sacrifice": ("tad7ya.mp3", "cs5_sacrifice.wav", "cs5_sacrifice.mp3"),
    }
    VOICE_KEYS = tuple(VOICE_FILE_CANDIDATES.keys())
    VOICE_CHANNEL_IDX = 15
    HIJACK_CHANNEL_IDX = 16
    HIJACK_CANDIDATES = ("hijacked_sfx.mp3", "hijacked_sfx.wav", "hijacked_sfx.m4a")

    @staticmethod
    def _decode_audio_mf_pcm(path: str, max_seconds: float = 180.0, normalize_if_quiet: bool = True):
        """
        Pure-Python Windows Media Foundation audio decoder fallback (handles MP4/M4A containers
        renamed to .mp3 such as hijacked_sfx.mp3) -> 44.1kHz 16-bit stereo Pygame Sound.
        """
        import pygame
        if os.name != "nt" or not path or not os.path.isfile(path) or not pygame.mixer.get_init():
            return None
        mf_started = False
        mfplat = None
        try:
            import ctypes
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

                @classmethod
                def from_str(cls, s: str):
                    s = s.strip("{}").replace("-", "")
                    return cls(
                        int(s[0:8], 16),
                        int(s[8:12], 16),
                        int(s[12:16], 16),
                        (ctypes.c_ubyte * 8)(*[int(s[16 + 2 * i : 18 + 2 * i], 16) for i in range(8)]),
                    )

            mfplat = ctypes.WinDLL("mfplat")
            mfreadwrite = ctypes.WinDLL("mfreadwrite")
            hr_init = mfplat.MFStartup(0x00020070, 0)
            mf_started = (hr_init == 0)

            areader = ctypes.c_void_p()
            hr = mfreadwrite.MFCreateSourceReaderFromURL(ctypes.c_wchar_p(path), None, ctypes.byref(areader))
            if hr != 0 or not areader:
                return None

            vt_r = ctypes.cast(ctypes.cast(areader, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            SetMT = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p)(vt_r[7])
            ReadS = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_void_p),
            )(vt_r[9])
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
                max_bytes = int(44100 * 4 * max(10.0, float(max_seconds)))
                while total_bytes < max_bytes:
                    sidx = wintypes.DWORD(); flags = wintypes.DWORD(); ts = ctypes.c_longlong(); sample = ctypes.c_void_p()
                    hr_s = ReadS(areader, 0xFFFFFFFD, 0, ctypes.byref(sidx), ctypes.byref(flags), ctypes.byref(ts), ctypes.byref(sample))
                    if hr_s != 0 or (flags.value & 2):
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
            if not chunks:
                return None
            raw_pcm = b"".join(chunks)
            raw_pcm = raw_pcm[: (len(raw_pcm) // 4) * 4]
            if not raw_pcm:
                return None
            if normalize_if_quiet:
                arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
                rms = float(np.sqrt(np.mean(arr * arr))) + 1e-8
                if rms < 0.14:
                    gain = min(6.5, 0.19 / rms)
                    arr *= gain
                    lim = 0.78
                    over = np.abs(arr) > lim
                    if np.any(over):
                        ao = arr[over]
                        arr[over] = np.sign(ao) * (lim + (1.0 - lim) * np.tanh((np.abs(ao) - lim) / (1.0 - lim)))
                    pk = float(np.max(np.abs(arr))) + 1e-6
                    if pk > 0.85:
                        arr *= (0.85 / pk)
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                    raw_pcm = np.round(np.clip(arr, -0.96, 0.96) * 32767.0).astype(np.int16).tobytes()
            return pygame.mixer.Sound(buffer=raw_pcm)
        except Exception:
            return None
        finally:
            if mf_started and mfplat is not None:
                try:
                    mfplat.MFShutdown()
                except Exception:
                    pass

    @classmethod
    def _load_sound_any_format(cls, path: str, normalize_if_quiet: bool = False):
        import pygame
        try:
            snd = pygame.mixer.Sound(path)
            if normalize_if_quiet:
                arr = pygame.sndarray.array(snd).astype(np.float32) * (1.0 / 32768.0)
                rms = float(np.sqrt(np.mean(arr * arr))) + 1e-8
                if rms < 0.14:
                    gain = min(6.5, 0.19 / rms)
                    arr *= gain
                    lim = 0.78
                    over = np.abs(arr) > lim
                    if np.any(over):
                        ao = arr[over]
                        arr[over] = np.sign(ao) * (lim + (1.0 - lim) * np.tanh((np.abs(ao) - lim) / (1.0 - lim)))
                    pk = float(np.max(np.abs(arr))) + 1e-6
                    if pk > 0.85:
                        arr *= (0.85 / pk)
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                    return pygame.sndarray.make_sound(np.round(np.clip(arr, -0.96, 0.96) * 32767.0).astype(np.int16))
            return snd
        except Exception:
            return cls._decode_audio_mf_pcm(path, max_seconds=180.0, normalize_if_quiet=normalize_if_quiet)

    @staticmethod
    def _apply_situational_dsp(raw_snd, key: str):
        """
        Applies clean, natural situational EQ/space + smooth compression & peak normalization
        in memory (leaving original MP3/WAV files untouched on disk). Falls back safely to raw_snd.
        For `cs5_sacrifice` (`tad7ya.mp3`), shapes the voice as a tactical final-call cockpit radio
        transmission layered over subtle falling-jet atmosphere (dive wind, low airframe/engine rumble,
        and quiet master-caution beeps kept well below vocal level).
        """
        import pygame
        if key not in ("cs2_player", "cs3_medal", "cs4_briefing", "cs5_sacrifice"):
            return raw_snd
        try:
            from scipy.signal import butter, filtfilt
            arr = pygame.sndarray.array(raw_snd)
            is_stereo = (arr.ndim == 2)
            sig = (arr.astype(np.float32).mean(axis=1) if is_stereo else arr.astype(np.float32)) / 32768.0
            if len(sig) < 256:
                return raw_snd
            sr_info = pygame.mixer.get_init()
            sr = int(sr_info[0]) if sr_info else 44100
            nyq = 0.5 * sr
            sig = sig - float(np.mean(sig))

            if key == "cs5_sacrifice":
                # Final call from inside a falling fighter jet:
                # 1) Tactical helmet-mic / VHF cockpit intercom vocal shaping
                b_bp, a_bp = butter(2, [310.0 / nyq, min(0.92, 3500.0 / nyq)], btype="band")
                voice = filtfilt(b_bp, a_bp, sig).astype(np.float32)
                b_pr, a_pr = butter(2, [1350.0 / nyq, min(0.90, 2900.0 / nyq)], btype="band")
                voice = voice + 0.34 * filtfilt(b_pr, a_pr, voice).astype(np.float32)
                # Subtle warm intercom mic saturation
                voice = np.tanh(voice * 1.42).astype(np.float32) / 1.42
                # Compress & normalize voice FIRST so speech stays strictly front-and-center
                win = max(1, int(0.016 * sr))
                env = np.sqrt(np.convolve(voice * voice, np.ones(win, dtype=np.float32) / float(win), mode="same") + 1e-8)
                th = 0.070
                gain_env = np.ones_like(env)
                above = env > th
                gain_env[above] = (th + (env[above] - th) / 3.2) / (env[above] + 1e-8)
                voice = voice * gain_env
                v_rms = float(np.sqrt(np.mean(voice * voice))) + 1e-6
                voice = voice * min(6.0, max(0.70, 0.27 / v_rms))

                # 2) Subtle falling-airplane cockpit atmosphere (kept 13-19 dB below voice RMS)
                n = len(voice)
                dur_s = max(0.5, float(n) / float(sr))
                t = np.arange(n, dtype=np.float32) / float(sr)
                u = np.linspace(0.0, 1.0, n, dtype=np.float32)
                rng = np.random.default_rng(7500)
                w_raw = rng.standard_normal(n).astype(np.float32)

                # Rushing dive wind (180-1250 Hz), gradually intensifying during the dive
                b_wd, a_wd = butter(2, [180.0 / nyq, min(0.90, 1250.0 / nyq)], btype="band")
                wind = filtfilt(b_wd, a_wd, w_raw).astype(np.float32)
                wind = wind / (float(np.sqrt(np.mean(wind * wind))) + 1e-6)
                wind_mod = (1.0 + 0.14 * np.sin(2.0 * np.pi * 0.65 * t) + 0.08 * np.sin(2.0 * np.pi * 1.7 * t)).astype(np.float32)
                wind = wind * wind_mod * (0.036 + 0.042 * (u ** 1.3))

                # Low fuselage dive rumble (55-165 Hz) + faint drooping faltering turbine whine
                b_rm, a_rm = butter(2, [55.0 / nyq, min(0.88, 165.0 / nyq)], btype="band")
                rumble = filtfilt(b_rm, a_rm, rng.standard_normal(n).astype(np.float32)).astype(np.float32)
                rumble = rumble / (float(np.sqrt(np.mean(rumble * rumble))) + 1e-6)
                rumble = rumble * (0.030 + 0.024 * u)
                f0, f1 = 410.0, 235.0
                ph_eng = (2.0 * np.pi * (f0 * t - 0.5 * ((f0 - f1) / dur_s) * (t * t))).astype(np.float32)
                turbine = np.sin(ph_eng).astype(np.float32) * (0.014 * (1.0 - 0.35 * u))

                # Quiet distant cockpit master-caution dual-beep (~2.25s period, well below speech)
                caution = np.zeros(n, dtype=np.float32)
                beep_len = max(1, int(0.068 * sr))
                beep_gap = max(1, int(0.130 * sr))
                b_t = np.arange(beep_len, dtype=np.float32) / float(sr)
                b_win = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, beep_len, dtype=np.float32))) ** 0.6
                b_tone = (np.sin(2.0 * np.pi * 880.0 * b_t) * b_win * 0.026).astype(np.float32)
                bt_s = 0.65
                while bt_s + 0.25 < dur_s - 0.25:
                    i0 = int(bt_s * sr)
                    if i0 + beep_len <= n:
                        caution[i0 : i0 + beep_len] += b_tone
                    i1 = i0 + beep_gap
                    if i1 + beep_len <= n:
                        caution[i1 : i1 + beep_len] += b_tone * 0.85
                    bt_s += 2.25

                # Ultra-light VHF radio static grit + crisp PTT open/close squelch clicks
                b_st, a_st = butter(2, [450.0 / nyq, min(0.90, 3200.0 / nyq)], btype="band")
                radio_grit = filtfilt(b_st, a_st, rng.standard_normal(n).astype(np.float32)).astype(np.float32)
                radio_grit = radio_grit / (float(np.sqrt(np.mean(radio_grit * radio_grit))) + 1e-6)
                radio_grit = radio_grit * 0.0085
                ptt = np.zeros(n, dtype=np.float32)
                c_on = min(n, max(1, int(0.030 * sr)))
                ptt[:c_on] += (rng.standard_normal(c_on).astype(np.float32) * np.linspace(0.09, 0.0, c_on, dtype=np.float32))
                c_off = min(n, max(1, int(0.060 * sr)))
                ptt[n - c_off :] += (
                    rng.standard_normal(c_off).astype(np.float32)
                    * np.linspace(0.0, 0.085, c_off, dtype=np.float32)
                    * np.linspace(1.0, 0.0, c_off, dtype=np.float32)
                )

                sig = voice + wind + rumble + turbine + caution + radio_grit + ptt
                # Smooth boundary fades so start/end never click harshly
                fi_n = min(n // 4, max(1, int(0.015 * sr)))
                fo_n = min(n // 4, max(1, int(0.035 * sr)))
                sig[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)
                sig[n - fo_n :] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)
                sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                lim = 0.78
                over = np.abs(sig) > lim
                if np.any(over):
                    so = sig[over]
                    sig[over] = np.sign(so) * (lim + (1.0 - lim) * np.tanh((np.abs(so) - lim) / (1.0 - lim)))
                pk = float(np.max(np.abs(sig))) + 1e-6
                sig = np.clip(sig * ((10.0 ** (-1.3 / 20.0)) / pk), -0.98, 0.98)
                pcm = np.round(sig * 32767.0).astype(np.int16)
                if is_stereo:
                    pcm = np.column_stack((pcm, pcm))
                return pygame.sndarray.make_sound(pcm)

            if key == "cs2_player":
                # Situational cockpit/intercom presence: crisp vocal cut-through without robotic distortion!
                b_bp, a_bp = butter(2, [95.0 / nyq, min(0.92, 5200.0 / nyq)], btype="band")
                sig = filtfilt(b_bp, a_bp, sig).astype(np.float32)
                b_pr, a_pr = butter(2, [1400.0 / nyq, min(0.90, 3400.0 / nyq)], btype="band")
                sig = sig + 0.30 * filtfilt(b_pr, a_pr, sig).astype(np.float32)
                target_rms, target_pk_db = 0.24, -1.4
            elif key == "cs3_medal":
                # Situational ceremonial space/podium presence: warm natural voice + subtle hall early reflections!
                b_hp, a_hp = butter(2, 80.0 / nyq, btype="high")
                sig = filtfilt(b_hp, a_hp, sig).astype(np.float32)
                b_lo, a_lo = butter(2, [120.0 / nyq, 280.0 / nyq], btype="band")
                sig = sig + 0.18 * filtfilt(b_lo, a_lo, sig).astype(np.float32)
                wet = np.zeros(len(sig) + int(0.14 * sr), dtype=np.float32)
                wet[: len(sig)] = sig
                for d_ms, amp in ((26.0, 0.095), (58.0, 0.058), (102.0, 0.032)):
                    dn = int(d_ms * 0.001 * sr)
                    wet[dn : dn + len(sig)] += sig * amp
                sig = wet
                target_rms, target_pk_db = 0.23, -1.5
            else:  # cs4_briefing (rec.mp3): crisp classified room vocal clarity over ducked Raafat Al-Haggan!
                b_hp, a_hp = butter(2, 85.0 / nyq, btype="high")
                sig = filtfilt(b_hp, a_hp, sig).astype(np.float32)
                b_pr, a_pr = butter(2, [1300.0 / nyq, min(0.90, 3800.0 / nyq)], btype="band")
                sig = sig + 0.25 * filtfilt(b_pr, a_pr, sig).astype(np.float32)
                target_rms, target_pk_db = 0.25, -1.3

            # Smooth envelope compression so quiet syllables stay intelligible over SFX/music
            win = max(1, int(0.016 * sr))
            env = np.sqrt(np.convolve(sig * sig, np.ones(win, dtype=np.float32) / float(win), mode="same") + 1e-8)
            th = 0.075
            gain_env = np.ones_like(env)
            above = env > th
            gain_env[above] = (th + (env[above] - th) / 3.0) / (env[above] + 1e-8)
            sig = sig * gain_env

            rms_now = float(np.sqrt(np.mean(sig * sig))) + 1e-6
            sig = sig * min(5.5, max(0.75, target_rms / rms_now))
            lim = 0.74
            over = np.abs(sig) > lim
            if np.any(over):
                so = sig[over]
                sig[over] = np.sign(so) * (lim + (1.0 - lim) * np.tanh((np.abs(so) - lim) / (1.0 - lim)))
            pk = float(np.max(np.abs(sig))) + 1e-6
            sig = np.clip(sig * ((10.0 ** (target_pk_db / 20.0)) / pk), -0.98, 0.98)

            pcm = np.round(sig * 32767.0).astype(np.int16)
            if is_stereo:
                pcm = np.column_stack((pcm, pcm))
            return pygame.sndarray.make_sound(pcm)
        except Exception:
            return raw_snd

    def __init__(self, voices_dir: str):
        import pygame
        self.voices_dir = voices_dir
        self.sounds: dict[str, object] = {}
        self.paths: dict[str, str] = {}
        self.durations: dict[str, float] = {}
        self._voice_channel = None
        self._hijack_channel = None
        self._hijack_sound = None
        self.hijack_path: str = ""
        self._hijack_base_vol: float = 0.82
        self._hijack_active: bool = False
        self.master_vol = 1.0
        self.last_played_key: str = ""
        if not pygame.mixer.get_init():
            try:
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
            except Exception:
                return
        try:
            need_ch = max(self.VOICE_CHANNEL_IDX, self.HIJACK_CHANNEL_IDX) + 4
            if pygame.mixer.get_num_channels() < need_ch:
                pygame.mixer.set_num_channels(need_ch)
            self._voice_channel = pygame.mixer.Channel(self.VOICE_CHANNEL_IDX)
            self._hijack_channel = pygame.mixer.Channel(self.HIJACK_CHANNEL_IDX)
        except Exception:
            self._voice_channel = None
            self._hijack_channel = None

        base_dir = os.path.dirname(os.path.abspath(__file__))
        fallback_dir = os.path.join(base_dir, "assets", "sfx", "story_voices")
        sfx_root_dir = os.path.join(base_dir, "assets", "sfx")
        search_dirs = []
        for d in (voices_dir, fallback_dir, sfx_root_dir):
            ad = os.path.abspath(d)
            if not any(os.path.abspath(x) == ad for x in search_dirs):
                search_dirs.append(d)
        for key, cand_names in self.VOICE_FILE_CANDIDATES.items():
            loaded = False
            for fname in cand_names:
                for sdir in search_dirs:
                    p = os.path.join(sdir, fname)
                    if os.path.isfile(p):
                        try:
                            raw_snd = self._load_sound_any_format(p, normalize_if_quiet=False)
                            if raw_snd is None:
                                continue
                            proc_snd = self._apply_situational_dsp(raw_snd, key)
                            self.sounds[key] = proc_snd
                            self.paths[key] = p
                            self.durations[key] = float(proc_snd.get_length())
                            loaded = True
                        except Exception:
                            pass
                        if loaded:
                            break
                if loaded:
                    break

        # Pre-load Act 1 post-opening hijack ambience (`hijacked_sfx.mp3`) safely (supports MP4/M4A & MP3/WAV!)
        for fname in self.HIJACK_CANDIDATES:
            for sdir in search_dirs:
                p = os.path.join(sdir, fname)
                if os.path.isfile(p):
                    snd_h = self._load_sound_any_format(p, normalize_if_quiet=True)
                    if snd_h is not None:
                        self._hijack_sound = snd_h
                        self.hijack_path = p
                        break
            if self._hijack_sound is not None:
                break

    def get_duration(self, key: str, default: float = 6.0) -> float:
        return float(self.durations.get(key, default))

    def set_master_volume(self, sfx_vol: float):
        self.master_vol = max(0.0, min(1.0, float(sfx_vol)))
        if self._voice_channel is not None:
            try:
                self._voice_channel.set_volume(self.master_vol)
            except Exception:
                pass
        if self._hijack_channel is not None and self._hijack_active:
            try:
                self._hijack_channel.set_volume(max(0.0, min(1.0, self._hijack_base_vol * self.master_vol)))
            except Exception:
                pass

    def play_hijacked_loop(self, volume: float = 0.82) -> bool:
        """Plays hijacked_sfx.mp3 on isolated Channel(16) strictly during Act 1 flight before Cutscene 2."""
        import pygame
        if self._hijack_sound is None:
            return False
        try:
            self._hijack_base_vol = max(0.0, min(1.0, float(volume)))
            eff_vol = max(0.0, min(1.0, self._hijack_base_vol * self.master_vol))
            if self._hijack_channel is None:
                need_ch = self.HIJACK_CHANNEL_IDX + 4
                if pygame.mixer.get_num_channels() < need_ch:
                    pygame.mixer.set_num_channels(need_ch)
                self._hijack_channel = pygame.mixer.Channel(self.HIJACK_CHANNEL_IDX)
            self._hijack_sound.set_volume(1.0)
            self._hijack_channel.set_volume(eff_vol)
            self._hijack_channel.play(self._hijack_sound, loops=-1)
            self._hijack_active = True
            return True
        except Exception:
            self._hijack_active = False
            return False

    def stop_hijacked_loop(self, fade_ms: int = 0):
        """Stops or smoothly fades out Act 1 hijacked_sfx.mp3 cleanly (Cutscene 2 / pause / crash / menu)."""
        self._hijack_active = False
        if self._hijack_channel is not None:
            try:
                if self._hijack_channel.get_busy():
                    if fade_ms > 0:
                        self._hijack_channel.fadeout(int(fade_ms))
                    else:
                        self._hijack_channel.stop()
            except Exception:
                pass

    def is_hijacked_playing(self) -> bool:
        if self._hijack_channel is None:
            return False
        try:
            return bool(self._hijack_channel.get_busy())
        except Exception:
            return False

    def stop_dialogue(self):
        """Stops only Channel(15) story dialogue voices without abruptly cutting a fading hijack channel."""
        if self._voice_channel is not None:
            try:
                self._voice_channel.stop()
            except Exception:
                pass
        for snd in self.sounds.values():
            try:
                snd.stop()
            except Exception:
                pass

    def play(self, key: str, volume: float = 1.0) -> bool:
        import pygame
        snd = self.sounds.get(key)
        if snd is None:
            return False
        self.stop_dialogue()
        try:
            eff_vol = max(0.0, min(1.0, float(volume) * self.master_vol))
            snd.set_volume(1.0)
            if self._voice_channel is None:
                if pygame.mixer.get_num_channels() <= self.VOICE_CHANNEL_IDX:
                    pygame.mixer.set_num_channels(self.VOICE_CHANNEL_IDX + 5)
                self._voice_channel = pygame.mixer.Channel(self.VOICE_CHANNEL_IDX)
            self._voice_channel.set_volume(eff_vol)
            self._voice_channel.play(snd)
            self.last_played_key = key
            return True
        except Exception:
            return False

    def is_playing(self) -> bool:
        if self._voice_channel is None:
            return False
        try:
            return bool(self._voice_channel.get_busy())
        except Exception:
            return False

    def stop_all(self, fade_hijack_ms: int = 0):
        self.stop_dialogue()
        self.stop_hijacked_loop(fade_ms=fade_hijack_ms)

