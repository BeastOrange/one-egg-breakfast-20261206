#!/usr/bin/env python3
"""Render an appetizing, painterly 1024x1024 single-egg breakfast to entry.png."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

CANVAS_SIZE = 2048
FINAL_SIZE = 1024
OUT_PATH = Path(__file__).resolve().parent / "entry.png"


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise_2d(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    """Smooth bilinearly/bicubically upsampled value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    gh = max(4, h // scale + 2)
    gw = max(4, w // scale + 2)
    grid = (rng.random((gh, gw)) * 255.0).astype(np.uint8)
    img = Image.fromarray(grid, mode="L").resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def fbm_noise(h: int, w: int, scales: tuple[int, ...], weights: tuple[float, ...], seed: int) -> np.ndarray:
    """Multi-octave value noise normalized roughly to [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0
    for idx, (sc, wt) in enumerate(zip(scales, weights)):
        acc += wt * value_noise_2d(h, w, sc, seed + idx * 97)
        total_w += wt
    return np.clip(acc / (total_w + 1e-8), 0.0, 1.0)


def draw_soft_shadow_from_alpha(
    alpha_mask: Image.Image,
    offset: tuple[int, int],
    blur_radius: float,
    color: tuple[int, int, int, int],
) -> Image.Image:
    """Create a tinted, blurred drop shadow layer from a shape's alpha mask."""
    w, h = alpha_mask.size
    shifted = Image.new("L", (w, h), 0)
    shifted.paste(alpha_mask, offset)
    blurred = shifted.filter(ImageFilter.GaussianBlur(blur_radius))
    a_arr = np.asarray(blurred, dtype=np.float32) * (color[3] / 255.0)
    a_img = Image.fromarray(np.clip(a_arr, 0, 255).astype(np.uint8), mode="L")
    shadow = Image.new("RGBA", (w, h), (color[0], color[1], color[2], 0))
    shadow.putalpha(a_img)
    return shadow


def make_table_background(size: int) -> Image.Image:
    """Create a warm rustic oak/walnut wooden table with grain, directional light, and vignette."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = xx / size
    ny = yy / size

    # Warm directional morning light from top-left (0.18, 0.14)
    light_dist = np.sqrt((nx - 0.18) ** 2 + (ny - 0.14) ** 2)
    warm_light = np.clip(1.0 - light_dist * 0.80, 0.0, 1.0) ** 1.3

    # Wood grain: stretched horizontal noise with gentle wavy rings
    coarse = fbm_noise(size, size, (340, 170, 80), (0.55, 0.3, 0.15), seed=11)
    rng = np.random.default_rng(42)
    fiber_small = rng.random((size // 4, size // 24)).astype(np.float32)
    fiber_img = Image.fromarray((fiber_small * 255).astype(np.uint8), mode="L").resize(
        (size, size), Image.Resampling.BICUBIC
    )
    fibers = np.asarray(fiber_img, dtype=np.float32) / 255.0

    wave = np.sin(ny * 40.0 + coarse * 7.2) * 0.5 + 0.5
    grain = 0.50 * fibers + 0.32 * wave + 0.18 * coarse

    # Subtle plank seams (warm horizontal planks)
    plank_y = [int(size * 0.26), int(size * 0.65)]
    seam = np.zeros((size, size), dtype=np.float32)
    for py in plank_y:
        dist = np.abs(yy - (py + (coarse - 0.5) * 3.0))
        seam += np.exp(-(dist ** 2) / 6.0) * 0.52

    # Rich warm walnut/oak palette with stronger golden morning light
    r = 88.0 + grain * 56.0 + warm_light * 58.0 - seam * 42.0
    g = 55.0 + grain * 38.0 + warm_light * 41.0 - seam * 32.0
    b = 33.0 + grain * 22.0 + warm_light * 22.0 - seam * 20.0

    # Smooth subtle surface variation (keeps PNG under 950 KB)
    micro = (value_noise_2d(size, size, 24, seed=99) - 0.5) * 2.8
    r += micro
    g += micro * 0.85
    b += micro * 0.7

    # Richer vignette darkening corners warmly
    cx, cy = nx - 0.48, ny - 0.50
    rad = np.sqrt(cx * cx + cy * cy)
    vignette = 1.0 - smoothstep(0.30, 0.78, rad) * 0.55

    rgb = np.stack([r * vignette, g * vignette, b * vignette], axis=-1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").convert("RGBA")


def draw_ceramic_plate(base: Image.Image) -> tuple[Image.Image, dict]:
    """Paint a large artisanal ceramic plate with drop shadow, rim highlight, and inner shading."""
    size = base.size[0]
    cx, cy = 1024.0, 1090.0
    rx, ry = 846.0, 774.0  # slight overhead perspective
    inner_rx, inner_ry = 678.0, 616.0

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = xx - cx
    dy = yy - cy

    e_outer = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
    e_body = np.sqrt((dx / rx) ** 2 + ((dy - 15.0) / (ry + 9.0)) ** 2)

    plate_dist = np.minimum(e_outer, e_body)
    plate_alpha = 1.0 - smoothstep(0.994, 1.003, plate_dist)

    # Stronger multi-layered warm directional drop shadow on the table
    shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    for off_x, off_y, blur, op in [(68, 88, 66.0, 158), (28, 40, 28.0, 175), (12, 16, 10.0, 130)]:
        s_dist = np.sqrt(((dx - off_x) / (rx * 0.99)) ** 2 + ((dy - off_y) / (ry * 0.99)) ** 2)
        s_mask = np.clip(1.0 - smoothstep(0.96, 1.02, s_dist), 0.0, 1.0)
        s_img = Image.fromarray((s_mask * 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(blur)
        )
        s_arr = np.asarray(s_img, dtype=np.float32) * (op / 255.0)
        layer = Image.new("RGBA", (size, size), (22, 12, 6, 0))
        layer.putalpha(Image.fromarray(np.clip(s_arr, 0, 255).astype(np.uint8), mode="L"))
        shadow_layer = Image.alpha_composite(shadow_layer, layer)
    base = Image.alpha_composite(base, shadow_layer)

    # Stoneware subtle glaze variation & soft ceramic flecks
    glaze_noise = fbm_noise(size, size, (240, 100, 32), (0.5, 0.35, 0.15), seed=77)
    rng = np.random.default_rng(109)
    tiny_specks = (rng.random((size // 10, size // 10)) > 0.985).astype(np.float32)
    specks = np.asarray(
        Image.fromarray((tiny_specks * 255).astype(np.uint8), mode="L").resize(
            (size, size), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    dir_x = dx / (rx + 1e-6)
    dir_y = dy / (ry + 1e-6)
    light_dot = -dir_x * 0.68 - dir_y * 0.73

    e_well = np.sqrt((dx / inner_rx) ** 2 + (dy / inner_ry) ** 2)
    rim_profile = smoothstep(0.95, 1.08, e_well)
    well_slope = np.exp(-((e_well - 1.01) ** 2) / 0.0045)

    r = np.full((size, size), 243.0, dtype=np.float32)
    g = np.full((size, size), 237.0, dtype=np.float32)
    b = np.full((size, size), 226.0, dtype=np.float32)

    r += (glaze_noise - 0.5) * 9.0 - specks * 18.0
    g += (glaze_noise - 0.5) * 8.0 - specks * 20.0
    b += (glaze_noise - 0.5) * 7.0 - specks * 22.0

    well_shade = -light_dot * well_slope * 22.0
    well_ao = (1.0 - smoothstep(0.65, 1.02, e_well)) * 4.0 - smoothstep(0.88, 1.02, e_well) * (1.0 - rim_profile) * 9.0
    rim_shade = light_dot * rim_profile * 14.0
    outer_rim_crest = np.exp(-((e_outer - 0.985) ** 2) / 0.00025) * np.clip(light_dot + 0.35, 0.0, 1.35)
    inner_crest = np.exp(-((e_well - 1.06) ** 2) / 0.0009) * np.clip(light_dot + 0.25, 0.0, 1.25)

    rim_band = smoothstep(0.974, 0.996, e_outer) * (1.0 - smoothstep(0.996, 1.002, e_outer))
    underside = np.clip((1.0 - smoothstep(0.995, 1.003, e_body)) - (1.0 - smoothstep(0.995, 1.003, e_outer)), 0.0, 1.0)

    shade = well_shade + well_ao + rim_shade + outer_rim_crest * 18.0 + inner_crest * 10.0
    r = r + shade - rim_band * 34.0 - underside * 44.0
    g = g + shade * 0.95 - rim_band * 44.0 - underside * 48.0
    b = b + shade * 0.85 - rim_band * 54.0 - underside * 52.0

    rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(plate_alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    plate_img = Image.fromarray(rgba, mode="RGBA")
    out = Image.alpha_composite(base, plate_img)
    return out, {"cx": cx, "cy": cy, "rx": rx, "ry": ry}


def render_toast_slice(
    w: int,
    h: int,
    seed: int,
    butter_center: tuple[float, float] = (0.50, 0.52),
) -> Image.Image:
    """Create a rich, painterly artisanal golden buttered toast slice (sourdough half)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / w
    ny = yy / h

    ux = (nx - 0.5) * 2.15
    uy = (ny - 0.50) * 2.15

    angle = np.arctan2(uy, ux)
    wobble = 0.028 * np.sin(angle * 3.0 + seed) + 0.015 * np.cos(angle * 5.0 - seed * 0.7)

    # Smooth continuous sourdough loaf silhouette (rounded dome top, gently tapered flat bottom)
    dome_y = np.where(uy < 0.0, uy * 1.15, uy * 0.92)
    loaf = np.sqrt((ux / (0.88 - 0.08 * np.clip(uy, 0.0, 1.0))) ** 2 + (dome_y / 0.80) ** 2)
    bottom_flat = (uy - 0.64 + 0.035 * np.sin(ux * 3.0 + seed)) / 0.25
    sdf = np.maximum(loaf, 0.72 + bottom_flat * 0.28) + wobble

    alpha = 1.0 - smoothstep(0.96, 1.01, sdf)

    n1 = fbm_noise(h, w, (48, 22, 10), (0.45, 0.35, 0.2), seed=seed)
    n2 = fbm_noise(h, w, (18, 9, 5), (0.5, 0.35, 0.15), seed=seed + 13)
    pores = smoothstep(0.32, 0.55, n2)
    crumb_var = n1 * 0.55 + pores * 0.45

    crust_zone = smoothstep(0.80, 0.94, sdf)
    char_noise = fbm_noise(h, w, (28, 12), (0.6, 0.4), seed=seed + 31)
    crust_intensity = np.clip(crust_zone + (char_noise - 0.5) * 0.18 * crust_zone, 0.0, 1.0)

    r = 218.0 + crumb_var * 32.0 - (1.0 - pores) * 44.0
    g = 154.0 + crumb_var * 34.0 - (1.0 - pores) * 46.0
    b = 76.0 + crumb_var * 26.0 - (1.0 - pores) * 34.0

    toast_patch = smoothstep(0.45, 0.82, n1)
    r -= toast_patch * 22.0
    g -= toast_patch * 34.0
    b -= toast_patch * 32.0

    crust_r = 122.0 - char_noise * 36.0
    crust_g = 64.0 - char_noise * 26.0
    crust_b = 26.0 - char_noise * 14.0
    r = r * (1.0 - crust_intensity) + crust_r * crust_intensity
    g = g * (1.0 - crust_intensity) + crust_g * crust_intensity
    b = b * (1.0 - crust_intensity) + crust_b * crust_intensity

    # Rich melting golden butter pool + glossy sheen
    bx, by = butter_center
    b_dist = np.sqrt(((nx - bx) / 0.29) ** 2 + ((ny - by) / 0.27) ** 2) + (n1 - 0.5) * 0.22
    butter_mask = (1.0 - smoothstep(0.30, 1.05, b_dist)) * (1.0 - crust_intensity * 0.92)
    r = r * (1.0 - butter_mask * 0.48) + 252.0 * (butter_mask * 0.48)
    g = g * (1.0 - butter_mask * 0.45) + 210.0 * (butter_mask * 0.45)
    b = b * (1.0 - butter_mask * 0.48) + 86.0 * (butter_mask * 0.48)

    butter_spec = butter_mask * smoothstep(0.54, 0.80, crumb_var) * smoothstep(0.62, 0.18, ny)
    r += butter_spec * 56.0
    g += butter_spec * 50.0
    b += butter_spec * 32.0

    light_grad = ((0.5 - nx) * 0.65 + (0.5 - ny) * 0.75) * 26.0
    edge_bevel = np.clip(1.0 - smoothstep(0.88, 1.0, sdf), 0.0, 1.0)
    r = r * (0.86 + 0.14 * edge_bevel) + light_grad
    g = g * (0.86 + 0.14 * edge_bevel) + light_grad * 0.85
    b = b * (0.86 + 0.14 * edge_bevel) + light_grad * 0.65

    rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def place_sprite_with_shadow(
    canvas: Image.Image,
    sprite: Image.Image,
    center: tuple[int, int],
    angle_deg: float,
    shadow_offset: tuple[int, int] = (20, 26),
    shadow_blur: float = 16.0,
    shadow_alpha: int = 120,
) -> Image.Image:
    """Rotate sprite, cast soft directional shadow onto canvas, and composite sprite."""
    rot = sprite.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    px = center[0] - rot.width // 2
    py = center[1] - rot.height // 2
    layer.paste(rot, (px, py), rot)

    alpha = layer.getchannel("A")
    shadow = draw_soft_shadow_from_alpha(alpha, shadow_offset, shadow_blur, (34, 20, 10, shadow_alpha))
    contact = draw_soft_shadow_from_alpha(
        alpha,
        (shadow_offset[0] // 3, shadow_offset[1] // 3),
        max(4.0, shadow_blur * 0.35),
        (26, 14, 6, int(shadow_alpha * 0.75)),
    )
    canvas = Image.alpha_composite(canvas, shadow)
    canvas = Image.alpha_composite(canvas, contact)
    return Image.alpha_composite(canvas, layer)


def render_melting_butter_pat(size: int = 190, seed: int = 404) -> Image.Image:
    """Render a softening golden butter pat with melted skirt and glossy specular sheen."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx / size - 0.5) * 2.2
    ny = (yy / size - 0.5) * 2.2

    n_melt = fbm_noise(size, size, (26, 12), (0.65, 0.35), seed=seed)

    # Rounded squircle pat in center
    pat_dist = ((np.abs(nx) / 0.48) ** 4.0 + (np.abs(ny) / 0.44) ** 4.0) ** 0.25
    pat_mask = 1.0 - smoothstep(0.92, 1.03, pat_dist)

    # Irregular melted translucent butter pool spreading around the pat
    pool_dist = np.sqrt((nx / 0.96) ** 2 + (ny / 0.88) ** 2) + (n_melt - 0.5) * 0.30
    pool_mask = 1.0 - smoothstep(0.62, 1.02, pool_dist)

    # Pat top bevel + directional top-left lighting
    bevel = 1.0 - smoothstep(0.66, 0.98, pat_dist)
    lit = (-nx * 0.55 - ny * 0.65) * 24.0

    # Melted pool color (rich golden amber sheen)
    pool_r = np.full((size, size), 250.0, dtype=np.float32)
    pool_g = np.full((size, size), 192.0, dtype=np.float32)
    pool_b = np.full((size, size), 32.0, dtype=np.float32)

    # Solid softening butter pat (creamy golden yellow)
    pat_r = 255.0 + lit * 0.35 - (1.0 - bevel) * 14.0
    pat_g = 228.0 + lit * 0.55 - (1.0 - bevel) * 24.0
    pat_b = 106.0 + lit * 0.40 - (1.0 - bevel) * 28.0

    r = pool_r * (1.0 - pat_mask) + pat_r * pat_mask
    g = pool_g * (1.0 - pat_mask) + pat_g * pat_mask
    b = pool_b * (1.0 - pat_mask) + pat_b * pat_mask

    # Crisp glossy wet sheen across top-left corner of pat & melted puddle rim
    spec1 = np.exp(-(((nx + 0.16) / 0.20) ** 2 + ((ny + 0.16) / 0.11) ** 2)) * pat_mask
    spec2 = np.exp(-(((nx + 0.34) / 0.24) ** 2 + ((ny + 0.30) / 0.14) ** 2)) * pool_mask * (1.0 - pat_mask)
    spec = np.clip(spec1 * 0.84 + spec2 * 0.72, 0.0, 0.92)
    r = r * (1.0 - spec) + 255.0 * spec
    g = g * (1.0 - spec) + 252.0 * spec
    b = b * (1.0 - spec) + 235.0 * spec

    alpha = np.clip(np.maximum(pat_mask * 0.97, pool_mask * 0.74), 0.0, 1.0)
    rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def draw_hero_fried_egg(base: Image.Image) -> Image.Image:
    """Paint the single legendary fried egg: organic white, crispy lacy edges, and glossy domed yolk."""
    size = base.size[0]
    box_w, box_h = 1140, 1060
    ox, oy = 370, 625  # centered around ~(940, 1155)

    yy, xx = np.mgrid[0:box_h, 0:box_w].astype(np.float32)
    wcx, wcy = 565.0, 535.0
    dx = xx - wcx
    dy = yy - wcy
    ang = np.arctan2(dy, dx)
    dist = np.sqrt((dx / 412.0) ** 2 + (dy / 365.0) ** 2)

    edge_noise = fbm_noise(box_h, box_w, (88, 40, 16), (0.5, 0.35, 0.15), seed=303)
    lobe_mod = (
        1.0
        + 0.11 * np.sin(ang * 2.0 + 0.55)
        + 0.08 * np.cos(ang * 3.0 - 1.1)
        + 0.055 * np.sin(ang * 5.0 + 2.2)
        + 0.032 * np.cos(ang * 7.0 - 0.3)
        + 0.02 * np.sin(ang * 11.0 + 1.4)
        + (edge_noise - 0.5) * 0.13
    )
    r_norm = dist / lobe_mod

    bubble_noise = fbm_noise(box_h, box_w, (22, 10, 5), (0.45, 0.35, 0.2), seed=515)
    lacy_fringe = smoothstep(0.84, 0.99, r_norm)
    lacy_cutout = np.where((r_norm > 0.91) & (bubble_noise < 0.35), 1.0, 0.0)
    white_alpha = (1.0 - smoothstep(0.965, 1.005, r_norm)) * (1.0 - lacy_cutout * 0.85)
    white_mask_img = Image.fromarray(np.clip(white_alpha * 255, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(1.2)
    )
    white_alpha = np.asarray(white_mask_img, dtype=np.float32) / 255.0

    # Yolk center (slightly off-center inside the white)
    ycx, ycy = 580.0, 495.0
    ydx = xx - ycx
    ydy = yy - ycy
    y_rad_x, y_rad_y = 172.0, 160.0
    y_dist = np.sqrt((ydx / y_rad_x) ** 2 + (ydy / y_rad_y) ** 2)

    cushion_dist = np.sqrt((ydx / 302.0) ** 2 + (ydy / 274.0) ** 2) + (edge_noise - 0.5) * 0.11
    cushion = 1.0 - smoothstep(0.56, 1.04, cushion_dist)

    height_w = (
        cushion * 0.74
        + (1.0 - smoothstep(0.74, 0.98, r_norm)) * 0.26
        + (bubble_noise - 0.5) * 0.08 * lacy_fringe
    )
    gy, gx = np.gradient(height_w)
    white_lit = np.clip((-gx * 0.7 - gy * 0.7) * 9.5, -0.36, 0.46)

    wr = 248.0 + cushion * 6.0 + white_lit * 18.0
    wg = 245.0 + cushion * 5.0 + white_lit * 16.0
    wb = 236.0 + cushion * 2.0 + white_lit * 12.0

    thin_trans = smoothstep(0.70, 0.94, r_norm) * (1.0 - lacy_fringe * 0.7)
    white_alpha = white_alpha * (1.0 - thin_trans * 0.13)

    # Crispy golden-brown lacy edge
    crispy_mask = smoothstep(0.87, 0.975, r_norm) * (0.55 + 0.45 * smoothstep(0.40, 0.75, bubble_noise))
    browning_var = 0.65 + 0.35 * np.sin(ang * 3.0 - 0.8)
    crispy = np.clip(crispy_mask * browning_var, 0.0, 1.0)

    cr_r = 198.0 - smoothstep(0.93, 1.0, r_norm) * 58.0
    cr_g = 124.0 - smoothstep(0.93, 1.0, r_norm) * 56.0
    cr_b = 40.0 - smoothstep(0.93, 1.0, r_norm) * 24.0

    wr = wr * (1.0 - crispy) + cr_r * crispy
    wg = wg * (1.0 - crispy) + cr_g * crispy
    wb = wb * (1.0 - crispy) + cr_b * crispy

    albumen_sheen = cushion * smoothstep(0.5, 0.9, -ydx / 260.0 - ydy / 260.0) * (1.0 - smoothstep(0.95, 1.25, y_dist))
    wr += albumen_sheen * 14.0
    wg += albumen_sheen * 14.0
    wb += albumen_sheen * 12.0

    # Soft cast shadow from domed yolk onto egg white
    y_shadow_dist = np.sqrt(((ydx - 15.0) / (y_rad_x * 1.05)) ** 2 + ((ydy - 19.0) / (y_rad_y * 1.05)) ** 2)
    y_shadow = (1.0 - smoothstep(0.84, 1.15, y_shadow_dist)) * 0.28
    wr *= 1.0 - y_shadow
    wg *= 1.0 - y_shadow * 1.08
    wb *= 1.0 - y_shadow * 1.15

    white_rgba = np.stack(
        [
            np.clip(wr, 0, 255),
            np.clip(wg, 0, 255),
            np.clip(wb, 0, 255),
            np.clip(white_alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    white_crop = Image.fromarray(white_rgba, mode="RGBA")
    white_full = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    white_full.paste(white_crop, (ox, oy))

    w_alpha_img = white_full.getchannel("A")
    egg_shadow_far = draw_soft_shadow_from_alpha(w_alpha_img, (20, 28), 18.0, (40, 22, 10, 132))
    egg_shadow_near = draw_soft_shadow_from_alpha(w_alpha_img, (7, 11), 6.0, (32, 16, 8, 112))
    base = Image.alpha_composite(base, egg_shadow_far)
    base = Image.alpha_composite(base, egg_shadow_near)
    base = Image.alpha_composite(base, white_full)

    # Glossy domed yolk
    nx_y = ydx / y_rad_x
    ny_y = ydy / y_rad_y
    r2_y = nx_y ** 2 + ny_y ** 2
    nz_y = np.sqrt(np.clip(1.0 - r2_y, 0.0, 1.0))

    lx, ly, lz = -0.52, -0.58, 0.63
    ndotl = np.clip(nx_y * lx + ny_y * ly + nz_y * lz, 0.0, 1.0)

    radial_rim = smoothstep(0.52, 1.0, np.sqrt(np.clip(r2_y, 0.0, 1.0)))
    yr = 248.0 + ndotl * 14.0 - radial_rim * 34.0
    yg = 166.0 + ndotl * 56.0 - radial_rim * 70.0
    yb = 14.0 + ndotl * 42.0 - radial_rim * 10.0

    bounce = np.clip((nx_y * 0.55 + ny_y * 0.65), 0.0, 1.0) * smoothstep(0.58, 0.94, np.sqrt(np.clip(r2_y, 0.0, 1.0)))
    yr += bounce * 36.0
    yg += bounce * 42.0
    yb += bounce * 26.0

    hx, hy, hz = -0.34, -0.38, 0.86
    h_len = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / h_len, hy / h_len, hz / h_len
    ndoth = np.clip(nx_y * hx + ny_y * hy + nz_y * hz, 0.0, 1.0)

    wet_sheen = ndoth ** 18 * 0.34
    win_u = nx_y + 0.34
    win_v = ny_y + 0.36
    ru = win_u * 0.72 - win_v * 0.69
    rv = win_u * 0.69 + win_v * 0.72
    window_spot = np.exp(-((ru / 0.14) ** 2 + (rv / 0.065) ** 2) ** 1.4)
    glint2 = np.exp(-(((nx_y + 0.16) / 0.045) ** 2 + ((ny_y + 0.48) / 0.032) ** 2))

    spec = np.clip(wet_sheen + window_spot * 0.92 + glint2 * 0.55, 0.0, 1.0)
    yr = yr * (1.0 - spec) + 255.0 * spec
    yg = yg * (1.0 - spec) + 252.0 * spec
    yb = yb * (1.0 - spec) + 242.0 * spec

    yolk_alpha = (1.0 - smoothstep(0.975, 1.005, np.sqrt(np.clip(r2_y, 0.0, 4.0)))) * np.where(r2_y < 1.04, 1.0, 0.0)
    yolk_rgba = np.stack(
        [
            np.clip(yr, 0, 255),
            np.clip(yg, 0, 255),
            np.clip(yb, 0, 255),
            np.clip(yolk_alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    yolk_crop = Image.fromarray(yolk_rgba, mode="RGBA")
    yolk_full = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    yolk_full.paste(yolk_crop, (ox, oy))
    return Image.alpha_composite(base, yolk_full)


def render_avocado_slice(w: int = 340, h: int = 190, seed: int = 91) -> Image.Image:
    """Render a curved crescent avocado slice with dark peel rim and creamy green flesh."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2.0
    ny = (yy / h - 0.5) * 2.0

    # Crescent shape: outer convex arch + concave pit-hollow chord on top
    slice_outer = np.sqrt((nx / 0.90) ** 2 + ((ny - 0.05) / 0.78) ** 2)
    upper_edge = (-0.24 + 0.52 * (nx ** 2) - ny) * 1.45
    sdf = np.maximum(slice_outer - 1.0, upper_edge)

    n_tex = fbm_noise(h, w, (24, 10), (0.6, 0.4), seed=seed)
    sdf += (n_tex - 0.5) * 0.025
    alpha = 1.0 - smoothstep(-0.04, 0.02, sdf)

    peel_dist = 1.0 - slice_outer
    peel_band = 1.0 - smoothstep(0.025, 0.085, peel_dist)
    green_grad = 1.0 - smoothstep(0.06, 0.52, peel_dist)

    # Creamy butter-chartreuse near pit curve -> rich emerald green near outer skin
    r = 228.0 - green_grad * 102.0
    g = 228.0 - green_grad * 50.0
    b = 114.0 - green_grad * 64.0

    skin_mask = peel_band * smoothstep(-0.18, 0.16, ny)
    r = r * (1.0 - skin_mask) + (32.0 + n_tex * 16.0) * skin_mask
    g = g * (1.0 - skin_mask) + (54.0 + n_tex * 18.0) * skin_mask
    b = b * (1.0 - skin_mask) + (24.0 + n_tex * 10.0) * skin_mask

    lit = (-nx * 0.45 - ny * 0.65) * 18.0
    sheen = np.exp(-((nx + 0.22) ** 2 / 0.14 + (ny - 0.08) ** 2 / 0.08)) * 20.0
    r += lit + sheen
    g += lit + sheen * 0.95
    b += lit * 0.7 + sheen * 0.7

    rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def render_cherry_tomato_half(size: int = 190, seed: int = 201, cut_up: bool = True) -> Image.Image:
    """Render a glossy cherry tomato half (either juicy cut face up or shiny domed skin)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx / size - 0.5) * 2.15
    ny = (yy / size - 0.5) * 2.15

    if cut_up:
        r2 = (nx / 0.88) ** 2 + (ny / 0.82) ** 2
        rad = np.sqrt(r2)
        alpha = 1.0 - smoothstep(0.96, 1.01, rad)

        wall = smoothstep(0.72, 0.94, rad)
        loc1 = np.sqrt(((nx + 0.30) / 0.34) ** 2 + (ny / 0.46) ** 2)
        loc2 = np.sqrt(((nx - 0.30) / 0.34) ** 2 + (ny / 0.46) ** 2)
        locule = np.maximum(1.0 - smoothstep(0.68, 0.98, loc1), 1.0 - smoothstep(0.68, 0.98, loc2))

        r = 212.0 - wall * 34.0 - locule * 46.0
        g = 56.0 - wall * 30.0 - locule * 24.0
        b = 46.0 - wall * 24.0 - locule * 18.0

        septum = np.exp(-((nx / 0.14) ** 2 + (ny / 0.55) ** 2))
        r += septum * 32.0
        g += septum * 54.0
        b += septum * 44.0

        rng = random.Random(seed)
        seed_layer = np.zeros((size, size), dtype=np.float32)
        for sx_off in (-0.30, 0.30):
            for k in range(5):
                ang = k * (2 * math.pi / 5) + rng.uniform(-0.25, 0.25)
                sr = rng.uniform(0.14, 0.24)
                px = sx_off + math.cos(ang) * sr * 0.85
                py = math.sin(ang) * sr * 1.15
                s_dist = np.sqrt(((nx - px) / 0.065) ** 2 + ((ny - py) / 0.042) ** 2)
                seed_layer = np.maximum(seed_layer, 1.0 - smoothstep(0.65, 1.0, s_dist))

        r = r * (1.0 - seed_layer) + 244.0 * seed_layer
        g = g * (1.0 - seed_layer) + 216.0 * seed_layer
        b = b * (1.0 - seed_layer) + 128.0 * seed_layer

        gloss1 = np.exp(-(((nx + 0.28) / 0.12) ** 2 + ((ny + 0.30) / 0.07) ** 2))
        gloss2 = np.exp(-(((nx - 0.18) / 0.08) ** 2 + ((ny + 0.24) / 0.05) ** 2))
        gloss3 = np.exp(-(((nx + 0.48) / 0.06) ** 2 + ((ny - 0.05) / 0.14) ** 2))
        spec = np.clip(gloss1 * 0.78 + gloss2 * 0.65 + gloss3 * 0.55, 0.0, 0.92)
        r = r * (1.0 - spec) + 255.0 * spec
        g = g * (1.0 - spec) + 244.0 * spec
        b = b * (1.0 - spec) + 240.0 * spec
    else:
        r2 = (nx / 0.88) ** 2 + (ny / 0.82) ** 2
        rad = np.sqrt(r2)
        alpha = 1.0 - smoothstep(0.96, 1.01, rad)
        nz = np.sqrt(np.clip(1.0 - np.clip(r2, 0.0, 1.0), 0.0, 1.0))
        ndotl = np.clip(nx * (-0.52) + ny * (-0.58) + nz * 0.63, 0.0, 1.0)
        r = 148.0 + ndotl * 88.0
        g = 18.0 + ndotl * 28.0
        b = 14.0 + ndotl * 20.0
        ndoth = np.clip(nx * (-0.34) + ny * (-0.38) + nz * 0.86, 0.0, 1.0)
        spec = np.clip(ndoth ** 42 * 0.95 + ndoth ** 10 * 0.18, 0.0, 1.0)
        r = r * (1.0 - spec) + 255.0 * spec
        g = g * (1.0 - spec) + 248.0 * spec
        b = b * (1.0 - spec) + 244.0 * spec

    rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def render_parsley_leaf(size: int = 130, seed: int = 7) -> Image.Image:
    """Render a fresh serrated flat-leaf parsley leaflet with subtle midrib and shading."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx / size - 0.5) * 2.2
    ny = (yy / size - 0.55) * 2.2

    ang = np.arctan2(ny, nx)
    rad = np.sqrt(nx ** 2 + ny ** 2)

    lobe = (
        0.58
        + 0.16 * np.cos(ang * 3.0 + 1.5)
        + 0.09 * np.sin(ang * 7.0 + seed)
        + 0.04 * np.cos(ang * 13.0)
    )
    stem = (ny > 0.2) & (np.abs(nx) < 0.06) & (ny < 0.92)
    sdf = rad / lobe
    leaf_mask = np.maximum(1.0 - smoothstep(0.93, 1.0, sdf), stem.astype(np.float32))

    vein = np.exp(-((nx / 0.045) ** 2)) * (1.0 - smoothstep(-0.3, 0.6, -ny))
    lit = (-nx * 0.35 - ny * 0.45) * 24.0
    r = 46.0 + vein * 34.0 + lit
    g = 118.0 + vein * 38.0 + lit * 1.15
    b = 34.0 + vein * 18.0 + lit * 0.5

    rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(leaf_mask * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def draw_chili_oil_drizzle(base: Image.Image) -> Image.Image:
    """Drizzle rich golden-crimson chili oil pools, ribbons, and droplets around the egg white."""
    size = base.size[0]
    oil_mask = Image.new("L", (size, size), 0)
    spec_mask = Image.new("L", (size, size), 0)
    fleck_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    od = ImageDraw.Draw(oil_mask)
    sd = ImageDraw.Draw(spec_mask)
    fd = ImageDraw.Draw(fleck_layer)

    # Organic variable-width drizzled chili oil ribbons
    curves = [
        [(690, 1085), (655, 1145), (678, 1220), (745, 1270), (825, 1308), (900, 1375), (995, 1435)],
        [(1070, 915), (1145, 955), (1195, 1020), (1232, 1100), (1215, 1185), (1158, 1260)],
        [(775, 945), (745, 995), (768, 1048), (812, 1090)],
        [(945, 1465), (1030, 1495), (1105, 1475)],
    ]
    rng = random.Random(717)
    for pts in curves:
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            for s in range(18):
                t0 = s / 18.0
                t1 = (s + 1) / 18.0
                mx0 = x0 + (x1 - x0) * t0 + math.sin((i + t0) * 2.3) * 10.0
                my0 = y0 + (y1 - y0) * t0 + math.cos((i + t0) * 1.9) * 8.0
                mx1 = x0 + (x1 - x0) * t1 + math.sin((i + t1) * 2.3) * 10.0
                my1 = y0 + (y1 - y0) * t1 + math.cos((i + t1) * 1.9) * 8.0
                rad = 6.5 + 4.5 * math.sin((i + t0) * 3.1)
                od.ellipse([mx0 - rad, my0 - rad, mx0 + rad, my0 + rad], fill=232)
                if s % 2 == 0:
                    sd.ellipse([mx0 - rad * 0.45, my0 - rad * 0.45, mx0 + rad * 0.05, my0 + rad * 0.05], fill=205)
                if rng.random() < 0.16:
                    fd.polygon(
                        [(mx0 + rng.uniform(-3.5, 3.5), my0 + rng.uniform(-3.5, 3.5)) for _ in range(4)],
                        fill=(148, 18, 6, 220),
                    )

    # Glossy scattered chili oil pools & droplets around egg white & lower plate
    droplets = [
        (658, 1045, 13), (636, 1280, 16), (780, 1372, 14), (1015, 1455, 18),
        (1080, 1428, 12), (1152, 1340, 15), (1248, 1030, 13), (1200, 918, 12),
        (848, 908, 11), (1022, 878, 13), (722, 1322, 10), (1122, 1295, 11),
        (930, 1440, 12), (1055, 1515, 14), (748, 1490, 11),
    ]
    for dx, dy, rad in droplets:
        od.ellipse([dx - rad, dy - rad * 0.9, dx + rad, dy + rad * 0.9], fill=238)
        sd.ellipse([dx - rad * 0.52, dy - rad * 0.52, dx + rad * 0.04, dy + rad * 0.02], fill=245)
        if rad >= 12:
            fd.polygon(
                [(dx + rng.uniform(-4, 4), dy + rng.uniform(-4, 4)) for _ in range(4)],
                fill=(152, 20, 6, 225),
            )

    oil_blur = np.asarray(oil_mask.filter(ImageFilter.GaussianBlur(2.8)), dtype=np.float32) / 255.0
    spec_blur = np.asarray(spec_mask.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0

    # Deep golden-amber rim grading into rich chili-crimson center with bright liquid specular glint
    core = smoothstep(0.30, 0.85, oil_blur)
    r = 242.0 - core * 28.0 + spec_blur * 40.0
    g = 128.0 - core * 68.0 + spec_blur * 145.0
    b = 14.0 - core * 8.0 + spec_blur * 210.0
    alpha = np.clip(oil_blur * 0.80 + spec_blur * 0.45, 0.0, 0.92)

    oil_rgba = np.stack(
        [
            np.clip(r, 0, 255),
            np.clip(g, 0, 255),
            np.clip(b, 0, 255),
            np.clip(alpha * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    out = Image.alpha_composite(base, Image.fromarray(oil_rgba, mode="RGBA"))
    return Image.alpha_composite(out, fleck_layer)


def draw_herbs_pepper_salt(base: Image.Image) -> Image.Image:
    """Scatter parsley leaves, chive bits, black pepper, red chili flakes, and flaky sea salt."""
    size = base.size[0]
    rng = random.Random(2026)

    # 1. Fresh flat-leaf parsley leaves
    parsley_spots = [
        ((605, 995), -40.0, 1.15),
        ((665, 1055), 16.0, 0.95),
        ((1275, 845), 42.0, 1.08),
        ((1135, 1445), -20.0, 1.02),
        ((795, 1465), 28.0, 0.88),
    ]
    for idx, (pos, ang, sc) in enumerate(parsley_spots):
        leaf = render_parsley_leaf(int(124 * sc), seed=17 + idx * 19)
        base = place_sprite_with_shadow(base, leaf, pos, ang, shadow_offset=(8, 12), shadow_blur=7.0, shadow_alpha=105)

    # 2. Scattered chive bits (around egg white, avocado, and yolk shoulder)
    chive_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    chive_shadow_src = Image.new("L", (size, size), 0)
    cd = ImageDraw.Draw(chive_layer)
    sd = ImageDraw.Draw(chive_shadow_src)

    chive_centers = [
        (825, 955), (910, 910), (1055, 920), (1145, 985), (1195, 1085),
        (1145, 1205), (1045, 1285), (915, 1290), (805, 1225), (755, 1095),
        (1065, 1135), (875, 1185), (1365, 1045), (1395, 1165), (1335, 1285),
        (1245, 1385), (745, 835), (985, 765), (1215, 825), (815, 1365),
        (1085, 1375), (1225, 1155), (955, 855), (1115, 1015), (845, 1065),
        (1425, 1235), (1295, 1225), (695, 1175), (955, 1365), (1015, 1245),
    ]
    for cx, cy in chive_centers:
        jx = cx + rng.randint(-22, 22)
        jy = cy + rng.randint(-22, 22)
        length = rng.uniform(18.0, 31.0)
        width = rng.uniform(6.0, 9.0)
        ang = rng.uniform(0, math.pi)
        dx = math.cos(ang) * length * 0.5
        dy = math.sin(ang) * length * 0.5
        col = (
            rng.randint(68, 106),
            rng.randint(145, 188),
            rng.randint(36, 62),
            245,
        )
        cd.line([(jx - dx, jy - dy), (jx + dx, jy + dy)], fill=col, width=int(round(width)))
        cd.line(
            [(jx - dx - 1, jy - dy - 1), (jx + dx - 1, jy + dy - 1)],
            fill=(min(255, col[0] + 45), min(255, col[1] + 42), min(255, col[2] + 30), 175),
            width=max(2, int(round(width * 0.35))),
        )
        sd.line([(jx - dx, jy - dy), (jx + dx, jy + dy)], fill=255, width=int(round(width)))

    chive_shadow = draw_soft_shadow_from_alpha(chive_shadow_src, (6, 8), 4.5, (30, 18, 8, 95))
    base = Image.alpha_composite(base, chive_shadow)
    base = Image.alpha_composite(base, chive_layer)

    # 3. Cracked black pepper, vibrant red chili flakes, and flaky sea salt crystals
    spice_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sp = ImageDraw.Draw(spice_layer)

    # Cracked black pepper across egg & avocado
    for _ in range(82):
        if rng.random() < 0.72:
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(22, 365)
            px = 950 + math.cos(ang) * r
            py = 1125 + math.sin(ang) * r * 0.88
        else:
            px = rng.uniform(1240, 1495)
            py = rng.uniform(960, 1410)
        sz = rng.uniform(2.4, 5.4)
        pts = [(px + rng.uniform(-sz, sz), py + rng.uniform(-sz, sz)) for _ in range(4)]
        shade = rng.randint(24, 52)
        sp.polygon(pts, fill=(shade + 8, shade + 2, shade, rng.randint(215, 250)))

    # Red chili flakes & golden pepper seeds concentrated on yolk, egg white, and chili oil
    for i in range(44):
        if i < 16:
            # Right on the glossy domed yolk!
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(16, 132)
            px = 950 + math.cos(ang) * r
            py = 1120 + math.sin(ang) * r * 0.90
        else:
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(145, 365)
            px = 950 + math.cos(ang) * r
            py = 1135 + math.sin(ang) * r * 0.88
        sz = rng.uniform(4.2, 8.8)
        pts = [(px + rng.uniform(-sz, sz), py + rng.uniform(-sz * 0.85, sz * 0.85)) for _ in range(5)]
        chili_col = (rng.randint(172, 224), rng.randint(24, 56), rng.randint(8, 22), rng.randint(220, 252))
        sp.polygon(pts, fill=chili_col)

    # Tiny pale golden chili seeds mixed among the flakes
    for _ in range(14):
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(24, 330)
        px = 950 + math.cos(ang) * r
        py = 1125 + math.sin(ang) * r * 0.88
        sp.ellipse([px - 3.2, py - 2.4, px + 3.2, py + 2.4], fill=(246, 206, 98, 235))

    # Crisp flaky sea salt crystals (concentrated on the yolk + egg white + avocado)
    for i in range(56):
        if i < 22:
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(14, 138)
            px = 950 + math.cos(ang) * r
            py = 1120 + math.sin(ang) * r * 0.90
        elif i < 46:
            ang = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(145, 345)
            px = 950 + math.cos(ang) * r
            py = 1135 + math.sin(ang) * r * 0.88
        else:
            px = rng.uniform(1240, 1485)
            py = rng.uniform(980, 1400)
        sz = rng.uniform(3.4, 7.0)
        pts = [
            (px - sz * 0.9, py - sz * 0.15),
            (px + sz * 0.15, py - sz * 0.9),
            (px + sz * 0.9, py + sz * 0.25),
            (px - sz * 0.25, py + sz * 0.7),
        ]
        # Subtle shadow facet + bright crystal face
        sp.polygon([(x + 1.5, y + 1.8) for x, y in pts], fill=(95, 72, 48, 85))
        sp.polygon(pts, fill=(255, 254, 250, rng.randint(210, 245)))

    return Image.alpha_composite(base, spice_layer)


def draw_steam_wisps(base: Image.Image) -> Image.Image:
    """Draw clearly visible, soft translucent curling steam wisps rising from egg and toast."""
    size = base.size[0]
    steam_alpha_total = np.zeros((size, size), dtype=np.float32)

    # (start_x, start_y, height, amp, freq, phase, max_width, peak_alpha)
    wisps = [
        (940, 1020, 860, 68, 1.7, 0.2, 36, 128),
        (1045, 995, 900, 76, 1.5, 1.8, 40, 118),
        (845, 1045, 790, 56, 2.0, 2.9, 30, 108),
        (690, 815, 710, 54, 1.6, 0.9, 32, 112),
        (1015, 745, 670, 52, 1.8, 2.2, 30, 104),
        (1145, 1030, 710, 48, 1.9, 3.7, 28, 92),
    ]

    for sx, sy, wh, amp, freq, phase, max_w, peak_a in wisps:
        mask = Image.new("L", (size, size), 0)
        md = ImageDraw.Draw(mask)
        steps = 85
        for i in range(steps):
            t0 = i / steps
            t1 = (i + 1) / steps
            y0 = sy - t0 * wh
            y1 = sy - t1 * wh
            x0 = sx + math.sin(t0 * math.pi * freq + phase) * amp * (0.25 + 0.75 * t0) + t0 * 36.0
            x1 = sx + math.sin(t1 * math.pi * freq + phase) * amp * (0.25 + 0.75 * t1) + t1 * 36.0

            env = (math.sin(math.pi * min(1.0, t0 * 1.10)) ** 1.05) * (1.0 - t0 * 0.34)
            alpha = int(peak_a * env)
            width = max(6, int(max_w * (0.35 + 0.90 * t0)))
            if alpha > 1:
                md.line([(x0, y0), (x1, y1)], fill=alpha, width=width)

        soft_core = np.asarray(mask.filter(ImageFilter.GaussianBlur(9.0)), dtype=np.float32) * 0.95
        soft_halo = np.asarray(mask.filter(ImageFilter.GaussianBlur(24.0)), dtype=np.float32) * 0.82
        steam_alpha_total = np.maximum(steam_alpha_total, np.clip(soft_core + soft_halo, 0.0, 185.0))

    steam_rgba = Image.new("RGBA", (size, size), (255, 253, 248, 0))
    steam_rgba.putalpha(Image.fromarray(np.clip(steam_alpha_total, 0, 255).astype(np.uint8), mode="L"))
    return Image.alpha_composite(base, steam_rgba)


def apply_warm_light_and_grain(img: Image.Image) -> Image.Image:
    """Apply rich warm morning sunlight glow, LANCZOS downscale, and subtle film grain."""
    size = img.size[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = xx / size
    ny = yy / size

    # Richer golden morning light wash from top-left
    sun_dist = np.sqrt((nx - 0.14) ** 2 + (ny - 0.12) ** 2)
    sun_glow = np.clip(1.0 - sun_dist * 0.85, 0.0, 1.0) ** 1.8

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    arr[:, :, 0] += sun_glow * 22.0
    arr[:, :, 1] += sun_glow * 14.0
    arr[:, :, 2] += sun_glow * 3.0

    hi = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    final_img = hi.resize((FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS)

    # Subtle painterly film grain (8px-correlated so PNG stays cleanly under 900 KB)
    f_arr = np.asarray(final_img, dtype=np.float32)
    soft_grain = (value_noise_2d(FINAL_SIZE, FINAL_SIZE, 8, seed=20261206) - 0.5) * 1.8
    grain = soft_grain[:, :, None]
    f_arr = np.clip(f_arr + grain, 0, 255).astype(np.uint8)
    out = Image.fromarray(f_arr, mode="RGB")

    out = ImageEnhance.Contrast(out).enhance(1.04)
    out = ImageEnhance.Color(out).enhance(1.05)
    return out


def main() -> None:
    # 1. Warm wooden table background with vignette and rich morning light
    canvas = make_table_background(CANVAS_SIZE)

    # 2. Large handcrafted ceramic plate with stronger soft drop shadow, rim highlight, inner shading
    canvas, _plate = draw_ceramic_plate(canvas)

    # 3. Larger golden buttered toast slices filling the upper-left & top-center
    toast1 = render_toast_slice(610, 570, seed=51, butter_center=(0.50, 0.52))
    toast2 = render_toast_slice(590, 555, seed=83, butter_center=(0.48, 0.50))
    canvas = place_sprite_with_shadow(canvas, toast1, (685, 815), angle_deg=24.0, shadow_offset=(22, 30), shadow_blur=18.0, shadow_alpha=145)
    canvas = place_sprite_with_shadow(canvas, toast2, (1015, 710), angle_deg=-10.0, shadow_offset=(22, 30), shadow_blur=18.0, shadow_alpha=145)

    # Melting butter pats with glossy sheen perched on the warm toast
    butter1 = render_melting_butter_pat(195, seed=404)
    butter2 = render_melting_butter_pat(160, seed=505)
    canvas = place_sprite_with_shadow(canvas, butter1, (665, 800), angle_deg=18.0, shadow_offset=(8, 12), shadow_blur=7.0, shadow_alpha=95)
    canvas = place_sprite_with_shadow(canvas, butter2, (1040, 685), angle_deg=-16.0, shadow_offset=(7, 10), shadow_blur=6.0, shadow_alpha=85)

    # 4. Larger avocado slices fanned lushly down the right & lower-right curve of the plate
    avo_specs = [
        ((1425, 960), -66.0, 1.00, 101),
        ((1450, 1065), -48.0, 1.05, 107),
        ((1430, 1175), -30.0, 1.06, 113),
        ((1375, 1280), -12.0, 1.04, 127),
        ((1290, 1370), 8.0, 0.98, 131),
        ((1185, 1435), 26.0, 0.90, 139),
    ]
    for pos, ang, sc, sd in avo_specs:
        avo = render_avocado_slice(int(395 * sc), int(214 * sc), seed=sd)
        canvas = place_sprite_with_shadow(canvas, avo, pos, ang, shadow_offset=(16, 22), shadow_blur=14.0, shadow_alpha=138)

    # 5. Hero fried egg (ONE big legendary fried egg filling center & lower-center!)
    canvas = draw_hero_fried_egg(canvas)

    # 6. Glossy golden chili oil drizzle & droplets swirling around the egg white
    canvas = draw_chili_oil_drizzle(canvas)

    # 7. Plump cherry tomato halves filling lower-left, bottom edge, and upper-right
    tom1 = render_cherry_tomato_half(212, seed=211, cut_up=True)
    tom2 = render_cherry_tomato_half(202, seed=223, cut_up=False)
    tom3 = render_cherry_tomato_half(206, seed=229, cut_up=True)
    tom4 = render_cherry_tomato_half(196, seed=241, cut_up=True)
    canvas = place_sprite_with_shadow(canvas, tom1, (555, 1215), angle_deg=22.0, shadow_offset=(18, 24), shadow_blur=14.0, shadow_alpha=145)
    canvas = place_sprite_with_shadow(canvas, tom2, (675, 1410), angle_deg=-24.0, shadow_offset=(18, 24), shadow_blur=14.0, shadow_alpha=145)
    canvas = place_sprite_with_shadow(canvas, tom3, (1375, 765), angle_deg=-32.0, shadow_offset=(16, 22), shadow_blur=13.0, shadow_alpha=138)
    canvas = place_sprite_with_shadow(canvas, tom4, (875, 1525), angle_deg=14.0, shadow_offset=(16, 22), shadow_blur=13.0, shadow_alpha=140)

    # 8. Fresh herbs, black pepper, red chili flakes, and flaky sea salt crystals
    canvas = draw_herbs_pepper_salt(canvas)

    # 9. Clearly visible soft translucent steam wisps rising from egg & toast
    canvas = draw_steam_wisps(canvas)

    # 10. Rich morning sunlight bloom, 2048 -> 1024 LANCZOS downscale, subtle film grain
    final_img = apply_warm_light_and_grain(canvas)

    # Save optimized PNG under 950 KB
    final_img.save(OUT_PATH, format="PNG", optimize=True, compress_level=9)
    size_bytes = os.path.getsize(OUT_PATH)
    print(f"Saved {OUT_PATH} ({final_img.size[0]}x{final_img.size[1]}, {size_bytes} bytes)")


if __name__ == "__main__":
    main()
