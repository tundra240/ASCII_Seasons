import math
import os
import sys
import time
from functools import lru_cache

print("art by @edjonesv", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 960, 760
FONT_SIZE = 10
FPS_RECORD = 30
SCENE_DURATION = 6.5
DURATION = SCENE_DURATION * 4
PLAYBACK_SPEED = DURATION / 12.0
MESSAGE = "burn "
TYPED = "thefwtunra()"
RAMP = ".:;=+*xo%#&@"
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
BG = (0, 0, 0)
SCALE = 265
CY = H * 0.50
TRANSITION_DURATION = 0.7
SWEEP_START = SCENE_DURATION
SWEEP_END = SWEEP_START + TRANSITION_DURATION
AUTUMN_START = SCENE_DURATION * 2
AUTUMN_END = AUTUMN_START + TRANSITION_DURATION
DANDELION_START = SCENE_DURATION * 3
DANDELION_END = DANDELION_START + TRANSITION_DURATION
OPEN_END = SWEEP_START - 0.2
SEED_RELEASE = DANDELION_END + 0.8
CAMERA_FOLLOW = SEED_RELEASE + 0.7
RETURN_START = DURATION - 1.7

RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("fire, frost, autumn & wishes")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

RAMP_ARR = np.array(list(RAMP))
LETTERS = np.array([c for c in MESSAGE if c != " "])
MSG_GRID = np.array([[MESSAGE[(r * COLS + c) % len(MESSAGE)] for c in range(COLS)]
                     for r in range(ROWS)])
rng = np.random.default_rng(11)
SETTLE = 0.12 + rng.random((ROWS, COLS)) * 0.5


def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


# Flowing flame fields sampled on the original ASCII character grid.
FX, FY = np.meshgrid((np.arange(COLS) + 0.5 - COLS / 2) * cw / SCALE,
                     (H * 0.82 - (np.arange(ROWS) + 0.5) * ch) / SCALE)
CENTER_Y = FY - (H * 0.82 - CY) / SCALE


def grid_bounds(left, right, bottom, top):
    """Convert world bounds directly to grid slices, without scanning the grid."""
    c0 = max(0, math.ceil(left * SCALE / cw + COLS / 2 - 0.5))
    c1 = min(COLS, math.floor(right * SCALE / cw + COLS / 2 - 0.5) + 1)
    r0 = max(0, math.ceil((CY - top * SCALE) / ch - 0.5))
    r1 = min(ROWS, math.floor((CY - bottom * SCALE) / ch - 0.5) + 1)
    if c0 >= c1 or r0 >= r1:
        return None
    return slice(r0, r1), slice(c0, c1)


FIRE_STOPS = np.array([[0.35, 0.015, 0.002], [0.95, 0.07, 0.005],
                       [1.0, 0.30, 0.015], [1.0, 0.66, 0.10],
                       [1.0, 0.91, 0.48], [1.0, 0.98, 0.85]])
EMBER_COUNT = 65
EMBER_X = rng.uniform(-0.55, 0.55, EMBER_COUNT)
EMBER_PHASE = rng.random(EMBER_COUNT)
EMBER_SPEED = rng.uniform(0.75, 1.35, EMBER_COUNT)
EMBER_SWAY = rng.uniform(0, 2 * math.pi, EMBER_COUNT)


def rasterize_fire(t):
    ignition = float(ss(1.0, 2.6, t))
    strength = ignition * (1 - float(ss(8.4, 9.5, t)))
    if strength <= 0:
        return None

    y = np.maximum(FY, 0)
    flow = y * 5.0 - t * 6.0
    bend = (0.10 * np.sin(flow * 0.83) +
            0.055 * np.sin(y * 10.0 - t * 9.0)) * y
    x = FX - bend
    tongues = np.zeros_like(FX)
    heat = np.zeros_like(FX)
    for i, (base, height, width) in enumerate([
            (-0.49, 1.35, 0.25), (-0.24, 1.85, 0.32),
            (0.0, 2.12, 0.38), (0.26, 1.64, 0.30),
            (0.48, 1.20, 0.23)]):
        height *= (0.88 + 0.12 * math.sin(t * 3.2 + i * 2.3)) * ignition
        v = y / max(height, 0.01)
        center = base + 0.09 * np.sin(flow + i * 1.9) * v
        radius = width * np.maximum(1 - v, 0) ** 0.72
        radius *= 1 + 0.18 * np.sin(y * 15 - t * 11 + i)
        core = np.clip(1 - np.abs(x - center) / np.maximum(radius, 0.005), 0, 1)
        core *= (v < 1) & (FY >= 0)
        tongues = np.maximum(tongues, core)
        heat = np.maximum(heat, core ** 0.6 * (1 - 0.50 * np.clip(v, 0, 1)))

    turbulence = (0.80 + 0.12 * np.sin(FX * 23 + flow * 1.7) +
                  0.08 * np.sin(FX * 39 - y * 17 + t * 13))
    intensity = np.clip(heat * turbulence, 0, 1)
    palette = intensity * (len(FIRE_STOPS) - 1)
    index = np.minimum(palette.astype(int), len(FIRE_STOPS) - 2)
    blend = (palette - index)[..., None]
    colors = FIRE_STOPS[index] * (1 - blend) + FIRE_STOPS[index + 1] * blend
    filled = tongues > 0.035
    lum = np.where(filled, (0.16 + 0.84 * intensity) * strength, 0)
    colors *= (filled * strength * (0.65 + 0.55 * intensity))[..., None]
    depth = np.where(filled, 0.15 + 0.40 * intensity, -3.0)
    flying = np.zeros((ROWS, COLS), bool)
    particle_ids = np.zeros((ROWS, COLS), int)

    # Rising embers retain the original flying-letter rendering.
    for i in range(EMBER_COUNT):
        life = (t * EMBER_SPEED[i] * 0.26 + EMBER_PHASE[i]) % 1
        ey = 0.15 + life * 2.5
        ex = EMBER_X[i] + 0.17 * math.sin(life * 6 + EMBER_SWAY[i] + t) * life
        rr = int((H * 0.82 - ey * SCALE) / ch)
        cc = int((W / 2 + ex * SCALE) / cw)
        brightness = (1 - life) ** 0.7 * strength
        if 0 <= rr < ROWS and 0 <= cc < COLS and brightness > 0.08 and not filled[rr, cc]:
            lum[rr, cc] = brightness * 0.85
            colors[rr, cc] = np.array([1.0, 0.40 + 0.4 * (1 - life), 0.08]) * brightness
            depth[rr, cc] = 0.3
            flying[rr, cc] = True
            particle_ids[rr, cc] = i
    return lum, colors, depth, flying, particle_ids


# Six identical crystal arms, with paired branches and smaller branch tips.
SNOW_SEGMENTS = []
for arm in range(6):
    angle = math.pi / 2 + arm * math.pi / 3
    axis = np.array([math.cos(angle), math.sin(angle)])
    SNOW_SEGMENTS.append((np.zeros(2), axis * 1.03, 0.024))
    for radius, length in ((0.30, 0.22), (0.53, 0.27), (0.76, 0.20)):
        root = axis * radius
        for side in (-1, 1):
            branch_angle = angle + side * math.pi / 3
            branch = np.array([math.cos(branch_angle), math.sin(branch_angle)])
            SNOW_SEGMENTS.append((root, root + branch * length, 0.018))
            twig_root = root + branch * length * 0.60
            SNOW_SEGMENTS.append((twig_root, twig_root + axis * 0.085, 0.012))


def sample_field(field, x, y, extent):
    """Bilinear sampling of a reusable, high-resolution shape field."""
    n = field.shape[0]
    u = np.clip((x + extent) * ((n - 1) / (2 * extent)), 0, n - 1.000001)
    v = np.clip((y + extent) * ((n - 1) / (2 * extent)), 0, n - 1.000001)
    ix, iy = u.astype(int), v.astype(int)
    a, b = u - ix, v - iy
    return ((field[iy, ix] * (1 - a) + field[iy, ix + 1] * a) * (1 - b) +
            (field[iy + 1, ix] * (1 - a) + field[iy + 1, ix + 1] * a) * b)


@lru_cache(maxsize=1)
def snow_field():
    axis = np.linspace(-1.2, 1.2, 769)
    x, y = np.meshgrid(axis, axis)
    field = np.zeros_like(x)
    for a, b, width in SNOW_SEGMENTS:
        delta = b - a
        along = np.clip(((x - a[0]) * delta[0] + (y - a[1]) * delta[1]) /
                        np.dot(delta, delta), 0, 1)
        distance2 = (x - a[0] - along * delta[0]) ** 2 + (y - a[1] - along * delta[1]) ** 2
        np.maximum(field, np.exp(-distance2 / width ** 2), out=field)
    return field


def rasterize_snow(t):
    angle = 0.10 * (t - SWEEP_END)
    y = CENTER_Y
    x = FX * math.cos(angle) + y * math.sin(angle)
    y = -FX * math.sin(angle) + y * math.cos(angle)
    crystal = sample_field(snow_field(), x, y, 1.2)
    shimmer = 0.85 + 0.15 * np.sin(x * 24 + y * 19 - t * 4) ** 8
    lum = crystal * shimmer
    colors = (np.array([0.18, 0.55, 1.0]) +
              crystal[..., None] * np.array([0.62, 0.40, 0.0])) * lum[..., None]
    depth = np.where(lum > 0.03, 0.30, -3.0)
    return lum, colors, depth, np.zeros_like(lum, bool), np.zeros_like(lum, int)


LEAF_RNG = np.random.default_rng(23)
LEAF_COUNT = 22
LEAF_X = LEAF_RNG.uniform(-1.65, 1.65, LEAF_COUNT)
LEAF_PHASE = LEAF_RNG.random(LEAF_COUNT)
LEAF_SPEED = LEAF_RNG.uniform(0.30, 0.58, LEAF_COUNT)
LEAF_SIZE = LEAF_RNG.uniform(0.14, 0.27, LEAF_COUNT)
LEAF_TWIST = LEAF_RNG.uniform(0, math.tau, LEAF_COUNT)
LEAF_COLORS = np.array([[1.0, 0.36, 0.025], [1.0, 0.65, 0.08],
                        [0.90, 0.13, 0.025], [0.75, 0.27, 0.035]])


# Fixed local tiles cover every leaf orientation, including its stem.
LEAF_DX, LEAF_DY = np.meshgrid(
    np.arange(-math.ceil(0.28 * 1.4 * SCALE / cw) - 1, math.ceil(0.28 * 1.4 * SCALE / cw) + 2),
    np.arange(-math.ceil(0.28 * 1.4 * SCALE / ch) - 1, math.ceil(0.28 * 1.4 * SCALE / ch) + 2))


def rasterize_leaves(t):
    elapsed = t - AUTUMN_START
    lum = np.zeros_like(FX)
    colors = np.zeros(FX.shape + (3,))
    depth = np.full_like(FX, -3.0)
    center_y = 1.85 - (LEAF_PHASE * 3.7 + elapsed * LEAF_SPEED) % 3.7
    center_x = LEAF_X + 0.22 * np.sin(elapsed * 1.2 + LEAF_TWIST)
    angle = LEAF_TWIST + elapsed * 0.65 + 0.45 * np.sin(elapsed * 1.7 + LEAF_TWIST)
    cc = np.floor(center_x * SCALE / cw + COLS / 2 - 0.5).astype(int)[:, None, None] + LEAF_DX
    rr = np.floor((CY - center_y * SCALE) / ch - 0.5).astype(int)[:, None, None] + LEAF_DY
    dx = (cc + 0.5 - COLS / 2) * cw / SCALE - center_x[:, None, None]
    dy = (CY - (rr + 0.5) * ch) / SCALE - center_y[:, None, None]
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    size = LEAF_SIZE[:, None, None]
    u, v = (dx * c + dy * s) / size, (-dx * s + dy * c) / size
    roll = (0.38 + 0.62 * np.abs(np.cos(elapsed * 1.9 + LEAF_TWIST)))[:, None, None]
    width = 0.57 * np.maximum(1 - v * v, 0) ** 0.75 * roll
    width *= 0.92 + 0.08 * np.cos(v * 31)
    body = (np.abs(v) < 1) & (np.abs(u) < width)
    stem = (v > -1.35) & (v < -0.75) & (np.abs(u) < 0.035)
    vein = np.exp(-(u / 0.045) ** 2)
    vein += 0.55 * np.exp(-((np.mod(v - np.abs(u) * 0.8 + 0.15, 0.32) - 0.16) / 0.025) ** 2)
    light = np.clip(0.45 + 0.30 * roll + 0.20 * vein - 0.12 * np.abs(u), 0, 1)
    occupied = (body | stem) & (rr >= 0) & (rr < ROWS) & (cc >= 0) & (cc < COLS)
    leaf_ids, local_r, local_c = np.nonzero(occupied)
    cells = rr[occupied] * COLS + cc[occupied]
    z = LEAF_SIZE[leaf_ids]
    np.maximum.at(depth.ravel(), cells, z)
    visible = z == depth.ravel()[cells]
    cells = cells[visible]
    index = (leaf_ids[visible], local_r[visible], local_c[visible])
    fade = 1 - float(ss(DURATION - 1.4, DURATION - 0.6, t))
    lum.ravel()[cells] = np.where(stem[index], 0.35, light[index]) * fade
    rgb = (LEAF_COLORS[leaf_ids[visible] % len(LEAF_COLORS)] * light[index][:, None] +
           vein[index][:, None] * np.array([0.12, 0.09, 0.015]))
    colors.reshape(-1, 3)[cells] = rgb * fade
    return lum, colors, depth, np.zeros_like(lum, bool), np.zeros_like(lum, int)


# World-space stems and seed heads; the camera follows the first loose seed.
FLOWERS = [(-0.90, 0.18, 0.26), (0.0, 0.55, 0.33), (0.85, 0.05, 0.25)]
SEEDS_PER_HEAD = 20


def flower_head(i, t):
    x, y, radius = FLOWERS[i]
    wind = 0.13 * math.sin((t - DANDELION_START) * 1.7 + i * 0.8)
    wind += 0.08 * float(ss(SEED_RELEASE - 0.5, SEED_RELEASE + 1.5, t))
    return np.array([x + wind, y]), radius


def seed_position(i, j, t):
    angle = j * math.tau / SEEDS_PER_HEAD + i * 0.2
    direction = np.array([math.cos(angle), math.sin(angle)])
    release = SEED_RELEASE + j * 0.095 + i * 0.25
    head, radius = flower_head(i, min(t, release))
    origin = head + direction * radius
    age = max(0.0, t - release)
    # Every seed starts exactly at its attachment point before catching the gust.
    drift = np.array([0.48 * age + 0.025 * age * age,
                      0.20 * age + 0.06 * (math.sin(age * 2 + angle) - math.sin(angle))])
    return origin + drift, age, direction


def draw_strokes(strokes, lum, colors, fade):
    """Rasterize all visible seed/stem strokes in a single NumPy batch."""
    data = np.asarray(strokes, dtype=float)
    a, b, width = data[:, :2], data[:, 2:4], data[:, 4]
    lo, hi = np.minimum(a, b) - width[:, None] * 2, np.maximum(a, b) + width[:, None] * 2
    c0 = np.clip(np.ceil(lo[:, 0] * SCALE / cw + COLS / 2 - 0.5), 0, COLS).astype(int)
    c1 = np.clip(np.floor(hi[:, 0] * SCALE / cw + COLS / 2 - 0.5) + 1, 0, COLS).astype(int)
    r0 = np.clip(np.ceil((CY - hi[:, 1] * SCALE) / ch - 0.5), 0, ROWS).astype(int)
    r1 = np.clip(np.floor((CY - lo[:, 1] * SCALE) / ch - 0.5) + 1, 0, ROWS).astype(int)
    columns = c1 - c0
    counts = columns * (r1 - r0)
    ids = np.repeat(np.arange(len(data)), counts)
    if ids.size == 0:
        return
    offsets = np.arange(ids.size) - np.repeat(np.cumsum(counts) - counts, counts)
    rr, cc = r0[ids] + offsets // columns[ids], c0[ids] + offsets % columns[ids]
    delta = b[ids] - a[ids]
    x, y = FX[rr, cc] - a[ids, 0], CENTER_Y[rr, cc] - a[ids, 1]
    along = np.clip((x * delta[:, 0] + y * delta[:, 1]) /
                    (np.sum(delta * delta, axis=1) + 1e-9), 0, 1)
    distance2 = (x - along * delta[:, 0]) ** 2 + (y - along * delta[:, 1]) ** 2
    value = np.exp(-distance2 / width[ids] ** 2) * data[ids, 8] * fade
    cells = rr * COLS + cc
    np.maximum.at(lum.ravel(), cells, value)
    # Preserve the first stroke on ties, matching the original renderer.
    winner = np.full(lum.size, len(data), dtype=int)
    take = (value > 0) & (value == lum.ravel()[cells])
    np.minimum.at(winner, cells[take], ids[take])
    occupied = winner < len(data)
    colors.reshape(-1, 3)[occupied] = data[winner[occupied], 5:8] * lum.ravel()[occupied, None]


def rasterize_dandelions(t):
    lum = np.zeros_like(FX)
    colors = np.zeros(FX.shape + (3,))
    lead, _, _ = seed_position(0, 0, t)
    follow = float(ss(CAMERA_FOLLOW, CAMERA_FOLLOW + 1.5, t))
    camera = (lead - np.array([0.25, 0.35])) * follow
    gather = float(ss(RETURN_START, DURATION, t))
    fade = 1 - float(ss(DURATION - 0.7, DURATION, t))
    turn = gather * math.pi * 1.5
    c, s = math.cos(turn), math.sin(turn)
    warmth = float(ss(RETURN_START, DURATION - 1, t))
    seed_color = (1.0, 0.96 - warmth * 0.30, 0.76 - warmth * 0.54)
    strokes = []

    def stroke(a, b, width, color, brightness=1.0):
        strokes.append((a[0], a[1], b[0], b[1], width, *color, brightness))

    for i, (base_x, _, _) in enumerate(FLOWERS):
        head, radius = flower_head(i, t)
        last = np.array([base_x, -1.65])
        for fraction in np.linspace(0.08, 1.0, 14):
            point = np.array([base_x + (head[0] - base_x) * fraction ** 2,
                              -1.65 + (head[1] + 1.65) * fraction])
            stroke(last - camera, point - camera, 0.017, (0.32, 0.68, 0.22), 0.65)
            last = point
        for j in range(SEEDS_PER_HEAD):
            position, age, direction = seed_position(i, j, t)
            if age == 0:
                stroke(head - camera, position - camera, 0.010, (0.65, 0.75, 0.48), 0.48)
            center = position - camera
            # The tracked seed cloud curls inward into the opening cursor.
            center = np.array([center[0] * c - center[1] * s,
                               center[0] * s + center[1] * c]) * (1 - gather)
            size = (0.055 + 0.012 * math.sin(j * 2.1)) * (1 - 0.70 * gather)
            tilt = 0.25 * math.sin(t * 2 + j) if age > 0 else math.atan2(direction[1], direction[0]) - math.pi / 2
            axis = np.array([-math.sin(tilt), math.cos(tilt)])
            side = np.array([axis[1], -axis[0]])
            root = center - axis * size * 1.6
            stroke(root, center, 0.010, seed_color, 0.65)
            for spread in (-1.0, -0.5, 0.0, 0.5, 1.0):
                tip = center + side * spread * size + axis * size * (0.45 - 0.35 * abs(spread))
                stroke(center - axis * size * 0.35, tip, 0.013, seed_color, 0.90)
    draw_strokes(strokes, lum, colors, fade)
    depth = np.where(lum > 0.03, 0.30, -3.0)
    return lum, colors, depth, np.zeros_like(lum, bool), np.zeros_like(lum, int)


def rasterize(t):
    if t >= DANDELION_END:
        return rasterize_dandelions(t)
    if t >= DANDELION_START:
        leaves, flowers = rasterize_leaves(t), rasterize_dandelions(t)
        progress = float(ss(DANDELION_START, DANDELION_END, t))
        coordinate = -FX + 0.20 * CENTER_Y
        low, high = float(coordinate.min()) - 0.2, float(coordinate.max()) + 0.2
        front = low + (high - low) * progress
        reveal = 1 - ss(front - 0.10, front + 0.10, coordinate)
        band = np.exp(-((coordinate - front) / 0.045) ** 2) * math.sin(math.pi * progress) ** 0.5
        lum = leaves[0] * (1 - reveal) + flowers[0] * reveal
        colors = leaves[1] * (1 - reveal[..., None]) + flowers[1] * reveal[..., None]
        lum = np.maximum(lum, band * 0.75)
        colors += band[..., None] * np.array([0.78, 1.0, 0.55])
        return lum, colors, np.where(lum > 0.03, 0.30, -3.0), flowers[3], flowers[4]
    if t >= AUTUMN_END:
        return rasterize_leaves(t)
    if t >= AUTUMN_START:
        snow, leaves = rasterize_snow(t), rasterize_leaves(t)
        progress = float(ss(AUTUMN_START, AUTUMN_END, t))
        # Screen-space height increases downwards: reveal autumn above the front.
        down = H * 0.82 / SCALE - FY
        front = -0.20 + (H / SCALE + 0.40) * progress
        reveal = 1 - ss(front - 0.10, front + 0.10, down)
        band = np.exp(-((down - front) / 0.045) ** 2)
        band *= math.sin(math.pi * progress) ** 0.5
        lum = snow[0] * (1 - reveal) + leaves[0] * reveal
        colors = snow[1] * (1 - reveal[..., None]) + leaves[1] * reveal[..., None]
        lum = np.maximum(lum, band * 0.80)
        colors += band[..., None] * np.array([1.0, 0.55, 0.12])
        depth = np.where(lum > 0.03, 0.30, -3.0)
        return lum, colors, depth, leaves[3], leaves[4]
    if t < SWEEP_START:
        return rasterize_fire(t)
    snow = rasterize_snow(t)
    if t >= SWEEP_END:
        return snow

    fire = rasterize_fire(t)
    progress = float(ss(SWEEP_START, SWEEP_END, t))
    # A slightly diagonal icy front crosses the entire window in 0.65 seconds.
    coordinate = FX + 0.18 * (FY - 1.0)
    low, high = float(coordinate.min()) - 0.22, float(coordinate.max()) + 0.22
    front = low + (high - low) * progress
    reveal = 1 - ss(front - 0.12, front + 0.12, coordinate)
    band = np.exp(-((coordinate - front) / 0.055) ** 2)
    band *= math.sin(math.pi * progress) ** 0.5
    lum = fire[0] * (1 - reveal) + snow[0] * reveal
    colors = fire[1] * (1 - reveal[..., None]) + snow[1] * reveal[..., None]
    lum = np.maximum(lum, band * 0.78)
    colors += band[..., None] * np.array([0.35, 0.70, 1.0])
    depth = np.where(lum > 0.03, 0.30, -3.0)
    flying = fire[3] & (reveal < 0.5) & (band < 0.1)
    return lum, colors, depth, flying, fire[4]


def edge_chars(filled, D):
    F = np.where(filled, D, -3.0)
    Fp = np.pad(F, 1, constant_values=-3.0)
    nbs = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(F - nb) for nb in nbs], axis=0)
    edge = filled & (jump > 0.28) & ((jump > 1.8) | (F >= np.max(nbs, axis=0)))
    gx = (Fp[1:-1, 2:] - Fp[1:-1, :-2]) / cw
    gy = (Fp[2:, 1:-1] - Fp[:-2, 1:-1]) / ch
    a = np.degrees(np.arctan2(-gx, -gy)) % 180
    ech = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge, ech


def text_layer(t, gen):
    row = int(CY / ch)
    out = []
    blink = (t * 2.2) % 1 < 0.55
    c0 = COLS // 2 - len(TYPED) // 2
    if t < 0.3:
        if blink:
            out.append(("_", COLS // 2, row, (220, 230, 255)))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, (220, 230, 255)))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.5), int(v * 0.8), v)))
    elif t > DURATION - 0.4:
        # Fade into the exact opening cursor; no blink reset or blank hold at wrap.
        alpha = float(ss(DURATION - 0.4, DURATION - 0.1, t))
        out.append(("_", COLS // 2, row, tuple(int(v * alpha) for v in (220, 230, 255))))
    return out


@lru_cache(maxsize=32768)
def glyph(c, rgb):
    return font.render(c, True, rgb)


def benchmark():
    """Measure scene generation separately from display refresh and glow."""
    snow_field()
    for name, start, end in (("fire", 2.6, SWEEP_START - 0.1),
                             ("snow", SWEEP_END, AUTUMN_START - 0.1),
                             ("leaves", AUTUMN_END, DANDELION_START - 0.1),
                             ("dandelions", DANDELION_END, SEED_RELEASE),
                             ("seeds", CAMERA_FOLLOW, DURATION - 0.1)):
        samples = []
        for t in np.linspace(start, end, 150):
            before = time.perf_counter()
            rasterize(float(t))
            samples.append((time.perf_counter() - before) * 1000)
        print(f"{name:12s} scene CPU: median {np.median(samples):.2f} ms, "
              f"p95 {np.percentile(samples, 95):.2f} ms", flush=True)
    print("60 FPS allows 16.67 ms for the whole frame, including text, glow and display.")
    pygame.quit()


def present_with_glow(glow_buffers):
    for small, expanded in glow_buffers:
        pygame.transform.smoothscale(screen, small.get_size(), small)
        pygame.transform.smoothscale(small, (W, H), expanded)
        screen.blit(expanded, (0, 0), special_flags=pygame.BLEND_ADD)
    pygame.display.flip()


def play_menu(glow_buffers, clock):
    lines = ["+----------------------+",
             "|                      |",
             "|                      |",
             "|         play         |",
             "|                      |",
             "|                      |",
             "+----------------------+"]
    button = pygame.Rect(0, 0, len(lines[0]) * cw, len(lines) * ch)
    button.center = (W // 2, H // 2)
    opened = time.perf_counter()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and button.collidepoint(event.pos):
                return True
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return True
        hover = button.collidepoint(pygame.mouse.get_pos())
        pulse = 0.82 + 0.08 * math.sin((time.perf_counter() - opened) * 2)
        color = (200, 230, 250) if hover else tuple(int(v * pulse) // 10 * 10 for v in (125, 180, 230))
        screen.fill(BG)
        screen.blits([(glyph(char, color), (button.x + col * cw, button.y + row * ch))
                      for row, line in enumerate(lines) for col, char in enumerate(line)
                      if char != " "], doreturn=False)
        present_with_glow(glow_buffers)
        clock.tick(60)


def main():
    # Build immutable geometry before starting the animation clock.
    snow_field()
    gen = np.random.default_rng(5)
    first_on = np.full((ROWS, COLS), np.inf)
    frame, last_t = 0, 0.0
    clock = pygame.time.Clock()
    glow_buffers = [(pygame.Surface((W // div, H // div)).convert(),
                     pygame.Surface((W, H)).convert()) for div in (5, 18)]
    if not RECORD and not play_menu(glow_buffers, clock):
        pygame.quit()
        return
    start = time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        t = (frame * PLAYBACK_SPEED / FPS_RECORD if RECORD else
             ((time.perf_counter() - start) * PLAYBACK_SPEED) % DURATION)
        if t < last_t:
            first_on[:] = np.inf
        last_t = t

        screen.fill(BG)
        blits = []
        res = rasterize(t)
        if res is not None:
            Lg, Cg, Dg, Fg, Pg = res
            filled = Lg > 0.03
            edge, ech = edge_chars(filled, Dg)
            edge &= ~Fg
            chars = RAMP_ARR[np.clip((Lg * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)]
            if t < SWEEP_START:
                chars = np.where(Lg > 0.80, MSG_GRID, chars)
            chars = np.where(edge, ech, chars)
            chars = np.where(Fg, LETTERS[Pg % len(LETTERS)], chars)
            colr = np.where(edge[..., None], Cg * 1.25 + np.array([0.06, 0.12, 0.22]), Cg)
            if t < OPEN_END:
                first_on[filled & np.isinf(first_on)] = t
                first_on[~filled] = np.inf
                glitching = filled & ~Fg & ((t - first_on) < SETTLE)
                colr = np.where(glitching[..., None], colr * 0.5 + 0.45, colr)
            else:
                glitching = np.zeros_like(filled)
            colr = (np.clip(colr, 0, 1) * 255 // 10 * 10).astype(int)
            for rr, cc in zip(*(a.tolist() for a in np.nonzero(filled))):
                c = GLITCH[gen.integers(len(GLITCH))] if glitching[rr, cc] else str(chars[rr, cc])
                rgb = tuple(colr[rr, cc].tolist())
                if c == " " or rgb == (0, 0, 0):
                    continue
                blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
        for c, cc, rr, rgb in text_layer(t, gen):
            blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
        screen.blits(blits, doreturn=False)

        present_with_glow(glow_buffers)

        if RECORD:
            pygame.image.save(screen, f"{OUT_DIR}/f_{frame:04d}.png")
            if frame + 1 >= math.ceil(DURATION * FPS_RECORD / PLAYBACK_SPEED):
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame += 1


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        main()
