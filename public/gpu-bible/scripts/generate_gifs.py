#!/usr/bin/env python3
"""Animated-GIF generator for the GPU Engineering Bible.

Every frame is drawn on a 1920x1080 canvas (logical coordinates are 960x540, S=2
supersampling) and Lanczos-downsampled to 960x540 when saved.

CLI
    generate_gifs.py --list
    generate_gifs.py [--only NAME ...] [--out DIR]       (default DIR = ../assets/gifs)
NAME may be given with or without the ``.gif`` suffix or the numeric prefix.
If ``gifs_part2.py`` sits next to this file its ``GIFS`` dict is merged into the registry.

Helper API (stable; ``gifs_part2.py`` does ``from generate_gifs import ...``)
    constants   S, W, H, LW, LH (logical 960x540), colors BG PANEL CARD CARD_DIM BORDER TEXT MUTED SUBTLE
                BLUE GREEN PURPLE AMBER ROSE CYAN and *_BG variants (BLUE_BG, GREEN_BG, ...)
    new_frame()                               -> (Image, ImageDraw) with background, 1920x1080
    font(size, bold=False, mono=False)        -> ImageFont (size in logical px)
    text(d, x, y, s, size=16, fill=TEXT, bold=False, mono=False, anchor="la")
                                              raises GlyphError if any glyph would render as tofu
    text_width(s, size, bold=False, mono=False)
    wrap(s, size, max_w, bold=False)          -> list[str]
    rbox(d, x, y, w, h, fill, outline=None, radius=8, width=1.5)
    line(d, x1, y1, x2, y2, fill, width=2, dash=0)
    arrow(d, x1, y1, x2, y2, fill, width=2.5, head=10)
    grid(d, x, y, cols, rows, cw, ch, cell_fn, gap=0)
                                              cell_fn(r, c) -> (fill, outline, label, label_color) or None
    title(d, main, sub=None)                  header block
    caption(d, s, step=None, total=None)      bottom caption panel (auto wraps to <=2 lines)
    legend(d, items, x, y, size=13, gap=18)   items: [(color, label)], horizontal row
    stat_box(d, x, y, w, h, label, value, color)
    lerp(a, b, t), clamp(v, 0, 1), mix(c1, c2, t)
    save_gif(frames, path, max_colors=256)    frames: list[(Image 1920x1080, duration_ms)]
Builders are functions ``() -> list[(Image, duration_ms)]`` registered in ``GIFS = {filename: builder}``.
"""

import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "assets" / "gifs"

S = 2
LW, LH = 960, 540
W, H = LW * S, LH * S

# Palette: matches styles/book.css dark theme
BG = (11, 17, 32)
PANEL = (21, 31, 50)
CARD = (28, 41, 66)
CARD_DIM = (17, 25, 41)
BORDER = (55, 76, 109)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
SUBTLE = (100, 116, 139)
BLUE = (56, 189, 248)
CYAN = (34, 211, 238)
GREEN = (52, 211, 153)
PURPLE = (167, 139, 250)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
BLUE_BG = (14, 52, 82)
GREEN_BG = (14, 62, 52)
PURPLE_BG = (49, 34, 88)
AMBER_BG = (72, 48, 14)
ROSE_BG = (76, 22, 36)

# ---------------------------------------------------------------- fonts
# (regular path, regular index, bold path, bold index). The first font that exists is used.
TEXT_CANDIDATES = [
    ("/System/Library/Fonts/Supplemental/Arial.ttf", 0, "/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/Library/Fonts/Arial Unicode.ttf", 0, "/Library/Fonts/Arial Unicode.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0, "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
]
MONO_CANDIDATES = [
    ("/System/Library/Fonts/Menlo.ttc", 0, "/System/Library/Fonts/Menlo.ttc", 1),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0,
     "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
]


class GlyphError(RuntimeError):
    pass


def _find(cands, bold):
    for reg_path, reg_idx, bold_path, bold_idx in cands:
        path, idx = (bold_path, bold_idx) if bold else (reg_path, reg_idx)
        if Path(path).exists():
            return path, idx
    raise GlyphError("no usable font among: " + ", ".join(c[0] for c in cands))


_FONT_CACHE = {}
_GLYPH_OK = {}


def font(size, bold=False, mono=False):
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        path, idx = _find(MONO_CANDIDATES if mono else TEXT_CANDIDATES, bold)
        k = 0.86 if ("DejaVuSans" in path and not mono) else 1.0   # DejaVu Sans is about 14 % wider than Arial: shrink so labels fit
        _FONT_CACHE[key] = ImageFont.truetype(path, int(round(size * k * S)), index=idx)
    return _FONT_CACHE[key]


def _check_glyphs(fnt, s):
    notdef = fnt.getmask("￿")
    nd_bbox, nd_bytes = notdef.getbbox(), bytes(notdef)
    for ch in set(s):
        if ch.isspace():
            continue
        k = (id(fnt), ch)
        if k not in _GLYPH_OK:
            m = fnt.getmask(ch)
            bad = m.getbbox() is None or (nd_bbox is not None and m.size == notdef.size and bytes(m) == nd_bytes)
            _GLYPH_OK[k] = not bad
        if not _GLYPH_OK[k]:
            raise GlyphError(f"font has no glyph for {ch!r} (U+{ord(ch):04X}) in text {s!r}")


def _pick(size, bold, mono, s):
    """Mono text falls back to the proportional font when the mono font lacks a glyph."""
    if mono and all(ord(c) < 0x2500 for c in s) and _mono_ok(size, bold, s):
        return font(size, bold, True)
    return font(size, bold, False)


def _mono_ok(size, bold, s):
    try:
        _check_glyphs(font(size, bold, True), s)
        return True
    except GlyphError:
        return False


class TextFitError(RuntimeError):
    pass


EDGE_MARGIN = 6          # logical px kept clear at the image edge
TEXT_MIN_FRAC = 0.8      # text may shrink to 80% of its nominal size to fit a box


def text_width(s, size, bold=False, mono=False):
    return _pick(size, bold, mono, s).getlength(s) / S


def fit_size(s, size, max_w, bold=False, mono=False):
    """Largest size (0.5 steps, not below TEXT_MIN_FRAC * size) whose width is <= max_w."""
    sz = size
    while text_width(s, sz, bold, mono) > max_w:
        sz -= 0.5
        if sz < size * TEXT_MIN_FRAC:
            raise TextFitError(f"{s!r} is {text_width(s, size, bold, mono):.0f}px wide at size {size}; "
                               f"box is {max_w:.0f}px (shrink limit {size * TEXT_MIN_FRAC:g})")
    return sz


def text(d, x, y, s, size=16, fill=TEXT, bold=False, mono=False, anchor="la", max_w=None):
    """Draw text. max_w (logical px) shrinks the font to fit a box; the drawn ink must stay on the canvas."""
    if max_w is not None:
        size = fit_size(s, size, max_w, bold, mono)
    fnt = _pick(size, bold, mono, s)
    _check_glyphs(fnt, s)
    d.text((x * S, y * S), s, font=fnt, fill=fill, anchor=anchor)
    l, _, r, _ = fnt.getbbox(s, anchor=anchor)
    if x * S + l < EDGE_MARGIN * S or x * S + r > W - EDGE_MARGIN * S:
        raise TextFitError(f"{s!r} (x={x}, size={size}) runs past the image edge")


def wrap(s, size, max_w, bold=False):
    words, lines, cur = s.split(" "), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if cur and text_width(trial, size, bold) > max_w:
            lines.append(cur)
            cur = w_
        else:
            cur = trial
    lines.append(cur)
    return lines


# ---------------------------------------------------------------- math
def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


# ---------------------------------------------------------------- primitives
def new_frame():
    img = Image.new("RGB", (W, H), BG)
    return img, ImageDraw.Draw(img)


def rbox(d, x, y, w, h, fill, outline=None, radius=8, width=1.5):
    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=int(radius * S), fill=fill,
                        outline=outline, width=int(round(width * S)) if outline else 0)


def line(d, x1, y1, x2, y2, fill, width=2, dash=0):
    if not dash:
        d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=int(round(width * S)))
        return
    L = math.hypot(x2 - x1, y2 - y1)
    n = max(1, int(L / (dash * 2)))
    for i in range(n):
        a, b = i / n, (i + 0.5) / n
        d.line([lerp(x1, x2, a) * S, lerp(y1, y2, a) * S, lerp(x1, x2, b) * S, lerp(y1, y2, b) * S],
               fill=fill, width=int(round(width * S)))


def arrow(d, x1, y1, x2, y2, fill, width=2.5, head=10):
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1e-3:
        return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    hx, hy = x2 - ux * head * 0.8, y2 - uy * head * 0.8
    d.line([x1 * S, y1 * S, hx * S, hy * S], fill=fill, width=int(round(width * S)))
    px, py = -uy, ux
    d.polygon([(x2 * S, y2 * S), ((x2 - ux * head + px * head * 0.45) * S, (y2 - uy * head + py * head * 0.45) * S),
               ((x2 - ux * head - px * head * 0.45) * S, (y2 - uy * head - py * head * 0.45) * S)], fill=fill)


def grid(d, x, y, cols, rows, cw, ch, cell_fn, gap=0):
    for r in range(rows):
        for c in range(cols):
            spec = cell_fn(r, c)
            if spec is None:
                continue
            fill, outline, label, lcol = spec
            cx, cy = x + c * (cw + gap), y + r * (ch + gap)
            d.rectangle([cx * S, cy * S, (cx + cw) * S - 1, (cy + ch) * S - 1], fill=fill,
                        outline=outline, width=S if outline else 0)
            if label:
                text(d, cx + cw / 2, cy + ch / 2, label, size=min(14, ch * 0.5), fill=lcol or TEXT, anchor="mm",
                     max_w=cw - 4)


def title(d, main, sub=None, max_w=904):
    text(d, 28, 16, main, size=26, bold=True, fill=TEXT, max_w=max_w)
    if sub:
        text(d, 28, 52, sub, size=14, fill=MUTED, max_w=904)


def caption(d, s, step=None, total=None):
    rbox(d, 20, 478, 920, 52, PANEL, BORDER, radius=10)
    x0 = 36
    if step is not None:
        label = f"{step}/{total}" if total else str(step)
        rbox(d, 30, 492, 44, 24, BLUE_BG, BLUE, radius=6)
        text(d, 52, 504, label, size=13, bold=True, fill=BLUE, anchor="mm")
        x0 = 88
    lines = wrap(s, 16, 925 - x0 - 12)[:2]
    y0 = 504 - (len(lines) - 1) * 11
    for i, ln in enumerate(lines):
        text(d, x0, y0 + i * 22, ln, size=16, fill=TEXT, anchor="lm")


def legend(d, items, x, y, size=13, gap=18):
    for col, label in items:
        d.rectangle([x * S, (y + 2) * S, (x + 12) * S, (y + 14) * S], fill=col)
        text(d, x + 18, y + 8, label, size=size, fill=MUTED, anchor="lm")
        x += 18 + text_width(label, size) + gap


def stat_box(d, x, y, w, h, label, value, color):
    rbox(d, x, y, w, h, CARD_DIM, color, radius=8)
    text(d, x + w / 2, y + 12, label, size=12, fill=MUTED, anchor="mt", max_w=w - 12)
    text(d, x + w / 2, y + h - 10, value, size=24, bold=True, fill=color, anchor="mb", max_w=w - 16)


# ---------------------------------------------------------------- GIF output
def save_gif(frames, path, max_colors=256):
    """frames: [(Image, duration_ms)]. Lanczos downsample, one shared adaptive palette."""
    small = [im.resize((LW, LH), Image.LANCZOS) for im, _ in frames]
    durs = [int(ms) for _, ms in frames]
    step = max(1, len(small) // 10)
    samples = small[::step][:10]
    sheet = Image.new("RGB", (LW, LH * len(samples)))
    for i, im in enumerate(samples):
        sheet.paste(im, (0, i * LH))
    pal = sheet.quantize(colors=max_colors, method=Image.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in small]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)


# ====================================================================== GIF 01
def build_warp_coalescing():
    X0, CW, TY, MY, BANDH = 32, 28, 128, 262, 17.5
    modes = [
        (1, "A", "stride 1: a[tid], contiguous access (coalesced)", GREEN),
        (2, "B", "stride 2: a[2*tid], half of the bytes are used", AMBER),
        (32, "C", "stride 32: a[32*tid], column access (uncoalesced)", ROSE),
    ]
    pal = [BLUE, GREEN, AMBER, PURPLE, ROSE, CYAN]

    def stats(stride, n):
        byts = [4 * t * stride for t in range(n)]
        sec = {b // 32 for b in byts}
        lin = {b // 128 for b in byts}
        return byts, sec, lin

    def frame(mi, n, cap, step, final=False):
        stride, tag, label, col = modes[mi]
        img, d = new_frame()
        title(d, "Warp Coalescing: 32 threads, one load instruction", "float 4B load · memory transactions are 32B sectors · cache line = 128B")
        rbox(d, 28, 74, 904, 24, CARD_DIM, col, radius=6)
        text(d, 40, 86, f"Mode {tag}  ·  {label}", size=15, bold=True, fill=col, anchor="lm")
        byts, sec, lin = stats(stride, n)
        # threads
        for t in range(32):
            on = t < n
            c = pal[(4 * t * stride // 32) % len(pal)]
            rbox(d, X0 + t * CW, TY, 24, 24, c if on else CARD_DIM, None if on else BORDER, radius=4, width=1)
            text(d, X0 + t * CW + 12, TY + 12, str(t), size=11, bold=True, fill=BG if on else SUBTLE, anchor="mm")
        text(d, X0, TY - 5, "lane (thread)", size=11, fill=MUTED, anchor="lb")
        # memory: 32 lines x 4 sectors
        text(d, X0, MY + 4 * BANDH + 24, "global memory: 32 lines of 128B = 4 KiB window · 4 cells tall = one 32B sector each", size=12, fill=MUTED, anchor="lt")
        for ln in range(32):
            for s in range(4):
                gs = ln * 4 + s
                touched = gs in sec
                who = [t for t in range(n) if byts[t] // 32 == gs]
                fillc = pal[(who[0] * 4 * stride // 32) % len(pal)] if who else CARD_DIM
                d.rectangle([(X0 + ln * CW) * S, (MY + s * BANDH) * S, (X0 + ln * CW + 24) * S - 1, (MY + (s + 1) * BANDH) * S - 2],
                            fill=fillc, outline=BORDER if not touched else TEXT, width=S if not touched else S)
            text(d, X0 + ln * CW + 12, MY + 4 * BANDH + 8, f"L{ln}", size=9, fill=MUTED, anchor="mm")
        for t in range(n):
            ln = byts[t] // 128
            x1, x2 = X0 + t * CW + 12, X0 + ln * CW + 12 + (t - 16) * 0.2
            line(d, x1, TY + 26, x2, MY - 1, pal[(4 * t * stride // 32) % len(pal)], width=1.4)
        # stats
        nsec, nln = len(sec), len(lin)
        moved = nsec * 32
        eff = (n * 4 / moved * 100) if moved else 0
        ec = GREEN if eff > 99 else AMBER if eff > 40 else ROSE
        by = 376
        stat_box(d, 40, by, 210, 90, "32B sector transactions", str(nsec), col if final else TEXT)
        stat_box(d, 266, by, 210, 90, "128B cache lines", str(nln), col if final else TEXT)
        stat_box(d, 492, by, 230, 90, "bytes read / bytes used", f"{moved} / {n * 4} B", TEXT)
        stat_box(d, 738, by, 182, 90, "bandwidth efficiency", f"{eff:.1f} %", ec)
        caption(d, cap, step, 3)
        return img

    frames = []
    caps = [
        "stride 1: the 32 lanes of a warp request 128B in a row (32 floats). That is one line, 4 sectors, 4 transactions, 100% efficiency.",
        "stride 2: the same 32 lanes read across 256B. That is 2 lines and 8 sectors, but only half is used (50% efficiency).",
        "stride 32 (column access in a row-major array): each lane hits a different line. That is 32 lines and 32 sectors, 1024B moved, but only 128B is used (12.5% efficiency).",
    ]
    for mi in range(3):
        for n in [0, 4, 8, 12, 16, 20, 24, 28, 32]:
            frames.append((frame(mi, n, caps[mi], mi + 1, final=(n == 32)), 280 if n < 32 else 1500))
        frames.append((frame(mi, 32, caps[mi], mi + 1, final=True), 1200))
    # summary
    img, d = new_frame()
    title(d, "Warp Coalescing: summary", "Same 32 lanes and same 4B load. Only the address pattern changes.")
    rows = []
    for stride, tag, label, col in modes:
        byts, sec, lin = stats(stride, 32)
        rows.append((tag, label, len(sec), len(lin), col))
    mx = max(r[2] for r in rows)
    # one font size for all three result rows, so the longest row fits to the right of its bar
    stat_txt = [f"{ns} sector · {nl} line · efficiency {128 / (ns * 32) * 100:.1f}%" for _, _, ns, nl, _ in rows]
    row_size = min(fit_size(s_, 15, 960 - 16 - (40 + 640 * r[2] / mx + 16) - 4) for s_, r in zip(stat_txt, rows))
    for i, (tag, label, ns, nl, col) in enumerate(rows):
        y = 130 + i * 100
        text(d, 40, y, f"Mode {tag}  {label}", size=16, bold=True, fill=col)
        rbox(d, 40, y + 30, 640 * ns / mx + 4, 28, col, None, radius=5)
        text(d, 40 + 640 * ns / mx + 16, y + 44, stat_txt[i], size=row_size, fill=TEXT, anchor="lm")
    caption(d, "Rule: write the index so that adjacent lanes read adjacent addresses (small stride). In a row-major array, map threadIdx.x to the contiguous direction.")
    frames += [(img, 1800), (img, 1800)]
    return frames


# ====================================================================== GIF 02
def build_ptx_async_proxy():
    SX, SY, CS = 372, 150, 50  # smem tile origin / cell size (4x4)
    EMPTY, ASYNC, GEN = CARD_DIM, PURPLE, BLUE

    def dot(d, x1, y1, x2, y2, t, col, r=7):
        x, y = lerp(x1, x2, t), lerp(y1, y2, t)
        d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=col)

    def frame(step, t, cap, cells, tx, phase, arrows=(), fence=0.0, hazard=False, thr="", sub=None, order=None):
        img, d = new_frame()
        title(d, "Generic proxy vs async proxy: shared memory visibility", "TMA (cp.async.bulk) reads and writes SMEM through the async proxy · st/ld.shared use the generic proxy")
        # boxes
        rbox(d, 28, 190, 220, 150, BLUE_BG, BLUE)
        text(d, 138, 204, "Threads", size=17, bold=True, fill=BLUE, anchor="mt")
        text(d, 138, 228, "generic proxy", size=13, fill=BLUE, anchor="mt")
        text(d, 138, 262, thr, size=13, fill=TEXT, anchor="mt", mono=True)
        rbox(d, 700, 190, 232, 150, PURPLE_BG, PURPLE)
        text(d, 816, 204, "TMA engine", size=17, bold=True, fill=PURPLE, anchor="mt")
        text(d, 816, 228, "async proxy", size=13, fill=PURPLE, anchor="mt")
        rbox(d, 700, 100, 232, 44, CARD, BORDER)
        text(d, 816, 122, "Global memory (HBM)", size=15, fill=TEXT, anchor="mm")
        line(d, 816, 146, 816, 188, BORDER, width=2)
        # smem tile
        rbox(d, SX - 14, SY - 36, 4 * CS + 28, 4 * CS + 52, PANEL, BORDER)
        text(d, SX + 2 * CS, SY - 22, "Shared memory tile (4×4 × 64 B)", size=13, fill=MUTED, anchor="mm")
        grid(d, SX, SY, 4, 4, CS, CS, lambda r, c: (cells[r * 4 + c][0], cells[r * 4 + c][1], None, None), gap=0)
        # mbarrier
        rbox(d, SX - 14, 372, 4 * CS + 28, 84, CARD_DIM, AMBER, radius=8)
        text(d, SX + 2 * CS, 382, "mbarrier", size=14, bold=True, fill=AMBER, anchor="mt")
        text(d, SX + 2 * CS, 404, f"pending tx = {tx:4d} B", size=15, fill=TEXT, anchor="mt", mono=True)
        text(d, SX + 2 * CS, 428, f"phase bit = {phase}", size=15, fill=GREEN if phase else MUTED, anchor="mt", mono=True)
        # arrows
        for kind, tt in arrows:
            if kind == "gmem_tma":
                arrow(d, 816, 188, 816, 150, PURPLE, width=2.5)
                dot(d, 816, 186, 816, 150, tt, PURPLE)
            elif kind == "tma_smem":
                arrow(d, 698, 265, SX + 4 * CS + 16, 265, PURPLE, width=3)
                dot(d, 698, 265, SX + 4 * CS + 16, 265, tt, PURPLE)
            elif kind == "smem_tma_bad":
                arrow(d, SX + 4 * CS + 16, 285, 698, 285, ROSE, width=3)
                dot(d, SX + 4 * CS + 16, 285, 698, 285, tt, ROSE)
            elif kind == "smem_tma":
                arrow(d, SX + 4 * CS + 16, 285, 698, 285, PURPLE, width=3)
                dot(d, SX + 4 * CS + 16, 285, 698, 285, tt, PURPLE)
            elif kind == "tma_gmem":
                arrow(d, 816, 150, 816, 188, GREEN, width=2.5)
                dot(d, 816, 152, 816, 186, tt, GREEN)
            elif kind == "thr_smem":
                arrow(d, 250, 265, SX - 16, 265, BLUE, width=3)
                dot(d, 250, 265, SX - 16, 265, tt, BLUE)
            elif kind == "smem_thr":
                arrow(d, SX - 16, 285, 250, 285, GREEN, width=3)
                dot(d, SX - 16, 285, 250, 285, tt, GREEN)
            elif kind == "wait":
                arrow(d, SX - 16, 400, 200, 345, AMBER, width=2.5)
        if hazard:
            hz = ["X: no fence"] + wrap("→ may read stale data", 13, 98, bold=True)
            for i, ln in enumerate(hz):
                text(d, 594, 296 + i * 16, ln, size=13, bold=True, fill=ROSE, anchor="lt", max_w=98)
        if fence > 0:
            fx = 636
            line(d, fx, 150, fx, lerp(150, 330, fence), AMBER, width=6)
            if fence > 0.95:
                text(d, 592, 366, "fence.proxy.async", size=12, bold=True, fill=AMBER, anchor="lt", mono=True)
                text(d, 592, 382, ".shared::cta", size=12, fill=AMBER, anchor="lt", mono=True)
        if order:
            parts = ["st.shared", "fence.proxy.async", "bar.sync", "cp.async.bulk store"]
            x = 28
            text(d, 28, 352, "Correct order", size=12, fill=MUTED)
            y = 372
            for i, p in enumerate(parts):
                active = i <= order
                w_ = text_width(p, 12, mono=True) + 16
                if x + w_ > 330:
                    x, y = 28, y + 28
                rbox(d, x, y, w_, 22, AMBER_BG if active else CARD_DIM, AMBER if active else BORDER, radius=5, width=1)
                text(d, x + w_ / 2, y + 11, p, size=12, fill=TEXT if active else SUBTLE, anchor="mm", mono=True)
                x += w_ + 6
        if sub:
            text(d, 28, 462, sub, size=12, fill=MUTED, anchor="lb")
        legend(d, [(PURPLE, "async write"), (BLUE, "generic write"), (EMPTY, "empty / read")], 560, 82, size=12, gap=10)
        caption(d, cap, step, 7)
        return img

    def cells_of(n, col, base=None):
        base = base or [(EMPTY, BORDER)] * 16
        return [((col, TEXT) if i < n else base[i]) for i in range(16)]

    frames = []
    allp = [(PURPLE, TEXT)] * 16
    allg = [(BLUE, TEXT)] * 16
    empty = [(EMPTY, BORDER)] * 16
    for i in range(6):
        t = i / 5
        frames.append((frame(1, t, "① One thread issues cp.async.bulk.tensor (TMA load). It uses mbarrier.arrive.expect_tx to register the 1024B that the barrier must wait for.",
                             empty, 1024, 0, [("gmem_tma", t)], thr="expect_tx(1024)"), 160))
    for i in range(10):
        t = (i + 1) / 10
        n = round(16 * t)
        frames.append((frame(2, t, "② The async proxy (TMA) writes the tile to SMEM. The mbarrier pending tx count drops by the bytes that arrive (complete_tx).",
                             cells_of(n, PURPLE), 1024 - 64 * n, 0, [("tma_smem", (i % 4) / 3)], thr="try_wait.parity"), 150))
    for i in range(4):
        t = i / 3
        frames.append((frame(3, t, "③ When tx reaches 0, the mbarrier phase flips. A thread that waits with try_wait.parity sees the TMA write. This direction needs no separate fence.",
                             allp, 0, 1 if t > 0.5 else 0, [("wait", 0)], thr="try_wait → true"), 300))
    for i in range(8):
        t = (i + 1) / 8
        n = round(16 * t)
        frames.append((frame(4, t, "④ A thread (generic proxy) reads with ld.shared. It then writes the epilogue result to the same tile with st.shared.",
                             [((GEN, TEXT) if j < n else (PURPLE, TEXT)) for j in range(16)], 0, 1, [("thr_smem", (i % 4) / 3)], thr="st.shared ×16"), 150))
    for i in range(4):
        t = (i + 1) / 4
        frames.append((frame(5, t, "⑤ Wrong code: if a TMA store follows st.shared at once, the async proxy may not see the generic write yet.",
                             allg, 0, 1, [("smem_tma_bad", t)], hazard=True, thr="st.shared → TMA store"), 330))
    for i in range(6):
        t = (i + 1) / 6
        frames.append((frame(6, t, "⑥ Correct order: all threads run st.shared, then fence.proxy.async.shared::cta, then bar.sync. Then one thread issues the cp.async.bulk store.",
                             allg, 0, 1, [], fence=min(1, t * 1.6), thr="fence → bar.sync", order=min(3, int(t * 4))), 300))
    for i in range(8):
        t = (i + 1) / 8
        n = round(16 * t)
        frames.append((frame(7, t, "⑦ The async proxy reads SMEM and writes to GMEM. Only after commit_group and wait_group.read finish is it safe to overwrite this SMEM.",
                             [((EMPTY, BORDER) if j < n else (BLUE, TEXT)) for j in range(16)], 0, 1,
                             [("smem_tma", (i % 4) / 3), ("tma_gmem", (i % 4) / 3)], fence=1.0, thr="wait_group.read", sub=None), 200))
    frames.append((frames[-1][0], 1800))
    return frames


# ====================================================================== GIF 03
def build_roofline_gemm_ladder():
    BW = 8.0           # TB/s (B300 HBM vendor peak, EN-CONVENTIONS row 3.1)
    BW_M = 6.7207      # TB/s (measured HBM peak, row 3.5: 6720.7 GB/s)
    P_FP32 = 75.0      # TFLOP/s (B300 FP32 non-tensor vendor value, row 4.2)
    P_TC = 2250.0      # TFLOP/s (B300 BF16 dense vendor value, row 4.4)
    P_TC_M = 1770.6    # TFLOP/s (measured best BF16 GEMM, row 4.4)
    X0, X1, Y0, Y1 = 78, 690, 96, 436
    xmin, xmax, ymin, ymax = 0.1, 1000.0, 0.03, 4000.0

    def px(v):
        return lerp(X0, X1, (math.log10(v) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)))

    def py(v):
        return lerp(Y1, Y0, (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)))

    def ai_tile(bm, bn, b):
        return 2 * bm * bn / ((bm + bn) * b)

    def roof(ai, ceil):
        return min(BW * ai, ceil)

    # (name, short, ai, ceiling, efficiency (illustrative), caption)
    raw = [
        ("naive", 1, 1, 4, P_FP32, 0.10, "① naive: one thread computes one C element with uncoalesced access. The point sits far below the bandwidth roof (low efficiency)."),
        ("coalesced", 1, 1, 4, P_FP32, 0.80, "② coalesced: adjacent lanes read adjacent addresses. AI stays the same, and the point rises straight up toward the bandwidth roof."),
        ("SMEM tiled 32×32", 32, 32, 4, P_FP32, 0.60, "③ SMEM tiling: tiles are reused, so FLOP per DRAM byte goes up. The point moves right (higher AI)."),
        ("1D blocktile", 64, 64, 4, P_FP32, 0.70, "④ 1D blocktile: each thread makes several outputs. Register reuse allows a 64×64 tile, so AI goes higher."),
        ("2D blocktile", 128, 128, 4, P_FP32, 0.75, "⑤ 2D blocktile 128×128: AI passes the FP32 ridge (≈9.4). The kernel is compute-bound and close to the compute roof."),
        ("vectorized", 128, 128, 4, P_FP32, 0.90, "⑥ vectorized (float4) + double buffering: at the same AI, it reaches about 90% of the FP32 roof."),
        ("Tensor Core", 256, 256, 2, P_TC, 0.80, "⑦ Tensor Core (BF16): the roof jumps from FP32 to Tensor Core. The 256×256 tile has AI=128, still left of the ridge (281.25). It needs more reuse (cluster or multicast)."),
    ]
    steps = []
    for name, bm, bn, b, ceil, eff, cap in raw:
        ai = ai_tile(bm, bn, b)
        steps.append((name, ai, roof(ai, ceil) * eff, ceil, cap, roof(ai, ceil)))

    def draw_roof(d, stage):
        # axes
        rbox(d, X0 - 50, Y0 - 14, X1 - X0 + 66, Y1 - Y0 + 56, CARD_DIM, BORDER, radius=8)
        for e in range(-1, 4):
            v = 10.0 ** e
            line(d, px(v), Y0, px(v), Y1, (30, 42, 64), width=1)
            text(d, px(v), Y1 + 6, f"{v:g}", size=11, fill=MUTED, anchor="mt")
        for e in range(-1, 4):
            v = 10.0 ** e
            line(d, X0, py(v), X1, py(v), (30, 42, 64), width=1)
            text(d, X0 - 6, py(v), f"{v:g}", size=11, fill=MUTED, anchor="rm")
        text(d, (X0 + X1) / 2, Y1 + 24, "Arithmetic intensity (FLOP / byte, DRAM)", size=12, fill=MUTED, anchor="mt")
        text(d, X0 - 6, Y0 - 4, "TFLOP/s", size=12, fill=MUTED, anchor="rb")
        r32 = P_FP32 / BW
        rtc = P_TC / BW
        rtc_m = P_TC_M / BW_M
        if stage >= 1:
            end = r32 if stage < 3 else rtc
            line(d, px(xmin), py(BW * xmin), px(end), py(BW * end), BLUE, width=3)
            text(d, px(0.55), py(BW * 0.55) - 12, f"HBM {BW:g} TB/s", size=12, bold=True, fill=BLUE, anchor="rb")
        if stage >= 2:
            line(d, px(r32), py(P_FP32), px(xmax), py(P_FP32), AMBER, width=3)
            text(d, px(xmax) - 4, py(P_FP32) - 4, f"FP32 CUDA core {P_FP32:g} TFLOP/s", size=12, bold=True, fill=AMBER, anchor="rb")
        if stage >= 4:
            line(d, px(rtc), py(P_TC), px(xmax), py(P_TC), GREEN, width=3)
            text(d, px(xmax) - 4, py(P_TC) - 8, f"BF16 Tensor Core {P_TC:g} TFLOP/s", size=12, bold=True, fill=GREEN, anchor="rb")
        if stage >= 5:
            # measured roofs (dashed): 6720.7 GB/s slope and 1770.6 TFLOP/s flat roof
            line(d, px(xmin), py(BW_M * xmin), px(rtc_m), py(BW_M * rtc_m), BLUE, width=2, dash=5)
            line(d, px(rtc_m), py(P_TC_M), px(xmax), py(P_TC_M), GREEN, width=2, dash=5)
            text(d, px(xmax) - 4, py(P_TC_M) + 14, f"measured {P_TC_M:g}", size=10, fill=GREEN, anchor="rt")
            for rv, pv, cv in [(r32, P_FP32, AMBER), (rtc, P_TC, GREEN), (rtc_m, P_TC_M, GREEN)]:
                d.ellipse([(px(rv) - 5) * S, (py(pv) - 5) * S, (px(rv) + 5) * S, (py(pv) + 5) * S], outline=cv, width=2 * S)
            text(d, px(r32) - 8, py(P_FP32) - 8, f"ridge {r32:.1f}", size=11, fill=AMBER, anchor="rb")

    def side(d, cur, tcur):
        rbox(d, 710, 96, 232, 352, CARD_DIM, BORDER, radius=8)
        text(d, 722, 106, "GEMM ladder", size=15, bold=True, fill=TEXT)
        text(d, 722, 128, "AI · TFLOP/s (illustrative)", size=11, fill=MUTED)
        for i, (name, ai, perf, ceil, cap, rf) in enumerate(steps):
            y = 150 + i * 42
            on = i == cur
            done = cur is not None and i <= cur
            rbox(d, 718, y, 216, 36, CARD if on else CARD_DIM, GREEN if (on and ceil == P_TC) else (BLUE if on else BORDER), radius=6, width=1.5)
            text(d, 726, y + 11, name, size=13, bold=on, fill=TEXT if done else SUBTLE, anchor="lm")
            if done:
                text(d, 726, y + 26, f"AI {ai:.2f} · {perf:.2f} TFLOP/s", size=11, fill=MUTED, anchor="lm", mono=True, max_w=200)

    def frame(stage, cur=None, t=1.0, cap="", step=None):
        img, d = new_frame()
        title(d, "Roofline & GEMM Ladder", "Concept chart: each ladder step placed on the B300 roofs (vendor specs, dashed = measured)")
        draw_roof(d, stage)
        if cur is not None:
            pts = [(steps[i][1], steps[i][2]) for i in range(cur)]
            a1, p1 = steps[cur][1], steps[cur][2]
            a0, p0 = pts[-1] if pts else (a1, p1)
            ai_t = 10 ** lerp(math.log10(a0), math.log10(a1), t)
            pf_t = 10 ** lerp(math.log10(p0), math.log10(p1), t)
            allp = pts + [(ai_t, pf_t)]
            for (xa, ya), (xb, yb) in zip(allp[:-1], allp[1:]):
                line(d, px(xa), py(ya), px(xb), py(yb), SUBTLE, width=1.5, dash=4)
            for i, (xa, ya) in enumerate(pts):
                d.ellipse([(px(xa) - 5) * S, (py(ya) - 5) * S, (px(xa) + 5) * S, (py(ya) + 5) * S], fill=MUTED)
                text(d, px(xa) + 8, py(ya) + 8, str(i + 1), size=11, bold=True, fill=MUTED, anchor="lt")
            col = GREEN if cur == 6 else ROSE
            d.ellipse([(px(ai_t) - 8) * S, (py(pf_t) - 8) * S, (px(ai_t) + 8) * S, (py(pf_t) + 8) * S], fill=col, outline=TEXT, width=S)
            text(d, px(ai_t) + 12, py(pf_t) - 10, str(cur + 1), size=13, bold=True, fill=col, anchor="lb")
        side(d, cur, t)
        text(d, 718, 463, "ridge FP32 9.4 · BF16 281.25 FLOP/B", size=10, fill=SUBTLE, anchor="lb", max_w=224)
        text(d, 718, 474, "measured BF16 ridge 263.5 FLOP/B", size=10, fill=SUBTLE, anchor="lb", max_w=224)
        caption(d, cap, step, 7 if step else None)
        return img

    frames = []
    intro = ["Roofline: performance = min(bandwidth × AI, compute roof). Axes first.", "Bandwidth roof: a slope-1 line (HBM 8 TB/s, vendor).",
             "FP32 CUDA-core compute roof: 75 TFLOP/s (vendor).", "The slanted line continues up to the Tensor Core ridge.",
             "Tensor Core (BF16 dense) compute roof: 2250 TFLOP/s (vendor).", "ridge = roof / bandwidth: 281.25 FLOP/B (vendor), 263.5 (measured). Below it, the kernel is memory-bound."]
    for s in range(6):
        frames.append((frame(s, cap=intro[s]), 900))
    for i, st in enumerate(steps):
        for k in range(5):
            frames.append((frame(5, i, (k + 1) / 5, st[4], i + 1), 140 if k < 4 else 850))
    final = frame(5, 6, 1.0, "Summary: the early steps reach the roof (coalescing). The middle steps raise AI (tiling). The last step raises the roof itself (Tensor Core).")
    frames += [(final, 1800), (final, 1800)]
    return frames


# ====================================================================== GIF 04
def idx2crd(idx, shape):
    """CuTe colex: first mode varies fastest; recurses into hierarchical modes."""
    if isinstance(shape, int):
        return idx
    out, rem = [], idx
    for s in shape:
        sz = _size(s)
        out.append(idx2crd(rem % sz, s))
        rem //= sz
    return tuple(out)


def _size(shape):
    return shape if isinstance(shape, int) else math.prod(_size(s) for s in shape)


def _dot(crd, stride):
    if isinstance(crd, int):
        return crd * stride
    return sum(_dot(c, s) for c, s in zip(crd, stride))


def _terms(crd, stride, out=None):
    out = [] if out is None else out
    if isinstance(crd, int):
        out.append((crd, stride))
    else:
        for c, s in zip(crd, stride):
            _terms(c, s, out)
    return out


def _fmt(x):
    return str(x) if isinstance(x, int) else "(" + ",".join(_fmt(i) for i in x) + ")"


def build_cute_layout_mapping():
    layouts = [
        ((4, 2), (2, 8), "Layout A  (4,2):(2,8)", "flat rank-2 layout: stride 8 leaves a gap (padding) between columns (j)", AMBER),
        (((2, 2), 3), ((1, 6), 2), "Layout B  ((2,2),3):((1,6),2)", "hierarchical layout: the first mode 4 is split into (2,2)", PURPLE),
    ]

    def frame(li, k, sub, cap, step):
        shape, stride, name, blurb, col = layouts[li]
        n = _size(shape)
        nrows, ncols = _size(shape[0]), _size(shape[1])
        offs = [_dot(idx2crd(i, shape), stride) for i in range(n)]
        span = max(offs) + 1
        img, d = new_frame()
        title(d, "CuTe Layout: 1D index → coordinate → memory offset", "idx → colex coordinate → Σ(coord × stride).  Every number is computed in code")
        rbox(d, 28, 74, 904, 26, CARD_DIM, col, radius=6)
        text(d, 40, 87, f"{name}   ·   size = {n}   ·   cosize = {span}", size=15, bold=True, fill=col, anchor="lm", mono=True)
        # 2D grid
        GX, GY, CW, CH = 70, 148, 84, 50
        text(d, GX, GY - 30, "2D grid: i = row, j = column. Cell = offset", size=12, fill=MUTED, anchor="lb")
        for j in range(ncols):
            text(d, GX + j * CW + CW / 2, GY - 8, f"j={j}", size=12, fill=MUTED, anchor="mb")
        for i in range(nrows):
            text(d, GX - 8, GY + i * CH + CH / 2, f"i={i}", size=12, fill=MUTED, anchor="rm")
        visited = set(range(k)) | ({k} if sub >= 1 else set())

        def cell(r, c):
            idx = r + nrows * c
            if idx == k and sub >= 0:
                return (col, TEXT, str(offs[idx]) if sub >= 1 else f"#{idx}", BG)
            if idx in visited:
                return (CARD, BORDER, str(offs[idx]), TEXT)
            return (CARD_DIM, BORDER, f"#{idx}", SUBTLE)

        grid(d, GX, GY, ncols, nrows, CW, CH, cell, gap=3)
        # formulas
        crd = idx2crd(k, shape)
        flat = (k % nrows, k // nrows)
        FX, FY = 330, 112
        rbox(d, FX, FY, 600, 240, CARD_DIM, BORDER, radius=8)
        text(d, FX + 14, FY + 12, f"① 1D index         idx = {k}", size=16, fill=TEXT, mono=True)
        if li == 0:
            c_txt = f"② colex coordinate       ({k} % {nrows}, {k} // {nrows}) = {_fmt(crd)}"
        else:
            c_txt = f"② colex coordinate       ({k}%{nrows}, {k}//{nrows}) = {_fmt(flat)} → {_fmt(crd)}"
        text(d, FX + 14, FY + 44, c_txt, size=16, fill=TEXT if sub >= 0 else SUBTLE, mono=True)
        if sub >= 1:
            terms = _terms(crd, stride)
            expr = " + ".join(f"{c}×{s}" for c, s in terms)
            text(d, FX + 14, FY + 76, f"③ dot(coord, stride) = {expr}", size=16, fill=TEXT, mono=True)
            text(d, FX + 14, FY + 108, f"④ offset           = {offs[k]}", size=20, bold=True, fill=col, mono=True)
        text(d, FX + 14, FY + 160, f"shape  = {_fmt(shape)}", size=14, fill=MUTED, mono=True)
        text(d, FX + 14, FY + 184, f"stride = {_fmt(stride)}", size=14, fill=MUTED, mono=True)
        text(d, FX + 14, FY + 210, "colex: the leftmost mode changes fastest (column-major order)", size=13, fill=MUTED)
        # offset strip
        SX0, SY0 = 40, 392
        cw = min(50, 880 / span)
        text(d, SX0, SY0 - 8, "memory offset strip (in elements)", size=12, fill=MUTED, anchor="lb")
        for o in range(span):
            who = [i for i, v in enumerate(offs) if v == o]
            vis = [i for i in who if i in visited]
            cur = k in who and sub >= 1
            fillc = col if cur else (CARD if vis else CARD_DIM)
            x = SX0 + o * cw
            d.rectangle([x * S, SY0 * S, (x + cw) * S - 1, (SY0 + 34) * S - 1], fill=fillc, outline=BORDER, width=S)
            text(d, x + cw / 2, SY0 + 17, str(vis[0]) if vis else "", size=13, bold=cur, fill=BG if cur else TEXT, anchor="mm")
            text(d, x + cw / 2, SY0 + 44, str(o), size=11, fill=col if cur else MUTED, anchor="mt")
        caption(d, cap, step, None)
        return img

    frames = []
    for li in range(2):
        shape, stride, name, _, _ = layouts[li]
        n = _size(shape)
        intro = f"{name}: visit idx 0..{n - 1} in order. Each idx becomes a coordinate in colex order, and its dot product with the stride is the offset."
        frames.append((frame(li, 0, -1, intro, None), 1100))
        for k in range(n):
            crd = idx2crd(k, shape)
            terms = _terms(crd, stride)
            c1 = f"idx {k} → coordinate {_fmt(crd)}: split from the leftmost mode using remainder (%) and quotient (//)."
            c2 = f"offset = " + " + ".join(f"{c}×{s}" for c, s in terms) + f" = {_dot(crd, stride)}  (idx {k} maps to memory cell {_dot(crd, stride)})."
            frames.append((frame(li, k, 0, c1, None), 420))
            frames.append((frame(li, k, 1, c2, None), 650))
        end = (frame(li, n - 1, 1, "All idx visited: " + ("offsets sit only on even cells (stride 2), and columns (j) are 8 apart. This is a non-compact layout with gaps."
               if li == 0 else "offsets 0..11 each appear exactly once. This is a compact (bijective) layout, only the order is changed."), None))
        frames.append((end, 1800))
    return frames


# ====================================================================== GIF 05
def swizzle_apply(offset, B, M, Sh):
    """Exact cute::Swizzle<B,M,S>::apply: offset ^ ((offset & yyy_msk) >> S) (S>=0)."""
    bit_msk = (1 << B) - 1
    yyy = bit_msk << (M + max(0, Sh))
    return offset ^ ((offset & yyy) >> Sh) if Sh >= 0 else offset ^ ((offset & yyy) << -Sh)


def build_smem_swizzle_banks():
    B_, M_, S_ = 3, 3, 3      # Swizzle<3,3,3> on fp16 element offsets: 8 rows x 64 halfs (=128B)
    ROW_ELEMS, CHUNK_ELEMS = 64, 8

    def phys(r, k, swz):
        off = r * ROW_ELEMS + k * CHUNK_ELEMS
        return swizzle_apply(off, B_, M_, S_) if swz else off

    def banks_of(r, k, swz):
        byte = 2 * phys(r, k, swz)
        return [(byte // 4 + i) % 32 for i in range(4)]       # 16B access = 4 banks

    rc = [BLUE, GREEN, AMBER, PURPLE, ROSE, CYAN, (244, 114, 182), (163, 230, 53)]
    TX, TY, CW, CH = 64, 140, 36, 30
    HX, HB, BW_, UNIT = 372, 318, 16.5, 20

    def frame(swz, k, nrows, cap, step, head):
        img, d = new_frame()
        title(d, "Shared-memory banks & XOR Swizzle", "fp16 tile, 8 rows × 128B · one ldmatrix phase = 8 rows × 16B · bank = 4B wide × 32")
        col = GREEN if swz else ROSE
        rbox(d, 28, 74, 904, 26, CARD_DIM, col, radius=6)
        text(d, 40, 87, head, size=15, bold=True, fill=col, anchor="lm", mono=True)
        # tile
        text(d, TX, TY - 28, "SMEM layout: cell = 16B chunk (4 banks)", size=12, fill=MUTED, anchor="lb")
        for p in range(8):
            text(d, TX + p * CW + CW / 2, TY - 6, f"b{4 * p}-{4 * p + 3}", size=9, fill=MUTED, anchor="mb")
        for r in range(8):
            text(d, TX - 8, TY + r * CH + CH / 2, f"row{r}", size=11, fill=MUTED, anchor="rm")
        cellmap = {}
        for r in range(8):
            for kk in range(8):
                pc = (phys(r, kk, swz) // CHUNK_ELEMS) % 8
                cellmap[(r, pc)] = (kk, r)

        def cell(r, pc):
            kk = cellmap[(r, pc)][0]
            if kk == k:
                if r < nrows:
                    return (rc[r], TEXT, f"k{kk}", BG)
                return (CARD, rc[r], f"k{kk}", rc[r])
            return (CARD_DIM, BORDER, f"k{kk}", SUBTLE)

        grid(d, TX, TY, 8, 8, CW, CH, cell, gap=0)
        text(d, TX, TY + 8 * CH + 8, f"logical column read = chunk k{k} (all 8 rows)", size=12, fill=TEXT)
        # histogram
        cnt = [0] * 32
        for r in range(nrows):
            for b in banks_of(r, k, swz):
                cnt[b] += 1
        text(d, HX, TY - 28, "simultaneous requests per bank (one phase)", size=12, fill=MUTED, anchor="lb")
        d.line([HX * S, HB * S, (HX + 32 * (BW_ + 1)) * S, HB * S], fill=BORDER, width=S)
        order = [[] for _ in range(32)]
        for r in range(nrows):
            for b in banks_of(r, k, swz):
                order[b].append(r)
        for b in range(32):
            x = HX + b * (BW_ + 1)
            for lvl, r in enumerate(order[b]):
                d.rectangle([x * S, (HB - (lvl + 1) * UNIT) * S + 2, (x + BW_) * S - 1, (HB - lvl * UNIT) * S - 2], fill=rc[r])
            if b % 4 == 0:
                text(d, x + 2, HB + 4, str(b), size=10, fill=MUTED, anchor="lt")
        text(d, HX + 32 * (BW_ + 1) - 2, HB + 4, "bank #", size=10, fill=MUTED, anchor="rt")
        deg = max(cnt) if nrows else 0
        dc = GREEN if deg <= 1 else ROSE
        stat_box(d, 372, 352, 170, 80, "max bank conflict", f"{deg}-way" if deg else "-", dc)
        stat_box(d, 556, 352, 170, 80, "wavefronts (phase)", str(max(deg, 1)) if deg else "-", dc)
        # bit view
        r_demo = min(nrows, 8) - 1 if nrows else 0
        off = r_demo * ROW_ELEMS + k * CHUNK_ELEMS
        so = swizzle_apply(off, B_, M_, S_)
        shown = so if swz else off
        bx, by = 742, 352
        rbox(d, bx, by, 190, 80, CARD_DIM, BORDER, radius=8)
        text(d, bx + 95, by + 8, f"row{r_demo}, k{k}  offset bits", size=11, fill=MUTED, anchor="mt")
        text(d, bx + 95, by + 28, f"in : {off:09b}", size=14, fill=TEXT, anchor="mt", mono=True)
        text(d, bx + 95, by + 50, f"out: {shown:09b}", size=14, fill=col, anchor="mt", mono=True)
        text(d, bx + 95, by + 68, "yyy=bit8-6  zzz=bit5-3", size=10, fill=SUBTLE, anchor="mt")
        caption(d, cap, step, None)
        return img

    frames = []
    nosw = "no swizzle: addr = row*128B + k*16B"
    sw = "Swizzle<3,3,3>: off ^ ((off & 0b111000000) >> 3)"
    frames.append((frame(False, 0, 0, "One ldmatrix phase reads 16B chunks from 8 rows at once. The 32 banks (4B each, 128B total) must each serve a different chunk, so the read finishes in 1 cycle.", None, nosw), 1200))
    for n in range(1, 9):
        cap = f"No swizzle: chunk k0 of row{n - 1} maps to banks 0-3. The row stride is exactly 128B, so every row hits the same 4 banks → {n}-way conflict." if n > 1 else \
            "No swizzle: chunk k0 of row0 maps to banks 0-3. The 128B row stride equals one full cycle of the 32 banks."
        frames.append((frame(False, 0, n, cap, None, nosw), 380 if n < 8 else 1600))
    frames.append((frame(False, 0, 8, "8-way conflict: reading 8 rows takes 8 serialized wavefronts. This is the usual bottleneck for column access in a tile.", None, nosw), 1400))
    frames.append((frame(True, 0, 0, "Fix: Swizzle<3,3,3>. XOR the row bits (yyy = bits 8..6) into the chunk bits (zzz = bits 5..3), so chunk' = k ^ row.", None, sw), 1400))
    for n in range(1, 9):
        cap = f"swizzle: logical chunk k0 of row{n - 1} moves to physical chunk {0 ^ (n - 1)} → banks {4 * (n - 1)}-{4 * (n - 1) + 3}. Different banks, so no conflict."
        frames.append((frame(True, 0, n, cap, None, sw), 380 if n < 8 else 1500))
    for k in range(1, 8):
        frames.append((frame(True, k, 8, f"Other columns work the same way. Physical chunk = {k} ^ row is different for every row (XOR is one-to-one over rows), so the access is always 1-way.", None, sw), 650))
    frames.append((frame(True, 7, 8, "Summary: same data and same read pattern, but 8 wavefronts become 1. Writes (cp.async or TMA) must use the same swizzle, or reads will not match.", None, sw), 2000))
    return frames


# ---------------------------------------------------------------- registry / CLI
GIFS = {
    "01_warp_coalescing.gif": build_warp_coalescing,
    "02_ptx_async_proxy.gif": build_ptx_async_proxy,
    "03_roofline_gemm_ladder.gif": build_roofline_gemm_ladder,
    "04_cute_layout_mapping.gif": build_cute_layout_mapping,
    "05_smem_swizzle_banks.gif": build_smem_swizzle_banks,
}


def _merge_part2():
    if (HERE / "gifs_part2.py").exists():
        sys.path.insert(0, str(HERE))
        import gifs_part2  # noqa: E402
        GIFS.update(gifs_part2.GIFS)


def _resolve(names):
    out = []
    for n in names:
        hits = [k for k in GIFS if k == n or k == n + ".gif" or k.split(".")[0] == n or k.startswith(n)]
        if not hits:
            raise SystemExit(f"unknown GIF {n!r}; available: {', '.join(GIFS)}")
        out += [h for h in hits if h not in out]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", metavar="NAME")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    _merge_part2()
    if a.list:
        print("\n".join(sorted(GIFS)))
        return 0
    names = _resolve(a.only) if a.only else sorted(GIFS)
    for name in names:
        frames = GIFS[name]()
        path = Path(a.out) / name
        save_gif(frames, path)
        print(f"{name}: {len(frames)} frames, {path.stat().st_size / 1e3:.0f} KB -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
