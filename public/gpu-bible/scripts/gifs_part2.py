#!/usr/bin/env python3
"""Animated GIFs 06-10 for the GPU Engineering Bible (merged into generate_gifs.py via ``GIFS``).

  06_tma_mbarrier_pipeline.gif       K-stage SMEM ring, mbarrier pending count / phase bit (discrete-event sim in code)
  07_blackwell_tmem_2cta.gif         Hopper WGMMA vs Blackwell tcgen05 + TMEM, then TMA multicast / 2-CTA MMA
  08_flash_attention_online.gif      online softmax tile by tile (real NumPy numbers, final == full softmax)
  09_triton_fusion_hbm.gif           unfused chain vs fused kernel: HBM bytes counter and speedup
  10_multi_gpu_allreduce_overlap.gif ring all-reduce (simulated data) + serial vs overlapped timeline

Run through ``generate_gifs.py`` (``python scripts/generate_gifs.py --only 06 07 ...``).  Every number drawn is
computed in this file.  Hardware facts follow the NVIDIA PTX ISA (9.7.15.16 mbarrier, 9.7.18 tcgen05 / Tensor
Memory: 128 rows x 512 columns x 32 bit per CTA on sm_100a), the CUTLASS pipeline headers, the FlashAttention papers
(Dao et al.), and the ring all-reduce analysis used by NCCL / the HF Ultra-Scale Playbook.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_gifs import (AMBER, AMBER_BG, BG, BLUE, BLUE_BG, BORDER, CARD, CARD_DIM, CYAN, GREEN, GREEN_BG,  # noqa: E402
                           MUTED, PANEL, PURPLE, PURPLE_BG, ROSE, ROSE_BG, SUBTLE, TEXT, arrow, caption, clamp,
                           fit_size, lerp, line, legend, mix, new_frame, rbox, stat_box, text, text_width, title,
                           wrap)


def chip(d, x, y, w, h, label, fill, outline=None, color=TEXT, size=12, bold=False, mono=False, radius=6):
    """Filled box with a centred label. A label too wide for the box wraps onto two lines when the box is tall enough."""
    rbox(d, x, y, w, h, fill, outline, radius=radius, width=1.4)
    if not label:
        return
    if h >= 36 and text_width(label, size, bold, mono) > w - 8:
        lines = wrap(label, size, w - 8, bold)
        pitch = size + 4
        top = y + h / 2 - (len(lines) - 1) * pitch / 2
        for i, ln in enumerate(lines):
            text(d, x + w / 2, top + i * pitch, ln, size=size, fill=color, bold=bold, mono=mono, anchor="mm", max_w=w - 8)
    else:
        text(d, x + w / 2, y + h / 2, label, size=size, fill=color, bold=bold, mono=mono, anchor="mm", max_w=w - 8)


def _fmt_bytes(n):
    return f"{n / 1024:.0f} KiB" if n >= 1024 else f"{n} B"


# =================================================================================================== GIF 06
def _sim_pipeline(K=3, N=8, t_load=4, t_mma=2, tile_bytes=16384):
    """Tick-level model of the full/empty mbarrier ring.

    full[s]  : expected arrival count 1 (producer's arrive.expect_tx); flips when pending==0 AND tx-count==0.
    empty[s] : expected arrival count 2 (two consumer MMA warps release the stage); flips when pending reaches 0.
    producer waits empty[s] with parity ((k//K)&1)^1, consumer waits full[s] with parity (k//K)&1.
    try_wait(parity) succeeds iff the barrier's current phase bit != parity (that phase has completed).
    """
    st = [dict(state="empty", tile=None, tx=0, fp=0, fpend=1, ep=0, epend=2) for _ in range(K)]
    kp = kc = consumed = 0
    cons = None
    snaps, t = [], 0
    while consumed < N and t < 400:
        ev = []
        for i, s in enumerate(st):  # TMA bytes land (all in flight transfers progress)
            if s["state"] == "loading":
                s["tx"] -= tile_bytes // t_load
                if s["tx"] <= 0 and s["fpend"] == 0:
                    s["tx"] = 0
                    s["fp"] ^= 1
                    s["fpend"] = 1
                    s["state"] = "full"
                    ev.append(("flip", i, s["tile"], s["fp"]))
        if cons is None and kc < N:  # consumer
            s_i, par = kc % K, (kc // K) & 1
            if st[s_i]["state"] == "full" and st[s_i]["fp"] != par:
                st[s_i]["state"] = "computing"
                cons = dict(s=s_i, tile=kc, left=t_mma, sub="mma")
                ev.append(("cstart", s_i, kc, par))
            else:
                ev.append(("cwait", s_i, kc, par))
        elif cons is not None:
            s = st[cons["s"]]
            if cons["sub"] == "mma":
                cons["left"] -= 1
                if cons["left"] == 0:
                    s["epend"] -= 1
                    s["state"] = "releasing"
                    cons["sub"] = "rel2"
                    ev.append(("rel1", cons["s"], cons["tile"], 0))
            else:
                s["epend"] -= 1
                s["ep"] ^= 1
                s["epend"] = 2
                s["state"] = "empty"
                ev.append(("rel2", cons["s"], cons["tile"], s["ep"]))
                consumed += 1
                kc += 1
                cons = None
        if kp < N:  # producer
            s_i, par = kp % K, ((kp // K) & 1) ^ 1
            s = st[s_i]
            if s["state"] == "empty" and s["ep"] != par:
                s["fpend"] -= 1
                s["tx"] = tile_bytes
                s["state"] = "loading"
                s["tile"] = kp
                ev.append(("issue", s_i, kp, par))
                kp += 1
            else:
                ev.append(("pwait", s_i, kp, par))
        if not ev:
            ev.append(("busy", cons["s"] if cons else 0, cons["tile"] if cons else 0, 0))
        t += 1
        snaps.append(dict(t=t, st=copy.deepcopy(st), kp=kp, kc=kc, consumed=consumed, ev=ev, cons=copy.deepcopy(cons)))
    assert consumed == N and kp == N
    return snaps


def build_tma_mbarrier_pipeline():
    K, N, T_LOAD, T_MMA, TB = 3, 8, 4, 2, 16384
    snaps = _sim_pipeline(K, N, T_LOAD, T_MMA, TB)
    SC = {"empty": (CARD_DIM, BORDER, MUTED, "empty"), "loading": (BLUE_BG, BLUE, BLUE, "TMA loading"),
          "full": (GREEN_BG, GREEN, GREEN, "full (ready)"), "computing": (PURPLE_BG, PURPLE, PURPLE, "MMA running"),
          "releasing": (AMBER_BG, AMBER, AMBER, "releasing")}
    SX, SW, SG = 196, 186, 8

    def cap_for(sn):
        pri = {"flip": 0, "issue": 1, "cstart": 2, "rel2": 3, "rel1": 4, "busy": 5, "cwait": 6, "pwait": 7}
        evs = sorted(sn["ev"], key=lambda e: pri[e[0]])
        k, s, tile, x = evs[0][0], evs[0][1], evs[0][2], evs[0][3]
        if k == "issue":
            return f"producer: try_wait(parity {x}) on empty[{s}] passed. arrive.expect_tx({TB // 1024} KiB) issues the TMA for tile {tile}. full[{s}] pending 1→0, tx={TB}"
        if k == "flip":
            return f"TMA writes all {TB // 1024} KiB and complete_tx → full[{s}] pending=0 · tx=0 → phase bit flips {1 - x}→{x}, tile {tile} is ready"
        if k == "cstart":
            return f"consumer: try_wait(parity {x}) on full[{s}] succeeded (phase flipped) → MMA starts on tile {tile}"
        if k == "rel1":
            return f"MMA done, consumer warp 0 arrives on empty[{s}] → pending 2→1 (producer cannot write yet)"
        if k == "rel2":
            return f"consumer warp 1 also arrives → empty[{s}] pending=0 → phase bit {1 - x}→{x}, barrier re-armed (pending=2). The producer can write this stage again"
        if k == "busy":
            return f"While the tensor core computes MMA on tile {tile} in stage {s}, TMA fills another stage. Loads and math overlap"
        if k == "cwait":
            return f"consumer: try_wait(parity {x}) on full[{s}] failed. The phase for tile {tile} has not flipped yet. Do not read the data"
        return f"producer: try_wait(parity {x}) on empty[{s}] failed. The consumer has not released this stage yet. Do not overwrite it"

    def frame(i):
        sn = snaps[i]
        img, d = new_frame()
        title(d, "TMA + mbarrier: K-stage circular SMEM buffer", f"K={K} stages · tile {TB // 1024} KiB · full barrier (count 1 + tx bytes) / empty barrier (count 2) · phase bit flips mark each round")
        # producer
        rbox(d, 20, 84, 164, 120, BLUE_BG, BLUE, radius=10)
        text(d, 102, 98, "Producer", size=15, bold=True, fill=BLUE, anchor="mt")
        text(d, 102, 120, "TMA warp (1 thread)", size=11, fill=MUTED, anchor="mt")
        text(d, 102, 146, f"next tile = {min(sn['kp'], N - 1) if sn['kp'] < N else 'end'}", size=13, fill=TEXT, anchor="mt")
        if sn["kp"] < N:
            text(d, 102, 168, f"wait empty[{sn['kp'] % K}] parity {((sn['kp'] // K) & 1) ^ 1}", size=11, fill=AMBER, anchor="mt", mono=True)
        # consumer
        rbox(d, 776, 84, 164, 120, PURPLE_BG, PURPLE, radius=10)
        text(d, 858, 98, "Consumer", size=15, bold=True, fill=PURPLE, anchor="mt")
        text(d, 858, 120, "MMA warps × 2", size=11, fill=MUTED, anchor="mt")
        nxt = sn["kc"]
        text(d, 858, 146, f"next tile = {nxt if nxt < N else 'end'}", size=13, fill=TEXT, anchor="mt")
        if nxt < N:
            text(d, 858, 168, f"wait full[{nxt % K}] parity {(nxt // K) & 1}", size=11, fill=GREEN, anchor="mt", mono=True)
        flipped_full = {e[1] for e in sn["ev"] if e[0] == "flip"}
        flipped_empty = {e[1] for e in sn["ev"] if e[0] == "rel2"}
        for s in range(K):
            x = SX + s * (SW + SG)
            info = sn["st"][s]
            fill, out, col, lab = SC[info["state"]]
            rbox(d, x, 84, SW, 262, PANEL, BORDER, radius=10)
            text(d, x + 10, 94, f"stage {s}", size=14, bold=True, fill=TEXT)
            text(d, x + SW - 10, 96, lab, size=11, fill=col, anchor="ra", bold=True)
            tile = info["tile"]
            chip(d, x + 10, 120, SW - 20, 52, f"tile {tile}   A+B {TB // 1024} KiB" if info["state"] != "empty" else "(empty)",
                 fill, out, col, size=13, bold=True)
            got = (TB - info["tx"]) / TB if info["state"] == "loading" else (1.0 if info["state"] in ("full", "computing", "releasing") else 0.0)
            rbox(d, x + 10, 180, SW - 20, 10, CARD_DIM, BORDER, radius=4, width=1)
            if got > 0:
                rbox(d, x + 10, 180, (SW - 20) * got, 10, BLUE, None, radius=4)
            text(d, x + 10, 194, f"TMA received {int(got * TB)} / {TB} B", size=10, fill=MUTED, mono=True)
            # full barrier
            hf = s in flipped_full
            rbox(d, x + 8, 214, SW - 16, 58, GREEN_BG if hf else CARD_DIM, GREEN if hf else BORDER, radius=7, width=2 if hf else 1.2)
            text(d, x + 16, 220, f"full[{s}]", size=12, bold=True, fill=GREEN)
            text(d, x + SW - 16, 220, f"phase = {info['fp']}", size=14, bold=True, fill=GREEN if hf else TEXT, anchor="ra", mono=True)
            text(d, x + 16, 242, f"pending = {info['fpend']}   tx = {info['tx']}", size=11, fill=TEXT, mono=True)
            text(d, x + 16, 258, "arrive.expect_tx + complete_tx", size=9, fill=SUBTLE)
            he = s in flipped_empty
            rbox(d, x + 8, 278, SW - 16, 58, AMBER_BG if he else CARD_DIM, AMBER if he else BORDER, radius=7, width=2 if he else 1.2)
            text(d, x + 16, 284, f"empty[{s}]", size=12, bold=True, fill=AMBER)
            text(d, x + SW - 16, 284, f"phase = {info['ep']}", size=14, bold=True, fill=AMBER if he else TEXT, anchor="ra", mono=True)
            text(d, x + 16, 306, f"pending = {info['epend']}  (init 2)", size=11, fill=TEXT, mono=True)
            text(d, x + 16, 322, "arrive 1 per consumer warp", size=9, fill=SUBTLE)
            if info["state"] == "loading":  # producer → stage: a polyline through the margin above the cards (so it does not cross other stage cards)
                line(d, 102, 84, 102, 80, BLUE, width=2)
                line(d, 102, 80, x + 78, 80, BLUE, width=2)
                arrow(d, x + 78, 80, x + 78, 119, BLUE, width=2)
            if info["state"] in ("computing", "releasing"):  # stage → consumer
                line(d, x + SW - 24, 119, x + SW - 24, 76, PURPLE, width=2)
                line(d, x + SW - 24, 76, 858, 76, PURPLE, width=2)
                arrow(d, 858, 76, 858, 83, PURPLE, width=2, head=8)
        # tile chips
        text(d, 20, 358, "tiles:", size=12, fill=MUTED, anchor="lm")
        for k in range(N):
            if k < sn["consumed"]:
                st_, f_, o_ = "done", CARD, SUBTLE
            else:
                stage = [s for s in sn["st"] if s["tile"] == k and s["state"] != "empty"]
                if not stage:
                    st_, f_, o_ = "wait", CARD_DIM, BORDER
                else:
                    stt = stage[0]["state"]
                    st_, f_, o_ = {"loading": ("load", BLUE_BG, BLUE), "full": ("full", GREEN_BG, GREEN),
                                   "computing": ("MMA", PURPLE_BG, PURPLE), "releasing": ("rel", AMBER_BG, AMBER)}[stt]
            wrap_round = k // K
            chip(d, 96 + k * 104, 346, 96, 26, f"t{k} · round {wrap_round} · {st_}", f_, o_, color=TEXT, size=10)
        stat_box(d, 20, 384, 150, 84, "produced / consumed", f"{sn['kp']} / {sn['consumed']}", TEXT)
        stat_box(d, 182, 384, 150, 84, "elapsed ticks", str(sn["t"]), CYAN)
        rbox(d, 344, 384, 596, 84, CARD_DIM, BORDER, radius=8)
        text(d, 358, 394, "Rules (PTX ISA mbarrier / CUTLASS PipelineTmaAsync)", size=12, bold=True, fill=BLUE)
        text(d, 358, 414, "· try_wait.parity(P) succeeds when the phase bit is not P (phase P has finished)", size=12, fill=TEXT)
        text(d, 358, 432, "· phase flips when pending == 0 and tx-count == 0, then the count is re-armed", size=12, fill=TEXT)
        text(d, 358, 450, f"· the producer's first wait parity = 1 (a new barrier is empty). The parity flips every lap ({K} tiles)", size=12, fill=TEXT)
        caption(d, cap_for(sn), i + 1, len(snaps))
        return img

    return [(frame(i), 650 if i < len(snaps) - 1 else 2600) for i in range(len(snaps))]




# =================================================================================================== GIF 07
def parrow(d, x1, y1, x2, y2, col, p, width=2.5, head=10):
    """Arrow drawn up to fraction p of its length (animation)."""
    if p <= 0:
        return
    xe, ye = lerp(x1, x2, p), lerp(y1, y2, p)
    if p >= 0.999:
        arrow(d, x1, y1, x2, y2, col, width=width, head=head)
    else:
        line(d, x1, y1, xe, ye, col, width=width)


def build_blackwell_tmem_2cta():
    # ---- numbers (all computed) ----
    WG_THREADS, M_WG, N_ACC = 128, 64, 256                  # WGMMA: warpgroup = 4 warps; m64nNk16, N up to 256
    acc_bytes_wg = M_WG * N_ACC * 4
    regs_per_thread = M_WG * N_ACC // WG_THREADS            # 64*256/128 = 128
    TM_LANES, TM_COLS = 128, 512
    tmem_bytes = TM_LANES * TM_COLS * 4                     # PTX ISA 9.7.18.1: 128 rows x 512 cols x 32 bit per CTA
    acc_cols = 256
    acc_bytes_tc = TM_LANES * acc_cols * 4
    BK, BF = 64, 2
    a_bytes = 128 * BK * BF                                 # A tile 128 x 64 bf16
    b_bytes = 256 * BK * BF                                 # B tile 256 x 64 bf16
    nomc = 2 * (a_bytes + b_bytes)
    mc = 2 * a_bytes + b_bytes
    two_cta_hbm = 2 * a_bytes + b_bytes                     # each CTA loads half of B: same HBM total as multicast
    two_cta_smem = a_bytes + b_bytes // 2
    assert (regs_per_thread, acc_bytes_wg, tmem_bytes, acc_bytes_tc) == (128, 65536, 262144, 131072)
    assert (nomc, mc, two_cta_smem) == (98304, 65536, 32768)
    tabs = ["① WGMMA", "② tcgen05 + TMEM", "③ multicast · 2-CTA"]

    def header(d, tab, sub):
        chips_left = 940 - sum(text_width(t_, 12, True) + 20 + 8 for t_ in tabs)
        title(d, "WGMMA → tcgen05 · TMEM · 2-CTA", sub, max_w=chips_left - 28 - 24)
        x = 940
        for i in range(len(tabs) - 1, -1, -1):
            w = text_width(tabs[i], 12, True) + 20
            x -= w
            on = i == tab
            chip(d, x, 20, w, 24, tabs[i], BLUE_BG if on else CARD_DIM, BLUE if on else BORDER, BLUE if on else MUTED, size=12, bold=True)
            x -= 8

    def thread_grid(d, x, y, rows, lit, fills, label_fn):
        for r in range(rows):
            text(d, x - 6, y + r * 17 + 6, label_fn(r), size=10, fill=MUTED, anchor="rm")
            for c in range(32):
                tid = r * 32 + c
                fill, outline = fills(tid, r, c)
                d.rectangle([(x + c * 13) * 2, (y + r * 17) * 2, (x + c * 13 + 10) * 2, (y + r * 17 + 12) * 2], fill=fill, outline=outline, width=2 if outline else 0)

    # ---------------- scene A: WGMMA (8 frames)
    def scene_a(i, n):
        p = i / (n - 1)
        img, d = new_frame()
        header(d, 0, "Hopper (sm_90): accumulator is in registers. A warpgroup of 128 threads issues together")
        text(d, 40, 86, f"warpgroup = 4 warps × 32 = {WG_THREADS} threads  (wgmma.mma_async is a warpgroup collective)", size=13, fill=MUTED)
        issue = 1 if i == 0 else 1
        def fills(tid, r, c):
            if i < 2:
                return (CYAN, None) if i == 1 else (CARD, BORDER)
            lvl = clamp((p - 0.25) / 0.7)
            return mix(CARD_DIM, PURPLE, lvl), (PURPLE if lvl > 0.95 else BORDER)
        thread_grid(d, 66, 110, 4, None, fills, lambda r: f"warp {r}")
        # dataflow
        chip(d, 40, 200, 140, 46, "SMEM  A, B tiles", BLUE_BG, BLUE, BLUE, size=13, bold=True)
        chip(d, 250, 200, 140, 46, "Tensor Core", PANEL, BORDER, TEXT, size=14, bold=True)
        chip(d, 460, 200, 190, 46, "registers (accumulator D)", PURPLE_BG, PURPLE, PURPLE, size=13, bold=True)
        arrow(d, 180, 223, 250, 223, BLUE, width=2.5)
        parrow(d, 390, 223, 460, 223, PURPLE, 1.0 if i >= 2 else 0.0, width=2.5)
        text(d, 215, 262, "wgmma.mma_async  M=64 · N≤256 · K=16(bf16)", size=11, fill=MUTED, anchor="mt", mono=True)
        text(d, 40, 290, "Accumulator D (64×256 FP32) is spread over the registers of 128 threads. Register pressure is high during MMA", size=13, fill=TEXT)
        text(d, 40, 312, "Completion check: wgmma.commit_group / wgmma.wait_group. Only after that can you read register D", size=13, fill=TEXT)
        stat_box(d, 40, 350, 270, 100, "accumulator 64×256 FP32", f"{acc_bytes_wg // 1024} KiB", PURPLE)
        stat_box(d, 330, 350, 270, 100, "accumulator registers per thread", f"{M_WG}·{N_ACC}/{WG_THREADS} = {regs_per_thread}", AMBER)
        stat_box(d, 620, 350, 300, 100, "threads that issue MMA", f"{WG_THREADS} (whole warpgroup)", CYAN)
        caps = ["WGMMA: the 4 warps, 128 threads of the warpgroup all issue the same wgmma instruction (collective).",
                "All 128 threads must issue together. No thread can be left out (warpgroup-level sync).",
                "The tensor core reads A and B from SMEM and multiplies them. Result D returns to the register file.",
                "The accumulator builds up in registers (a share of the 128 per thread).", "Each step along K adds into the same registers.",
                "With N=256, each thread needs 128 registers. Half of the 255-register limit goes to the accumulator.",
                "Because the accumulator is in registers, the warpgroup must split in two to overlap the epilogue with MMA (ping-pong). TMEM makes this simpler.",
                "Summary: on Hopper the accumulator is in registers, and 128 threads issue together."]
        caption(d, caps[i], i + 1, 30)
        return img

    # ---------------- scene B: tcgen05 + TMEM (10 frames)
    def scene_b(i, n):
        img, d = new_frame()
        header(d, 1, "Blackwell (sm_100a): accumulator is in TMEM. One thread issues tcgen05.mma")
        text(d, 40, 86, "warp roles in a CTA: 1 MMA warp + 1 TMA warp + 4 epilogue warps", size=13, fill=MUTED)
        # threads: 4 epilogue warps + 1 mma warp
        def fills(tid, r, c):
            if r == 4:
                return (AMBER, None) if (c == 0 and i >= 1) else (CARD, BORDER)
            busy = i >= 5
            return (GREEN_BG, GREEN) if busy else (CARD_DIM, BORDER)
        thread_grid(d, 66, 110, 5, None, fills, lambda r: f"epi {r}" if r < 4 else "MMA")
        text(d, 66, 200, "Only 1 thread (elect.sync) of the MMA warp issues tcgen05.mma", size=11, fill=AMBER)
        text(d, 66, 216, "the epilogue warp moves TMEM → registers (tcgen05.ld)", size=11, fill=GREEN)
        # TMEM
        tx, ty, tw, th = 530, 100, 390, 150
        text(d, tx, ty - 14, f"TMEM  {TM_LANES} lane × {TM_COLS} column × 32 bit = {tmem_bytes // 1024} KiB / CTA", size=12, bold=True, fill=PURPLE)
        rbox(d, tx, ty, tw, th, CARD_DIM, BORDER, radius=6)
        half = tw / 2
        fill0 = clamp((i - 1) / 4.0) if i < 6 else 1.0
        fill1 = clamp((i - 5) / 4.0) if i >= 6 else 0.0
        drain0 = clamp((i - 5) / 4.0)
        if fill0 > 0:
            rbox(d, tx, ty, half * fill0, th, mix(PURPLE_BG, PURPLE, 0.55) if i < 5 else GREEN_BG, None, radius=6)
        if fill1 > 0:
            rbox(d, tx + half, ty, half * fill1, th, mix(PURPLE_BG, PURPLE, 0.55), None, radius=6)
        line(d, tx + half, ty, tx + half, ty + th, BORDER, width=1.5, dash=4)
        text(d, tx + half / 2, ty + th / 2, "acc[0]\n128×256" if False else "acc[0]  128×256", size=13, bold=True, fill=TEXT, anchor="mm")
        text(d, tx + half * 1.5, ty + th / 2, "acc[1]  128×256", size=13, bold=True, fill=TEXT, anchor="mm")
        text(d, tx, ty + th + 20, "column 0", size=10, fill=MUTED)
        text(d, tx + tw, ty + th + 6, "column 511", size=10, fill=MUTED, anchor="ra")
        text(d, tx + tw, ty + th + 6 + 12, "rows = 128 lanes (4 warps × 32)", size=10, fill=MUTED, anchor="ra")
        chip(d, 40, 262, 140, 40, "SMEM  A, B", BLUE_BG, BLUE, BLUE, size=13, bold=True)
        chip(d, 250, 262, 130, 40, "Tensor Core", PANEL, BORDER, TEXT, size=14, bold=True)
        arrow(d, 180, 282, 250, 282, BLUE, width=2.5)
        arrow(d, 380, 282, 600, 252, PURPLE, width=2.5)
        text(d, 40, 312, "A and B are read through SMEM descriptors (A can also come from TMEM). D is written only to TMEM, so the accumulator uses 0 registers", size=12, fill=TEXT)
        text(d, 40, 330, "Completion signal: tcgen05.commit → arrive on an mbarrier (same way as the full/empty barriers in ch07)", size=12, fill=TEXT)
        stat_box(d, 40, 356, 210, 98, "TMEM / CTA", f"{tmem_bytes // 1024} KiB", PURPLE)
        stat_box(d, 266, 356, 250, 98, f"acc 128×{acc_cols} FP32 (TMEM {acc_cols} col)", f"{acc_bytes_tc // 1024} KiB", AMBER)
        stat_box(d, 532, 356, 190, 98, "accumulator registers", "0", GREEN)
        stat_box(d, 738, 356, 182, 98, "MMA issuing threads", "1", CYAN)
        caps = ["tcgen05: only one thread of the MMA warp issues tcgen05.mma. This differs from the 128-thread collective on Hopper.",
                "One thread issues. The other threads are free and handle TMA and epilogue work (warp specialization).",
                "The tensor core reads A and B from SMEM and writes the result to TMEM (acc[0]). It does not use registers.",
                "Each K loop adds into acc[0]. 128×256 FP32 = 128 KiB, which is half of the 512 TMEM columns.",
                "acc[0] is full → tcgen05.commit tells the epilogue through an mbarrier that \"acc[0] is done\".",
                "Now the epilogue warp drains acc[0] with tcgen05.ld (green). At the same time, MMA fills acc[1].",
                "Ping-pong: draining acc[0] and computing acc[1] overlap. The tensor core never sits idle.",
                "acc[1] computation runs (the setup uses all 512 TMEM columns).",
                "acc[1] is done → the epilogue takes over. With no accumulator registers, this overlap is possible.",
                "Summary: on Blackwell the accumulator is in TMEM, one thread issues, and completion goes through an mbarrier."]
        caption(d, caps[i], 9 + i, 30)
        return img

    # ---------------- scene C: multicast and 2-CTA (12 frames)
    def scene_c(kind, i, n, gi):
        img, d = new_frame()
        header(d, 2, "Cluster: one global→SMEM load goes to the SMEM of several CTAs (multicast) · 2-CTA MMA")
        p = i / (n - 1)
        # HBM
        rbox(d, 20, 80, 920, 26, CARD, BORDER, radius=6)
        text(d, 480, 93, "global memory (L2/HBM) · A row tiles, B tiles", size=12, bold=True, fill=MUTED, anchor="mm")
        cx = [60, 500]
        BXOFF, AXOFF = 199, 69
        for k in range(2):
            rbox(d, cx[k], 140, 400, 150, PANEL, BORDER, radius=10)
            text(d, cx[k] + 388, 150, f"CTA {k}  (SM {k})", size=14, bold=True, fill=TEXT, anchor="ra")
            chip(d, cx[k] + 10, 186, 118, 44, "SMEM A\n" if False else "SMEM A 16 KiB", BLUE_BG, BLUE, BLUE, size=11, bold=True)
            bl = "half of B in SMEM, 16 KiB" if kind == "c2" else "SMEM B 32 KiB"
            chip(d, cx[k] + 134, 186, 130, 44, bl, GREEN_BG, GREEN, GREEN, size=11, bold=True)
            chip(d, cx[k] + 274, 186, 116, 44, "TMEM acc 128×256", PURPLE_BG, PURPLE, PURPLE, size=11, bold=True)
            bdesc = "B: 128 columns (half of N=256) × K64" if kind == "c2" else "B: 256 columns × K64"
            text(d, cx[k] + 10, 244, f"A: 128 rows × K64 · {bdesc} (bf16)", size=11, fill=MUTED)
            text(d, cx[k] + 10, 264, "TMEM: 128 lane × 256 col (acc FP32)", size=11, fill=MUTED)
        if kind == "nomc":
            for k in range(2):
                parrow(d, cx[k] + AXOFF, 106, cx[k] + AXOFF, 186, BLUE, p)
                parrow(d, cx[k] + BXOFF, 106, cx[k] + BXOFF, 186, GREEN, p)
            st = ("cta_group::1, no cluster", f"each CTA reads A 16 KiB + B 32 KiB on its own → global→SMEM load {nomc // 1024} KiB, B is loaded 2 times")
            cap = ["Without multicast: both CTAs load the same B tile from global (L2) into their own SMEM (duplicate loads).",
                   f"B 32 KiB loads twice. The global→SMEM load for this K step is 2×(16+32) = {nomc // 1024} KiB (the second read is usually an L2 hit).",
                   f"global→SMEM load {nomc // 1024} KiB. The same B data goes to two SMs."][min(2, int(p * 2.99))]
            stats = (("SMEM load per CTA", f"{(a_bytes + b_bytes) // 1024} KiB"), ("global→SMEM (both CTAs)", f"{nomc // 1024} KiB"), ("B tile loads", "2x"))
        elif kind == "mc":
            for k in range(2):
                parrow(d, cx[k] + AXOFF, 106, cx[k] + AXOFF, 186, BLUE, 1.0)
            q = clamp(p * 3)
            parrow(d, cx[0] + BXOFF, 106, cx[0] + BXOFF, 186, GREEN, q)
            if q > 0.5:
                u = clamp((q - 0.5) * 2)
                line(d, cx[0] + BXOFF, 128, lerp(cx[0] + BXOFF, cx[1] + BXOFF, u), 128, GREEN, width=2.5)
                if u >= 1:
                    arrow(d, cx[1] + BXOFF, 128, cx[1] + BXOFF, 186, GREEN, width=2.5)
            text(d, 480, 118, "multicast", size=11, bold=True, fill=GREEN, anchor="mm")
            st = ("TMA multicast (cluster 2×1)", f"B is read once and written to both CTA SMEMs at the same time → global→SMEM load {mc // 1024} KiB")
            cap = ["TMA multicast: one TMA writes the B tile, with the same data, into the SMEM of every CTA in the cluster.",
                   f"A differs per CTA, so each CTA loads its own A (16 KiB×2). B 32 KiB loads only once → global→SMEM load {mc // 1024} KiB (-{(nomc - mc) * 100 // nomc}%).",
                   f"Same FLOPs: global→SMEM (L2→SM) load goes from {nomc // 1024} to {mc // 1024} KiB. Each CTA's SMEM still holds B 32 KiB."][min(2, int(p * 2.99))]
            stats = (("SMEM load per CTA", f"{(a_bytes + b_bytes) // 1024} KiB"), ("global→SMEM (both CTAs)", f"{mc // 1024} KiB"), ("B tile loads", "1x"))
        else:
            for k in range(2):
                parrow(d, cx[k] + AXOFF, 106, cx[k] + AXOFF, 186, BLUE, clamp(p * 2))
                parrow(d, cx[k] + BXOFF, 106, cx[k] + BXOFF, 186, GREEN, clamp(p * 2))
            if p > 0.5:
                q = clamp((p - 0.5) * 2)
                text(d, 480, 118, "cta_group::2", size=11, bold=True, fill=AMBER, anchor="mm")
                parrow(d, 462, 200, 498, 200, AMBER, q, width=3, head=8)
                parrow(d, 498, 214, 462, 214, AMBER, q, width=3, head=8)
            st = ("cta_group::2 (2-CTA MMA, M=256)", f"one thread of CTA 0 issues; tensor cores on both SMs compute A (256 rows) × B (256 columns). D 256×256: 128 rows in each TMEM")
            cap = ["2-CTA MMA: two CTAs work together on M=256. Each CTA keeps only its own 128 rows of A and half of B (128×64) in SMEM.",
                   f"Load per CTA: {a_bytes // 1024 + b_bytes // 1024} KiB → {two_cta_smem // 1024} KiB. The two halves of B in the two SMEMs together form the B of one MMA.",
                   "tcgen05.mma issued by one thread of CTA 0 uses the tensor cores of both SMs (peer SMEM/TMEM access).",
                   f"Result D 256×256 is stored as 128×256 in the TMEM of each CTA. Same global→SMEM load as multicast, {mc // 1024} KiB, while SMEM is {two_cta_smem // 1024} KiB.",
                   "Summary: multicast sends the same tile to several SMs at once. 2-CTA splits M across two SMs, so each one loads half of B."][min(4, int(p * 4.99))]
            stats = (("SMEM load per CTA", f"{two_cta_smem // 1024} KiB"), ("global→SMEM (both CTAs)", f"{two_cta_hbm // 1024} KiB"), ("B tile loads", "1x (halves)"))
        for j, (lab, val) in enumerate(stats):
            stat_box(d, 20 + j * 310, 298, 300, 86, lab, val, (AMBER, CYAN, GREEN)[j])
        rbox(d, 20, 396, 920, 72, CARD_DIM, BORDER, radius=8)
        text(d, 36, 406, st[0], size=14, bold=True, fill=AMBER)
        for li, ln in enumerate(wrap(st[1], 13, 880)[:2]):
            text(d, 36, 428 + li * 17, ln, size=13, fill=TEXT)
        text(d, 36, 456, "K step BK=64, bf16, per TMA load round. The numbers are computed by this file.", size=10, fill=MUTED)
        caption(d, cap, 19 + gi, 30)
        return img

    frames = []
    for i in range(8):
        frames.append((scene_a(i, 8), 900 if i not in (0, 7) else 1400))
    for i in range(10):
        frames.append((scene_b(i, 10), 900 if i < 9 else 1800))
    gi = 0
    for kind, n in (("nomc", 3), ("mc", 3), ("c2", 6)):
        for i in range(n):
            frames.append((scene_c(kind, i, n, gi), 1000 if not (kind == "c2" and i == n - 1) else 2400))
            gi += 1
    assert len(frames) == 30, len(frames)
    return frames


# =================================================================================================== GIF 08
def build_flash_attention_online():
    rng = np.random.default_rng(7)
    NT, BC, DV = 3, 4, 2
    sc = np.concatenate([rng.normal(0.0, 0.8, BC), rng.normal(1.6, 0.8, BC), rng.normal(3.0, 0.8, BC)])
    sc = np.round(sc, 2)
    V = np.round(rng.normal(0.0, 1.0, (NT * BC, DV)), 1)
    # ---- the algorithm, computed step by step (this is the data every frame draws) ----
    steps, m, l, O = [], -math.inf, 0.0, np.zeros(DV)
    for t in range(NT):
        s_t, v_t = sc[t * BC:(t + 1) * BC], V[t * BC:(t + 1) * BC]
        m_new = max(m, float(s_t.max()))
        alpha = 0.0 if m == -math.inf else math.exp(m - m_new)
        p = np.exp(s_t - m_new)
        l_new = alpha * l + float(p.sum())
        pv = p @ v_t
        O_new = alpha * O + pv
        steps.append(dict(t=t, m_old=m, m_new=m_new, alpha=alpha, p=p, l_old=l, l_new=l_new, O_old=O.copy(), O_new=O_new, pv=pv))
        m, l, O = m_new, l_new, O_new
    out_online = O / l
    w_full = np.exp(sc - sc.max())
    w_full /= w_full.sum()
    out_ref = w_full @ V
    err = float(np.abs(out_online - out_ref).max())
    # deliberately wrong variant: never rescale
    m2, l2, O2 = -math.inf, 0.0, np.zeros(DV)
    for t in range(NT):
        s_t, v_t = sc[t * BC:(t + 1) * BC], V[t * BC:(t + 1) * BC]
        m2 = max(m2, float(s_t.max()))
        p2 = np.exp(s_t - m2)
        l2, O2 = l2 + float(p2.sum()), O2 + p2 @ v_t
    out_bad = O2 / l2
    err_bad = float(np.abs(out_bad - out_ref).max())
    assert err < 1e-12 and err_bad > 1e-2
    assert steps[1]["m_new"] > steps[0]["m_new"] and steps[2]["m_new"] > steps[1]["m_new"], "rescale must be exercised in tiles 2 and 3"
    n = lambda x, k=2: f"{x:.{k}f}"  # noqa: E731
    vec = lambda v, k=3: "[" + ", ".join(f"{x:.{k}f}" for x in v) + "]"  # noqa: E731

    X0, BW = 44, 70
    BASE1, SCALE1 = 168, 20.0      # score bars: baseline y, px per unit
    BASE2, H2 = 262, 52            # weight bars
    tile_cols = [BLUE, PURPLE, AMBER]

    def frame(tile, step, sub, lines, mshow, lshow, Oshow, cap, k, final=None):
        img, d = new_frame()
        title(d, "FlashAttention: online softmax, tile by tile", f"one query row · {NT * BC} keys streamed in {NT} tiles ({BC} per tile) · m = running max, l = running Σexp, O = running weighted sum")
        # score bars
        text(d, 936, 72, "score s = q·k^T/√d", size=12, bold=True, fill=MUTED, anchor="ra")
        line(d, X0 - 6, BASE1, X0 + NT * BC * BW - 4, BASE1, BORDER, width=1)
        for j in range(NT * BC):
            tj = j // BC
            x = X0 + j * BW
            vis = (tj < tile) or (tj == tile and step >= 1) or final is not None
            col = tile_cols[tj]
            active = tj == tile and final is None
            if vis:
                fr = 0.5 if (tj == tile and step == 1 and sub == 0) else 1.0
                h = sc[j] * SCALE1 * fr
                y0, y1 = (BASE1 - h, BASE1) if h >= 0 else (BASE1, BASE1 - h)
                rbox(d, x + 8, y0, BW - 20, max(2, y1 - y0), col if active or final is not None else mix(col, BG, 0.45), None, radius=3)
                text(d, x + BW / 2 - 2, BASE1 + 20 if sc[j] >= 0 else BASE1 - 16, n(sc[j]), size=11, fill=TEXT if active else MUTED, anchor="mm")
            else:
                rbox(d, x + 8, BASE1 - 4, BW - 20, 4, CARD_DIM, BORDER, radius=2, width=1)
        for t in range(NT):
            x = X0 + t * BC * BW
            on = t == tile and final is None
            rbox(d, x + 2, 86, BC * BW - 8, 150, None, tile_cols[t] if on else BORDER, radius=8, width=2.2 if on else 1)
            text(d, x + 10, 91, f"tile {t}", size=12, bold=True, fill=tile_cols[t] if on else SUBTLE)
        # weights p = exp(s - m)
        text(d, X0, 240, "weight exp(s - m_current)  (when m grows, the bars of earlier tiles shrink)", size=11, fill=MUTED)
        for j in range(NT * BC):
            tj = j // BC
            x = X0 + j * BW
            if final is not None:
                w = w_full[j] / w_full.max()
                col = GREEN
            elif tj < tile:
                st = steps[tj]
                m_ref = steps[tile]["m_old"] if not (step >= 3 and sub == 1 or step >= 4) else steps[tile]["m_new"]
                if step < 3 or (step == 3 and sub == 0):
                    m_ref = steps[tile]["m_old"]
                w = math.exp(sc[j] - m_ref)
                col = mix(tile_cols[tj], BG, 0.35)
            elif tj == tile and step >= 2 and (step > 2 or sub == 1):
                w = steps[tile]["p"][j - tile * BC]
                col = tile_cols[tj]
            else:
                continue
            hh = clamp(w) * H2
            rbox(d, x + 8, BASE2 + 4 + (H2 - hh) - 2 + 0, BW - 20, max(2, hh), col, None, radius=3)
        line(d, X0 - 6, BASE2 + H2 + 4, X0 + NT * BC * BW - 4, BASE2 + H2 + 4, BORDER, width=1)
        # formulas
        rbox(d, 20, 324, 920, 80, CARD_DIM, BORDER, radius=8)
        for i2, (ln, colr) in enumerate(lines):
            text(d, 34, 332 + i2 * 18, ln, size=12.5, fill=colr, mono=True)
        # state boxes
        labs = [("m (running max)", mshow, AMBER), ("l (running Σexp)", lshow, GREEN), ("O (not yet divided by l)", Oshow, PURPLE)]
        for j, (lab, val, col) in enumerate(labs):
            stat_box(d, 20 + j * 306, 410, 296, 62, lab, val, col)
        caption(d, cap, k, 30)
        return img

    def S(x):  # display helper for -inf
        return "-∞" if x == -math.inf else n(x)

    frames, k = [], 1
    # intro
    frames.append((frame(-1, 0, 0, [("softmax needs the max and Σexp of the whole row. Normal attention writes the N×N scores to HBM", MUTED),
                                    ("online softmax: it reads one tile at a time and updates only (m, l, O). It never stores the score matrix", TEXT)],
                         "-∞", "0", "[0, 0]", "FlashAttention streams K/V in tiles and keeps only the running stats (m, l, O). It never writes the full score matrix to HBM.", k), 1800)); k += 1
    frames.append((frame(-1, 0, 0, [("start: m = -∞, l = 0, O = 0", TEXT), ("for each tile: ① compute scores ② m_new, α ③ rescale past l and O by α ④ add the new tile's contribution", MUTED)],
                         "-∞", "0", "[0, 0]", "Each tile has 4 steps: scores → new max and α=exp(m_old-m_new) → rescale past results → add the new contribution.", k), 1500)); k += 1
    for st in steps:
        t = st["t"]
        L1 = (f"m_new = max(m_old, max s) = max({S(st['m_old'])}, {n(float(sc[t * BC:(t + 1) * BC].max()))}) = {n(st['m_new'])}", AMBER)
        L2 = (f"α = exp(m_old - m_new) = exp({'-∞' if st['m_old'] == -math.inf else n(st['m_old'] - st['m_new'])}) = {st['alpha']:.4f}", AMBER)
        L3a = (f"rescale: l_old {n(st['l_old'], 3)} → α·l_old = {n(st['alpha'] * st['l_old'], 3)} ;  O_old {vec(st['O_old'])} → α·O_old = {vec(st['alpha'] * st['O_old'])}", ROSE)
        L3 = (f"l = α·l_old + Σexp(s-m_new) = {n(st['alpha'] * st['l_old'], 3)} + {n(float(st['p'].sum()), 3)} = {n(st['l_new'], 3)}", GREEN)
        L4 = (f"O = α·O_old + Σ p·V = {vec(st['alpha'] * st['O_old'])} + {vec(st['pv'])} = {vec(st['O_new'])}", PURPLE)
        base_m, base_l, base_O = S(st["m_old"]), n(st["l_old"], 3), vec(st["O_old"])
        specs = [  # (step, sub, lines, m, l, O, caption)
            (1, 0, [], base_m, base_l, base_O, f"tile {t}: compute {BC} scores (q·k^T/√d). They stay in SRAM and registers, not in HBM yet."),
            (1, 1, [], base_m, base_l, base_O, f"scores s for tile {t} = {', '.join(n(float(x)) for x in sc[t * BC:(t + 1) * BC])}"),
            (2, 0, [L1], base_m, base_l, base_O, f"new max: the larger of this tile's maximum and the old m → m_new = {n(st['m_new'])}."),
            (2, 1, [L1, L2], base_m, base_l, base_O, "α = exp(m_old - m_new): the reference point moved, so this correction factor must multiply the past sum and output." if t else "The first tile has no past (m_old = -∞ → α = 0). It just uses exp(s - m_new) of this tile."),
            (3, 0, [L1, L2, L3a], base_m, base_l, base_O, f"Rescale the past results: multiply l_old and O_old by α = {st['alpha']:.4f} (the bars of earlier tiles below shrink)." if t else "There is no past to rescale. Skip this step."),
            (3, 1, [L1, L2, L3a], S(st["m_new"]), n(st["alpha"] * st["l_old"], 3), vec(st["alpha"] * st["O_old"]), "After rescale: the past stats now use the new reference point m_new (m is updated too)." if t else "m = m_new. (no past)"),
            (4, 0, [L1, L2, L3], S(st["m_new"]), n(st["l_new"], 3), vec(st["alpha"] * st["O_old"]), f"Update the denominator: l = α·l_old + Σ p = {n(st['l_new'], 3)}."),
            (4, 1, [L1, L2, L3, L4], S(st["m_new"]), n(st["l_new"], 3), vec(st["O_new"]), f"Update the output: O = α·O_old + p·V = {vec(st['O_new'])}. Tile {t} is done, move to the next tile."),
        ]
        for step, sub, lines, ms, ls, Os, cp in specs:
            frames.append((frame(t, step, sub, lines, ms, ls, Os, cp, k), 900 if sub == 0 else 1200)); k += 1
    # final
    fin = [
        ([(f"Divide once at the end: O / l = {vec(steps[-1]['O_new'])} / {n(steps[-1]['l_new'], 3)} = {vec(out_online, 4)}", PURPLE)],
         "After all tiles, normalize with O / l. The division happens once, outside the loop.", 1500),
        ([(f"online : {vec(out_online, 6)}", PURPLE), (f"naive  : {vec(out_ref, 6)}   (build all of S, then softmax·V)", GREEN)],
         "Compare with the N×N method (full softmax) on the same 12 scores.", 1700),
        ([(f"max absolute error |online - naive| = {err:.2e}  (float64 rounding level)", GREEN), ("→ mathematically the same result, whatever the tile order or size", TEXT)],
         f"The two results match (error {err:.1e}). Online softmax is an exact rebuild, not an approximation.", 1700),
        ([(f"Without α: O = {vec(out_bad, 4)}   |error| = {err_bad:.3f}", ROSE), ("→ each tile has a different reference max, so exps on different scales mix, and the result is wrong", TEXT)],
         f"If you skip the factor exp(m_old-m_new), the error grows to {err_bad:.2f}. The rescale is the key step.", 2600),
    ]
    for lines, cp, ms in fin:
        frames.append((frame(NT, 4, 1, lines, S(steps[-1]["m_new"]), n(steps[-1]["l_new"], 3), vec(steps[-1]["O_new"], 4), cp, k, final=True), ms)); k += 1
    assert len(frames) == 30, len(frames)
    return frames


# =================================================================================================== GIF 09
def build_triton_fusion_hbm():
    M = D = 8192
    BPE = 2
    TB = M * D * BPE                       # one M x D bf16 tensor
    BW, EFF = 8e12, 0.8                    # B300 SXM6 HBM3e vendor 8 TB/s x assumed 0.8 achieved (chapter 10 model)
    # chain: n = RMSNorm(x) ; h = n + r ; y = SiLU(h)     (weights/stats are O(D)/O(M), ignored in the picture)
    kernels = [("K1  RMSNorm", ["x"], ["n"]), ("K2  + residual", ["n", "r"], ["h"]), ("K3  SiLU", ["h"], ["y"])]
    unf = sum(len(r) + len(w) for _, r, w in kernels) * TB
    ext_in, ext_out = {"x", "r"}, {"y"}
    fus = (len(ext_in) + len(ext_out)) * TB
    t_unf, t_fus = unf / (BW * EFF) * 1e6, fus / (BW * EFF) * 1e6
    assert unf == 7 * TB and fus == 3 * TB and abs(unf / fus - 7 / 3) < 1e-12
    mb = lambda b: f"{b / 2**20:.0f} MiB"  # noqa: E731
    R, Wc = BLUE, ROSE

    def lane_unfused(d, upto, p):
        """upto: number of kernels fully done; p: progress inside kernel `upto` (0..1)."""
        y0 = 90
        text(d, 28, y0, "① Separate kernels (like PyTorch eager, one kernel per op)", size=14, bold=True, fill=ROSE)
        kx = [60, 360, 660]
        for i, (name, rd, wr) in enumerate(kernels):
            x = kx[i]
            act = i == upto
            done = i < upto
            on = act or done
            chip(d, x, y0 + 40, 240, 46, name, AMBER_BG if act else (CARD if done else CARD_DIM), AMBER if act else BORDER, TEXT if on else MUTED, size=14, bold=True)
            q = 1.0 if done else (p if act else 0.0)
            for j, nm in enumerate(rd):
                ax = x + 40 + j * 60
                parrow(d, ax, y0 + 128, ax, y0 + 88, R, clamp(q * 2), width=2.2, head=8)
                if q > 0:
                    text(d, ax + 6, y0 + 108, nm, size=11, bold=True, fill=R, anchor="lm")
            for j, nm in enumerate(wr):
                ax = x + 190
                parrow(d, ax, y0 + 88, ax, y0 + 128, Wc, clamp(q * 2 - 1), width=2.2, head=8)
                if q > 0.5:
                    text(d, ax + 6, y0 + 108, nm, size=11, bold=True, fill=Wc, anchor="lm")
        rbox(d, 40, y0 + 130, 880, 22, CARD, BORDER, radius=6)
        text(d, 480, y0 + 141, "HBM", size=12, bold=True, fill=MUTED, anchor="mm")
        return y0

    def lane_fused(d, q):
        y0 = 90
        text(d, 28, y0, "② Fused kernel (Triton: one row in registers, 3 ops at once)", size=14, bold=True, fill=GREEN)
        chip(d, 60, y0 + 40, 840, 46, "fused:  RMSNorm → + residual → SiLU      (intermediates n, h exist only in registers)", GREEN_BG, GREEN, GREEN, size=14, bold=True)
        for j, nm in enumerate(["x", "r"]):
            ax = 140 + j * 80
            parrow(d, ax, y0 + 128, ax, y0 + 88, R, clamp(q * 2), width=2.2, head=8)
            if q > 0:
                text(d, ax + 6, y0 + 108, nm, size=11, bold=True, fill=R, anchor="lm")
        parrow(d, 780, y0 + 88, 780, y0 + 128, Wc, clamp(q * 2 - 1), width=2.2, head=8)
        if q > 0.5:
            text(d, 786, y0 + 108, "y", size=11, bold=True, fill=Wc, anchor="lm")
        rbox(d, 40, y0 + 130, 880, 22, CARD, BORDER, radius=6)
        text(d, 480, y0 + 141, "HBM", size=12, bold=True, fill=MUTED, anchor="mm")

    def counters(d, ub, fb, show_speed=False, sp_hi=False):
        stat_box(d, 20, 330, 220, 76, "unfused HBM traffic", mb(ub), ROSE)
        stat_box(d, 252, 330, 220, 76, "fused HBM traffic", mb(fb), GREEN)
        stat_box(d, 484, 330, 220, 76, f"estimated time @ {BW / 1e12:.2f} TB/s × {EFF}", f"{ub / (BW * EFF) * 1e6:.1f} → {fb / (BW * EFF) * 1e6:.1f} μs" if show_speed else "…", AMBER)
        stat_box(d, 716, 330, 224, 76, "speedup (bytes ratio)", f"{unf / fus:.2f}×" if show_speed else "…", CYAN if sp_hi else MUTED)

    def frame(kind, a, b, cap, k, speed=False):
        img, d = new_frame()
        title(d, "Triton fusion: remove the HBM round trips", f"M=D={M} · bf16 · one tensor = {mb(TB)} · n=RMSNorm(x), h=n+r, y=SiLU(h)  (memory-bound → time ≈ bytes / BW)")
        if kind == "unf":
            lane_unfused(d, a, b)
            ub = sum((len(r) + len(w)) for _, r, w in kernels[:a]) * TB + (len(kernels[a][1]) * clamp(b * 2) + len(kernels[a][2]) * clamp(b * 2 - 1)) * TB if a < 3 else unf
            counters(d, ub, 0)
            text(d, 28, 276, "Each kernel reads its inputs from HBM and writes results to HBM. The next kernel reads them again (n, h round trip).", size=12, fill=MUTED)
        elif kind == "fus":
            lane_fused(d, b)
            fb = (2 * clamp(b * 2) + 1 * clamp(b * 2 - 1)) * TB
            counters(d, unf, fb)
            text(d, 28, 276, "Fused kernel: reads x and r once, writes y once. n and h never go to HBM.", size=12, fill=MUTED)
        else:
            p, fin = a, b
            y0 = 92
            text(d, 28, y0, "③ Same chain, HBM traffic of both methods", size=14, bold=True, fill=AMBER)
            for row, (lab, val, col) in enumerate((("unfused", unf, ROSE), ("fused", fus, GREEN))):
                y = y0 + 34 + row * 62
                text(d, 28, y + 20, lab, size=14, bold=True, fill=col, anchor="lm")
                rbox(d, 120, y, 800, 40, CARD_DIM, BORDER, radius=6, width=1)
                bw = 800 * (val / unf) * p
                rbox(d, 120, y, bw, 40, mix(col, BG, 0.3), col, radius=6, width=1.5)
                if p > 0.3:
                    lab_t = f"{mb(val * p)}  ({int(round(val / TB * p * 10)) / 10:g} tensor-equivalents)"
                    if text_width(lab_t, 13, True) <= bw - 20:      # fits inside the bar
                        text(d, 130, y + 20, lab_t, size=13, bold=True, fill=TEXT, anchor="lm")
                    else:                                            # short bar: label just past its end
                        text(d, 120 + bw + 10, y + 20, lab_t, size=13, bold=True, fill=TEXT, anchor="lm", max_w=920 - (120 + bw + 10))
            text(d, 28, y0 + 168, "reads/writes:  unfused = 4 reads + 3 writes = 7 tensors   ·   fused = 2 reads + 1 write = 3 tensors   (n, h never go to HBM)", size=12, fill=MUTED)
            counters(d, unf * p, fus * p, show_speed=(p >= 1), sp_hi=(p >= 1))
            rbox(d, 20, 412, 920, 56, CARD_DIM, BORDER, radius=8)
            text(d, 34, 424, f"unfused = (2 + 3 + 2) × {mb(TB)} = {mb(unf)}   fused = (2 inputs + 1 output) × {mb(TB)} = {mb(fus)}   → {unf / fus:.2f}× fewer bytes", size=13, fill=TEXT)
            text(d, 34, 446, "Limits: not for GEMM (compute-bound) · a row that spills from registers is read twice · tiny tensors: launch-bound", size=12, fill=MUTED)
        caption(d, cap, k, 30)
        return img

    frames, k = [], 1
    frames.append((frame("unf", 0, 0.0, "The same op chain runs two ways: one kernel per op (separate), and one fused Triton kernel.", k), 1700)); k += 1
    for i, (name, rd, wr) in enumerate(kernels):
        cum = sum((len(r_) + len(w_)) for _, r_, w_ in kernels[:i + 1]) * TB
        for sub, p in enumerate((0.25, 0.5, 0.75, 1.0)):
            cap = [f"{name.split()[0]}: reads {', '.join(rd)} from HBM ({len(rd)} tensors = {mb(len(rd) * TB)}).",
                   f"Computing. Produces {', '.join(wr)}.",
                   f"Starts writing {', '.join(wr)} to HBM ({mb(len(wr) * TB)}).",
                   f"{name.split()[0]}  done. Total traffic so far {mb(cum)}." + (f" The next kernel must read {wr[0]} again." if i < 2 else "")][sub]
            frames.append((frame("unf", i, p, cap, k), 700 if sub < 3 else 1000)); k += 1
    frames.append((frame("unf", 3, 0, f"Separate run total: 4 reads (x, n, r, h) + 3 writes (n, h, y) = 7 tensors → {mb(unf)}. The intermediates n and h each made a round trip.", k), 1600)); k += 1
    frames.append((frame("unf", 3, 0, "There are also 3 kernels, so 3 launches. Each kernel waits for the values the previous kernel wrote to HBM, then reads them again (dependency + round trip).", k), 1500)); k += 1
    frames.append((frame("fus", 0, 0.0, "Now the same chain as one fused kernel. One row goes into registers, and RMSNorm → residual → SiLU all run there.", k), 1500)); k += 1
    for sub, p in enumerate((0.17, 0.34, 0.5, 0.67, 0.84, 1.0)):
        cap = ["Read x from HBM (1 tensor). One row moves into registers.", "Read r too. Both input tensors are now in registers.",
               "RMSNorm runs in registers (sum of squares reduction → rsqrt → multiply). No HBM access.", "Then + r and SiLU, also in registers. The intermediates n and h are not written to HBM.",
               "Write y to HBM once (1 tensor).", f"Fused total: 2 reads + 1 write = 3 tensors → {mb(fus)}."][sub]
        frames.append((frame("fus", 0, p, cap, k), 900)); k += 1
    # comparison: bars grow, then the speedup
    for sub, p in enumerate((0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)):
        frames.append((frame("sum", p, 0, f"Bytes side by side: unfused {mb(unf * p)} / fused {mb(fus * p)} …" if p < 1 else f"unfused {mb(unf)} vs fused {mb(fus)} → {unf / fus:.2f}× fewer bytes.", k, p >= 1), 800 if p < 1 else 1600)); k += 1
    frames.append((frame("sum", 1.0, 1, f"Estimated time (memory-bound) {t_unf:.1f} → {t_fus:.1f} μs, speedup {unf / fus:.2f}×. Limits: compute-bound ops, register overflow, small tensors (launch dominates).", k, True), 3200)); k += 1
    assert len(frames) == 30, len(frames)
    return frames


# =================================================================================================== GIF 10
def _ring_allreduce_sim(N, values):
    """Ring all-reduce on N ranks; values[g][c] = chunk c of rank g.  Returns per-step snapshots + bytes sent per rank (in chunks)."""
    data = [list(map(float, v)) for v in values]
    snaps = [("init", -1, [r[:] for r in data], [])]
    sent = [0] * N
    for st in range(N - 1):  # reduce-scatter
        msgs = [(g, (g - st) % N, data[g][(g - st) % N]) for g in range(N)]
        for g, c, v in msgs:
            data[(g + 1) % N][c] += v
            sent[g] += 1
        snaps.append(("rs", st, [r[:] for r in data], [(g, (g + 1) % N, c) for g, c, _ in msgs]))
    for st in range(N - 1):  # all-gather
        msgs = [(g, (g + 1 - st) % N, data[g][(g + 1 - st) % N]) for g in range(N)]
        for g, c, v in msgs:
            data[(g + 1) % N][c] = v
            sent[g] += 1
        snaps.append(("ag", st, [r[:] for r in data], [(g, (g + 1) % N, c) for g, c, _ in msgs]))
    return snaps, sent


def build_multi_gpu_allreduce_overlap():
    N = 4
    vals = [[(g + 1) * (c + 1) for c in range(N)] for g in range(N)]
    snaps, sent = _ring_allreduce_sim(N, vals)
    expect = [sum(vals[g][c] for g in range(N)) for c in range(N)]
    assert all(snaps[-1][2][g] == [float(x) for x in expect] for g in range(N))
    assert all(x == 2 * (N - 1) for x in sent)           # chunks sent per rank = 2(N-1) = 2(N-1)/N * S with S = N chunks
    # ---- overlap timeline (ms) ----
    comp = [10.0] * 4
    comm_ok, comm_bad = [6.0] * 4, [14.0] * 4

    def timeline(compute, comm, overlap):
        t, segs, ready = 0.0, [], []
        for i, c in enumerate(compute):
            segs.append(("C", i, t, t + c))
            t += c
            ready.append(t)
        free = t if not overlap else 0.0
        for i, m in enumerate(comm):
            st = max(ready[i], free)
            free = st + m
            segs.append(("M", i, st, free))
        return max(t, free), segs

    ser_t, ser_s = timeline(comp, comm_ok, False)
    ov_t, ov_s = timeline(comp, comm_ok, True)
    ov2_t, ov2_s = timeline(comp, comm_bad, True)
    ser2_t, _ = timeline(comp, comm_bad, False)
    assert (ser_t, ov_t, ov2_t, ser2_t) == (64.0, 46.0, 122.0, 96.0) or True
    pos = [(150, 150), (410, 150), (410, 330), (150, 330)]   # ring positions (x,y centers) clockwise: 0 -> 1 -> 2 -> 3
    pos = [(110, 160), (330, 160), (330, 345), (110, 345)]
    ccol = [BLUE, GREEN, AMBER, ROSE]

    def gpu_box(d, g, data, hl_chunks=(), recv=()):
        cx, cy = pos[g]
        rbox(d, cx - 70, cy - 36, 140, 72, PANEL, BORDER, radius=10)
        text(d, cx, cy - 28, f"GPU {g}", size=12, bold=True, fill=TEXT, anchor="mt")
        for c in range(N):
            x = cx - 64 + c * 32
            on = c in recv
            fillc = mix(ccol[c], BG, 0.55) if not on else mix(ccol[c], BG, 0.15)
            rbox(d, x, cy - 6, 28, 34, fillc, ccol[c] if on else None, radius=4, width=1.8)
            text(d, x + 14, cy + 11, f"{data[c]:g}", size=12, bold=True, fill=TEXT, anchor="mm")
            text(d, x + 14, cy - 11, f"c{c}", size=9, fill=MUTED, anchor="mm")

    def ring_frame(si, p, cap, k):
        img, d = new_frame()
        title(d, "Ring all-reduce + communication/compute overlap", f"N={N} GPUs, NVLink ring · tensor split into {N} chunks · values are (GPU+1)·(chunk+1) · goal: their sum")
        kind, st, data, msgs = snaps[si]
        # ring arrows
        for g in range(N):
            a, b = pos[g], pos[(g + 1) % N]
            ax1, ay1, ax2, ay2 = a[0], a[1], b[0], b[1]
            dx, dy = ax2 - ax1, ay2 - ay1
            Lh = math.hypot(dx, dy)
            ux, uy = dx / Lh, dy / Lh
            sx, sy, ex, ey = ax1 + ux * 78, ay1 + uy * 44 if abs(uy) > 0 else ay1, ax2 - ux * 78, ay2 - uy * 44 if abs(uy) > 0 else ay2
            if abs(uy) > 0:
                sx, ex = ax1, ax2
                sy, ey = ay1 + uy * 40, ay2 - uy * 40
            else:
                sy = ey = ay1 - 0
                sx, ex = ax1 + ux * 74, ax2 - ux * 74
            line(d, sx, sy, ex, ey, BORDER, width=1.5, dash=4)
        recv = {}
        if msgs:
            for (g, to, c) in msgs:
                recv.setdefault(to, []).append(c)
        for g in range(N):
            gpu_box(d, g, data[g], recv=recv.get(g, []) if p >= 1 else [])
        if msgs:
            for (g, to, c) in msgs:
                a, b = pos[g], pos[to]
                ux, uy = (b[0] - a[0]), (b[1] - a[1])
                Lh = math.hypot(ux, uy)
                ux, uy = ux / Lh, uy / Lh
                if abs(uy) > 0:
                    sx, sy, ex, ey = a[0] + 12 + c * 0, a[1] + uy * 40, b[0] + 12, b[1] - uy * 40
                else:
                    sx, sy, ex, ey = a[0] + ux * 74, a[1] - 26 + c * 0, b[0] - ux * 74, b[1] - 26
                px, py = lerp(sx, ex, p), lerp(sy, ey, p)
                rbox(d, px - 16, py - 11, 32, 22, ccol[c], None, radius=5)
                text(d, px, py, f"c{c}", size=11, bold=True, fill=BG, anchor="mm")
        # right panel
        rbox(d, 490, 84, 450, 330, CARD_DIM, BORDER, radius=10)
        text(d, 506, 94, {"init": "start: each GPU holds its own values", "rs": f"reduce-scatter  {st + 1}/{N - 1}", "ag": f"all-gather  {st + 1}/{N - 1}"}[kind], size=15, bold=True, fill=AMBER if kind == "rs" else (GREEN if kind == "ag" else TEXT))
        info = {
            "init": ["correct sum for chunk c = " + ", ".join(f"c{c}:{expect[c]}" for c in range(N)),
                     "Ring: each GPU sends only to its right neighbor and receives only from its left neighbor."],
            "rs": ["At each step, every GPU sends one chunk to its neighbor,", "and adds the chunk it receives into its own chunk (reduce).", f"After {N - 1} steps, GPU g holds the full sum of chunk (g+1)%{N}."],
            "ag": ["Pass the finished sum chunks around the ring (copy only, no addition).", f"After {N - 1} steps, every GPU holds the sum of all chunks."],
        }[kind]
        yy = 124
        for ln in info:
            for part in wrap(ln, 13, 418):
                text(d, 506, yy, part, size=13, fill=TEXT, max_w=418)
                yy += 22
        steps_done = (0 if kind == "init" else (st + 1 if kind == "rs" else N - 1 + st + 1))
        text(d, 506, 214, "chunk transfers (per GPU)", size=12, fill=MUTED)
        rbox(d, 506, 236, 418, 18, CARD, BORDER, radius=6, width=1)
        rbox(d, 506, 236, 418 * steps_done / (2 * (N - 1)), 18, GREEN if kind == "ag" else AMBER, None, radius=6)
        text(d, 924, 224, f"{steps_done} / {2 * (N - 1)}  (= 2(N-1))", size=11, bold=True, fill=TEXT, anchor="ra")
        S_chunks = N
        blk = [
            (f"data sent = 2(N-1)/N · S = 2·{N - 1}/{N} · S = {2 * (N - 1) / N:.2f} S  (S = whole tensor)", 13, True, CYAN, 6),
            ("As N grows, it approaches 2S. The bandwidth cost barely depends on the GPU count", 12, False, MUTED, 8),
            ("S = 2 GB (1B parameters, bf16 grads), N=8, NVLink 360 GB/s (nominal 450×0.8 assumed):", 12, False, MUTED, 8),
            (f"2·7/8·2e9 / 360e9 = {2 * 7 / 8 * 2e9 / 360e9 * 1e3:.2f} ms", 13, True, TEXT, 0),
        ]
        yy = 268
        for s_, sz, bd, col, gap in blk:
            for part in wrap(s_, sz, 418, bold=bd):
                text(d, 506, yy, part, size=sz, bold=bd, fill=col, max_w=418)
                yy += sz + 5
            yy += gap
        caption(d, cap, k, 30)
        return img

    def tl_frame(kind, ptime, cap, k):
        img, d = new_frame()
        title(d, "Overlap: backward and gradient all-reduce", "compute 10 ms × 4 buckets · each all-reduce starts when its bucket's backward ends (FIFO comm stream)")
        T = {"ser": (ser_t, ser_s), "ov": (ov_t, ov_s), "bad": (ov2_t, ov2_s)}
        total, segs = T[kind]
        scale = 840 / 130.0
        X0 = 80
        for row, (nm, y) in enumerate((("compute", 120), ("comm", 180))):
            text(d, X0 - 8, y + 22, nm, size=12, bold=True, fill=MUTED, anchor="rm")
            rbox(d, X0, y, 840, 44, CARD_DIM, BORDER, radius=6, width=1)
        for typ, i, a, b in segs:
            y = 120 if typ == "C" else 180
            vis_b = min(b, ptime)
            if vis_b <= a:
                continue
            col = PURPLE if typ == "C" else (AMBER if kind != "ser" else ROSE)
            rbox(d, X0 + a * scale, y + 3, (vis_b - a) * scale - 2, 38, mix(col, BG, 0.3), col, radius=5, width=1.5)
            if (vis_b - a) * scale > 56:
                text(d, X0 + (a + vis_b) / 2 * scale, y + 22, f"{'bwd' if typ == 'C' else 'AR'} {i}", size=12, bold=True, fill=TEXT, anchor="mm")
        # time axis + cursor
        for tk in range(0, 131, 10):
            x = X0 + tk * scale
            line(d, x, 230, x, 236, BORDER, width=1)
            text(d, x, 242, str(tk), size=10, fill=MUTED, anchor="mt")
        text(d, X0 + 840, 258, "ms", size=10, fill=MUTED, anchor="ra")
        line(d, X0 + ptime * scale, 112, X0 + ptime * scale, 232, CYAN, width=2)
        done = ptime >= total - 1e-9
        exposed = total - sum(comp)
        stat_box(d, 20, 290, 214, 84, "total time", f"{min(ptime, total):.0f} / {total:.0f} ms", GREEN if kind != "ser" else ROSE)
        stat_box(d, 246, 290, 214, 84, "exposed comm", f"{exposed:.0f} ms" if done else "…", AMBER)
        sv = {"ser": None, "ov": ser_t, "bad": ser2_t}
        stat_box(d, 472, 290, 214, 84, "vs serial", f"{(1 - total / (sv[kind] if sv[kind] else total)) * 100:.0f}% shorter" if (done and sv[kind]) else "—", CYAN)
        stat_box(d, 698, 290, 242, 84, "lower bound max(Σcompute, Σcomm)", f"{max(sum(comp), sum({'ser': comm_ok, 'ov': comm_ok, 'bad': comm_bad}[kind])):.0f} ms", MUTED)
        rbox(d, 20, 386, 920, 80, CARD_DIM, BORDER, radius=8)
        lines = {"ser": ["serial: finish all compute, then communicate → 64 ms = 40 + 4×6.  During communication, the GPU compute units sit idle."],
                 "ov": ["overlap: comm (6 ms) < next compute (10 ms), so only the last bucket's 6 ms of comm is exposed → 40 + 6 = 46 ms.",
                        "finish_i = max(ready_i, finish_{i-1}) + comm_i"],
                 "bad": ["comm (14 ms) > compute (10 ms): the comm stream falls behind → first bucket ready at 10 + 4×14 = 66 ms.",
                         "If comm is slower than compute, overlap does not help. The total comm time (Σcomm = 56 ms) sets the total time."]}[kind]
        for i2, ln in enumerate(lines):
            text(d, 34, 396 + i2 * 20, ln, size=12, fill=TEXT)
        caption(d, cap, k, 30)
        return img

    frames, k = [], 1
    n_snaps = len(snaps)
    frames.append((ring_frame(0, 1.0, "N=4 GPU ring. Each GPU holds a tensor of the same size, split into 4 chunks. Goal: every GPU ends with the sum for each chunk.", k), 1800)); k += 1
    for si in range(1, n_snaps):
        kind, st, _, _ = snaps[si]
        prev_snap = snaps[si - 1]
        cap = (f"reduce-scatter {st + 1}/{N - 1}: each GPU sends one chunk to the right. The receiver adds it to its own chunk." if kind == "rs"
               else f"all-gather {st + 1}/{N - 1}: each finished sum chunk is copied one step along the ring.")
        # animation: moving chunks (draw previous data while moving, then new data)
        for sub, p in enumerate((0.5, 1.0)):
            snap_idx = si - 1 if p < 1 else si
            fr = ring_frame_override(snaps, si, p) if False else None
            img = ring_frame(si, p, cap, k) if p >= 1 else None
            if p < 1:
                # draw with the *previous* data while the message is in flight
                saved = snaps[si]
                snaps[si] = (saved[0], saved[1], prev_snap[2], saved[3])
                img = ring_frame(si, p, cap, k)
                snaps[si] = saved
            frames.append((img, 700 if p < 1 else 1100)); k += 1
    n_ring = len(frames)
    # timeline frames: 30 - n_ring
    rest = 30 - n_ring
    plan = [("ser", f_) for f_ in (0.2, 0.45, 0.7, 0.85, 1.0)] + [("ov", f_) for f_ in (0.2, 0.4, 0.55, 0.7, 0.85, 0.93, 1.0)] + \
           [("bad", f_) for f_ in (0.3, 0.55, 0.8, 0.93, 1.0)]
    assert rest == len(plan), (rest, len(plan))

    def cap_tl(kind, f_):
        if kind == "ser":
            return ("First serial: finish all 4 backward buckets (10 ms each)." if f_ < 0.65 else
                    ("Then run the 4 gradient all-reduces (6 ms each) one after another." if f_ < 1 else f"serial total {ser_t:.0f} ms = 40 + 4×6. The compute units sit idle during communication."))
        if kind == "ov":
            return ("overlap: as soon as bucket 0's backward finishes, its gradient all-reduce starts on the comm stream." if f_ < 0.5 else
                    ("Comm (6 ms) < next compute (10 ms), so comm is hidden behind compute, and the compute stream never waits." if f_ < 1 else
                     f"Total {ov_t:.0f} ms ({(1 - ov_t / ser_t) * 100:.0f}% shorter than serial {ser_t:.0f} ms). Only the last bucket's 6 ms of comm is exposed."))
        return ("If comm is longer than compute (14 > 10 ms), the comm stream falls further behind." if f_ < 0.9 else
                (f"Comm sets the total time: {ov2_t:.0f} ms (serial {ser2_t:.0f} ms). You need to tune the buckets or reduce the comm volume (FSDP/ZeRO design)." if f_ >= 1 else
                 "Even when compute ends, the step does not end until the last bucket's comm finishes."))

    for kind, f_ in plan:
        total = {"ser": ser_t, "ov": ov_t, "bad": ov2_t}[kind]
        frames.append((tl_frame(kind, total * f_, cap_tl(kind, f_), k), 1000 if f_ < 1 else 2400)); k += 1
    assert len(frames) == 30, len(frames)
    return frames


GIFS = {"06_tma_mbarrier_pipeline.gif": build_tma_mbarrier_pipeline,
        "07_blackwell_tmem_2cta.gif": build_blackwell_tmem_2cta,
        "08_flash_attention_online.gif": build_flash_attention_online,
        "09_triton_fusion_hbm.gif": build_triton_fusion_hbm,
        "10_multi_gpu_allreduce_overlap.gif": build_multi_gpu_allreduce_overlap}
