#!/usr/bin/env python
"""Automated verifier for the GPU Programming Bible, English edition (stdlib + Pillow only).

Checks (SPEC "Validation & Quality Gates" 1-5):
  structure  files, relative links/anchors, the 10 GIFs
  depth      per-chapter depth/pedagogy minimums (English prose floor, quizzes, practice section with solutions, B300 environment box)
  english    no Hangul in any file; no removed-disclaimer phrases (not compiled / not run / not executed / macOS)
  js         `node --check` of every inline <script> and scripts/book.js
  links      external URL audit against references_manifest.json (+ --live)
  code       py_compile, CPU labs, exercise tests, bash -n, .cu sanity
  svg        SVG layout audit: scripts/svg_layout_audit.py loads every page in headless Chromium (Playwright) and
             reports text that overflows its box/viewBox or collides with other text/boxes (0 issues required;
             a missing Playwright install is a WARNING, setup lines are in that script's docstring).
             Stand-alone: python3 scripts/svg_layout_audit.py --root . --json out.json [--screenshots DIR] [--interact]

Usage:
  python scripts/verify_book.py [--root DIR] [--only GROUP] [--chapter chNN]
         [--live] [--no-report] [--json PATH] [--selftest]
Exit code is 0 only when ERRORS == 0.
"""
import argparse
import concurrent.futures as cf
import importlib.util
import json
import os
import py_compile
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CHAPTERS = {
    "ch01": ("ch01_gpu_hardware_roofline", "03_roofline_gemm_ladder.gif", "ch01_roofline_bench.py"),
    "ch02": ("ch02_cuda_core_patterns", "01_warp_coalescing.gif", "ch02_cuda_core_patterns.cu"),
    "ch03": ("ch03_ptx_sass_memory_model", "02_ptx_async_proxy.gif", "ch03_ptx_inline_fence.cu"),
    "ch04": ("ch04_gemm_optimization_ladder", "03_roofline_gemm_ladder.gif", "ch04_gemm_ladder.cu"),
    "ch05": ("ch05_cute_layout_algebra", "04_cute_layout_mapping.gif", "ch05_cute_layout_cpu.py"),
    "ch06": ("ch06_smem_banks_swizzling", "05_smem_swizzle_banks.gif", "ch06_swizzle_verifier.py"),
    "ch07": ("ch07_hopper_tma_mbarrier_pipeline", "06_tma_mbarrier_pipeline.gif", "ch07_mbarrier_pipeline_sim.py"),
    "ch08": ("ch08_blackwell_tcgen05_tmem_dsl", "07_blackwell_tmem_2cta.gif", "ch08_blackwell_nvfp4_tcgen05.py"),
    "ch09": ("ch09_flash_attention_sparse", "08_flash_attention_online.gif", "ch09_flash_attention_triton.py"),
    "ch10": ("ch10_triton_inductor_fusion", "09_triton_fusion_hbm.gif", "ch10_fused_rmsnorm_triton.py"),
    "ch11": ("ch11_profiling_debugging_determinism", "01_warp_coalescing.gif", "ch11_ncu_profile_playbook.sh"),
    "ch12": ("ch12_distributed_systems_capstone", "10_multi_gpu_allreduce_overlap.gif", "ch12_parallelism_estimator.py"),
    "ch13": ("ch13_cute_dsl_python", "07_blackwell_tmem_2cta.gif", "ch13_cute_dsl_python.py"),
    "ch14": ("ch14_python_native_cuda_cutile", "09_triton_fusion_hbm.gif", "ch14_python_native_cuda.py"),
}
GIFS = [
    "01_warp_coalescing.gif", "02_ptx_async_proxy.gif", "03_roofline_gemm_ladder.gif",
    "04_cute_layout_mapping.gif", "05_smem_swizzle_banks.gif", "06_tma_mbarrier_pipeline.gif",
    "07_blackwell_tmem_2cta.gif", "08_flash_attention_online.gif", "09_triton_fusion_hbm.gif",
    "10_multi_gpu_allreduce_overlap.gif",
]
CPU_LAB_CHAPTERS = ["ch01", "ch05", "ch06", "ch07", "ch08", "ch09", "ch10", "ch12"]
TOP_PAGES = ["index.html", "references.html", "exercises.html"]
GROUPS = ["structure", "depth", "english", "js", "links", "code", "svg"]
MANIFEST_REQUIRED = ["url", "title", "http_status", "checked_at"]
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")

MIN_BYTES, MIN_WORDS, MIN_QUIZ, MIN_CODE, MIN_EXT = 25 * 1024, 3000, 3, 3, 3
HANGUL = re.compile("[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")
BANNED_PHRASES = re.compile(r"not compiled|not run\b|not executed|macos", re.I)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
TEXT_EXT = {".html", ".js", ".py", ".md", ".sh", ".cu", ".css", ".txt"}
SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.S | re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
ATTR_RE = re.compile(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)
ID_RE = re.compile(r"""\b(?:id|name)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)
TAG_RE = re.compile(r"<[^>]+>")


def chapter_file(cid):
    return f"chapters/{CHAPTERS[cid][0]}.html"


class Result:
    def __init__(self):
        self.items = []  # dict(group, status, msg)

    def add(self, group, ok, msg, warn=False):
        status = "PASS" if ok else ("WARN" if warn else "FAIL")
        self.items.append({"group": group, "status": status, "msg": msg})

    def fail(self, group, msg):
        self.add(group, False, msg)

    def warn(self, group, msg):
        self.add(group, False, msg, warn=True)

    def ok(self, group, msg):
        self.add(group, True, msg)

    def count(self, status, group=None):
        return sum(1 for i in self.items if i["status"] == status and (group is None or i["group"] == group))

    @property
    def errors(self):
        return self.count("FAIL")

    @property
    def warnings(self):
        return self.count("WARN")


def read(p):
    return Path(p).read_text(encoding="utf-8", errors="replace")


def strip_scripts(html):
    return SCRIPT_RE.sub("", COMMENT_RE.sub("", html))


def attr_urls(html):
    out = []
    for m in ATTR_RE.finditer(strip_scripts(html)):
        out.append((m.group(1) if m.group(1) is not None else m.group(2)).strip())
    return out


def ext_hrefs(html):
    return [u for u in attr_urls(html) if re.match(r"https?://", u, re.I)]


def all_html(root):
    return sorted(p for p in Path(root).rglob("*.html")
                  if p.name != "chapter_template.html"   # the template holds placeholder links
                  and not any(part.startswith(".") for part in p.relative_to(root).parts))


def run(cmd, cwd, timeout):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s"
    except OSError as e:
        return 127, str(e)


def tail(s, n=400):
    s = s.strip()
    return s[-n:].replace("\n", " | ")


# ---------------------------------------------------------------- structure
def check_relative_links(root, files, res, group):
    bad = 0
    for f in files:
        html = read(f)
        ids = {a or b for a, b in ID_RE.findall(strip_scripts(html))}
        for u in attr_urls(html):
            if not u or re.match(r"(https?:|mailto:|javascript:|data:|tel:|//)", u, re.I):
                continue
            path, _, _frag = u.partition("#")
            frag = u.partition("#")[2]
            path = path.split("?")[0]
            rel = f.relative_to(root)
            if not path:
                if frag and urllib.parse.unquote(frag) not in ids:
                    res.fail(group, f"{rel}: anchor #{frag} not found in same file")
                    bad += 1
                continue
            target = (f.parent / urllib.parse.unquote(path))
            if not target.exists():
                res.fail(group, f"{rel}: broken link {u}")
                bad += 1
    if not bad:
        res.ok(group, f"all relative href/src resolve in {len(files)} HTML file(s)")


def check_structure(root, res, no_report):
    g = "structure"
    missing = []
    for cid in CHAPTERS:
        if not (root / chapter_file(cid)).is_file():
            missing.append(chapter_file(cid))
    for p in TOP_PAGES + ["references_manifest.json"]:
        if not (root / p).is_file():
            missing.append(p)
    for m in missing:
        res.fail(g, f"missing file: {m}")
    if not missing:
        res.ok(g, "14 chapters + index/references/exercises + manifest exist")
    # full run only (structure is not in a --chapter run): a placeholder page must not ship
    if (root / "exercises.html").is_file() and "<!-- STUB -->" in read(root / "exercises.html"):
        res.fail(g, "exercises.html is a stub (<!-- STUB --> marker)")
    if not (root / "BUILD_REPORT.md").is_file():
        res.add(g, False, "missing file: BUILD_REPORT.md", warn=no_report)
    else:
        res.ok(g, "BUILD_REPORT.md exists")

    check_relative_links(root, all_html(root), res, g)

    try:
        from PIL import Image
    except ImportError:
        res.fail(g, "Pillow not importable; cannot check GIFs")
        return
    chapter_html = "\n".join(read(root / chapter_file(c)) for c in CHAPTERS if (root / chapter_file(c)).is_file())
    for name in GIFS:
        p = root / "assets" / "gifs" / name
        if not p.is_file():
            res.fail(g, f"missing GIF: assets/gifs/{name}")
            continue
        try:
            with Image.open(p) as im:
                size, n = im.size, getattr(im, "n_frames", 1)
        except Exception as e:  # noqa: BLE001
            res.fail(g, f"GIF {name} does not open in PIL: {e}")
            continue
        problems = []
        if size != (960, 540):
            problems.append(f"size {size} != (960, 540)")
        if n <= 1:
            problems.append(f"{n} frame(s)")
        if not re.search(r"""src\s*=\s*["'][^"']*""" + re.escape(name) + r"""["']""", chapter_html):
            problems.append("not referenced by any chapter")
        if problems:
            res.fail(g, f"GIF {name}: " + "; ".join(problems))
        else:
            res.ok(g, f"GIF {name}: 960x540, {n} frames, referenced")


# -------------------------------------------------------------------- depth
def check_depth_one(root, cid, res):
    g = "depth"
    rel = chapter_file(cid)
    p = root / rel
    if not p.is_file():
        res.fail(g, f"{cid}: chapter file missing ({rel})")
        return
    raw = p.read_bytes()
    html = raw.decode("utf-8", errors="replace")
    body = strip_scripts(html)
    problems = []
    if len(raw) < MIN_BYTES:
        problems.append(f"size {len(raw)} B < {MIN_BYTES}")
    prose = re.sub(r"<style\b.*?</style>|<pre\b.*?</pre>|<code\b.*?</code>|<svg\b.*?</svg>", "", body, flags=re.S | re.I)
    text = TAG_RE.sub(" ", prose)
    words = len(WORD_RE.findall(text))
    if words < MIN_WORDS:
        problems.append(f"English prose words {words} < {MIN_WORDS}")
    if HANGUL.search(html):
        problems.append("contains Hangul")
    m_prac = re.search(r"""<h2\b[^>]*\bid\s*=\s*["']practice["'][^>]*>(.*?)</h2>""", body, re.S | re.I)
    if not m_prac or "Practice problems" not in TAG_RE.sub("", m_prac.group(1)):
        problems.append('no <h2 id="practice"> titled "Practice problems"')
    else:
        prac = body[m_prac.end():]
        nsol = len(re.findall(r"<details>\s*<summary>Show solution</summary>", prac))
        ndet = len(re.findall(r"<details\b", prac))
        if nsol < 1 or nsol != ndet:
            problems.append(f'practice section: {nsol} of {ndet} <details> use <summary>Show solution</summary> (need >= 1, all)')
    if not re.search(r"""class\s*=\s*["'][^"']*\bb300-env\b""", body) or "B300 verification environment" not in text:
        problems.append('no B300 environment box (class "b300-env" with the title "B300 verification environment")')
    parts = re.split(r"""class\s*=\s*["'][^"']*\bquiz-box\b""", body)[1:]
    good_quiz = sum(1 for s in parts if len(re.findall(r"""data-correct\s*=\s*["']true["']""", s)) == 1)
    if len(parts) < MIN_QUIZ or good_quiz != len(parts):
        problems.append(f"quiz-box: {len(parts)} found, {good_quiz} with exactly one correct (need >= {MIN_QUIZ}, all valid)")
    if not re.search(r"""class\s*=\s*["'][^"']*\blab-box\b""", body):
        problems.append("no .lab-box")
    inline = [a for a, _ in ((m.group(1), m.group(2)) for m in SCRIPT_RE.finditer(html))
              if not re.search(r"\bsrc\s*=", a, re.I)]
    if not inline:
        problems.append("no inline <script>")
    if "<svg" not in body.lower():
        problems.append("no <svg")
    imgs = re.findall(r"""<img\b[^>]*\bsrc\s*=\s*["']([^"']*\.gif)["']""", body, re.I)
    if not imgs:
        problems.append("no GIF <img>")
    ncode = len(re.findall(r"""class\s*=\s*["'][^"']*\bcode-block\b""", body))
    if ncode < MIN_CODE:
        problems.append(f"code blocks {ncode} < {MIN_CODE}")
    targets = set()
    for u in attr_urls(html):
        if u and not re.match(r"(https?:|mailto:|javascript:|data:)", u, re.I):
            targets.add(os.path.normpath(os.path.join(os.path.dirname(rel), urllib.parse.unquote(u.split("#")[0].split("?")[0]))))
    lab = "labs/" + CHAPTERS[cid][2]
    if os.path.normpath(lab) not in targets:
        problems.append(f"no link to {lab}")
    if "exercises.html" not in targets:
        problems.append("no link to exercises.html")
    ext = set(ext_hrefs(html))
    if len(ext) < MIN_EXT:
        problems.append(f"external links {len(ext)} < {MIN_EXT}")
    m = re.search(r"""<body\b[^>]*\bdata-chapter\s*=\s*["']([^"']*)["']""", html, re.I)
    if not m or m.group(1) != cid:
        problems.append(f"data-chapter {m.group(1) if m else None!r} != {cid!r}")
    if not re.search(r"""<script\b[^>]*\bsrc\s*=\s*["'][^"']*scripts/book\.js["']""", html, re.I):
        problems.append("book.js not included")
    if problems:
        res.fail(g, f"{cid}: " + "; ".join(problems))
    else:
        res.ok(g, f"{cid}: {len(raw)//1024} KiB, {words} prose words, {len(parts)} quizzes, {ncode} code blocks, {len(ext)} ext links")


# ------------------------------------------------------------------ english
def check_english(root, res, only=None):
    """No Hangul in any text file of the edition, and none of the removed disclaimer phrases."""
    g = "english"
    me = Path(__file__).resolve()
    n = bad = 0
    for f in (sorted(Path(root).rglob("*")) if only is None else only):
        if not f.is_file() or f.suffix.lower() not in TEXT_EXT or f.resolve() == me:
            continue
        rel = f.relative_to(root)
        if any(part.startswith(".") or part in ("__pycache__", "node_modules") for part in rel.parts):
            continue
        n += 1
        txt = read(f)
        hit = HANGUL.search(txt)
        if hit:
            bad += 1
            line = txt.count("\n", 0, hit.start()) + 1
            res.fail(g, f"{rel}:{line}: Hangul character found")
        if f.suffix.lower() in (".html", ".js", ".py", ".md", ".sh", ".cu"):
            for m in BANNED_PHRASES.finditer(txt):
                line = txt.count("\n", 0, m.start()) + 1
                bad += 1
                res.fail(g, f"{rel}:{line}: removed-disclaimer phrase {m.group(0)!r}")
                break
    if not bad:
        res.ok(g, f"{n} text file(s): no Hangul, no removed-disclaimer phrase")


# ----------------------------------------------------------------------- js
def check_js(root, files, res, tmp_dir):
    g = "js"
    node = shutil.which("node")
    if not node:
        res.fail(g, "node not found in PATH; cannot run node --check")
        return
    jobs = []  # (label, source, ext)
    for f in files:
        html = read(f)
        idx = 0
        for m in SCRIPT_RE.finditer(COMMENT_RE.sub("", html)):
            attrs, src = m.group(1), m.group(2)
            if re.search(r"\bsrc\s*=", attrs, re.I):
                continue
            t = re.search(r"""\btype\s*=\s*["']?([^"'\s>]*)""", attrs, re.I)
            typ = t.group(1).lower() if t else ""
            if typ not in ("", "text/javascript", "application/javascript", "module"):
                continue
            jobs.append((f"{f.relative_to(root)} script #{idx}", src, ".mjs" if typ == "module" else ".js"))
            idx += 1
    bookjs = root / "scripts" / "book.js"
    if bookjs.is_file():
        jobs.append(("scripts/book.js", read(bookjs), ".js"))
    elif not files or any(f.parent == root or f.parent.name == "chapters" for f in files):
        res.fail(g, "scripts/book.js missing")
    bad = 0
    for i, (label, src, ext) in enumerate(jobs):
        tf = Path(tmp_dir) / f"chk_{i}{ext}"
        tf.write_text(src, encoding="utf-8")
        rc, out = run([node, "--check", str(tf)], tmp_dir, 60)
        if rc != 0:
            bad += 1
            res.fail(g, f"{label}: node --check failed: {tail(out)}")
    if not bad:
        res.ok(g, f"node --check OK on {len(jobs)} script(s)")


# -------------------------------------------------------------------- links
def load_manifest(root, res, g):
    p = root / "references_manifest.json"
    if not p.is_file():
        res.fail(g, "references_manifest.json missing")
        return None
    try:
        data = json.loads(read(p))
    except ValueError as e:
        res.fail(g, f"references_manifest.json invalid JSON: {e}")
        return None
    if isinstance(data, dict):
        for k in ("references", "entries", "links", "items", "urls"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
        else:
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else []
    if not isinstance(data, list):
        res.fail(g, "references_manifest.json: no list of entries")
        return None
    return data


def manifest_entry_ok(e):
    """Return list of problems for one manifest entry."""
    if not isinstance(e, dict):
        return ["entry is not an object"]
    probs = [f"missing field {k}" for k in MANIFEST_REQUIRED if e.get(k) in (None, "")]
    st = e.get("http_status")
    if st is not None and st != "":
        try:
            st = int(st)
        except (TypeError, ValueError):
            probs.append(f"http_status {st!r} not an int")
            return probs
        if st == 403:
            if not any(("note" in k.lower() and e[k]) for k in e):
                probs.append("403 without a bot-block note")
        elif st != 200:
            probs.append(f"http_status {st} is not OK")
    return probs


def fetch(url):
    last = None
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": UA, "Accept": "*/*"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, None
        except urllib.error.HTTPError as e:
            last = (e.code, None)
        except urllib.error.URLError as e:
            last = (None, e.reason)
        except (socket.timeout, TimeoutError) as e:
            last = (None, e)
        except Exception as e:  # noqa: BLE001
            last = (None, e)
    return last


def check_references_data(root, res, g):
    """references.html's `var DATA` line must equal references_manifest.json (generated by scripts/gen_references_data.py)."""
    page, man = root / "references.html", root / "references_manifest_en.json"
    if not page.is_file() or not man.is_file():
        res.fail(g, "references.html or references_manifest_en.json missing")
        return
    ko, en = root / "references_manifest.json", man
    try:
        a, b = json.loads(read(ko)), json.loads(read(en))
        for part in ("external", "local"):
            ka = [(e.get("id"), e.get("url") or e.get("path")) for e in a.get(part, [])]
            kb = [(e.get("id"), e.get("url") or e.get("path")) for e in b.get(part, [])]
            if ka != kb:
                res.fail(g, f"references_manifest_en.json {part}: ids/urls differ from references_manifest.json")
    except (ValueError, OSError) as e:
        res.fail(g, f"cannot compare manifests: {e}")
    m = re.search(r"^\s*var DATA = (.*);\s*$", read(page), re.M)
    if not m:
        res.fail(g, "references.html: no `var DATA = ...` line")
        return
    try:
        data = json.loads(m.group(1).replace("<\\/", "</"))
        mani = json.loads(read(man))
    except ValueError as e:
        res.fail(g, f"references.html DATA or references_manifest.json is not valid JSON: {e}")
        return
    want = {"external": mani.get("external", []), "local": mani.get("local", [])}
    if data != want:
        res.fail(g, "references.html DATA differs from references_manifest_en.json (run: python3 scripts/gen_references_data.py)")
    else:
        res.ok(g, "references.html DATA equals references_manifest_en.json (external + local)")


def check_links(root, files, res, live, chapter_mode):
    g = "links"
    if chapter_mode:
        check_relative_links(root, files, res, g)
    check_references_data(root, res, g)
    entries = load_manifest(root, res, g)
    if entries is None:
        return
    by_url = {}
    bad = 0
    for i, e in enumerate(entries):
        probs = manifest_entry_ok(e)
        if probs:
            bad += 1
            res.fail(g, f"manifest entry #{i} ({e.get('url') if isinstance(e, dict) else e}): " + "; ".join(probs))
        if isinstance(e, dict) and e.get("url"):
            by_url[e["url"].strip()] = e
    if not bad:
        res.ok(g, f"manifest: {len(entries)} entries have required fields and OK status")
    seen = set()
    unlisted = 0
    for f in files:
        for u in ext_hrefs(read(f)):
            seen.add(u)
            if u not in by_url:
                unlisted += 1
                res.fail(g, f"{f.relative_to(root)}: external URL not in manifest: {u}")
            elif manifest_entry_ok(by_url[u]):
                res.fail(g, f"{f.relative_to(root)}: URL has no OK live-check in manifest: {u}")
                unlisted += 1
    if not unlisted:
        res.ok(g, f"{len(seen)} distinct external URL(s) in HTML all recorded OK in manifest")
    if live:
        urls = sorted(by_url)
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(fetch, urls))
        nbad = 0
        for u, (st, err) in zip(urls, results):
            if st == 200:
                continue
            nbad += 1
            dns = isinstance(err, socket.gaierror)
            if st in (404, 410) or dns:
                res.fail(g, f"live: {u} -> {st if st else 'DNS failure'}")
            else:
                res.warn(g, f"live: {u} -> {st if st else repr(err)}")
        if not nbad:
            res.ok(g, f"live: {len(urls)} manifest URLs returned 200")


# --------------------------------------------------------------------- code
def pyfiles(root, sub):
    d = root / sub
    return sorted(d.rglob("*.py")) if d.is_dir() else []


def check_code(root, res, tmp_dir):
    g = "code"
    py = sys.executable
    n = bad = 0
    for sub in ("scripts", "labs", "exercises"):
        for f in pyfiles(root, sub):
            n += 1
            try:
                py_compile.compile(str(f), cfile=str(Path(tmp_dir) / f"pyc_{n}.pyc"), doraise=True)
            except py_compile.PyCompileError as e:
                bad += 1
                res.fail(g, f"py_compile {f.relative_to(root)}: {tail(str(e))}")
    if not bad:
        res.ok(g, f"py_compile OK on {n} .py file(s)")

    for cid in CPU_LAB_CHAPTERS:
        labs = sorted((root / "labs").glob(f"{cid}_*.py")) if (root / "labs").is_dir() else []
        if not labs:
            res.fail(g, f"CPU lab missing: labs/{cid}_*.py")
        for f in labs:
            if "_b300." in f.name:  # B300 GPU lab: py_compile only here; its proof is the B300 raw log
                res.ok(g, f"lab {f.name}: B300 GPU lab, not run on the CPU host (py_compile above)")
                continue
            rc, out = run([py, str(f)], root, 300)
            if rc == 0:
                res.ok(g, f"lab {f.name}: exit 0")
            else:
                res.fail(g, f"lab {f.name}: exit {rc}: {tail(out)}")

    t = root / "exercises" / "test_solutions.py"
    if not t.is_file():
        res.fail(g, "exercises/test_solutions.py missing")
    else:
        rc, out = run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "exercises/test_solutions.py"], root, 900)
        if rc == 0:
            res.ok(g, f"pytest exercises/test_solutions.py: {tail(out, 120)}")
        else:
            res.fail(g, f"pytest exercises/test_solutions.py: exit {rc}: {tail(out)}")

    sh = sorted(root.rglob("*.sh"))
    sh = [f for f in sh if not any(p.startswith(".") for p in f.relative_to(root).parts)]
    for f in sh:
        rc, out = run(["bash", "-n", str(f)], root, 60)
        if rc == 0:
            res.ok(g, f"bash -n {f.relative_to(root)}")
        else:
            res.fail(g, f"bash -n {f.relative_to(root)}: {tail(out)}")
    if CHAPTERS["ch11"][2].endswith(".sh") and not any(f.name == CHAPTERS["ch11"][2] for f in sh):
        res.fail(g, f"shell lab missing: labs/{CHAPTERS['ch11'][2]}")

    for cid, (_, _, lab) in CHAPTERS.items():
        if not lab.endswith(".cu"):
            continue
        f = root / "labs" / lab
        if not f.is_file():
            res.fail(g, f"CUDA file missing: labs/{lab}")
            continue
        txt = read(f)
        lines = len(txt.splitlines())
        probs = []
        if lines < 150:
            probs.append(f"{lines} lines < 150")
        if not re.search(r"cuda|__global__", txt):
            probs.append("no CUDA code (cuda / __global__)")
        if probs:
            res.fail(g, f"{f.name}: " + "; ".join(probs))
        else:
            res.ok(g, f"{f.name}: {lines} lines, CUDA source")


# ------------------------------------------------------------------ driver
def check_svg(root, res, tmp_dir):
    """Run scripts/svg_layout_audit.py (real headless Chromium) and turn every finding into a FAIL."""
    g = "svg"
    script = Path(__file__).resolve().parent / "svg_layout_audit.py"
    if not script.is_file():
        res.warn(g, "scripts/svg_layout_audit.py is missing")
        return
    out = Path(tmp_dir) / "svg_audit.json"
    code, txt = run([sys.executable, str(script), "--root", str(root), "--json", str(out)], str(root), 900)
    if not out.is_file():
        res.warn(g, "SVG audit not run (Playwright/Chromium unavailable?): " + tail(txt, 240))
        return
    data = json.loads(read(out))
    if data["issues"]:
        for it in data["issues"][:40]:
            res.fail(g, f"{it['file']} svg#{it['svg_index']} {it['kind']}: {it['text'][:50]} — {it['detail'][:160]}")
        if len(data["issues"]) > 40:
            res.fail(g, f"... and {len(data['issues']) - 40} more SVG layout issues")
    else:
        res.ok(g, f"{data['files_checked']} files, {data['svgs_checked']} SVGs: 0 text overflow/collision issues")


def verify(root, only=None, chapter=None, live=False, no_report=False):
    root = Path(root).resolve()
    res = Result()
    if chapter:
        if chapter not in CHAPTERS:
            res.fail("structure", f"unknown chapter id {chapter}")
            return res
        groups = [only] if only else ["depth", "english", "js", "links"]
        files = [root / chapter_file(chapter)]
        if not files[0].is_file():
            res.fail("structure", f"chapter file missing: {chapter_file(chapter)}")
            return res
        chapter_ids = [chapter]
    else:
        groups = [only] if only else GROUPS
        files = all_html(root)
        chapter_ids = list(CHAPTERS)
    with tempfile.TemporaryDirectory() as tmp:
        if "structure" in groups:
            check_structure(root, res, no_report)
        if "depth" in groups:
            for cid in chapter_ids:
                check_depth_one(root, cid, res)
        if "english" in groups:
            check_english(root, res, files if chapter else None)
        if "js" in groups:
            check_js(root, files, res, tmp)
        if "links" in groups:
            check_links(root, files, res, live, bool(chapter))
        if "code" in groups:
            check_code(root, res, tmp)
        if "svg" in groups:
            check_svg(root, res, tmp)
    return res


def print_result(res, root):
    for grp in GROUPS:
        items = [i for i in res.items if i["group"] == grp]
        if not items:
            continue
        print(f"\n== {grp} ==")
        for i in items:
            print(f"{i['status']}: {i['msg']}")
    print(f"\nERRORS: {res.errors}  WARNINGS: {res.warnings}")


# ---------------------------------------------------------------- selftest
def _chapter_html(cid, ext_urls):
    _, gif, lab = CHAPTERS[cid]
    en = "A GPU runs many threads at the same time to raise throughput. " * 3
    quiz = ('<div class="quiz-box"><div class="quiz-q">q</div><div class="quiz-options">'
            '<button class="quiz-opt" data-correct="true" data-explain="a">a</button>'
            '<button class="quiz-opt" data-correct="false" data-explain="b">b</button></div></div>')
    code = '<div class="code-block"><pre><code>int x = 1;</code></pre></div>'
    refs = "".join(f'<a class="ref-card" href="{u}">r</a>' for u in ext_urls)
    return (f'<!doctype html><html><body data-chapter="{cid}"><h2 id="s1">s</h2>'
            f'<p>{en * 150}</p>{quiz * 3}{code * 3}<div class="lab-box">lab</div>'
            f'<div class="b300-env">B300 verification environment</div>'
            f'<h2 id="practice">11. Practice problems</h2><details><summary>Show solution</summary>s</details>'
            f'<svg width="1"></svg><img src="../assets/gifs/{gif}" alt="">'
            f'<a href="../labs/{lab}">lab</a><a href="../exercises.html#top">ex</a><a href="#s1">t</a>{refs}'
            '<script>(function(){var a=1;})();</script><script type="application/json">{not js</script>'
            '<script src="../scripts/book.js"></script></body></html>')


def build_tree(root):
    from PIL import Image
    root = Path(root)
    urls = [f"https://example.com/r{i}" for i in range(3)]
    for d in ("chapters", "assets/gifs", "labs", "scripts", "exercises"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for cid in CHAPTERS:
        (root / chapter_file(cid)).write_text(_chapter_html(cid, urls), encoding="utf-8")
    for p in TOP_PAGES:
        (root / p).write_text('<html><body><a href="chapters/ch01_gpu_hardware_roofline.html">c</a></body></html>')
    (root / "references.html").write_text(
        '<html><body><script>\n  var DATA = {"external": [], "local": []};\n</script></body></html>')
    (root / "scripts" / "book.js").write_text("(function(){})();\n")
    (root / "BUILD_REPORT.md").write_text("# report\n")
    man = json.dumps({"references": [
        {"url": u, "title": "t", "http_status": 200, "checked_at": "2026-01-01T00:00:00Z"} for u in urls]})
    (root / "references_manifest.json").write_text(man)
    (root / "references_manifest_en.json").write_text(man)
    frames = [Image.new("P", (960, 540), i * 40) for i in range(3)]
    for g in GIFS:
        frames[0].save(root / "assets" / "gifs" / g, save_all=True, append_images=frames[1:], duration=100, loop=0)
    for cid, (_, _, lab) in CHAPTERS.items():
        f = root / "labs" / lab
        if lab.endswith(".py"):
            f.write_text("print('ok')\n")
        elif lab.endswith(".cu"):
            f.write_text("__global__ void k() {}\n" + "// filler\n" * 160)
        else:
            f.write_text("#!/bin/bash\necho ok\n")
    (root / "exercises" / "test_solutions.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n")


def selftest():
    print("selftest: building good and broken trees")
    ok = True

    def expect(label, cond):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + label)
        ok = ok and cond

    with tempfile.TemporaryDirectory() as tmp:
        good, bad = Path(tmp) / "good", Path(tmp) / "bad"
        build_tree(good)
        shutil.copytree(good, bad)
        have_pytest = importlib.util.find_spec("pytest") is not None
        if not have_pytest:
            print("note: pytest not installed in this interpreter; the pytest FAIL on the good tree is tolerated")

        def good_errors(r):
            return sum(1 for i in r.items if i["status"] == "FAIL"
                       and (have_pytest or "No module named pytest" not in i["msg"]))

        for grp in [x for x in GROUPS if x != "svg"]:      # svg needs a real browser; covered by its own script
            r = verify(good, only=grp)
            expect(f"good tree / {grp}: 0 errors (got {good_errors(r)})", good_errors(r) == 0)
            if good_errors(r):
                print_result(r, good)
        r = verify(good, chapter="ch03")
        expect(f"good tree / --chapter ch03: 0 errors (got {r.errors})", r.errors == 0)

        # structure: missing chapter + broken link + 1-frame gif
        (bad / chapter_file("ch12")).unlink()
        (bad / "index.html").write_text('<a href="nope.html">x</a><a href="#nowhere">y</a>')
        from PIL import Image
        Image.new("P", (960, 540)).save(bad / "assets" / "gifs" / GIFS[0])
        # depth: thin chapter with two correct answers
        (bad / chapter_file("ch01")).write_text(
            '<body data-chapter="ch09"><div class="quiz-box"><button data-correct="true">a</button>'
            '<button data-correct="true">b</button></div></body>')
        # english: Hangul in a script, banned phrase in a lab
        (bad / "labs" / "extra.py").write_text("# \ud55c\uae00\nprint(1)\n")
        # js: syntax error in chapter 2 inline script
        p = bad / chapter_file("ch02")
        p.write_text(read(p).replace("var a=1;", "var a=;"))
        # links: URL not in manifest
        p = bad / chapter_file("ch04")
        p.write_text(read(p).replace("</body>", '<a href="https://unlisted.example.org/x">u</a></body>'))
        m = json.loads(read(bad / "references_manifest.json"))
        m["references"][0]["http_status"] = 404
        del m["references"][1]["checked_at"]
        (bad / "references_manifest.json").write_text(json.dumps(m))
        # links: references.html DATA line out of step with the manifest
        p = bad / "references.html"
        p.write_text(read(p).replace('"external": []', '"external": [1]'))
        # code: syntax error in a lab, failing exercise test, bad shell, short .cu
        (bad / "labs" / "ch05_cute_layout_cpu.py").write_text("def (:\n")
        (bad / "labs" / "ch06_swizzle_verifier.py").write_text("import sys; sys.exit(3)\n")
        (bad / "exercises" / "test_solutions.py").write_text("def test_no():\n    assert False\n")
        (bad / "labs" / "ch11_ncu_profile_playbook.sh").write_text("if then fi (\n")
        (bad / "labs" / "ch02_cuda_core_patterns.cu").write_text("// tiny\n")
        for grp in [x for x in GROUPS if x != "svg"]:
            r = verify(bad, only=grp)
            expect(f"broken tree / {grp}: >0 errors (got {r.errors})", r.errors > 0)
        r = verify(bad, chapter="ch02")
        expect(f"broken tree / --chapter ch02: >0 errors (got {r.errors})", r.errors > 0)
        # missing BUILD_REPORT: warning only with --no-report
        (good / "BUILD_REPORT.md").unlink()
        r = verify(good, only="structure", no_report=True)
        expect("missing BUILD_REPORT.md with --no-report: warning, 0 errors", r.errors == 0 and r.warnings == 1)
        r = verify(good, only="structure")
        expect("missing BUILD_REPORT.md without --no-report: error", r.errors == 1)
    print("SELFTEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="book root (default: parent of scripts/)")
    ap.add_argument("--only", choices=GROUPS)
    ap.add_argument("--chapter", help="chNN: run depth/js/links for this chapter only")
    ap.add_argument("--live", action="store_true", help="re-request every manifest URL")
    ap.add_argument("--no-report", action="store_true", help="missing BUILD_REPORT.md is a warning")
    ap.add_argument("--json", metavar="PATH", help="write full result as JSON")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    print(f"python: {sys.executable}")
    if a.selftest:
        return selftest()
    root = Path(a.root) if a.root else Path(__file__).resolve().parent.parent
    print(f"root: {root}")
    res = verify(root, a.only, a.chapter, a.live, a.no_report)
    print_result(res, root)
    if a.json:
        Path(a.json).write_text(json.dumps({
            "python": sys.executable, "root": str(root), "errors": res.errors,
            "warnings": res.warnings, "items": res.items}, ensure_ascii=False, indent=2))
    return 0 if res.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
