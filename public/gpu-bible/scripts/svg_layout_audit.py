#!/usr/bin/env python3
"""SVG layout audit: zero text overflow / collision in every inline <svg> of the book (real headless Chromium).

Usage:
  python3 scripts/svg_layout_audit.py [--root DIR] [--json OUT] [--screenshots DIR] [--only FILE ...] [--interact]

What it does
  Loads every page (index.html, references.html, exercises.html, chapters/*.html) through file:// in headless Chromium
  (Playwright) with the book's CSS applied, waits for fonts and scripts/book.js, reveals SVGs hidden inside collapsed
  <details> or inactive tab panels, and measures every <text> / <tspan> line with getBBox() in the SVG's own user
  space.  Kinds of findings (written to the JSON, the exit code is 0 whenever the audit itself ran):
    outside_viewbox    text ink box sticks out of the SVG viewBox (it is clipped)
    overflow_container text sticks out of the smallest rect/ellipse/circle that contains its centre (tolerance 2 user units)
    crosses_box        text crosses the border of a rect/ellipse/circle it is not inside of ("collides into the neighbour")
    text_overlap       two text lines overlap (ink boxes)
    hidden             the SVG still has a zero-size box at measure time (counted as an issue, never as a pass)
  Ink box = getBBox() with the top/bottom 15% removed, because getBBox() includes the font's ascent/descent padding.
  No allow-lists: whatever the browser measures is reported.

Setup (Playwright is not part of the system Python):
  python3 -m venv ~/.venvs/gpu-bible-playwright
  ~/.venvs/gpu-bible-playwright/bin/pip install playwright && ~/.venvs/gpu-bible-playwright/bin/playwright install chromium
  (this script re-executes itself with that venv's python when `import playwright` fails; override with SVG_AUDIT_PYTHON)

JSON: {files_checked, svgs_checked, issues: [{file, svg_index, kind, text, detail}]}  (svg_index is 0-based per file).
"""
import argparse
import glob
import json
import os
import sys

TOL = 2.0          # user units
INK_TRIM = 0.15    # fraction of bbox height trimmed top and bottom for the vertical ink box

JS_REVEAL = """
(svg) => {
  let el = svg;
  while (el && el !== document.body) {
    if (el.tagName === 'DETAILS' && !el.open) el.open = true;
    if (el.classList && el.classList.contains('tab-panel') && !el.classList.contains('active')) {
      const cont = el.closest('.code-tabs') || el.parentElement;
      const panels = Array.from(cont.querySelectorAll('.tab-panel'));
      const btns = Array.from(cont.querySelectorAll('.tab-btn'));
      const i = panels.indexOf(el);
      if (btns[i]) btns[i].click();
    }
    el = el.parentElement;
  }
}
"""

JS_MEASURE = """
(svg, cfg) => {
  const TOL = cfg.tol, TRIM = cfg.trim;
  const out = {issues: [], hidden: false, ntext: 0, nbox: 0};
  const r = svg.getBoundingClientRect();
  if (r.width < 1 || r.height < 1) { out.hidden = true; return out; }
  const sctm = svg.getScreenCTM();
  if (!sctm) { out.hidden = true; return out; }
  const inv = sctm.inverse();
  const vbb = svg.viewBox && svg.viewBox.baseVal;
  const vb = (vbb && vbb.width > 0) ? {x: vbb.x, y: vbb.y, w: vbb.width, h: vbb.height} : null;
  const skip = (el) => !!el.closest('defs, symbol, clipPath, mask, marker, pattern');
  function userBox(el) {
    const b = el.getBBox();
    const m = inv.multiply(el.getScreenCTM());
    const pts = [[b.x, b.y], [b.x + b.width, b.y], [b.x, b.y + b.height], [b.x + b.width, b.y + b.height]].map(([x, y]) => {
      const p = new DOMPoint(x, y).matrixTransform(m);
      return [p.x, p.y];
    });
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    return {x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys)};
  }
  function visible(el) {
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') return false;
    return true;
  }
  // text lines: tspans that carry their own text, else the <text> itself
  const lines = [];
  svg.querySelectorAll('text').forEach(t => {
    if (skip(t) || !visible(t)) return;
    const tsp = Array.from(t.children).filter(c => c.tagName === 'tspan');
    const own = Array.from(t.childNodes).filter(n => n.nodeType === 3 && n.textContent.trim()).length;
    let parts = [];
    if (tsp.length && !own) parts = tsp.filter(s => s.textContent.trim());
    else parts = [t];
    parts.forEach(p => {
      const txt = p.textContent.replace(/\\s+/g, ' ').trim();
      if (!txt) return;
      let b;
      try { b = userBox(p); } catch (e) { return; }
      if (!(b.x1 - b.x0 > 0 && b.y1 - b.y0 > 0)) return;
      const h = b.y1 - b.y0;
      lines.push({txt, x0: b.x0, x1: b.x1, y0: b.y0 + h * TRIM, y1: b.y1 - h * TRIM, parent: t});
    });
  });
  out.ntext = lines.length;
  // shapes that can contain text
  const boxes = [];
  svg.querySelectorAll('rect, ellipse, circle').forEach(s => {
    if (skip(s)) return;
    const cs = getComputedStyle(s);
    if (cs.display === 'none' || cs.visibility === 'hidden') return;
    const fillNone = (cs.fill === 'none' || cs.fillOpacity === '0');
    const strokeNone = (cs.stroke === 'none' || cs.strokeWidth === '0px');
    if (fillNone && strokeNone) return;
    if (parseFloat(cs.opacity) === 0) return;
    let b;
    try { b = userBox(s); } catch (e) { return; }
    const w = b.x1 - b.x0, h = b.y1 - b.y0;
    if (w < 1 || h < 1) return;
    boxes.push({el: s, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1, area: w * h, tag: s.tagName.toLowerCase()});
  });
  out.nbox = boxes.length;
  const f1 = (v) => Math.round(v * 10) / 10;
  const desc = (b) => `${b.tag}(${f1(b.x0)},${f1(b.y0)})-(${f1(b.x1)},${f1(b.y1)})`;
  const inside = (l, b, tol) => l.x0 >= b.x0 - tol && l.x1 <= b.x1 + tol && l.y0 >= b.y0 - tol && l.y1 <= b.y1 + tol;
  const centreIn = (l, b) => {
    const cx = (l.x0 + l.x1) / 2, cy = (l.y0 + l.y1) / 2;
    if (b.tag === 'rect') return cx >= b.x0 && cx <= b.x1 && cy >= b.y0 && cy <= b.y1;
    const ex = (b.x0 + b.x1) / 2, ey = (b.y0 + b.y1) / 2, rx = (b.x1 - b.x0) / 2, ry = (b.y1 - b.y0) / 2;
    return ((cx - ex) / rx) ** 2 + ((cy - ey) / ry) ** 2 <= 1;
  };
  lines.forEach(l => {
    // (a) viewBox
    if (vb) {
      const dx0 = vb.x - l.x0, dx1 = l.x1 - (vb.x + vb.w), dy0 = vb.y - l.y0, dy1 = l.y1 - (vb.y + vb.h);
      const m = Math.max(dx0, dx1, dy0, dy1);
      if (m > 1) out.issues.push({kind: 'outside_viewbox', text: l.txt,
        detail: `text x ${f1(l.x0)}..${f1(l.x1)}, y ${f1(l.y0)}..${f1(l.y1)} vs viewBox ${vb.x} ${vb.y} ${vb.w} ${vb.h}: sticks out by ${f1(m)}`});
    }
    // (b) smallest container
    let cont = null;
    boxes.forEach(b => { if (centreIn(l, b) && (!cont || b.area < cont.area)) cont = b; });
    if (cont) {
      const ox = Math.max(cont.x0 - l.x0, l.x1 - cont.x1), oy = Math.max(cont.y0 - l.y0, l.y1 - cont.y1);
      if (Math.max(ox, oy) > TOL) out.issues.push({kind: 'overflow_container', text: l.txt,
        detail: `text x ${f1(l.x0)}..${f1(l.x1)} (w ${f1(l.x1 - l.x0)}), y ${f1(l.y0)}..${f1(l.y1)} sticks out of ${desc(cont)} (w ${f1(cont.x1 - cont.x0)}) by ${f1(Math.max(ox, oy))}`});
    }
    // (d) crosses the border of another box
    boxes.forEach(b => {
      if (b === cont) return;
      const ix = Math.min(l.x1, b.x1) - Math.max(l.x0, b.x0), iy = Math.min(l.y1, b.y1) - Math.max(l.y0, b.y0);
      if (ix <= TOL || iy <= TOL) return;                 // no real overlap
      if (inside(l, b, TOL)) return;                      // fully inside this box
      const lw = l.x1 - l.x0, lh = l.y1 - l.y0;
      if (ix >= lw - TOL && iy >= lh - TOL) return;       // same as inside
      out.issues.push({kind: 'crosses_box', text: l.txt,
        detail: `text x ${f1(l.x0)}..${f1(l.x1)}, y ${f1(l.y0)}..${f1(l.y1)} crosses the border of ${desc(b)} (overlap ${f1(ix)}x${f1(iy)})`});
    });
  });
  // (c) text-text
  for (let i = 0; i < lines.length; i++) for (let j = i + 1; j < lines.length; j++) {
    const a = lines[i], b = lines[j];
    const ix = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), iy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
    if (ix > TOL && iy > 0.3 * Math.min(a.y1 - a.y0, b.y1 - b.y0)) {
      out.issues.push({kind: 'text_overlap', text: a.txt + '  <>  ' + b.txt,
        detail: `overlap ${f1(ix)}x${f1(iy)} between x ${f1(a.x0)}..${f1(a.x1)}, y ${f1(a.y0)}..${f1(a.y1)} and x ${f1(b.x0)}..${f1(b.x1)}, y ${f1(b.y0)}..${f1(b.y1)}`});
    }
  }
  return out;
}
"""

JS_SELECT_INFO = """
(i) => {
  const sel = document.querySelectorAll('select')[i];
  const box = sel.closest('.lab-box');
  if (!box) return null;
  const svgs = Array.from(document.querySelectorAll('svg')).map((v, k) => box.contains(v) ? k : -1).filter(k => k >= 0);
  sel.dataset.auditOrig = String(sel.selectedIndex);
  return {n: sel.options.length, id: sel.id || sel.name || String(i), svgs: svgs};
}
"""

JS_SET_OPTION = """
([i, o]) => {
  const sel = document.querySelectorAll('select')[i];
  sel.selectedIndex = o;
  sel.dispatchEvent(new Event('input', {bubbles: true}));
  sel.dispatchEvent(new Event('change', {bubbles: true}));
  return (sel.options[o].textContent || '').trim().slice(0, 40);
}
"""

JS_RESTORE_SELECT = """
(i) => {
  const sel = document.querySelectorAll('select')[i];
  const o = Number(sel.dataset.auditOrig || 0);
  sel.selectedIndex = o;
  sel.dispatchEvent(new Event('input', {bubbles: true}));
  sel.dispatchEvent(new Event('change', {bubbles: true}));
}
"""

JS_INPUT_INFO = """
(i) => {
  const el = document.querySelectorAll('.lab-box input[type=range], .lab-box input[type=number]')[i];
  const box = el.closest('.lab-box');
  const svgs = Array.from(document.querySelectorAll('svg')).map((v, k) => box.contains(v) ? k : -1).filter(k => k >= 0);
  el.dataset.auditOrig = el.value;
  const mn = el.min !== '' ? Number(el.min) : null, mx = el.max !== '' ? Number(el.max) : null;
  const vals = [];
  if (mn !== null) vals.push(mn);
  if (mn !== null && mx !== null) vals.push(Math.round((mn + mx) / 2));
  if (mx !== null) vals.push(mx);
  return {id: el.id || el.name || String(i), svgs: svgs, values: vals};
}
"""

JS_SET_INPUT = """
([i, v]) => {
  const el = document.querySelectorAll('.lab-box input[type=range], .lab-box input[type=number]')[i];
  el.value = String(v);
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
}
"""

JS_RESTORE_INPUT = """
(i) => {
  const el = document.querySelectorAll('.lab-box input[type=range], .lab-box input[type=number]')[i];
  el.value = el.dataset.auditOrig;
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
}
"""


def _ensure_playwright():
    try:
        import playwright.sync_api  # noqa: F401
        return
    except Exception:
        pass
    if os.environ.get("_SVG_AUDIT_REEXEC"):
        sys.exit("playwright is not importable; see the setup lines in the docstring of " + __file__)
    cands = [os.environ.get("SVG_AUDIT_PYTHON"), os.path.expanduser("~/.venvs/gpu-bible-playwright/bin/python")]
    for c in cands:
        if c and os.path.exists(c):
            env = dict(os.environ, _SVG_AUDIT_REEXEC="1")
            os.execve(c, [c] + sys.argv, env)
    sys.exit("playwright is not installed; create the venv described at the top of " + __file__)


def page_list(root):
    files = [os.path.join(root, n) for n in ("index.html", "references.html", "exercises.html")]
    files += sorted(glob.glob(os.path.join(root, "chapters", "ch*.html")))
    return [f for f in files if os.path.exists(f)]


def main():
    ap = argparse.ArgumentParser(description="SVG layout audit (headless Chromium)")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    ap.add_argument("--json", default=None, help="write the result JSON here")
    ap.add_argument("--screenshots", default=None, help="save one PNG per SVG here")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these file basenames")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--interact", action="store_true",
                    help="also step every <option> of every <select>, and min/mid/max of every range/number input, inside a .lab-box and re-measure that lab's SVGs")
    args = ap.parse_args()
    _ensure_playwright()
    from playwright.sync_api import sync_playwright

    root = os.path.abspath(args.root)
    files = page_list(root)
    if args.only:
        files = [f for f in files if os.path.basename(f) in args.only]
    if args.screenshots:
        os.makedirs(args.screenshots, exist_ok=True)
    result = {"files_checked": 0, "svgs_checked": 0, "issues": []}
    per_file = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport={"width": args.width, "height": 900})
        for path in files:
            rel = os.path.relpath(path, root)
            stem = os.path.splitext(os.path.basename(path))[0]
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.goto("file://" + path, wait_until="load")
            page.evaluate("document.fonts ? document.fonts.ready.then(() => true) : true")
            page.wait_for_timeout(700)
            n = page.evaluate("document.querySelectorAll('svg').length")
            result["files_checked"] += 1
            result["svgs_checked"] += n
            cnt = 0
            for i in range(n):
                handle = page.evaluate_handle("(i) => document.querySelectorAll('svg')[i]", i)
                el = handle.as_element()
                label = page.evaluate("(s) => s.getAttribute('aria-label') || s.id || ''", el)
                page.evaluate(JS_REVEAL, el)
                page.wait_for_timeout(60)
                el.scroll_into_view_if_needed()
                m = page.evaluate("([s, cfg]) => (" + JS_MEASURE.strip() + ")(s, cfg)",
                                  [el, {"tol": TOL, "trim": INK_TRIM}])
                if m["hidden"]:
                    result["issues"].append({"file": rel, "svg_index": i, "kind": "hidden", "text": "",
                                             "detail": "svg has a zero-size box at measure time (%s)" % label})
                    cnt += 1
                for it in m["issues"]:
                    result["issues"].append({"file": rel, "svg_index": i, "kind": it["kind"], "text": it["text"],
                                             "detail": "[%s] %s" % (label, it["detail"])})
                    cnt += 1
                if args.screenshots and not m["hidden"]:
                    try:
                        el.screenshot(path=os.path.join(args.screenshots, "%s_svg%02d.png" % (stem, i)))
                    except Exception as e:  # noqa: BLE001
                        result["issues"].append({"file": rel, "svg_index": i, "kind": "hidden", "text": "",
                                                 "detail": "screenshot failed: %s" % e})
            if args.interact:
                seen = set((i["file"], i["svg_index"], i["kind"], i["text"][:60]) for i in result["issues"])
                nsel = page.evaluate("document.querySelectorAll('select').length")
                for si in range(nsel):
                    info = page.evaluate(JS_SELECT_INFO, si)
                    if not info or not info["svgs"]:
                        continue
                    for o in range(info["n"]):
                        label_opt = page.evaluate(JS_SET_OPTION, [si, o])
                        page.wait_for_timeout(90)
                        for k in info["svgs"]:
                            h = page.evaluate_handle("(k) => document.querySelectorAll('svg')[k]", k).as_element()
                            m = page.evaluate("([s, cfg]) => (" + JS_MEASURE.strip() + ")(s, cfg)", [h, {"tol": TOL, "trim": INK_TRIM}])
                            lab = page.evaluate("(s) => s.getAttribute('aria-label') || s.id || ''", h)
                            for it in m["issues"]:
                                key = (rel, k, it["kind"], it["text"][:60])
                                if key in seen:
                                    continue
                                seen.add(key)
                                result["issues"].append({"file": rel, "svg_index": k, "kind": it["kind"], "text": it["text"],
                                                         "detail": "[%s | select#%s = %s] %s" % (lab, info["id"], label_opt, it["detail"])})
                                cnt += 1
                    page.evaluate(JS_RESTORE_SELECT, si)
                    page.wait_for_timeout(60)
            if args.interact:
                nin = page.evaluate("document.querySelectorAll('.lab-box input[type=range], .lab-box input[type=number]').length")
                for ii in range(nin):
                    info = page.evaluate(JS_INPUT_INFO, ii)
                    if not info or not info["svgs"]:
                        continue
                    for val in info["values"]:
                        page.evaluate(JS_SET_INPUT, [ii, val])
                        page.wait_for_timeout(90)
                        for k in info["svgs"]:
                            h = page.evaluate_handle("(k) => document.querySelectorAll('svg')[k]", k).as_element()
                            m = page.evaluate("([s, cfg]) => (" + JS_MEASURE.strip() + ")(s, cfg)", [h, {"tol": TOL, "trim": INK_TRIM}])
                            lab = page.evaluate("(s) => s.getAttribute('aria-label') || s.id || ''", h)
                            for it in m["issues"]:
                                key = (rel, k, it["kind"], it["text"][:60])
                                if key in seen:
                                    continue
                                seen.add(key)
                                result["issues"].append({"file": rel, "svg_index": k, "kind": it["kind"], "text": it["text"],
                                                         "detail": "[%s | input#%s = %s] %s" % (lab, info["id"], val, it["detail"])})
                                cnt += 1
                    page.evaluate(JS_RESTORE_INPUT, ii)
                    page.wait_for_timeout(60)
            per_file[rel] = (n, cnt, errors)
            page.close()
        browser.close()
    for rel, (n, cnt, errors) in per_file.items():
        print("%-52s svgs=%-3d issues=%-3d%s" % (rel, n, cnt, ("  JS errors: " + "; ".join(errors)) if errors else ""))
    print("files_checked=%d svgs_checked=%d issues=%d" % (result["files_checked"], result["svgs_checked"], len(result["issues"])))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
