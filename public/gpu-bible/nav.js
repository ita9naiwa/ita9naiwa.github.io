// Collapsible chapter list. Plain JavaScript, no network, works from file://.
// Wide screen: the list is shown; the button hides it. Narrow screen: the list is hidden; the button shows it.
(function () {
  var b = document.body, t = document.getElementById('sidebar-toggle');
  if (!t) return;
  var narrow = function () { return window.matchMedia('(max-width: 1000px)').matches; };
  t.addEventListener('click', function () { b.classList.toggle(narrow() ? 'sidebar-open' : 'sidebar-collapsed'); });
  var s = document.getElementById('sidebar');
  if (s) s.addEventListener('click', function (e) { if (e.target.tagName === 'A') b.classList.remove('sidebar-open'); });
  var curA = document.querySelector('aside.sidebar li.current > details > summary > a');
  if (curA) curA.addEventListener('click', function (e) { e.preventDefault(); var d = curA.closest('details'); d.open = !d.open; });
})();

// Interactive labs are same-page iframes that size themselves: each lab page (web/*.html, with the snippet that
// scripts/build_all.py adds) posts its content height; here the matching iframe gets exactly that height, so the
// frame never has a scrollbar and the last card is never cut off.  postMessage works from file://.
(function () {
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.gpuLabHeight === undefined) return;
    var fr = document.querySelectorAll('iframe.lab-frame');
    for (var i = 0; i < fr.length; i++) {
      if (fr[i].contentWindow === e.source) { fr[i].style.height = Math.ceil(d.gpuLabHeight) + 'px'; fr[i].setAttribute('data-lab-sized', '1'); }
    }
  });
})();

// An inline formula that is wider than its line (a long worked computation on a phone) gets class "wide"
// (book.css: it scrolls inside its own box), so the page body never scrolls sideways.  Display math is left alone.
(function () {
  function mark() {
    var ms = document.querySelectorAll('main math:not([display=block])');
    for (var i = 0; i < ms.length; i++) {
      var m = ms[i];
      if (m.parentElement && m.parentElement.classList.contains('math-scroll')) {
        var sp = m.parentElement;
        sp.replaceWith(m);
      }
      var box = m.parentElement;
      while (box && getComputedStyle(box).display.indexOf('inline') === 0) box = box.parentElement;
      if (!box) continue;
      var bw = box.getBoundingClientRect(), mw = m.getBoundingClientRect();
      if (mw.width > bw.width - 1 || mw.right > bw.right + 1) {
        var wrap = document.createElement('span');
        wrap.className = 'math-scroll';
        m.replaceWith(wrap);
        wrap.appendChild(m);
      }
    }
  }
  var t = null;
  window.addEventListener('load', mark);
  window.addEventListener('resize', function () { clearTimeout(t); t = setTimeout(mark, 150); });
  if (document.readyState !== 'loading') mark(); else document.addEventListener('DOMContentLoaded', mark);
})();
