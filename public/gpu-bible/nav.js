// Collapsible chapter list. Plain JavaScript, no network, works from file://.
// Wide screen: the list is shown; the button hides it. Narrow screen: the list is hidden; the button shows it.
(function () {
  var b = document.body, t = document.getElementById('sidebar-toggle');
  if (!t) return;
  var narrow = function () { return window.matchMedia('(max-width: 1000px)').matches; };
  t.addEventListener('click', function () { b.classList.toggle(narrow() ? 'sidebar-open' : 'sidebar-collapsed'); });
  var s = document.getElementById('sidebar');
  if (s) s.addEventListener('click', function (e) { if (e.target.tagName === 'A') b.classList.remove('sidebar-open'); });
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
