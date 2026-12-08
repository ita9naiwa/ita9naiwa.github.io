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
