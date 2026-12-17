(() => {
  if (/^\/gpu-bible(?:-ko)?\/web\//.test(location.pathname)) {
    const frame = window.frameElement;
    // An embedded lab belongs to its chapter's page view and opt-out state.
    const track = frame?.matches('iframe.lab-frame') ? window.parent.gtag : window.gtag;
    if (!track) return;
    const labId = frame?.dataset.lab || location.pathname.split('/').pop().replace(/\.html$/, '');
    const listeners = new AbortController();
    function firstInteraction(event) {
      if (!event.isTrusted) return;
      const selector = event.type === 'click' ? 'button, input[type=button], input[type=submit]' : 'input, select, textarea';
      if (!event.target.closest(selector)) return;
      listeners.abort();
      track('event', 'lab_interact', { lab_id: labId });
    }
    for (const type of ['click', 'input', 'change']) {
      document.addEventListener(type, firstInteraction, { capture: true, signal: listeners.signal });
    }
    return;
  }

  if (!window.gtag || !/^\/gpu-bible(?:-ko)?\/chapters\//.test(location.pathname)) return;
  const pending = new Set(document.querySelectorAll('section.level2[id] > h2'));
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting || document.hidden) continue;
      const heading = entry.target;
      if (!pending.delete(heading)) continue;
      observer.unobserve(heading);
      window.gtag('event', 'section_view', {
        section_id: heading.parentElement.id,
        section_title: heading.textContent.trim().replace(/\s+/g, ' ').slice(0, 100),
      });
    }
  });
  function observeHeadings() {
    observer.disconnect();
    if (!document.hidden) {
      for (const heading of pending) observer.observe(heading);
    }
  }
  document.addEventListener('visibilitychange', observeHeadings);
  observeHeadings();
})();
