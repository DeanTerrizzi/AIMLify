// Shows a readable message instead of a blank screen if AIMLify fails to start.
// A classic script (not a module) so it runs even when the app bundle cannot load.
(function () {
  var errors = [];
  function record(message) {
    if (errors.length < 6) errors.push(String(message));
  }
  window.addEventListener('error', function (e) {
    record((e.message || 'Error') + (e.filename ? ' (' + e.filename.split('/').pop() + ':' + e.lineno + ')' : ''));
  });
  window.addEventListener('unhandledrejection', function (e) {
    var r = e.reason;
    record('Unhandled: ' + ((r && (r.stack || r.message)) || r));
  });
  // Report quickly after an error; otherwise give slow devices (and cold simulators) plenty of time.
  var started = Date.now();
  var timer = setInterval(function () {
    var root = document.getElementById('root');
    if (!root || root.childElementCount > 0) return clearInterval(timer);
    var waited = Date.now() - started;
    if (!(errors.length > 0 && waited > 4000) && waited < 30000) return;
    clearInterval(timer);
    console.error('[boot-guard] ' + (errors.join(' | ') || 'the app did not render'));
    root.innerHTML =
      '<div style="padding:calc(24px + env(safe-area-inset-top)) 24px 24px;font:15px system-ui,sans-serif;color:#e9e5ff">' +
      '<h2 style="margin:0 0 8px">AIMLify could not start</h2>' +
      '<p style="margin:0 0 12px;opacity:.8">Please report this on GitHub with the details below.</p>' +
      '<pre style="white-space:pre-wrap;font-size:12px;opacity:.85"></pre></div>';
    root.querySelector('pre').textContent = errors.join('\n') || 'No error was reported.';
  }, 1000);
})();
