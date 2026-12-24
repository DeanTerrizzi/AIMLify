// Shows a readable message instead of a blank screen if AIMLify fails to start.
// A classic script (not a module) so it runs even when the app bundle cannot load.
(function () {
  // Opened in a browser rather than as an app. The apps bring a recent enough browser engine with them.
  var web = /^https?:$/.test(location.protocol) && !window.Capacitor;
  if (web && !(window.CSSPropertyRule && window.CSS && CSS.supports('color', 'color-mix(in lab, red, red)'))) {
    document.addEventListener('DOMContentLoaded', function () {
      var note = document.createElement('div');
      note.style.cssText = 'position:fixed;left:0;right:0;top:0;z-index:99;padding:12px 16px;background:#fde68a;color:#422006;font:15px/1.4 system-ui,sans-serif;text-align:center';
      note.textContent = 'This browser is too old for parts of AIMLify. Please update it, or open this page in a current version of Chrome, Edge, Firefox or Safari.';
      document.body.appendChild(note);
    });
  }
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
  // Report quickly after an error; otherwise give slow devices (and cold simulators, and slow connections) plenty of time.
  var patience = web ? 90000 : 30000;
  var started = Date.now();
  var timer = setInterval(function () {
    var root = document.getElementById('root');
    if (!root || root.childElementCount > 0) return clearInterval(timer);
    var waited = Date.now() - started;
    if (!(errors.length > 0 && waited > 4000) && waited < patience) return;
    clearInterval(timer);
    console.error('[boot-guard] ' + (errors.join(' | ') || 'the app did not render'));
    root.innerHTML =
      '<div style="padding:calc(24px + env(safe-area-inset-top)) 24px 24px;font:15px system-ui,sans-serif;color:#e6ebff">' +
      '<h2 style="margin:0 0 8px">AIMLify could not start</h2>' +
      '<p style="margin:0 0 12px;opacity:.8">' +
      (web ? 'Check your internet connection and reload the page. If that doesn’t help, update your browser or try another one, or report this on GitHub with the details below.' : 'Please report this on GitHub with the details below.') +
      '</p>' +
      '<pre style="white-space:pre-wrap;font-size:12px;opacity:.85"></pre></div>';
    root.querySelector('pre').textContent = errors.join('\n') || 'No error was reported.';
  }, 1000);
})();
