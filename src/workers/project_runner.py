"""Runs AIMLify portfolio projects in Pyodide: shared by the app's Python worker and scripts/check-projects.mjs."""
import sys, os, io, json, base64, shutil, importlib, traceback, contextlib
sys.dont_write_bytecode = True
_AM_WS = '/home/pyodide/ws'

def _am_ws_write(files):
    os.chdir('/home/pyodide')  # never delete the folder we are standing in
    if os.path.exists(_AM_WS):
        shutil.rmtree(_AM_WS)
    os.makedirs(_AM_WS, exist_ok=True)
    for rel, value in files.items():
        full = os.path.normpath(os.path.join(_AM_WS, rel))
        if not full.startswith(_AM_WS + os.sep):
            continue
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if value.startswith('b64:'):
            with open(full, 'wb') as f:
                f.write(base64.b64decode(value[4:]))
        else:
            with open(full, 'w', encoding='utf-8') as f:
                f.write(value)
    for name, mod in list(sys.modules.items()):
        if (getattr(mod, '__file__', None) or '').startswith(_AM_WS):
            del sys.modules[name]
    importlib.invalidate_caches()
    if _AM_WS not in sys.path:
        sys.path.insert(0, _AM_WS)
    if 'matplotlib.pyplot' in sys.modules:
        sys.modules['matplotlib.pyplot'].close('all')
    os.chdir(_AM_WS)

def _am_short(text, lines=28):
    out = [l for l in text.splitlines() if l.strip()]
    return '\n'.join(out[-lines:])

def _am_format_exc(e):
    frames = [fr for fr in traceback.extract_tb(e.__traceback__) if fr.filename.startswith(_AM_WS)]
    parts = ['Traceback (most recent call last):']
    for fr in frames[-6:]:
        parts.append(f'  File "{os.path.relpath(fr.filename, _AM_WS)}", line {fr.lineno}, in {fr.name}')
        if fr.line:
            parts.append(f'    {fr.line}')
    parts.append(''.join(traceback.format_exception_only(type(e), e)).strip())
    return '\n'.join(parts)

def _am_ws_test(targets):
    import pytest
    results = []
    class _Collector:
        def pytest_runtest_logreport(self, report):
            if report.when == 'call' or report.failed:
                results.append({'name': report.nodeid.split('::', 1)[-1], 'outcome': report.outcome,
                                'message': _am_short(report.longreprtext) if report.failed else '',
                                'seconds': round(report.duration, 3)})
        def pytest_collectreport(self, report):
            if report.failed:
                results.append({'name': 'loading ' + (report.nodeid or 'the tests'), 'outcome': 'failed',
                                'message': _am_short(report.longreprtext), 'seconds': 0})
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        code = pytest.main([*targets, '-q', '--tb=short', '--capture=sys', '-p', 'no:cacheprovider',
                            '-p', 'no:faulthandler', '--color=no', '--rootdir', _AM_WS], plugins=[_Collector()])
    return json.dumps({'code': int(code), 'results': results, 'log': log.getvalue()[-3000:]})

def _am_ws_run(target):
    import runpy
    try:
        runpy.run_path(os.path.join(_AM_WS, target), run_name='__main__')
        return ''
    except SystemExit as e:
        return '' if e.code in (None, 0) else f'The script exited with status {e.code}.'
    except BaseException as e:
        return _am_format_exc(e)

def _am_ws_results():
    out = {}
    root = os.path.join(_AM_WS, 'results')
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            full = os.path.join(dirpath, n)
            with open(full, 'rb') as f:
                data = f.read()
            if len(data) > 2_000_000:
                continue
            rel = os.path.relpath(full, _AM_WS)
            try:
                out[rel] = data.decode('utf-8')
            except UnicodeDecodeError:
                out[rel] = 'b64:' + base64.b64encode(data).decode('ascii')
    return json.dumps(out)
