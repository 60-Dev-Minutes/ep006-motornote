"""Drive the installed test APK on an emulator. usage: android_test.py SERIAL SHOT_DIR (needs `build_apk.py --test`)"""
import subprocess, sys, time, base64, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import motornote as m, v2
import urllib.request, websocket
class Page:
    """Minimal DevTools client; WebView does not support Playwright's CDP attach."""
    def __init__(s): s.ws = websocket.create_connection(json.load(urllib.request.urlopen("http://localhost:9333/json"))[0]["webSocketDebuggerUrl"], timeout=60, suppress_origin=True); s.i = 0
    def evaluate(s, js, arg=None):
        if arg is not None: js = f"({js})({json.dumps(arg)})"
        s.i += 1; s.ws.send(json.dumps(dict(id=s.i, method="Runtime.evaluate", params=dict(expression=js, awaitPromise=True, returnByValue=True, userGesture=True))))
        while True:
            r = json.loads(s.ws.recv())
            if r.get("id") == s.i: assert "exceptionDetails" not in r["result"], r; return r["result"]["result"].get("value")
    def wait_for_function(s, js, timeout=15000):
        for _ in range(timeout // 200):
            if s.evaluate(js): return
            time.sleep(.2)
        raise TimeoutError(js)
    def inner_text(s, q): return s.evaluate(f"document.querySelector({json.dumps(q)}).innerText")
    def count(s): return s.evaluate("document.querySelectorAll('#list li').length")
S, D = sys.argv[1], Path(sys.argv[2]); assert S.startswith("emulator-"), "emulator only"
adb = lambda *a: subprocess.run(["adb", "-s", S, *a], capture_output=True).stdout
adb("uninstall", "dev.motornote"); print(adb("install", str(Path(__file__).parent / "MotorNote-test.apk")).decode().strip()); adb("logcat", "-c")
adb("shell", "am", "start", "-n", "dev.motornote/.MainActivity"); time.sleep(8)
pid = adb("shell", "pidof", "dev.motornote").decode().strip(); adb("forward", "tcp:9333", f"localabstract:webview_devtools_remote_{pid}")
R, X = m.load("validation"); P = m.predict(v2.restore(json.loads(v2.FZ.read_text())["variant"]), X)
pg = Page(); print(pg.evaluate("location.href"), pg.evaluate("navigator.userAgent.match(/Chrome.[0-9]+/)[0]"))
for l in ("engine_knock", "misfire"):
    x, p = next((x, p) for r, x, p in zip(R, X, P) if r["label"] == l and p.argmax() == m.LABELS.index(l) and p.max() > .75 and len(x) > 6.5 * m.SR)
    q = pg.evaluate("""async b=>{const E=await import('./engine.js');const x=new Float32Array(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer);const t=performance.now(),r=await E.analyse(x);return{p:r.p,v:r.verdict,ms:(performance.now()-t)/r.windows.length}}""", base64.b64encode(x.tobytes()).decode())
    e = max(abs(a - b) for a, b in zip(q["p"], p)); print(l, "->", q["v"], f"error {e:.1e}, {q['ms']:.0f} ms per window (emulator)"); assert q["v"] == l and e < 1e-3
pg.evaluate("document.getElementById('rec').click()"); time.sleep(3); (D / "a_perm.png").write_bytes(adb("exec-out", "screencap", "-p"))
print("permission dialog:", b"permissioncontroller" in adb("shell", "dumpsys", "activity", "top"))
ui = adb("exec-out", "uiautomator", "dump", "/dev/tty").decode(errors="ignore"); import re
x1, y1, x2, y2 = map(int, re.search(r'permission_allow_foreground_only_button"[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', ui).groups()); adb("shell", "input", "tap", str((x1 + x2) // 2), str((y1 + y2) // 2))
pg.wait_for_function("!document.getElementById('live').hidden", timeout=15000); time.sleep(8); (D / "a_live.png").write_bytes(adb("exec-out", "screencap", "-p")); clock = pg.inner_text("#clock"); print("recorded", clock.replace("\n", "")); assert float(clock.split()[0]) > 5
pg.evaluate("document.getElementById('stop').click()"); pg.wait_for_function("!document.getElementById('result').hidden", timeout=20000); print("result:", pg.inner_text("#verdict h2"))
time.sleep(1); (D / "a_result.png").write_bytes(adb("exec-out", "screencap", "-p"))
pg.evaluate("document.getElementById('share').click()"); time.sleep(4); (D / "a_share.png").write_bytes(adb("exec-out", "screencap", "-p")); print("shared file:", adb("shell", "ls", "-l", "/sdcard/Download/MotorNote").decode().strip()); adb("shell", "input", "keyevent", "4"); time.sleep(1)
adb("shell", "input", "keyevent", "4"); time.sleep(1); assert pg.evaluate("!document.getElementById('home').hidden"); print("back button returns home, clips:", pg.count())
pg.evaluate("document.getElementById('rec').click()"); pg.wait_for_function("!document.getElementById('live').hidden"); time.sleep(3); adb("shell", "input", "keyevent", "3"); time.sleep(3)
print("mic released in background:", b"dev.motornote" not in adb("shell", "dumpsys", "audio").split(b"RecordActivityMonitor")[-1].split(b"recording activity")[0]); adb("shell", "am", "start", "-n", "dev.motornote/.MainActivity"); time.sleep(4); print("partial clip kept, clips:", pg.count())
print("crashes:", adb("logcat", "-d", "-s", "AndroidRuntime:E").decode().count("FATAL"))
