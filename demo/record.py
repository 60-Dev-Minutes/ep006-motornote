"""One real take of the test APK on an emulator. The only simulation: clips replace the emulator's silent microphone stream.
Writes demo/take.mp4 and demo/events.json (times relative to a magenta sync flash)."""
import subprocess, json, time, re, base64, urllib.request, websocket, sys
from pathlib import Path
S = "emulator-5554"; H = Path(__file__).parent
def adb(*a): return subprocess.run(["adb", "-s", S, *a], capture_output=True).stdout.decode(errors="ignore")
adb("shell", "pm", "clear", "dev.motornote"); adb("shell", "am", "start", "-n", "dev.motornote/.MainActivity"); time.sleep(8)
adb("forward", "tcp:9333", "localabstract:webview_devtools_remote_" + adb("shell", "pidof", "dev.motornote").strip())
ws = websocket.create_connection(json.load(urllib.request.urlopen("http://localhost:9333/json"))[0]["webSocketDebuggerUrl"], timeout=60, suppress_origin=True); n = 0
def ev(js):
    global n; n += 1; ws.send(json.dumps(dict(id=n, method="Runtime.evaluate", params=dict(expression=js, awaitPromise=True, returnByValue=True))))
    while True:
        r = json.loads(ws.recv())
        if r.get("id") == n: assert "exceptionDetails" not in r["result"], r; return r["result"]["result"].get("value")
def wait(js, t=20):
    e = time.time() + t
    while time.time() < e:
        if ev(js): return
        time.sleep(.1)
    raise TimeoutError(js)
ui = lambda: adb("exec-out", "uiautomator", "dump", "/dev/tty")
top = int(re.search(r'class="android.webkit.WebView"[^>]*bounds="\[\d+,(\d+)\]', ui()).group(1)); dpr = ev("devicePixelRatio"); print("webview top", top, "dpr", dpr)
clips = {k: base64.b64encode((H / f"{k}.wav").read_bytes()).decode() for k in ("speech", "diesel", "idling", "triumph")}
ev("window.__c={};" + ";".join(f"__c.{k}='{v}'" for k, v in clips.items()) + """;(()=>{const real=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia=async o=>{const s=await real(o);s.getTracks().forEach(t=>t.stop());const c=new AudioContext(),b=await c.decodeAudioData(Uint8Array.from(atob(__c[__k]),x=>x.charCodeAt(0)).buffer),q=c.createBufferSource(),d=new MediaStreamAudioDestinationNode(c,{channelCount:1});q.buffer=b;q.connect(d);await c.resume();q.start();window.__t=Date.now();return d.stream}})();0""")
E, T0 = [], None
def log(kind, **k): E.append(dict(t=time.time(), kind=kind, **k)); print(round(time.time() - (T0 or time.time()), 1), kind, k)
def tapxy(x, y): log("tap", x=x, y=y); adb("shell", "input", "tap", str(int(x)), str(int(y)))
def tap(q):
    x, y = ev(f"(()=>{{const r=document.querySelector({json.dumps(q)}).getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]}})()"); tapxy(x * dpr, y * dpr + top)
def button(pat):
    a, b, c, d = map(int, re.search(pat + r'[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', ui()).groups()); tapxy((a + c) / 2, (b + d) / 2)
def scroll(y): ev(f"scrollTo({{top:{y},behavior:'smooth'}})")
rec = subprocess.Popen(["adb", "-s", S, "shell", "screenrecord", "--bit-rate", "12000000", "/sdcard/take.mp4"]); time.sleep(3)
ev("(()=>{const d=document.createElement('div');d.id='__f';d.style.cssText='position:fixed;inset:0;background:#f0f;z-index:9';document.body.append(d)})()"); T0 = time.time(); time.sleep(.6); ev("document.getElementById('__f').remove()"); time.sleep(1.5); log("home")
def session(k, secs):
    ev(f"window.__k='{k}';window.__t=0"); tap("#rec")
    if k == "speech": time.sleep(2); log("permission"); button(r'permission_allow_foreground_only_button"')
    wait("window.__t>0&&!document.getElementById('live').hidden"); log("record", clip=k); time.sleep(secs); tap("#stop"); wait("!document.getElementById('result').hidden"); log("result", clip=k, verdict=ev("document.querySelector('#verdict h2').innerText")); time.sleep(5)
session("speech", 7); tap("#back"); time.sleep(1.2)
session("diesel", 9); tap("#back"); time.sleep(1.2)
session("idling", 9); tap("#back"); time.sleep(1.2)
session("triumph", 9); scroll(330); log("bars"); time.sleep(4)
scroll(9999); time.sleep(1.2); log("details"); tap("[name=vehicle]"); time.sleep(1.5); adb("shell", "input", "text", "Demo%scar"); time.sleep(.8); adb("shell", "input", "keyevent", "4"); time.sleep(1.2)
scroll(9999); time.sleep(.8); tap("[name=outcome]"); time.sleep(1.5); button(r'text="No engine fault"'); time.sleep(3)
scroll(0); time.sleep(1); tap("#back"); time.sleep(.8); log("history"); time.sleep(5); log("end")
print("saved outcome:", ev("(async()=>{const d=await new Promise(r=>{const q=indexedDB.open('motornote');q.onsuccess=()=>r(q.result)});return await new Promise(r=>{const q=d.transaction('clips').objectStore('clips').getAll();q.onsuccess=()=>r(q.result.map(c=>[c.summary,c.vehicle,c.outcome].join('|')).join(' ; '))})})()"))
adb("shell", "pkill", "-2", "screenrecord"); rec.wait(timeout=20); time.sleep(2); subprocess.run(["adb", "-s", S, "pull", "/sdcard/take.mp4", str(H / "take.mp4")], capture_output=True)
for e in E: e["t"] = round(e["t"] - T0, 3)
json.dump(E, open(H / "events.json", "w"), indent=1); print((H / "take.mp4").stat().st_size)
