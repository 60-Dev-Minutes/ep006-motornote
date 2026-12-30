"""Build a debug-signed APK with the Android SDK tools only (no Gradle). --test makes it inspectable for android_test.py."""
import os, sys, shutil, subprocess, zipfile
from pathlib import Path
H = Path(__file__).parent; A, B = H / "android", H / "android/build"
S = Path(os.environ.get("ANDROID_HOME") or Path.home() / "AppData/Local/Android/Sdk"); T = S / "build-tools/33.0.2"; J = S / "platforms/android-34/android.jar"; TEST = "--test" in sys.argv
run = lambda *c: subprocess.run([str(x) for x in c], check=True)
for f in ("model/classifier.onnx", "model/gate.onnx", "vendor/ort-wasm-simd-threaded.wasm"): assert (H / "www" / f).exists(), f"missing {f}; see app/README.md"
shutil.rmtree(B, ignore_errors=True); (B / "cls").mkdir(parents=True)
run(T / "aapt2", "compile", "--dir", A / "res", "-o", B / "res.zip")
run(T / "aapt2", "link", "-o", B / "u.apk", "-I", J, "--manifest", A / "AndroidManifest.xml", "-A", H / "www", B / "res.zip", "--auto-add-overlay", *(["--debug-mode"] if TEST else []))
run("javac", "-nowarn", "--release", "11", "-cp", J, "-d", B / "cls", *A.glob("src/**/*.java"))
run("java", "-cp", T / "lib/d8.jar", "com.android.tools.r8.D8", "--min-api", "29", "--lib", J, "--output", B, *(B / "cls").rglob("*.class"))
with zipfile.ZipFile(B / "u.apk", "a", zipfile.ZIP_DEFLATED) as z: z.write(B / "classes.dex", "classes.dex")
O = H / ("MotorNote-test.apk" if TEST else "MotorNote.apk"); run(T / "zipalign", "-f", "4", B / "u.apk", O)
run("java", "-jar", T / "lib/apksigner.jar", "sign", "--ks", Path.home() / ".android/debug.keystore", "--ks-pass", "pass:android", O); print(O, round(O.stat().st_size / 2**20, 1), "MiB")
