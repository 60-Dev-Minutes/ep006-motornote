package dev.motornote;
import android.Manifest; import android.app.Activity; import android.content.*; import android.content.pm.PackageManager; import android.net.Uri; import android.os.Bundle; import android.provider.MediaStore; import android.util.Base64; import android.webkit.*; import android.widget.Toast;
import java.io.*; import java.util.Collections;
/** Offline shell: serves bundled assets from a private https origin. The app has no INTERNET permission. */
public class MainActivity extends Activity {
  static final String HOST = "motornote.invalid"; WebView w; PermissionRequest pending; ValueCallback<Uri[]> files;
  @Override protected void onCreate(Bundle b) {
    super.onCreate(b); if ((getApplicationInfo().flags & android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0) WebView.setWebContentsDebuggingEnabled(true); w = new WebView(this); setContentView(w); WebSettings s = w.getSettings(); s.setJavaScriptEnabled(true); s.setDomStorageEnabled(true); s.setAllowFileAccess(false); s.setAllowContentAccess(true);
    w.addJavascriptInterface(new Host(), "MotorNoteHost");
    w.setWebViewClient(new WebViewClient() {
      @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) { return !HOST.equals(r.getUrl().getHost()); }
      @Override public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
        Uri u = r.getUrl(); if (!HOST.equals(u.getHost())) return null; String p = u.getPath().substring(1);
        String t = p.endsWith("js") ? "text/javascript" : p.endsWith(".html") ? "text/html" : p.endsWith(".css") ? "text/css" : p.endsWith(".wasm") ? "application/wasm" : p.endsWith(".svg") ? "image/svg+xml" : p.endsWith(".json") ? "application/json" : "application/octet-stream";
        try { return new WebResourceResponse(t, t.startsWith("text") ? "utf-8" : null, getAssets().open(p)); }
        catch (IOException e) { return new WebResourceResponse("text/plain", "utf-8", 404, "Not found", Collections.<String, String>emptyMap(), new ByteArrayInputStream(new byte[0])); }
      }
    });
    w.setWebChromeClient(new WebChromeClient() {
      @Override public void onPermissionRequest(PermissionRequest r) {
        boolean ok = HOST.equals(r.getOrigin().getHost()) && r.getResources().length == 1 && PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(r.getResources()[0]);
        if (!ok) r.deny(); else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) r.grant(r.getResources()); else { pending = r; requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1); }
      }
      @Override public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> c, FileChooserParams p) {
        if (files != null) files.onReceiveValue(null); files = c;
        try { startActivityForResult(new Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE).setType("audio/*"), 2); } catch (ActivityNotFoundException e) { files = null; return false; } return true;
      }
    });
    w.loadUrl("https://" + HOST + "/index.html");
  }
  @Override public void onRequestPermissionsResult(int q, String[] p, int[] g) { if (pending != null) { if (g.length > 0 && g[0] == PackageManager.PERMISSION_GRANTED) pending.grant(pending.getResources()); else pending.deny(); pending = null; } }
  @Override protected void onActivityResult(int q, int r, Intent d) { if (q == 2 && files != null) { files.onReceiveValue(r == RESULT_OK && d != null && d.getData() != null ? new Uri[]{d.getData()} : null); files = null; } }
  @Override public void onBackPressed() { w.evaluateJavascript("window.motornoteBack&&motornoteBack()", v -> { if (!"true".equals(v)) finish(); }); }
  @Override protected void onPause() { super.onPause(); w.onPause(); }
  @Override protected void onResume() { super.onResume(); w.onResume(); }
  @Override protected void onDestroy() { w.destroy(); super.onDestroy(); }
  class Host {
    /** User-initiated only: saves the WAV to Downloads/MotorNote, then opens the share sheet. */
    @JavascriptInterface public void share(String name, String b64, String text) {
      try {
        ContentValues v = new ContentValues(); v.put(MediaStore.Downloads.DISPLAY_NAME, name); v.put(MediaStore.Downloads.MIME_TYPE, "audio/x-wav"); v.put(MediaStore.Downloads.RELATIVE_PATH, "Download/MotorNote");
        Uri u = getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v); try (OutputStream o = getContentResolver().openOutputStream(u)) { o.write(Base64.decode(b64, 0)); }
        Intent i = new Intent(Intent.ACTION_SEND).setType("audio/x-wav").putExtra(Intent.EXTRA_STREAM, u).putExtra(Intent.EXTRA_TEXT, text).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION); i.setClipData(ClipData.newRawUri(name, u));
        runOnUiThread(() -> startActivity(Intent.createChooser(i, "Share recording")));
      } catch (Exception e) { runOnUiThread(() -> Toast.makeText(MainActivity.this, "Couldn't share: " + e.getMessage(), Toast.LENGTH_LONG).show()); }
    }
  }
}
