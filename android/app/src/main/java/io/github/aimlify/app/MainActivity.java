package io.github.aimlify.app;

import android.os.Bundle;
import android.view.ViewGroup;
import android.view.ViewParent;
import android.webkit.WebView;
import androidx.activity.EdgeToEdge;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        // BridgeActivity switches from the launch theme to AppTheme.NoActionBar inside onCreate, so
        // edge-to-edge must be enabled afterwards (enabling it earlier installs the launch theme's decor).
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
    }

    @Override
    public void onDestroy() {
        // Capacitor destroys its WebView only when the window detaches. When Android recreates the
        // activity before that happens (seen right after an install), the old page keeps running in
        // the background against a dead bridge. Destroy it here; Capacitor's later destroy is a no-op.
        WebView webView = bridge != null ? bridge.getWebView() : null;
        super.onDestroy();
        if (webView != null) {
            ViewParent parent = webView.getParent();
            if (parent instanceof ViewGroup) ((ViewGroup) parent).removeView(webView);
            webView.destroy();
        }
    }
}
