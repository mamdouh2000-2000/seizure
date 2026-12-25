# -*- coding: utf-8 -*-
"""Main Runner for NEXTRONIC Seizure Guard v3 (HTTP :8080, WS :8765, Cloudflare Tunnel + GitHub Sync)."""
from __future__ import annotations

import base64, json, re, shutil, signal, subprocess, threading, time, urllib.error, urllib.request
import seizure_config as cfg
from seizure_core import SeizureEngine, TelegramNotifier
from seizure_storage import SeizureStorage
from seizure_web import SeizureWebPlatform, get_lan_ip


def start_cloudflare_github_sync(port: int = cfg.HTTP_PORT) -> None:
    if not shutil.which("cloudflared"):
        print("[CLOUD] cloudflared not found — running Local LAN mode only.", flush=True)
        return
    settings = cfg.load_settings()
    repo = str(settings.get("github_repo") or cfg.DEFAULT_GH_REPO).strip()
    token = str(settings.get("github_token") or "").strip()

    def _push_tunnel(url: str) -> None:
        if not token or not repo: return
        try:
            api = f"https://api.github.com/repos/{repo}/contents/tunnel.json"
            hdrs = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "nextronic-seizure-pi", "Content-Type": "application/json"}
            sha = None
            try:
                with urllib.request.urlopen(urllib.request.Request(api, headers=hdrs), timeout=10) as r:
                    sha = json.loads(r.read().decode()).get("sha")
            except urllib.error.HTTPError: pass
            body = {"message": "Update Cloudflare tunnel URL", "content": base64.b64encode(json.dumps({"url": url}).encode()).decode()}
            if sha: body["sha"] = sha
            urllib.request.urlopen(urllib.request.Request(api, data=json.dumps(body).encode(), headers=hdrs, method="PUT"), timeout=15).read()
            owner, rname = repo.split("/", 1)
            print(f"[GITHUB] Permanent 24/7 URL -> https://{owner}.github.io/{rname}/", flush=True)
        except Exception as e:
            print(f"[GITHUB SYNC WARN] {e}", flush=True)

    def _worker() -> None:
        proc = subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", line)
            if m:
                print(f"[CLOUD] Public HTTPS Dashboard -> {m.group(1)}", flush=True)
                _push_tunnel(m.group(1))
                break

    threading.Thread(target=_worker, name="CloudflareSync", daemon=True).start()


def main() -> None:
    storage = SeizureStorage()
    notifier = TelegramNotifier()
    engine = SeizureEngine(storage, notifier)
    web = SeizureWebPlatform(engine, storage, notifier)
    engine.start(); web.start(); start_cloudflare_github_sync(cfg.HTTP_PORT)

    ip = get_lan_ip()
    print("\n========================================================================", flush=True)
    print(f"  {cfg.BRAND_NAME} v3 — {cfg.BRAND_SUBTITLE}", flush=True)
    print(f"  Local Dashboard : http://{ip}:{cfg.HTTP_PORT}/", flush=True)
    print(f"  WebSocket Live  : ws://{ip}:{cfg.WS_PORT}/", flush=True)
    print(f"  Edge AI Model   : {'Fast-Forest Active' if engine.fast_predict_fn else 'RandomForest'}", flush=True)
    print("========================================================================\n", flush=True)

    stop_flag = False
    def _sig(_s, _f):
        nonlocal stop_flag; stop_flag = True
    signal.signal(signal.SIGINT, _sig); signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop_flag: time.sleep(0.5)
    finally:
        print("\n[SHUTDOWN] Stopping NEXTRONIC Seizure Guard v3 cleanly...", flush=True)
        web.stop(); engine.stop()


if __name__ == "__main__":
    main()
