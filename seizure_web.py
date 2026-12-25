# -*- coding: utf-8 -*-
"""HTTP Dashboard (:8080), WebSocket (:8765), Reports API, Excel/PDF Export,
Telegram Bot Controls & Gemini AI Consultant for NEXTRONIC Seizure Guard v3."""
from __future__ import annotations

import asyncio, csv, json, mimetypes, socket, subprocess, sys, threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import seizure_config as cfg
from seizure_core import SIM_SCENARIOS
from seizure_storage import build_excel_report_bytes, build_pdf_report_bytes

try:
    import websockets
except Exception:
    websockets = None


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]; s.close()
        return ip
    except Exception:
        return "raspberrypi.local"


def _read_csv_table(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_reports_payload() -> dict[str, Any]:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sp = cfg.REPORTS_DIR / "metrics_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    rt = cfg.REPORTS_DIR / "classification_report.txt"
    rep_txt = rt.read_text(encoding="utf-8") if rt.exists() else ""
    images, files = [], []
    for p in sorted(cfg.REPORTS_DIR.iterdir()):
        if not p.is_file() or p.suffix == ".zip":
            continue
        info = {
            "name": p.name, "title": p.stem.replace("_", " ").title(),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "url": f"/reports/{p.name}", "download_url": f"/reports/{p.name}?download=1", "ext": p.suffix.lower(),
        }
        files.append(info)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            images.append(info)
    return {
        "summary": summary, "classification_report": rep_txt,
        "cm_3class": _read_csv_table(cfg.REPORTS_DIR / "confusion_matrix_3class.csv"),
        "cm_binary": _read_csv_table(cfg.REPORTS_DIR / "confusion_matrix_binary.csv"),
        "cr_table": _read_csv_table(cfg.REPORTS_DIR / "classification_report.csv"),
        "images": images, "files": files,
    }


class SeizureWebPlatform:
    def __init__(self, engine: Any, storage: Any, notifier: Any, http_port: int = cfg.HTTP_PORT, ws_port: int = cfg.WS_PORT):
        self.engine = engine; self.storage = storage; self.notifier = notifier
        self.http_port = http_port; self.ws_port = ws_port
        self._http_server: ThreadingHTTPServer | None = None
        self._stop_evt = threading.Event()
        self._job_lock = threading.Lock()
        self.job_status: dict[str, Any] = {"running": False, "name": "", "log": "", "ok": None}

    def _run_train_bg(self) -> dict[str, Any]:
        with self._job_lock:
            if self.job_status["running"]:
                return {"ok": False, "error": "Training already running"}
            self.job_status = {"running": True, "name": "Train 300k Seizure AI + 9 Charts", "log": "Starting...\n", "ok": None}
        def worker():
            try:
                proc = subprocess.Popen([sys.executable, str(cfg.BASE_DIR / "seizure_train_model.py")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(cfg.BASE_DIR))
                lines = []
                for ln in proc.stdout:
                    lines.append(ln)
                    with self._job_lock: self.job_status["log"] = "".join(lines[-80:])
                rc = proc.wait()
                if rc == 0: self.engine.reload_model()
                with self._job_lock:
                    self.job_status["running"] = False; self.job_status["ok"] = (rc == 0)
            except Exception as e:
                with self._job_lock:
                    self.job_status["running"] = False; self.job_status["ok"] = False; self.job_status["log"] += f"\n[ERR] {e}\n"
        threading.Thread(target=worker, daemon=True).start()
        return {"ok": True, "started": True}

    def start(self) -> None:
        platform = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args): return
            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            def _send_json(self, obj: Any, status: int = 200):
                b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status); self._cors()
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store")
                    self.end_headers(); self.wfile.write(b)
                except BrokenPipeError: pass
            def _send_bytes(self, data: bytes, ctype: str, dl_name: str | None = None):
                try:
                    self.send_response(200); self._cors(); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
                    if dl_name: self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                    self.end_headers(); self.wfile.write(data)
                except BrokenPipeError: pass
            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0") or 0)
                return json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8") or "{}")
            def do_OPTIONS(self): self.send_response(204); self._cors(); self.end_headers()
            def do_GET(self):
                parsed = urlparse(self.path); path = parsed.path; qs = parse_qs(parsed.query)
                if path in ("/", "/index.html"): return self._send_bytes((cfg.BASE_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._send_json({"state": platform.engine.latest_state, "history": list(platform.engine.history), "scenarios": SIM_SCENARIOS, "job": platform.job_status, "ws_port": platform.ws_port, "lan_ip": get_lan_ip()})
                if path == "/api/reports": return self._send_json({**load_reports_payload(), "job": platform.job_status})
                if path == "/api/archive": return self._send_json(platform.storage.get_archive_payload())
                if path == "/api/settings":
                    s = cfg.load_settings()
                    return self._send_json({"telegram_chat_id": s.get("telegram_chat_id",""), "has_telegram_token": bool(s.get("telegram_token")), "telegram_enabled": bool(s.get("telegram_enabled", True)), "sustained_seconds": s.get("sustained_seconds", 5.0), "has_gemini_key": bool(s.get("gemini_api_key")), "patient_name": s.get("patient_name","NEXTRONIC User"), "emergency_note": s.get("emergency_note",""), "github_repo": s.get("github_repo", cfg.DEFAULT_GH_REPO)})
                if path == "/api/export/excel":
                    try:
                        b = build_excel_report_bytes(platform.storage, platform.engine)
                        return self._send_bytes(b, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", f"Nextronic_Seizure_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
                    except Exception as e: return self._send_json({"ok": False, "error": str(e)}, 500)
                if path == "/api/export/pdf":
                    try:
                        b = build_pdf_report_bytes(platform.storage, platform.engine)
                        return self._send_bytes(b, "application/pdf", f"Nextronic_Seizure_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
                    except Exception as e: return self._send_json({"ok": False, "error": str(e)}, 500)
                if path.startswith("/reports/"):
                    fname = Path(path.replace("/reports/", "")).name; fpath = cfg.REPORTS_DIR / fname
                    if not fpath.exists() or not fpath.is_file(): return self._send_json({"error": "Not found"}, 404)
                    return self._send_bytes(fpath.read_bytes(), mimetypes.guess_type(str(fpath))[0] or "application/octet-stream", fname if qs.get("download")==["1"] else None)
                return self._send_json({"error": "Not found"}, 404)
            def do_POST(self):
                path = urlparse(self.path).path
                try: body = self._read_json()
                except Exception: return self._send_json({"ok": False, "error": "Invalid JSON"}, 400)
                if path == "/api/command":
                    cmd = str(body.get("cmd","")).strip().lower()
                    if cmd == "calibrate": return self._send_json(platform.engine.start_calibration(int(body.get("duration", 8))))
                    if cmd == "ack_alert": return self._send_json(platform.engine.acknowledge_alert())
                    if cmd == "simulate": return self._send_json(platform.engine.start_simulation(int(body.get("scenario_id", 0)), float(body.get("duration", 90))))
                    if cmd == "stop_simulation": return self._send_json(platform.engine.stop_simulation())
                    if cmd == "manual_eval": return self._send_json(platform.engine.eval_manual_params(body.get("params", body)))
                    if cmd == "manual_inject": return self._send_json(platform.engine.inject_manual_live(body.get("params", body), float(body.get("duration", 120))))
                    if cmd == "train_model": return self._send_json(platform._run_train_bg())
                    return self._send_json({"ok": False, "error": f"Unknown cmd: {cmd}"}, 400)
                if path == "/api/chat": return self._send_json(platform.engine.ask_ai_consultant(str(body.get("message",""))))
                if path == "/api/settings":
                    saved = cfg.save_settings(body)
                    return self._send_json({"ok": True, "sustained_seconds": saved["sustained_seconds"], "message": "Settings saved cleanly!"})
                if path == "/api/telegram/test":
                    ok, msg = platform.notifier.send_message("✅ <b>NEXTRONIC Seizure Guard v3</b> connected to Telegram successfully! Emergency alerts (5–9s sustained gate) are active.")
                    return self._send_json({"ok": ok, "message": msg})
                if path == "/api/telegram/send_status":
                    st = platform.engine.latest_state
                    hr_s = f"{st['bpm']} BPM" if st.get("finger_present") else "Motion-Only"
                    txt = f"📊 <b>NEXTRONIC Seizure Guard — Live Status</b>\n• State: <b>{st.get('status')}</b> (Risk {st.get('risk_score')}%)\n• P(Normal): {st.get('prob_normal')}% | P(Pre): {st.get('prob_pre_ictal')}% | P(Ictal): {st.get('prob_ictal')}%\n• HR: {hr_s} | SpO₂: {st.get('spo2') if st.get('finger_present') else '--'}%\n• Motion RMS: {st.get('acc_rms')} g | Dom Freq: {st.get('dominant_freq')} Hz"
                    ok, msg = platform.notifier.send_message(txt)
                    return self._send_json({"ok": ok, "message": msg})
                if path == "/api/telegram/send_pdf":
                    try:
                        pdf_b = build_pdf_report_bytes(platform.storage, platform.engine)
                        ok, msg = platform.notifier.send_document(f"Nextronic_Seizure_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf", pdf_b, "📄 NEXTRONIC Seizure Guard — Clinical & AI PDF Report")
                        return self._send_json({"ok": ok, "message": msg})
                    except Exception as e: return self._send_json({"ok": False, "message": str(e)}, 500)
                return self._send_json({"ok": False, "error": "Route not found"}, 404)

        self._http_server = ThreadingHTTPServer(("0.0.0.0", self.http_port), Handler)
        threading.Thread(target=self._http_server.serve_forever, name="SeizureHTTP", daemon=True).start()
        if websockets is not None:
            threading.Thread(target=self._run_ws, name="SeizureWS", daemon=True).start()

    def _run_ws(self) -> None:
        async def _main():
            clients = set()
            async def handler(ws):
                clients.add(ws)
                try:
                    await ws.send(json.dumps({"state": self.engine.latest_state, "history": list(self.engine.history)}, ensure_ascii=False))
                    async for _ in ws: pass
                except Exception: pass
                finally: clients.discard(ws)
            async def broadcaster():
                while not self._stop_evt.is_set():
                    if clients:
                        payload = json.dumps({"state": self.engine.latest_state, "history": list(self.engine.history)}, ensure_ascii=False)
                        for c in list(clients):
                            try: await c.send(payload)
                            except Exception: clients.discard(c)
                    await asyncio.sleep(0.25)
            async with websockets.serve(handler, "0.0.0.0", self.ws_port):
                await broadcaster()
        try: asyncio.run(_main())
        except Exception: pass

    def stop(self) -> None:
        self._stop_evt.set()
        if self._http_server:
            try: self._http_server.shutdown(); self._http_server.server_close()
            except Exception: pass
