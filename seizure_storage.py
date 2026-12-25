# -*- coding: utf-8 -*-
"""Persistent SQLite WAL Database + 6-Sheet Excel & Executive PDF Exporters."""
from __future__ import annotations

import io
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import seizure_config as cfg

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
except Exception:
    openpyxl = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.image as mpimg
except Exception:
    plt = PdfPages = mpimg = None


class SeizureStorage:
    def __init__(self, db_path: Path = cfg.DB_PATH):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_tables(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telemetry_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    mode TEXT DEFAULT 'LIVE',
                    bpm REAL,
                    spo2 REAL,
                    acc_rms REAL,
                    gyro_rms REAL,
                    dominant_freq REAL,
                    band_ratio REAL,
                    prob_normal REAL,
                    prob_pre_ictal REAL,
                    prob_ictal REAL,
                    risk_score REAL,
                    sustained_sec REAL DEFAULT 0.0,
                    status TEXT
                );
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT,
                    peak_risk REAL,
                    peak_bpm REAL,
                    min_spo2 REAL,
                    acc_rms REAL,
                    dominant_freq REAL,
                    duration_sec REAL,
                    telegram_sent INTEGER DEFAULT 0,
                    notes TEXT
                );
                CREATE TABLE IF NOT EXISTS calibration_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    base_bpm REAL,
                    base_spo2 REAL,
                    base_acc_rms REAL,
                    samples_count INTEGER
                );
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS system_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tel_id ON telemetry_logs(id DESC);
                CREATE INDEX IF NOT EXISTS idx_evt_id ON alert_events(id DESC);
                """
            )

    def _now(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def log_telemetry(self, row: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_logs
                (timestamp, mode, bpm, spo2, acc_rms, gyro_rms, dominant_freq, band_ratio,
                 prob_normal, prob_pre_ictal, prob_ictal, risk_score, sustained_sec, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.get("timestamp", self._now()),
                    row.get("mode", "LIVE"),
                    float(row.get("bpm", 0.0)),
                    float(row.get("spo2", 0.0)),
                    float(row.get("acc_rms", 0.0)),
                    float(row.get("gyro_rms", 0.0)),
                    float(row.get("dominant_freq", 0.0)),
                    float(row.get("band_ratio", 0.0)),
                    float(row.get("prob_normal", 100.0)),
                    float(row.get("prob_pre_ictal", 0.0)),
                    float(row.get("prob_ictal", 0.0)),
                    float(row.get("risk_score", 0.0)),
                    float(row.get("sustained_sec", 0.0)),
                    str(row.get("status", "NORMAL")),
                ),
            )

    def log_alert(self, ev: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alert_events
                (timestamp, event_type, peak_risk, peak_bpm, min_spo2, acc_rms,
                 dominant_freq, duration_sec, telegram_sent, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.get("timestamp", self._now()),
                    ev.get("event_type", "Confirmed Seizure Pattern"),
                    float(ev.get("peak_risk", 0.0)),
                    float(ev.get("peak_bpm", 0.0)),
                    float(ev.get("min_spo2", 0.0)),
                    float(ev.get("acc_rms", 0.0)),
                    float(ev.get("dominant_freq", 0.0)),
                    float(ev.get("duration_sec", 0.0)),
                    1 if ev.get("telegram_sent") else 0,
                    str(ev.get("notes", "")),
                ),
            )

    def log_calibration(self, cal: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calibration_history
                (timestamp, base_bpm, base_spo2, base_acc_rms, samples_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cal.get("timestamp", self._now()),
                    float(cal.get("base_bpm", 75.0)),
                    float(cal.get("base_spo2", 98.0)),
                    float(cal.get("base_acc_rms", 0.03)),
                    int(cal.get("samples_count", 0)),
                ),
            )

    def log_chat(self, role: str, content: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_logs (timestamp, role, content) VALUES (?, ?, ?)",
                (self._now(), str(role), str(content)),
            )

    def log_system_event(self, event_type: str, details: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO system_events (timestamp, event_type, details) VALUES (?, ?, ?)",
                (self._now(), str(event_type), str(details)),
            )

    def get_recent_telemetry(self, limit: int = 400) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM telemetry_logs ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_recent_alerts(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM alert_events ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]

    def get_recent_chats(self, limit: int = 60) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM chat_logs ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_recent_system_events(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]

    def get_archive_payload(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            n_tel = conn.execute("SELECT COUNT(*) FROM telemetry_logs").fetchone()[0]
            n_al = conn.execute("SELECT COUNT(*) FROM alert_events").fetchone()[0]
            n_ch = conn.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0]
            return {
                "counts": {"telemetry": n_tel, "alerts": n_al, "chats": n_ch},
                "alerts": self.get_recent_alerts(60),
                "chats": self.get_recent_chats(60),
                "system_events": self.get_recent_system_events(60),
            }


def build_excel_report_bytes(storage: SeizureStorage, engine: Any) -> bytes:
    if openpyxl is None:
        raise RuntimeError("openpyxl is not installed. Run: pip install openpyxl")
    wb = openpyxl.Workbook()
    hdr_fill = PatternFill("solid", fgColor="0F172A")
    hdr_font = Font(bold=True, color="FFFFFF", size=10)
    zebra_fill = PatternFill("solid", fgColor="F1F5F9")
    alert_fill = PatternFill("solid", fgColor="FEE2E2")
    warn_fill = PatternFill("solid", fgColor="FEF3C7")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_sheet(ws, headers, rows, status_col: int | None = None):
        ws.append(headers)
        for ci in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=ci)
            c.fill = hdr_fill; c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = border
        for ri, row in enumerate(rows, start=2):
            ws.append(row)
            st_val = str(row[status_col]) if (status_col is not None and status_col < len(row)) else ""
            for ci in range(1, len(headers) + 1):
                c = ws.cell(row=ri, column=ci)
                c.border = border
                if "SEIZURE" in st_val or "ICTAL" in st_val:
                    c.fill = alert_fill
                elif "PRE" in st_val or "WARN" in st_val:
                    c.fill = warn_fill
                elif ri % 2 == 0:
                    c.fill = zebra_fill
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ml = max((len(str(cell.value or "")) for cell in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(44, max(12, ml + 3))

    st = engine.latest_state or {}
    ms = engine.model_summary or {}
    mc = ms.get("metrics_multiclass", {})
    mb = ms.get("metrics_binary", {})
    alerts = storage.get_recent_alerts(200)
    tels = storage.get_recent_telemetry(800)

    # 1. Executive Summary
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    style_sheet(ws1, ["Metric", "Value", "Technical Notes"], [
        ["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "NEXTRONIC Seizure Guard v3"],
        ["Active Mode", st.get("mode", "LIVE"), "LIVE / SIM / MANUAL_LAB"],
        ["Current AI State", st.get("status", "NORMAL"), f"Risk: {st.get('risk_score', 0)}%"],
        ["Sustained Alert Window", f"{st.get('sustained_threshold', 5.0)} seconds", "Configurable 5s–9s gate"],
        ["Edge AI Model", ms.get("model_type", "RandomForest + Fast-Forest"), "11 kinematic & PPG features"],
        ["3-Class Test Accuracy (%)", round(mc.get("accuracy", 0) * 100, 2) if mc else "N/A", f"Macro F1: {mc.get('macro_f1', 'N/A')}"],
        ["Binary Safety Acc (%)", round(mb.get("accuracy", 0) * 100, 2) if mb else "N/A", f"Brier: {mb.get('brier_score', 'N/A')}"],
        ["Fast-Forest Latency (ms)", ms.get("fast_inference_ms", "N/A"), f"sklearn: {ms.get('sklearn_inference_ms', 'N/A')} ms"],
        ["Confirmed Seizure Episodes", len(alerts), "Sustained >= threshold"],
        ["Logged Telemetry Rows", len(tels), "SQLite WAL persistent archive"],
        ["Disclaimer", "Non-Diagnostic Assistive Prototype", "Not a certified medical device"],
    ])

    # 2. Confirmed Seizure Alerts
    ws2 = wb.create_sheet("Seizure_Alerts")
    style_sheet(
        ws2,
        ["Timestamp", "Event Type", "Peak Risk %", "Peak BPM", "Min SpO2 %", "Accel RMS (g)", "Dom Freq (Hz)", "Duration (s)", "Telegram Sent", "Notes"],
        [[a["timestamp"], a["event_type"], a["peak_risk"], a["peak_bpm"], a["min_spo2"], a["acc_rms"], a["dominant_freq"], a["duration_sec"], "YES" if a["telegram_sent"] else "NO", a["notes"]] for a in alerts]
        or [["No confirmed seizure alerts recorded yet", "", "", "", "", "", "", "", "", ""]],
        status_col=1 if alerts else None,
    )

    # 3. Telemetry Log
    ws3 = wb.create_sheet("Telemetry_Log")
    style_sheet(
        ws3,
        ["Timestamp", "Mode", "BPM", "SpO2 %", "Accel RMS (g)", "Gyro RMS (dps)", "Dom Freq (Hz)", "3-12Hz Ratio", "P(Norm)%", "P(Pre)%", "P(Ictal)%", "Risk%", "Sustained(s)", "Status"],
        [[t["timestamp"], t["mode"], t["bpm"], t["spo2"], t["acc_rms"], t["gyro_rms"], t["dominant_freq"], t["band_ratio"], t["prob_normal"], t["prob_pre_ictal"], t["prob_ictal"], t["risk_score"], t["sustained_sec"], t["status"]] for t in tels],
        status_col=13,
    )

    # 4. Baseline & Calibration
    ws4 = wb.create_sheet("Calibration_Baseline")
    bl = engine.baseline or {}
    style_sheet(ws4, ["Parameter", "Value", "Unit", "Notes"], [
        ["Calibrated", "YES" if bl.get("calibrated") else "DEFAULT", "bool", bl.get("timestamp", "")],
        ["Baseline Heart Rate", bl.get("base_bpm", 75.0), "BPM", "Used in Motion-Only fallback"],
        ["Baseline SpO2", bl.get("base_spo2", 98.0), "%", "Optical resting SpO2"],
        ["Baseline Accel RMS", bl.get("base_acc_rms", 0.03), "g", "Resting tremor noise floor"],
    ])

    # 5. Sensor Diagnostics
    ws5 = wb.create_sheet("Sensor_Diagnostics")
    hw = st.get("hw", {})
    style_sheet(ws5, ["Sensor / Module", "Address / Bus", "Status", "Details"], [
        ["MPU6050 IMU", hw.get("mpu_addr", "0x68/0x69"), "ONLINE" if hw.get("mpu_ok") else "OFFLINE", hw.get("mpu_error", "25 Hz Accel+Gyro")],
        [hw.get("max_chip", "MAX30102"), "0x57 (I2C-1)", "ONLINE" if hw.get("max_ok") else "OFFLINE", hw.get("max_error", "Optical Red+IR PPG")],
        ["Telegram Bot", "HTTPS API", "READY" if st.get("telegram_configured") else "NOT SET", "5–9s sustained emergency dispatch"],
    ])

    # 6. AI Consultant Logs
    ws6 = wb.create_sheet("AI_Consultant_Log")
    chats = storage.get_recent_chats(100)
    style_sheet(ws6, ["Timestamp", "Role", "Message"], [[c["timestamp"], c["role"], c["content"]] for c in chats])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_pdf_report_bytes(storage: SeizureStorage, engine: Any) -> bytes:
    if plt is None or PdfPages is None:
        raise RuntimeError("matplotlib is not installed.")
    buf = io.BytesIO()
    st = engine.latest_state or {}
    ms = engine.model_summary or {}
    mc = ms.get("metrics_multiclass", {})
    mb = ms.get("metrics_binary", {})
    alerts = storage.get_recent_alerts(12)

    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("#ffffff")
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.axis("off")

        ax.text(0.0, 0.97, "NEXTRONIC SEIZURE GUARD v3 — CLINICAL & AI REPORT", fontsize=14, fontweight="bold", color="#0f172a")
        ax.text(0.0, 0.94, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Non-Diagnostic Edge AI Wearable Prototype", fontsize=9, color="#475569")
        ax.axhline(0.925, color="#0ea5e9", linewidth=2)

        live_lines = [
            f"Active Status          : {st.get('status', 'NORMAL')}  (Risk: {st.get('risk_score', 0)}%)",
            f"3-Class Probabilities  : Normal {st.get('prob_normal',100)}% | Pre-Ictal {st.get('prob_pre_ictal',0)}% | Ictal {st.get('prob_ictal',0)}%",
            f"Sustained Seizure Gate : {st.get('sustained_sec', 0.0)}s / {st.get('sustained_threshold', 5.0)}s",
            f"Heart Rate & SpO2      : {st.get('bpm', 0)} BPM  |  SpO2: {st.get('spo2', 0)}%  (Finger: {'YES' if st.get('finger_present') else 'NO'})",
            f"Motion Kinematics      : Accel RMS {st.get('acc_rms', 0)} g  |  Dom Freq: {st.get('dominant_freq', 0)} Hz  |  3-12Hz Ratio: {round(st.get('band_ratio',0)*100,1)}%",
        ]
        ax.text(0.0, 0.89, "1. LIVE GLOVE TELEMETRY SNAPSHOT", fontsize=11, fontweight="bold", color="#0369a1")
        ax.text(0.01, 0.865, "\n".join(live_lines), fontsize=8.8, family="monospace", va="top", color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

        ai_lines = [
            f"Model Architecture     : {ms.get('model_type', 'RandomForest + Compiled Fast-Forest')}",
            f"Dataset Size           : {ms.get('raw_rows', 0):,} raw rows -> {ms.get('total_windows', 0):,} sliding windows",
            f"3-Class Accuracy       : {mc.get('accuracy', 0)*100:.2f}%  |  Macro F1: {mc.get('macro_f1', 0):.4f}  |  ROC-AUC: {mc.get('macro_roc_auc', 0):.4f}" if mc else "Train model to populate metrics.",
            f"Binary Safety Gate     : {mb.get('accuracy', 0)*100:.2f}%  |  Brier Score: {mb.get('brier_score', 0):.5f}" if mb else "",
            f"Fast-Forest Latency    : {ms.get('fast_inference_ms', 'N/A')} ms / window (sklearn: {ms.get('sklearn_inference_ms', 'N/A')} ms)",
        ]
        ax.text(0.0, 0.64, "2. EDGE AI MODEL EVALUATION", fontsize=11, fontweight="bold", color="#0369a1")
        ax.text(0.01, 0.615, "\n".join(l for l in ai_lines if l), fontsize=8.8, family="monospace", va="top", color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdf4", edgecolor="#86efac"))

        ax.text(0.0, 0.42, "3. CONFIRMED SEIZURE EPISODES (SUSTAINED >= 5s)", fontsize=11, fontweight="bold", color="#b91c1c")
        ev_lines = [f"{a['timestamp']} | {a['event_type']} | Risk {a['peak_risk']}% | HR {a['peak_bpm']} | Dur {a['duration_sec']}s | TG:{'YES' if a['telegram_sent'] else 'NO'}" for a in alerts]
        if not ev_lines:
            ev_lines = ["No confirmed seizure episodes recorded."]
        ax.text(0.01, 0.395, "\n".join(ev_lines), fontsize=7.8, family="monospace", va="top", color="#334155",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#fef2f2", edgecolor="#fecaca"))
        pdf.savefig(fig); plt.close(fig)

        for img_name in ("03_confusion_matrix_3class.png", "04_confusion_matrix_binary.png", "07_roc_and_probability_calibration.png", "08_feature_importance_and_correlation.png"):
            p = cfg.REPORTS_DIR / img_name
            if p.exists():
                fig = plt.figure(figsize=(11.0, 6.2), dpi=140)
                ax = fig.add_axes([0.02, 0.02, 0.96, 0.94])
                ax.imshow(mpimg.imread(str(p))); ax.axis("off")
                pdf.savefig(fig); plt.close(fig)

    return buf.getvalue()
