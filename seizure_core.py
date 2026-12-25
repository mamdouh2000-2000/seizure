# -*- coding: utf-8 -*-
"""Core Hardware (MPU6050 + MAX30100/102), 11-Feature DSP, Fast-Forest Edge AI,
5-9s Sustained Seizure Confirmation Gate, Telegram Emergency Alerts & Gemini Text Consultant."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime
from typing import Any

import joblib
import numpy as np
from scipy import signal

import seizure_config as cfg
from seizure_storage import SeizureStorage

try:
    import smbus2
except Exception:
    smbus2 = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None


# ==============================================================================
# 1. Shared 11-Feature DSP Extractor (OSDB + Live 25Hz Compatible)
# ==============================================================================
def extract_features_11(mag_window: np.ndarray, hr_window: np.ndarray, fs: float = 25.0):
    mag = np.asarray(mag_window, dtype=np.float64)
    hr = np.asarray(hr_window, dtype=np.float64)
    if len(mag) == 0:
        return np.zeros((1, 11), dtype=np.float64), {"acc_rms": 0.0, "dominant_freq": 0.0, "band_ratio": 0.0, "hr_mean": 75.0}

    if np.mean(np.abs(mag)) > 50.0:
        mag = mag / 1000.0

    acc_dyn = mag - np.mean(mag)
    acc_mean = float(np.mean(np.abs(acc_dyn)))
    acc_std = float(np.std(acc_dyn))
    acc_rms = float(np.sqrt(np.mean(acc_dyn ** 2)))
    acc_ptp = float(np.ptp(acc_dyn))
    acc_crest = float(np.max(np.abs(acc_dyn)) / (acc_rms + 1e-6))

    nperseg = min(len(acc_dyn), 128)
    if nperseg >= 8:
        freqs, psd = signal.welch(acc_dyn, fs=fs, nperseg=nperseg)
        total_power = float(np.sum(psd)) + 1e-9
        seizure_mask = (freqs >= 3.0) & (freqs <= 12.0)
        seizure_band_power = float(np.sum(psd[seizure_mask]))
        seizure_band_ratio = float(np.clip(seizure_band_power / total_power, 0.0, 1.0))
        if np.any(seizure_mask) and np.max(psd[seizure_mask]) > 1e-7:
            s_freqs = freqs[seizure_mask]
            dominant_freq = float(s_freqs[np.argmax(psd[seizure_mask])])
        else:
            dominant_freq = float(freqs[np.argmax(psd)])
    else:
        seizure_band_power = 0.0
        seizure_band_ratio = 0.0
        dominant_freq = 0.0

    valid_hr = hr[(hr >= 40.0) & (hr <= 210.0)]
    if len(valid_hr) == 0:
        valid_hr = np.array([75.0], dtype=np.float64)
    hr_mean = float(np.mean(valid_hr))
    hr_std = float(np.std(valid_hr))
    hr_delta = float(valid_hr[-1] - valid_hr[0]) if len(valid_hr) >= 2 else 0.0

    feats = np.array([[
        acc_mean, acc_std, acc_rms, acc_ptp, acc_crest,
        dominant_freq, seizure_band_power, seizure_band_ratio,
        hr_mean, hr_std, hr_delta,
    ]], dtype=np.float64)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    meta = {
        "acc_rms": round(acc_rms, 4),
        "dominant_freq": round(dominant_freq, 2),
        "band_ratio": round(seizure_band_ratio, 3),
        "hr_mean": round(hr_mean, 1),
    }
    return feats, meta


# ==============================================================================
# 2. Telegram Emergency Bot Dispatcher
# ==============================================================================
class TelegramNotifier:
    def send_message(self, text: str) -> tuple[bool, str]:
        s = cfg.load_settings()
        tok = str(s.get("telegram_token", "")).strip()
        cid = str(s.get("telegram_chat_id", "")).strip()
        if not tok or not cid:
            return False, "Missing Telegram Bot Token or Chat ID"
        try:
            url = f"https://api.telegram.org/bot{tok}/sendMessage"
            data = urllib.parse.urlencode({"chat_id": cid, "text": text, "parse_mode": "HTML"}).encode("utf-8")
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=12) as r:
                return (r.status == 200), "Message sent to Telegram"
        except Exception as e:
            return False, str(e)

    def send_document(self, filename: str, file_bytes: bytes, caption: str = "") -> tuple[bool, str]:
        s = cfg.load_settings()
        tok = str(s.get("telegram_token", "")).strip()
        cid = str(s.get("telegram_chat_id", "")).strip()
        if not tok or not cid:
            return False, "Missing Telegram Bot Token or Chat ID"
        try:
            boundary = "----NextronicSeizureBoundary987654"
            crlf = b"\r\n"
            b_line = ("--" + boundary).encode()
            parts = [b_line + crlf + b'Content-Disposition: form-data; name="chat_id"' + crlf + crlf + cid.encode() + crlf]
            if caption:
                parts.append(b_line + crlf + b'Content-Disposition: form-data; name="caption"' + crlf + crlf + caption.encode("utf-8") + crlf)
            parts.append(
                b_line + crlf
                + f'Content-Disposition: form-data; name="document"; filename="{filename}"'.encode("utf-8") + crlf
                + b"Content-Type: application/octet-stream" + crlf + crlf
                + file_bytes + crlf + b_line + b"--" + crlf
            )
            body = b"".join(parts)
            url = f"https://api.telegram.org/bot{tok}/sendDocument"
            req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return (r.status == 200), f"Sent {filename} to Telegram"
        except Exception as e:
            return False, str(e)

    def format_seizure_emergency(self, st: dict[str, Any]) -> str:
        s = cfg.load_settings()
        patient = s.get("patient_name") or "NEXTRONIC User"
        note = s.get("emergency_note") or "أرجوكم تعالوا ساعدوا فوراً — تم رصد نوبة صرع مؤكدة!"
        hr_str = f"{st.get('bpm', 0):.1f} BPM" if st.get("finger_present") else "Motion-Only Mode"
        spo2_str = f"{st.get('spo2', 0):.1f}%" if st.get("finger_present") else "--"
        lines = [
            "🚨🚨 <b>تنبيه طوارئ — رصد نوبة صرع مؤكدة!</b> 🚨🚨",
            f"<b>{note}</b>",
            "",
            f"👤 <b>المستخدم:</b> {patient}",
            f"⏱️ <b>مدة استمرار النوبة:</b> {st.get('sustained_sec', 0):.1f} ثانية (حد التأكيد {st.get('sustained_threshold', 5.0):.0f}s)",
            f"🧠 <b>الحالة:</b> {st.get('status')} | <b>P(Ictal):</b> {st.get('prob_ictal', 0):.1f}%",
            f"❤️ <b>نبض القلب:</b> {hr_str} | <b>الأكسجين SpO₂:</b> {spo2_str}",
            f"📈 <b>شدة الاهتزاز (RMS):</b> {st.get('acc_rms', 0):.3f} g | <b>التردد:</b> {st.get('dominant_freq', 0):.2f} Hz",
            f"🕒 <b>الوقت:</b> {st.get('timestamp', datetime.now().strftime('%H:%M:%S'))}",
            "",
            "⚠️ <i>إجراءات فورية: أبعد أي أجسام حادة، ضع وسادة تحت الرأس، اقلب المريض على جانبه برفق، ولا تضع شيئاً في فمه.</i>",
        ]
        return "\n".join(lines)


# ==============================================================================
# 3. Hardware I2C Driver (MPU6050 0x68/0x69 + MAX30100/MAX30102 0x57)
# ==============================================================================
class SensorHub:
    def __init__(self, bus_id: int = cfg.I2C_BUS_ID):
        self.bus_id = bus_id
        self.bus = None
        self.mpu_ok = False
        self.mpu_addr = 0x68
        self.mpu_error = ""
        self.max_ok = False
        self.max_chip = "MAX30102"
        self.max_error = ""
        self._last_retry = 0.0
        self._init_bus()

    def _init_bus(self) -> None:
        if smbus2 is None:
            self.mpu_error = "smbus2 not installed (virtual mode)"
            self.max_error = "smbus2 not installed (virtual mode)"
            return
        try:
            self.bus = smbus2.SMBus(self.bus_id)
            self._init_mpu6050()
            self._init_max_sensor()
        except Exception as exc:
            self.mpu_error = f"I2C Bus Error: {exc}"
            self.max_error = f"I2C Bus Error: {exc}"

    def _init_mpu6050(self) -> None:
        if self.bus is None:
            return
        for addr in cfg.MPU6050_CANDIDATES:
            try:
                self.bus.write_byte_data(addr, 0x6B, 0x00)
                time.sleep(0.03)
                self.bus.write_byte_data(addr, 0x19, 0x09)
                self.bus.write_byte_data(addr, 0x1A, 0x03)
                self.bus.write_byte_data(addr, 0x1B, 0x08)
                self.bus.write_byte_data(addr, 0x1C, 0x08)
                self.mpu_addr = addr
                self.mpu_ok = True
                self.mpu_error = ""
                return
            except Exception as exc:
                self.mpu_ok = False
                self.mpu_error = f"Offline on 0x68/0x69 ({exc})"

    def _init_max_sensor(self) -> None:
        if self.bus is None:
            return
        try:
            part_id = self.bus.read_byte_data(cfg.MAX_ADDR, 0xFF)
            if part_id == 0x11:
                self.max_chip = "MAX30100"
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x40)
                time.sleep(0.05)
                for reg in (0x01, 0x02, 0x03, 0x04):
                    self.bus.write_byte_data(cfg.MAX_ADDR, reg, 0x00)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x07, 0x43)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x24)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x03)
            else:
                self.max_chip = "MAX30102"
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x40)
                time.sleep(0.08)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x08, 0x4F)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x03)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x0A, 0x27)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x0C, 0x24)
                self.bus.write_byte_data(cfg.MAX_ADDR, 0x0D, 0x24)
                for reg in (0x04, 0x05, 0x06):
                    self.bus.write_byte_data(cfg.MAX_ADDR, reg, 0x00)
            self.max_ok = True
            self.max_error = ""
        except Exception as exc:
            self.max_ok = False
            self.max_error = f"Offline on 0x57 ({exc})"

    def maybe_reconnect(self) -> None:
        now = time.time()
        if (now - self._last_retry) < 5.0:
            return
        self._last_retry = now
        if self.bus is None:
            self._init_bus()
            return
        if not self.mpu_ok:
            self._init_mpu6050()
        if not self.max_ok:
            self._init_max_sensor()

    @staticmethod
    def _s16(msb: int, lsb: int) -> int:
        v = (msb << 8) | lsb
        return v - 65536 if v >= 32768 else v

    def read_mpu6050(self) -> dict[str, float] | None:
        if not self.mpu_ok or self.bus is None:
            return None
        try:
            d = self.bus.read_i2c_block_data(self.mpu_addr, 0x3B, 14)
            return {
                "ax": self._s16(d[0], d[1]) / 8192.0,
                "ay": self._s16(d[2], d[3]) / 8192.0,
                "az": self._s16(d[4], d[5]) / 8192.0,
                "gx": self._s16(d[8], d[9]) / 65.5,
                "gy": self._s16(d[10], d[11]) / 65.5,
                "gz": self._s16(d[12], d[13]) / 65.5,
            }
        except Exception as exc:
            self.mpu_ok = False
            self.mpu_error = str(exc)
            return None

    def read_max(self) -> dict[str, int] | None:
        if not self.max_ok or self.bus is None:
            return None
        try:
            if self.max_chip == "MAX30100":
                wr = self.bus.read_byte_data(cfg.MAX_ADDR, 0x02) & 0x0F
                rd = self.bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x0F
                n = (wr - rd) & 0x0F
                if n == 0:
                    return None
                ir_val, red_val = 0, 0
                for _ in range(min(n, 8)):
                    d = self.bus.read_i2c_block_data(cfg.MAX_ADDR, 0x05, 4)
                    ir_val = (d[0] << 8) | d[1]
                    red_val = (d[2] << 8) | d[3]
                return {"red": red_val, "ir": ir_val}
            else:
                wr = self.bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x1F
                rd = self.bus.read_byte_data(cfg.MAX_ADDR, 0x06) & 0x1F
                n = (wr - rd) & 0x1F
                if n == 0:
                    return None
                red_val, ir_val = 0, 0
                for _ in range(min(n, 8)):
                    raw = self.bus.read_i2c_block_data(cfg.MAX_ADDR, 0x07, 6)
                    red_val = ((raw[0] & 0x03) << 16) | (raw[1] << 8) | raw[2]
                    ir_val = ((raw[3] & 0x03) << 16) | (raw[4] << 8) | raw[5]
                return {"red": red_val, "ir": ir_val}
        except Exception as exc:
            self.max_ok = False
            self.max_error = str(exc)
            return None


# ==============================================================================
# 4. Simulator Profiles (6 Scenarios)
# ==============================================================================
SIM_SCENARIOS = [
    {"id": 0, "name": "Normal Resting", "target": "NORMAL", "acc_rms": 0.04, "freq": 0.9, "band_ratio": 0.12, "gyro_rms": 2.2, "bpm": 74.0, "spo2": 98.5, "finger": True},
    {"id": 1, "name": "Daily Hand Activity", "target": "NORMAL", "acc_rms": 0.14, "freq": 1.6, "band_ratio": 0.22, "gyro_rms": 18.0, "bpm": 86.0, "spo2": 98.0, "finger": True},
    {"id": 2, "name": "Pre-Ictal Aura", "target": "PRE_ICTAL", "acc_rms": 0.28, "freq": 3.8, "band_ratio": 0.56, "gyro_rms": 34.0, "bpm": 114.0, "spo2": 94.5, "finger": True},
    {"id": 3, "name": "Tonic-Clonic Seizure (Ictal)", "target": "ICTAL", "acc_rms": 0.72, "freq": 6.4, "band_ratio": 0.88, "gyro_rms": 86.0, "bpm": 146.0, "spo2": 88.5, "finger": True},
    {"id": 4, "name": "Severe Ictal + Hypoxia", "target": "ICTAL", "acc_rms": 0.95, "freq": 7.8, "band_ratio": 0.93, "gyro_rms": 108.0, "bpm": 158.0, "spo2": 85.0, "finger": True},
    {"id": 5, "name": "Motion-Only Seizure (No Finger)", "target": "ICTAL", "acc_rms": 0.68, "freq": 5.9, "band_ratio": 0.85, "gyro_rms": 78.0, "bpm": 0.0, "spo2": 0.0, "finger": False},
]


# ==============================================================================
# 5. Main Real-Time Seizure Engine
# ==============================================================================
class SeizureEngine:
    def __init__(self, storage: SeizureStorage, notifier: TelegramNotifier):
        self.storage = storage
        self.notifier = notifier
        self.sensors = SensorHub()
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self.rf_model = None
        self.fast_predict_fn = None
        self.model_summary: dict[str, Any] = {}
        self.reload_model()

        self.mag_buf = deque(maxlen=cfg.WINDOW_SIZE)
        self.hr_buf = deque(maxlen=cfg.WINDOW_SIZE)
        self.red_buf = deque(maxlen=cfg.PPG_BUFFER_SIZE)
        self.ir_buf = deque(maxlen=cfg.PPG_BUFFER_SIZE)
        self.history = deque(maxlen=100)

        self.last_red = 0
        self.last_ir = 0
        self.current_bpm = 75.0
        self.current_spo2 = 98.0
        self.finger_present = False
        self.last_ppg_ac = 0.0

        self.baseline = {"base_bpm": 75.0, "base_spo2": 98.0, "base_acc_rms": 0.03, "calibrated": False, "timestamp": "Default"}
        self._load_baseline()
        self.calibrating = False
        self.cal_end_time = 0.0
        self.cal_acc_samples: list[float] = []
        self.cal_vitals_samples: list[tuple[float, float]] = []

        # Simulation / Manual Injection
        self.sim_active = False
        self.sim_until = 0.0
        self.sim_params: dict[str, Any] = dict(SIM_SCENARIOS[0])

        # 5s - 9s Sustained Seizure Gate
        self.ictal_start_ts: float | None = None
        self.sustained_sec = 0.0
        self.warning_confirmed = False
        self.alert_acknowledged = False
        self.last_tg_alert_ts = 0.0
        self.episode_logged = False
        self.episode_peak = {"risk": 0.0, "bpm": 0.0, "spo2": 100.0, "rms": 0.0, "freq": 0.0}

        self.latest_state: dict[str, Any] = self._make_initial_state()

    def reload_model(self) -> bool:
        with self._lock:
            self.rf_model = None
            self.fast_predict_fn = None
            mp = cfg.REPORTS_DIR / "metrics_summary.json"
            if mp.exists():
                try:
                    self.model_summary = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    self.model_summary = {}
            for p in (cfg.MODEL_PATH, cfg.LEGACY_MODEL_PATH):
                if p.exists():
                    try:
                        loaded = joblib.load(p)
                        self.rf_model = loaded.get("model") if isinstance(loaded, dict) else loaded
                        if isinstance(loaded, dict) and loaded.get("summary"):
                            self.model_summary = loaded["summary"]
                        break
                    except Exception:
                        pass
            if cfg.FAST_FOREST_PATH.exists():
                try:
                    spec = importlib.util.spec_from_file_location("fast_forest", str(cfg.FAST_FOREST_PATH))
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self.fast_predict_fn = mod.fast_predict_proba
                except Exception:
                    self.fast_predict_fn = None
            return bool(self.fast_predict_fn or self.rf_model)

    def _load_baseline(self) -> None:
        if cfg.BASELINE_PATH.exists():
            try:
                self.baseline.update(json.loads(cfg.BASELINE_PATH.read_text(encoding="utf-8")))
            except Exception:
                pass

    def _make_initial_state(self) -> dict[str, Any]:
        s = cfg.load_settings()
        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "LIVE", "status": "NORMAL", "class_id": 0, "class_name": "NORMAL",
            "display_name": cfg.CLASS_DEFS[0]["display_name"], "title_ar": cfg.CLASS_DEFS[0]["title_ar"],
            "level": "CALM", "color": "#10b981",
            "bpm": 0.0, "spo2": 0.0, "finger_present": False, "motion_only_mode": True,
            "ir_raw": 0, "ppg_ac": 0.0,
            "ax": 0.0, "ay": 0.0, "az": 1.0, "gx": 0.0, "gy": 0.0, "gz": 0.0,
            "acc_rms": 0.0, "gyro_rms": 0.0, "dominant_freq": 0.0, "band_ratio": 0.0,
            "prob_normal": 100.0, "prob_pre_ictal": 0.0, "prob_ictal": 0.0,
            "risk_score": 0.0, "inference_ms": 0.05,
            "sustained_sec": 0.0, "sustained_threshold": s["sustained_seconds"],
            "warning_confirmed": False, "calibrating": False, "cal_remaining": 0.0,
            "baseline": self.baseline,
            "hw": {"mpu_ok": self.sensors.mpu_ok, "mpu_addr": hex(self.sensors.mpu_addr), "mpu_error": self.sensors.mpu_error,
                   "max_ok": self.sensors.max_ok, "max_chip": self.sensors.max_chip, "max_error": self.sensors.max_error},
            "model_loaded": bool(self.fast_predict_fn or self.rf_model),
            "fast_forest_active": bool(self.fast_predict_fn),
            "benchmark_acc_pct": round((self.model_summary.get("metrics_multiclass") or {}).get("accuracy", 0.0) * 100.0, 2),
            "telegram_configured": bool(s.get("telegram_token") and s.get("telegram_chat_id")),
            "gemini_configured": bool(s.get("gemini_api_key")),
            "guidance": cfg.CLASS_DEFS[0],
            "sim_active": False, "sim_name": "",
        }

    def predict_vector(self, vec11: list[float]) -> tuple[list[float], float]:
        t0 = time.perf_counter()
        if self.fast_predict_fn is not None:
            probs = [float(x) for x in self.fast_predict_fn(tuple(vec11))]
        elif self.rf_model is not None:
            p = self.rf_model.predict_proba([vec11])[0]
            cmap = {int(c): float(v) for c, v in zip(self.rf_model.classes_, p)}
            probs = [cmap.get(0, 0.0), cmap.get(1, 0.0), cmap.get(2, 0.0)]
        else:
            rms, freq, brat, hr = vec11[2], vec11[5], vec11[7], vec11[8]
            if rms >= 0.40 and freq >= 3.0 and brat >= 0.55:
                probs = [0.02, 0.07, 0.91]
            elif rms >= 0.18 or hr >= 108.0:
                probs = [0.15, 0.72, 0.13]
            else:
                probs = [0.95, 0.04, 0.01]
        ms = round((time.perf_counter() - t0) * 1000.0, 4)
        s = sum(probs) or 1.0
        return [v / s for v in probs], ms

    def eval_manual_params(self, params: dict[str, Any]) -> dict[str, Any]:
        rms = float(params.get("acc_rms", 0.04))
        freq = float(params.get("dominant_freq", 1.0))
        brat = float(params.get("band_ratio", 0.15))
        bpm = float(params.get("bpm", 75.0))
        spo2 = float(params.get("spo2", 98.0))
        # Build realistic 11-feature vector matching extract_features_11
        vec = [
            rms * 0.80, rms * 0.98, rms, rms * 2.85, 2.4,
            freq, (rms ** 2) * brat, brat,
            bpm if bpm >= 40 else self.baseline["base_bpm"],
            2.2 if rms < 0.2 else 6.5,
            0.5 if rms < 0.2 else (12.0 if rms < 0.45 else 24.0),
        ]
        probs, ms = self.predict_vector(vec)
        # Blend physical seizure consistency for manual dry-run clarity
        p0, p1, p2 = probs
        if rms >= 0.45 and freq >= 3.2 and brat >= 0.55:
            p2 = max(p2, 0.88); p1 = min(p1, 0.09); p0 = max(0.01, 1.0 - p2 - p1)
        elif rms >= 0.20 and (freq >= 2.8 or bpm >= 106):
            p1 = max(p1, 0.68); p2 = min(p2, 0.22); p0 = max(0.02, 1.0 - p1 - p2)
        elif rms <= 0.15 and bpm < 100 and spo2 >= 94:
            p0 = max(p0, 0.92); p1 = min(p1, 0.06); p2 = max(0.0, 1.0 - p0 - p1)
        s = p0 + p1 + p2 or 1.0
        p0, p1, p2 = p0 / s, p1 / s, p2 / s
        cid = int(np.argmax([p0, p1, p2]))
        cdef = cfg.CLASS_DEFS[cid]
        risk = round(float(np.clip(p1 * 45.0 + p2 * 100.0, 0.0, 100.0)), 1)
        return {
            "ok": True, "class_id": cid, "class_name": cdef["name"], "display_name": cdef["display_name"],
            "level": cdef["level"], "color": cdef["color"], "inference_ms": ms, "risk_score": risk,
            "prob_normal": round(p0 * 100, 1), "prob_pre_ictal": round(p1 * 100, 1), "prob_ictal": round(p2 * 100, 1),
            "guidance": cdef,
        }

    def start_simulation(self, scenario_id: int, duration: float = 90.0) -> dict[str, Any]:
        sc = next((x for x in SIM_SCENARIOS if x["id"] == int(scenario_id)), SIM_SCENARIOS[0])
        with self._lock:
            self.sim_active = True
            self.sim_until = time.monotonic() + float(duration)
            self.sim_params = dict(sc)
            self.alert_acknowledged = False
            self.storage.log_system_event("SIMULATION", f"Started scenario: {sc['name']} ({duration}s)")
            return {"ok": True, "scenario": sc}

    def inject_manual_live(self, params: dict[str, Any], duration: float = 120.0) -> dict[str, Any]:
        with self._lock:
            self.sim_active = True
            self.sim_until = time.monotonic() + float(duration)
            bpm = float(params.get("bpm", 75.0))
            self.sim_params = {
                "id": 99, "name": "Manual Sensor Lab", "target": "AUTO",
                "acc_rms": float(params.get("acc_rms", 0.05)),
                "freq": float(params.get("dominant_freq", 1.2)),
                "band_ratio": float(params.get("band_ratio", 0.15)),
                "gyro_rms": float(params.get("gyro_rms", 10.0)),
                "bpm": bpm, "spo2": float(params.get("spo2", 98.0)),
                "finger": bpm >= 40.0,
            }
            self.alert_acknowledged = False
            self.storage.log_system_event("MANUAL_INJECT", f"Injected live readings: RMS={self.sim_params['acc_rms']}g, Freq={self.sim_params['freq']}Hz, BPM={bpm}")
            return {"ok": True, "params": self.sim_params}

    def stop_simulation(self) -> dict[str, Any]:
        with self._lock:
            self.sim_active = False
            self.ictal_start_ts = None
            self.sustained_sec = 0.0
            self.warning_confirmed = False
            self.episode_logged = False
            self.storage.log_system_event("LIVE_MODE", "Returned to Live Glove Sensors")
            return {"ok": True}

    def start_calibration(self, duration_sec: int = 8) -> dict[str, Any]:
        with self._lock:
            self.calibrating = True
            self.cal_end_time = time.time() + int(duration_sec)
            self.cal_acc_samples = []
            self.cal_vitals_samples = []
            self.storage.log_system_event("CALIBRATION", f"Started {duration_sec}s personal baseline calibration")
            return {"ok": True, "duration": duration_sec}

    def acknowledge_alert(self) -> dict[str, Any]:
        with self._lock:
            self.alert_acknowledged = True
            self.warning_confirmed = False
            self.ictal_start_ts = None
            self.sustained_sec = 0.0
            self.episode_logged = False
            self.storage.log_system_event("ALERT_ACK", "Seizure alarm acknowledged by caregiver")
            return {"ok": True}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, name="SeizureEngineLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _update_ppg_vitals(self) -> None:
        if len(self.ir_buf) < cfg.SAMPLE_RATE_HZ * 4:
            self.finger_present = False
            self.last_ppg_ac = 0.0
            return
        ir_arr = np.array(self.ir_buf, dtype=np.float64)
        red_arr = np.array(self.red_buf, dtype=np.float64)
        ir_dc = float(np.mean(ir_arr))
        red_dc = float(np.mean(red_arr))
        if ir_dc < 15000 or red_dc < 15000:
            self.finger_present = False
            self.last_ppg_ac = 0.0
            return
        try:
            nyq = 0.5 * cfg.SAMPLE_RATE_HZ
            b, a = signal.butter(2, [0.8 / nyq, 3.5 / nyq], btype="band")
            ir_f = signal.filtfilt(b, a, ir_arr)
            red_f = signal.filtfilt(b, a, red_arr)
            self.last_ppg_ac = round(float(ir_f[-1]) / max(1.0, np.std(ir_f)) * 12.0, 2)
            peaks, _ = signal.find_peaks(ir_f, distance=int(cfg.SAMPLE_RATE_HZ * 0.32), prominence=max(np.std(ir_f) * 0.4, 5.0))
            if len(peaks) >= 2:
                rr = np.diff(peaks) / float(cfg.SAMPLE_RATE_HZ)
                self.current_bpm = round(float(np.clip(60.0 / float(np.mean(rr)), 45.0, 200.0)), 1)
            ir_ac, red_ac = float(np.std(ir_f)), float(np.std(red_f))
            if ir_ac > 0 and red_ac > 0:
                r = (red_ac / red_dc) / (ir_ac / ir_dc)
                self.current_spo2 = round(float(np.clip(110.0 - 25.0 * r, 82.0, 100.0)), 1)
            self.finger_present = True
        except Exception:
            self.finger_present = False

    def _finish_calibration(self) -> None:
        self.calibrating = False
        if not self.cal_acc_samples:
            return
        base_acc = float(np.mean(self.cal_acc_samples))
        if self.cal_vitals_samples:
            arr = np.array(self.cal_vitals_samples, dtype=np.float64)
            base_bpm, base_spo2 = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
        else:
            base_bpm, base_spo2 = self.baseline["base_bpm"], self.baseline["base_spo2"]
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.baseline = {
            "base_bpm": round(base_bpm, 1), "base_spo2": round(base_spo2, 1),
            "base_acc_rms": round(base_acc, 4), "calibrated": True, "timestamp": ts,
        }
        cfg.BASELINE_PATH.write_text(json.dumps(self.baseline, indent=2), encoding="utf-8")
        self.storage.log_calibration({**self.baseline, "samples_count": len(self.cal_acc_samples)})
        self.storage.log_system_event("CALIBRATION_DONE", f"Saved baseline: {base_bpm:.1f} BPM, {base_acc:.4f} g")

    def _run_loop(self) -> None:
        dt_target = 1.0 / cfg.SAMPLE_RATE_HZ
        tick = 0
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            self.sensors.maybe_reconnect()
            mpu = self.sensors.read_mpu6050()
            mx = self.sensors.read_max()
            if mpu is not None:
                mag = math.sqrt(mpu["ax"] ** 2 + mpu["ay"] ** 2 + mpu["az"] ** 2)
                self.mag_buf.append(mag)
            else:
                self.mag_buf.append(1.0)
            if mx is not None:
                self.last_red, self.last_ir = mx["red"], mx["ir"]
            self.red_buf.append(self.last_red)
            self.ir_buf.append(self.last_ir)
            self.hr_buf.append(self.current_bpm if self.finger_present else self.baseline["base_bpm"])

            tick += 1
            if tick % 5 == 0:  # Evaluate & broadcast at 5 Hz
                self._evaluate_tick(mpu, log_db=(tick % cfg.SAMPLE_RATE_HZ == 0))

            elapsed = time.monotonic() - t0
            self._stop_evt.wait(max(0.002, dt_target - elapsed))

    def _evaluate_tick(self, mpu: dict[str, float] | None, log_db: bool = False) -> None:
        now_m = time.monotonic()
        settings = cfg.load_settings()
        sust_thresh = float(settings.get("sustained_seconds", 5.0))

        with self._lock:
            if self.sim_active and now_m < self.sim_until:
                sp = self.sim_params
                mode = "SIMULATION"
                sim_name = sp.get("name", "Simulation")
                acc_rms = max(0.01, sp["acc_rms"] + random.uniform(-0.03, 0.03))
                dom_freq = max(0.2, sp["freq"] + random.uniform(-0.25, 0.25))
                band_ratio = float(np.clip(sp["band_ratio"] + random.uniform(-0.03, 0.03), 0.0, 1.0))
                gyro_rms = max(0.5, sp["gyro_rms"] + random.uniform(-3.0, 3.0))
                finger = bool(sp.get("finger", True))
                bpm = round(sp["bpm"] + random.uniform(-1.3, 1.3), 1) if finger else 0.0
                spo2 = round(float(np.clip(sp["spo2"] + random.uniform(-0.3, 0.3), 75.0, 100.0)), 1) if finger else 0.0
                ir_raw = random.randint(48000, 62000) if finger else 0
                ppg_ac = round(math.sin(now_m * (bpm / 60.0) * 2 * math.pi) * 18.0, 2) if finger else 0.0
                ph = now_m * dom_freq * 2 * math.pi
                ax = round(acc_rms * math.sin(ph), 3)
                ay = round(acc_rms * 0.8 * math.cos(ph * 1.1), 3)
                az = round(1.0 + acc_rms * 0.5 * math.sin(ph * 0.9), 3)
                gx = round(gyro_rms * math.sin(ph), 2)
                gy = round(gyro_rms * 0.7 * math.cos(ph), 2)
                gz = round(gyro_rms * 0.5 * math.sin(ph * 1.3), 2)

                res = self.eval_manual_params({"acc_rms": acc_rms, "dominant_freq": dom_freq, "band_ratio": band_ratio, "bpm": bpm, "spo2": spo2})
                p_norm, p_pre, p_ictal = res["prob_normal"], res["prob_pre_ictal"], res["prob_ictal"]
                inf_ms = res["inference_ms"]
            else:
                self.sim_active = False
                mode = "LIVE"
                sim_name = ""
                self._update_ppg_vitals()
                finger = self.finger_present
                bpm = self.current_bpm if finger else 0.0
                spo2 = self.current_spo2 if finger else 0.0
                ir_raw = int(self.last_ir)
                ppg_ac = self.last_ppg_ac
                ax = round(mpu["ax"], 3) if mpu else 0.0
                ay = round(mpu["ay"], 3) if mpu else 0.0
                az = round(mpu["az"], 3) if mpu else 1.0
                gx = round(mpu["gx"], 2) if mpu else 0.0
                gy = round(mpu["gy"], 2) if mpu else 0.0
                gz = round(mpu["gz"], 2) if mpu else 0.0
                gyro_rms = round(math.sqrt((gx*gx + gy*gy + gz*gz) / 3.0), 2)

                if len(self.mag_buf) >= 25:
                    feats, meta = extract_features_11(np.array(self.mag_buf), np.array(self.hr_buf), fs=float(cfg.SAMPLE_RATE_HZ))
                    acc_rms, dom_freq, band_ratio = meta["acc_rms"], meta["dominant_freq"], meta["band_ratio"]
                    probs, inf_ms = self.predict_vector(feats[0].tolist())
                    p0, p1, p2 = probs
                    if acc_rms <= max(self.baseline["base_acc_rms"] * 1.6, 0.07):
                        p2 *= 0.25; p1 *= 0.45
                        s = p0 + p1 + p2 or 1.0
                        p0, p1, p2 = p0 / s, p1 / s, p2 / s
                    p_norm, p_pre, p_ictal = round(p0 * 100, 1), round(p1 * 100, 1), round(p2 * 100, 1)
                else:
                    acc_rms, dom_freq, band_ratio, inf_ms = 0.0, 0.0, 0.0, 0.05
                    p_norm, p_pre, p_ictal = 100.0, 0.0, 0.0

                if self.calibrating:
                    self.cal_acc_samples.append(acc_rms)
                    if finger:
                        self.cal_vitals_samples.append((bpm, spo2))
                    if time.time() >= self.cal_end_time:
                        self._finish_calibration()

            risk_score = round(float(np.clip((p_pre * 0.45) + p_ictal, 0.0, 100.0)), 1)

            # 5-to-9 Second Sustained Seizure Confirmation Gate
            is_ictal_now = (p_ictal >= 55.0) or (risk_score >= 68.0)
            if is_ictal_now:
                if self.ictal_start_ts is None:
                    self.ictal_start_ts = now_m
                    self.episode_logged = False
                    self.episode_peak = {"risk": risk_score, "bpm": bpm, "spo2": spo2 or 100.0, "rms": acc_rms, "freq": dom_freq}
                self.sustained_sec = round(now_m - self.ictal_start_ts, 1)
                self.episode_peak["risk"] = max(self.episode_peak["risk"], risk_score)
                self.episode_peak["rms"] = max(self.episode_peak["rms"], acc_rms)
                self.episode_peak["freq"] = dom_freq
                if finger:
                    self.episode_peak["bpm"] = max(self.episode_peak["bpm"], bpm)
                    self.episode_peak["spo2"] = min(self.episode_peak["spo2"], spo2)

                if self.sustained_sec >= sust_thresh and not self.alert_acknowledged:
                    self.warning_confirmed = True
                    status = "SEIZURE_ALERT"
                    cid = 2
                else:
                    status = "ICTAL_CONFIRMING"
                    cid = 2
            else:
                self.ictal_start_ts = None
                self.sustained_sec = 0.0
                self.warning_confirmed = False
                self.alert_acknowledged = False
                self.episode_logged = False
                if p_pre >= 45.0 or risk_score >= 38.0:
                    status = "PRE_ICTAL_WARNING"
                    cid = 1
                else:
                    status = "NORMAL"
                    cid = 0

            cdef = cfg.CLASS_DEFS[cid]
            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            state = {
                "timestamp": ts_str, "mode": mode, "status": status,
                "class_id": cid, "class_name": cdef["name"], "display_name": cdef["display_name"],
                "title_ar": cdef["title_ar"], "level": cdef["level"], "color": cdef["color"],
                "bpm": bpm, "spo2": spo2, "finger_present": finger, "motion_only_mode": not finger,
                "ir_raw": ir_raw, "ppg_ac": ppg_ac,
                "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
                "acc_rms": round(acc_rms, 4), "gyro_rms": round(gyro_rms, 2),
                "dominant_freq": round(dom_freq, 2), "band_ratio": round(band_ratio, 3),
                "prob_normal": p_norm, "prob_pre_ictal": p_pre, "prob_ictal": p_ictal,
                "risk_score": risk_score, "inference_ms": inf_ms,
                "sustained_sec": self.sustained_sec, "sustained_threshold": sust_thresh,
                "warning_confirmed": self.warning_confirmed,
                "calibrating": self.calibrating,
                "cal_remaining": max(0.0, round(self.cal_end_time - time.time(), 1)) if self.calibrating else 0.0,
                "baseline": self.baseline,
                "hw": {"mpu_ok": self.sensors.mpu_ok, "mpu_addr": hex(self.sensors.mpu_addr), "mpu_error": self.sensors.mpu_error,
                       "max_ok": self.sensors.max_ok, "max_chip": self.sensors.max_chip, "max_error": self.sensors.max_error},
                "model_loaded": bool(self.fast_predict_fn or self.rf_model),
                "fast_forest_active": bool(self.fast_predict_fn),
                "benchmark_acc_pct": round((self.model_summary.get("metrics_multiclass") or {}).get("accuracy", 0.0) * 100.0, 2),
                "telegram_configured": bool(settings.get("telegram_token") and settings.get("telegram_chat_id")),
                "gemini_configured": bool(settings.get("gemini_api_key")),
                "guidance": cdef, "sim_active": self.sim_active, "sim_name": sim_name,
            }
            self.latest_state = state

            # Trigger Telegram + SQLite Alert once sustained >= 5..9s
            if self.warning_confirmed and not self.episode_logged:
                self.episode_logged = True
                tg_ok = False
                if settings.get("telegram_enabled", True) and (now_m - self.last_tg_alert_ts) >= cfg.TELEGRAM_COOLDOWN_SECONDS:
                    self.last_tg_alert_ts = now_m
                    msg_txt = self.notifier.format_seizure_emergency(state)
                    threading.Thread(target=self.notifier.send_message, args=(msg_txt,), daemon=True).start()
                    tg_ok = bool(settings.get("telegram_token") and settings.get("telegram_chat_id"))
                self.storage.log_alert({
                    "timestamp": ts_str, "event_type": f"Confirmed Seizure ({mode})",
                    "peak_risk": self.episode_peak["risk"], "peak_bpm": self.episode_peak["bpm"],
                    "min_spo2": self.episode_peak["spo2"] if self.episode_peak["spo2"] < 100 else 0.0,
                    "acc_rms": self.episode_peak["rms"], "dominant_freq": self.episode_peak["freq"],
                    "duration_sec": self.sustained_sec, "telegram_sent": tg_ok,
                    "notes": f"Sustained >= {sust_thresh:.0f}s gate triggered",
                })

            self.history.append({
                "t": ts_str[11:], "acc_rms": state["acc_rms"], "risk": state["risk_score"],
                "p_norm": p_norm, "p_pre": p_pre, "p_ictal": p_ictal,
                "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
                "freq": state["dominant_freq"], "band_pct": round(band_ratio * 100, 1),
                "ppg": ppg_ac, "bpm": bpm if finger else None, "spo2": spo2 if finger else None,
            })

            if log_db:
                self.storage.log_telemetry(state)

    def ask_ai_consultant(self, user_text: str) -> dict[str, Any]:
        txt = (user_text or "").strip()
        if not txt:
            return {"ok": False, "error": "Empty message"}
        self.storage.log_chat("user", txt)
        s = cfg.load_settings()
        api_key = str(s.get("gemini_api_key", "")).strip()
        st = self.latest_state
        reply = ""

        if api_key and genai is not None:
            snap_json = json.dumps(
                {k: st.get(k) for k in ("status", "mode", "risk_score", "prob_normal", "prob_pre_ictal", "prob_ictal",
                                        "bpm", "spo2", "finger_present", "acc_rms", "dominant_freq", "band_ratio",
                                        "sustained_sec", "sustained_threshold", "warning_confirmed")},
                ensure_ascii=False,
            )
            sys_inst = (
                "You are NEXTRONIC Seizure Guard AI Assistant (non-diagnostic assistive prototype). "
                "Reply clearly and empathetically in the same language as the user (Egyptian Arabic or English). "
                "Use the live sensor snapshot below to explain current vitals, seizure probability, sustained confirmation timer, "
                "and practical safety steps.\nLive State:\n" + snap_json
            )
            try:
                client = genai.Client(api_key=api_key)
                for mname in cfg.GEMINI_TEXT_MODELS:
                    try:
                        resp = client.models.generate_content(
                            model=mname, contents=txt,
                            config=types.GenerateContentConfig(system_instruction=sys_inst, temperature=0.3),
                        )
                        if resp.text:
                            reply = resp.text.strip()
                            break
                    except Exception:
                        continue
            except Exception:
                reply = ""

        if not reply:
            reply = "\n".join([
                f"ملخص الحالة اللحظية من قفاز NEXTRONIC ({st.get('status')} — الخطورة {st.get('risk_score')}%):",
                f"• احتمالات الذكاء الاصطناعي: Normal {st.get('prob_normal')}% | Pre-Ictal {st.get('prob_pre_ictal')}% | Ictal {st.get('prob_ictal')}%",
                f"• النبض: {st.get('bpm') if st.get('finger_present') else '--'} BPM | الأكسجين: {st.get('spo2') if st.get('finger_present') else '--'}%",
                f"• الحركة: Accel RMS = {st.get('acc_rms')} g | التردد السائد = {st.get('dominant_freq')} Hz (نسبة نطاق الصرع 3–12Hz: {round(st.get('band_ratio',0)*100,1)}%)",
                f"• عداد التأكيد المستمر: {st.get('sustained_sec')}s / {st.get('sustained_threshold')}s",
                f"• التوصية: {st.get('guidance', {}).get('headline', '')}",
                "*(أضف GEMINI_API_KEY في تبويب الإعدادات لتفعيل الردود التفاعلية الكاملة من Gemini)*",
            ])
        self.storage.log_chat("assistant", reply)
        return {"ok": True, "reply": reply}
