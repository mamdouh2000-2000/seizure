# -*- coding: utf-8 -*-
"""Central Configuration for NEXTRONIC Smart Seizure Detection Glove v3."""
from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SAMPLE_CSV_PATH = BASE_DIR / "sample_dataset.csv"
EXPANDED_CSV_PATH = DATA_DIR / "seizure_300k_dataset.csv"
MODEL_PATH = MODELS_DIR / "seizure_rf_model.joblib"
LEGACY_MODEL_PATH = BASE_DIR / "seizure_rf_model.joblib"
FAST_FOREST_PATH = MODELS_DIR / "fast_forest.py"
BASELINE_PATH = BASE_DIR / "baseline_profile.json"
DB_PATH = BASE_DIR / "seizure_events.db"
SETTINGS_PATH = BASE_DIR / "seizure_settings.json"
ENV_FILE = BASE_DIR / ".env"

# --- Brand Identity ---
BRAND_NAME = "NEXTRONIC Seizure Guard"
BRAND_BADGE = "NX"
BRAND_SUBTITLE = "Smart Wearable Glove for Real-Time Seizure Detection Using Edge AI & Optical PPG"

# --- Hardware I2C & Sampling ---
I2C_BUS_ID = 1
MPU6050_CANDIDATES = (0x68, 0x69)
MAX_ADDR = 0x57
SAMPLE_RATE_HZ = 25          # 25 Hz (matches OSDB & extract_features_11)
WINDOW_SIZE = 125            # 5 seconds x 25 Hz
PPG_BUFFER_SIZE = 250        # 10 seconds optical PPG buffer

# --- Network & Cloud ---
HTTP_PORT = int(os.getenv("SEIZURE_HTTP_PORT", "8080"))
WS_PORT = int(os.getenv("SEIZURE_WS_PORT", "8765"))
DEFAULT_GH_REPO = os.getenv("GITHUB_REPO", "mamdouh2000-2000/seizure")

# --- Sustained Seizure Alert Window (5s to 9s configurable) ---
DEFAULT_SUSTAINED_SECONDS = 5.0
MIN_SUSTAINED_SECONDS = 5.0
MAX_SUSTAINED_SECONDS = 9.0
TELEGRAM_COOLDOWN_SECONDS = 30.0

# --- 3 Core AI Classes ---
CLASS_DEFS = [
    {
        "class_id": 0,
        "name": "NORMAL",
        "display_name": "Normal & Steady",
        "title_ar": "حالة طبيعية ومستقرة",
        "level": "CALM",
        "color": "#10b981",
        "headline": "Normal resting or daily hand movement with balanced cardiac rhythm.",
        "steps": [
            "Continuous 25 Hz MPU6050 + MAX30100/102 monitoring is active.",
            "No rhythmic 3–12 Hz ictal tremor signature detected.",
            "Keep the glove snugly secured for reliable optical PPG tracking."
        ],
        "tip": "Run an 8-second baseline calibration whenever a new user wears the glove."
    },
    {
        "class_id": 1,
        "name": "PRE_ICTAL",
        "display_name": "Pre-Ictal Warning",
        "title_ar": "تحذير ما قبل النوبة (Pre-Ictal)",
        "level": "WARNING",
        "color": "#f59e0b",
        "headline": "Autonomic heart-rate elevation or early irregular tremor detected.",
        "steps": [
            "Ask the user to sit or lie down safely away from sharp objects.",
            "Monitor the 5–9 second sustained confirmation timer closely.",
            "Keep a caregiver nearby in case motor activity escalates to Ictal."
        ],
        "tip": "Pre-Ictal warnings allow early protective positioning before full onset."
    },
    {
        "class_id": 2,
        "name": "ICTAL",
        "display_name": "Ictal Seizure Pattern",
        "title_ar": "رصد نوبة صرع نشطة (Ictal)",
        "level": "CRITICAL",
        "color": "#ef4444",
        "headline": "Sustained rhythmic 3–12 Hz motor oscillation with autonomic surge detected!",
        "steps": [
            "URGENT: Clear the area around the person and place something soft under their head.",
            "Turn the person gently onto their side (recovery position) to keep airway clear.",
            "Do NOT restrain movements or put anything in their mouth; time the episode.",
            "Call emergency medical services if seizure lasts > 5 minutes or breathing is impaired."
        ],
        "tip": "Once sustained for 5–9 seconds, an organized emergency alert is sent automatically to Telegram."
    }
]

FEATURE_NAMES_11 = [
    "acc_mean", "acc_std", "acc_rms", "acc_ptp", "acc_crest",
    "dominant_freq", "seizure_band_power", "seizure_band_ratio",
    "hr_mean", "hr_std", "hr_delta"
]

GEMINI_TEXT_MODELS = [
    os.getenv("GEMINI_ANALYSIS_MODEL", "gemini-2.5-flash"),
    "gemini-2.0-flash",
    "gemini-2.5-pro",
]


def load_env_map() -> dict[str, str]:
    out: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_settings() -> dict:
    env_m = load_env_map()
    defaults = {
        "telegram_token": os.getenv("TELEGRAM_BOT_TOKEN", env_m.get("TELEGRAM_BOT_TOKEN", "")),
        "telegram_chat_id": os.getenv("TELEGRAM_CHAT_ID", env_m.get("TELEGRAM_CHAT_ID", "")),
        "telegram_enabled": True,
        "sustained_seconds": DEFAULT_SUSTAINED_SECONDS,
        "gemini_api_key": os.getenv("GEMINI_API_KEY", env_m.get("GEMINI_API_KEY", "")),
        "github_repo": os.getenv("GITHUB_REPO", env_m.get("GITHUB_REPO", DEFAULT_GH_REPO)),
        "github_token": os.getenv("GITHUB_TOKEN", env_m.get("GITHUB_TOKEN", "")),
        "patient_name": "NEXTRONIC User",
        "emergency_note": "أرجوكم تعالوا ساعدوا فوراً — تم رصد نوبة صرع مؤكدة!",
    }
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                defaults.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass
    # Clamp sustained_seconds to 5..9s
    try:
        s_val = float(defaults.get("sustained_seconds", DEFAULT_SUSTAINED_SECONDS))
    except Exception:
        s_val = DEFAULT_SUSTAINED_SECONDS
    defaults["sustained_seconds"] = max(MIN_SUSTAINED_SECONDS, min(MAX_SUSTAINED_SECONDS, s_val))
    return defaults


def save_settings(patch: dict) -> dict:
    cur = load_settings()
    for k, v in patch.items():
        if v is None:
            continue
        if k in ("telegram_token", "gemini_api_key", "github_token") and str(v).strip() == "":
            continue
        cur[k] = v
    try:
        cur["sustained_seconds"] = max(MIN_SUSTAINED_SECONDS, min(MAX_SUSTAINED_SECONDS, float(cur["sustained_seconds"])))
    except Exception:
        cur["sustained_seconds"] = DEFAULT_SUSTAINED_SECONDS
    SETTINGS_PATH.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    return cur
