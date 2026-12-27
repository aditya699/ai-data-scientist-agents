"""Paths and settings."""

import os
from pathlib import Path

import yaml

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR") or ROOT / "data")
CONFIG = yaml.safe_load((ROOT / "app" / "config.yaml").read_text(encoding="utf-8"))
