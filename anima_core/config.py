"""Anima Core 配置管理。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

def _resolve_default_data_dir() -> Path:
    """Resolve default data dir: keep local workspace .anima-core when running from source, else ~/.anima-core."""
    source_data_dir = Path(__file__).resolve().parent.parent.parent / ".anima-core"
    if (
        "site-packages" not in Path(__file__).resolve().parts
        and source_data_dir.exists()
    ):
        return source_data_dir
    return Path.home() / ".anima-core"


DEFAULT_DATA_DIR = _resolve_default_data_dir()
DEFAULT_EMBEDDING_REPO = "Xenova/bge-small-zh-v1.5"
DEFAULT_EMBEDDING_FILE = "onnx/model_quantized.onnx"

EXPERIENCE_PRESETS: dict[str, dict[str, int | float]] = {
    "eco": {
        "recall_limit": 3,
        "core_limit": 3,
        "style_limit": 4,
        "continuity_max_turns": 1,
        "continuity_window_hours": 6.0,
        "example_max_turns": 1,
    },
    "balanced": {
        "recall_limit": 5,
        "core_limit": 4,
        "style_limit": 6,
        "continuity_max_turns": 2,
        "continuity_window_hours": 12.0,
        "example_max_turns": 2,
    },
    "immersive": {
        "recall_limit": 10,
        "core_limit": 6,
        "style_limit": 10,
        "continuity_max_turns": 4,
        "continuity_window_hours": 24.0,
        "example_max_turns": 6,
    },
}


@dataclass
class AnimaConfig:
    """Anima Core 运行时配置。"""

    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("ANIMA_DATA_DIR", str(DEFAULT_DATA_DIR))))
    db_path: Path | None = None
    model_dir: Path | None = None
    embedding_repo: str = field(
        default_factory=lambda: os.environ.get("ANIMA_EMBEDDING_REPO", DEFAULT_EMBEDDING_REPO)
    )
    embedding_file: str = field(
        default_factory=lambda: os.environ.get("ANIMA_EMBEDDING_FILE", DEFAULT_EMBEDDING_FILE)
    )
    embedding_enabled: bool = field(
        default_factory=lambda: os.environ.get("ANIMA_EMBEDDING_DISABLED", "0") != "1"
    )
    auto_download_model: bool = field(
        default_factory=lambda: os.environ.get("ANIMA_AUTO_DOWNLOAD", "0") == "1"
    )
    auto_capture_memories: bool = field(
        default_factory=lambda: os.environ.get("ANIMA_AUTO_CAPTURE", "1") != "0"
    )
    update_check_enabled: bool = field(
        default_factory=lambda: os.environ.get("ANIMA_UPDATE_CHECK", "1").strip().lower() not in ("0", "false", "off", "no")
    )
    distill_mode: str = field(
        default_factory=lambda: os.environ.get("ANIMA_DISTILL_MODE", "auto")
    )
    distill_base_url: str = field(
        default_factory=lambda: os.environ.get("ANIMA_DISTILL_BASE_URL", "")
    )
    distill_api_key: str = field(
        default_factory=lambda: os.environ.get("ANIMA_DISTILL_API_KEY", "")
    )
    distill_model: str = field(
        default_factory=lambda: os.environ.get("ANIMA_DISTILL_MODEL", "")
    )
    distill_timeout_sec: float = field(
        default_factory=lambda: float(os.environ.get("ANIMA_DISTILL_TIMEOUT", "15.0"))
    )
    default_scenario: str = "work"
    default_persona: str = "none"
    recall_limit: int = 5
    core_limit: int = 4
    style_limit: int = 6
    gap_hint_hours: float = 2.0
    handoff_ttl_hours: float = 48.0
    continuity_window_hours: float = 12.0
    continuity_max_turns: int = 2
    continuity_diary_hours: float = 24.0
    example_max_turns: int = 2

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        if self.db_path is None:
            self.db_path = self.data_dir / "anima.db"
        else:
            self.db_path = Path(self.db_path)
        if self.model_dir is None:
            self.model_dir = self.data_dir / "models" / self.embedding_repo.replace("/", "--")
        else:
            self.model_dir = Path(self.model_dir)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        assert self.db_path is not None and self.model_dir is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, data_dir: Path | None = None) -> "AnimaConfig":
        base = Path(data_dir) if data_dir else Path(os.environ.get("ANIMA_DATA_DIR", str(DEFAULT_DATA_DIR)))
        cfg_file = base / "config.json"
        kwargs: dict = {"data_dir": base}
        if cfg_file.exists():
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                for key in (
                    "embedding_repo",
                    "embedding_file",
                    "embedding_enabled",
                    "auto_download_model",
                    "auto_capture_memories",
                    "update_check_enabled",
                    "distill_mode",
                    "distill_base_url",
                    "distill_api_key",
                    "distill_model",
                    "distill_timeout_sec",
                    "default_scenario",
                    "default_persona",
                    "recall_limit",
                    "core_limit",
                    "style_limit",
                    "gap_hint_hours",
                    "handoff_ttl_hours",
                    "continuity_window_hours",
                    "continuity_max_turns",
                    "continuity_diary_hours",
                    "example_max_turns",
                ):
                    if key in raw:
                        kwargs[key] = raw[key]
            except Exception:
                pass
        return cls(**kwargs)


def detect_experience_preset(cfg: AnimaConfig) -> str:
    """识别当前配置匹配的体验档位（eco | balanced | immersive | custom）。"""
    for name, vals in EXPERIENCE_PRESETS.items():
        if (
            int(cfg.recall_limit) == int(vals["recall_limit"])
            and int(cfg.core_limit) == int(vals["core_limit"])
            and int(cfg.style_limit) == int(vals["style_limit"])
            and int(cfg.continuity_max_turns) == int(vals["continuity_max_turns"])
            and abs(float(cfg.continuity_window_hours) - float(vals["continuity_window_hours"])) < 1e-6
            and int(cfg.example_max_turns) == int(vals["example_max_turns"])
        ):
            return name
    return "custom"


def save_config_fields(data_dir: Path, updates: dict) -> dict:
    """将指定配置项合并写入 data_dir/config.json。"""
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    cfg_file = base / "config.json"
    current: dict = {}
    if cfg_file.exists():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                current = loaded
        except Exception:
            current = {}
    current.update(updates)
    cfg_file.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current
