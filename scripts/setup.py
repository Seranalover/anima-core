"""Anima Core 一键初始化脚本：建独立 .venv、装依赖、拉取本地 ONNX 模型、部署 Antigravity 插件并运行测试。"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _venv_python(venv_dir: Path) -> Path:
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup Anima Core environment and Antigravity plugin.")
    parser.add_argument("--skip-model", action="store_true", help="Skip downloading ONNX embedding model (use BM25 only)")
    parser.add_argument("--no-presets", action="store_true", help="Skip seeding starter persona presets when DB is empty")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running unit tests")
    args = parser.parse_args()

    venv_dir = PROJECT_ROOT / ".venv"
    py_exe = _venv_python(venv_dir)
    if not py_exe.exists():
        print(f"Creating isolated virtualenv at {venv_dir} ...")
        _run([sys.executable, "-m", "venv", str(venv_dir)])

    ort_spec = "onnxruntime==1.20.1" if platform.system() == "Windows" else "onnxruntime>=1.18,<1.32"
    _run([
        str(py_exe),
        "-m",
        "pip",
        "install",
        "--upgrade",
        ort_spec,
        "numpy>=1.26",
        "tokenizers>=0.19",
        "huggingface_hub>=0.24",
    ])

    if not args.skip_model:
        _run([str(py_exe), str(PROJECT_ROOT / "scripts" / "download_model.py")])

    _run([str(py_exe), str(PROJECT_ROOT / "scripts" / "install_agy_plugin.py")])

    if not args.no_presets:
        seed_code = (
            "import sys; sys.path.insert(0, r'" + str(PROJECT_ROOT) + "'); "
            "from anima_core.engine import AnimaEngine; "
            "from anima_core.presets import seed_default_personas; "
            "e = AnimaEngine(); "
            "seeded = seed_default_personas(e, only_if_empty=True); "
            "e.close(); "
            "print('Seeded starter personas:', seeded if seeded else 'skipped (existing personas found)')"
        )
        _run([str(py_exe), "-c", seed_code])

    if not args.skip_tests:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        _run([str(py_exe), "-m", "unittest", "discover", "-s", str(PROJECT_ROOT / "tests"), "-v"], env=env)

    print("\nAnima Core setup completed!")
    print("Tip: Open a new Antigravity conversation (or restart MCP server) to activate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
