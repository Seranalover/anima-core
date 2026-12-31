"""版本更新检查（24h 独立用户缓存，非阻塞）与一键升级执行器。"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import __version__

PYPI_PACKAGE_NAME = "anima-core-engine"
PYPI_JSON_URL = f"https://pypi.org/pypi/{PYPI_PACKAGE_NAME}/json"
DEFAULT_CHECK_TTL_SEC = 24 * 3600.0
DEFAULT_CHECK_TIMEOUT_SEC = 4.0
DEFAULT_UPGRADE_TIMEOUT_SEC = 90.0

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:([a-zA-Z0-9._-]+))?$")
_BG_LOCK = threading.Lock()
_BG_INFLIGHT: set[str] = set()


def parse_version_tuple(raw: str | None) -> tuple[int, int, int] | None:
    """解析标准三段稳定版本号 (major, minor, patch)；预发布版本返回 None。"""
    if not raw or not isinstance(raw, str):
        return None
    m = _SEMVER_RE.match(raw.strip())
    if not m:
        return None
    if m.group(4):
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def is_newer_version(candidate: str | None, current: str | None) -> bool:
    cand = parse_version_tuple(candidate)
    curr = parse_version_tuple(current)
    if cand is None or curr is None:
        return False
    return cand > curr


def resolve_update_cache_path(env: dict[str, str] | None = None) -> Path:
    """独立于 dataDir 的用户级缓存文件路径。"""
    e = env if env is not None else os.environ
    explicit = (e.get("ANIMA_CACHE_DIR") or "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve() / "update_check.json"

    if sys.platform == "win32":
        local_app = (e.get("LOCALAPPDATA") or "").strip()
        if local_app:
            return Path(local_app) / "anima-core" / "cache" / "update_check.json"
        return Path.home() / ".cache" / "anima-core" / "update_check.json"

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "anima-core" / "update_check.json"

    xdg = (e.get("XDG_CACHE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "anima-core" / "update_check.json"


def is_update_check_enabled(config: Any = None, env: dict[str, str] | None = None) -> bool:
    e = env if env is not None else os.environ
    raw_env = (e.get("ANIMA_UPDATE_CHECK") or "").strip().lower()
    if raw_env in ("0", "false", "off", "no"):
        return False
    if raw_env in ("1", "true", "on", "yes"):
        return True
    if config is not None and hasattr(config, "update_check_enabled"):
        return bool(config.update_check_enabled)
    return True


def detect_install_mode(
    *,
    executable: str | None = None,
    package_file: str | None = None,
    prefix: str | None = None,
    base_prefix: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """识别当前安装形态：source / dsh_managed_venv / uvx / pipx / venv / pip。"""
    e = env if env is not None else os.environ
    exe = Path(executable or sys.executable).resolve()
    exe_str = str(exe).replace("\\", "/").lower()
    pkg_path = Path(package_file or __file__).resolve()
    repo_root = pkg_path.parent.parent

    # 1. 源码 Git 检出
    if "site-packages" not in pkg_path.parts and (repo_root / ".git").exists():
        return {
            "mode": "source",
            "executable": str(exe),
            "repo_root": str(repo_root),
            "can_one_click_upgrade": True,
        }

    # 2. DSH 托管 venv
    dsh_home_raw = (e.get("DSH_HOME") or "").strip()
    dsh_home = Path(dsh_home_raw).expanduser().resolve() if dsh_home_raw else (Path.home() / ".dsh").resolve()
    managed_venv = (dsh_home / "anima-core" / "runtime" / "venv").resolve()
    try:
        exe.relative_to(managed_venv)
        return {
            "mode": "dsh_managed_venv",
            "executable": str(exe),
            "venv_dir": str(managed_venv),
            "can_one_click_upgrade": True,
        }
    except ValueError:
        pass

    # 3. uvx / uv tools 缓存环境
    if (
        "/uv/cache/archive" in exe_str
        or "/uv/tools/" in exe_str
        or "/.cache/uv/" in exe_str
        or "/appdata/local/uv/cache/" in exe_str
    ):
        return {
            "mode": "uvx",
            "executable": str(exe),
            "can_one_click_upgrade": True,
        }

    # 4. pipx 环境
    if "/pipx/venvs/" in exe_str:
        return {
            "mode": "pipx",
            "executable": str(exe),
            "can_one_click_upgrade": True,
        }

    # 5. 普通 venv / pip
    eff_prefix = prefix if prefix is not None else sys.prefix
    eff_base = base_prefix if base_prefix is not None else sys.base_prefix
    mode = "venv" if str(eff_prefix) != str(eff_base) else "pip"
    return {
        "mode": mode,
        "executable": str(exe),
        "can_one_click_upgrade": True,
    }


def _read_cache(cache_path: Path) -> dict[str, Any] | None:
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _write_cache(cache_path: Path, payload: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass


def fetch_latest_pypi_version(timeout_sec: float = DEFAULT_CHECK_TIMEOUT_SEC) -> str:
    """从 PyPI JSON API 获取最新稳定版本号。"""
    req = urllib.request.Request(
        PYPI_JSON_URL,
        headers={"User-Agent": f"anima-core/{__version__}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    info_ver = str((data.get("info") or {}).get("version") or "").strip()
    releases = data.get("releases") or {}
    best_ver: str | None = None
    best_tuple: tuple[int, int, int] | None = None
    for ver, files in releases.items():
        vt = parse_version_tuple(ver)
        if vt is None:
            continue
        if isinstance(files, list) and files and all(bool(f.get("yanked")) for f in files if isinstance(f, dict)):
            continue
        if best_tuple is None or vt > best_tuple:
            best_tuple = vt
            best_ver = ver

    if best_ver:
        return best_ver
    if parse_version_tuple(info_ver):
        return info_ver
    raise ValueError("PyPI response did not contain a valid stable version")


def _install_target_key(install_info: dict[str, Any]) -> str:
    """生成用于隔离升级状态的安装目标键（区分不同宿主/虚拟环境/源码仓）。"""
    mode = str(install_info.get("mode") or "unknown")
    raw = (
        str(install_info.get("repo_root") or "")
        if mode == "source"
        else str(install_info.get("executable") or "")
    )
    norm = raw.replace("\\", "/").rstrip("/")
    if sys.platform == "win32":
        norm = norm.lower()
    return f"{mode}:{norm}"


def _read_disk_package_version(install_info: dict[str, Any]) -> str | None:
    """仅当检查当前进程自身环境且非 source/uvx 时，读取磁盘上已安装的包元数据版本。"""
    mode = str(install_info.get("mode") or "")
    if mode in ("source", "uvx"):
        return None
    exe = str(install_info.get("executable") or "").strip()
    if not exe:
        return None
    try:
        same_exe = os.path.normcase(os.path.realpath(exe)) == os.path.normcase(os.path.realpath(sys.executable))
    except Exception:
        same_exe = False
    if not same_exe:
        return None
    try:
        ver = importlib.metadata.version(PYPI_PACKAGE_NAME).strip()
        return ver if parse_version_tuple(ver) is not None else None
    except Exception:
        return None


def _format_check_payload(
    *,
    current_version: str,
    enabled: bool,
    install_info: dict[str, Any],
    cache_data: dict[str, Any] | None,
    checking: bool = False,
    from_cache: bool = False,
    installed_version_fn: Callable[[dict[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
    latest = str((cache_data or {}).get("latest_version") or "").strip() or None
    ok = bool((cache_data or {}).get("ok")) if cache_data else False
    error = str((cache_data or {}).get("error") or "").strip() or None
    checked_at = (cache_data or {}).get("checked_at")

    # 仅读取当前安装目标自身的 upgraded_by_target 记录，忽略历史全局裸字段 upgraded_to，防止跨宿主串扰。
    target_key = _install_target_key(install_info)
    upgraded_map = (cache_data or {}).get("upgraded_by_target")
    cached_upgraded = (
        str(upgraded_map.get(target_key) or "").strip() or None
        if isinstance(upgraded_map, dict)
        else None
    )
    disk_probe = installed_version_fn or _read_disk_package_version
    disk_ver = disk_probe(install_info)

    upgraded_to: str | None = None
    if disk_ver and parse_version_tuple(disk_ver) is not None:
        # 可直读磁盘元数据时以实盘为准，避免手动降级/重装后仍假报待重启。
        if is_newer_version(disk_ver, current_version):
            upgraded_to = disk_ver
    elif cached_upgraded and is_newer_version(cached_upgraded, current_version):
        upgraded_to = cached_upgraded

    pending_restart = bool(upgraded_to)
    effective_current = upgraded_to if pending_restart and upgraded_to else current_version
    has_update = bool(enabled and ok and latest and is_newer_version(latest, effective_current))

    if not enabled:
        status = "disabled"
    elif checking and not cache_data:
        status = "checking"
    elif pending_restart:
        status = "pending_restart"
    elif has_update:
        status = "update_available"
    elif ok:
        status = "up_to_date"
    elif error:
        status = "error"
    else:
        status = "idle"

    return {
        "enabled": enabled,
        "status": status,
        "current_version": current_version,
        "latest_version": latest,
        "has_update": has_update,
        "pending_restart": pending_restart,
        "upgraded_to": upgraded_to if pending_restart else None,
        "checked_at": checked_at,
        "from_cache": from_cache,
        "checking": checking,
        "error": error if not ok else None,
        "install_mode": install_info["mode"],
        "can_one_click_upgrade": bool(install_info.get("can_one_click_upgrade", True)),
        "release_url": f"https://github.com/Seranalover/anima-core/releases/tag/v{latest}" if latest else None,
    }


def _preserve_upgraded_map(existing: dict[str, Any]) -> dict[str, str]:
    raw = existing.get("upgraded_by_target")
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): str(v).strip()
        for k, v in raw.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }


def _fetch_and_store(
    *,
    cache_path: Path,
    fetcher: Callable[[float], str],
    timeout_sec: float,
    now_fn: Callable[[], float],
) -> dict[str, Any]:
    existing = _read_cache(cache_path) or {}
    upgraded_map = _preserve_upgraded_map(existing)
    ts = float(now_fn())
    try:
        latest = str(fetcher(timeout_sec)).strip()
        if parse_version_tuple(latest) is None:
            raise ValueError(f"Invalid version returned: {latest!r}")
        record: dict[str, Any] = {
            "ok": True,
            "latest_version": latest,
            "checked_at": ts,
            "error": None,
        }
    except Exception as exc:
        record = {
            "ok": False,
            "latest_version": existing.get("latest_version"),
            "checked_at": ts,
            "error": str(exc)[:240],
        }
    if upgraded_map:
        record["upgraded_by_target"] = upgraded_map
    _write_cache(cache_path, record)
    return record


def check_for_updates(
    *,
    config: Any = None,
    current_version: str | None = None,
    force: bool = False,
    non_blocking: bool = True,
    ttl_sec: float = DEFAULT_CHECK_TTL_SEC,
    timeout_sec: float = DEFAULT_CHECK_TIMEOUT_SEC,
    cache_path: Path | None = None,
    fetcher: Callable[[float], str] | None = None,
    now_fn: Callable[[], float] | None = None,
    env: dict[str, str] | None = None,
    install_info: dict[str, Any] | None = None,
    installed_version_fn: Callable[[dict[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
    """检查更新：支持 24h 缓存（含失败缓存）、非阻塞后台刷新与关闭开关。"""
    curr = current_version or __version__
    eff_install = install_info or detect_install_mode(env=env)
    enabled = is_update_check_enabled(config, env=env)
    cpath = cache_path or resolve_update_cache_path(env=env)
    clock = now_fn or time.time

    if not enabled:
        return _format_check_payload(
            current_version=curr,
            enabled=False,
            install_info=eff_install,
            cache_data=None,
        )

    cached = _read_cache(cpath)
    now_ts = float(clock())
    cache_fresh = False
    if cached and isinstance(cached.get("checked_at"), (int, float)):
        age = now_ts - float(cached["checked_at"])
        if 0.0 <= age < ttl_sec:
            cache_fresh = True

    if not force and cache_fresh:
        return _format_check_payload(
            current_version=curr,
            enabled=True,
            install_info=eff_install,
            cache_data=cached,
            checking=False,
            from_cache=True,
            installed_version_fn=installed_version_fn,
        )

    eff_fetcher = fetcher or fetch_latest_pypi_version

    if non_blocking and not force:
        key = str(cpath.resolve())
        should_spawn = False
        with _BG_LOCK:
            if key not in _BG_INFLIGHT:
                _BG_INFLIGHT.add(key)
                should_spawn = True

        if should_spawn:
            def _worker() -> None:
                try:
                    _fetch_and_store(
                        cache_path=cpath,
                        fetcher=eff_fetcher,
                        timeout_sec=timeout_sec,
                        now_fn=clock,
                    )
                finally:
                    with _BG_LOCK:
                        _BG_INFLIGHT.discard(key)

            t = threading.Thread(target=_worker, name="anima-update-check", daemon=True)
            t.start()

        return _format_check_payload(
            current_version=curr,
            enabled=True,
            install_info=eff_install,
            cache_data=cached,
            checking=True,
            from_cache=cached is not None,
            installed_version_fn=installed_version_fn,
        )

    fresh = _fetch_and_store(
        cache_path=cpath,
        fetcher=eff_fetcher,
        timeout_sec=timeout_sec,
        now_fn=clock,
    )
    return _format_check_payload(
        current_version=curr,
        enabled=True,
        install_info=eff_install,
        cache_data=fresh,
        checking=False,
        from_cache=False,
        installed_version_fn=installed_version_fn,
    )


def _default_run_cmd(
    cmd: list[str], *, cwd: str | None = None, timeout_sec: float = DEFAULT_UPGRADE_TIMEOUT_SEC
) -> tuple[bool, str, str]:
    try:
        cp = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        return cp.returncode == 0, cp.stdout or "", cp.stderr or ""
    except subprocess.TimeoutExpired:
        return False, "", f"command timed out after {int(timeout_sec)}s"
    except FileNotFoundError as exc:
        return False, "", str(exc)
    except Exception as exc:
        return False, "", str(exc)


def _summarize_err(stdout: str, stderr: str) -> str:
    text = (stderr or stdout or "").strip()
    if not text:
        return "unknown error"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " | ".join(lines[-3:])[:280]


def _probe_python_engine(
    executable: str,
    run_cmd: Callable[..., tuple[bool, str, str]],
) -> tuple[bool, str | None]:
    """单次子进程同时探测 import anima_core 与已安装版本号。"""
    code = (
        "import importlib.metadata, anima_core\n"
        "try:\n"
        "    ver = importlib.metadata.version('anima-core-engine')\n"
        "except Exception:\n"
        "    ver = getattr(anima_core, '__version__', '')\n"
        "print(ver)\n"
    )
    ok, stdout, _ = run_cmd([executable, "-c", code], timeout_sec=15.0)
    if not ok:
        return False, None
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    ver = lines[-1] if lines else None
    return True, ver


def _build_package_spec(target_version: str | None) -> str:
    if target_version and parse_version_tuple(target_version):
        return f"{PYPI_PACKAGE_NAME}=={target_version.strip()}"
    return PYPI_PACKAGE_NAME


def _record_upgraded_version(
    cache_path: Path,
    install_info: dict[str, Any],
    new_version: str,
    now_fn: Callable[[], float],
) -> None:
    existing = _read_cache(cache_path) or {}
    existing.pop("upgraded_to", None)
    upgraded_map = _preserve_upgraded_map(existing)
    upgraded_map[_install_target_key(install_info)] = new_version
    existing["upgraded_by_target"] = upgraded_map
    if existing.get("latest_version") and not is_newer_version(existing["latest_version"], new_version):
        existing["ok"] = True
    existing.setdefault("checked_at", float(now_fn()))
    _write_cache(cache_path, existing)


def perform_upgrade(
    *,
    target_version: str | None = None,
    current_version: str | None = None,
    timeout_sec: float = DEFAULT_UPGRADE_TIMEOUT_SEC,
    install_info: dict[str, Any] | None = None,
    cache_path: Path | None = None,
    run_cmd: Callable[..., tuple[bool, str, str]] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    now_fn: Callable[[], float] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """执行一键升级：按安装形态自动更新、复核并在破坏时尝试回滚。"""
    curr = current_version or __version__
    info = install_info or detect_install_mode(env=env)
    mode = info["mode"]
    exe = info["executable"]
    runner = run_cmd or _default_run_cmd
    which = which_fn or shutil.which
    cpath = cache_path or resolve_update_cache_path(env=env)
    clock = now_fn or time.time

    if mode == "source":
        repo_root = info.get("repo_root")
        if not repo_root:
            return {
                "ok": False,
                "mode": mode,
                "error": "未找到源码仓库目录",
            }
        ok_st, out_st, err_st = runner(["git", "status", "--porcelain"], cwd=repo_root, timeout_sec=15.0)
        if not ok_st:
            return {
                "ok": False,
                "mode": mode,
                "error": f"检查源码仓库状态失败：{_summarize_err(out_st, err_st)}",
            }
        if out_st.strip():
            return {
                "ok": False,
                "mode": mode,
                "reason": "dirty_worktree",
                "error": "当前源码目录存在未提交的本地修改，为防覆盖已取消一键更新。",
            }
        ok_pull, out_pull, err_pull = runner(
            ["git", "pull", "--ff-only"], cwd=repo_root, timeout_sec=min(timeout_sec, 60.0)
        )
        if not ok_pull:
            return {
                "ok": False,
                "mode": mode,
                "error": f"拉取最新源码失败：{_summarize_err(out_pull, err_pull)}",
            }
        ok_probe, new_ver = _probe_python_engine(exe, runner)
        if ok_probe and new_ver:
            _record_upgraded_version(cpath, info, new_ver, clock)
        return {
            "ok": True,
            "mode": mode,
            "old_version": curr,
            "new_version": new_ver or target_version or curr,
            "needs_restart": True,
            "message": "源码已拉取至最新，请重启宿主应用使新版本生效。",
        }

    if mode == "uvx":
        uvx_bin = which("uvx")
        if not uvx_bin:
            return {
                "ok": False,
                "mode": mode,
                "error": "未找到 uvx 命令，请确认已安装 uv。",
            }
        spec = _build_package_spec(target_version)
        ok_uvx, out_uvx, err_uvx = runner(
            [uvx_bin, "--refresh-package", PYPI_PACKAGE_NAME, "--from", spec, "anima-core", "--help"],
            timeout_sec=timeout_sec,
        )
        if not ok_uvx:
            return {
                "ok": False,
                "mode": mode,
                "error": f"刷新 uvx 缓存失败：{_summarize_err(out_uvx, err_uvx)}",
            }
        if target_version:
            _record_upgraded_version(cpath, info, target_version, clock)
        return {
            "ok": True,
            "mode": mode,
            "old_version": curr,
            "new_version": target_version or curr,
            "needs_restart": True,
            "message": "已刷新 uvx 缓存，请重启宿主应用生效（若重启后版本未变，说明宿主配置中锁定了旧版本号）。",
        }

    # dsh_managed_venv / venv / pipx / pip
    ok_before, probed_old = _probe_python_engine(exe, runner)
    old_ver = probed_old or curr
    spec = _build_package_spec(target_version)

    uv_bin = which("uv")
    use_uv = bool(uv_bin)
    if not use_uv:
        ok_pip, _, _ = runner([exe, "-m", "pip", "--version"], timeout_sec=15.0)
        if not ok_pip:
            return {
                "ok": False,
                "mode": mode,
                "old_version": old_ver,
                "error": "当前 Python 环境未安装 pip，且系统未找到 uv，无法执行一键升级。",
            }

    def _install(pkg_spec: str, *, force_reinstall: bool = False) -> tuple[bool, str, str]:
        if use_uv and uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", exe]
            if force_reinstall:
                cmd.append("--reinstall")
            else:
                cmd.append("--upgrade")
            cmd.append(pkg_spec)
            return runner(cmd, timeout_sec=timeout_sec)
        cmd = [exe, "-m", "pip", "install"]
        if force_reinstall:
            cmd.append("--force-reinstall")
        else:
            cmd.append("--upgrade")
        cmd.append(pkg_spec)
        return runner(cmd, timeout_sec=timeout_sec)

    ok_inst, out_inst, err_inst = _install(spec, force_reinstall=False)
    ok_after, new_ver = _probe_python_engine(exe, runner)

    meets_target = ok_after and bool(new_ver)
    if meets_target and target_version and parse_version_tuple(target_version) and parse_version_tuple(new_ver):
        meets_target = parse_version_tuple(new_ver) >= parse_version_tuple(target_version)  # type: ignore[operator]

    if ok_inst and meets_target and new_ver:
        _record_upgraded_version(cpath, info, new_ver, clock)
        return {
            "ok": True,
            "mode": mode,
            "old_version": old_ver,
            "new_version": new_ver,
            "needs_restart": True,
            "message": f"已从 v{old_ver} 升级到 v{new_ver}，请重启宿主应用生效。",
        }

    # 升级失败或安装后导入异常：检测旧环境是否损坏，必要时回装旧版本
    install_err = _summarize_err(out_inst, err_inst) if not ok_inst else "安装后导入校验未通过"
    if ok_after and new_ver == old_ver:
        return {
            "ok": False,
            "mode": mode,
            "old_version": old_ver,
            "rolled_back": False,
            "intact": True,
            "error": f"升级失败（当前旧版本 v{old_ver} 仍完好）：{install_err}",
        }

    # 环境可能已被部分破坏，尝试回装旧版本
    rb_ok = False
    if parse_version_tuple(old_ver):
        rb_inst_ok, _, _ = _install(f"{PYPI_PACKAGE_NAME}=={old_ver}", force_reinstall=True)
        rb_probe_ok, _ = _probe_python_engine(exe, runner)
        rb_ok = rb_inst_ok and rb_probe_ok

    if rb_ok:
        return {
            "ok": False,
            "mode": mode,
            "old_version": old_ver,
            "rolled_back": True,
            "error": f"升级失败，已自动回滚并恢复到旧版本 v{old_ver}：{install_err}",
        }

    recovery = (
        f"请删除托管虚拟环境目录（{info['venv_dir']}）后重启宿主，插件会自动重建环境。"
        if mode == "dsh_managed_venv" and info.get("venv_dir")
        else "请检查网络后重新安装 anima-core-engine。"
    )
    return {
        "ok": False,
        "mode": mode,
        "old_version": old_ver,
        "rolled_back": False,
        "damaged": True,
        "recovery_hint": recovery,
        "error": f"升级失败且自动回滚旧版本 v{old_ver} 也未成功：{install_err}。{recovery}",
    }
