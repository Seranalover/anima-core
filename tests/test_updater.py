"""单元测试：24h 独立缓存更新检查、安装形态识别与一键升级/回滚。"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from anima_core.config import AnimaConfig
from anima_core.engine import AnimaEngine
from anima_core.updater import (
    check_for_updates,
    detect_install_mode,
    perform_upgrade,
    resolve_update_cache_path,
)
from anima_core.workbench import handle_workbench_action


class TestUpdater(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cache_path = self.root / "user_cache" / "update_check.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cache_path_is_independent_of_data_dir(self) -> None:
        data_dir = self.root / "memory_data"
        cache_dir = self.root / "cache_root"
        p = resolve_update_cache_path(env={"ANIMA_CACHE_DIR": str(cache_dir), "ANIMA_DATA_DIR": str(data_dir)})
        self.assertEqual(p.parent, cache_dir.resolve())
        self.assertNotIn(str(data_dir.resolve()), str(p))

    def test_non_blocking_check_and_24h_cache_hit(self) -> None:
        gate = threading.Event()
        calls: list[float] = []

        def slow_fetcher(timeout: float) -> str:
            calls.append(timeout)
            gate.wait(timeout=2.0)
            return "0.6.5"

        t0 = time.monotonic()
        res1 = check_for_updates(
            current_version="0.6.2",
            non_blocking=True,
            cache_path=self.cache_path,
            fetcher=slow_fetcher,
            now_fn=lambda: 1000.0,
            env={},
            install_info={"mode": "venv", "executable": "/venv/bin/python", "can_one_click_upgrade": True},
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5, "non_blocking check must return immediately")
        self.assertTrue(res1["checking"])
        self.assertEqual(res1["status"], "checking")

        gate.set()
        for _ in range(40):
            if self.cache_path.exists():
                break
            time.sleep(0.05)
        self.assertTrue(self.cache_path.exists())

        # Second call within 24h hits cache without calling fetcher again
        res2 = check_for_updates(
            current_version="0.6.2",
            non_blocking=True,
            cache_path=self.cache_path,
            fetcher=slow_fetcher,
            now_fn=lambda: 1000.0 + 3600.0,
            env={},
            install_info={"mode": "venv", "executable": "/venv/bin/python", "can_one_click_upgrade": True},
        )
        self.assertEqual(len(calls), 1)
        self.assertTrue(res2["from_cache"])
        self.assertTrue(res2["has_update"])
        self.assertEqual(res2["latest_version"], "0.6.5")
        self.assertEqual(res2["status"], "update_available")

    def test_failed_check_is_cached_and_can_be_disabled(self) -> None:
        calls = 0

        def failing_fetcher(_timeout: float) -> str:
            nonlocal calls
            calls += 1
            raise OSError("network unreachable")

        res1 = check_for_updates(
            current_version="0.6.2",
            force=True,
            non_blocking=False,
            cache_path=self.cache_path,
            fetcher=failing_fetcher,
            now_fn=lambda: 2000.0,
            env={},
            install_info={"mode": "venv", "executable": "/venv/bin/python", "can_one_click_upgrade": True},
        )
        self.assertEqual(res1["status"], "error")
        self.assertIn("network unreachable", res1["error"])
        self.assertEqual(calls, 1)

        # Within 24h, error stays cached and fetcher is not called again
        res2 = check_for_updates(
            current_version="0.6.2",
            non_blocking=False,
            cache_path=self.cache_path,
            fetcher=failing_fetcher,
            now_fn=lambda: 2000.0 + 600.0,
            env={},
            install_info={"mode": "venv", "executable": "/venv/bin/python", "can_one_click_upgrade": True},
        )
        self.assertEqual(calls, 1)
        self.assertTrue(res2["from_cache"])
        self.assertEqual(res2["status"], "error")

        # Disabled via config or env skips completely
        cfg = AnimaConfig(data_dir=self.root / "d", update_check_enabled=False)
        res_off = check_for_updates(
            config=cfg,
            current_version="0.6.2",
            force=True,
            non_blocking=False,
            cache_path=self.cache_path,
            fetcher=failing_fetcher,
            env={},
        )
        self.assertEqual(res_off["status"], "disabled")
        self.assertEqual(calls, 1)

        res_env_off = check_for_updates(
            current_version="0.6.2",
            force=True,
            non_blocking=False,
            cache_path=self.cache_path,
            fetcher=failing_fetcher,
            env={"ANIMA_UPDATE_CHECK": "0"},
        )
        self.assertEqual(res_env_off["status"], "disabled")
        self.assertEqual(calls, 1)

    def test_detect_install_modes(self) -> None:
        fake_repo = self.root / "repo"
        (fake_repo / ".git").mkdir(parents=True)
        (fake_repo / "anima_core").mkdir(parents=True)
        pkg_in_repo = fake_repo / "anima_core" / "updater.py"
        pkg_in_repo.write_text("", encoding="utf-8")
        m_src = detect_install_mode(
            executable=str(fake_repo / ".venv" / "bin" / "python"),
            package_file=str(pkg_in_repo),
            env={},
        )
        self.assertEqual(m_src["mode"], "source")

        dsh_home = self.root / "dsh_home"
        dsh_py = dsh_home / "anima-core" / "runtime" / "venv" / "Scripts" / "python.exe"
        dsh_py.parent.mkdir(parents=True)
        pkg_site = dsh_home / "anima-core" / "runtime" / "venv" / "Lib" / "site-packages" / "anima_core" / "updater.py"
        m_dsh = detect_install_mode(
            executable=str(dsh_py),
            package_file=str(pkg_site),
            env={"DSH_HOME": str(dsh_home)},
        )
        self.assertEqual(m_dsh["mode"], "dsh_managed_venv")

        m_uvx = detect_install_mode(
            executable="/home/u/.cache/uv/archive-v0/abc/bin/python",
            package_file="/home/u/.cache/uv/archive-v0/abc/lib/site-packages/anima_core/updater.py",
            env={},
        )
        self.assertEqual(m_uvx["mode"], "uvx")

        m_pipx = detect_install_mode(
            executable="/home/u/.local/pipx/venvs/anima-core-engine/bin/python",
            package_file="/home/u/.local/pipx/venvs/anima-core-engine/lib/site-packages/anima_core/updater.py",
            env={},
        )
        self.assertEqual(m_pipx["mode"], "pipx")

    def test_perform_upgrade_venv_success_and_rollback_paths(self) -> None:
        info = {
            "mode": "dsh_managed_venv",
            "executable": "/dsh/venv/bin/python",
            "venv_dir": "/dsh/venv",
            "can_one_click_upgrade": True,
        }

        # 1. Success path with uv
        installed_ver = "0.6.1"

        def run_ok(cmd: list[str], **_kw) -> tuple[bool, str, str]:
            nonlocal installed_ver
            if "-c" in cmd:
                return True, f"{installed_ver}\n", ""
            if cmd[0] == "/usr/bin/uv" and "install" in cmd:
                installed_ver = "0.6.2"
                return True, "ok", ""
            return False, "", "unexpected"

        res = perform_upgrade(
            target_version="0.6.2",
            current_version="0.6.1",
            install_info=info,
            cache_path=self.cache_path,
            run_cmd=run_ok,
            which_fn=lambda n: "/usr/bin/uv" if n == "uv" else None,
            now_fn=lambda: 3000.0,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["new_version"], "0.6.2")
        self.assertTrue(res["needs_restart"])

        # 2. No uv and no pip in venv
        res_nopip = perform_upgrade(
            target_version="0.6.2",
            current_version="0.6.1",
            install_info=info,
            cache_path=self.cache_path,
            run_cmd=lambda cmd, **_kw: (True, "0.6.1\n", "") if "-c" in cmd else (False, "", "No module named pip"),
            which_fn=lambda _n: None,
        )
        self.assertFalse(res_nopip["ok"])
        self.assertIn("pip", res_nopip["error"])

        # 3. Partial install breaks import, rollback succeeds
        broken = False

        def run_rb_ok(cmd: list[str], **_kw) -> tuple[bool, str, str]:
            nonlocal broken
            if "-c" in cmd:
                return (False, "", "ImportError") if broken else (True, "0.6.1\n", "")
            if "--upgrade" in cmd:
                broken = True
                return False, "", "wheel unpack failed"
            if "--reinstall" in cmd and "anima-core-engine==0.6.1" in cmd:
                broken = False
                return True, "reinstalled", ""
            return False, "", "unexpected"

        res_rb = perform_upgrade(
            target_version="0.6.2",
            current_version="0.6.1",
            install_info=info,
            cache_path=self.cache_path,
            run_cmd=run_rb_ok,
            which_fn=lambda n: "/usr/bin/uv" if n == "uv" else None,
        )
        self.assertFalse(res_rb["ok"])
        self.assertTrue(res_rb["rolled_back"])

        # 4. Partial install breaks import AND rollback fails -> explicit error + recovery hint
        broken2 = False

        def run_rb_fail(cmd: list[str], **_kw) -> tuple[bool, str, str]:
            nonlocal broken2
            if "-c" in cmd:
                return (False, "", "ImportError") if broken2 else (True, "0.6.1\n", "")
            if "--upgrade" in cmd:
                broken2 = True
                return False, "", "network drop"
            if "--reinstall" in cmd:
                return False, "", "offline"
            return False, "", "unexpected"

        res_dmg = perform_upgrade(
            target_version="0.6.2",
            current_version="0.6.1",
            install_info=info,
            cache_path=self.cache_path,
            run_cmd=run_rb_fail,
            which_fn=lambda n: "/usr/bin/uv" if n == "uv" else None,
        )
        self.assertFalse(res_dmg["ok"])
        self.assertFalse(res_dmg["rolled_back"])
        self.assertTrue(res_dmg["damaged"])
        self.assertIn("/dsh/venv", res_dmg["recovery_hint"])

    def test_perform_upgrade_uvx_and_source(self) -> None:
        # uvx refresh
        uvx_cmds: list[list[str]] = []
        res_uvx = perform_upgrade(
            target_version="0.6.2",
            current_version="0.6.1",
            install_info={"mode": "uvx", "executable": "/uv/python", "can_one_click_upgrade": True},
            cache_path=self.cache_path,
            run_cmd=lambda cmd, **_kw: (uvx_cmds.append(cmd) or True, "ok", ""),
            which_fn=lambda n: "/usr/bin/uvx" if n == "uvx" else None,
            now_fn=lambda: 4000.0,
        )
        self.assertTrue(res_uvx["ok"])
        self.assertTrue(res_uvx["needs_restart"])
        self.assertIn("--refresh-package", uvx_cmds[0])

        # source dirty refused
        res_dirty = perform_upgrade(
            current_version="0.6.1",
            install_info={"mode": "source", "executable": "/repo/py", "repo_root": "/repo", "can_one_click_upgrade": True},
            cache_path=self.cache_path,
            run_cmd=lambda cmd, **_kw: (True, " M anima_core/engine.py\n", "") if "status" in cmd else (True, "", ""),
        )
        self.assertFalse(res_dirty["ok"])
        self.assertEqual(res_dirty["reason"], "dirty_worktree")

        # source clean pulls --ff-only
        pulled: list[list[str]] = []

        def run_src_clean(cmd: list[str], **_kw) -> tuple[bool, str, str]:
            pulled.append(cmd)
            if "status" in cmd:
                return True, "", ""
            if "pull" in cmd:
                return True, "Fast-forward", ""
            return True, "0.6.2\n", ""

        res_clean = perform_upgrade(
            target_version="0.6.2",
            current_version="0.6.1",
            install_info={"mode": "source", "executable": "/repo/py", "repo_root": "/repo", "can_one_click_upgrade": True},
            cache_path=self.cache_path,
            run_cmd=run_src_clean,
            now_fn=lambda: 5000.0,
        )
        self.assertTrue(res_clean["ok"])
        self.assertTrue(any("pull" in c and "--ff-only" in c for c in pulled))

    def test_workbench_update_actions_and_opt_out(self) -> None:
        cfg = AnimaConfig(data_dir=self.root / "wb_data", embedding_enabled=False, update_check_enabled=False)
        engine = AnimaEngine(cfg)
        try:
            with mock.patch.dict(os.environ, {"ANIMA_CACHE_DIR": str(self.root / "wb_cache")}, clear=False):
                dash = handle_workbench_action(engine, "dashboard", {})
                self.assertIn("update_info", dash)
                self.assertEqual(dash["update_info"]["status"], "disabled")

                saved = handle_workbench_action(engine, "save_update_config", {"update_check_enabled": False})
                self.assertTrue(saved["ok"])
                self.assertFalse(saved["update_check_enabled"])
        finally:
            engine.close()

    def test_pending_restart_isolated_per_target_and_verifies_disk_version(self) -> None:
        codex_info = {"mode": "venv", "executable": "/codex/venv/bin/python", "can_one_click_upgrade": True}
        dsh_info = {
            "mode": "dsh_managed_venv",
            "executable": "/dsh/venv/bin/python",
            "venv_dir": "/dsh/venv",
            "can_one_click_upgrade": True,
        }

        # Pre-populate cache with a legacy bare upgraded_to field and latest_version=0.6.4
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            '{"ok": true, "latest_version": "0.6.4", "checked_at": 1000.0, "error": null, "upgraded_to": "0.6.4"}',
            encoding="utf-8",
        )

        # Legacy bare upgraded_to must NOT mark DSH as pending_restart
        dsh_legacy = check_for_updates(
            current_version="0.6.2",
            cache_path=self.cache_path,
            now_fn=lambda: 1100.0,
            env={},
            install_info=dsh_info,
            installed_version_fn=lambda _i: None,
        )
        self.assertFalse(dsh_legacy["pending_restart"])
        self.assertIsNone(dsh_legacy["upgraded_to"])
        self.assertEqual(dsh_legacy["status"], "update_available")
        self.assertTrue(dsh_legacy["has_update"])

        # Codex upgrades to 0.6.4 -> records under codex target key and drops legacy bare upgraded_to
        installed_ver = "0.6.2"

        def run_codex_up(cmd: list[str], **_kw) -> tuple[bool, str, str]:
            nonlocal installed_ver
            if "-c" in cmd:
                return True, f"{installed_ver}\n", ""
            if "install" in cmd:
                installed_ver = "0.6.4"
                return True, "ok", ""
            return False, "", "unexpected"

        res = perform_upgrade(
            target_version="0.6.4",
            current_version="0.6.2",
            install_info=codex_info,
            cache_path=self.cache_path,
            run_cmd=run_codex_up,
            which_fn=lambda n: "/usr/bin/uv" if n == "uv" else None,
            now_fn=lambda: 1200.0,
        )
        self.assertTrue(res["ok"])

        import json
        raw_cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertNotIn("upgraded_to", raw_cache)
        self.assertIn("upgraded_by_target", raw_cache)

        # Codex sees pending_restart=True
        codex_check = check_for_updates(
            current_version="0.6.2",
            cache_path=self.cache_path,
            now_fn=lambda: 1250.0,
            env={},
            install_info=codex_info,
            installed_version_fn=lambda _i: "0.6.4",
        )
        self.assertTrue(codex_check["pending_restart"])
        self.assertEqual(codex_check["upgraded_to"], "0.6.4")
        self.assertEqual(codex_check["status"], "pending_restart")

        # DSH still sees update_available (no cross-host leak)
        dsh_check = check_for_updates(
            current_version="0.6.2",
            cache_path=self.cache_path,
            now_fn=lambda: 1250.0,
            env={},
            install_info=dsh_info,
            installed_version_fn=lambda _i: "0.6.2",
        )
        self.assertFalse(dsh_check["pending_restart"])
        self.assertIsNone(dsh_check["upgraded_to"])
        self.assertEqual(dsh_check["status"], "update_available")
        self.assertTrue(dsh_check["has_update"])

        # If Codex was manually downgraded back to 0.6.2 on disk, disk probe overrides stale cache
        codex_downgraded = check_for_updates(
            current_version="0.6.2",
            cache_path=self.cache_path,
            now_fn=lambda: 1260.0,
            env={},
            install_info=codex_info,
            installed_version_fn=lambda _i: "0.6.2",
        )
        self.assertFalse(codex_downgraded["pending_restart"])
        self.assertEqual(codex_downgraded["status"], "update_available")

        # Force refresh preserves upgraded_by_target while dropping legacy bare upgraded_to
        check_for_updates(
            current_version="0.6.4",
            force=True,
            non_blocking=False,
            cache_path=self.cache_path,
            fetcher=lambda _t: "0.6.4",
            now_fn=lambda: 1300.0,
            env={},
            install_info=codex_info,
            installed_version_fn=lambda _i: "0.6.4",
        )
        after_refresh = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertNotIn("upgraded_to", after_refresh)
        self.assertEqual(after_refresh["upgraded_by_target"], raw_cache["upgraded_by_target"])


if __name__ == "__main__":
    unittest.main()
