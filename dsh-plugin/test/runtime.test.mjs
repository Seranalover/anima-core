import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import {
  MIN_ENGINE_SPEC,
  TARGET_ENGINE_SPEC,
  TARGET_ENGINE_VERSION,
  checkManagedEngineStatus,
  ensureEngineRuntime,
  managedVenvDir,
  resolveDshHome,
  resolveUserCacheDir,
  upgradeManagedVenv,
  venvPython,
} from "../lib/runtime.js";

function tempHome() {
  return mkdtempSync(join(tmpdir(), "anima-runtime-test-"));
}

function isProbeCall(args) {
  return Array.isArray(args) && args[0] === "-c" && String(args[1] || "").includes("anima_core");
}

test("runtime paths follow DSH_HOME, platform venv layout, and independent user cache dir", () => {
  const home = tempHome();
  try {
    const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "custom-cache") };
    assert.equal(resolveDshHome(env), resolve(home));
    assert.equal(managedVenvDir(env), join(resolve(home), "anima-core", "runtime", "venv"));
    assert.equal(resolveUserCacheDir(env), resolve(join(home, "custom-cache")));
    assert.equal(venvPython("/venv", "win32"), join("/venv", "Scripts", "python.exe"));
    assert.equal(venvPython("/venv", "linux"), join("/venv", "bin", "python"));
    assert.ok(resolveDshHome({}).endsWith(".dsh"));
    assert.equal(MIN_ENGINE_SPEC, "anima-core-engine>=0.4.1");
    assert.match(TARGET_ENGINE_SPEC, /^anima-core-engine>=\d+\.\d+\.\d+,<0\.7$/);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("configured pythonPath that cannot import anima_core fails with a clear error", async () => {
  const home = tempHome();
  try {
    await assert.rejects(
      ensureEngineRuntime({
        env: { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") },
        animaCoreRoot: join(home, "no-src"),
        pythonPath: join(home, "fake-python"),
        run: async () => ({ ok: false, code: 1, stdout: "", stderr: "No module named anima_core" }),
        exists: () => false,
      }),
      /pythonPath.*无法导入 anima_core/
    );
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("first use bootstraps managed venv with uv and installs the engine", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const venvDir = managedVenvDir(env);
  const py = venvPython(venvDir);
  const commands = [];
  const logs = { info: [], warn: [] };
  let venvCreated = false;
  let installed = false;

  const runtimeDir = dirname(venvDir);
  mkdirSync(runtimeDir, { recursive: true });
  writeFileSync(join(runtimeDir, "bootstrap.lock"), JSON.stringify({ pid: 999999999, at: 0 }));

  const run = async (command, args) => {
    commands.push([command, ...args].join(" "));
    if (command === "uv" && args[0] === "--version") return { ok: true, code: 0, stdout: "uv 0.5" };
    if (command === "uv" && args[0] === "venv") {
      venvCreated = true;
      return { ok: true, code: 0, stdout: "" };
    }
    if (command === "uv" && args[0] === "pip" && args[1] === "install") {
      installed = true;
      return { ok: true, code: 0, stdout: "" };
    }
    if (command === py && isProbeCall(args)) {
      return installed
        ? { ok: true, code: 0, stdout: `${TARGET_ENGINE_VERSION}\n` }
        : { ok: false, code: 1, stdout: "" };
    }
    if (["py", "python", "python3"].includes(command)) {
      if (args.some((a) => a.includes("version_info"))) return { ok: true, code: 0, stdout: "" };
      return { ok: false, code: 1, stdout: "" };
    }
    return { ok: false, code: 1, stdout: "" };
  };

  try {
    const result = await ensureEngineRuntime({
      env,
      animaCoreRoot: join(home, "no-src"),
      run,
      exists: (p) => (p === py ? venvCreated : false),
      logger: { info: (m) => logs.info.push(m), warn: (m) => logs.warn.push(m) },
    });
    assert.equal(result.command, py);
    assert.deepEqual(result.prefixArgs, []);
    assert.equal(result.sourceRoot, null);
    assert.ok(
      commands.some((c) => c.startsWith(`uv pip install --python ${py} ${MIN_ENGINE_SPEC}`)),
      "must install the engine into the managed venv"
    );
    assert.ok(logs.info.some((m) => m.includes("首次启动")));
    assert.ok(logs.info.some((m) => m.includes("正在安装 anima-core-engine")));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("default runtime stays on the managed venv even when a source checkout or system Python can import anima_core", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const venvDir = managedVenvDir(env);
  const py = venvPython(venvDir);
  const sourceRoot = join(home, "src");
  mkdirSync(join(sourceRoot, "anima_core"), { recursive: true });
  const commands = [];
  let installed = false;

  const run = async (command, args) => {
    commands.push([command, ...args].join(" "));
    if (command === "uv" && args[0] === "--version") return { ok: true, code: 0 };
    if (command === "uv" && args[0] === "venv") return { ok: true, code: 0 };
    if (command === "uv" && args[0] === "pip" && args[1] === "install") {
      installed = true;
      return { ok: true, code: 0 };
    }
    if (command === py && isProbeCall(args)) {
      return installed
        ? { ok: true, code: 0, stdout: `${TARGET_ENGINE_VERSION}\n` }
        : { ok: false, code: 1, stdout: "" };
    }
    if (["py", "python", "python3"].includes(command)) return { ok: true, code: 0 };
    return { ok: false, code: 1 };
  };

  try {
    const result = await ensureEngineRuntime({
      env,
      animaCoreRoot: sourceRoot,
      run,
      exists: (p) => p === py && installed,
    });
    assert.equal(result.command, py);
    assert.equal(result.sourceRoot, null);
    assert.ok(commands.some((c) => c.startsWith("uv pip install")));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("without uv or Python 3.11+ the error tells the user what to install", async () => {
  const home = tempHome();
  try {
    await assert.rejects(
      ensureEngineRuntime({
        env: { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") },
        animaCoreRoot: join(home, "no-src"),
        run: async () => ({ ok: false, code: 1 }),
        exists: () => false,
      }),
      /Python 3\.11\+.*uv/
    );
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("already up-to-date managed venv makes zero install/network calls", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  const calls = [];
  try {
    const res = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      run: async (cmd, args) => {
        calls.push(cmd);
        if (cmd === py && isProbeCall(args)) {
          return { ok: true, code: 0, stdout: `${TARGET_ENGINE_VERSION}\n` };
        }
        throw new Error(`unexpected command: ${cmd}`);
      },
    });
    assert.equal(res.ok, true);
    assert.equal(res.alreadyUpToDate, true);
    assert.equal(res.upgraded, false);
    assert.equal(calls.length, 1);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("autoUpgradeEngine defaults to false and never installs on startup", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  const installCalls = [];
  const infos = [];
  try {
    const res = await ensureEngineRuntime({
      env,
      animaCoreRoot: join(home, "no-src"),
      exists: (p) => p === py,
      logger: { info: (m) => infos.push(m), warn: () => {} },
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: "0.6.0\n" };
        installCalls.push([cmd, ...args]);
        return { ok: true, code: 0 };
      },
    });
    assert.equal(res.command, py);
    assert.equal(res.version, "0.6.0");
    assert.equal(installCalls.length, 0);
    assert.ok(infos.some((m) => m.includes("一键升级")));

    const st = await checkManagedEngineStatus({
      env,
      exists: (p) => p === py,
      run: async () => ({ ok: true, code: 0, stdout: "0.6.0\n" }),
    });
    assert.equal(st.updateAvailable, true);
    assert.equal(st.currentVersion, "0.6.0");
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("explicit upgradeManagedVenv upgrades, verifies, and logs restart guidance", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  let version = "0.6.0";
  const infos = [];
  try {
    const res = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      logger: { info: (m) => infos.push(m), warn: () => {}, error: () => {} },
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: `${version}\n` };
        if (cmd === "uv" && args[0] === "--version") return { ok: true, code: 0 };
        if (cmd === "uv" && args[0] === "pip" && args.includes("--upgrade")) {
          assert.ok(args.includes(TARGET_ENGINE_SPEC));
          version = TARGET_ENGINE_VERSION;
          return { ok: true, code: 0 };
        }
        return { ok: false, code: 1 };
      },
    });
    assert.equal(res.ok, true);
    assert.equal(res.upgraded, true);
    assert.equal(res.oldVersion, "0.6.0");
    assert.equal(res.newVersion, TARGET_ENGINE_VERSION);
    assert.equal(res.needsRestart, true);
    assert.ok(infos.some((m) => m.includes("重启 DSH")));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("offline/timeout failure records 24h cooldown for autoUpgradeEngine while intact old version stays usable", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  let installAttempts = 0;
  let nowMs = 1_000_000;
  const run = async (cmd, args) => {
    if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: "0.6.0\n" };
    if (cmd === "uv" && args[0] === "--version") return { ok: true, code: 0 };
    if (cmd === "uv" && args[0] === "pip") {
      installAttempts++;
      return { ok: false, code: -1, error: new Error("command timed out after 90000ms") };
    }
    return { ok: false, code: 1 };
  };
  try {
    const r1 = await upgradeManagedVenv({
      env,
      isAuto: true,
      exists: (p) => p === py,
      now: () => nowMs,
      run,
    });
    assert.equal(r1.ok, false);
    assert.equal(r1.intact, true);
    assert.equal(installAttempts, 1);

    // Within 24h cooldown, auto-upgrade skips without attempting install again
    nowMs += 60 * 60 * 1000;
    const r2 = await upgradeManagedVenv({
      env,
      isAuto: true,
      exists: (p) => p === py,
      now: () => nowMs,
      run,
    });
    assert.equal(r2.skipped, true);
    assert.equal(r2.reason, "cooldown");
    assert.equal(installAttempts, 1);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("upgrade skips cleanly when bootstrap.lock is held by a live process", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const venvDir = managedVenvDir(env);
  const py = venvPython(venvDir);
  mkdirSync(dirname(venvDir), { recursive: true });
  writeFileSync(join(dirname(venvDir), "bootstrap.lock"), JSON.stringify({ pid: process.pid, at: Date.now() }));
  const warns = [];
  try {
    const res = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      lockTimeoutMs: 60,
      pollMs: 20,
      logger: { warn: (m) => warns.push(m), info: () => {} },
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: "0.6.0\n" };
        throw new Error("should not attempt install while lock is held");
      },
    });
    assert.equal(res.ok, false);
    assert.equal(res.skipped, true);
    assert.equal(res.reason, "lock_busy");
    assert.ok(warns.some((m) => m.includes("锁被占用")));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("concurrent startup re-reads version after acquiring lock and skips redundant install", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  let probeCount = 0;
  try {
    const res = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) {
          probeCount++;
          // First probe (before lock) sees old 0.6.0; second probe (inside lock) sees 0.6.2 already installed.
          return {
            ok: true,
            code: 0,
            stdout: probeCount === 1 ? "0.6.0\n" : `${TARGET_ENGINE_VERSION}\n`,
          };
        }
        throw new Error(`should not install after lock re-check: ${cmd}`);
      },
    });
    assert.equal(res.ok, true);
    assert.equal(res.alreadyUpToDate, true);
    assert.equal(probeCount, 2);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("mid-install breakage triggers rollback (success and failure both reported accurately)", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));

  // Case A: rollback succeeds
  let brokenA = false;
  try {
    const resA = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) {
          return brokenA ? { ok: false, code: 1, stderr: "ImportError" } : { ok: true, code: 0, stdout: "0.6.0\n" };
        }
        if (cmd === "uv" && args[0] === "--version") return { ok: true, code: 0 };
        if (cmd === "uv" && args.includes("--upgrade")) {
          brokenA = true;
          return { ok: false, code: 1, stderr: "corrupted wheel" };
        }
        if (cmd === "uv" && args.includes("--reinstall") && args.includes("anima-core-engine==0.6.0")) {
          brokenA = false;
          return { ok: true, code: 0 };
        }
        return { ok: false, code: 1 };
      },
    });
    assert.equal(resA.ok, false);
    assert.equal(resA.rolledBack, true);
    assert.equal(resA.damaged, false);

    // Case B: rollback ALSO fails -> damaged=true + recoveryHint, and ensureEngineRuntime rejects
    let brokenB = false;
    const runB = async (cmd, args) => {
      if (cmd === py && isProbeCall(args)) {
        return brokenB ? { ok: false, code: 1, stderr: "ImportError" } : { ok: true, code: 0, stdout: "0.6.0\n" };
      }
      if (cmd === "uv" && args[0] === "--version") return { ok: true, code: 0 };
      if (cmd === "uv" && args.includes("--upgrade")) {
        brokenB = true;
        return { ok: false, code: 1, stderr: "disk full" };
      }
      if (cmd === "uv" && args.includes("--reinstall")) {
        return { ok: false, code: 1, stderr: "offline" };
      }
      return { ok: false, code: 1 };
    };
    const resB = await upgradeManagedVenv({ env, exists: (p) => p === py, run: runB });
    assert.equal(resB.ok, false);
    assert.equal(resB.rolledBack, false);
    assert.equal(resB.damaged, true);
    assert.ok(resB.recoveryHint.includes("删除托管虚拟环境目录"));

    brokenB = false;
    await assert.rejects(
      ensureEngineRuntime({
        env,
        autoUpgradeEngine: true,
        exists: (p) => p === py,
        run: runB,
      }),
      /回滚旧版本.*失败/
    );
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("configured pythonPath is only warned, never modified or installed", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const customPy = join(home, "custom-py");
  const warns = [];
  const calls = [];
  const run = async (cmd, args) => {
    calls.push([cmd, ...args]);
    if (cmd === customPy && isProbeCall(args)) return { ok: true, code: 0, stdout: "0.5.1\n" };
    throw new Error(`must not run installer for custom pythonPath: ${cmd}`);
  };
  try {
    const rt = await ensureEngineRuntime({
      env,
      pythonPath: customPy,
      autoUpgradeEngine: true,
      logger: { warn: (m) => warns.push(m), info: () => {} },
      run,
    });
    assert.equal(rt.command, customPy);
    assert.ok(warns.some((m) => m.includes("自定义 pythonPath")));

    const up = await upgradeManagedVenv({
      env,
      pythonPath: customPy,
      logger: { warn: (m) => warns.push(m), info: () => {} },
      run,
    });
    assert.equal(up.ok, false);
    assert.equal(up.reason, "custom_python_path");
    assert.equal(calls.length, 2); // Only probes, zero installs
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("missing uv and missing pip inside managed venv reports clear error without damaging venv", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  try {
    const res = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: "0.6.0\n" };
        if (cmd === "uv") return { ok: false, code: -1 };
        if (cmd === py && args.includes("pip")) return { ok: false, code: 1, stderr: "No module named pip" };
        return { ok: false, code: 1 };
      },
    });
    assert.equal(res.ok, false);
    assert.equal(res.reason, "no_installer");
    assert.equal(res.intact, true);
    assert.match(res.error, /未安装 pip.*未找到 uv/);
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("explicit targetVersion upgrades newer patch beyond baseline and refuses downgrade", async () => {
  const home = tempHome();
  const env = { DSH_HOME: home, ANIMA_CACHE_DIR: join(home, "cache") };
  const py = venvPython(managedVenvDir(env));
  let version = "0.6.2";
  const installedSpecs = [];
  try {
    const up = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      targetVersion: "0.6.4",
      targetSpec: "anima-core-engine==0.6.4",
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: `${version}\n` };
        if (cmd === "uv" && args[0] === "--version") return { ok: true, code: 0 };
        if (cmd === "uv" && args[0] === "pip" && args.includes("--upgrade")) {
          installedSpecs.push(args[args.length - 1]);
          version = "0.6.4";
          return { ok: true, code: 0 };
        }
        return { ok: false, code: 1 };
      },
    });
    assert.equal(up.ok, true);
    assert.equal(up.upgraded, true);
    assert.equal(up.oldVersion, "0.6.2");
    assert.equal(up.newVersion, "0.6.4");
    assert.deepEqual(installedSpecs, ["anima-core-engine==0.6.4"]);

    const noDowngrade = await upgradeManagedVenv({
      env,
      exists: (p) => p === py,
      targetVersion: "0.6.2",
      targetSpec: "anima-core-engine==0.6.2",
      run: async (cmd, args) => {
        if (cmd === py && isProbeCall(args)) return { ok: true, code: 0, stdout: `${version}\n` };
        throw new Error(`should not install when downgrading: ${cmd}`);
      },
    });
    assert.equal(noDowngrade.ok, true);
    assert.equal(noDowngrade.upgraded, false);
    assert.equal(noDowngrade.alreadyUpToDate, true);
    assert.equal(noDowngrade.newVersion, "0.6.4");
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});
