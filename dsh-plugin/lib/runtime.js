import { spawn } from "node:child_process";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import { homedir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// Minimum protocol-compatible engine version (keep at 0.4.1 so existing installs stay valid).
export const MIN_ENGINE_SPEC = "anima-core-engine>=0.4.1";
// Recommended target version range for explicit / opt-in upgrades (capped <0.7 for protocol safety).
export const TARGET_ENGINE_VERSION = "0.6.2";
export const TARGET_ENGINE_MAX_EXCLUSIVE = "0.7.0";
export const TARGET_ENGINE_SPEC = `anima-core-engine>=${TARGET_ENGINE_VERSION},<0.7`;

const DEFAULT_BOOTSTRAP_TIMEOUT_MS = 20 * 60 * 1000;
const DEFAULT_UPGRADE_LOCK_TIMEOUT_MS = 10 * 1000;
const DEFAULT_UPGRADE_TIMEOUT_MS = 90 * 1000;
const DEFAULT_LOCK_STALE_MS = 30 * 60 * 1000;
const DEFAULT_POLL_MS = 1000;
const DEFAULT_FAILURE_COOLDOWN_MS = 24 * 60 * 60 * 1000;

const SEMVER_RE = /^v?(\d+)\.(\d+)\.(\d+)(?:([a-zA-Z0-9._-]+))?$/;

const PROBE_PY_CODE =
  "import importlib.metadata, anima_core\n" +
  "try:\n" +
  "    v = importlib.metadata.version('anima-core-engine')\n" +
  "except Exception:\n" +
  "    v = getattr(anima_core, '__version__', '')\n" +
  "print(v)\n";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function parseSemver(raw) {
  if (typeof raw !== "string") return null;
  const m = SEMVER_RE.exec(raw.trim());
  if (!m || m[4]) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

export function compareSemver(a, b) {
  const va = Array.isArray(a) ? a : parseSemver(a);
  const vb = Array.isArray(b) ? b : parseSemver(b);
  if (!va || !vb) return null;
  for (let i = 0; i < 3; i++) {
    if (va[i] !== vb[i]) return va[i] > vb[i] ? 1 : -1;
  }
  return 0;
}

export function versionMeetsTarget(
  version,
  minVersion = TARGET_ENGINE_VERSION,
  maxExclusive = TARGET_ENGINE_MAX_EXCLUSIVE
) {
  const cmpMin = compareSemver(version, minVersion);
  if (cmpMin === null || cmpMin < 0) return false;
  if (maxExclusive) {
    const cmpMax = compareSemver(version, maxExclusive);
    if (cmpMax !== null && cmpMax >= 0) return false;
  }
  return true;
}

/** Same resolution as @deepseek-ai/dsh-home-paths: DSH_HOME, else ~/.dsh. */
export function resolveDshHome(env = process.env) {
  const configured = typeof env.DSH_HOME === "string" ? env.DSH_HOME.trim() : "";
  return configured ? resolve(configured) : join(homedir(), ".dsh");
}

/** Independent user cache directory (never placed inside memory dataDir). */
export function resolveUserCacheDir(env = process.env, platform = process.platform) {
  const explicit = typeof env.ANIMA_CACHE_DIR === "string" ? env.ANIMA_CACHE_DIR.trim() : "";
  if (explicit) return resolve(explicit);
  if (platform === "win32") {
    const localApp = typeof env.LOCALAPPDATA === "string" ? env.LOCALAPPDATA.trim() : "";
    if (localApp) return join(localApp, "anima-core", "cache");
    return join(homedir(), ".cache", "anima-core");
  }
  if (platform === "darwin") {
    return join(homedir(), "Library", "Caches", "anima-core");
  }
  const xdg = typeof env.XDG_CACHE_HOME === "string" ? env.XDG_CACHE_HOME.trim() : "";
  return join(xdg ? resolve(xdg) : join(homedir(), ".cache"), "anima-core");
}

/** The venv DSH plugins share for the Anima Core engine. */
export function managedVenvDir(env = process.env) {
  return join(resolveDshHome(env), "anima-core", "runtime", "venv");
}

export function venvPython(venvDir, platform = process.platform) {
  return platform === "win32"
    ? join(venvDir, "Scripts", "python.exe")
    : join(venvDir, "bin", "python");
}

function defaultEngineRoot() {
  const here = dirname(fileURLToPath(import.meta.url));
  return resolve(here, "..", "..");
}

export function resolveSourceRoot(root) {
  return existsSync(join(root, "anima_core")) ? root : null;
}

export function runCommand(command, args, { env = process.env, cwd, timeoutMs = 120000 } = {}) {
  return new Promise((resolvePromise) => {
    let child;
    try {
      child = spawn(command, args, {
        cwd,
        env,
        stdio: ["ignore", "pipe", "pipe"],
        windowsHide: true,
      });
    } catch (err) {
      resolvePromise({ ok: false, code: -1, stdout: "", stderr: "", error: err });
      return;
    }
    let stdout = "";
    let stderr = "";
    let settled = false;
    let timedOut = false;
    const finish = (result) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      resolvePromise(result);
    };
    const timer = timeoutMs
      ? setTimeout(() => {
          timedOut = true;
          try {
            child.kill();
          } catch {}
        }, timeoutMs)
      : null;
    child.stdout?.setEncoding("utf8");
    child.stdout?.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr?.setEncoding("utf8");
    child.stderr?.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("error", (err) => {
      finish({ ok: false, code: -1, stdout, stderr, error: err });
    });
    child.on("close", (code) => {
      finish({
        ok: code === 0 && !timedOut,
        code: code ?? -1,
        stdout,
        stderr,
        error: timedOut ? new Error(`command timed out after ${timeoutMs}ms`) : undefined,
      });
    });
  });
}

function summarizeFailure(res) {
  const detail = String(res?.stderr || res?.stdout || res?.error?.message || "").trim();
  return detail ? detail.split(/\r?\n/).slice(-4).join(" | ") : `exit code ${res?.code ?? "unknown"}`;
}

function envWithSourceRoot(env, sourceRoot) {
  const out = { ...env };
  if (sourceRoot) {
    out.PYTHONPATH = out.PYTHONPATH
      ? `${sourceRoot}${delimiter}${out.PYTHONPATH}`
      : sourceRoot;
  }
  out.PYTHONIOENCODING = "utf-8";
  return out;
}

/**
 * Single subprocess probe returning both importability and installed version.
 */
export async function probeEngineRuntime(program, sourceRoot, env, run = runCommand) {
  const res = await run(
    program.command,
    [...program.prefixArgs, "-c", PROBE_PY_CODE],
    { env: envWithSourceRoot(env, sourceRoot), timeoutMs: 20000 }
  );
  if (!res.ok) {
    return { ok: false, version: null, res };
  }
  const lines = String(res.stdout || "")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  const ver = lines.length ? lines[lines.length - 1] : null;
  return { ok: true, version: parseSemver(ver) ? ver : null, res };
}

async function canImportEngine(program, sourceRoot, env, run = runCommand) {
  const probe = await probeEngineRuntime(program, sourceRoot, env, run);
  return probe.ok;
}

async function findSystemPython({ env, run }) {
  const candidates =
    process.platform === "win32"
      ? [
          { command: "py", prefixArgs: ["-3"] },
          { command: "python", prefixArgs: [] },
          { command: "python3", prefixArgs: [] },
        ]
      : [
          { command: "python3", prefixArgs: [] },
          { command: "python", prefixArgs: [] },
        ];
  for (const candidate of candidates) {
    const res = await run(
      candidate.command,
      [...candidate.prefixArgs, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"],
      { env, timeoutMs: 20000 }
    );
    if (res.ok) return candidate;
  }
  return null;
}

function pidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err?.code === "EPERM";
  }
}

async function acquireLock(lockPath, { timeoutMs, pollMs, staleMs, failOnTimeout = true }) {
  const start = Date.now();
  for (;;) {
    try {
      const fd = openSync(lockPath, "wx");
      try {
        writeSync(fd, JSON.stringify({ pid: process.pid, at: Date.now() }));
      } finally {
        closeSync(fd);
      }
      return {
        acquired: true,
        release() {
          try {
            rmSync(lockPath, { force: true });
          } catch {}
        },
      };
    } catch (err) {
      if (err?.code !== "EEXIST") throw err;
      let stale = false;
      try {
        const stat = statSync(lockPath);
        if (Date.now() - stat.mtimeMs > staleMs) stale = true;
        const data = JSON.parse(readFileSync(lockPath, "utf8"));
        if (data?.pid && !pidAlive(data.pid)) stale = true;
      } catch {}
      if (stale) {
        try {
          rmSync(lockPath, { force: true });
        } catch {}
        continue;
      }
      if (Date.now() - start >= timeoutMs) {
        if (!failOnTimeout) {
          return { acquired: false, release() {} };
        }
        throw new Error("anima-core: 等待另一个进程安装引擎运行环境超时，请稍后重试");
      }
      await sleep(Math.min(pollMs, Math.max(10, timeoutMs - (Date.now() - start))));
    }
  }
}

function cooldownStatePath(env, platform) {
  return join(resolveUserCacheDir(env, platform), "dsh_upgrade_state.json");
}

function readCooldownState(env, platform) {
  const file = cooldownStatePath(env, platform);
  try {
    if (!existsSync(file)) return null;
    const parsed = JSON.parse(readFileSync(file, "utf8"));
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

function writeCooldownState(env, platform, state) {
  const file = cooldownStatePath(env, platform);
  try {
    mkdirSync(dirname(file), { recursive: true });
    const tmp = `${file}.tmp`;
    writeFileSync(tmp, JSON.stringify(state, null, 2), "utf8");
    renameSync(tmp, file);
  } catch {}
}

function clearCooldownState(env, platform) {
  try {
    rmSync(cooldownStatePath(env, platform), { force: true });
  } catch {}
}

async function installIntoVenv({ venvBin, spec, hasUv, forceReinstall = false, env, run, timeoutMs }) {
  if (hasUv) {
    const args = ["pip", "install", "--python", venvBin];
    args.push(forceReinstall ? "--reinstall" : "--upgrade");
    args.push(spec);
    return run("uv", args, { env, timeoutMs });
  }
  const args = ["-m", "pip", "install"];
  args.push(forceReinstall ? "--force-reinstall" : "--upgrade");
  args.push(spec);
  return run(venvBin, args, { env, timeoutMs });
}

/**
 * Inspect current engine version and whether an upgrade is recommended.
 */
export async function checkManagedEngineStatus(options = {}) {
  const {
    env = process.env,
    platform = process.platform,
    animaCoreRoot = null,
    pythonPath = null,
    targetVersion = TARGET_ENGINE_VERSION,
    targetSpec = TARGET_ENGINE_SPEC,
    maxExclusive = TARGET_ENGINE_MAX_EXCLUSIVE,
    run = runCommand,
    exists = existsSync,
  } = options;

  const isCustomPythonPath = Boolean(pythonPath && typeof pythonPath === "string" && pythonPath.trim());
  const root = animaCoreRoot ? resolve(animaCoreRoot) : defaultEngineRoot();
  const sourceRoot = isCustomPythonPath ? resolveSourceRoot(root) : null;
  const venvDir = managedVenvDir(env);
  const program = isCustomPythonPath
    ? { command: pythonPath.trim(), prefixArgs: [] }
    : { command: venvPython(venvDir, platform), prefixArgs: [] };

  if (!isCustomPythonPath && !exists(program.command)) {
    return {
      installed: false,
      currentVersion: null,
      targetVersion,
      targetSpec,
      updateAvailable: false,
      isCustomPythonPath: false,
      venvDir,
    };
  }

  const probe = await probeEngineRuntime(program, sourceRoot, env, run);
  const updateAvailable = Boolean(
    probe.ok && probe.version && !versionMeetsTarget(probe.version, targetVersion, maxExclusive)
  );
  return {
    installed: probe.ok,
    currentVersion: probe.version,
    targetVersion,
    targetSpec,
    updateAvailable,
    isCustomPythonPath,
    venvDir: isCustomPythonPath ? null : venvDir,
  };
}

/**
 * Upgrade the managed DSH venv to the target engine spec.
 * Shared by both explicit one-click upgrade and opt-in autoUpgradeEngine.
 */
export async function upgradeManagedVenv(options = {}) {
  const {
    env = process.env,
    platform = process.platform,
    logger = null,
    pythonPath = null,
    targetVersion = TARGET_ENGINE_VERSION,
    targetSpec = TARGET_ENGINE_SPEC,
    maxExclusive = TARGET_ENGINE_MAX_EXCLUSIVE,
    isAuto = false,
    lockTimeoutMs = DEFAULT_UPGRADE_LOCK_TIMEOUT_MS,
    lockStaleMs = DEFAULT_LOCK_STALE_MS,
    pollMs = 200,
    upgradeTimeoutMs = DEFAULT_UPGRADE_TIMEOUT_MS,
    cooldownMs = DEFAULT_FAILURE_COOLDOWN_MS,
    now = () => Date.now(),
    run = runCommand,
    exists = existsSync,
  } = options;

  // Guardrail: never touch an explicitly configured pythonPath.
  if (pythonPath && typeof pythonPath === "string" && pythonPath.trim()) {
    const custom = { command: pythonPath.trim(), prefixArgs: [] };
    const probe = await probeEngineRuntime(custom, null, env, run);
    const needsUp = probe.ok && probe.version && !versionMeetsTarget(probe.version, targetVersion, maxExclusive);
    if (needsUp) {
      logger?.warn?.(
        `anima-core: 当前使用自定义 pythonPath（v${probe.version} < 推荐 v${targetVersion}），插件不会自动改动此环境，请按需手动升级。`
      );
    }
    return {
      ok: false,
      skipped: true,
      reason: "custom_python_path",
      currentVersion: probe.version,
      targetVersion,
      error: "当前配置了自定义 pythonPath，为防影响外部环境，插件不会自动修改该 Python 环境。",
    };
  }

  const venvDir = managedVenvDir(env);
  const venvBin = venvPython(venvDir, platform);
  if (!exists(venvBin)) {
    return {
      ok: false,
      skipped: true,
      reason: "venv_missing",
      error: "托管虚拟环境尚未初始化，请先触发一次初始化或重启 DSH。",
    };
  }

  // Fast check before locking
  const preProbe = await probeEngineRuntime({ command: venvBin, prefixArgs: [] }, null, env, run);
  if (preProbe.ok && preProbe.version && versionMeetsTarget(preProbe.version, targetVersion, maxExclusive)) {
    return {
      ok: true,
      upgraded: false,
      alreadyUpToDate: true,
      currentVersion: preProbe.version,
      newVersion: preProbe.version,
      targetVersion,
      needsRestart: false,
    };
  }

  // Failure cooldown applies only to automatic background upgrades.
  if (isAuto) {
    const cd = readCooldownState(env, platform);
    if (cd && cd.targetSpec === targetSpec && typeof cd.failedAt === "number") {
      const elapsed = now() - cd.failedAt;
      if (elapsed >= 0 && elapsed < cooldownMs) {
        logger?.info?.(
          `anima-core: 距离上次自动升级失败不足 24 小时，跳过本次重试（${targetSpec}）。`
        );
        return {
          ok: false,
          skipped: true,
          reason: "cooldown",
          currentVersion: preProbe.version,
          targetVersion,
        };
      }
    }
  }

  const runtimeDir = dirname(venvDir);
  mkdirSync(runtimeDir, { recursive: true });
  const lockPath = join(runtimeDir, "bootstrap.lock");
  const lock = await acquireLock(lockPath, {
    timeoutMs: lockTimeoutMs,
    pollMs,
    staleMs: lockStaleMs,
    failOnTimeout: false,
  });
  if (!lock.acquired) {
    logger?.warn?.("anima-core: 托管环境升级锁被占用，已跳过本次升级，请稍后再试。");
    return {
      ok: false,
      skipped: true,
      reason: "lock_busy",
      currentVersion: preProbe.version,
      targetVersion,
      error: "另一个进程正在操作运行环境，请稍后再试。",
    };
  }

  try {
    // Re-read version after acquiring lock in case a concurrent process already upgraded it.
    const lockedProbe = await probeEngineRuntime({ command: venvBin, prefixArgs: [] }, null, env, run);
    if (
      lockedProbe.ok &&
      lockedProbe.version &&
      versionMeetsTarget(lockedProbe.version, targetVersion, maxExclusive)
    ) {
      return {
        ok: true,
        upgraded: false,
        alreadyUpToDate: true,
        currentVersion: lockedProbe.version,
        newVersion: lockedProbe.version,
        targetVersion,
        needsRestart: false,
      };
    }

    const oldVersion = lockedProbe.version;
    const uvProbe = await run("uv", ["--version"], { env, timeoutMs: 10000 });
    const hasUv = uvProbe.ok;
    if (!hasUv) {
      const pipProbe = await run(venvBin, ["-m", "pip", "--version"], { env, timeoutMs: 15000 });
      if (!pipProbe.ok) {
        const msg = "托管虚拟环境中未安装 pip，且系统未找到 uv，无法执行升级。";
        if (isAuto) writeCooldownState(env, platform, { targetSpec, failedAt: now(), error: msg });
        return {
          ok: false,
          reason: "no_installer",
          oldVersion,
          intact: lockedProbe.ok,
          error: msg,
        };
      }
    }

    logger?.info?.(`anima-core: 正在升级引擎（${oldVersion ? `v${oldVersion} → ` : ""}${targetSpec}）…`);
    const instRes = await installIntoVenv({
      venvBin,
      spec: targetSpec,
      hasUv,
      forceReinstall: false,
      env,
      run,
      timeoutMs: upgradeTimeoutMs,
    });

    const afterProbe = await probeEngineRuntime({ command: venvBin, prefixArgs: [] }, null, env, run);
    const verified =
      instRes.ok &&
      afterProbe.ok &&
      afterProbe.version &&
      versionMeetsTarget(afterProbe.version, targetVersion, maxExclusive);

    if (verified) {
      clearCooldownState(env, platform);
      logger?.info?.(
        `anima-core: 引擎已升级至 v${afterProbe.version}（原 v${oldVersion || "未知"}）；请重启 DSH 以使 MCP 工具进程同步加载新版本。`
      );
      return {
        ok: true,
        upgraded: true,
        oldVersion,
        newVersion: afterProbe.version,
        targetVersion,
        needsRestart: true,
        message: `引擎已从 v${oldVersion || "?"} 升级至 v${afterProbe.version}，请重启 DSH 使 MCP 工具同步生效。`,
      };
    }

    const failureReason = !instRes.ok
      ? summarizeFailure(instRes)
      : !afterProbe.ok
        ? "安装后无法导入 anima_core"
        : `安装后版本 v${afterProbe.version || "未知"} 未达到目标 ${targetVersion}`;

    if (isAuto) {
      writeCooldownState(env, platform, { targetSpec, failedAt: now(), error: failureReason });
    }

    // If the old version is still importable and unchanged, report intact failure cleanly.
    if (afterProbe.ok && oldVersion && afterProbe.version === oldVersion) {
      logger?.warn?.(`anima-core: 升级失败（旧版本 v${oldVersion} 仍完好）：${failureReason}`);
      return {
        ok: false,
        upgraded: false,
        oldVersion,
        intact: true,
        rolledBack: false,
        damaged: false,
        error: `升级失败（当前旧版本 v${oldVersion} 仍完好）：${failureReason}`,
      };
    }

    // Old environment may have been damaged mid-install — attempt rollback to oldVersion.
    let rolledBack = false;
    if (oldVersion && parseSemver(oldVersion)) {
      logger?.warn?.(`anima-core: 升级异常且环境受损，正在尝试回滚到 v${oldVersion}…`);
      const rbRes = await installIntoVenv({
        venvBin,
        spec: `anima-core-engine==${oldVersion}`,
        hasUv,
        forceReinstall: true,
        env,
        run,
        timeoutMs: upgradeTimeoutMs,
      });
      const rbProbe = await probeEngineRuntime({ command: venvBin, prefixArgs: [] }, null, env, run);
      rolledBack = Boolean(rbRes.ok && rbProbe.ok);
    }

    if (rolledBack) {
      logger?.warn?.(`anima-core: 升级失败，已自动回滚至 v${oldVersion}：${failureReason}`);
      return {
        ok: false,
        upgraded: false,
        oldVersion,
        intact: false,
        rolledBack: true,
        damaged: false,
        error: `升级失败，已自动回滚并恢复到旧版本 v${oldVersion}：${failureReason}`,
      };
    }

    const recovery = `请删除托管虚拟环境目录（${venvDir}）后重启 DSH，插件会自动重建环境。`;
    const fatalMsg = `升级失败且自动回滚旧版本（v${oldVersion || "未知"}）也失败：${failureReason}。${recovery}`;
    logger?.error?.(`anima-core: ${fatalMsg}`);
    return {
      ok: false,
      upgraded: false,
      oldVersion,
      intact: false,
      rolledBack: false,
      damaged: true,
      venvDir,
      recoveryHint: recovery,
      error: fatalMsg,
    };
  } finally {
    lock.release();
  }
}

async function bootstrapManagedVenv({
  venvDir,
  venvBin,
  env,
  run,
  exists,
  canImport,
  logger,
  engineSpec,
  lockTimeoutMs,
  lockStaleMs,
  pollMs,
}) {
  const runtimeDir = dirname(venvDir);
  mkdirSync(runtimeDir, { recursive: true });
  const lockPath = join(runtimeDir, "bootstrap.lock");
  const lock = await acquireLock(lockPath, {
    timeoutMs: lockTimeoutMs,
    pollMs,
    staleMs: lockStaleMs,
    failOnTimeout: true,
  });
  try {
    // Another process may have finished the install while we waited for the lock.
    if (exists(venvBin) && (await canImport({ command: venvBin, prefixArgs: [] }, null, env, run))) {
      return { command: venvBin, prefixArgs: [], sourceRoot: null };
    }

    const uvProbe = await run("uv", ["--version"], { env, timeoutMs: 15000 });
    const hasUv = uvProbe.ok;

    if (!exists(venvBin)) {
      let created = false;
      if (hasUv) {
        logger?.info?.("anima-core: 首次启动，正在用 uv 准备 Python 3.11 运行环境…");
        const res = await run("uv", ["venv", "--python", "3.11", venvDir], {
          env,
          timeoutMs: 600000,
        });
        if (!res.ok) {
          logger?.warn?.(
            `anima-core: uv 创建虚拟环境失败，改用系统 Python: ${summarizeFailure(res)}`
          );
        } else {
          created = true;
        }
      }
      if (!created) {
        const systemPython = await findSystemPython({ env, run });
        if (!systemPython) {
          throw new Error(
            "anima-core: 未找到 Python 3.11+，也没有可用的 uv。请安装 Python 3.11+ 或 uv 后重试（详见插件 README）。"
          );
        }
        logger?.info?.("anima-core: 首次启动，正在创建 Python 虚拟环境…");
        const res = await run(
          systemPython.command,
          [...systemPython.prefixArgs, "-m", "venv", venvDir],
          { env, timeoutMs: 600000 }
        );
        if (!res.ok || !exists(venvBin)) {
          throw new Error(
            `anima-core: 创建 Python 虚拟环境失败，请确认已安装 Python 3.11+（详见插件 README）: ${summarizeFailure(res)}`
          );
        }
      }
    }

    if (!(await canImport({ command: venvBin, prefixArgs: [] }, null, env, run))) {
      logger?.info?.("anima-core: 正在安装 anima-core-engine（首次安装需要几分钟）…");
      const res = hasUv
        ? await run("uv", ["pip", "install", "--python", venvBin, engineSpec], {
            env,
            timeoutMs: 900000,
          })
        : await run(venvBin, ["-m", "pip", "install", engineSpec], {
            env,
            timeoutMs: 900000,
          });
      if (!res.ok) {
        throw new Error(`anima-core: 安装 anima-core-engine 失败: ${summarizeFailure(res)}`);
      }
      if (!(await canImport({ command: venvBin, prefixArgs: [] }, null, env, run))) {
        throw new Error("anima-core: anima-core-engine 已安装，但仍无法导入 anima_core");
      }
    }
    return { command: venvBin, prefixArgs: [], sourceRoot: null };
  } finally {
    lock.release();
  }
}

/**
 * Resolve a Python interpreter that can import anima_core, bootstrapping a
 * managed venv (with uv or system Python) on first use when needed.
 *
 * @returns {Promise<{command: string, prefixArgs: string[], sourceRoot: string | null, version?: string | null}>}
 */
export async function ensureEngineRuntime(options = {}) {
  const {
    env = process.env,
    platform = process.platform,
    logger = null,
    animaCoreRoot = null,
    pythonPath = null,
    engineSpec = MIN_ENGINE_SPEC,
    targetVersion = TARGET_ENGINE_VERSION,
    targetSpec = TARGET_ENGINE_SPEC,
    maxExclusive = TARGET_ENGINE_MAX_EXCLUSIVE,
    autoUpgradeEngine = false,
    upgradeTimeoutMs = DEFAULT_UPGRADE_TIMEOUT_MS,
    upgradeLockTimeoutMs = DEFAULT_UPGRADE_LOCK_TIMEOUT_MS,
    lockTimeoutMs = DEFAULT_BOOTSTRAP_TIMEOUT_MS,
    lockStaleMs = DEFAULT_LOCK_STALE_MS,
    pollMs = DEFAULT_POLL_MS,
    now = () => Date.now(),
    run = runCommand,
    exists = existsSync,
  } = options;

  const root = animaCoreRoot ? resolve(animaCoreRoot) : defaultEngineRoot();
  const sourceRoot = resolveSourceRoot(root);

  if (pythonPath && typeof pythonPath === "string" && pythonPath.trim()) {
    const configured = { command: pythonPath.trim(), prefixArgs: [] };
    const probe = await probeEngineRuntime(configured, sourceRoot, env, run);
    if (!probe.ok) {
      throw new Error(
        `anima-core: 配置的 pythonPath 无法导入 anima_core（${configured.command}）。请确认已安装 anima-core-engine，或指向包含它的虚拟环境。`
      );
    }
    if (probe.version && !versionMeetsTarget(probe.version, targetVersion, maxExclusive)) {
      logger?.warn?.(
        `anima-core: 自定义 pythonPath 的引擎版本为 v${probe.version}（推荐 v${targetVersion}），插件不会改动此环境，请按需手动升级。`
      );
    }
    return { ...configured, sourceRoot, version: probe.version };
  }

  // The managed venv is the single default runtime. The bundle's MCP row points
  // at its interpreter, so never route the plugin to a source .venv or a system
  // Python that the MCP row cannot see; explicit pythonPath stays an override.
  const venvDir = managedVenvDir(env);
  const managed = { command: venvPython(venvDir, platform), prefixArgs: [] };
  if (exists(managed.command)) {
    const probe = await probeEngineRuntime(managed, null, env, run);
    if (probe.ok) {
      let activeVersion = probe.version;
      if (activeVersion && !versionMeetsTarget(activeVersion, targetVersion, maxExclusive)) {
        if (autoUpgradeEngine) {
          const upRes = await upgradeManagedVenv({
            env,
            platform,
            logger,
            targetVersion,
            targetSpec,
            maxExclusive,
            isAuto: true,
            lockTimeoutMs: upgradeLockTimeoutMs,
            lockStaleMs,
            pollMs: Math.min(pollMs, 200),
            upgradeTimeoutMs,
            now,
            run,
            exists,
          });
          if (upRes.damaged) {
            throw new Error(`anima-core: ${upRes.error}`);
          }
          if (upRes.ok && upRes.newVersion) {
            activeVersion = upRes.newVersion;
          }
        } else {
          logger?.info?.(
            `anima-core: 检测到推荐引擎版本 v${targetVersion}（当前 v${activeVersion}），可在 Anima Core 面板点击一键升级。`
          );
        }
      }
      return { ...managed, sourceRoot: null, version: activeVersion };
    }
  }

  return bootstrapManagedVenv({
    venvDir,
    venvBin: managed.command,
    env,
    run,
    exists,
    canImport: canImportEngine,
    logger,
    engineSpec,
    lockTimeoutMs,
    lockStaleMs,
    pollMs,
  });
}
