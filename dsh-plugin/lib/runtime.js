import { spawn } from "node:child_process";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  rmSync,
  statSync,
  writeSync,
} from "node:fs";
import { homedir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const MIN_ENGINE_SPEC = "anima-core-engine>=0.4.1";
const DEFAULT_BOOTSTRAP_TIMEOUT_MS = 20 * 60 * 1000;
const DEFAULT_LOCK_STALE_MS = 30 * 60 * 1000;
const DEFAULT_POLL_MS = 1000;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Same resolution as @deepseek-ai/dsh-home-paths: DSH_HOME, else ~/.dsh. */
export function resolveDshHome(env = process.env) {
  const configured = typeof env.DSH_HOME === "string" ? env.DSH_HOME.trim() : "";
  return configured ? resolve(configured) : join(homedir(), ".dsh");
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

async function canImportEngine(program, sourceRoot, env, run = runCommand) {
  const res = await run(
    program.command,
    [...program.prefixArgs, "-c", "import anima_core"],
    { env: envWithSourceRoot(env, sourceRoot), timeoutMs: 20000 }
  );
  return res.ok;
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

async function acquireLock(lockPath, { timeoutMs, pollMs, staleMs }) {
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
      if (Date.now() - start > timeoutMs) {
        throw new Error("anima-core: 等待另一个进程安装引擎运行环境超时，请稍后重试");
      }
      await sleep(pollMs);
    }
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
 * @returns {Promise<{command: string, prefixArgs: string[], sourceRoot: string | null}>}
 */
export async function ensureEngineRuntime(options = {}) {
  const {
    env = process.env,
    platform = process.platform,
    logger = null,
    animaCoreRoot = null,
    pythonPath = null,
    engineSpec = MIN_ENGINE_SPEC,
    lockTimeoutMs = DEFAULT_BOOTSTRAP_TIMEOUT_MS,
    lockStaleMs = DEFAULT_LOCK_STALE_MS,
    pollMs = DEFAULT_POLL_MS,
    run = runCommand,
    exists = existsSync,
  } = options;

  const root = animaCoreRoot ? resolve(animaCoreRoot) : defaultEngineRoot();
  const sourceRoot = resolveSourceRoot(root);

  if (pythonPath && typeof pythonPath === "string" && pythonPath.trim()) {
    const configured = { command: pythonPath.trim(), prefixArgs: [] };
    if (!(await canImportEngine(configured, sourceRoot, env, run))) {
      throw new Error(
        `anima-core: 配置的 pythonPath 无法导入 anima_core（${configured.command}）。请确认已安装 anima-core-engine，或指向包含它的虚拟环境。`
      );
    }
    return { ...configured, sourceRoot };
  }

  if (sourceRoot) {
    const sourceVenv = {
      command: venvPython(join(sourceRoot, ".venv"), platform),
      prefixArgs: [],
    };
    if (
      exists(sourceVenv.command) &&
      (await canImportEngine(sourceVenv, sourceRoot, env, run))
    ) {
      return { ...sourceVenv, sourceRoot };
    }
  }

  const venvDir = managedVenvDir(env);
  const managed = { command: venvPython(venvDir, platform), prefixArgs: [] };
  if (exists(managed.command) && (await canImportEngine(managed, null, env, run))) {
    return { ...managed, sourceRoot: null };
  }

  const systemPython = await findSystemPython({ env, run });
  if (systemPython && (await canImportEngine(systemPython, null, env, run))) {
    return { ...systemPython, sourceRoot: null };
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
