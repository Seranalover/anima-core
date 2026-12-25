import { spawn } from "node:child_process";
import { homedir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { ensureEngineRuntime } from "./runtime.js";

const DEFAULT_TIMEOUT_MS = 8000;

/**
 * Persistent NDJSON stdio client talking to `python -m anima_core.cli bridge`.
 * On first use it resolves a Python environment that can import anima_core,
 * bootstrapping a managed venv when the host has nothing installed yet.
 */
export class BridgeClient {
  constructor(options = {}) {
    this.animaCoreRoot = options.animaCoreRoot ? resolve(options.animaCoreRoot) : null;
    this.pythonPath = options.pythonPath;
    this.dataDir = options.dataDir ? String(options.dataDir) : null;
    this.readonlyLumeSync = options.readonlyLumeSync ?? true;
    this.workbenchPort = options.workbenchPort === undefined ? 8766 : options.workbenchPort;
    this.autoUpgradeEngine = Boolean(options.autoUpgradeEngine ?? false);
    this.upgradeTimeoutMs = options.upgradeTimeoutMs;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.logger = options.logger ?? console;

    this.runtime = null;
    this.proc = null;
    this.buffer = "";
    this.nextId = 1;
    this.pending = new Map();
    this.startPromise = null;
    this.closed = false;
  }

  async _ensureStarted() {
    if (this.closed) {
      throw new Error("BridgeClient is closed");
    }
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) {
      return;
    }
    if (!this.startPromise) {
      this.startPromise = this._spawnBridge().finally(() => {
        this.startPromise = null;
      });
    }
    await this.startPromise;
  }

  async _spawnBridge() {
    const runtime = await ensureEngineRuntime({
      pythonPath: this.pythonPath,
      animaCoreRoot: this.animaCoreRoot,
      autoUpgradeEngine: this.autoUpgradeEngine,
      upgradeTimeoutMs: this.upgradeTimeoutMs,
      logger: this.logger,
    });
    if (this.closed) {
      throw new Error("BridgeClient is closed");
    }
    this.runtime = runtime;

    // Always pass a concrete data directory so the bridge and the bundled MCP
    // row (which defaults to ~/.anima-core) agree even when a source pythonPath
    // is configured and the engine would otherwise pick a repo-local default.
    const dataDir = this.dataDir || process.env.ANIMA_DATA_DIR || join(homedir(), ".anima-core");

    const args = [...runtime.prefixArgs, "-m", "anima_core.cli", "bridge"];
    if (this.readonlyLumeSync) args.push("--readonly-lume-sync");
    args.push("--data-dir", dataDir);
    if (this.workbenchPort !== null && this.workbenchPort !== false) {
      args.push("--web-port", String(this.workbenchPort));
    }

    const env = { ...process.env };
    if (runtime.sourceRoot) {
      const existingPyPath = env.PYTHONPATH
        ? `${runtime.sourceRoot}${delimiter}${env.PYTHONPATH}`
        : runtime.sourceRoot;
      env.PYTHONPATH = existingPyPath;
    }
    env.PYTHONIOENCODING = "utf-8";
    env.ANIMA_DATA_DIR = dataDir;

    const child = spawn(runtime.command, args, {
      cwd: runtime.sourceRoot ?? process.cwd(),
      env,
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
    });

    await new Promise((resolvePromise, rejectPromise) => {
      const onSpawn = () => {
        child.off("error", onError);
        resolvePromise();
      };
      const onError = (err) => {
        child.off("spawn", onSpawn);
        rejectPromise(err);
      };
      child.once("spawn", onSpawn);
      child.once("error", onError);
    }).catch((err) => {
      throw new Error(
        `anima-core: 无法启动 Python 桥接（${runtime.command}）：${err?.message || err}`
      );
    });

    this.proc = child;
    this.buffer = "";

    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => this._onStdoutChunk(chunk));

    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      const msg = String(chunk).trim();
      if (msg) this.logger?.warn?.(`[anima-bridge stderr] ${msg}`);
    });

    child.on("error", (err) => {
      if (this.proc === child) this.proc = null;
      this._rejectAll(err);
    });

    child.on("exit", (code, signal) => {
      if (this.proc === child) this.proc = null;
      this._rejectAll(new Error(`anima-bridge exited (code=${code}, signal=${signal})`));
    });
  }

  _onStdoutChunk(chunk) {
    this.buffer += chunk;
    let idx = this.buffer.indexOf("\n");
    while (idx !== -1) {
      const line = this.buffer.slice(0, idx).trim();
      this.buffer = this.buffer.slice(idx + 1);
      if (line) {
        try {
          const msg = JSON.parse(line);
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            clearTimeout(entry.timer);
            if (msg.ok) {
              entry.resolve(msg.result);
            } else {
              entry.reject(new Error(msg.error || "Unknown bridge error"));
            }
          }
        } catch (err) {
          this.logger?.warn?.(`[anima-bridge] invalid JSON line: ${line}`, err);
        }
      }
      idx = this.buffer.indexOf("\n");
    }
  }

  _rejectAll(err) {
    for (const [id, entry] of this.pending.entries()) {
      this.pending.delete(id);
      clearTimeout(entry.timer);
      entry.reject(err);
    }
  }

  async request(method, params = {}) {
    await this._ensureStarted();
    const proc = this.proc;
    if (!proc || proc.exitCode !== null || !proc.stdin) {
      throw new Error("anima-bridge is not running");
    }
    const id = this.nextId++;
    const payload = JSON.stringify({ id, method, params }) + "\n";

    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`Bridge request timeout (${method}, ${this.timeoutMs}ms)`));
      }, this.timeoutMs);

      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
      try {
        proc.stdin.write(payload, "utf8");
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        rejectPromise(err);
      }
    });
  }

  async stopProcess() {
    this._rejectAll(new Error("BridgeClient restarting"));
    const proc = this.proc;
    this.proc = null;
    this.runtime = null;
    if (!proc || proc.exitCode !== null) return;
    await new Promise((resolvePromise) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolvePromise();
      };
      const timer = setTimeout(done, 2500);
      proc.once("exit", done);
      try {
        proc.stdin?.end();
      } catch {}
      try {
        proc.kill();
      } catch {
        done();
      }
    });
  }

  close() {
    this.closed = true;
    this._rejectAll(new Error("BridgeClient closed"));
    if (this.proc) {
      try {
        this.proc.stdin.end();
      } catch {}
      try {
        this.proc.kill();
      } catch {}
      this.proc = null;
    }
  }
}
