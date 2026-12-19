import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_TIMEOUT_MS = 8000;

function resolveDefaultRoot() {
  const here = dirname(fileURLToPath(import.meta.url));
  return resolve(here, "..", "..");
}

function resolvePythonExecutable(root, configuredPython) {
  if (configuredPython && typeof configuredPython === "string") {
    return configuredPython.trim();
  }
  const winVenv = join(root, ".venv", "Scripts", "python.exe");
  if (existsSync(winVenv)) return winVenv;
  const unixVenv = join(root, ".venv", "bin", "python");
  if (existsSync(unixVenv)) return unixVenv;
  return process.platform === "win32" ? "python" : "python3";
}

/**
 * Persistent NDJSON stdio client talking to `python -m anima_core.cli bridge`.
 */
export class BridgeClient {
  constructor(options = {}) {
    this.root = options.animaCoreRoot ? resolve(options.animaCoreRoot) : resolveDefaultRoot();
    // `root` is a source checkout only when it actually contains the anima_core package;
    // in an npm installation it resolves to node_modules and must not be added to PYTHONPATH.
    this.sourceRoot = existsSync(join(this.root, "anima_core")) ? this.root : null;
    this.python = resolvePythonExecutable(this.root, options.pythonPath);
    this.dataDir = options.dataDir ? String(options.dataDir) : null;
    this.readonlyLumeSync = options.readonlyLumeSync ?? true;
    this.workbenchPort = options.workbenchPort === undefined ? 8766 : options.workbenchPort;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.logger = options.logger ?? console;

    this.proc = null;
    this.buffer = "";
    this.nextId = 1;
    this.pending = new Map();
    this.closed = false;
  }

  ensureStarted() {
    if (this.closed) {
      throw new Error("BridgeClient is closed");
    }
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) {
      return;
    }

    const args = ["-m", "anima_core.cli", "bridge"];
    if (this.readonlyLumeSync) args.push("--readonly-lume-sync");
    if (this.dataDir) args.push("--data-dir", this.dataDir);
    if (this.workbenchPort !== null && this.workbenchPort !== false) {
      args.push("--web-port", String(this.workbenchPort));
    }

    const env = { ...process.env };
    if (this.sourceRoot) {
      const existingPyPath = env.PYTHONPATH ? `${this.sourceRoot}${delimiter}${env.PYTHONPATH}` : this.sourceRoot;
      env.PYTHONPATH = existingPyPath;
    }
    env.PYTHONIOENCODING = "utf-8";
    if (this.dataDir) {
      env.ANIMA_DATA_DIR = this.dataDir;
    }

    const child = spawn(this.python, args, {
      cwd: this.sourceRoot ?? process.cwd(),
      env,
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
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

  request(method, params = {}) {
    this.ensureStarted();
    const id = this.nextId++;
    const payload = JSON.stringify({ id, method, params }) + "\n";

    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`Bridge request timeout (${method}, ${this.timeoutMs}ms)`));
      }, this.timeoutMs);

      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
      try {
        this.proc.stdin.write(payload, "utf8");
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        rejectPromise(err);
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
