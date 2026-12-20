import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import {
  MIN_ENGINE_SPEC,
  ensureEngineRuntime,
  managedVenvDir,
  resolveDshHome,
  venvPython,
} from "../lib/runtime.js";

function tempHome() {
  return mkdtempSync(join(tmpdir(), "anima-runtime-test-"));
}

test("runtime paths follow DSH_HOME and platform venv layout", () => {
  const home = tempHome();
  try {
    const env = { DSH_HOME: home };
    assert.equal(resolveDshHome(env), resolve(home));
    assert.equal(managedVenvDir(env), join(resolve(home), "anima-core", "runtime", "venv"));
    assert.equal(
      venvPython("/venv", "win32"),
      join("/venv", "Scripts", "python.exe")
    );
    assert.equal(venvPython("/venv", "linux"), join("/venv", "bin", "python"));
    assert.ok(resolveDshHome({}).endsWith(".dsh"));
  } finally {
    rmSync(home, { recursive: true, force: true });
  }
});

test("configured pythonPath that cannot import anima_core fails with a clear error", async () => {
  const home = tempHome();
  try {
    await assert.rejects(
      ensureEngineRuntime({
        env: { DSH_HOME: home },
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
  const env = { DSH_HOME: home };
  const venvDir = managedVenvDir(env);
  const py = venvPython(venvDir);
  const commands = [];
  const logs = { info: [], warn: [] };
  let venvCreated = false;
  let installed = false;

  // Simulate a previously killed installer leaving a stale lock behind.
  const runtimeDir = dirname(venvDir);
  mkdirSync(runtimeDir, { recursive: true });
  writeFileSync(join(runtimeDir, "bootstrap.lock"), JSON.stringify({ pid: 999999999, at: 0 }));

  const run = async (command, args) => {
    commands.push([command, ...args].join(" "));
    if (command === "uv" && args[0] === "--version") return { ok: true, code: 0 };
    if (command === "uv" && args[0] === "venv") {
      venvCreated = true;
      return { ok: true, code: 0 };
    }
    if (command === "uv" && args[0] === "pip" && args[1] === "install") {
      installed = true;
      return { ok: true, code: 0 };
    }
    if (command === py) {
      if (args.includes("import anima_core")) {
        return installed ? { ok: true, code: 0 } : { ok: false, code: 1 };
      }
      if (args.includes("pip") && args.includes("install")) {
        installed = true;
        return { ok: true, code: 0 };
      }
    }
    if (["py", "python", "python3"].includes(command)) {
      if (args.some((a) => a.includes("version_info"))) return { ok: true, code: 0 };
      return { ok: false, code: 1 };
    }
    return { ok: false, code: 1 };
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
  const env = { DSH_HOME: home };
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
    if (command === py) {
      if (args.includes("import anima_core")) return { ok: installed, code: installed ? 0 : 1 };
    }
    // A system Python that could import the engine must still not be chosen.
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
        env: { DSH_HOME: home },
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
