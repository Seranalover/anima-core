import test, { after } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import { apply } from "../lib/index.js";

// The plugin now always resolves the managed venv under DSH_HOME; keep tests
// hermetic instead of touching the real ~/.dsh profile.
const sharedDshHome = mkdtempSync(join(tmpdir(), "anima-dsh-home-"));
process.env.DSH_HOME = sharedDshHome;
after(() => {
  try {
    rmSync(sharedDshHome, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  } catch {}
});

function createMockCtx() {
  const sections = new Map();
  const contexts = new Map();
  const listeners = new Map();
  const rpcHandlers = new Map();
  const logs = { info: [], warn: [], error: [] };

  const ctx = {
    logger: {
      info: (m) => logs.info.push(m),
      warn: (m) => logs.warn.push(m),
      error: (m) => logs.error.push(m),
    },
    connection: {
      rpc: {
        handle(channel, handler) {
          rpcHandlers.set(channel, handler);
          return () => rpcHandlers.delete(channel);
        },
      },
    },
    systemPrompt: {
      section(spec) {
        sections.set(spec.name, spec);
        return () => sections.delete(spec.name);
      },
      context(spec) {
        contexts.set(spec.name, spec);
        return () => contexts.delete(spec.name);
      },
    },
    effect(fn) {
      return fn();
    },
    inject(_deps, cb) {
      return cb(ctx);
    },
    on(event, handler) {
      if (!listeners.has(event)) listeners.set(event, []);
      listeners.get(event).push(handler);
      return () => {
        const arr = listeners.get(event) || [];
        listeners.set(event, arr.filter((h) => h !== handler));
      };
    },
    emit(event, ...args) {
      for (const h of listeners.get(event) || []) {
        h(...args);
      }
    },
    sections,
    contexts,
    rpcHandlers,
    logs,
  };
  return ctx;
}

test("anima-dsh-plugin provides defaultContract immediately, injects layered runtime, serves embedded workbench URL, and handles session/disposed", async () => {
  const tempDir = mkdtempSync(join(tmpdir(), "anima-dsh-test-"));
  const ctx = createMockCtx();

  apply(ctx, {
    dataDir: tempDir,
    readonlyLumeSync: false,
    workbenchPort: 0,
  });

  try {
    assert.ok(ctx.sections.has("anima:persona"));
    assert.ok(ctx.contexts.has("anima:runtime"));
    assert.ok(ctx.rpcHandlers.has("/anima-workbench"));
    assert.equal(ctx.sections.get("anima:persona").interpolate, false);
    assert.equal(ctx.contexts.get("anima:runtime").interpolate, false);

    // Wait only until startup ping finishes
    for (let i = 0; i < 40; i++) {
      if (ctx.logs.info.some((m) => m.includes("stdio 桥接已就绪"))) break;
      await new Promise((r) => setTimeout(r, 100));
    }

    // Verify dynamic workbench URL RPC and loopback iframe headers
    const urlRes = await ctx.rpcHandlers.get("/anima-workbench")("getUrl");
    assert.equal(urlRes.ok, true);
    const wbUrl = urlRes.value?.url;
    assert.match(wbUrl, /^http:\/\/127\.0\.0\.1:\d+$/);

    const upStatusRes = await ctx.rpcHandlers.get("/anima-workbench")("getUpdateStatus");
    assert.equal(upStatusRes.ok, true);
    assert.equal(typeof upStatusRes.value?.targetVersion, "string");
    assert.equal(upStatusRes.value?.isCustomPythonPath, false);

    const badVerRes = await ctx.rpcHandlers.get("/anima-workbench")("upgradeEngine", { targetVersion: "0.6.3;bad" });
    assert.equal(badVerRes.ok, false);
    assert.equal(badVerRes.error?.code, "invalid_target_version");

    const overMaxRes = await ctx.rpcHandlers.get("/anima-workbench")("upgradeEngine", { targetVersion: "0.7.0" });
    assert.equal(overMaxRes.ok, false);
    assert.equal(overMaxRes.error?.code, "unsupported_target_version");

    const httpResp = await fetch(`${wbUrl}/?embed=dsh&theme=dark`);
    assert.equal(httpResp.status, 200);
    const csp = httpResp.headers.get("content-security-policy") || "";
    assert.ok(csp.includes("frame-ancestors 'self' http://127.0.0.1:* http://localhost:* dsh-app:"));

    // Verify client.js loads cleanly under DSH __ModuleLoader__ and registers main + sidebar.panellist slots
    const clientCode = readFileSync(
      resolve(dirname(fileURLToPath(import.meta.url)), "..", "lib", "client.js"),
      "utf8"
    );
    let loadedMod = null;
    const fakeWin = {
      __ModuleLoader__: {
        load({ id, factory }) {
          assert.equal(id, "anima-dsh-plugin");
          loadedMod = factory((dep) => {
            assert.equal(dep, "react");
            return { createElement: () => ({}), useState: (v) => [v, () => {}], useEffect: () => {}, useRef: () => ({ current: null }) };
          });
        },
      },
      getComputedStyle: () => ({ backgroundColor: "rgb(20, 20, 20)" }),
    };
    vm.runInNewContext(clientCode, {
      window: fakeWin,
      document: { documentElement: { lang: "zh-CN" }, body: null, querySelector: () => null },
      navigator: { language: "zh-CN" },
    });
    assert.ok(loadedMod && typeof loadedMod.apply === "function");
    const registeredSlots = [];
    loadedMod.apply({
      connection: { rpc: { call: async () => urlRes } },
      slots: {
        inject(name, fn) { return fn(); },
        register(meta, comp) {
          registeredSlots.push({ meta, comp });
          return () => {};
        },
      },
      effect(fn) { return fn(); },
    });
    assert.ok(registeredSlots.some((s) => s.meta.name === "main" && s.meta.key === "anima-workbench"));
    assert.ok(
      registeredSlots.some(
        (s) => s.meta.name === "sidebar.panellist" && s.meta.id === "anima-workbench" && s.meta.label === "Anima Core"
      )
    );

    // Even before any user/message or warmContract(sid) completes, section() must synchronously return defaultContract
    const coldSid = "dsh-sess-cold";
    const coldContext = {
      agent: {
        session: {
          id: coldSid,
          deriveMessages: () => [{ role: "user", content: [{ type: "text", text: "你好呀" }] }],
        },
      },
    };
    const immediateContract = ctx.sections.get("anima:persona").text(coldContext);
    assert.ok(immediateContract.length > 0, "cold first turn must immediately get defaultContract");

    // Trigger user/message to start async prefetch for runtime
    ctx.emit("session/event", { id: coldSid }, {
      type: "user/message",
      data: { role: "user", content: [{ type: "text", text: "你好呀" }] },
    });

    let runtimeText = "";
    for (let i = 0; i < 40; i++) {
      runtimeText = ctx.contexts.get("anima:runtime").text(coldContext);
      if (runtimeText) break;
      await new Promise((r) => setTimeout(r, 100));
    }

    const contractAfter = ctx.sections.get("anima:persona").text(coldContext);
    assert.equal(contractAfter, immediateContract, "contract section must remain byte-identical");
    assert.ok(runtimeText.includes("Anima场景="), "runtime context should include Anima header");

    // On cache miss, text() must return lastRuntime (never empty)
    const missContext = {
      agent: {
        session: {
          id: coldSid,
          deriveMessages: () => [{ role: "user", content: [{ type: "text", text: "未缓存的新问题" }] }],
        },
      },
    };
    const fallbackText = ctx.contexts.get("anima:runtime").text(missContext);
    assert.equal(fallbackText, runtimeText);

    // Conflict detection in one session must block only that session without locking out new sessions
    ctx.emit("session/event", { id: coldSid }, {
      type: "request/context",
      data: { systemPrompt: "〔说话人切换〕来自 lume 的另一份契约" },
    });
    assert.equal(ctx.sections.get("anima:persona").text(coldContext), "");
    assert.equal(ctx.contexts.get("anima:runtime").text(coldContext), "");
    assert.ok(ctx.logs.error.some((m) => m.includes("已停止本会话注入")));

    // session/disposed clears the session state cleanly
    ctx.emit("session/disposed", { id: coldSid });
    const afterDispose = ctx.sections.get("anima:persona").text(coldContext);
    assert.equal(afterDispose, immediateContract);
  } finally {
    ctx.emit("dispose");
    await new Promise((r) => setTimeout(r, 100));
    try {
      rmSync(tempDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
    } catch {}
  }
});

test("anima-dsh-plugin falls back to webServer.register when connection.rpc.handle throws", async () => {
  const tempDir = mkdtempSync(join(tmpdir(), "anima-dsh-fallback-"));
  const ctx = createMockCtx();
  const routes = [];
  ctx.connection.rpc.handle = () => {
    throw new Error('cannot get property "webServer" without inject');
  };
  ctx.webServer = {
    register(route) {
      routes.push(route);
      return () => {};
    },
  };

  apply(ctx, {
    dataDir: tempDir,
    readonlyLumeSync: false,
    workbenchPort: 0,
  });

  try {
    for (let i = 0; i < 40; i++) {
      if (ctx.logs.info.some((m) => m.includes("stdio 桥接已就绪"))) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    assert.equal(routes.length, 1);
    assert.equal(routes[0].path, "/anima-workbench");

    const req = {
      method: "POST",
      url: "/anima-workbench/getUrl",
      headers: { "content-type": "application/json" },
      async *[Symbol.asyncIterator]() {
        yield JSON.stringify({ type: "client-request", rpcId: "rpc-1", method: "getUrl", payload: {} });
      },
    };
    let statusCode = 0;
    let bodyText = "";
    const res = {
      writeHead(code) { statusCode = code; },
      end(chunk) { bodyText = String(chunk || ""); },
    };
    await routes[0].handler(req, res);
    assert.equal(statusCode, 200);
    const parsed = JSON.parse(bodyText);
    assert.equal(parsed.type, "server-response");
    assert.equal(parsed.rpcId, "rpc-1");
    assert.equal(parsed.result.ok, true);
    assert.match(parsed.result.value.url, /^http:\/\/127\.0\.0\.1:\d+$/);
  } finally {
    ctx.emit("dispose");
    await new Promise((r) => setTimeout(r, 100));
    try {
      rmSync(tempDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
    } catch {}
  }
});
