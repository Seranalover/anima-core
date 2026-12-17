import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { apply } from "../lib/index.js";

function createMockCtx() {
  const sections = new Map();
  const contexts = new Map();
  const listeners = new Map();
  const logs = { info: [], warn: [], error: [] };

  const ctx = {
    logger: {
      info: (m) => logs.info.push(m),
      warn: (m) => logs.warn.push(m),
      error: (m) => logs.error.push(m),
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
    logs,
  };
  return ctx;
}

test("anima-dsh-plugin provides defaultContract immediately, injects layered runtime, and handles session/disposed", async () => {
  const tempDir = mkdtempSync(join(tmpdir(), "anima-dsh-test-"));
  const ctx = createMockCtx();

  apply(ctx, {
    dataDir: tempDir,
    readonlyLumeSync: false,
  });

  try {
    assert.ok(ctx.sections.has("anima:persona"));
    assert.ok(ctx.contexts.has("anima:runtime"));
    assert.equal(ctx.sections.get("anima:persona").interpolate, false);
    assert.equal(ctx.contexts.get("anima:runtime").interpolate, false);

    // Wait only until startup ping finishes
    for (let i = 0; i < 40; i++) {
      if (ctx.logs.info.some((m) => m.includes("stdio 桥接已就绪"))) break;
      await new Promise((r) => setTimeout(r, 100));
    }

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
