import { BridgeClient } from "./bridge-client.js";
import { makeRpcRoute } from "./rpc-bridge.js";
import {
  TARGET_ENGINE_MAX_EXCLUSIVE,
  TARGET_ENGINE_SPEC,
  TARGET_ENGINE_VERSION,
  checkManagedEngineStatus,
  compareSemver,
  parseSemver,
  upgradeManagedVenv,
} from "./runtime.js";
import { currentUserText, isUserAuthored, messageText, visibleText } from "./text.js";

const DEFAULT_PERSONA_ORDER = 10000;
const DEFAULT_RUNTIME_ORDER = 10050;
const CONFLICT_MARKER = "〔说话人切换〕";
const MAX_CACHE_ENTRIES_PER_SESSION = 32;

export const name = "anima-core";
export const inject = ["systemPrompt"];

function createSessionState() {
  return {
    lastContract: "",
    lastRuntime: "",
    runtimeByCacheKey: new Map(),
    pendingPrefetchKeys: new Set(),
    pendingContract: false,
    conflictBlocked: false,
    conflictLogged: false,
    userText: "",
    assistantText: "",
    turnIndex: 0,
  };
}

function setBoundedCache(map, key, value) {
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > MAX_CACHE_ENTRIES_PER_SESSION) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}

function hasExternalPersonaMarker(eventData, ownCandidates = []) {
  let sysText =
    typeof eventData?.systemPrompt === "string"
      ? eventData.systemPrompt
      : typeof eventData?.system === "string"
        ? eventData.system
        : "";
  if (!sysText) return false;
  for (const own of ownCandidates) {
    if (own) sysText = sysText.replace(own, "");
  }
  return sysText.includes(CONFLICT_MARKER);
}

export function apply(ctx, config = {}) {
  const enabled = config.enabled ?? true;
  if (!enabled) {
    ctx.logger?.info?.("anima-core: 插件已通过 config.enabled=false 禁用注入。");
    return;
  }

  const personaOrder = config.personaOrder ?? DEFAULT_PERSONA_ORDER;
  const runtimeOrder = config.runtimeOrder ?? DEFAULT_RUNTIME_ORDER;
  const layeredOn = (config.layeredInjection ?? true) && typeof ctx.systemPrompt?.context === "function";

  if ((config.layeredInjection ?? true) && typeof ctx.systemPrompt?.context !== "function") {
    ctx.logger?.warn?.(
      "anima-core: 当前宿主不支持 systemPrompt.context，动态记忆段并回 section()（前缀缓存收益降低，功能不受影响）。"
    );
  }

  const bridge = new BridgeClient({
    pythonPath: config.pythonPath,
    animaCoreRoot: config.animaCoreRoot,
    dataDir: config.dataDir,
    readonlyLumeSync: config.readonlyLumeSync ?? true,
    workbenchPort: config.workbenchPort === undefined ? 8766 : config.workbenchPort,
    autoUpgradeEngine: config.autoUpgradeEngine ?? false,
    upgradeTimeoutMs: config.upgradeTimeoutMs,
    logger: ctx.logger,
  });

  if (!config.dataDir && !process.env.ANIMA_DATA_DIR) {
    ctx.logger?.warn?.(
      "anima-core: 未配置 config.dataDir 或 ANIMA_DATA_DIR，将使用默认数据目录；为防止多 Agent 串库，请在 cordis.patch.yml 中显式配置 config.dataDir。"
    );
  }

  const sessions = new Map();
  let defaultContract = "";
  let workbenchUrl = null;
  let upgrading = false;
  let upgradedTo = null;
  let needsRestart = false;
  let lastUpgradeError = null;
  let lastEngineVersion = null;

  // Warm up bridge and fetch default contract fallback on startup (non-blocking)
  bridge
    .request("ping", {})
    .then((info) => {
      if (typeof info?.default_contract === "string" && info.default_contract) {
        defaultContract = info.default_contract;
      }
      if (typeof info?.web_url === "string" && info.web_url) {
        workbenchUrl = info.web_url;
      }
      if (typeof info?.version === "string" && info.version) {
        lastEngineVersion = info.version;
      }
      ctx.logger?.info?.(
        `anima-core: stdio 桥接已就绪 (v${info.version}, default=${info.default_scenario}/${info.default_persona}${workbenchUrl ? `, ui=${workbenchUrl}` : ""})`
      );
    })
    .catch((err) => {
      ctx.logger?.warn?.(`anima-core: stdio 桥接预热失败，将在首轮对话时重试: ${err?.message || err}`);
    });

  // Expose optional RPC channel for the DSH browser client to fetch the actual workbench URL and trigger upgrades
  ctx.inject?.(["connection", "webServer"], (webCtx) => {
    const channel = "/anima-workbench";
    const dispatch = async (endpoint, payload) => {
      if (endpoint === "getUrl") {
        if (!workbenchUrl) {
          const res = await bridge.request("get_workbench_url", {});
          if (typeof res?.web_url === "string" && res.web_url) {
            workbenchUrl = res.web_url;
          }
        }
        if (workbenchUrl) {
          return { ok: true, value: { url: workbenchUrl } };
        }
        return {
          ok: false,
          error: { code: "unavailable", message: "Workbench HTTP server is not running", details: {} },
        };
      }
      if (endpoint === "getUpdateStatus") {
        try {
          const st = await checkManagedEngineStatus({
            pythonPath: config.pythonPath,
            animaCoreRoot: config.animaCoreRoot,
          });
          const currVer = st.currentVersion || lastEngineVersion;
          return {
            ok: true,
            value: {
              currentVersion: currVer,
              targetVersion: st.targetVersion || TARGET_ENGINE_VERSION,
              targetSpec: st.targetSpec || TARGET_ENGINE_SPEC,
              updateAvailable: Boolean(st.updateAvailable && !needsRestart),
              isCustomPythonPath: Boolean(st.isCustomPythonPath),
              upgrading,
              upgradedTo,
              needsRestart,
              lastError: lastUpgradeError,
            },
          };
        } catch (err) {
          return {
            ok: false,
            error: { code: "check_failed", message: String(err?.message || err), details: {} },
          };
        }
      }
      if (endpoint === "upgradeEngine") {
        if (upgrading) {
          return {
            ok: false,
            error: { code: "busy", message: "升级正在进行中，请稍候…", details: {} },
          };
        }
        upgrading = true;
        lastUpgradeError = null;
        try {
          if (config.pythonPath && typeof config.pythonPath === "string" && config.pythonPath.trim()) {
            const customRes = await upgradeManagedVenv({
              pythonPath: config.pythonPath,
              logger: ctx.logger,
              isAuto: false,
            });
            return {
              ok: false,
              error: { code: "custom_python_path", message: customRes.error, details: customRes },
            };
          }
          // Stop bridge before upgrading so Windows file handles on the managed venv are released.
          const rawTarget =
            payload && typeof payload.targetVersion === "string"
              ? payload.targetVersion.trim()
              : "";
          let reqTargetVersion = TARGET_ENGINE_VERSION;
          let reqTargetSpec = TARGET_ENGINE_SPEC;
          if (rawTarget) {
            if (!parseSemver(rawTarget)) {
              return {
                ok: false,
                error: {
                  code: "invalid_target_version",
                  message: `无效的目标版本号：${rawTarget}`,
                  details: { targetVersion: rawTarget },
                },
              };
            }
            const cmpMax = compareSemver(rawTarget, TARGET_ENGINE_MAX_EXCLUSIVE);
            if (cmpMax !== null && cmpMax >= 0) {
              return {
                ok: false,
                error: {
                  code: "unsupported_target_version",
                  message: `目标版本 v${rawTarget.replace(/^v/i, "")} 超出当前插件兼容上限（<${TARGET_ENGINE_MAX_EXCLUSIVE}），请先更新 anima-dsh-plugin。`,
                  details: { targetVersion: rawTarget, maxExclusive: TARGET_ENGINE_MAX_EXCLUSIVE },
                },
              };
            }
            const normTarget = rawTarget.replace(/^v/i, "");
            reqTargetVersion = normTarget;
            reqTargetSpec = `anima-core-engine==${normTarget}`;
          }
          await bridge.stopProcess();
          workbenchUrl = null;
          const upRes = await upgradeManagedVenv({
            logger: ctx.logger,
            isAuto: false,
            targetVersion: reqTargetVersion,
            targetSpec: reqTargetSpec,
            upgradeTimeoutMs: config.upgradeTimeoutMs,
          });
          if (!upRes.ok) {
            lastUpgradeError = upRes.error || "升级失败";
            // Restart bridge only if venv is not damaged.
            if (!upRes.damaged) {
              try {
                const info = await bridge.request("ping", {});
                if (typeof info?.web_url === "string" && info.web_url) workbenchUrl = info.web_url;
              } catch {}
            }
            return {
              ok: false,
              error: { code: upRes.damaged ? "damaged" : "upgrade_failed", message: lastUpgradeError, details: upRes },
            };
          }
          // Restart bridge on upgraded engine so Workbench refreshes immediately.
          try {
            const info = await bridge.request("ping", {});
            if (typeof info?.default_contract === "string" && info.default_contract) {
              defaultContract = info.default_contract;
            }
            if (typeof info?.web_url === "string" && info.web_url) {
              workbenchUrl = info.web_url;
            }
            if (typeof info?.version === "string" && info.version) {
              lastEngineVersion = info.version;
            }
          } catch (restartErr) {
            ctx.logger?.warn?.(`anima-core: 升级后重启桥接失败: ${restartErr?.message || restartErr}`);
          }
          if (upRes.upgraded) {
            upgradedTo = upRes.newVersion || reqTargetVersion;
            needsRestart = true;
          }
          return {
            ok: true,
            value: {
              ...upRes,
              workbenchUrl,
            },
          };
        } finally {
          upgrading = false;
        }
      }
      return {
        ok: false,
        error: { code: "not-found", message: `Unknown endpoint: ${endpoint}`, details: {} },
      };
    };

    try {
      const rpc = webCtx.connection?.rpc;
      if (rpc && typeof rpc.handle === "function") {
        webCtx.effect(
          () => rpc.handle(channel, dispatch, { authority: "trusted-host" }),
          "anima.workbench-rpc"
        );
        webCtx.logger?.info?.(`anima-core: RPC 通道 ${channel} 已通过 connection.rpc.handle 注册`);
        return;
      }
    } catch (err) {
      webCtx.logger?.warn?.(
        `anima-core: connection.rpc.handle(${channel}) 失败，尝试回退 webServer.register: ${err?.message || err}`
      );
    }

    try {
      const guard =
        typeof webCtx.connection?.requestRejection === "function"
          ? (req) => webCtx.connection.requestRejection(req)
          : undefined;
      webCtx.effect(
        () => webCtx.webServer.register(makeRpcRoute(channel, dispatch, guard)),
        "anima.workbench-rpc-fallback"
      );
      webCtx.logger?.info?.(`anima-core: RPC 通道 ${channel} 已通过 webServer.register 回退注册`);
    } catch (fallbackErr) {
      webCtx.logger?.error?.(
        `anima-core: 注册 ${channel} RPC 失败（rpc.handle 与 webServer.register 均失败）: ${fallbackErr?.message || fallbackErr}`
      );
    }
  });

  function getSession(sid) {
    let st = sessions.get(sid);
    if (!st) {
      st = createSessionState();
      sessions.set(sid, st);
    }
    return st;
  }

  function warmContract(sid) {
    const st = getSession(sid);
    if (st.conflictBlocked || st.lastContract || st.pendingContract) return;
    st.pendingContract = true;
    bridge
      .request("get_contract", { conversation_id: sid })
      .then((res) => {
        if (typeof res?.contract === "string" && res.contract) {
          st.lastContract = res.contract;
        }
      })
      .catch((err) => {
        ctx.logger?.warn?.(`anima-core: get_contract(${sid}) 失败: ${err?.message || err}`);
      })
      .finally(() => {
        st.pendingContract = false;
      });
  }

  function prefetchTurn(sid, query) {
    const st = getSession(sid);
    if (st.conflictBlocked) return;
    const key = `${sid}|${query}`;
    if (st.runtimeByCacheKey.has(key) || st.pendingPrefetchKeys.has(key)) return;
    st.pendingPrefetchKeys.add(key);

    bridge
      .request("prefetch_turn", {
        conversation_id: sid,
        query,
        turn_index: st.turnIndex,
      })
      .then((res) => {
        if (typeof res?.contract === "string" && res.contract) {
          st.lastContract = res.contract;
        }
        if (typeof res?.runtime === "string" && res.runtime) {
          setBoundedCache(st.runtimeByCacheKey, key, res.runtime);
          st.lastRuntime = res.runtime;
        }
      })
      .catch((err) => {
        ctx.logger?.warn?.(`anima-core: prefetch_turn(${sid}) 失败: ${err?.message || err}`);
      })
      .finally(() => {
        st.pendingPrefetchKeys.delete(key);
      });
  }

  function getStableText(sid) {
    const st = getSession(sid);
    if (st.conflictBlocked) return "";
    if (!st.lastContract) warmContract(sid);
    const contractText = st.lastContract || defaultContract;
    if (layeredOn) return contractText;
    const runtime = getRuntimeText(sid, st.userText);
    return [contractText, runtime].filter(Boolean).join("\n\n");
  }

  function getRuntimeText(sid, query) {
    const st = getSession(sid);
    if (st.conflictBlocked) return "";
    const key = `${sid}|${query}`;
    const cached = st.runtimeByCacheKey.get(key);
    if (cached) {
      st.lastRuntime = cached;
      return cached;
    }
    prefetchTurn(sid, query);
    // Never return empty once lastRuntime has been populated
    return st.lastRuntime;
  }

  ctx.effect(() => {
    return ctx.systemPrompt.section({
      name: "anima:persona",
      order: personaOrder,
      interpolate: false,
      text: (context) => {
        const sid = context?.agent?.session?.id ?? context?.agent?.id;
        return sid ? getStableText(String(sid)) : defaultContract;
      },
    });
  }, "anima.persona-section");

  if (layeredOn) {
    ctx.effect(() => {
      return ctx.systemPrompt.context({
        name: "anima:runtime",
        order: runtimeOrder,
        interpolate: false,
        text: (context) => {
          const sid = context?.agent?.session?.id ?? context?.agent?.id;
          if (!sid) return "";
          const s = String(sid);
          const st = getSession(s);
          const query = currentUserText(context, st.userText);
          return getRuntimeText(s, query);
        },
      });
    }, "anima.runtime-context");
  }

  ctx.effect(() => {
    return ctx.on("session/event", (session, event) => {
      const sid = session?.id ?? session?.agent?.id;
      if (!sid || !event) return;
      const s = String(sid);
      const st = getSession(s);

      switch (event.type) {
        case "request/context": {
          if (hasExternalPersonaMarker(event.data, [st.lastContract, defaultContract])) {
            st.conflictBlocked = true;
            if (!st.conflictLogged) {
              st.conflictLogged = true;
              ctx.logger?.error?.(
                `anima-core: 会话 ${s} 的系统提示词中检测到外部「${CONFLICT_MARKER}」，已停止本会话注入。请确认 profile 中 lume 已设置 disabled: true。`
              );
            }
          }
          break;
        }
        case "user/message": {
          if (!isUserAuthored(event.data)) break;
          const text = messageText(event.data);
          if (!text) break;
          st.userText = text;
          warmContract(s);
          prefetchTurn(s, text);
          break;
        }
        case "assistant/message": {
          const text = visibleText(event.data?.message ?? event.data);
          if (text) st.assistantText = text;
          break;
        }
        case "turn/end": {
          const userInput = st.userText;
          const assistantOutput = st.assistantText;
          st.userText = "";
          st.assistantText = "";
          st.turnIndex += 1;
          if (!userInput) break;
          bridge
            .request("turn_end", {
              conversation_id: s,
              user_input: userInput,
              assistant_output: assistantOutput || null,
            })
            .catch((err) => {
              ctx.logger?.warn?.(`anima-core: turn_end(${s}) 异步回写失败: ${err?.message || err}`);
            });
          break;
        }
      }
    });
  }, "anima.session-events");

  ctx.effect(() => {
    return ctx.on("session/disposed", (session) => {
      const sid = session?.id ?? session?.agent?.id;
      if (!sid) return;
      const s = String(sid);
      sessions.delete(s);
      bridge.request("dispose_session", { conversation_id: s }).catch(() => {});
    });
  }, "anima.session-disposed");

  ctx.on("dispose", () => {
    sessions.clear();
    bridge.close();
  });
}
