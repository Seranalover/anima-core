window.__ModuleLoader__.load({
  id: "anima-dsh-plugin",
  factory: (require) => {
    var module = { exports: {} };
    var exports = module.exports;
    var React = require("react");

    var PANEL_KEY = "anima-workbench";
    var RPC_CHANNEL = "/anima-workbench";
    var inject = ["slots", "connection"];

    function detectTheme() {
      try {
        var nodes = [document.documentElement, document.body, document.querySelector("main")];
        var dark = 0;
        var light = 0;
        for (var i = 0; i < nodes.length; i++) {
          if (!nodes[i]) continue;
          var bg = window.getComputedStyle(nodes[i]).backgroundColor || "";
          var m = /rgba?\(([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\/\s]+([\d.]+))?\)/.exec(bg);
          if (!m) continue;
          if (m[4] !== undefined && Number(m[4]) <= 0.5) continue;
          var luma = (0.2126 * Number(m[1]) + 0.7152 * Number(m[2]) + 0.0722 * Number(m[3])) / 255;
          if (luma <= 0.4) dark++;
          else light++;
        }
        return dark > light ? "dark" : "light";
      } catch (_err) {
        return "light";
      }
    }

    function detectLang() {
      var raw = (document.documentElement.lang || navigator.language || "zh").toLowerCase();
      return raw.indexOf("zh") === 0 ? "zh" : "en";
    }

    function apply(ctx) {
      var conn = ctx.connection;

      function fetchWorkbenchUrl() {
        if (!conn || !conn.rpc || typeof conn.rpc.call !== "function") {
          return Promise.reject(new Error("DSH connection RPC unavailable"));
        }
        return conn.rpc.call(RPC_CHANNEL, "getUrl", {}, void 0).then(function (res) {
          var url = res && res.ok ? (res.value && res.value.url) || res.url : null;
          if (typeof url === "string" && url) {
            return url;
          }
          var msg = (res && res.error && (res.error.message || res.error)) || "Workbench service is not running";
          throw new Error(String(msg));
        });
      }

      function fetchUpdateStatus() {
        if (!conn || !conn.rpc || typeof conn.rpc.call !== "function") {
          return Promise.resolve(null);
        }
        return conn.rpc
          .call(RPC_CHANNEL, "getUpdateStatus", {}, void 0)
          .then(function (res) {
            return res && res.ok ? res.value || null : null;
          })
          .catch(function () {
            return null;
          });
      }

      function triggerEngineUpgrade(targetVersion) {
        if (!conn || !conn.rpc || typeof conn.rpc.call !== "function") {
          return Promise.reject(new Error("DSH connection RPC unavailable"));
        }
        var payload = targetVersion ? { targetVersion: targetVersion } : {};
        return conn.rpc.call(RPC_CHANNEL, "upgradeEngine", payload, void 0).then(function (res) {
          if (res && res.ok) {
            return res.value || { ok: true };
          }
          var msg = (res && res.error && (res.error.message || res.error)) || "Upgrade failed";
          throw new Error(String(msg));
        });
      }

      function WorkbenchPage() {
        var urlState = React.useState(null);
        var baseUrl = urlState[0];
        var setBaseUrl = urlState[1];

        var errState = React.useState("");
        var errMsg = errState[0];
        var setErrMsg = errState[1];

        var retryState = React.useState(0);
        var retryTick = retryState[0];
        var setRetryTick = retryState[1];

        var upState = React.useState(null);
        var updateInfo = upState[0];
        var setUpdateInfo = upState[1];

        var upBusyState = React.useState(false);
        var upBusy = upBusyState[0];
        var setUpBusy = upBusyState[1];

        var upMsgState = React.useState(null);
        var upMsg = upMsgState[0];
        var setUpMsg = upMsgState[1];

        var frameRevState = React.useState(0);
        var frameRev = frameRevState[0];
        var setFrameRev = frameRevState[1];

        var iframeRef = React.useRef(null);
        var lang = detectLang();
        var isZh = lang === "zh";

        var runUpgrade = React.useCallback(function (requestedTarget) {
          if (upBusy) return;
          var tv = typeof requestedTarget === "string" ? requestedTarget.trim() : "";
          setUpBusy(true);
          setUpMsg({
            kind: "info",
            text: isZh ? "正在升级 Anima Core 引擎，请稍候…" : "Upgrading Anima Core engine, please wait...",
          });
          triggerEngineUpgrade(tv || undefined)
            .then(function (res) {
              var newVer = (res && res.newVersion) || tv || (updateInfo && updateInfo.targetVersion) || "";
              var alreadyLatest = Boolean(res && res.alreadyUpToDate && !res.upgraded);
              if (res && res.workbenchUrl) {
                setBaseUrl(res.workbenchUrl);
              }
              if (!alreadyLatest) {
                setFrameRev(function (v) { return v + 1; });
              }
              setUpdateInfo(function (prev) {
                var next = Object.assign({}, prev || {}, {
                  currentVersion: newVer || (prev && prev.currentVersion),
                  needsRestart: Boolean(res && res.needsRestart),
                  upgradedTo: alreadyLatest ? null : (newVer || null),
                });
                if (!alreadyLatest) {
                  next.updateAvailable = false;
                }
                return next;
              });
              setUpMsg({
                kind: alreadyLatest ? "info" : "success",
                text: alreadyLatest
                  ? (isZh
                      ? "当前已是目标版本 v" + newVer + "，无需重复升级。"
                      : "Already at target version v" + newVer + ". No upgrade needed.")
                  : (isZh
                      ? "已升级至 v" + newVer + "！工作台已刷新，请重启 DSH 使 MCP 工具同步生效。"
                      : "Upgraded to v" + newVer + "! Workbench refreshed. Please restart DSH so MCP tools load the new version."),
              });
            })
            .catch(function (err) {
              setUpMsg({
                kind: "error",
                text: (err && err.message) || (isZh ? "升级失败" : "Upgrade failed"),
              });
            })
            .finally(function () {
              setUpBusy(false);
            });
        }, [upBusy, isZh, updateInfo]);

        React.useEffect(function () {
          var cancelled = false;
          setErrMsg("");
          fetchWorkbenchUrl()
            .then(function (url) {
              if (!cancelled) setBaseUrl(url);
            })
            .catch(function (err) {
              if (!cancelled) setErrMsg((err && err.message) || "Failed to connect to Anima Workbench");
            });
          fetchUpdateStatus().then(function (st) {
            if (!cancelled && st) setUpdateInfo(st);
          });
          return function () {
            cancelled = true;
          };
        }, [retryTick]);

        React.useEffect(function () {
          function onMessage(ev) {
            var frame = iframeRef.current;
            if (!frame || !frame.contentWindow || ev.source !== frame.contentWindow) return;
            if (ev && ev.data && ev.data.type === "anima-request-upgrade") {
              var tv = typeof ev.data.targetVersion === "string" ? ev.data.targetVersion.trim() : "";
              runUpgrade(tv || undefined);
            }
          }
          window.addEventListener("message", onMessage);
          return function () {
            window.removeEventListener("message", onMessage);
          };
        }, [runUpgrade]);

        React.useEffect(function () {
          if (!baseUrl) return;
          var targetOrigin = baseUrl;
          var rafId = 0;

          function syncTheme() {
            var frame = iframeRef.current;
            if (!frame || !frame.contentWindow) return;
            frame.contentWindow.postMessage({ type: "anima-theme", theme: detectTheme() }, targetOrigin);
          }

          var observer = new MutationObserver(function () {
            if (rafId) cancelAnimationFrame(rafId);
            rafId = requestAnimationFrame(syncTheme);
          });
          observer.observe(document.documentElement, {
            attributes: true,
            attributeFilter: ["class", "style", "data-theme", "data-color-mode"],
          });
          if (document.body) {
            observer.observe(document.body, {
              attributes: true,
              attributeFilter: ["class", "style", "data-theme"],
            });
          }

          return function () {
            observer.disconnect();
            if (rafId) cancelAnimationFrame(rafId);
          };
        }, [baseUrl]);

        if (errMsg) {
          return React.createElement(
            "div",
            {
              style: {
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                height: "100%",
                gap: "12px",
                padding: "24px",
                color: "var(--color-text-secondary, #888)",
                fontSize: "13px",
              },
            },
            React.createElement("div", null, "Anima Core 工作台暂未就绪：" + errMsg),
            React.createElement(
              "button",
              {
                type: "button",
                onClick: function () {
                  setRetryTick(function (v) { return v + 1; });
                },
                style: {
                  padding: "6px 14px",
                  borderRadius: "6px",
                  border: "1px solid var(--color-border, #444)",
                  background: "transparent",
                  color: "inherit",
                  cursor: "pointer",
                },
              },
              "重新连接"
            )
          );
        }

        if (!baseUrl) {
          return React.createElement(
            "div",
            {
              style: {
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                height: "100%",
                color: "var(--color-text-secondary, #888)",
                fontSize: "13px",
              },
            },
            "正在连接 Anima Core 工作台…"
          );
        }

        var src =
          baseUrl +
          "/?embed=dsh&transport=http&lang=" +
          lang +
          "&theme=" +
          detectTheme() +
          (frameRev ? "&rev=" + frameRev : "");

        var showBanner = Boolean(
          upMsg ||
            (updateInfo && (updateInfo.updateAvailable || updateInfo.needsRestart))
        );

        var bannerEl = null;
        if (showBanner) {
          var bannerText = "";
          var showBtn = false;
          var borderCol = "var(--color-border, #334155)";
          if (upMsg) {
            bannerText = upMsg.text;
            if (upMsg.kind === "error") {
              borderCol = "#ef4444";
              showBtn = Boolean(updateInfo && !updateInfo.isCustomPythonPath);
            } else if (upMsg.kind === "success") {
              borderCol = "#10b981";
            }
          } else if (updateInfo && updateInfo.needsRestart) {
            bannerText = isZh
              ? "引擎已升级至 v" + (updateInfo.upgradedTo || updateInfo.targetVersion) + "，请重启 DSH 使 MCP 工具同步生效。"
              : "Engine upgraded to v" + (updateInfo.upgradedTo || updateInfo.targetVersion) + ". Restart DSH to reload MCP tools.";
            borderCol = "#f59e0b";
          } else if (updateInfo && updateInfo.updateAvailable) {
            if (updateInfo.isCustomPythonPath) {
              bannerText = isZh
                ? "发现推荐引擎版本 v" + updateInfo.targetVersion + "（当前 v" + updateInfo.currentVersion + "）；当前使用自定义 pythonPath，插件不会自动改动该环境。"
                : "Recommended engine v" + updateInfo.targetVersion + " available (current v" + updateInfo.currentVersion + "). Custom pythonPath is not modified automatically.";
            } else {
              bannerText = isZh
                ? "发现新版本引擎 v" + updateInfo.targetVersion + "（当前 v" + updateInfo.currentVersion + "）"
                : "Engine update v" + updateInfo.targetVersion + " available (current v" + updateInfo.currentVersion + ")";
              showBtn = true;
            }
          }

          bannerEl = React.createElement(
            "div",
            {
              style: {
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "10px",
                flexWrap: "wrap",
                padding: "7px 12px",
                fontSize: "12px",
                borderBottom: "1px solid " + borderCol,
                background: "var(--color-bg-secondary, rgba(100,116,139,0.12))",
                color: "var(--color-text-primary, inherit)",
              },
            },
            React.createElement("span", { style: { flex: "1 1 200px", wordBreak: "break-word" } }, bannerText),
            showBtn
              ? React.createElement(
                  "button",
                  {
                    type: "button",
                    disabled: upBusy,
                    onClick: function () { runUpgrade(); },
                    style: {
                      padding: "4px 10px",
                      borderRadius: "6px",
                      border: "1px solid var(--color-border, #475569)",
                      background: "var(--color-primary, #4f46e5)",
                      color: "#fff",
                      fontSize: "12px",
                      cursor: upBusy ? "wait" : "pointer",
                      opacity: upBusy ? 0.65 : 1,
                    },
                  },
                  upBusy ? (isZh ? "升级中…" : "Upgrading...") : isZh ? "立即一键升级" : "Upgrade Now"
                )
              : null
          );
        }

        return React.createElement(
          "div",
          {
            style: {
              display: "flex",
              flexDirection: "column",
              flex: "1 1 auto",
              width: "100%",
              height: "100%",
              minHeight: 0,
            },
          },
          bannerEl,
          React.createElement("iframe", {
            key: "wb-" + frameRev,
            ref: iframeRef,
            src: src,
            title: "Anima Core Workbench",
            style: {
              display: "block",
              flex: "1 1 auto",
              width: "100%",
              height: "100%",
              minHeight: 0,
              border: "0",
              background: "transparent",
            },
          })
        );
      }

      function WorkbenchIcon(props) {
        var size = props && typeof props.size === "number" && props.size > 0 ? props.size : 16;
        return React.createElement(
          "svg",
          {
            width: size,
            height: size,
            viewBox: "0 0 24 24",
            fill: "none",
            stroke: "currentColor",
            strokeWidth: 1.8,
            strokeLinecap: "round",
            strokeLinejoin: "round",
            "aria-hidden": "true",
          },
          React.createElement("path", { d: "M12 3l7 4v10l-7 4-7-4V7l7-4z" }),
          React.createElement("path", { d: "M12 12l7-4M12 12v9M12 12L5 8" })
        );
      }

      function registerSlots(slotApi) {
        var d1 = slotApi.inject("main", function () {
          return slotApi.register({ name: "main", key: PANEL_KEY }, WorkbenchPage);
        });
        var d2 = slotApi.inject("sidebar.panellist", function () {
          return slotApi.register(
            { name: "sidebar.panellist", id: PANEL_KEY, order: 30, label: "Anima Core" },
            WorkbenchIcon
          );
        });
        return function () {
          if (typeof d2 === "function") d2();
          if (typeof d1 === "function") d1();
        };
      }

      ctx.effect(function () {
        if (ctx.slots && typeof ctx.slots.inject === "function") {
          return registerSlots(ctx.slots);
        }
        if (typeof ctx.inject === "function") {
          return ctx.inject(["layout"], function (pageCtx) {
            if (pageCtx.slots && typeof pageCtx.slots.inject === "function") {
              return registerSlots(pageCtx.slots);
            }
          });
        }
      }, "anima-workbench:slots");
    }

    exports.apply = apply;
    exports.inject = inject;
    return module.exports;
  },
});
