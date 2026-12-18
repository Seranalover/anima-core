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

        var iframeRef = React.useRef(null);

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
          return function () {
            cancelled = true;
          };
        }, [retryTick]);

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
          detectLang() +
          "&theme=" +
          detectTheme();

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
          React.createElement("iframe", {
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
