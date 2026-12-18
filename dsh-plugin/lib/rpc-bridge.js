/**
 * Connection RPC fallback route builder for DSH webServer.register().
 * Matches DSH Desktop's client-request / server-response JSON envelope.
 */

const ENDPOINT_SEGMENT_PATTERN = /^[A-Za-z0-9_$.-]+$/;

export function withErrorDetails(result) {
  if (!result || typeof result !== "object" || result.ok !== false) return result;
  const error = result.error ?? {};
  return {
    ok: false,
    error: {
      code: typeof error.code === "string" ? error.code : "bad-request",
      message: typeof error.message === "string" ? error.message : "unknown error",
      details: error.details && typeof error.details === "object" ? error.details : {},
    },
  };
}

export function connectionResponse(rpcId, result) {
  return JSON.stringify({
    type: "server-response",
    rpcId,
    result: withErrorDetails(result),
  });
}

export function parseClientRequest(channel, request) {
  if ((request.method ?? "GET").toUpperCase() !== "POST") {
    return { kind: "respond", status: 404, body: "not found", contentType: "text/plain" };
  }
  const pathname = (request.url ?? "/").split("?")[0] ?? "/";
  if (!pathname.startsWith(`${channel}/`)) {
    return { kind: "respond", status: 404, body: "not found", contentType: "text/plain" };
  }
  const endpoint = pathname.slice(channel.length + 1);
  if (
    endpoint
      .split("/")
      .some((seg) => seg === "" || seg === "." || seg === ".." || !ENDPOINT_SEGMENT_PATTERN.test(seg))
  ) {
    return { kind: "respond", status: 404, body: "not found", contentType: "text/plain" };
  }
  const mime = (request.contentType ?? "").split(";")[0]?.trim().toLowerCase();
  if (mime !== "application/json") {
    return {
      kind: "respond",
      status: 415,
      body: "content type must be application/json",
      contentType: "text/plain",
    };
  }
  let body;
  try {
    body = JSON.parse(request.rawBody);
  } catch {
    return { kind: "respond", status: 400, body: "body is not JSON", contentType: "text/plain" };
  }
  if (
    !body ||
    typeof body !== "object" ||
    body.type !== "client-request" ||
    typeof body.rpcId !== "string" ||
    typeof body.method !== "string"
  ) {
    const rpcId = typeof body?.rpcId === "string" ? String(body.rpcId) : "invalid-request";
    return {
      kind: "respond",
      status: 200,
      body: connectionResponse(rpcId, {
        ok: false,
        error: { code: "gateway/bad-request", message: "invalid client-request message" },
      }),
      contentType: "application/json",
    };
  }
  if (body.method !== endpoint) {
    return {
      kind: "respond",
      status: 200,
      body: connectionResponse(body.rpcId, {
        ok: false,
        error: {
          code: "gateway/bad-request",
          message: `endpoint mismatch: ${body.method} vs ${endpoint}`,
        },
      }),
      contentType: "application/json",
    };
  }
  return { kind: "dispatch", rpcId: body.rpcId, endpoint, payload: body.payload };
}

export function makeRpcRoute(channel, dispatch, guard) {
  return {
    kind: "prefix",
    path: channel,
    handler: async (req, res) => {
      const rejection = guard?.(req);
      if (rejection !== undefined) {
        res.writeHead(rejection);
        res.end(rejection === 401 ? "unauthorized" : "forbidden");
        return;
      }
      let rawBody = "";
      try {
        for await (const chunk of req) {
          rawBody += typeof chunk === "string" ? chunk : String(chunk);
        }
      } catch {}
      const parsed = parseClientRequest(channel, {
        method: req?.method,
        url: req?.url,
        contentType: req?.headers?.["content-type"] ?? null,
        rawBody,
      });
      if (parsed.kind === "respond") {
        res.writeHead(parsed.status, { "content-type": parsed.contentType });
        res.end(parsed.body);
        return;
      }
      let result;
      try {
        result = await dispatch(parsed.endpoint, parsed.payload);
      } catch (error) {
        result = {
          ok: false,
          error: { code: "internal", message: String(error?.message ?? error), details: {} },
        };
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(connectionResponse(parsed.rpcId, result));
    },
  };
}
