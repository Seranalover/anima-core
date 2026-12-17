/**
 * Pure message extraction and user-message filtering helpers for DSH Cordis events.
 */

const NON_VISIBLE_BLOCK_TYPES = new Set([
  "reasoning",
  "thinking",
  "analysis",
  "chain_of_thought",
]);

const TOOL_BLOCK_TYPES = new Set(["tool-call", "tool-result"]);

const NON_USER_SOURCE_KINDS = new Set([
  "runtime-context",
  "speak-up",
  "time-context",
  "skill-catalog",
  "compact-checkpoint",
]);

function collectText(blocks, out, depth = 0) {
  if (!Array.isArray(blocks) || depth > 3) return;
  for (const block of blocks) {
    if (!block || typeof block !== "object") continue;
    if (typeof block.text === "string") out.push(block.text);
    if (block.content !== undefined) collectText(block.content, out, depth + 1);
  }
}

export function messageText(message) {
  if (!message) return "";
  if (typeof message.content === "string") return message.content.trim();
  const parts = [];
  collectText(message.content, parts);
  return parts.join(" ").trim();
}

export function visibleText(message) {
  if (!message) return "";
  if (typeof message.content === "string") return message.content.trim();
  const content = message.content;
  if (!Array.isArray(content)) return "";
  const parts = [];
  for (const block of content) {
    if (!block || typeof block !== "object") continue;
    const type = typeof block.type === "string" ? block.type : "";
    if (NON_VISIBLE_BLOCK_TYPES.has(type) || TOOL_BLOCK_TYPES.has(type)) continue;
    if (typeof block.text === "string") parts.push(block.text);
  }
  return parts.join(" ").trim();
}

export function isUserAuthored(message) {
  if (!message || message.role !== "user") return false;
  const kind = message.source?.kind;
  if (kind && NON_USER_SOURCE_KINDS.has(kind)) return false;
  return kind === "user" || kind === undefined;
}

export function currentUserText(context, fallback = "") {
  const messages =
    typeof context?.agent?.session?.deriveMessages === "function"
      ? context.agent.session.deriveMessages()
      : [];
  for (let i = messages.length - 1; i >= 0; i--) {
    if (!isUserAuthored(messages[i])) continue;
    const text = messageText(messages[i]);
    if (text) return text;
  }
  return fallback;
}
