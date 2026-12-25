# Anima Core

[English](README.md) | 简体中文

**面向 AI Agent 的双作用域长效记忆、本地混合检索、无数字叙事心境与双态人设引擎。**

Anima Core 试图解决传统插件“工程记忆没灵魂、陪伴角色不能干正事”的割裂问题——把**严谨的工作学习支持**、**严格隔离的多角色记忆沙盒**、**自然语言心境连续性**和**双写日记本**收拢进同一个轻量、本地优先的内核里。

> **当前宿主支持进度**：
> - **Antigravity**：已完成并可日常使用（MCP Server + 生命周期 Hooks + 原生 MCP App 工作台 + 独立本地 HTTP Web UI）。
> - **OpenAI Codex（CLI / Desktop）**：已支持（公共插件包 `codex-plugin/` 含 MCP + Skill 面向插件市场分发；本地增强版通过 `anima-core install codex` 挂载 `SessionStart` / `UserPromptSubmit` / `Stop` / `SessionEnd` 四阶段 Hooks 与独立数据目录）。
> - **Anthropic Claude Code（CLI / Desktop Code）**：已支持（标准插件包 `claude-plugin/` 原生集成 MCP + 4 阶段 Hooks + Skill，支持官方 `/plugin install` 与本地幂等安装器 `anima-core install claude-code`）。
> - **DeepSeek Harness (`dsh`)**：已支持（原生 `dsh-plugin` Cordis 适配器 + 常驻 `anima-core bridge` NDJSON stdio 桥接 + `--data-dir` / `ANIMA_DATA_DIR` 多 Agent 物理隔离，见 [dsh-plugin/README.md](dsh-plugin/README.md)）。

---

## 核心特性

- **三场景、多会话与通道硬隔离 (`work` / `daily` / `rp`)**
  - **`work`（工作学习 + 通道硬过滤）**：支持“纯工程工具人（`persona=none`）”，也支持“**同一个角色进入工作态**”——收起括号动作、撒娇和闲聊起哄，同时无论 `SessionStart` 常驻核心还是混合召回都只放行 `channel='work_protocol'` 的工作协议，私密关系与日常规则彻底零泄露。
  - **`daily`（日常对话）**：检索当前角色私有 `persona`（权重 `1.15`）+ 客观个人背景 `shared_user`（权重 `0.90`）。
  - **`rp`（角色扮演）**：严格只读当前角色自己的 `persona` 记忆，新建角色卡天然零污染。
  - **多会话状态隔离与时间间隔感**：生命周期 Hooks 通过宿主 `conversationId` 在 `session_states` 表中独立绑定各窗口的场景与人设，全局 `runtime_state` 仅作新会话默认模板；`PreInvocation` 注入头自动携带本地时间，并在同人设久别重逢（默认 `>= 2.0h`，可由 `gap_hint_hours` 调节）时于首轮透出 `距上次=...`。
  - **防跨角色污染护栏**：禁止把带第一人称关系表述的记忆写入共享池。
- **可信度体系、防推断固化与演化追溯**
  - 严格区分 `stated`（用户明确陈述）、`agreement`（双方约定）、`inference`（Agent 推测）、`belief`（多经历归纳认知）与 `unknown`（历史未知来源保持诚实标注，不强行洗白）。
  - 禁止未核实推断直接进入 `tier='core'`，将置信度纳入检索排序，并在注入时显式加注 `[推测·待核实]`、`[早期记录·来源未知]` 等标签；写入期遇到高相似极性反转语句不静默去重，而是保留并标注 `[存在待解冲突]`，支持 `candidates` 聚类筛查与 `lineage` 演化链追溯。
- **人设快照回滚、可配置只读内核与安全底座**
  - **可配置只读内核 / 骨相（四层防漂移，开源机制中立）**：每个人设可按需配置 `core_invariants`（留空则完全不锁死），配合 `rp_keep_core`（`rp` 下注入 `〔戏中戏契约〕` 保持演戏与内核边界，设为 `false` 即纯沉浸）、`recency_anchor_enabled`（每轮末尾追加单行 `[内核锚点: ...]` 对抗长对话漂移）与 `write_guard_enabled`（对称拦截与已配置内核直接冲突的 `style_rules` 及 `persona` 记忆写入）。
  - 修改人设、删改风格规则、归档/删除或回滚前自动拍照留存完整内容快照（`persona_revisions`，含内核字段、`style_rules` 与 `core` 记忆正文），支持一键可逆回滚。
  - 删除人设默认走软归档，绝不级联删除关联记忆与日记；SQLite 内置 `RLock` + `busy_timeout` + Schema 迁移前原生热备护栏；本地 HTTP Web UI 启用 `Host`/`Origin` 校验、请求体大小限制与随机会话 `X-Anima-Token` 防护。
- **零外部 API 费用的本地混合检索**：改良中英文 BM25（过滤纯单字误碰撞）+ 本地量化 ONNX 句向量（默认 `Xenova/bge-small-zh-v1.5`，512 维；英文或多语用户可通过 `ANIMA_EMBEDDING_REPO=Xenova/bge-small-en-v1.5` 等切换）+ RRF 融合排序，配合双/单通道向量门槛（`0.36`/`0.42`）、相对主命中尾部截断（`0.50`）与 `episodic` 30 天衰减；无模型或离线时毫秒级自动降级纯 BM25。
- **无数字叙事心境 + 后台 10 维情感**：后台维护 Plutchik 8 维基础情绪与 `affection`/`guard` 供工作台可视化和后台时间消化；注入给模型时彻底剥离小数与仪表盘术语，只给纯自然语言心境便签（`【此刻心境】`），防止模型照表表演。
- **SQLite + Markdown 双写日记本与工作记录分工**：碎片化技术事实与协作约定存进 SQLite（`shared_work`，`work_protocol` 通道）按需混合召回；角色日记与 `work` 每日工作日志则双写为 `.anima-core/diaries/<owner_key>/YYYY-MM-DD.md`。角色日记在 `.md` 文件及 MCP 查询返回（`mood_summary`）中统一呈现**无数字自然语言心境描写**，避免将原始情感数值回传给模型。
- **双端零构建可视化工作台**：单文件 HTML（支持界面中英文一键切换）同时适配 **Antigravity 侧边栏 / 左栏全屏（MCP App）** 与 **独立本地 HTTP 控制台**，人设卡与情绪面板默认跟随当前活跃会话人设（`effective_persona`），内置记忆与日记的后端分页与按时间区间查找、排序、标签快筛、分组折叠、混合召回调试、人设编辑（支持 1:1 头像裁剪、多图人设参考画廊、本地路径存储与开局按需索引）与情感滑块。
- **开箱体验角色卡**：首次初始化空库时自动写入 `aria-mentor`（毒舌靠谱技术导师，带内核演示）、`momo-daily`（轻快日常搭子，带 `rp_keep_core=true` 演示）、`nox-chronicle`（冷静科幻档案官，`core_invariants=[]` 且 `rp_keep_core=false` 纯沉浸 `rp` 演示）3 张示例卡，装完立刻就能体验反差感。

---

## 快速开始

### 方式 A：作为 Antigravity 插件一键安装（推荐）

需本机已安装 [`uv`](https://docs.astral.sh/uv/)（`PATH` 中包含 `uvx`）与 Python 3.11+：

```bash
agy plugin install https://github.com/Seranalover/anima-core
```

> **首次预热提示**：第一次通过 `uvx` 从 PyPI 拉取 `anima-core-engine` 及依赖（`onnxruntime`、`numpy` 等）约需 20–30 秒。安装后建议在终端先执行一次预热命令，之后所有 Hook 与 MCP 服务都会秒开：
> ```bash
> uvx --from anima-core-engine anima-core --help
> ```

默认数据目录为 `~/.anima-core`（可通过环境变量 `ANIMA_DATA_DIR` 覆盖）。随时在终端拉起独立浏览器工作台：

```bash
uvx --from anima-core-engine anima-core ui
```

### 方式 B：通过 PyPI 独立安装（通用 MCP / Bridge / CLI）

适合接入其他 MCP 宿主（DSH、Codex、Claude Code 等）或独立使用 CLI / 本地工作台：

```bash
pip install anima-core-engine
# 或通过 uv 安装为独立 CLI 工具：
uv tool install anima-core-engine
```

安装后可直接运行 `anima-core mcp`、`anima-core ui`、`anima-core bridge` 或 `anima-core install codex`（可通过 `--data-dir <路径>` 为不同宿主隔离数据目录）。

### 方式 C：接入 OpenAI Codex（CLI / Desktop）

提供**公共插件包**与**本地 Hooks 增强**两种形态（共享同一套 `anima-core-engine` 核心，默认与 Antigravity 物理隔离数据目录）：

1. **本地完整增强版（MCP + 4 阶段自动生命周期 Hooks + `AGENTS.md`）**：
   ```bash
   # 通过 PyPI / uvx 一键幂等合并写入 ~/.codex/config.toml、hooks.json 与 AGENTS.md：
   uvx --from anima-core-engine anima-core install codex --data-dir ~/.anima-core-codex

   # 或在本地克隆源码后使用隔离 .venv 安装（支持 --uninstall 无损卸载）：
   .venv/Scripts/python scripts/install_codex.py --scope user --mode python --data-dir ~/.anima-core-codex
   ```
   > 首次进入 Codex 会话请运行 `/hooks` 审批信任 `anima-core` 钩子；快捷切模式推荐使用 `#animacore work|daily|rp`（避免 `/` 被 Codex CLI 内置斜杠命令拦截）；直接对 Codex 说「打开 Anima Core 工作台」即可自动在本地浏览器拉起可视化管理台（默认端口 `8767`），也可手动运行 `anima-core ui --data-dir ~/.anima-core-codex`。
2. **公共插件包（面向 Codex 插件市场 / 全表面可移植）**：
   - 可直接通过 Codex 官方插件命令从本仓库安装（[codex-plugin/](codex-plugin/) + [.agents/plugins/marketplace.json](.agents/plugins/marketplace.json)，**刻意不包含可执行本地 Hooks**，以兼容 CLI / Desktop / Cloud 全运行面）：
     ```bash
     codex plugin marketplace add Seranalover/anima-core --ref main
     codex plugin add anima-core@anima-core-marketplace
     ```

### 方式 D：接入 Anthropic Claude Code（CLI / Desktop Code）

提供**官方插件市场一键安装**与**本地隔离安装器**两种方式（端口默认 `8768`，与 Antigravity `8765` / DSH `8766` / Codex `8767` 互不冲突）：

1. **官方插件市场一键安装（推荐，自带 MCP + 4 阶段 Hooks + Skill）**：
   ```bash
   # 在 Claude Code 会话内直接运行（Claude Code 2.1.275+）：
   /plugin install anima-core --marketplace Seranalover/anima-core
   ```
2. **本地隔离安装器（适合自定义 `--data-dir` 或源码开发）**：
   ```bash
   # 通过 PyPI / uvx 幂等写入 ~/.claude/settings.json、MCP 与 CLAUDE.md：
   uvx --from anima-core-engine anima-core install claude-code --data-dir ~/.anima-core-claude

   # 或在克隆源码后用隔离 .venv 安装（Windows 自动转换 POSIX 路径以兼容 Git Bash Hooks，支持 --uninstall）：
   .venv/Scripts/python scripts/install_claude.py --scope user --mode python --data-dir ~/.anima-core-claude
   ```
   > 快捷切模式推荐使用 `#animacore work|daily|rp`；需要管理记忆或人设时，直接说「打开 Anima Core 工作台」或 `"Open the Anima Core Workbench"` 即可自动拉起本地浏览器工作台（注意：Claude Desktop 请切至顶部的 **Code** 标签页或使用终端 `claude` CLI）。

### 方式 E：本地源码安装（Python 3.11+）

```bash
git clone https://github.com/Seranalover/anima-core.git
cd anima-core
python scripts/setup.py
```

`setup.py` 会自动完成：
1. 创建隔离 `.venv`（Windows 下自动固定 `onnxruntime==1.20.1`）；
2. 下载并冒烟测试本地量化 ONNX 模型（若希望纯 BM25 零下载运行，可加 `--skip-model`）；
3. 为空数据库写入 3 张默认体验人设卡（可加 `--no-presets` 跳过）；
4. 部署 Antigravity 插件到 `~/.gemini/config/plugins/anima-core` 并跑通全量单元测试。

安装完成后新开一条 Antigravity 对话，即可在右侧面板 `+` 菜单或左侧栏找到 **Anima Core**；也可以单独启动本地浏览器管理台：

```bash
.venv/Scripts/python scripts/serve_ui.py --open   # Linux/macOS 用 .venv/bin/python
```

---

## 30 秒静默使用指南（减少授权弹窗）

1. **高内聚 6 工具设计**：日常只读与非破坏性写入全部收拢进 **`anima_query`**（支持 `detail="index"` 轻量索引与 `mode="detail"` 按 ID 渐进式展开）和 **`anima_save`**。首次触发时对这两个工具各点一次 **Always Allow**（或在 *Settings → Permission Grants* 放行），日常几乎零打断；同时高危的 **`anima_forget`** 和 **`anima_upsert_persona`** 继续保留人工确认。
2. **五档自适应提取与 `Stop` 钩子异步蒸馏**：支持 `auto` / `host` / `local` / `api` / `off` 五档模式（可在 Workbench「总览与模式」使用预设一键填入 DeepSeek、Gemini API、OpenAI、百炼 Qwen、Kimi、SiliconFlow、OpenRouter、Ollama 或 LM Studio）。默认 `auto` 经过免费 L0 门控（含带上下文的短确认放行）后，在后台非阻塞调用本地或云端 OpenAI-compatible API 执行 `ADD`/`UPDATE`/`NOOP` 蒸馏（带原文 `quote` 核验、严格归属与 `agreement` 降级拦截、`ttl_days` 与 `core` 只读去重），无外部服务时自动降级回收敛型 L0 规则捕获；`host` 模式则直接由对话主模型蒸馏。
3. **Sleep Cycle 梦境整理与双通道待拍板**：通过积压（`>=18h` 且 `>=6` 条新碎片）或跨夜（`>=8h` 闲置且 `>=2` 条新碎片）门控触发低频批量整理（带 `12h` 全局冷却与 `600s` 并发互斥锁，仅由云端 API 或 `host` 主模型执行），自动归纳带证据链的 `belief`、写入带短期 TTL 的“近期念头”（新会话开场按隔离域注入）与复盘日记，所有高敏变更统一进入待拍板队列并在聊天（`anima_save(kind="dream_decision")`）或工作台审批后生效。
4. **免弹窗快捷切模式**：直接输入 `/animacore work`、`/animacore work none`、`/animacore daily <人设id>` 或 `/animacore rp <人设id>`（在 Codex 中推荐用 `#animacore ...`），仅切换当前会话状态。
5. **非阻塞版本检查与一键升级**：打开工作台时，后台每 24 小时最多向 PyPI 查询一次 `anima-core-engine` 最新版本（结果缓存在系统用户缓存目录，不写入 `dataDir`，失败也会缓存防重复重试），在「总览与模式 → 本地数据与维护」提供**一键升级**按钮；可在工作台取消勾选或设置 `ANIMA_UPDATE_CHECK=0` 彻底关闭检查。

---

## 已知限制与后续路线图

- **Antigravity MCP 会话上下文边界**：三个生命周期 Hooks 可稳定读取宿主 `conversationId`，但 Antigravity 的 Stdio `tools/call` 协议不自动携带 `conversationId`。单窗口常态下自动路由无感可用；当存在 `>=2` 个并发活跃会话且未传 `conversation_id` 时，读写操作会拦截提示 `CONCURRENT_SESSIONS_AMBIGUOUS` 以防串台（传入不存在 ID 时以 `UNKNOWN_CONVERSATION_ID` 拒绝）。
- **零外部 LLM 的 L2 定位**：`find_consolidation_candidates` 仅做本地 `episodic` 聚类与极性冲突筛查，不凭空编造归纳结论；最终合并成 `belief` 或 `supersede` 覆旧由主对话模型或你在工作台拍板写入。
- **Roadmap**：
  - [x] 多会话隔离（`session_states`）、`work_protocol` 通道硬过滤与原生热备保护
  - [x] 记忆可信度标签、人设版本快照回滚与认知演化链追溯
  - [x] 5 档自适应异步蒸馏（Ollama/LM Studio/API/`host`/L0 降级）与 `anima_query` 渐进式披露
  - [x] 跨夜/积压低频 Sleep Cycle 梦境整理、近期念头注入与双通道待拍板审批
  - [x] DeepSeek Harness (`dsh`) 原生 Cordis 插件适配器（见 [dsh-plugin/README.md](dsh-plugin/README.md)）与 `--data-dir` 多 Agent 物理隔离
  - [x] OpenAI Codex（CLI / Desktop）宿主适配：统一生命周期编排、SQLite `hook_turns` / `distill_jobs` 持久化队列、公共插件包 `codex-plugin/` 与幂等安装器 `anima-core install codex`
  - [x] Anthropic Claude Code（CLI / Desktop Code）宿主适配：原生带 4 阶段 Hooks 的 `claude-plugin/`、`.claude-plugin/marketplace.json`、`anima-core install claude-code` 与按需浏览器工作台

---

## 文档与迁移

- 完整架构、表结构、公式与接口说明见 [docs/SYSTEM.md](docs/SYSTEM.md)
- 从现有 DeepSeek Harness (`lume` / `dsh-fish-memory` / `dsh-feiyu-mood`) 只读迁移测试数据：
  ```bash
  .venv/Scripts/python scripts/import_dsh_readonly.py
  ```

## License

[MIT](LICENSE)
