# Anima Core 系统架构与技术文档

> 版本：`0.6.0` (V2 Core: Schema v9 + `hook_turns` / `distill_jobs`)  
> 项目目录：`<WORKSPACE_ROOT>/anima-core`  
> 运行数据目录：`<WORKSPACE_ROOT>/.anima-core`（可通过 `--data-dir` 或 `ANIMA_DATA_DIR` 覆盖，支持多 Agent / 多宿主物理隔离）

---

## 1. 系统定位与设计原则

**Anima Core** 是一套平台无关的 AI 记忆、混合检索、多维情感与场景隔离人设引擎。现已支持通过 **MCP Server + 统一生命周期 Hooks + Rules** 接入 **Antigravity**、**OpenAI Codex（CLI / Desktop）** 与 **Anthropic Claude Code（CLI / Desktop Code）**，并通过原生 Cordis 插件 **`dsh-plugin` + 常驻 `anima-core bridge`** 接入 **DeepSeek Harness (`dsh`)**。

核心设计原则：
1. **内核与宿主解耦**：业务逻辑全部收口在 `anima_core/`，不耦合 Antigravity 或 DSH 的具体运行时 API；`hooks/` 与 `mcp_server.py` 只是薄适配层。
2. **多会话与工作/陪伴硬隔离**：通过 `session_states` 按 `conversationId` 独立维护会话场景与人设；通过 `channel` 字段在 `work` 模式下硬过滤只放行 `work_protocol`，防止私人关系与情绪规则泄漏进工作态。
3. **可信度与不可无痕抹除**：区分明确陈述、约定、未核实推断、有据长期认知与来源未知历史记录（`unknown`）；禁止推断直接入 `core`；修改人设前自动拍全量快照（`persona_revisions`），删除人设默认走软归档，保留记忆与日记证据链。
4. **本地离线、并发安全与热备护栏**：SQLite WAL 配合进程内 `RLock`、`busy_timeout=15000`、原生 `backup()` 迁库前热备（备份失败直接中止迁移），以及 BM25 + 本地 ONNX 混合检索。

---

## 2. 整体架构与运行流

```mermaid
flowchart TB
    subgraph AGY["Antigravity 宿主层"]
        SS["SessionStart Hook"]
        PI["PreInvocation Hook (invocationNum == 0)"]
        ST["Stop Hook"]
        MCP["Stdio MCP Client"]
    end

    subgraph ADAPT["适配层"]
        HSS["hooks/session_start.py"]
        HPI["hooks/pre_invocation.py"]
        HST["hooks/stop.py"]
        MCPS["anima_core/mcp_server.py"]
    end

    subgraph CORE["Anima Core 引擎 (engine.py)"]
        PM["PersonaManager\n(场景/人设/风格/语料)"]
        AE["AffectEngine\n(10维情感状态机)"]
        HR["Hybrid Recall\n(BM25 + ONNX + RRF)"]
        IMP["DSH Read-Only Importer"]
    end

    subgraph DATA["本地持久化 (<WORKSPACE_ROOT>/.anima-core)"]
        DB[("SQLite WAL\nanima.db")]
        ONNX["Xenova/bge-small-zh-v1.5\n(model_quantized.onnx)"]
    end

    SS --> HSS --> PM
    PI --> HPI --> HR & AE & PM
    ST --> HST --> AE
    MCP --> MCPS --> CORE

    PM & AE & HR & IMP --> DB
    HR --> ONNX
```

### 单轮对话生命周期

```mermaid
sequenceDiagram
    participant U as 用户
    participant Hook as PreInvocation / Stop
    participant Core as AnimaEngine
    participant LLM as 模型 (Agent)
    participant MCP as Anima MCP Server

    Note over Hook,Core: 会话开始时 SessionStart 注入契约与 core 档案
    U->>Hook: 发送消息 (invocationNum = 0)
    Hook->>Core: build_turn_context(userInput, turnIndex)
    Core->>Core: 场景路由 + BM25/ONNX RRF 检索 + 情绪半衰期计算
    Core-->>Hook: 精简快照 (Top-5 记忆 + 心理底色 + 风格约定)
    Hook-->>LLM: injectSteps (systemMessage)
    LLM->>MCP: (按需) anima_save / anima_query / anima_switch_mode
    MCP-->>LLM: 执行结果 JSON
    LLM-->>U: 输出回复
    Note over Hook,Core: 轮次正常结束 (NO_TOOL_CALL)
    Hook->>Core: Stop Hook 调用 process_turn_end(userInput)
    Core->>Core: 快速正则感知明显情绪触发并落盘
```

---

## 3. 目录结构与模块职责

```text
<WORKSPACE_ROOT>/anima-core/
├── anima_core/
│   ├── __init__.py       # 对外导出 AnimaEngine, AnimaConfig
│   ├── config.py         # 路径解析、环境变量与 config.json 加载
│   ├── storage.py        # SQLite WAL 持久化层（RLock/事务/热备恢复/核心表 + hook_turns/distill_jobs）
│   ├── tokenizer.py      # 中英文混合分词、Jaccard 去重、标准 BM25 打分
│   ├── embeddings.py     # 本地 ONNX 句向量推理 (Xenova/bge-small-zh-v1.5)
│   ├── retrieval.py      # BM25 + 向量 RRF 融合、鲜活度与可信度加权
│   ├── affect.py         # Plutchik 8 维情绪 + 好感/架子状态机
│   ├── persona.py        # 会话/场景隔离、channel 风格过滤、语料衰减采样
│   ├── diary.py          # 日记管理、无数字心境描写与 SQLite/Markdown 双写同步
│   ├── importer.py       # DSH 只读迁移器 (Lume / 鱼的记忆 / 飞鱼情绪)
│   ├── distiller.py      # L0 门控、5 档自适应异步蒸馏、原文 quote 核验与 SQLite 持久化队列 worker
│   ├── dreamer.py        # 条件门控低频 Sleep Cycle 梦境整理与待拍板提案生成
│   ├── bridge.py         # DSH 等外部宿主用的常驻 NDJSON stdio 桥接服务
│   ├── codex_installer.py# OpenAI Codex CLI 幂等安装/卸载器（config.toml / hooks.json / AGENTS.md）
│   ├── claude_installer.py# Anthropic Claude Code 幂等安装/卸载器（settings.json / MCP / CLAUDE.md）
│   ├── hooks/            # 统一生命周期编排器 (lifecycle.py) 与 Antigravity/Codex/Claude Code 协议适配入口
│   ├── cli.py            # 统一 CLI 入口 (mcp / hook / install / ui / bridge，支持 --data-dir)
│   ├── engine.py         # 统一门面 AnimaEngine（可信度校验、L0/LLM 捕获、L2 聚类与演化链）
│   ├── workbench.py      # 前端工作台共享动作分发器
│   ├── web_ui.py         # 独立本地 HTTP Web 服务（Host/Origin/Token/限长保护）
│   ├── ui/workbench.html # 双端复用零构建管理前端 (MCP App + HTTP)
│   └── mcp_server.py     # 零外部依赖 JSON-RPC 2.0 Stdio MCP Server (含 ui:// 资源与按需浏览器工作台)
├── codex-plugin/         # OpenAI Codex 公共可移植插件包 (.codex-plugin/plugin.json + .mcp.json + skills/)
├── .agents/plugins/      # Codex 本地/仓库级市场索引 (marketplace.json)
├── claude-plugin/        # Anthropic Claude Code 完整插件包 (.claude-plugin/plugin.json + hooks/ + .mcp.json + skills/)
├── .claude-plugin/       # Claude Code 仓库级市场索引 (marketplace.json)
├── dsh-plugin/           # DeepSeek Harness (DSH) 原生 Cordis 适配器包
│   ├── lib/              # index.js, bridge-client.js, text.js
│   ├── test/             # plugin.test.mjs 实进程联调测试
│   ├── cordis.patch.yml
│   ├── package.json
│   └── README.md
├── hooks/
│   ├── session_start.py  # SessionStart 钩子：注入激活人设契约与 core 档案
│   ├── pre_invocation.py # PreInvocation 钩子：首步防抖注入记忆与情绪快照
│   └── stop.py           # Stop 钩子：轮次结束非阻塞快速情绪感知
├── plugin/               # Antigravity 插件模板源文件
│   ├── plugin.json
│   └── rules/AGENTS.md   # 约束模型何时切换场景、主动记忆与微调情绪
├── scripts/
│   ├── download_model.py     # 下载并冒烟测试 ONNX 量化模型
│   ├── import_dsh_readonly.py# 执行只读复制导入 ~/.dsh 测试数据
│   └── install_agy_plugin.py # 生成并安装插件到 ~/.gemini/config/plugins/anima-core
├── docs/
│   └── SYSTEM.md         # 本文档
├── tests/
│   ├── test_anima_core.py# 单元测试与端到端集成测试
│   └── test_dsh_bridge.py# DSH 桥接、分层契约、去重与隔离测试
├── .venv/                # 独立 Python 虚拟环境 (含 onnxruntime==1.20.1)
└── pyproject.toml
```

运行时数据目录 `<WORKSPACE_ROOT>/.anima-core/` 结构：

```text
<WORKSPACE_ROOT>/.anima-core/
├── anima.db                          # SQLite 主数据库 (WAL + user_version=5)
├── backups/                          # 一致性热备（含 pre_v2/v3/v4 迁库前备份与 diaries 快照）
├── diaries/                          # 按 owner_key 隔离的每日 Markdown 日记文件
├── config.json                       # 可选配置文件
└── models/
    └── Xenova--bge-small-zh-v1.5/    # 本地缓存的 ONNX 量化模型与分词器
        ├── tokenizer.json
        └── onnx/model_quantized.onnx
```

---

## 4. 核心子系统详解

### 4.1 多作用域、通道隔离、可信度与分层存储（`storage.py`）

数据库开启 `PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA busy_timeout=15000` 与 `PRAGMA foreign_keys=ON`（Schema v9，升级前自动执行 `sqlite3.Connection.backup()` 一致性热备并做 `integrity_check`，**备份失败则立即中止迁移**），包含 **9 张表**：

| 表名 | 作用 | 关键字段 |
| :--- | :--- | :--- |
| `memories` | 记忆条目、可信度与向量 | `id`, `scope`, `persona_id`, `tier`, `channel`, `text`, `tags_json`, `importance`, `confidence`, `epistemic_type`, `evidence_json`, `expires_at`, `archived`, `superseded_by`, `embedding` |
| `personas` | 角色卡、只读内核、视觉路径与情绪基线 | `persona_id`, `display_name`, `description`, `prompt_text`, `corpus_json`, `affect_baseline_json`, `core_invariants_json`, `rp_keep_core`, `recency_anchor_enabled`, `write_guard_enabled`, `avatar_path`, `reference_image_path`, `reference_images_json`, `archived` |
| `persona_revisions` | 人设全量版本快照 | `rev_id`, `persona_id`, `version`, `snapshot_json`（含人设/风格规则/`core`记忆正文）, `change_reason`, `source`, `created_at` |
| `style_rules` | 习得风格约定 | `id`, `persona_id`, `rule`, `channel`, `created_at` |
| `corpus_pins` | 用户认可的高质量回复样本 | `id`, `persona_id`, `user_text`, `assistant_text`, `created_at` |
| `affect_states` | 当前多维情绪快照 | `persona_id`, `dims_json`, `affection`, `guard`, `last_reason`, `updated_at` |
| `runtime_state` | 新会话默认模板 KV | `key`（`active_scenario`, `active_persona`, `previous_persona`）, `value_json` |
| `session_states` | 会话级场景与人设隔离表 | `conversation_id`, `scenario`, `active_persona`, `previous_persona`, `turn_count`, `last_seen_at`, `recent_turns_json` |
| `diaries` | 角色日记与工作日志 | `id`, `owner_key`, `scenario`, `entry_date`, `title`, `content`, `mood_snapshot_json`, `tags_json` |

**作用域（`scope`）划分**：
- `shared_user`：用户个人情况、习惯、长期背景（跨人设共享）。
- `shared_work`：项目架构、代码踩坑、学习笔记（`work` 模式高优检索）。
- `persona`：仅属于某个 `persona_id` 的双方关系、专属称呼与剧情约定（严格隔离）。

**通道（`channel`）与 `work` 模式硬隔离**：
- `work_protocol`：工作规范、技术事实与工作态沟通约定（新建 `shared_work` 默认归入此通道；`persona` 仅在显式指定时归入）。
- `private_relation`：私密关系、情感约定与角色扮演记忆（新建及存量迁移的 `persona` 记忆保守归入此通道，不自动提权）。
- `default`：通用客观背景与存量未分类风格规则。
- **硬隔离规则**：处于 `work` 模式时，无论是 `SessionStart` 的 `core` 注入还是 `hybrid_recall` 检索，均硬过滤只放行 `channel = 'work_protocol'`；`style_rules` 在 `work` 模式下同样只放行 `work_protocol`。

**可信度模型（`epistemic_type` & `evidence_json`）**：
- `stated`：用户明确亲口陈述；`agreement`：双方明确约定；`belief`：由多条经历归纳的长期认知（附 `derived_from` 原始记忆 ID）；`inference`：Agent 推测；`unknown`：存量迁移或来源不明记录（不伪装为 `stated`）。
- **写入防污染护栏**：`epistemic_type='inference'` **禁止直接写入 `tier='core'`**；Agent 未声明来源写非核心记忆默认标为 `inference`（`confidence=0.60`）；`stop_hook` 最高封顶 `0.75`。
- **极性反转冲突检测与认知演化链**：写入时若命中高相关且存在极性/否定反转词（如 `不再`/`戒掉`/`改用`），**拒绝静默判重吞并**，而是并存写入并自动附带 `conflict_candidate` 证据；支持 `find_consolidation_candidates()` 挖掘 `>= 3` 条同主题 `episodic` 簇与冲突对、`promote_to_belief()` 生成带来源链的长期认知、以及 `get_memory_lineage()` 追溯 `superseded_by` 与 `derived_from` 完整历史。

**生命周期分层（`tier`）与人格快照保护**：
- `core`：核心身份与底线约定，在 `SessionStart` 恒定加载，不因时间衰减。
- `long_term`：长期事实，更新时用 `supersede_id` 将旧条置为 `archived = 1` 并记录 `superseded_by`。
- `episodic`：情景事件（含 `Stop` 钩子自动捕获的片段），默认保留在库中参与检索，按 45 天半衰期温和衰减。
- `temporary`：带 `ttl_days` 过期时间的临时信息，到期后过滤。
- **人设快照与删人设保护**：覆写人设、删改 `style_rules`、归档/删除或回滚人设前自动写入 `persona_revisions`；`rollback_persona()` 回滚时保留当前态 `pre_rollback` 快照，还原人设、风格与当时 `core` 内容（并将快照后新增的 `core` 降级为 `long_term` 而非删掉）。`delete_persona` 默认走软归档（保留记忆与日记），硬删除必须 `confirm_persona_id` 二次确认且不级联误删记忆与日记。

### 4.2 混合检索引擎（`tokenizer.py` / `embeddings.py` / `retrieval.py`）

针对不同场景按以下作用域与通道过滤活跃记忆候选池（核心记忆 `core` 独立加载，普通检索池全量参与）：
- `work` + `none`：`scopes=["shared_work", "shared_user"]` 且 **硬过滤 `channel == "work_protocol"`**（屏蔽 `persona` 及一切非工作通道记忆）
- `work` + 激活人设：`scopes=["shared_work", "shared_user", "persona"]` 且 **硬过滤 `channel == "work_protocol"`**（`shared_work` 权重 `1.25`，仅放行显式工作协议，私密关系与日常记忆零泄漏）
- `daily`：`scopes=["persona", "shared_user"]`（`persona` 权重 `1.15`、`shared_user` 权重 `0.90`，优先贴合当前对话对象，仅附加客观三次元背景，屏蔽 `shared_work` 与其他角色记忆）
- `rp`：`scopes=["persona"]`（纯角色扮演严格只读当前角色的私有记忆，实现跨角色零污染）

检索双通道与融合流程：
1. **分词与 BM25 通道（`tokenizer.py`）**：
   - 保留完整英文单词/数字/下划线标识符（如 `unity`、`python`、`rrf`），对中文连续串切分 CJK 二元组（权重 `1.0`）并补充单字（权重 `0.35`），过滤极高频停用词。
   - 计算标准 BM25（$k_1 = 1.5, b = 0.75$），自动适配长短记忆差异；当查询含强词元（bigram/英文词/独立单字）时，拦截“零强词元命中且仅靠少数补充单字碰撞”的无关噪声文档。
2. **本地 ONNX 向量通道（`embeddings.py`）**：
   - 使用 `Xenova/bge-small-zh-v1.5` 的量化版 `model_quantized.onnx`（CPU `CPUExecutionProvider`，线程数 `intra_op=2, inter_op=1`）。
   - 查询侧自动拼接 BGE 标准中文检索指令前缀 `"为这个句子生成表示以用于检索相关文章："`，取输出向量做 L2 归一化，输出 **512 维 `float32`** 向量；与 BM25 双通道同时命中时余弦相似度门槛为 `0.36`，仅靠向量单边召回时提高至 `0.42`（`vector_solo_threshold`）。
3. **RRF 融合、鲜活度与可信度加权（`retrieval.py`）**：
   - 倒数排名融合（$k = 40$）：
     $$\text{RRF} = \frac{1_{\text{bm25}}}{40 + r_{\text{bm25}}} + \frac{1.15 \cdot 1_{\text{vec}}}{40 + r_{\text{vec}}}$$
   - 乘以鲜活度因子与可信度因子（`episodic` 半衰期 `30` 天，`long_term` `180` 天）：
     $$\text{freshness} = 0.78 + 0.22 \cdot \text{importance} + 0.28 \cdot \text{decay}$$
     $$\text{credibility} = (0.65 + 0.35 \cdot \text{confidence}) \cdot w_{\text{epistemic}}$$
     其中 `stated` / `agreement` 权重 `1.0`、`belief` `0.98`、`unknown` `0.90`、`inference` `0.78`；排序后执行相对第一名得分的尾部截断（默认 `min_score_ratio = 0.50`），最终默认取 Top-5 注入本轮上下文，并为推断/未知/冲突记忆附加显式语义前缀。

### 4.3 多维情感状态机（`affect.py`）

每个角色维护 10 个 `[0.0, 1.0]` 连续值维度：
- **8 维基础情绪**（附带独立半衰期）：
  - `joy`（8h）、`trust`（36h）、`anticipation`（16h）、`surprise`（2h）、`sadness`（18h）、`fear`（4h）、`anger`（6h）、`disgust`（10h）。
- **2 维关系底色**：
  - `affection`（好感/亲密，336h 慢回落）、`guard`（防备/架子，72h 回落）。

核心运算机制：
1. **向基线指数回落**：每次读取都基于当前时间差 $\Delta t$（小时）计算向人设性格基线 $b$ 的自然回归：
   $$v(t) = b + (v_0 - b) \cdot 0.5^{\Delta t / h}$$
   从而使性格鲜明的角色（如高架子傲娇设定预设 `guard=0.68, affection=0.52`）在长时间不聊天后回到自身固有底色，而非退化成千篇一律的中性数值。
2. **跨维度对冲抑制**：正向提升某情绪会按 `CROSS_INHIBITION` 矩阵抑制冲突维度（如 `joy` 上升会抑制 `sadness`/`anger`/`disgust`；`trust` 上升会抑制 `fear`/`disgust`）。
3. **双通道更新**：
   - `Stop` Hook（默认主力）：调用 `quick_sense_turn` 对明显夸奖、挑衅/打趣、关心/告别、冒犯做毫秒级规则微调，避免每轮弹窗授权；
   - MCP `anima_save(kind="affect")`（低频补充）：仅在发生重大关系转折或复杂隐含情绪时由模型按需微调并写明 `reason`。
4. **无数字心境便签转译**：`format_mood_prose()` 与 `format_prompt_line()` 彻底不向模型暴露数值或半衰期术语，只拼装纯自然语言心境与近期触发原因（若触发事件已随时间消化回落，则自动不再挂在嘴边），并附加“不要念出便签、别刻意表演”约束；数值仅保留给工作台可视化查看。

### 4.4 场景与人设管理（`persona.py`）

- **`work` 模式双态**：
  - `persona == "none"`：注入纯粹客观的 `WORK_DISCIPLINE`，不注入任何风格与情感。
  - `persona != "none"`（同人在上班）：注入人设卡与 `WORK_ON_DUTY_DISCIPLINE`，收起括号动作、撒娇和日常闲聊情绪，同时保留该角色判断底色、工作风格约定与双方沟通约定。
- **`daily` / `rp` 模式**：
  - `SessionStart` 注入人设卡完整契约与说话人纪律；
  - `PreInvocation` 动态按相关性选出风格规则（新规则写入时若与旧规则 `jaccard >= 0.55` 或存在包含关系，则原地替换旧规则避免堆叠）；
  - 少样本对话语料（`corpus_pins` 优先，其次确定性采样 `persona.corpus`）按对话轮次 `turn_index` 从 3 条线性衰减至 1 条，并在前 4 轮内提供参考，防止长对话上下文膨胀。
- **可配置只读内核（骨相）四层稳态机制（机制中立，默认留空即关闭）**：
  1. **契约首部置顶（`core_invariants`）**：非空时通过 `format_invariants_block()` 置顶注入 `build_contract_prompt()`（覆盖 `work`/`daily` 以及开启 `rp_keep_core` 的 `rp`）；
  2. **`rp` 戏中戏契约（`rp_keep_core`，默认 `true`）**：在 `rp` 模式下注入 `〔戏中戏契约〕` 元框架，将“扮演角色表现”与“保留底层原则”分层；设为 `false` 时，在 `rp` 模式下跳过内核块、元框架与轮尾锚点，保留纯沉浸角色扮演；
  3. **轮尾近因锚点（`recency_anchor_enabled`，默认 `true`）**：当内核激活时，通过 `build_recency_anchor()` 在 `build_turn_context()` 末尾追加单行紧凑锚点 `[内核锚点: ...]`（最多 4 条，每条截断至 16 字）；
  4. **写入期对称冲突护栏（`write_guard_enabled`，默认 `true`）**：`add_style_rule()` 与 `AnimaEngine.remember(scope="persona", ...)`（覆盖 `Stop` 钩子自动捕获）在写入前调用 `detect_invariant_conflict()` 对称校验是否直接反转或否定已配置内核（不预设具体价值观词表，留空 `core_invariants` 即不拦截）。

### 4.5 日记本、工作记录分工与双端工作台（`diary.py` / `workbench.py`）

- **工作笔记 vs. 工作日志分工**：
  - 碎片技术事实、踩坑经验与项目规范写入 `scope="shared_work"`（默认 `channel="work_protocol"`，**纯 SQLite + 向量存储**，不额外生成 `.md` 文件，供 `work` 模式混合检索）；
  - 阶段性工作总结与每日工作日志在 `work` 模式下通过 `anima_save(kind="diary")` 写入 `owner_key="work"`（`daily` 模式也可显式传入 `owner_key="work"` 读写，落库 `scenario` 固定为 `"work"` 以保持 `work` 连续性衔接），**SQLite 与 `.anima-core/diaries/work/YYYY-MM-DD.md` 双写**（不附带情绪快照）。
- **日记触发与心境快照文本化**：
  - 生命周期钩子不自动生成日记，由 Agent 按 [AGENTS.md](../plugin/rules/AGENTS.md) 在阶段里程碑、关键约定、明显情绪起伏或话题收尾道别时主动写入（或在工作台手动创建）；
  - 写人设日记时 `build_mood_snapshot()` 结合该角色 `affect_baseline` 同步生成中英文自然语言心境描写（`mood_text` / `mood_text_en`），底层 JSON 仍保留结构化数值供回溯，但 `.md` 渲染、工作台卡片主视图与 MCP `anima_write_diary` / `anima_read_diary` 返回（`mood_summary`）**均输出无数字纯文本**（同时兼容历史存量数值快照），防止模型读回日记时看到裸数值；
  - 读取与写入按当前会话 `owner_key` 隔离（`work` 仅访问 `work`，`rp` 仅访问当前人设，`daily` 默认绑定当前人设且额外放行显式 `owner_key="work"` 读写；跨角色读写与跨 `owner_key` 删除一律拦截）。
- **双端工作台（`workbench.py` / `ui/workbench.html`）**：
  - 支持中英文一键切换与自动换行排版；总览模式卡片内提供可折叠的「常用命令速查」（`#ov-cmd-guide`），覆盖 `/animacore` 切模式命令、自然语言唤起工作台与 CLI 子命令并支持一键复制；「本地数据与维护」卡片内置 24h 用户缓存的非阻塞 PyPI 版本检查（`updater.py`，支持 `update_check_enabled` / `ANIMA_UPDATE_CHECK=0` 关闭）与按安装形态适配的一键升级（含安装后校验与回滚护栏）。`build_dashboard()` 在未显式传入 `conversation_id` 时自动取最近活跃会话人设作为 `status.effective_persona`，前端人设卡与情绪面板在未手动切换时默认跟随当前活跃人设。
  - 记忆列表与日记列表均支持后端真分页（默认每页 20 条记忆 / 10 篇日记，可切页与调整每页条数）及按日期范围筛选（日记按 `entry_date`，记忆按排序基准跟随 `created_at` 或 `updated_at`）。
  - 人设面板支持头像 1:1 裁剪、多张人设参考图管理（单张上限 `20 MiB`，默认可选 `<= 2048px` WebP 优化，基于魔数仅放行 `PNG`/`JPEG`/`WebP`/`GIF`）与本地资产路径存储（`<data_dir>/assets/personas/<persona_id>/`）；`SessionStart` 开局仅注入一行轻量视觉参考路径索引（按需读取，不消耗日常多模态 Token）。

---

## 5. MCP 工具与 Hooks 接口

### 5.1 MCP 工具（`anima_core/mcp_server.py`）

为减少新用户授权弹窗，对外模型可见工具精简为 6 个高内聚入口（外部 `tools/call` 已禁止直接调用旧版内部工具名）：

| 工具名 | 用途 | 关键参数 |
| :--- | :--- | :--- |
| `anima_query` | 统一只读查询（记忆召回/按ID展开/梦境上下文/翻日记/状态/人设/候选簇/演化链） | `mode` (`recall`/`detail`/`dream_context`/`diary`/`status`/`personas`/`candidates`/`lineage`), `query`, `detail` (`full`/`index`), `memory_ids`, `memory_id`, `scope`, `channel`, `conversation_id`, `date_from`, `date_to`, `limit` |
| `anima_save` | 统一非破坏性写入（记忆/日记/跨窗口交接单/风格规则/情绪微调/梦境整理/待审拍板） | `kind` (`memory`/`diary`/`handoff`/`style`/`affect`/`dream`/`dream_decision`), `text`, `scope`, `channel`, `epistemic_type`, `confidence`, `evidence`, `derived_from`, `conversation_id`, `tier`, `supersede_id`, `ttl_hours`, `next_steps`, `deltas`, `dream_plan`, `proposal_id`, `decision`, `reason` |
| `anima_switch_mode` | 切换场景与激活人设 | `scenario` (`work`/`daily`/`rp`), `persona_id`, `conversation_id` |
| `anima_open_workbench` | 打开双端图形工作台（单会话下自动携带活跃 `conversation_id`） | `tab` (`overview`/`memories`/`diaries`/`personas`/`affect`), `conversation_id` |
| `anima_upsert_persona` | 创建或更新独立人设卡（覆盖前自动快照，受权限保护） | `persona_id`, `display_name`, `prompt_text`, `description`, `corpus`, `affect_baseline`, `core_invariants`, `rp_keep_core`, `recency_anchor_enabled`, `write_guard_enabled`, `activate`, `conversation_id` |
| `anima_forget` | 归档或物理删除记忆/日记（受权限保护） | `memory_id`, `target` (`memory`/`diary`), `hard_delete` |

#### 宿主协议局限与多会话并发处理（Antigravity MCP Stdio）

- **协议局限**：Antigravity 的 MCP Stdio `tools/call` 请求报文不包含宿主 `conversationId`（不同于生命周期 Hooks 的 stdin JSON），因此 MCP 侧传入的 `conversation_id` 属于调用方声明参数、不具备宿主级独立身份认证（当多窗口并发省略该参数时可阻断猜测，但无法阻止显式传入另一个已存在有效 ID）。
- **防串台策略（不阉割单窗口体验，同时严防并发读穿与幻觉 ID）**：
  1. Hook 侧（`session_start.py` / `pre_invocation.py` / `stop.py`）读取 stdin 的 `conversationId`，在 `session_states` 表中维护各会话独立的 `scenario`、`active_persona` 与 `last_seen_at`；全局 `runtime_state` 仅作新会话默认模板。
  2. `PreInvocation` 在注入头中透出 `[Anima场景=... | 人设=... | 会话=<conversationId>] [时间=YYYY-MM-DD HH:MM]`（当同一人设距上一次真实互动间隔达到 `gap_hint_hours` 默认 `2.0` 小时时，在该轮额外附带 `| 距上次=...`，随后轮次自动收起），MCP 工具开放可选参数 `conversation_id`。
  3. 显式传入 `conversation_id` 时若库里已有其他已注册会话而该 ID 不存在，直接以 `UNKNOWN_CONVERSATION_ID` 拒绝，防止模型幻觉编造或错拼产生孤儿会话。
  4. 调用 MCP 工具且未传 `conversation_id` 时：
     - **0 个活跃会话**：使用全局 `runtime_state` 模板（兼容无 Hook 的纯 MCP/CLI 场景）；
     - **1 个活跃会话**：自动路由至该唯一活跃会话（单窗口下无缝操作）；
     - **>=2 个并发活跃会话**（默认 30 分钟滑动窗口内）：拒绝回退猜测——`anima_switch_mode`、`anima_recall`、`anima_read_diary`（未指定 `owner_key`）及依赖当前人设的写入均直接阻断并返回 `CONCURRENT_SESSIONS_AMBIGUOUS` 警告（附活跃会话清单）要求补传 `conversation_id`。

### 5.2 生命周期 Hooks 与独立 Web UI 安全边界（`hooks/` & `web_ui.py`）

- **`SessionStart`**（[hooks/session_start.py](../hooks/session_start.py)）：读取 `conversationId` 初始化/刷新 `session_states`，注入该会话的场景契约、未归档人设卡、`core` 记忆、同场景/人设未过期的跨窗口交接单（`session_handoff`）与近期上一窗口尾声/日记摘要、未过期短期念头（`dream_thought`）及待拍板梦境提案（`work` 模式仅放行 `work_protocol`）；当配置了云端 API 且满足 Sleep Cycle 门控时抢占并发锁并异步派发后台 `anima_core.dreamer`（`host` 模式仅轻提示就绪）。
- **`PreInvocation`**（[hooks/pre_invocation.py](../hooks/pre_invocation.py)）：
  - 严格检查 `invocationNum == 0`，同一轮次内多次工具调用不重复注入；
  - 支持消息前缀免授权按会话切换模式：`/animacore work|daily|rp`（或 `#animacore ...`，可选附带 `persona_id` 与正文），仅更新当前 `conversationId` 的 `session_states` 而不污染其他窗口或全局模板；
  - 在 `artifactDirectoryPath/scratch/.anima_hook_state.json` 按 `conversationId` 递增记录 `turn_index`；第 0 轮（`turn_index == 0`）兜底附带 `SessionStart` 完整首轮上下文（人设卡、`core` 记忆与 A/B 跨窗口衔接，第 1 轮起不再重复注入），确保不注入 `SessionStart` 的宿主也能无缝承接；
  - 输出 `injectSteps`（`systemMessage`），注入头携带 `会话=<conversationId>`、本地时间与按人设隔离的离线间隔提示（`last_turn_at:<persona_id>`，兼容回退读取既有 `session_states`）。
- **`Stop`**（[hooks/stop.py](../hooks/stop.py)）：读取 `conversationId`，仅在 `terminationReason == "NO_TOOL_CALL"` 且 `not continuationActive` 时，从 `transcript.jsonl` 尾部读取最新助手正文并记录双端尾声至 `session_states.recent_turns_json`（默认保留最近 2 轮），按该会话的场景/人设执行快速情绪感知；当 `distill_mode` 非 `off`/`host` 且通过 `should_distill_turn`（或带实质助手提议的短确认 `is_short_confirmation`）门控时，派发独立子进程运行 `anima_core.distiller`（无可用小模型端点时自动回退至 L0 捕获），同时在满足云端 Sleep Cycle 门控时顺手异步拉起 `anima_core.dreamer`。
- **独立 HTTP Web UI 安全控制**（[anima_core/web_ui.py](../anima_core/web_ui.py)）：`do_GET` 保持只读并注入随机内存 `X-Anima-Token` 到 `<meta>`；`do_POST /api/call` 强制校验 `Host` 白名单、`Origin`/`Referer` 同源、`X-Anima-Token`（恒定时间比对）与 `MAX_BODY_BYTES`（默认 `2 MiB`，超限返回 `413`）。

---

## 6. 配置项与环境变量

可通过 `<WORKSPACE_ROOT>/.anima-core/config.json` 或环境变量配置（环境变量优先级高于默认值）：

| 环境变量 / 配置键 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ANIMA_DATA_DIR` / `data_dir` | `<WORKSPACE_ROOT>/.anima-core` | 数据库、日记与模型缓存根目录 |
| `ANIMA_AUTO_CAPTURE` / `auto_capture_memories` | `1` (`true`) | 是否在 `Stop` 钩子启用自动记忆捕获/蒸馏 |
| `ANIMA_DISTILL_MODE` / `distill_mode` | `auto` | 记忆蒸馏模式：`auto` \| `host` \| `local` \| `api` \| `off` |
| `ANIMA_DISTILL_BASE_URL` / `distill_base_url` | `""` | OpenAI-compatible 蒸馏接口 Base URL |
| `ANIMA_DISTILL_API_KEY` / `distill_api_key` | `""` | OpenAI-compatible 蒸馏接口密钥（不向前端回传明文） |
| `ANIMA_DISTILL_MODEL` / `distill_model` | `""` | 蒸馏模型名（`local`/`auto` 未填时自动探测本机 Ollama/LM Studio） |
| `ANIMA_DISTILL_TIMEOUT` / `distill_timeout_sec` | `15.0` | 异步蒸馏 HTTP 请求超时秒数 |
| `ANIMA_EMBEDDING_REPO` / `embedding_repo` | `Xenova/bge-small-zh-v1.5` | HuggingFace 向量模型仓库 |
| `ANIMA_EMBEDDING_FILE` / `embedding_file` | `onnx/model_quantized.onnx` | ONNX 模型相对路径 |
| `ANIMA_EMBEDDING_DISABLED` / `embedding_enabled` | `0` (`true`) | 设为 `1` 可强制关闭向量检索，仅使用 BM25 |
| `ANIMA_AUTO_DOWNLOAD` / `auto_download_model` | `0` (`false`) | 是否允许运行时自动联网下载缺失模型 |
| `recall_limit` | `5` | 每轮自动注入的记忆条数上限 |
| `core_limit` | `4` | 会话启动时注入的核心档案条数上限 |
| `gap_hint_hours` | `2.0` | 同人设互动间隔达到该小时数时在注入头显示 `距上次=...`（设为 `0` 关闭） |

---

## 7. 运维命令、环境注意事项与测试

### 7.1 常用运维命令

```powershell
# 0. 一键初始化环境与插件
python scripts/setup.py

# 1. 预下载/校验本地 ONNX 模型
.venv/Scripts/python.exe scripts/download_model.py

# 2. 只读导入 DSH 现有数据（不修改 ~/.dsh）
.venv/Scripts/python.exe scripts/import_dsh_readonly.py

# 3. 重新生成/更新 Antigravity 插件配置
.venv/Scripts/python.exe scripts/install_agy_plugin.py

# 4. 运行自动化测试套件
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

### 7.2 Windows 运行环境注意事项

1. **隔离 `.venv` 与 `onnxruntime==1.20.1`**：全局 Python 中的 `onnxruntime 1.32.0` 在当前环境导入 `onnxruntime_pybind11_state.pyd` 时会触发访问冲突异常；因此插件与 Hook 统一绑定项目内的 `.venv`（`onnxruntime==1.20.1`），既稳定又不会影响全局环境给 `faster-whisper` 等工具使用的依赖。
2. **UTF-8 编码**：Windows 默认控制台编码可能为 GBK，MCP Server 与所有 Hook 脚本均在入口主动执行 `reconfigure(encoding="utf-8")`，且 `mcp_config.json` 中显式设置了 `PYTHONUTF8=1`。
3. **Windows `cmd /c` 引号规避**：Antigravity 在 Windows 上通过 `cmd /c` 拉起 Hook，如果命令行首尾各带一组双引号会触发 `cmd /c` 剥除最外层引号的问题；因此 `install_agy_plugin.py` 仅在路径包含空格时才添加引号。

---

## 8. DeepSeek Harness (`dsh`) 接入实现

已通过 `dsh-plugin`（`anima-dsh-plugin`）与常驻桥接命令 `anima-core bridge` 正式接入 `dsh`：
1. **常驻 stdio 通信**：`BridgeClient` 维护常驻 `python -m anima_core.cli bridge` 子进程走 NDJSON 行协议；`user/message` 时异步预取、`turn/end` 异步回写并触发蒸馏/梦境，`systemPrompt` 的同步 `text()` 回调只读内存缓存（未命中时沿用上次文本，首轮用 `ping` 返回的 `default_contract` 兜底）；
2. **缓存友好双层通道**：`build_dsh_contract_section()`（稳定人设契约 + 视觉索引 + 静态日期 `core` 档案）挂载到 `systemPrompt.section`（`interpolate: false`），`build_dsh_runtime_section()`（风格、前两轮示例、首轮跨窗口衔接/日记/念头、记忆召回与变化心境）挂载到 `systemPrompt.context`；
3. **多 Agent 数据隔离**：通过插件 `config.dataDir` 与 MCP 参数 `--data-dir` / `ANIMA_DATA_DIR` 指定独立数据目录（如与 Antigravity 隔离），MCP 工具直接复用本地 `anima-core mcp`；并在 DSH profile 中通过 `disabled: true` 停用冲突人设注入。
