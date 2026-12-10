# Anima Core

[English](README.md) | 简体中文

**面向 AI Agent 的双作用域长效记忆、本地混合检索、无数字叙事心境与双态人设引擎。**

Anima Core 试图解决传统插件“工程记忆没灵魂、陪伴角色不能干正事”的割裂问题——把**严谨的工作学习支持**、**严格隔离的多角色记忆沙盒**、**自然语言心境连续性**和**双写日记本**收拢进同一个轻量、本地优先的内核里。

> **当前宿主支持进度**：
> - **Antigravity**：已完成并可日常使用（MCP Server + 生命周期 Hooks + 原生 MCP App 工作台 + 独立本地 HTTP Web UI）。
> - **DeepSeek Harness (`dsh`)**：规划中（后续仅需套一层薄 Cordis 适配器，直接复用同一套 `anima_core` 引擎与 SQLite 数据库）。

---

## 核心特性

- **三场景双态隔离 (`work` / `daily` / `rp`)**
  - **`work`（工作学习）**：支持“纯工程工具人（`persona=none`）”，也支持“**同一个角色进入工作态**”——收起括号动作、撒娇和闲聊起哄，同时保留她/他的判断底色与双方工作沟通约定。
  - **`daily`（日常对话）**：检索当前角色私有 `persona` + 客观个人背景 `shared_user`。
  - **`rp`（角色扮演）**：严格只读当前角色自己的 `persona` 记忆，新建角色卡天然零污染。
  - **防跨角色污染护栏**：禁止把带第一人称关系表述的记忆写入共享池。
- **零外部 API 费用的本地混合检索**：改良中英文 BM25 + 本地量化 ONNX 句向量（`Xenova/bge-small-zh-v1.5`，512 维）+ RRF 融合排序；无模型或离线时毫秒级自动降级纯 BM25。
- **无数字叙事心境 + 后台 10 维情感**：后台维护 Plutchik 8 维基础情绪与 `affection`/`guard` 供工作台可视化和后台时间消化；注入给模型时彻底剥离小数与仪表盘术语，只给纯自然语言心境便签（`【此刻心境】`），防止模型照表表演。
- **SQLite + Markdown 双写日记本**：按角色 ID / `work` 严格隔离，写日记时自动拍下当下心境快照，并同步渲染为可读的每日 `.md` 文件。
- **双端零构建可视化工作台**：单文件 HTML 同时适配 **Antigravity 侧边栏 / 左栏全屏（MCP App）** 与 **独立本地 HTTP 控制台**，内置排序、标签快筛、分组折叠、混合召回调试、人设编辑与情感滑块。
- **开箱体验角色卡**：首次初始化空库时自动写入 `aria-mentor`（毒舌靠谱技术导师）、`momo-daily`（轻快日常搭子）、`nox-chronicle`（冷静科幻档案官）3 张示例卡，装完立刻就能体验反差感。

---

## 一键安装（Python 3.11+）

```bash
git clone https://github.com/Seranalover/anima-core.git
cd anima-core
python scripts/setup.py
```

`setup.py` 会自动完成：
1. 创建隔离 `.venv`（Windows 下自动固定 `onnxruntime==1.20.1`）；
2. 下载并校验本地量化 ONNX 模型（若希望纯 BM25 零下载运行，可加 `--skip-model`）；
3. 为空数据库写入 3 张默认体验人设卡（可加 `--no-presets` 跳过）；
4. 部署 Antigravity 插件到 `~/.gemini/config/plugins/anima-core` 并跑通全量单元测试。

安装完成后新开一条 Antigravity 对话，即可在右侧面板 `+` 菜单或左侧栏找到 **Anima Core**；也可以单独启动本地浏览器管理台：

```bash
.venv/Scripts/python scripts/serve_ui.py --open   # Linux/macOS 用 .venv/bin/python
```

---

## 30 秒静默使用指南（减少授权弹窗）

1. **高内聚 6 工具设计**：日常只读与非破坏性写入全部收拢进 **`anima_query`** 和 **`anima_save`**。首次触发时对这两个工具各点一次 **Always Allow**（或在 *Settings → Permission Grants* 放行），日常几乎零打断；同时高危的 **`anima_forget`** 和 **`anima_upsert_persona`** 继续保留人工确认。
2. **`Stop` 钩子静默捕获**：每轮结束自动感知情绪并零成本捕获明确陈述句偏好（自动跳过问句），不弹对话窗。
3. **免弹窗快捷切模式**：直接输入 `/animacore work`、`/animacore work none`、`/animacore daily <人设id>` 或 `/animacore rp <人设id>`。

---

## 已知限制与后续路线图

- **并发窗口人设状态为全局共享**：由于 Antigravity 的 Stdio MCP 不传 `conversationId`，多窗口同时开不同人设交替对话时需用 `/animacore` 切一下当前角色。
- **`Stop` 钩子静默捕获为启发式规则**：默认零额外 Token 消耗；复杂隐含事实仍由主模型调用 `anima_save`。
- **Roadmap**：
  - [ ] DeepSeek Harness (`dsh`) 原生 Cordis 插件适配器
  - [ ] 可选的小模型后台自动归纳与记忆因果关联图谱
  - [ ] 定时巡检与主动日记回顾

---

## 文档与迁移

- 完整架构、表结构、公式与接口说明见 [docs/SYSTEM.md](docs/SYSTEM.md)
- 从现有 DeepSeek Harness (`lume` / `dsh-fish-memory` / `dsh-feiyu-mood`) 只读迁移测试数据：
  ```bash
  .venv/Scripts/python scripts/import_dsh_readonly.py
  ```

## License

[MIT](LICENSE)
