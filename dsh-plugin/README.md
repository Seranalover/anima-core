# Anima Core DSH Adapter (`anima-dsh-plugin`)

将 `anima-core` 接入 DeepSeek Harness (DSH) 的本地 Cordis 插件（通过常驻 NDJSON stdio 桥接连接 `python -m anima_core.cli bridge`）。

## 1. 在 DSH Desktop 中安装与数据库隔离

本目录自带 `dsh.bundle.patch`（`cordis.patch.yml`），按本地 bundle 安装：

1. 在 DSH 插件页点击 **Add plugin**，选择目录 `D:\Documents\Antigravity\anima-core\dsh-plugin`（或通过 `plugin_manager` 的 `install_bundle` 传入该绝对路径）。
2. 打开 `C:\Users\Qian\.dsh\profiles\desktop\cordis.patch.yml`：
   - **停用 `lume`**（防止双份人设契约冲突）；
   - **显式配置 `anima-core` 的 `config.dataDir`** 指向 DSH 专属数据目录（各 Agent 的 `anima.db`、`config.json`、`diaries/`、`assets/`、`models/` 完全物理隔离，互不干扰）：
   ```yaml
   - id: lume
     disabled: true
   - id: anima-core
     name: anima-dsh-plugin
     config:
       dataDir: 'D:\Documents\DeepSeek\.anima-core'
       readonlyLumeSync: true
   ```
   > 提示：`BridgeClient` 会把 `dataDir` 同时通过 `--data-dir` 和环境变量 `ANIMA_DATA_DIR` 传递给 bridge 及其派生的后台蒸馏/梦境子进程。如果不配置 `dataDir`，源码模式下默认会落回 `anima-core` 所在父目录的 `.anima-core`，务必显式指定！

## 2. DSH 本地 MCP Server 配置（必须与插件指向同一个 `dataDir`）

不要复用 `mcp_config.json` 里的 `uvx --from git+...`（那会拉取 GitHub 远端副本）。本地直接指向工作区 `.venv` 并通过 `ANIMA_DATA_DIR`（或 `--data-dir`）对齐到同一个隔离目录：

- **Command**: `D:\Documents\Antigravity\anima-core\.venv\Scripts\python.exe`
- **Args**: `["-m", "anima_core.cli", "mcp", "--data-dir", "D:\\Documents\\DeepSeek\\.anima-core"]`
- **Cwd**: `D:\Documents\Antigravity\anima-core`
- **Env**:
  ```json
  {
    "PYTHONPATH": "D:\\Documents\\Antigravity\\anima-core",
    "PYTHONUTF8": "1",
    "ANIMA_DATA_DIR": "D:\\Documents\\DeepSeek\\.anima-core"
  }
  ```

> 以后接入 Codex / Claude Code 时同理，只需在各自的 MCP 与 Hook 配置里分别指定不同的 `ANIMA_DATA_DIR`（或 `--data-dir`）即可实现彻底隔离。

## 3. 运行插件集成测试

```powershell
node --test d:\Documents\Antigravity\anima-core\dsh-plugin\test\plugin.test.mjs
```
