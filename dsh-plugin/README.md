# Anima Core for DeepSeek Harness

`anima-dsh-plugin` connects DeepSeek Harness (DSH) to a local [Anima Core](https://github.com/Seranalover/anima-core) engine. It injects the active persona and runtime context into each session, recalls relevant memories per turn, records turn outcomes for distillation, registers the Anima Core MCP tools automatically, and adds an **Anima Core** sidebar entry that opens the embedded workbench.

## Requirements

- DeepSeek Harness (Desktop app, or a profile that supports bundles)
- One of:
  - **uv** on `PATH` (recommended — the plugin will fetch Python 3.11 and create its own venv), or
  - **Python 3.11 or newer** on `PATH` (the plugin creates a venv with it and installs the engine via pip).

You do not need to pre-install `anima-core-engine`: on first use the plugin prepares a managed virtual environment at `~/.dsh/anima-core/runtime/venv` and runs `pip install "anima-core-engine>=0.4.1"` into it. Network access is needed once, both for that install and for the small ONNX embedding model the engine downloads on first start.

## Install

In DSH Plugin Manager, find **Anima Core** in the marketplace, or install the package directly:

```bash
dsh plugin add anima-dsh-plugin
```

If the release was published within the last 24 hours, pin the exact version:

```bash
dsh plugin add anima-dsh-plugin@0.1.3
```

The bundle's patch inserts both the `anima-core` plugin and its `anima-core-mcp` MCP server row. The first launch may take a few minutes while the engine is installed; the MCP client keeps retrying during that window. If the MCP tools still are not listed after the plugin log reports `stdio 桥接已就绪`, reload the profile or restart DSH once.

Runtime resolution order: explicit `pythonPath` → managed venv (created and installed on first use with uv, else Python 3.11+). The plugin never silently reuses a source checkout's `.venv` or a system Python that happens to import `anima_core`, because the bundle's MCP row always runs the managed venv interpreter; set `pythonPath` explicitly if you want the plugin to run a local engine checkout.

### Upgrading from 0.1.0

The bundle now registers the `anima-core-mcp` row itself. If you added that row manually as a second `insert` (for example following an older README), remove the manual insert first — otherwise the server name is declared twice. To keep a custom `dataDir` or `pythonPath`, use the override form shown below instead of `insert`.

## Configuration

All settings are optional and live in the `anima-core` entry of your DSH profile's `cordis.patch.yml` (`~/.dsh/profiles/desktop/cordis.patch.yml` by default):

```yaml
- id: anima-core
  name: anima-dsh-plugin
  config:
    dataDir: 'C:\Users\<you>\.dsh\anima-core'    # database, personas, diaries, models
    readonlyLumeSync: true
    workbenchPort: 8766
```

| Option | Default | Meaning |
| --- | --- | --- |
| `dataDir` | `~/.anima-core` (or `ANIMA_DATA_DIR` env) | Local data directory. Give each agent its own directory when several agents share a machine. The plugin always passes this explicitly; the MCP row defaults to `~/.anima-core` — override the MCP row too when you change it. |
| `pythonPath` | managed venv (see resolution order above) | Python interpreter used to run `python -m anima_core.cli bridge`. Override the MCP row's `command` too when you set this. |
| `animaCoreRoot` | package root | Only used together with `pythonPath` pointing at a source checkout's interpreter (adds the checkout to `PYTHONPATH`). |
| `readonlyLumeSync` | `true` | Passes `--readonly-lume-sync` to the bridge. |
| `workbenchPort` | `8766` | Loopback port for the embedded workbench; `false` disables it. |
| `autoUpgradeEngine` | `false` | Opt-in automatic managed-venv upgrade on startup when below recommended version (`anima-core-engine>=0.6.2,<0.7`). Disabled by default; use the one-click upgrade button in the Anima Core panel instead. |
| `upgradeTimeoutMs` | `90000` | Timeout (ms) for managed-venv upgrade commands. |

Setting `dataDir` explicitly avoids surprises when the same machine hosts several agents.

### Custom `dataDir` or `pythonPath` and the MCP row

The bundle's `anima-core-mcp` row runs `~/.dsh/anima-core/runtime/venv` with the default `~/.anima-core` data directory. If you point `dataDir` somewhere else (or set `pythonPath` to another interpreter), override the `anima-core-mcp` row too and give the **complete** config (an override replaces the whole config):

```yaml
- id: anima-core-mcp
  config:
    serverName: anima-core
    transport: stdio
    command: 'C:\Path\to\python.exe'      # e.g. your pythonPath
    args: ['-m', 'anima_core.cli', 'mcp', '--data-dir', 'C:\Users\<you>\.dsh\anima-core']
    env:
      PYTHONUTF8: '1'
      ANIMA_DATA_DIR: 'C:\Users\<you>\.dsh\anima-core'
```

Without that override the MCP tools would read a different data directory than the plugin.

## MCP tools

The bundle registers the engine's MCP server as server name `anima-core`, so tools such as `mcp__anima-core__anima_query` and `mcp__anima-core__anima_save` appear in DSH. The MCP server is started with the managed venv interpreter by default; see above when customising `pythonPath` / `dataDir`.

## Data and privacy

- Everything (database, personas, diaries, assets, models) is stored under `dataDir`. The plugin ships no user data.
- The plugin talks to the local bridge over stdio; memory text goes from DSH to that local process. No remote Anima Core server is involved.
- Opening the Workbench checks PyPI (`anima-core-engine`) at most once every 24 hours in the background (cached in your OS user cache directory, never in `dataDir`), and the Anima Core panel provides a one-click upgrade button for the managed venv (custom `pythonPath` environments are never modified). Disable update checks via the Workbench toggle or `ANIMA_UPDATE_CHECK=0`.
- Disabling the bundle stops injection and turn recording; existing files stay on disk.

## Development

Run the plugin unit/integration tests:

```bash
node --test test/plugin.test.mjs test/runtime.test.mjs
```

When working from a source checkout, set `pythonPath` to the checkout's `.venv` interpreter and `animaCoreRoot` to the repository root; the default runtime stays the managed venv. The runtime unit tests use mocked commands and never touch the network.
