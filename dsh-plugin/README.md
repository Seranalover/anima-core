# Anima Core for DeepSeek Harness

`anima-dsh-plugin` connects DeepSeek Harness (DSH) to a local [Anima Core](https://github.com/Seranalover/anima-core) engine. It injects the active persona and runtime context into each session, recalls relevant memories per turn, records turn outcomes for distillation, and adds an **Anima Core** sidebar entry that opens the embedded workbench.

## Requirements

- DeepSeek Harness (Desktop app, or a profile that supports bundles)
- Python 3.11 or newer
- The Anima Core engine installed in a Python environment:

  ```bash
  pip install "anima-core-engine>=0.4.1"
  ```

  The first start downloads the small ONNX embedding model, so network access is needed once.

## Install

In DSH Plugin Manager, find **Anima Core** in the marketplace, or install the package directly:

```bash
dsh plugin add anima-dsh-plugin
```

If the release was published within the last 24 hours, pin the exact version:

```bash
dsh plugin add anima-dsh-plugin@0.1.0
```

The bundle's patch inserts the `anima-core` plugin automatically. On first run the plugin uses `python` / `python3` from `PATH`, so make sure that interpreter can `import anima_core`; otherwise set `pythonPath` below.

## Configuration

All settings are optional and live in the `anima-core` entry of your DSH profile's `cordis.patch.yml` (`~/.dsh/profiles/desktop/cordis.patch.yml` by default):

```yaml
- id: anima-core
  name: anima-dsh-plugin
  config:
    dataDir: 'C:\Users\<you>\.dsh\anima-core'    # database, personas, diaries, models
    pythonPath: 'C:\Path\to\python.exe'           # interpreter that has anima-core-engine installed
    readonlyLumeSync: true
    workbenchPort: 8766
```

| Option | Default | Meaning |
| --- | --- | --- |
| `dataDir` | `~/.anima-core` (source checkout: `<repo parent>/.anima-core`) | Local data directory. Give each agent its own directory when several agents share a machine. |
| `pythonPath` | source `.venv`, then `python` / `python3` on `PATH` | Python interpreter used to run `python -m anima_core.cli bridge`. |
| `animaCoreRoot` | package root / source checkout | Only needed when running from an Anima Core source checkout. |
| `readonlyLumeSync` | `true` | Passes `--readonly-lume-sync` to the bridge. |
| `workbenchPort` | `8766` | Loopback port for the embedded workbench; `false` disables it. |

Setting `dataDir` explicitly avoids surprises when the same machine hosts several agents.

## MCP server (optional)

The same engine exposes an MCP server. Point it at the same `dataDir` as the plugin:

```json
{
  "mcpServers": {
    "anima-core": {
      "command": "python",
      "args": ["-m", "anima_core.cli", "mcp", "--data-dir", "C:\\Users\\<you>\\.anima-core"],
      "env": { "PYTHONUTF8": "1", "ANIMA_DATA_DIR": "C:\\Users\\<you>\\.anima-core" }
    }
  }
}
```

If the engine is not installed in your default Python, use the same interpreter path as `pythonPath` above.

## Data and privacy

- Everything (database, personas, diaries, assets, models) is stored under `dataDir`. The plugin ships no user data.
- The plugin talks to the local bridge over stdio; memory text goes from DSH to that local process. No remote Anima Core server is involved.
- Disabling the bundle stops injection and turn recording; existing files stay on disk.

## Development

Run the plugin integration tests:

```bash
node --test test/plugin.test.mjs
```

When working from a source checkout, point `animaCoreRoot` at the repository root or install the engine in the repository's `.venv`.
