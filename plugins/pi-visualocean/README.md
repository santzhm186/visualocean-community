# VisualOcean 6.2.3.1 for Pi Coding Agent

Follow the [source installation guide](../../README.md) and verify a trusted bundle with `python -m v6.quickstart_probe`. Copy `visualocean.ts` to `~/.pi/agent/extensions/visualocean.ts`. Launch Pi with absolute paths to the checkout and the interpreter that passed the probe.

## Windows PowerShell

```powershell
$env:VISUALOCEAN_ROOT = "C:\src\visualocean"
$env:VISUALOCEAN_PYTHON = Join-Path $env:VISUALOCEAN_ROOT ".venv\Scripts\python.exe"
pi
```

## macOS and Linux

```sh
export VISUALOCEAN_ROOT="/path/to/visualocean"
export VISUALOCEAN_PYTHON="$VISUALOCEAN_ROOT/.venv/bin/python"
pi
```

`VISUALOCEAN_PYTHON` defaults to the interpreter in `.venv`. For a different bundle directory set `VISUALOCEAN_CHARS_V6_DIR` to the directory containing the bundle folders.

Run `/visualocean` to select an installed bundle or adjust the strength and HDR settings. `/visualocean ui` opens the local browser console on port 17890. To select a different port set `VISUALOCEAN_COMPANION_PORT` before starting Pi. `/visualocean stop` sets shared standby mode and closes processes launched by this extension.

Use `vo_v6_list_characters` to confirm that Pi sees your bundles. `vo_v6_conceive` returns a compact response by default. Pass `compact=false` to obtain `interface_schema`, `scene_params` and `v6_blueprint` for multi-module work.

Relative file arguments resolve against the current Pi session directory. To restrict reads and writes to specific directories, set `VISUALOCEAN_ALLOWED_IO_DIR` before launching Pi. Use absolute paths separated by `;` on Windows or `:` on macOS and Linux.

From the repository root, run `node --test plugins/pi-visualocean/test/bridge.test.mjs` with Node 22.15+ to check project paths and console authentication without starting Pi or the Python service.
