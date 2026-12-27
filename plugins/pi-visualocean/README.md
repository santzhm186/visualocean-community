# VisualOcean for Pi Coding Agent

Follow the [source installation guide](../../README.md#quickstart-zh) and verify a local visual configuration with the diagnostic command. Copy visualocean.ts to ~/.pi/agent/extensions/visualocean.ts. Launch Pi with absolute paths to the repository and the interpreter used for the local service.

## Windows PowerShell

~~~powershell
$env:VISUALOCEAN_ROOT = "C:\src\visualocean"
$env:VISUALOCEAN_PYTHON = Join-Path $env:VISUALOCEAN_ROOT ".venv\Scripts\python.exe"
pi
~~~

## macOS and Linux

~~~sh
export VISUALOCEAN_ROOT="/path/to/visualocean"
export VISUALOCEAN_PYTHON="$VISUALOCEAN_ROOT/.venv/bin/python"
pi
~~~

VISUALOCEAN_PYTHON defaults to the interpreter in .venv. For a visual configuration stored outside the checkout, set VISUALOCEAN_CHARS_V6_DIR to the directory containing the configuration folders.

Run /visualocean to select an installed visual configuration or adjust query settings. /visualocean ui opens the local browser console on port 17890. Set VISUALOCEAN_COMPANION_PORT before starting Pi to use another port. /visualocean stop sets shared standby mode and closes processes launched by this extension.

Use vo_v6_list_characters to confirm that Pi can see the installed configurations. vo_v6_conceive returns a compact response by default. Pass compact=false when a multi-module project needs the expanded interface schema.

Relative file arguments resolve against the current Pi session directory. Set VISUALOCEAN_ALLOWED_IO_DIR before launching Pi to restrict reads and writes to specific directories.

From the repository root, run node --test plugins/pi-visualocean/test/bridge.test.mjs with Node 22.15 or later to check paths and console authentication without starting Pi or the Python service.

