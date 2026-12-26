"""Strict, atomic UTF-8 JSON updates for the Windows installer (PowerShell 5.1/7)."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from typing import Any


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _invalid_number(value):
    raise ValueError(f"Invalid JSON number: {value}")


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _parse(raw: bytes) -> dict[str, Any]:
    doc = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    return _object(doc, "JSON root")


def _read(target: Path) -> bytes | None:
    if target.is_symlink():
        raise ValueError(f"Refusing to modify symlinked config: {target}")
    try:
        return target.read_bytes()
    except FileNotFoundError:
        return None


def _load(target: Path, backup_id: str, *, after_registration=False):
    raw = _read(target)
    backup = target.with_name(f"{target.name}.{backup_id}.bak")
    if after_registration:
        # The external CLI ran between prepare and commit. Never overwrite intervening edits.
        if raw != _read(backup):
            raise RuntimeError(f"{target} changed during DSH registration")
    elif raw is not None:
        with backup.open("xb") as fh:
            fh.write(raw)
    doc = {} if raw is None else _parse(raw)
    return doc, raw, {"ok": True, "target": str(target), "backup": str(backup) if raw is not None else None}


def _encode(doc):
    return (json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def _atomic_write_verified_json(target: Path, doc: dict[str, Any], original: bytes | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = _encode(doc)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        if _parse(tmp_path.read_bytes()) != doc:
            raise RuntimeError(f"Readback verification failed: {target}")
        if _read(target) != original:
            raise RuntimeError(f"{target} changed during merge")
        os.replace(tmp_path, target)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _launcher_env(entry, name):
    env = _object(entry.get("env", {}), f"{name}.env")
    if not all(isinstance(v, str) for v in env.values()):
        raise ValueError(f"{name}.env must contain strings")
    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(v, str) for v in args):
        raise ValueError(f"{name}.args must be a list of strings")
    if not isinstance(entry.get("command", ""), str):
        raise ValueError(f"{name}.command must be a string")
    return env


def merge_mcp_config(
    *, target: Path, server_name: str, server_entry: dict[str, Any], backup_id: str,
    default_endpoint: str = "",
) -> dict[str, Any]:
    doc, original, result = _load(target, backup_id)
    servers = _object(doc.setdefault("mcpServers", {}), "mcpServers")
    for name, server in servers.items():
        _object(server, f"mcpServers.{name}")
    result["preserved_servers"] = sorted(servers.keys() - {server_name})
    entry = servers.setdefault(server_name, {})
    env = _launcher_env(entry, server_name)
    updates = _launcher_env(server_entry, "launcher")
    if not server_entry.get("command"):
        raise ValueError("Missing launcher command")

    # Incoming launchers use local stdio. Do not leave remote selectors or stale working directories.
    for key in ("type", "transport", "url", "httpUrl", "serverUrl", "sseUrl", "headers", "cwd", "args"):
        entry.pop(key, None)
    # Windows environment names are case insensitive. Absence of HIDE means visible (Antigravity).
    managed = {k.upper() for k in updates} | {"VISUALOCEAN_HIDE_APP_TOOLS"}
    env = {k: v for k, v in env.items() if k.upper() not in managed}
    env.update(updates)
    if default_endpoint and not any(k.upper() == "HF_ENDPOINT" for k in env):
        env["HF_ENDPOINT"] = default_endpoint
    entry.update(server_entry, env=env)
    _atomic_write_verified_json(target, doc, original)
    return result


def _reject_links(directory, names):
    # copytree follows junctions by default, potentially copying outside the plugin tree.
    for name in names:
        path = Path(directory) / name
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Refusing to copy linked plugin path: {path}")
    return []


def install_antigravity(source: Path, backup: Path, target: Path, **merge_args):
    dest = target.parent
    # Stage on the same volume, outside the plugins discovery directory. The full backup
    # can be on another drive, so it is not used for the rollback rename.
    dest.parent.mkdir(parents=True, exist_ok=True)
    parent = dest.parent.parent
    old = parent / f".visualocean-old-{merge_args['backup_id']}"
    existing = os.path.lexists(dest)
    if existing:
        _reject_links(dest.parent, [dest.name])
        if backup.resolve().is_relative_to(dest.resolve()):
            raise ValueError("Antigravity backup must be outside the plugin directory")
    with tempfile.TemporaryDirectory(dir=parent, prefix=".visualocean-stage-") as tmp:
        stage = Path(tmp)
        if existing:
            shutil.copytree(dest, backup, ignore=_reject_links)
            shutil.copytree(backup, stage, dirs_exist_ok=True)
        result = merge_mcp_config(target=stage / target.name, **merge_args)
        for name in ("plugin.json", "README.md", "assets", "skills"):
            src = source / name
            if src.is_dir():
                shutil.copytree(src, stage / name, dirs_exist_ok=True, ignore=_reject_links)
            elif src.is_file():
                shutil.copy2(src, stage / name)
        rule = source / "rules" / "AGENTS.md"
        if rule.is_file():
            out = stage / "rules" / rule.name
            out.parent.mkdir(exist_ok=True)
            if not out.exists():
                shutil.copy2(rule, out)
            elif out.read_bytes() != rule.read_bytes():
                shutil.copy2(rule, out.with_name("AGENTS.default-6.4.0.md"))
        if existing:
            if _read(target) != _read(backup / target.name):
                raise RuntimeError(f"{target} changed during staging")
            dest.rename(old)
        try:
            stage.rename(dest)
        except OSError:
            if existing:
                old.rename(dest)
            raise
    if existing:
        shutil.rmtree(old, ignore_errors=True)
    result["target"] = str(target)
    if result["backup"]:
        result["backup"] = str(dest / Path(result["backup"]).name)
    return result


def merge_dsh(target: Path, updates: dict[str, Any], backup_id: str, prepare: bool, default_endpoint: str):
    doc, original, result = _load(target, backup_id, after_registration=not prepare)
    for key in ("alpha11Root", "pythonPath", "hfEndpoint"):
        if not isinstance(doc.get(key, ""), str):
            raise ValueError(f"dsh.json {key} must be a string")
    doc.update(updates)
    if default_endpoint:
        doc.setdefault("hfEndpoint", default_endpoint)
    if prepare:
        _encode(doc)  # Reject unencodable values before running the external CLI.
    else:
        _atomic_write_verified_json(target, doc, original)
    return result


def merge_runtime_settings(
    *, target: Path, defaults: dict[str, Any], explicit_updates: dict[str, Any], backup_id: str,
) -> dict[str, Any]:
    existing, original, result = _load(target, backup_id)
    doc = {**defaults, **existing}
    doc.update({k: v for k, v in explicit_updates.items() if v is not None})
    doc["updated_at"] = round(time.time(), 3)
    _atomic_write_verified_json(target, doc, original)
    return dict(result, preserved_existing=bool(existing), settings=doc)


def _decode_b64_json(raw_b64: str) -> dict[str, Any]:
    return _parse(base64.b64decode(raw_b64, validate=True))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mcp = sub.add_parser("merge-mcp")
    dsh = sub.add_parser("merge-dsh")
    settings = sub.add_parser("merge-settings")
    for parser in (mcp, dsh, settings):
        parser.add_argument("--target", type=Path, required=True)
        parser.add_argument("--backup-id", required=True)
    for parser in (mcp, dsh):
        parser.add_argument("--entry-b64", required=True)
        parser.add_argument("--default-endpoint", default="")
    mcp.add_argument("--server-name", default="visualocean")
    mcp.add_argument("--plugin-source", type=Path)
    mcp.add_argument("--plugin-backup", type=Path)
    dsh.add_argument("--prepare", action="store_true")
    settings.add_argument("--defaults-b64", required=True)
    settings.add_argument("--explicit-b64", required=True)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "merge-mcp":
            kwargs = dict(
                target=args.target, server_name=args.server_name, server_entry=_decode_b64_json(args.entry_b64),
                backup_id=args.backup_id, default_endpoint=args.default_endpoint,
            )
            if args.plugin_source:
                res = install_antigravity(args.plugin_source, args.plugin_backup, **kwargs)
            else:
                res = merge_mcp_config(**kwargs)
        elif args.cmd == "merge-dsh":
            res = merge_dsh(args.target, _decode_b64_json(args.entry_b64), args.backup_id, args.prepare, args.default_endpoint)
        else:
            res = merge_runtime_settings(
                target=args.target,
                defaults=_decode_b64_json(args.defaults_b64),
                explicit_updates=_decode_b64_json(args.explicit_b64),
                backup_id=args.backup_id,
            )
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stderr.write(f"[merge_mcp_config] ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
