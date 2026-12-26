"""VisualOcean V6.4 — Resumable Thinking Buffer Pool & Strictly Audited Frozen Impression Cache.

Guarantees:
  1. Step-by-step disk persistence (`buffer/01_theme.json` .. `buffer/06b_color.json`) following
     the strict 6-step creator order (Theme -> Scope -> Composition[3D->2D] -> Objects ->
     Forms/Details -> Lighting -> Final Color).
  2. True process-resumable state: reopening an unfrozen session with `allow_existing_unfrozen=True`
     reconstructs the full revision & critique timeline from disk so multi-turn or cross-process
     execution never loses committed steps.
  3. Authorized revision graph (anti-drift): critique rounds may revise ONLY steps directly
     flagged by `critique_r{N}` or their declared downstream dependents (`AUTHORIZED_DOWNSTREAM_CASCADE`).
     Unauthorized revisions (e.g. mutating `01_theme` during a lighting critique) fail closed with
     `UnauthorizedRevisionError`.
  4. Atomic freeze + strict verification: writes final files via temp-file replace (manifest last),
     records explicit `quality_status` (`not_critiqued` / `passed` / `accepted_with_unresolved`)
     separately from `file_integrity`, and verifies schema, all 7 steps, revision chains,
     critique snapshots, and SHA-256 digests bit-for-bit.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

CREATOR_STEP_ORDER: tuple[str, ...] = (
    "01_theme",
    "02_scope",
    "03_composition",
    "04_objects",
    "05_forms_details",
    "06a_lighting",
    "06b_color",
)

# Explicit downstream dependency cascade allowed when an upstream step is revised by critique.
# `01_theme` and `02_scope` are locked session contracts and NEVER mutated by critique rounds.
AUTHORIZED_DOWNSTREAM_CASCADE: dict[str, tuple[str, ...]] = {
    "03_composition": ("04_objects", "05_forms_details", "06a_lighting", "06b_color"),
    "04_objects": ("05_forms_details", "06b_color"),
    "05_forms_details": ("06a_lighting", "06b_color"),
    "06a_lighting": ("06b_color",),
    "06b_color": (),
}

IMPRESSION_SCHEMA_VERSION = "visualocean_v64_frozen_impression_v1"
FREEZE_MANIFEST_SCHEMA = "visualocean_v64_freeze_manifest_v1"

_STEP_FILE_RE = re.compile(r"^(01_theme|02_scope|03_composition|04_objects|05_forms_details|06a_lighting|06b_color)(?:\.r(\d+))?\.json$")
_CRIT_FILE_RE = re.compile(r"^critique_r(\d+)\.json$")


class FrozenBufferError(RuntimeError):
    """Raised when code attempts to mutate a frozen buffer pool via the pool API."""


class StepOrderError(ValueError):
    """Raised when a step is written out of the strict creator order or missing at freeze."""


class UnauthorizedRevisionError(PermissionError):
    """Raised when a critique-round revision modifies a step neither flagged nor downstream-dependent."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _try_make_readonly(path: Path) -> None:
    try:
        mode = path.stat().st_mode
        os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    except OSError:
        pass


def _escape_md_inline(text: str, max_len: int = 320) -> str:
    s = re.sub(r"[\r\n\t]+", " ", str(text or "")).strip()
    s = s.replace("`", "'").replace("<", "&lt;").replace(">", "&gt;")
    if len(s) > max_len:
        s = s[:max_len].rstrip() + "..."
    return s


class ThinkingBufferPool:
    """Manages one creation session's resumable buffer pool and strictly audited freeze."""

    def __init__(self, session_dir: Path | str, *, allow_existing_unfrozen: bool = False) -> None:
        self.session_dir = Path(session_dir).expanduser().resolve()
        self.buffer_dir = self.session_dir / "buffer"
        self.frozen_dir = self.session_dir / "frozen"
        self.manifest_path = self.frozen_dir / "freeze_manifest.json"

        self._step_revisions: dict[str, list[dict[str, Any]]] = {}
        self._critique_files: list[dict[str, Any]] = []
        self._critique_targets_by_round: dict[int, set[str]] = {}
        self._final_critique_entry: dict[str, Any] | None = None

        if self.manifest_path.exists():
            self._frozen = True
            return

        if self.session_dir.exists() and any(self.session_dir.iterdir()):
            if not allow_existing_unfrozen:
                raise FileExistsError(f"Session directory already exists and is non-empty: {self.session_dir}")
            self._frozen = False
            self.buffer_dir.mkdir(parents=True, exist_ok=True)
            self._reconstruct_from_disk()
            return

        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self._frozen = False

    def _reconstruct_from_disk(self) -> None:
        """Rebuild `_step_revisions` and `_critique_files` from an existing unfrozen `buffer/` directory."""
        found_steps: dict[str, list[tuple[int, Path]]] = {}
        found_crits: list[tuple[int, Path]] = []

        for fp in sorted(self.buffer_dir.iterdir()):
            if not fp.is_file():
                continue
            m_s = _STEP_FILE_RE.match(fp.name)
            if m_s:
                step_name = m_s.group(1)
                rev_n = int(m_s.group(2)) if m_s.group(2) else 1
                found_steps.setdefault(step_name, []).append((rev_n, fp))
                continue
            m_c = _CRIT_FILE_RE.match(fp.name)
            if m_c:
                found_crits.append((int(m_c.group(1)), fp))
                continue
            if fp.name == "critique_final.json":
                obj = json.loads(fp.read_text(encoding="utf-8"))
                self._final_critique_entry = {
                    "file": "buffer/critique_final.json",
                    "sha256": _sha256_file(fp),
                    "all_clear": bool(obj.get("all_clear", False)),
                    "issue_count": len(obj.get("issues") or []),
                    "bound_step_hashes": dict(obj.get("bound_step_hashes") or {}),
                }

        for r_num, fp in sorted(found_crits, key=lambda x: x[0]):
            obj = json.loads(fp.read_text(encoding="utf-8"))
            targets = set(obj.get("target_steps") or [])
            self._critique_targets_by_round[r_num] = targets
            self._critique_files.append({
                "round": r_num,
                "file": f"buffer/{fp.name}",
                "sha256": _sha256_file(fp),
                "all_clear": bool(obj.get("all_clear", False)),
                "issue_count": len(obj.get("issues") or []),
                "target_steps": sorted(targets),
            })

        for step in CREATOR_STEP_ORDER:
            items = sorted(found_steps.get(step) or [], key=lambda x: x[0])
            if not items:
                continue
            revs: list[dict[str, Any]] = []
            for expected_rev, (rev_n, fp) in enumerate(items, start=1):
                if rev_n != expected_rev:
                    raise StepOrderError(f"Non-contiguous revision sequence for {step}: expected r{expected_rev}, found r{rev_n}")
                obj = json.loads(fp.read_text(encoding="utf-8"))
                revs.append({
                    "revision": rev_n,
                    "file": f"buffer/{fp.name}",
                    "sha256": _sha256_file(fp),
                    "critique_round": int(obj.get("critique_round", 0)),
                    "reason": str(obj.get("reason", "reconstructed")),
                    "authorization": str(obj.get("authorization", "initial" if rev_n == 1 else "reconstructed")),
                })
            self._step_revisions[step] = revs

    @property
    def is_frozen(self) -> bool:
        return self._frozen or self.manifest_path.exists()

    def _assert_mutable(self) -> None:
        if self.is_frozen:
            raise FrozenBufferError(
                f"Buffer pool is frozen and immutable: {self.session_dir}. Start a new session for further edits."
            )

    def _validate_step_name(self, step_name: str) -> int:
        if step_name not in CREATOR_STEP_ORDER:
            raise StepOrderError(f"Unknown creator step {step_name!r}; expected one of {CREATOR_STEP_ORDER}")
        return CREATOR_STEP_ORDER.index(step_name)

    def _authorize_revision(self, step_name: str, critique_round: int) -> str:
        if critique_round <= 0:
            raise UnauthorizedRevisionError(
                f"Revising committed step {step_name!r} requires an active critique_round >= 1."
            )
        targets = self._critique_targets_by_round.get(int(critique_round))
        if not targets:
            raise UnauthorizedRevisionError(
                f"No critique_r{critique_round}.json with target_steps exists to authorize revising {step_name!r}."
            )
        if step_name in targets:
            return "critique_target"
        allowed_cascade: set[str] = set()
        for t in targets:
            allowed_cascade.update(AUTHORIZED_DOWNSTREAM_CASCADE.get(t, ()))
        if step_name in allowed_cascade:
            return "authorized_downstream_cascade"
        raise UnauthorizedRevisionError(
            f"Step {step_name!r} is NOT authorized for revision in critique round {critique_round} "
            f"(direct targets={sorted(targets)}, allowed cascade={sorted(allowed_cascade)})."
        )

    def write_step(
        self,
        step_name: str,
        payload: dict[str, Any],
        *,
        reason: str = "initial",
        critique_round: int = 0,
    ) -> Path:
        """Persist a creator step. Enforces strict order on initial write & critique authorization on revisions."""
        self._assert_mutable()
        idx = self._validate_step_name(step_name)

        revs = self._step_revisions.setdefault(step_name, [])
        rev_num = len(revs) + 1
        if rev_num == 1:
            for prev_step in CREATOR_STEP_ORDER[:idx]:
                if not self._step_revisions.get(prev_step):
                    raise StepOrderError(
                        f"Cannot write {step_name!r} before predecessor {prev_step!r} is committed to buffer."
                    )
            fname = f"{step_name}.json"
            auth_mode = "initial"
        else:
            auth_mode = self._authorize_revision(step_name, int(critique_round))
            fname = f"{step_name}.r{rev_num}.json"

        record = {
            "step": step_name,
            "revision": rev_num,
            "critique_round": int(critique_round),
            "authorization": auth_mode,
            "reason": str(reason),
            "committed_at_utc": datetime.now(timezone.utc).isoformat(),
            "data": payload,
        }
        raw = _canonical_json_bytes(record)
        out_path = self.buffer_dir / fname
        _atomic_write_bytes(out_path, raw)
        digest = _sha256_bytes(raw)
        revs.append({
            "revision": rev_num,
            "file": f"buffer/{fname}",
            "sha256": digest,
            "critique_round": int(critique_round),
            "authorization": auth_mode,
            "reason": str(reason),
        })
        return out_path

    def read_latest(self, step_name: str) -> dict[str, Any]:
        """Read the latest committed data payload for `step_name` directly from disk."""
        self._validate_step_name(step_name)
        revs = self._step_revisions.get(step_name)
        if not revs:
            raise KeyError(f"Step {step_name!r} has not been committed to buffer yet.")
        path = self.session_dir / revs[-1]["file"]
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj["data"]

    def latest_step_hashes(self) -> dict[str, str]:
        return {
            step: self._step_revisions[step][-1]["sha256"]
            for step in CREATOR_STEP_ORDER
            if self._step_revisions.get(step)
        }

    def latest_revision_number(self, step_name: str) -> int:
        return len(self._step_revisions.get(step_name) or [])

    def write_critique(self, round_idx: int, critique_payload: dict[str, Any]) -> Path:
        """Persist a scope-perspective critique report. Rejects overwriting an existing round."""
        self._assert_mutable()
        r_i = int(round_idx)
        if r_i <= 0:
            raise ValueError("critique round_idx must be >= 1")
        if r_i in self._critique_targets_by_round or (self.buffer_dir / f"critique_r{r_i}.json").exists():
            raise ValueError(f"Critique round {r_i} already exists; duplicate round overwrite is forbidden.")

        fname = f"critique_r{r_i}.json"
        targets = sorted(set(critique_payload.get("target_steps") or []))
        record = {
            "critique_round": r_i,
            "committed_at_utc": datetime.now(timezone.utc).isoformat(),
            "bound_step_hashes": self.latest_step_hashes(),
            **critique_payload,
        }
        raw = _canonical_json_bytes(record)
        out_path = self.buffer_dir / fname
        _atomic_write_bytes(out_path, raw)
        self._critique_targets_by_round[r_i] = set(targets)
        self._critique_files.append({
            "round": r_i,
            "file": f"buffer/{fname}",
            "sha256": _sha256_bytes(raw),
            "all_clear": bool(critique_payload.get("all_clear", False)),
            "issue_count": len(critique_payload.get("issues") or []),
            "target_steps": targets,
        })
        return out_path

    def write_final_critique(self, critique_payload: dict[str, Any]) -> Path:
        """Persist a mandatory read-only final audit bound to the exact final step SHA-256 hashes."""
        self._assert_mutable()
        if self._final_critique_entry is not None or (self.buffer_dir / "critique_final.json").exists():
            raise ValueError("Final critique has already been committed for this session.")
        bound_hashes = self.latest_step_hashes()
        record = {
            "critique_round": "final",
            "committed_at_utc": datetime.now(timezone.utc).isoformat(),
            "bound_step_hashes": bound_hashes,
            **critique_payload,
        }
        raw = _canonical_json_bytes(record)
        out_path = self.buffer_dir / "critique_final.json"
        _atomic_write_bytes(out_path, raw)
        self._final_critique_entry = {
            "file": "buffer/critique_final.json",
            "sha256": _sha256_bytes(raw),
            "all_clear": bool(critique_payload.get("all_clear", False)),
            "issue_count": len(critique_payload.get("issues") or []),
            "bound_step_hashes": bound_hashes,
        }
        return out_path

    def freeze(
        self,
        *,
        character: str,
        mode: str,
        raw_prompt: str,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        """Verify completeness, zero drift, & revision authorization, then atomically freeze."""
        self._assert_mutable()
        missing = [s for s in CREATOR_STEP_ORDER if not self._step_revisions.get(s)]
        if missing:
            raise StepOrderError(f"Cannot freeze incomplete buffer pool; missing steps: {missing}")

        if mode == "pro" and self._final_critique_entry is None:
            raise StepOrderError("Pro mode requires a final read-only critique (`write_final_critique`) before freeze.")

        # Verify every committed buffer file matches its recorded SHA-256 (anti-drift audit)
        drift_violations: list[str] = []
        buffer_hashes: dict[str, str] = {}
        revised_steps: list[str] = []
        untouched_steps: list[str] = []

        for step in CREATOR_STEP_ORDER:
            revs = self._step_revisions[step]
            if len(revs) > 1:
                revised_steps.append(step)
            else:
                untouched_steps.append(step)
            for r in revs:
                fpath = self.session_dir / r["file"]
                cur_h = _sha256_file(fpath)
                buffer_hashes[r["file"]] = cur_h
                if cur_h != r["sha256"]:
                    drift_violations.append(f"{r['file']}: expected {r['sha256']} got {cur_h}")

        for cf in self._critique_files:
            fpath = self.session_dir / cf["file"]
            cur_h = _sha256_file(fpath)
            buffer_hashes[cf["file"]] = cur_h
            if cur_h != cf["sha256"]:
                drift_violations.append(f"{cf['file']}: expected {cf['sha256']} got {cur_h}")

        final_unresolved_issues: list[dict[str, Any]] = []
        if self._final_critique_entry is not None:
            fpath = self.session_dir / self._final_critique_entry["file"]
            cur_h = _sha256_file(fpath)
            buffer_hashes[self._final_critique_entry["file"]] = cur_h
            if cur_h != self._final_critique_entry["sha256"]:
                drift_violations.append("buffer/critique_final.json hash mismatch")
            # Confirm final critique is bound to the exact final step hashes
            if self._final_critique_entry["bound_step_hashes"] != self.latest_step_hashes():
                drift_violations.append("buffer/critique_final.json is stale relative to final step revisions")
            fc_obj = json.loads(fpath.read_text(encoding="utf-8"))
            final_unresolved_issues = list(fc_obj.get("issues") or [])

        if drift_violations:
            raise RuntimeError(f"Buffer drift detected prior to freeze: {drift_violations}")

        # Separate quality_status cleanly from file_integrity
        if mode == "standard":
            quality_status = "not_critiqued"
        elif self._final_critique_entry and self._final_critique_entry["all_clear"]:
            quality_status = "passed"
        else:
            quality_status = "accepted_with_unresolved"

        steps_data = {step: self.read_latest(step) for step in CREATOR_STEP_ORDER}
        critique_summary = {
            "mode": str(mode),
            "quality_status": quality_status,
            "rounds_executed": len(self._critique_files),
            "revised_steps": revised_steps,
            "untouched_steps": untouched_steps,
            "history": list(self._critique_files),
            "final_audit": self._final_critique_entry,
            "unresolved_issues": final_unresolved_issues,
        }

        final_impression = {
            "schema": IMPRESSION_SCHEMA_VERSION,
            "frozen": True,
            "character": str(character),
            "mode": str(mode),
            "quality_status": quality_status,
            "raw_prompt": str(raw_prompt),
            "step_order": list(CREATOR_STEP_ORDER),
            "steps": steps_data,
            "critique_trace": critique_summary,
            "meta": dict(extra_meta or {}),
        }

        self.frozen_dir.mkdir(parents=True, exist_ok=True)
        final_json_path = self.frozen_dir / "impression_final.json"
        final_md_path = self.frozen_dir / "impression_final.md"

        final_json_bytes = _canonical_json_bytes(final_impression)
        _atomic_write_bytes(final_json_path, final_json_bytes)

        md_text = render_impression_markdown(final_impression)
        final_md_bytes = md_text.encode("utf-8")
        _atomic_write_bytes(final_md_path, final_md_bytes)

        manifest = {
            "schema": FREEZE_MANIFEST_SCHEMA,
            "frozen": True,
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "character": str(character),
            "mode": str(mode),
            "quality_status": quality_status,
            "step_order": list(CREATOR_STEP_ORDER),
            "drift_audit": {
                "ok": True,
                "revised_steps": revised_steps,
                "untouched_steps": untouched_steps,
                "violations": [],
            },
            "step_revisions": self._step_revisions,
            "critiques": self._critique_files,
            "final_critique": self._final_critique_entry,
            "hashes": {
                **buffer_hashes,
                "frozen/impression_final.json": _sha256_bytes(final_json_bytes),
                "frozen/impression_final.md": _sha256_bytes(final_md_bytes),
            },
        }
        # Manifest is written LAST via atomic replace so a crash mid-freeze never leaves a valid manifest
        _atomic_write_bytes(self.manifest_path, _canonical_json_bytes(manifest))

        for rel in manifest["hashes"]:
            _try_make_readonly(self.session_dir / rel)
        _try_make_readonly(self.manifest_path)

        self._frozen = True
        return {
            "impression_json": final_json_path,
            "impression_md": final_md_path,
            "freeze_manifest": self.manifest_path,
        }


def verify_frozen_session(session_dir: Path | str) -> dict[str, Any]:
    """Strict structural & cryptographic verifier for a frozen impression session.

    Rejects empty manifests, missing required steps/final files, unauthorized revisions,
    stale final critiques, and any SHA-256 mismatch. Explicitly separates `file_integrity` (`ok`)
    from `quality_status`.
    """
    sdir = Path(session_dir).expanduser().resolve()
    mpath = sdir / "frozen" / "freeze_manifest.json"
    if not mpath.is_file():
        return {"ok": False, "error": "missing freeze_manifest.json", "violations": ["missing_manifest"]}

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"invalid manifest JSON: {exc}", "violations": ["invalid_manifest_json"]}

    violations: list[str] = []
    if manifest.get("schema") != FREEZE_MANIFEST_SCHEMA:
        violations.append(f"invalid_schema:{manifest.get('schema')!r}")
    if manifest.get("frozen") is not True:
        violations.append("not_frozen")

    hashes = manifest.get("hashes")
    if not isinstance(hashes, dict) or not hashes:
        violations.append("missing_or_empty_hashes")
        hashes = {}

    # Require canonical final artifacts in hashes
    for req_final in ("frozen/impression_final.json", "frozen/impression_final.md"):
        if req_final not in hashes:
            violations.append(f"missing_registered_final:{req_final}")

    # Require all 7 canonical creator steps in step_revisions & hashes
    step_revs = manifest.get("step_revisions")
    if not isinstance(step_revs, dict):
        violations.append("missing_step_revisions")
        step_revs = {}

    critiques = manifest.get("critiques") or []
    crit_targets_by_r: dict[int, set[str]] = {}
    for cf in critiques:
        cf_rel = cf.get("file")
        if cf_rel not in hashes:
            violations.append(f"unhashed_critique:{cf_rel}")
        crit_targets_by_r[int(cf.get("round", 0))] = set(cf.get("target_steps") or [])

    latest_hashes_expected: dict[str, str] = {}
    for step in CREATOR_STEP_ORDER:
        revs = step_revs.get(step)
        if not isinstance(revs, list) or not revs:
            violations.append(f"missing_step:{step}")
            continue
        for idx, r in enumerate(revs, start=1):
            rel = r.get("file")
            if rel not in hashes:
                violations.append(f"unhashed_step_revision:{rel}")
            if idx > 1:
                cr = int(r.get("critique_round", 0))
                targets = crit_targets_by_r.get(cr, set())
                allowed = set(targets)
                for t in targets:
                    allowed.update(AUTHORIZED_DOWNSTREAM_CASCADE.get(t, ()))
                if step not in allowed:
                    violations.append(f"unauthorized_revision:{step}:r{idx}:round={cr}")
        if revs and revs[-1].get("file") in hashes:
            latest_hashes_expected[step] = hashes[revs[-1]["file"]]

    # Pro mode MUST carry a bound final critique snapshot
    mode = str(manifest.get("mode") or "")
    fc = manifest.get("final_critique")
    if mode == "pro":
        if not isinstance(fc, dict) or fc.get("file") != "buffer/critique_final.json":
            violations.append("missing_pro_final_critique")
        elif "buffer/critique_final.json" not in hashes:
            violations.append("unhashed_pro_final_critique")
        elif fc.get("bound_step_hashes") != latest_hashes_expected:
            violations.append("stale_pro_final_critique_binding")

    # Verify every registered hash against actual disk bytes
    for rel, expected in hashes.items():
        fp = sdir / rel
        if not fp.is_file():
            violations.append(f"missing_file:{rel}")
            continue
        actual = _sha256_file(fp)
        if actual != expected:
            violations.append(f"sha256_mismatch:{rel}")

    # Validate final impression schema if present
    fin_p = sdir / "frozen" / "impression_final.json"
    quality_status = manifest.get("quality_status")
    unresolved_count = 0
    if fin_p.is_file():
        try:
            fin_obj = json.loads(fin_p.read_text(encoding="utf-8"))
            if fin_obj.get("schema") != IMPRESSION_SCHEMA_VERSION:
                violations.append(f"invalid_final_schema:{fin_obj.get('schema')!r}")
            unresolved_count = len((fin_obj.get("critique_trace") or {}).get("unresolved_issues") or [])
        except (OSError, json.JSONDecodeError):
            violations.append("corrupt_final_impression_json")

    return {
        "ok": len(violations) == 0,
        "file_integrity": "verified" if len(violations) == 0 else "failed",
        "quality_status": quality_status,
        "unresolved_issue_count": unresolved_count,
        "character": manifest.get("character"),
        "mode": mode,
        "verified_files": len(hashes),
        "revised_steps": (manifest.get("drift_audit") or {}).get("revised_steps", []),
        "violations": violations,
    }


def render_impression_markdown(impression: dict[str, Any]) -> str:
    """Render a concise, escaped human-readable summary of a frozen 6-step impression."""
    st = impression.get("steps") or {}
    s1 = st.get("01_theme") or {}
    s2 = st.get("02_scope") or {}
    s3 = st.get("03_composition") or {}
    s4 = st.get("04_objects") or {}
    s5 = st.get("05_forms_details") or {}
    s6a = st.get("06a_lighting") or {}
    s6b = st.get("06b_color") or {}
    # This card may be read by a blinded creator. Group, quality, and revision
    # metadata live only in the audit JSON and its independently verified manifest.
    lines = ["# Frozen Visual Impression", ""]

    lines.extend([
        "## ① 创作主题（Theme）",
        f"- **Prompt**: {_escape_md_inline(s1.get('prompt_excerpt', ''), max_len=280)}",
        "- **Scene Islands**: " + ", ".join(
            f"`lid={x['lid']}` ({x['tier']}, cos={x['raw_cosine']})" for x in (s1.get("scene_islands") or [])[:4]
        ),
        "",
        "## ② 适用范围（Scope & Spontaneous Medium）",
        f"- **Spontaneous Medium**: `{s2.get('spontaneous_medium', {}).get('dominant_spontaneous_medium')}` "
        f"(weights={s2.get('spontaneous_medium', {}).get('emergent_weights')})",
        f"- **Confidence Fallback (P7 / P9)**: `{s2.get('confidence_routing', {}).get('summary', '')}`",
        "",
        "## ③ 构图（Composition · 先 3D 空间 → 再 2D 平面 · 零色彩零光照）",
        f"- **3D Camera (Geometry-Only)**: fov={s3.get('space_3d', {}).get('camera_3d', {}).get('fov_x_deg')}° · "
        f"pitch={s3.get('space_3d', {}).get('camera_3d', {}).get('pitch_deg')}° · "
        f"horizon_y={s3.get('space_3d', {}).get('camera_3d', {}).get('horizon_y_norm')}",
        f"- **2D P9 Plane**: `horizon_y={s3.get('plane_2d', {}).get('horizon_y')}` · "
        f"`sky={s3.get('plane_2d', {}).get('sky_band_y')}` · `ground={s3.get('plane_2d', {}).get('ground_band_y')}`",
        "",
        "## ④ 物体（Objects & 3D Topology）",
    ])
    for obj in (s4.get("entities") or []):
        lines.append(
            f"- `{_escape_md_inline(obj.get('cue', ''), 48)}` → `{obj.get('display_label')}` (`{obj.get('tier')}`, "
            f"sim={obj.get('similarity')}, role=`{obj.get('physical_role')}`, z_order={obj.get('z_order')}, "
            f"pos={obj.get('pos_3d')}, proj2d={obj.get('projected_2d_center')})"
        )

    lines.append("")
    lines.append("## ⑤ 物体造型与质感（Forms, Silhouettes & Material · 白模阶段）")
    for det in (s5.get("entity_forms") or []):
        pbr = det.get("pbr_material") or {}
        ent = det.get("texture_entropy") or {}
        anat = det.get("silhouette_geometry") or {}
        subj = det.get("subject_form") or {}
        widths = [z["width_ratio"] for z in (anat.get("vertical_6slices") or [])]
        lines.append(
            f"- `{_escape_md_inline(det.get('cue', ''), 48)}`: subject_node={subj.get('subject_node_id')} | "
            f"aspect={anat.get('aspect_wh')} | 6-slice widths={widths} | "
            f"rough={pbr.get('roughness')} metal_cal={pbr.get('metallic_calibrated')} | density=`{ent.get('detail_density')}`"
        )

    lines.append("")
    lines.append("## ⑥-A 光影（Lighting · 消费白模质感 · 先于色彩）")
    pm = s6a.get("selected_lighting_mode") or {}
    gb = s6a.get("greybox_form_profile") or {}
    lines.append(
        f"- **Greybox Profile**: mean_rough={gb.get('mean_roughness')} | max_emissive={gb.get('max_emissive')} | "
        f"high_detail_share={gb.get('high_detail_share')}"
    )
    lines.append(
        f"- **Selected P7 Mode (`lid={pm.get('source_island_lid')}`)**: luma={pm.get('mean_luma')} "
        f"(bounds={pm.get('luma_p02_p10_p50_p90_p99')}) | warm={pm.get('warm_cool_index')} | "
        f"sky={pm.get('sky_palette')} | ground={pm.get('ground_palette')} | scene={pm.get('scene_palette')}"
    )
    if s6a.get("alternative_lighting_modes"):
        lines.append(f"- **Alternative Peaks Preserved**: {len(s6a['alternative_lighting_modes'])} modes")

    lines.append("")
    lines.append("## ⑥-B 最终色彩范围（Final Color · 受光后评估 · 最后落定）")
    for co in (s6b.get("object_colors") or []):
        sel = co.get("selected_swatch") or {}
        lines.append(
            f"- `{_escape_md_inline(co.get('cue', ''), 48)}` ({co.get('physical_role')}): "
            f"albedo **`{sel.get('hex')}`** (LAB={sel.get('lab')}) → "
            f"lit_est **`{co.get('apparent_lit_hex')}`** (LAB={co.get('apparent_lit_lab')})"
        )
    toks = s6b.get("ui_design_tokens") or {}
    if toks:
        lines.append(
            f"- **UI OKLCH Tokens (`{toks.get('polarity')}`)**: bg=`{toks.get('bg_canvas')}` surface=`{toks.get('bg_surface')}` "
            f"text=`{toks.get('text_primary')}` accent=`{toks.get('accent_primary')}`"
        )
    lines.append("")
    return "\n".join(lines)
