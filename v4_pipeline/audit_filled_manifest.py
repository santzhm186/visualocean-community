"""Audit the six V4 hard gates against the assignments recorded in SQLite."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import re
import sqlite3
from urllib.parse import unquote

from audit_manifest import WINDOWS, index_episodes, read_jsonl
from build_manifest import ACTIVE, LENS_VALUES, MEDIA, OUTPUT_DIR, PATHS, TIERS, write_json
from db import DB_PATH
from prefilter import LITERARY, LIVED, present_file


UNIQUE_TARGET = 148_605
MIN_UNIQUE = 141_000
COLD_TARGET = 5_760
CHARACTER_TARGET = 43_200
PRIVATE = re.compile(r"reading_vision|dialog_log|world_v2|world_v3|world80|imgcache", re.I)
GATES = (
    "unique_assigned_assets",
    "cold_pool",
    "trajectory_coverage",
    "trajectory_balance",
    "object_tags_coverage",
    "private_directory_contamination",
)


def percent(count, total):
    return 100 * count / total if total else None


def gate(metrics, errors):
    return {"passed": not errors, "metrics": metrics, "errors": errors}


def inspect_assignments(connection, pool_by_id):
    assignments = connection.execute("""
        SELECT p.asset_id, p.asset_pool_id, p.source_medium AS assigned_medium,
               a.asset_id AS existing_id, a.source_medium, a.reality_frame, a.prefilter_status,
               a.assigned_pool_id, a.sha256, a.local_path, a.source_ref, a.object_tags,
               a.gemini_status, a.gpt_status, a.final_review_status
          FROM pool_assignments AS p LEFT JOIN assets AS a ON a.asset_id = p.asset_id
         ORDER BY p.asset_id
    """).fetchall()
    pointer_only = connection.execute("""
        SELECT a.asset_id, a.local_path, a.source_ref
          FROM assets AS a LEFT JOIN pool_assignments AS p ON p.asset_id = a.asset_id
         WHERE a.assigned_pool_id IS NOT NULL AND p.asset_id IS NULL
    """).fetchall()

    by_pool = defaultdict(list)
    clean = []
    missing = set()
    invalid = []
    for row in assignments:
        asset_id = row["asset_id"]
        pool_id = row["asset_pool_id"]
        by_pool[pool_id].append(row)
        medium = row["source_medium"]
        reasons = []
        if row["existing_id"] is None:
            reasons.append("asset row missing")
            missing.add(asset_id)
        else:
            if row["prefilter_status"] != "kept":
                reasons.append("asset failed prefilter")
            if row["assigned_pool_id"] != pool_id or row["assigned_medium"] != medium:
                reasons.append("assignment and asset rows disagree")
            if row["reality_frame"] != (TIERS[0] if medium == LIVED else TIERS[1]):
                reasons.append("asset reality tier disagrees with its medium")
            if not present_file(row["local_path"]):
                missing.add(asset_id)
                reasons.append("file missing or empty")
            if not (row["sha256"] or "").strip():
                reasons.append("SHA-256 missing")
        if pool_id not in pool_by_id or medium not in MEDIA:
            reasons.append("unknown pool or medium")
        if reasons:
            invalid.append({"asset_id": asset_id, "asset_pool_id": pool_id, "reasons": reasons})
        else:
            clean.append(row)
    return assignments, pointer_only, by_pool, clean, missing, invalid


def duplicates(values):
    return {value: count for value, count in Counter(values).items() if count > 1}


def asset_sha(row):
    return (row["sha256"] or "").strip().lower()


def volume_gate(pool_by_id, rows, clean, pointer_only, invalid):
    by_pool_medium = Counter((row["asset_pool_id"], row["source_medium"]) for row in clean)
    actual_counts = Counter((row["asset_pool_id"], row["source_medium"]) for row in rows)
    duplicate_ids = duplicates(row["asset_id"] for row in rows)
    duplicate_hashes = duplicates(digest for row in rows if (digest := asset_sha(row)))
    unique = len({asset_sha(row) for row in clean})
    deficits, overfills = [], []
    for pool_id, pool in pool_by_id.items():
        for medium, quota in pool["medium_counts"].items():
            filled = by_pool_medium[pool_id, medium]
            actual = actual_counts[pool_id, medium]
            if filled < quota:
                deficits.append({"asset_pool_id": pool_id, "source_medium": medium,
                                 "target": quota, "filled": filled, "deficit": quota - filled})
            if actual > quota:
                overfills.append({"asset_pool_id": pool_id, "source_medium": medium,
                                  "target": quota, "assigned": actual, "excess": actual - quota})
    errors = []
    if unique < MIN_UNIQUE:
        errors.append(f"Expected at least {MIN_UNIQUE:,} unique clean assets, found {unique:,}")
    if len(pool_by_id) != 1_401 or sum(pool["target_count"] for pool in pool_by_id.values()) != UNIQUE_TARGET:
        errors.append(f"Expected 1,401 unique pools and {UNIQUE_TARGET:,} total slots")
    if invalid or pointer_only:
        errors.append(f"{len(invalid)} invalid and {len(pointer_only)} pointer-only assignments")
    if duplicate_ids or duplicate_hashes:
        errors.append(f"{len(duplicate_ids)} duplicated asset IDs and {len(duplicate_hashes)} duplicated SHA-256s")
    if overfills:
        errors.append(f"{len(overfills)} pool-medium quotas exceeded")
    return gate({
        "unique_assigned_clean": unique, "target": UNIQUE_TARGET, "minimum": MIN_UNIQUE,
        "fill_percentage": percent(unique, UNIQUE_TARGET), "assignment_rows": len(rows),
        "deficits": deficits, "overfills": overfills, "invalid_assignments": invalid,
        "pointer_only_asset_ids": [row["asset_id"] for row in pointer_only],
        "duplicate_asset_ids": duplicate_ids, "duplicate_sha256": duplicate_hashes,
    }, errors)


def cold_gate(pool_by_id, by_pool, missing):
    pools = [pool for pool in pool_by_id.values() if pool["global_month"] <= 36]
    rows = [row for pool in pools for row in by_pool[pool["asset_pool_id"]]]
    ids = [row["asset_id"] for row in rows]
    shas = [asset_sha(row) for row in rows]
    duplicate_ids = duplicates(ids)
    duplicate_hashes = duplicates(digest for digest in shas if digest)
    missing_ids = sorted(set(ids) & missing)
    lived = sum(row["source_medium"] == LIVED for row in rows)
    world = sum(row["reality_frame"] == TIERS[1] for row in rows)
    quota_mismatches = [
        pool["asset_pool_id"] for pool in pools
        if len(by_pool[pool["asset_pool_id"]]) != pool["target_count"]
    ]
    errors = []
    if len(rows) != COLD_TARGET or len(set(ids)) != COLD_TARGET or lived != COLD_TARGET or world:
        errors.append(f"Cold pools require exactly {COLD_TARGET:,} unique lived-reality assets and zero nested-world assets")
    if missing_ids or duplicate_ids or duplicate_hashes or "" in shas:
        errors.append("Cold pools include missing files, missing SHA-256s, or duplicate IDs or SHA-256s")
    if quota_mismatches:
        errors.append(f"{len(quota_mismatches)} cold pools differ from their serialized quotas")
    return gate({
        "pools": len(pools), "target": COLD_TARGET, "rows": len(rows), "unique_asset_ids": len(set(ids)),
        "lived_reality": lived, "world_within_world": world,
        "world_within_world_percentage": percent(world, len(rows)), "missing_files": missing_ids,
        "duplicate_asset_ids": duplicate_ids, "duplicate_sha256": duplicate_hashes,
        "missing_sha256": shas.count(""), "quota_mismatches": quota_mismatches,
    }, errors)


def trajectory_gates(episodes, pool_by_id, clean):
    clean_counts = Counter(row["asset_pool_id"] for row in clean)
    clean_world = Counter(row["asset_pool_id"] for row in clean if row["reality_frame"] == TIERS[1])
    by_branch = index_episodes(episodes)
    observed = {(row["branch_id"], row["global_month"]) for row in episodes}
    expected = {(branch, month) for month, branches in ACTIVE.items() for branch in branches}
    uncovered = {(row["branch_id"], row["global_month"]) for row in episodes
                 if not clean_counts[row["asset_pool_id"]]}
    episode_ids = Counter(row["episode_id"] for row in episodes)
    references = defaultdict(list)
    for row in episodes:
        references[row["asset_pool_id"]].append(row)
    coverage_errors = []
    if observed != expected or len(observed) != 462:
        coverage_errors.append(f"Expected 462 branch-months, found {len(observed)}")
    if any(count != 1 for count in episode_ids.values()) or references.keys() != pool_by_id.keys():
        coverage_errors.append("Episode IDs or referenced pool IDs disagree with the unique pool manifest")
    for pool_id, pool in pool_by_id.items():
        members = references[pool_id]
        if (Counter(pool["episode_ids"]) != Counter(row["episode_id"] for row in members)
                or any(row["global_month"] != pool["global_month"]
                       or row["role_bucket"] != pool["role_bucket"]
                       or row["temperament_lens_quota"] != pool["temperament_lens_quota"]
                       for row in members)):
            coverage_errors.append(f"{pool_id}: conflicting episode membership or metadata")

    coverage, balance, balance_errors = {}, {}, []
    for character, path in PATHS.items():
        trajectory = [row for branch in path for row in by_branch[branch]]
        pools = {row["asset_pool_id"] for row in trajectory}
        empty = sorted(pool_id for pool_id in pools if clean_counts[pool_id] == 0)
        items = sum(clean_counts[pool_id] for pool_id in pools)
        months = {row["global_month"] for row in trajectory}
        if months != set(range(1, 121)) or not pools or empty:
            coverage_errors.append(f"{character}: incomplete trajectory or {len(empty)} empty pools")
        if abs(items - CHARACTER_TARGET) * 100 > CHARACTER_TARGET:
            coverage_errors.append(f"{character}: {items:,} items outside ±1% of {CHARACTER_TARGET:,}")
        coverage[character] = {
            "months": len(months), "target": CHARACTER_TARGET, "items": items,
            "covered_pools": len(pools) - len(empty), "total_pools": len(pools),
            "pool_coverage_percent": percent(len(pools) - len(empty), len(pools)), "empty_pools": empty,
        }
        balance[character] = {}
        for window, start, end in WINDOWS:
            roles = Counter()
            poles = {axis: Counter() for axis in LENS_VALUES}
            world = 0
            seen_pools = set()
            for row in trajectory:
                pool_id = row["asset_pool_id"]
                if not start <= row["global_month"] <= end or pool_id in seen_pools:
                    continue
                seen_pools.add(pool_id)
                count = clean_counts[pool_id]
                roles[row["role_bucket"]] += count
                world += clean_world[pool_id]
                for axis, tag in row["temperament_lens_quota"]["lens_tags"].items():
                    poles[axis][tag] += count
            total = roles.total()
            offset = roles["common_daily"] + roles["cross_encounter"]
            if not total:
                balance_errors.append(f"{character} {window}: no actual assets")
            elif 100 * roles["interest_tilt"] > 70 * total or 100 * offset < 30 * total:
                balance_errors.append(f"{character} {window}: interest/common-plus-cross split exceeds 70:30")
            world_limit = 70 if window == "full" else 60
            if 100 * world > world_limit * total:
                balance_errors.append(f"{character} {window}: world-within-world exceeds {world_limit}%")
            for axis, values in LENS_VALUES.items():
                for pole in values[1:]:
                    if 100 * poles[axis][pole] > 70 * total:
                        balance_errors.append(f"{character} {window}: {axis}/{pole} exceeds 70%")
            balance[character][window] = {
                "items": total, "roles": dict(roles),
                "interest_tilt_percent": percent(roles["interest_tilt"], total),
                "common_daily_plus_cross_encounter_percent": percent(offset, total),
                "world_within_world_percent": percent(world, total),
                "lens_pole_percent": {
                    axis: {pole: percent(poles[axis][pole], total) for pole in values[1:]}
                    for axis, values in LENS_VALUES.items()
                },
            }
    if len(coverage) != 16:
        coverage_errors.append(f"Expected 16 character trajectories, found {len(coverage)}")
    return (
        gate({"branch_months": len(observed), "covered_branch_months": len(observed - uncovered),
              "trajectories": coverage}, coverage_errors),
        gate({"trajectories": balance}, balance_errors),
    )


def tags_gate(rows):
    visual = [row for row in rows if row["existing_id"] is not None and row["source_medium"] != LITERARY]
    tagged = 0
    missing = []
    for row in visual:
        try:
            tags = json.loads(row["object_tags"] or "[]")
        except (ValueError, TypeError):
            tags = []
        if isinstance(tags, list) and any(
            isinstance(tag, str) and 0 < len(tag.strip()) <= 100 and any(char.isalnum() for char in tag)
            for tag in tags
        ):
            tagged += 1
        else:
            missing.append(row["asset_id"])
    errors = [] if visual and 100 * tagged >= 95 * len(visual) else ["Visual object tag coverage is below 95%"]
    return gate({
        "tagged_visuals": tagged, "assigned_visuals": len(visual),
        "coverage_percent": percent(tagged, len(visual)), "without_tags": missing,
    }, errors)


def private_gate(rows, pointer_only):
    matches = []
    for group in (rows, pointer_only):
        for row in group:
            for field in ("local_path", "source_ref"):
                value = unquote(row[field] or "")
                match = PRIVATE.search(value)
                if match:
                    matches.append({"asset_id": row["asset_id"], "field": field, "marker": match.group()})
    errors = [f"{len(matches)} private path or source-reference matches"] if matches else []
    return gate({"matches": matches}, errors)


def approval_gate(rows):
    by_final = Counter((row["final_review_status"] or "missing") for row in rows)
    by_pair = Counter((row["gemini_status"] or "missing", row["gpt_status"] or "missing") for row in rows)
    non_approved = [
        {"asset_id": row["asset_id"], "gemini_status": row["gemini_status"],
         "gpt_status": row["gpt_status"], "final_review_status": row["final_review_status"]}
        for row in rows
        if row["final_review_status"] != "approved"
        or row["gemini_status"] != "pass"
        or row["gpt_status"] != "pass"
    ]
    approved = len(rows) - len(non_approved)
    errors = []
    if len(rows) != UNIQUE_TARGET or non_approved:
        errors.append(
            f"Require 100% both-approved ({UNIQUE_TARGET:,}), found {approved:,}/{len(rows):,} approved "
            f"({len(non_approved):,} non-approved)"
        )
    return gate({
        "approved": approved,
        "total": len(rows),
        "approved_percent": percent(approved, len(rows)),
        "by_final_review_status": dict(by_final),
        "by_model_pair": {f"{g}|{s}": c for (g, s), c in by_pair.items()},
        "non_approved_count": len(non_approved),
        "non_approved_sample": non_approved[:25],
    }, errors)


def audit(directory, database, *, require_all_approved: bool = False):
    active_gates = (*GATES, "dual_review_100pct_approved") if require_all_approved else GATES
    try:
        episodes = list(read_jsonl(directory / "episode_manifest.jsonl"))
        pools = list(read_jsonl(directory / "unique_pools.jsonl"))
        pool_by_id = {pool["asset_pool_id"]: pool for pool in pools}
        if len(pool_by_id) != len(pools):
            raise ValueError("Duplicate pool IDs in unique_pools.jsonl")
        uri = database.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=60)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("BEGIN")
            rows, pointer_only, by_pool, clean, missing, invalid = inspect_assignments(connection, pool_by_id)
        coverage, balance = trajectory_gates(episodes, pool_by_id, clean)
        gate_vals = [
            volume_gate(pool_by_id, rows, clean, pointer_only, invalid),
            cold_gate(pool_by_id, by_pool, missing),
            coverage,
            balance,
            tags_gate(rows),
            private_gate(rows, pointer_only),
        ]
        if require_all_approved:
            gate_vals.append(approval_gate(rows))
        results = dict(zip(active_gates, gate_vals, strict=True))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        results = {name: gate({}, [f"Audit input error: {error}"]) for name in active_gates}
    passed = sum(result["passed"] for result in results.values())
    return {"passed": passed == len(active_gates), "passed_gates": passed, "total_gates": len(active_gates), "gates": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all-approved", action="store_true",
                        help="Enable 7th hard gate requiring 100.00% Gemini+GPT both-approved assets.")
    args = parser.parse_args()
    report = audit(OUTPUT_DIR, DB_PATH, require_all_approved=args.require_all_approved)
    write_json(OUTPUT_DIR / "audit_filled_report.json", report)
    print(f"Filled manifest audit: {report['passed_gates']}/{report['total_gates']} gates passed")
    for name, result in report["gates"].items():
        if not result["passed"]:
            print(f"  FAIL {name} ({len(result['errors'])}): {result['errors'][0]}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
