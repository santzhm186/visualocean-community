"""Audit the serialized VisualOcean V4 manifests and report six hard gates."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from math import isclose

from build_manifest import (
    ACTIVE, FORK_STORIES, LENS_VALUES, MEDIA, MONTHLY_COUNTS, OUTPUT_DIR, PARENTS,
    PATHS, POOL_FIELDS, ROLES, TIERS, TRUNK_EVENTS, TRUNK_EVENT_IDS, phase, stage_month,
    summarize_manifest, write_json,
)


MEDIA_BANDS = dict(zip(MEDIA, (
    (90_000, 105_000), (17_000, 22_000), (11_500, 16_000), (7_500, 11_000), (5_500, 8_500),
), strict=True))
PERIODS = (
    ('cold', 1, 36, 36, 5_760),
    ('gender_trunks', 37, 87, 102, 38_280),
    ('split_2', 88, 96, 36, 18_000),
    ('split_3', 97, 108, 96, 52_800),
    ('split_4', 109, 120, 192, 115_200),
)
WINDOWS = (('full', 1, 120), ('fork', 88, 120), ('stage_10', 109, 120))


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f'{path.name} line {line_number}: {error}') from error


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def text_list(value):
    return isinstance(value, list) and bool(value) and all(map(nonempty_text, value))


def count_map(value, keys, total):
    return (isinstance(value, dict) and value.keys() == set(keys)
            and all(type(count) is int and count >= 0 for count in value.values())
            and sum(value.values()) == total)


def valid_quota(quota):
    if not isinstance(quota, dict) or quota.get('max_ratio') != 0.70:
        return False
    tags = quota.get('lens_tags')
    return (nonempty_text(quota.get('primary_lens')) and isinstance(tags, dict)
            and tags.keys() == LENS_VALUES.keys()
            and all(tags[axis] in values for axis, values in LENS_VALUES.items()))


def check_record(record, required, label, require):
    if not require(isinstance(record, dict) and required <= record.keys(), f'{label}: missing fields'):
        return False
    count = record['target_count']
    media = record['medium_counts']
    mix = record['reality_frame_mix']
    tiers = record['reality_tier_counts']
    month = record['global_month']
    anchors = record['expected_object_anchors']
    english_anchors = record['expected_object_anchors_en']
    return all((
        require(nonempty_text(record['asset_pool_id']), f'{label}: invalid asset pool ID'),
        require(text_list(record['shared_branches']), f'{label}: invalid shared branches'),
        require(type(month) is int and 1 <= month <= 120, f'{label}: invalid global month'),
        require(type(count) is int and count > 0, f'{label}: invalid target count'),
        require(record['role_bucket'] in ROLES, f'{label}: invalid role bucket'),
        require(valid_quota(record['temperament_lens_quota']), f'{label}: invalid lens quota'),
        require(nonempty_text(record['core_scene_summary']) and nonempty_text(record['clip_prompt_en']),
                f'{label}: empty scene summary or English prompt'),
        require(text_list(anchors) and text_list(english_anchors) and len(anchors) == len(english_anchors),
                f'{label}: missing or unpaired object anchors'),
        require(text_list(record['hard_exclude']), f'{label}: missing hard exclusions'),
        require(record['milestone_event'] is None or nonempty_text(record['milestone_event']),
                f'{label}: invalid milestone ID'),
        require(count_map(media, MEDIA, count), f'{label}: invalid medium counts')
        and require(isinstance(mix, dict) and mix.keys() == media.keys() and count > 0
                    and all(type(mix[key]) in (int, float) and 0 <= mix[key] <= 1
                            and isclose(mix[key], media[key] / count, rel_tol=0, abs_tol=1e-12)
                            for key in MEDIA), f'{label}: frame mix differs from counted media')
        and require(count_map(tiers, TIERS, count) and tiers[TIERS[0]] == media[MEDIA[0]],
                    f'{label}: tier counts differ from counted media'),
    ))


def coverage_gate(episodes, pools, summary, require):
    episode_fields = set(POOL_FIELDS) | {'episode_id', 'branch_id', 'parent_branch_id'}
    pool_fields = set(POOL_FIELDS) | {'episode_ids'}
    branch_month = Counter()
    episode_ids = set()
    for line, episode in enumerate(episodes, 1):
        label = f'episode_manifest.jsonl line {line}'
        if not check_record(episode, episode_fields, label, require):
            continue
        episode_id = episode['episode_id']
        branch, month = episode['branch_id'], episode['global_month']
        if require(nonempty_text(episode_id), f'{label}: invalid episode ID'):
            require(episode_id not in episode_ids, f'{label}: duplicate episode {episode_id}')
            episode_ids.add(episode_id)
        if not require(branch in ACTIVE[month], f'{label}: {branch} is inactive in month {month}'):
            continue
        require(episode['parent_branch_id'] == PARENTS[branch], f'{label}: incorrect parent')
        stage, within = stage_month(month)
        require(type(episode['stage']) is int and type(episode['month_in_stage']) is int
                and (episode['stage'], episode['month_in_stage']) == (stage, within)
                and episode['stage_month'] == f'{stage}-{within}'
                and episode['dev_phase'] == phase(month), f'{label}: incorrect stage or phase')
        branch_month[branch, month] += 1

    for line, pool in enumerate(pools, 1):
        label = f'unique_pools.jsonl line {line}'
        if check_record(pool, pool_fields, label, require):
            require(text_list(pool['episode_ids']), f'{label}: invalid episode references')

    expected = {(branch, month) for month, branches in ACTIVE.items() for branch in branches}
    require(branch_month.keys() == expected,
            f'Branch-month coverage differs: {len(expected - branch_month.keys())} missing, '
            f'{len(branch_month.keys() - expected)} unexpected')
    require(len(branch_month) == 462, f'Expected 462 branch-months, got {len(branch_month)}')
    for branch, month in branch_month:
        count = branch_month[branch, month]
        require(3 <= count <= 6, f'{branch} month {month}: expected 3–6 episodes, got {count}')
    breakdown = {}
    for name, first, last, expected_count, _ in PERIODS:
        count = sum(first <= month <= last for _, month in branch_month)
        require(count == expected_count, f'{name}: expected {expected_count} branch-months, got {count}')
        breakdown[name] = count
    require(isinstance(summary, dict), 'manifest_summary.json must be a JSON object')
    return {'branch_months': len(branch_month), 'branch_months_by_period': breakdown,
            'episode_count': len(episodes)}


def cold_gate(episodes, pools, summary, require):
    cold = [episode for episode in episodes if episode['global_month'] <= 36]
    cold_pools = [pool for pool in pools if pool['global_month'] <= 36]
    total = sum(row['target_count'] for row in cold)
    unique_total = sum(row['target_count'] for row in cold_pools)
    lived = sum(row['medium_counts'][MEDIA[0]] for row in cold)
    world = sum(row['reality_tier_counts'][TIERS[1]] for row in cold)
    pool_ids = {row['asset_pool_id'] for row in cold}
    require(total == unique_total == lived == 5_760 and world == 0,
            'Cold pool must contain exactly 5,760 unique lived-reality items and zero nested-world items')
    require(len(pool_ids) == len(cold) == len(cold_pools)
            and pool_ids == {row['asset_pool_id'] for row in cold_pools},
            'Each cold episode must have its own pool')
    for row in cold:
        require(row['branch_id'] == 'ROOT_COLD' and row['role_bucket'] == 'cold_physics',
                f"{row['episode_id']}: invalid cold branch or role")
    return {'items': total, 'unique_items': unique_total, 'lived_reality': lived,
            'world_within_world': world, 'pools': len(cold_pools)}


def index_episodes(episodes):
    by_branch = defaultdict(list)
    for row in episodes:
        by_branch[row['branch_id']].append(row)
    return by_branch


def volume_gate(episodes, pools, summary, require):
    monthly = Counter()
    impressions = sum(row['target_count'] for row in episodes)
    for row in episodes:
        monthly[row['branch_id'], row['global_month']] += row['target_count']
    for (branch, month), count in monthly.items():
        require(count == MONTHLY_COUNTS[month - 1], f'{branch} month {month}: incorrect monthly volume')
    require(impressions == 230_040, f'Expected 230,040 full-tree impressions, got {impressions:,}')
    periods = {}
    for name, first, last, _, expected in PERIODS:
        count = sum(count for (_, month), count in monthly.items() if first <= month <= last)
        require(count == expected, f'{name}: expected {expected:,} impressions, got {count:,}')
        periods[name] = count
    for branch in ('M_TRUNK', 'F_TRUNK'):
        total = sum(monthly[branch, month] for month in range(37, 88))
        require(total == 19_140, f'{branch}: expected 19,140 impressions, got {total:,}')
    character_items = {}
    for leaf, path in PATHS.items():
        counts = {month: count for (branch, month), count in monthly.items() if branch in path}
        require(counts.keys() == set(range(1, 121)), f'{leaf}: does not cover every month')
        total = sum(counts.values())
        require(total == 43_200, f'{leaf}: expected 43,200 items, got {total:,}')
        character_items[leaf] = total
    require(len(character_items) == 16, 'Expected 16 full trajectories')
    require(summary == summarize_manifest(episodes, pools), 'Summary differs from serialized records')
    return {'full_tree_impressions': impressions, 'impressions_by_period': periods,
            'items_by_character': character_items}


def dedup_gate(episodes, pools, summary, require):
    references = defaultdict(list)
    role_by_month = defaultdict(Counter)
    for episode in episodes:
        references[episode['asset_pool_id']].append(episode)
        role_by_month[episode['branch_id'], episode['global_month']][episode['role_bucket']] += (
            episode['target_count']
        )

    seen = set()
    for pool in pools:
        pool_id = pool['asset_pool_id']
        require(pool_id not in seen, f'Duplicate pool {pool_id}')
        seen.add(pool_id)
        members = references.get(pool_id, [])
        branches = ACTIVE[pool['global_month']] if pool['role_bucket'] == 'common_daily' else (
            members[0]['branch_id'] if members else '',
        )
        require(len(members) == len(branches) and {row['branch_id'] for row in members} == set(branches)
                and set(pool['shared_branches']) == set(branches)
                and len(pool['shared_branches']) == len(branches),
                f'{pool_id}: incorrect sharing or membership')
        require(Counter(pool['episode_ids']) == Counter(row['episode_id'] for row in members),
                f'{pool_id}: incorrect episode references')
        for row in members:
            require(all(pool[key] == row[key] for key in POOL_FIELDS),
                    f"{pool_id}: conflicting metadata on {row['episode_id']}")
    require(seen == references.keys(), 'Episode and unique pool IDs differ')

    for (branch, month), roles in role_by_month.items():
        total = roles.total()
        if month <= 36:
            continue
        if month <= 87:
            require(roles.keys() == {'common_daily', 'gender_consensus'}
                    and abs(roles['common_daily'] * 100 - 75 * total) <= 100,
                    f'{branch} month {month}: trunk common share differs from 75%')
            continue
        bands = {'common_daily': (36, 40), 'interest_tilt': (40, 45), 'cross_encounter': (16, 19)}
        require(roles.keys() == bands.keys(), f'{branch} month {month}: incorrect fork roles')
        for role, (low, high) in bands.items():
            require(low * total - 100 <= roles[role] * 100 <= high * total + 100,
                    f'{branch} month {month}: {role} outside {low}–{high}% with rounding allowance')

    total = sum(row['target_count'] for row in pools)
    require(total >= 141_000, f'Unique library has {total:,} items, minimum is 141,000')
    media = {medium: sum(row['medium_counts'][medium] for row in pools) for medium in MEDIA}
    for medium, (lower, upper) in MEDIA_BANDS.items():
        require(lower <= media[medium] <= upper,
                f'{medium}: {media[medium]:,} is outside {lower:,}–{upper:,}')
    unique_by_period = {}
    for name, first, last, _, _ in PERIODS:
        roles = Counter()
        for row in pools:
            if first <= row['global_month'] <= last:
                roles[row['role_bucket']] += row['target_count']
        unique_by_period[name] = dict(roles)
    return {'unique_pool_count': len(pools), 'unique_asset_count': total,
            'unique_medium_counts': media, 'unique_items_by_period_and_role': unique_by_period}


def percent(count, total):
    return round(100 * count / total, 4)


def matches_scene(row, scene):
    return (row['core_scene_summary'] == scene.summary and row['clip_prompt_en'] == scene.prompt
            and row['expected_object_anchors'] == list(scene.anchors_zh)
            and row['expected_object_anchors_en'] == list(scene.anchors_en))


def balance_gate(episodes, pools, summary, require):
    by_branch = index_episodes(episodes)
    trajectories = {}
    for leaf, path in PATHS.items():
        trajectory = [row for branch in path for row in by_branch[branch]]
        trajectories[leaf] = {}
        for window, first, last in WINDOWS:
            roles = Counter()
            poles = {axis: Counter() for axis in LENS_VALUES}
            world = 0
            for row in trajectory:
                if not first <= row['global_month'] <= last:
                    continue
                count = row['target_count']
                roles[row['role_bucket']] += count
                world += row['reality_tier_counts'][TIERS[1]]
                for axis, tag in row['temperament_lens_quota']['lens_tags'].items():
                    poles[axis][tag] += count
            total = roles.total()
            offset = roles['common_daily'] + roles['cross_encounter']
            require(100 * roles['interest_tilt'] <= 70 * total and 100 * offset >= 30 * total,
                    f'{leaf} {window}: interest/common-plus-cross split exceeds 70:30')
            if window != 'full':
                require(100 * world <= 60 * total, f'{leaf} {window}: world-within-world exceeds 60%')
            for axis, values in LENS_VALUES.items():
                for pole in values[1:]:
                    require(100 * poles[axis][pole] <= 70 * total,
                            f'{leaf} {window}: {axis}/{pole} exceeds 70%')
            trajectories[leaf][window] = {
                'items': total,
                'interest_tilt_percent': percent(roles['interest_tilt'], total),
                'common_daily_plus_cross_encounter_percent': percent(offset, total),
                'world_within_world_percent': percent(world, total),
                'lens_pole_percent': {axis: {pole: percent(poles[axis][pole], total) for pole in values[1:]}
                                      for axis, values in LENS_VALUES.items()},
            }
    return {'trajectories': trajectories}


def encounter_gate(episodes, pools, summary, require):
    by_branch = index_episodes(episodes)
    for branch in ('M_TRUNK', 'F_TRUNK'):
        milestones = [row for row in by_branch[branch]
                      if row['milestone_event'] and row['role_bucket'] == 'common_daily']
        events = Counter((row['global_month'], row['milestone_event']) for row in milestones)
        require(events == Counter(TRUNK_EVENT_IDS.items()), f'{branch}: missing or repeated trunk milestones')
        for row in milestones:
            scene = TRUNK_EVENTS.get(row['global_month'])
            require(scene is not None and matches_scene(row, scene),
                    f"{row['episode_id']}: trunk milestone scene differs from its source")

    stage_10 = {}
    for branch, story in FORK_STORIES.items():
        rows = by_branch[branch]
        cross = [row for row in rows if row['role_bucket'] == 'cross_encounter']
        milestones = [row for row in cross if row['milestone_event']]
        named = Counter((row['month_in_stage'], row['milestone_event']) for row in milestones)
        require(named == Counter((month, event) for month, (event, _) in story.encounters.items()),
                f'{branch}: missing or repeated authored cross-encounters')
        for row in milestones:
            encounter = story.encounters.get(row['month_in_stage'])
            require(encounter is not None and matches_scene(row, encounter[1]),
                    f"{row['episode_id']}: cross-encounter scene differs from its source")
        if branch not in PATHS:
            continue
        total = sum(row['target_count'] for row in rows)
        cross_items = sum(row['target_count'] for row in cross)
        distinct = len({row['episode_id'] for row in cross})
        require(distinct >= 3 and len({event for _, event in named}) >= 3,
                f'{branch}: Stage 10 requires three distinct authored cross-encounters')
        require(100 * cross_items >= 15 * total, f'{branch}: Stage 10 cross-encounter volume below 15%')
        origin = [row for row in rows if row['milestone_event'] == f'{branch.lower()}_origin']
        require(len(origin) == 1 and origin[0]['global_month'] == 109
                and origin[0]['role_bucket'] == 'interest_tilt' and matches_scene(origin[0], story.origin),
                f'{branch}: missing or incorrect Stage 10 origin')
        stage_10[branch] = {
            'distinct_cross_encounters': distinct,
            'authored_cross_encounters': len(named),
            'cross_encounter_items': cross_items,
            'cross_encounter_percent': percent(cross_items, total),
        }
    return {'stage_10_by_character': stage_10}


GATES = {
    'coverage_and_schema': coverage_gate,
    'cold_pool': cold_gate,
    'volume': volume_gate,
    'pool_sharing_and_media': dedup_gate,
    'trajectory_balance': balance_gate,
    'stage_10_cross_encounters': encounter_gate,
}


def audit(directory):
    results = {}
    inputs = None
    input_error = None
    try:
        inputs = (
            list(read_jsonl(directory / 'episode_manifest.jsonl')),
            list(read_jsonl(directory / 'unique_pools.jsonl')),
            json.loads((directory / 'manifest_summary.json').read_text(encoding='utf-8')),
        )
    except (OSError, ValueError) as error:
        input_error = str(error)
    for name, check in GATES.items():
        errors = []
        metrics = {}

        def require(condition, message):
            if not condition:
                errors.append(message)
            return condition

        if input_error:
            errors.append(input_error)
        elif name != 'coverage_and_schema' and not results['coverage_and_schema']['passed']:
            errors.append('Coverage and schema must pass before auditing record totals')
        else:
            metrics = check(*inputs, require)
        results[name] = {'passed': not errors, 'metrics': metrics, 'errors': errors}
    passed = sum(result['passed'] for result in results.values())
    return {'passed': passed == len(GATES), 'passed_gates': passed, 'total_gates': len(GATES),
            'gates': results}


def main():
    report = audit(OUTPUT_DIR)
    write_json(OUTPUT_DIR / 'audit_manifest_report.json', report)
    print(f"Manifest audit: {report['passed_gates']}/{report['total_gates']} gates passed")
    for name, gate in report['gates'].items():
        if not gate['passed']:
            print(f"  FAIL {name} ({len(gate['errors'])}): {gate['errors'][0]}")
    if report['passed']:
        gates = report['gates']
        cold = gates['cold_pool']['metrics']
        volume = gates['volume']['metrics']
        library = gates['pool_sharing_and_media']['metrics']
        encounters = gates['stage_10_cross_encounters']['metrics']['stage_10_by_character']
        print(f"{cold['items']:,} cold items, {len(volume['items_by_character'])} trajectories × 43,200, "
              f"{volume['full_tree_impressions']:,} impressions, {library['unique_asset_count']:,} unique items")
        print(f"Stage 10 minimum: {min(row['authored_cross_encounters'] for row in encounters.values())} "
              f"authored encounters, {min(row['cross_encounter_percent'] for row in encounters.values()):.2f}% "
              "cross-encounter volume")
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
