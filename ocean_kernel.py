"""Label-free memory and selection dynamics on an arbitrary unit sphere.

Observations drive the clock. Probes are read-only unless they write a landing
or choice back. A lineage ID is shared by its heat-sieve copies, ring edges,
fatigue, and archive. An observation ID identifies one raw vector everywhere.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain
from math import exp, expm1, log1p, sqrt

import numpy as np


@dataclass(frozen=True)
class KernelParams:
    forgetting_rate: float = 0.17
    sieve_multiplier: float = 4.0
    caps: tuple = (16, 32, 64, None)
    fold_stride: int = 3
    fold_heat: float = 0.88
    sink_heat: float = 0.23
    representative_cap: int = 24
    background_cap: int = 512
    background_k: int = 15
    cloud_top_m: int = 3
    merge_raw: float = 0.25
    merge_overlap: float = -0.085
    overlap_threshold: float = 0.030
    raw_threshold: float = 0.25
    size_bonus: float = 0.030
    mass_thresholds: tuple = (2, 2, 2, 2)
    activity_thresholds: tuple = (0.55, 0.43, 0.34, 0.20)
    cold_heat: float = 0.46
    fatigue_recovery: float = 0.94
    fatigue_gain: float = 0.59
    fatigue_kappa: tuple = (1.0, 0.85, 0.65, 0.20)
    deep_kappa: float = 4.5
    ring_window: int = 3
    ring_decay: float = 0.014
    ring_gain: float = 0.88
    core_gain: float = 0.85
    repulsion_gain: float = 0.39
    plateau_margin: float = 0.060
    path_step: float = 0.088
    path_noise: float = 0.008
    momentum: float = 0.60
    feedback: float = 1.92
    leak: float = 0.37
    hill_knee: float = 0.32
    inhibition: float = 1.7
    ode_step: float = 0.205
    ode_noise: float = 0.0040
    drive_gain: float = 0.165
    residual_gain: float = 0.24
    pulse_steps: int = 22
    active_level: float = 0.57
    quiet_level: float = 0.14
    stable_steps: int = 10
    temporal_fatigue_gain: float = 1.23
    temporal_fatigue_recovery: float = 0.38
    temporal_fatigue_strength: float = 1.06
    cold_merge_raw: float = 0.55
    deep_l0_activity_boost: float = 0.35
    ring_depth_weights: tuple = (0.035, 0.85, 1.10, 1.20)
    temporal_activity_gain: float = 0.18
    merge_log_tail: float = 25.75
    probe_log_tail: float = 19.87
    choice_fatigue_gain: float = 46.0
    fork_rival_gain: float = 80.0


# Raw cosine floors guard against near-orthogonal matches. The ranges cover multiple
# cooling climates, force balances, and Hill barriers, with positive leak in
# every draw. Noise is a bounded rate perturbation, and path noise is RMS per
# sphere step, independent of embedding dimension.
PARAMETER_RANGES = {
    "forgetting_rate": (0.10, 0.25), "sieve_multiplier": (3.3, 5.2),
    "fold_heat": (0.75, 1.0), "sink_heat": (0.15, 0.32),
    "merge_raw": (0.22, 0.28), "merge_overlap": (-0.12, -0.055),
    "overlap_threshold": (0.005, 0.055), "raw_threshold": (0.22, 0.28),
    "size_bonus": (0.015, 0.045), "cold_heat": (0.34, 0.60),
    "fatigue_recovery": (0.91, 0.97), "fatigue_gain": (0.46, 0.76),
    "deep_kappa": (3.1, 6.5), "ring_decay": (0.006, 0.023),
    "ring_gain": (0.58, 1.19), "core_gain": (0.62, 1.10),
    "repulsion_gain": (0.24, 0.54), "plateau_margin": (0.045, 0.085),
    "path_step": (0.071, 0.105), "path_noise": (0.004, 0.012),
    "momentum": (0.46, 0.72), "feedback": (1.70, 2.15),
    "leak": (0.28, 0.45), "hill_knee": (0.26, 0.36),
    "inhibition": (1.05, 2.35), "ode_step": (0.17, 0.24),
    "ode_noise": (0.0025, 0.0055), "drive_gain": (0.13, 0.20),
    "residual_gain": (0.14, 0.32), "temporal_fatigue_gain": (1.03, 1.42),
    "temporal_fatigue_recovery": (0.24, 0.52),
    "temporal_fatigue_strength": (0.90, 1.24),
    "deep_l0_activity_boost": (0.20, 0.50), "temporal_activity_gain": (0.07, 0.29),
    "merge_log_tail": (24.4, 29.1), "probe_log_tail": (17.3, 23.1),
    "choice_fatigue_gain": (42.0, 50.0),
    "fork_rival_gain": (60.0, 100.0),
}

_LOCAL_SCALE_MIN_OBSERVATIONS = 8


def sample_params(rng, n_draws):
    """Return independent draws from the preset ranges in PARAMETER_RANGES."""
    if n_draws < 1:
        raise ValueError("n_draws must be positive")
    columns = {name: rng.uniform(*bounds, size=n_draws) for name, bounds in PARAMETER_RANGES.items()}
    return [KernelParams(**{name: values[i] for name, values in columns.items()}) for i in range(n_draws)]


def normalize(vector):
    """Normalize a vector; the origin remains the origin for tangent forces."""
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-14 else np.zeros_like(vector)


def tangent(x, target):
    """Unit tangent at x directed toward target (zero at a singularity)."""
    return normalize(target - float(target @ x) * x)


def _angle(a, b):
    return 2.0 * float(np.arcsin(min(1.0, 0.5 * np.linalg.norm(a - b))))


@dataclass
class Island:
    island_id: int
    points: list[np.ndarray]
    obs_ids: list[str]
    center: np.ndarray
    contact_count: int
    heat: float
    fatigue: float
    last_step: int
    created_step: int
    # Only points that have yet to be sent through the next sieve.
    _pending: list[tuple[str, np.ndarray]] = field(default_factory=list, repr=False)
    _sum: np.ndarray = field(default=None, repr=False)

    @property
    def lineage_id(self):
        return self.island_id

    def _append(self, items, limit):
        for obs_id, point in items:
            self.points.append(point)
            self.obs_ids.append(obs_id)
            self._sum += point
        if limit is not None and len(self.points) > limit:
            drop = len(self.points) - limit
            self._sum -= np.sum(self.points[:drop], axis=0)
            del self.points[:drop]
            del self.obs_ids[:drop]
        self.center = normalize(self._sum)
        if not self.center.any():
            self.center = self.points[-1]


@dataclass(frozen=True)
class IslandHit:
    layer: int
    island: Island
    raw_similarity: float
    local_similarity: float
    overlap: float
    activity: float
    heat: float
    fatigue: float

    @property
    def lineage_id(self):
        return self.island.island_id


@dataclass
class _CloudGroup:
    indices: np.ndarray
    points: np.ndarray
    counts: np.ndarray


@dataclass
class _LayerView:
    islands: tuple[Island, ...]
    groups: list[_CloudGroup]
    density: np.ndarray
    mass: np.ndarray
    size_bonus: np.ndarray
    heat: np.ndarray
    fatigue: np.ndarray


class MemoryOcean:
    """Three heat sieves, plus an unbounded write-through raw archive.

    Layer 3 journals raw arrivals immediately; a lineage becomes probe-visible
    there after material reaches it through all sieves. Its dormant activity
    and mass use settled depth. Raw points remain searchable for provenance
    even before settlement. Sieve batches are delivered exactly once, including
    when a partly folded island sinks or an archived echo wakes.
    """

    def __init__(self, d, params=None, *, use_local_scale=True):
        if d < 2:
            raise ValueError("d must be at least 2")
        self.d = d
        self.params = params if params is not None else KernelParams()
        p = self.params
        # A spherical-cap bound gives a conservative cosine guard in small
        # dimensions. Its contribution vanishes into the raw floor as d grows.
        self._merge_floor = max(p.merge_raw, sqrt(-expm1(-2.0 * p.merge_log_tail / (d - 1))))
        self._probe_floor = max(p.raw_threshold, sqrt(-expm1(-2.0 * p.probe_log_tail / (d - 1))))
        self.use_local_scale = use_local_scale
        self.layers: tuple[dict[int, Island], ...] = ({}, {}, {}, {})
        self.ring_edges: dict[tuple[int, int], float] = {}
        self.step = -1
        self._next_lineage = 0
        self._next_obs = 0
        self._obs_ids: set[str] = set()
        self._fatigue: dict[int, float] = {}
        self._depth: tuple[dict[int, int], ...] = ({}, {}, {}, {})
        self._recent = deque(maxlen=max(0, self.params.ring_window - 1))
        self._background = deque(maxlen=self.params.background_cap)
        self._invalidate()

    def _invalidate(self):
        self._views = {}
        self._bg_matrix = None
        self._raw_matrix = None
        self._ring_adjacency = None
        self._effective_hits = {}

    def clone(self):
        """Independent snapshot, including the observation clock and provenance."""
        clone = deepcopy(self, {id(self._views): {}, id(self._ring_adjacency): self._ring_adjacency,
                                id(self._effective_hits): {}})
        clone._invalidate()
        return clone

    def _unit(self, vector):
        x = np.asarray(vector, dtype=float)
        if x.shape != (self.d,) or not np.isfinite(x).all():
            raise ValueError(f"expected a finite vector with shape ({self.d},)")
        result = normalize(x)
        if not result.any():
            raise ValueError("expected a nonzero vector")
        return result

    def _cool_to(self, step):
        if step < self.step:
            raise ValueError("observation steps must be nondecreasing")
        elapsed = step - max(0, self.step)
        self.step = step
        if not elapsed:
            return
        p = self.params
        for layer in range(3):
            cooling = exp(-p.forgetting_rate * elapsed / p.sieve_multiplier ** layer)
            for island in self.layers[layer].values():
                island.heat *= cooling
        recovery = p.fatigue_recovery ** elapsed
        for lineage in self._fatigue:
            self._fatigue[lineage] *= recovery
        for islands in self.layers:
            for lineage, island in islands.items():
                island.fatigue = self._fatigue[lineage]
        decay = exp(-p.ring_decay * elapsed)
        self.ring_edges = {edge: w * decay for edge, w in self.ring_edges.items() if w * decay > 1e-5}

    def advance(self, step=None):
        """Advance the clock without introducing an observation."""
        self._cool_to(self.step + 1 if step is None else step)
        self._enforce_sieves()
        self._invalidate()

    def _bg_values(self, x, obs_id=None):
        if not self._background:
            return np.empty(0)
        if self._bg_matrix is None:
            self._bg_matrix = np.stack([x for _, _, x in self._background])
        values = np.einsum("ij,j->i", self._bg_matrix, x)
        if obs_id is not None:
            own = next((i for i, (oid, _, _) in enumerate(self._background) if oid == obs_id), -1)
        else:
            best = int(values.argmax())
            own = best if values[best] >= 1.0 - 1e-12 else -1
        return np.delete(values, own) if own >= 0 else values

    def _density(self, x, obs_id=None):
        values = self._bg_values(x, obs_id)
        if not len(values):
            return 0.0
        k = min(self.params.background_k, len(values))
        return float(np.partition(values, -k)[-k:].mean())

    def _new_island(self, layer, lineage):
        island = Island(lineage, [], [], np.zeros(self.d), self._depth[layer].get(lineage, 0),
                        0.0, self._fatigue[lineage], self.step, self.step, _sum=np.zeros(self.d))
        self.layers[layer][lineage] = island
        return island

    def _view(self, layer):
        if layer in self._views:
            return self._views[layer]
        p = self.params
        islands = tuple(i for i in self.layers[layer].values() if i.points and (layer < 3 or
                        self._depth[3].get(i.island_id, 0)))
        mass = np.array([i.contact_count if layer < 3 else self._depth[3][i.island_id] for i in islands])
        sizes = np.log1p(mass)
        groups = []
        if islands:
            counts = [len(i.points) for i in islands]
            buckets = {}
            for index, n in enumerate(counts):
                bucket = 0 if max(counts) <= 32 else (n - 1).bit_length()
                buckets.setdefault(bucket, []).append(index)
            for indices in buckets.values():
                lengths = np.array([counts[i] for i in indices])
                cloud = np.zeros((len(indices), int(lengths.max()), self.d))
                for row, i in enumerate(indices):
                    cloud[row, :counts[i]] = islands[i].points
                groups.append(_CloudGroup(np.asarray(indices), cloud, lengths))
        density = (np.array([self._density(i.center) for i in islands]) if
                   self._has_local_scale() else np.zeros(len(islands)))
        heat = np.array([i.heat for i in islands]) if layer < 3 else p.cold_heat * sizes
        view = _LayerView(islands, groups, density, mass, p.size_bonus * sizes, heat,
                          np.array([i.fatigue for i in islands]))
        self._views[layer] = view
        return view

    def _calibration(self, x, obs_id=None):
        if not self.use_local_scale:
            return 0.0
        if self._has_local_scale():
            return self._density(x, obs_id)
        values = self._bg_values(x, obs_id)
        return float(np.median(values)) if len(values) else 0.0

    def _has_local_scale(self):
        return self.use_local_scale and len(self._background) >= _LOCAL_SCALE_MIN_OBSERVATIONS

    def _raw_similarities(self, x, view):
        raw = np.empty(len(view.islands))
        for g in view.groups:
            dots = np.einsum("ipd,d->ip", g.points, x)
            m = min(self.params.cloud_top_m, dots.shape[1])
            if len(dots) == 1 and g.counts[0] == dots.shape[1]:
                raw[g.indices[0]] = np.partition(dots[0], -m)[-m:].mean()
                continue
            pads = np.arange(dots.shape[1]) >= g.counts[:, None]
            dots[pads] = -np.inf
            top = np.partition(dots, -m, axis=1)[:, -m:]
            top[~np.isfinite(top)] = 0.0
            raw[g.indices] = top.sum(axis=1) / np.minimum(m, g.counts)
        return raw

    def _geometry(self, x, view, calibration):
        raw = self._raw_similarities(x, view)
        local = raw
        if self.use_local_scale:
            local = (2.0 * raw - calibration - view.density if self._has_local_scale()
                     else raw - calibration)
        return raw, local, local + view.size_bonus

    def _merge_match(self, x, calibration, layer):
        view = self._view(layer)
        if not view.islands:
            return None
        raw, _, overlap = self._geometry(x, view, calibration)
        p = self.params
        raw_floor = self._merge_floor if self._has_local_scale() else max(self._merge_floor, p.cold_merge_raw)
        eligible = np.flatnonzero((raw >= raw_floor) & (overlap >= p.merge_overlap))
        return view.islands[eligible[overlap[eligible].argmax()]] if eligible.size else None

    def _send(self, layer, lineage, items):
        if not items:
            return
        depth = self._depth[layer]
        depth[lineage] = depth.get(lineage, 0) + len(items)
        if layer == 3:
            # The archive already holds these exact raw observations.
            self.layers[3][lineage].last_step = self.step
            return
        island = self.layers[layer].get(lineage) or self._new_island(layer, lineage)
        island._append(items, self.params.representative_cap)
        island._pending.extend(items)
        island.contact_count = depth[lineage]
        island.last_step = self.step
        island.heat += len(items)

    def _enforce_sieves(self):
        p = self.params
        for layer in range(3):
            islands = self.layers[layer]
            for lineage, island in tuple(islands.items()):
                if island.heat >= p.fold_heat:
                    n = len(island._pending) // p.fold_stride * p.fold_stride
                    if n:
                        self._send(layer + 1, lineage, island._pending[:n])
                        del island._pending[:n]
                if island.heat < p.sink_heat:
                    self._send(layer + 1, lineage, islands.pop(lineage)._pending)
            cap = p.caps[layer]
            if cap is not None and len(islands) > cap:
                coldest = sorted(islands.values(), key=lambda i: (i.heat, i.last_step, i.island_id))
                for island in coldest[:len(islands) - cap]:
                    self._send(layer + 1, island.island_id, islands.pop(island.island_id)._pending)

    def _reinforce(self, a, b, weight):
        if a != b:
            edge = (min(a, b), max(a, b))
            self.ring_edges[edge] = self.ring_edges.get(edge, 0.0) + weight

    def _wake(self, lineage):
        archive = self.layers[3].get(lineage)
        if archive is None or lineage not in self._depth[3]:
            return False
        shell = self.layers[0].get(lineage)
        if shell is None:
            shell = self._new_island(0, lineage)
            cap = self.params.representative_cap
            shell._append(zip(archive.obs_ids[-cap:], archive.points[-cap:]), cap)
        shell.heat = max(shell.heat, 1.0 + self.params.cold_heat * log1p(self._depth[3][lineage]))
        shell.last_step = self.step
        return True

    def wake_from_cold_pool(self, lineage_id):
        """Reheat an archived echo without manufacturing an additional contact."""
        if not self._wake(lineage_id):
            return False
        self._enforce_sieves()
        self._invalidate()
        return True

    def observe(self, x, obs_id=None, step=None):
        """Record one raw observation, returning its unsupervised lineage ID."""
        return self._observe(self._unit(x), obs_id, step)

    def _observe(self, x, obs_id=None, step=None, *, routed=None, wake=(), visited=(), choice=False):
        if obs_id is None:
            obs_id = f"observation-{self._next_obs}"
            while obs_id in self._obs_ids:
                self._next_obs += 1
                obs_id = f"observation-{self._next_obs}"
            self._next_obs += 1
        elif not isinstance(obs_id, str) or obs_id in self._obs_ids:
            raise ValueError("obs_id must be a unique string")
        self._cool_to(self.step + 1 if step is None else step)
        self._enforce_sieves()
        self._invalidate()
        if routed is None:
            calibration = self._calibration(x)
            matched = next((i for layer in range(4) if (i := self._merge_match(x, calibration, layer))
                            is not None), None)
            if matched is None:
                routed = self._next_lineage
                self._next_lineage += 1
                self._fatigue[routed] = 0.0
            else:
                routed = matched.island_id
        for lineage in wake:
            self._wake(lineage)
        archive = self.layers[3].get(routed) or self._new_island(3, routed)
        x.setflags(write=False)
        items = [(obs_id, x)]
        archive._append(items, None)
        archive.contact_count += 1
        archive.last_step = self.step
        self._obs_ids.add(obs_id)
        self._send(0, routed, items)
        for lag, previous in enumerate(reversed(self._recent), 1):
            self._reinforce(previous, routed, 1.0 / lag)
        self._recent.append(routed)
        for a, b in zip(visited, visited[1:]):
            self._reinforce(a, b, 0.5)
        self._fatigue[routed] += self.params.fatigue_gain
        if choice:
            p = self.params
            # A win each step approaches this extra fatigue load at equilibrium.
            self._fatigue[routed] += p.choice_fatigue_gain * (1.0 - p.fatigue_recovery)
        for layer in self.layers:
            if routed in layer:
                layer[routed].fatigue = self._fatigue[routed]
        self._background.append((obs_id, routed, x))
        self._enforce_sieves()
        self._invalidate()
        return routed

    def ablate_lineage(self, lineage_id):
        """Remove one lineage, its calibration observations, and incident edges."""
        if lineage_id not in self.layers[3]:
            return False
        for layer, depth in zip(self.layers, self._depth):
            layer.pop(lineage_id, None)
            depth.pop(lineage_id, None)
        self._fatigue.pop(lineage_id)
        self.ring_edges = {edge: w for edge, w in self.ring_edges.items() if lineage_id not in edge}
        self._background = deque((entry for entry in self._background if entry[1] != lineage_id),
                                 maxlen=self._background.maxlen)
        self._recent = deque((old for old in self._recent if old != lineage_id), maxlen=self._recent.maxlen)
        self._invalidate()
        return True

    def ablate_ring_edge(self, a, b):
        """Remove exactly one undirected ring edge."""
        removed = self.ring_edges.pop((min(a, b), max(a, b)), None)
        self._ring_adjacency = None
        return removed is not None

    def _kappa(self, layer, deep_think, ablate_fatigue):
        if ablate_fatigue:
            return 0.0
        return self.params.deep_kappa if layer == 0 and deep_think else self.params.fatigue_kappa[layer]

    def _activity_gate(self, layer, deep_think):
        p = self.params
        return p.activity_thresholds[layer] + (p.deep_l0_activity_boost if deep_think and layer == 0 else 0.0)

    def _natural_hit(self, layer, view, raw, local, overlap, activity, i):
        return IslandHit(layer, view.islands[i], float(raw[i]), float(local[i]), float(overlap[i]),
                         float(activity[i]), float(view.heat[i]), float(view.fatigue[i]))

    def _descent(self, x, deep_think, ablate_fatigue, *, obs_id=None, audit=False):
        calibration = self._calibration(x, obs_id)
        p = self.params
        fatigued, evaluated = [], []
        for layer in range(4):
            view = self._view(layer)
            if not view.islands:
                if audit:
                    evaluated.append([])
                continue
            raw, local, overlap = self._geometry(x, view, calibration)
            kappa = self._kappa(layer, deep_think, ablate_fatigue)
            activity = np.maximum(0.0, view.heat - kappa * view.fatigue)
            spatial = (raw >= self._probe_floor) & (overlap >= p.overlap_threshold)
            mass = view.mass >= p.mass_thresholds[layer]
            gate = self._activity_gate(layer, deep_think)
            active = activity >= gate
            fatigued_ids = np.flatnonzero(spatial & mass & ~active & (view.heat >= gate))
            fatigued.extend(self._natural_hit(layer, view, raw, local, overlap, activity, i) for i in fatigued_ids)
            hits = np.flatnonzero(spatial & mass & active)
            if audit:
                evaluated.append([{
                    "lineage_id": island.island_id, "raw_similarity": float(raw[i]),
                    "overlap": float(overlap[i]), "mass": int(view.mass[i]), "activity": float(activity[i]),
                    "overlap_pass": bool(spatial[i]), "mass_pass": bool(mass[i]), "activity_pass": bool(active[i]),
                } for i, island in enumerate(view.islands)])
            if hits.size:
                return layer, [self._natural_hit(layer, view, raw, local, overlap, activity, i) for i in hits], fatigued, evaluated
        return -1, [], fatigued, evaluated

    def probe_layer_descent(self, x, deep_think=False, *, ablate_fatigue=False, obs_id=None, audit=False):
        """Short-circuit at the first layer passing all three independent gates."""
        layer, hits, fatigued, evaluated = self._descent(self._unit(x), deep_think, ablate_fatigue,
                                                        obs_id=obs_id, audit=audit)
        return {"hit_layer": layer, "reached_layer": 3 if layer < 0 else layer, "triggered": hits,
                "fatigued_overlapping": fatigued, "evaluated": evaluated}

    def _ring(self):
        if self._ring_adjacency is None:
            adjacency = {}
            for (a, b), weight in self.ring_edges.items():
                adjacency.setdefault(a, []).append((b, weight))
                adjacency.setdefault(b, []).append((a, weight))
            self._ring_adjacency = adjacency
        return self._ring_adjacency

    def _effective(self, deep_think, ablate_fatigue):
        key = (deep_think, ablate_fatigue)
        if key not in self._effective_hits:
            effective = {}
            for layer in range(4):
                view = self._view(layer)
                kappa = self._kappa(layer, deep_think, ablate_fatigue)
                for i in np.flatnonzero(view.mass >= self.params.mass_thresholds[layer]):
                    island = view.islands[i]
                    activity = max(0.0, view.heat[i] - kappa * island.fatigue)
                    if activity >= self._activity_gate(layer, deep_think):
                        effective.setdefault(island.island_id, (layer, island, float(activity)))
            self._effective_hits[key] = effective
        return self._effective_hits[key]

    def _neighbors(self, hit, effective):
        for lineage, weight in self._ring().get(hit.lineage_id, ()):
            if lineage in effective:
                layer, island, activity = effective[lineage]
                yield layer, island, weight, activity

    def _region(self, x):
        """Return nearest eligible material and a geometric, activity-free landing."""
        calibration = self._calibration(x)
        p = self.params
        nearest, nearest_raw = None, -np.inf
        landed, overlap_best = None, -np.inf
        for layer in range(4):
            view = self._view(layer)
            if not view.islands:
                continue
            raw, _, overlap = self._geometry(x, view, calibration)
            i = int(raw.argmax())
            if raw[i] > nearest_raw:
                nearest = view.islands[i].island_id
                nearest_raw = raw[i]
            for i in np.flatnonzero((view.mass >= p.mass_thresholds[layer]) &
                                    (raw >= self._probe_floor) & (overlap >= p.overlap_threshold)):
                if overlap[i] > overlap_best:
                    landed = (layer, view.islands[i])
                    overlap_best = overlap[i]
        return nearest, landed

    def _material_distance(self, x):
        if not self.layers[3]:
            return None
        if self._raw_matrix is None:
            self._raw_matrix = np.stack(list(chain.from_iterable(i.points for i in self.layers[3].values())))
        closest = int(np.einsum("ij,j->i", self._raw_matrix, x).argmax())
        return _angle(x, self._raw_matrix[closest])

    def _forces(self, x, hits, fatigued, effective, deep_think, ablate_fatigue, sources):
        p = self.params
        core, ring, repulsion = np.zeros((3, self.d))
        core_info, ring_info, fatigue_info = [], [], []
        mass_weights = [h.activity * log1p(h.island.contact_count) for h in hits]
        core_scale = p.core_gain / max(1.0, sum(mass_weights))
        ring_terms = []
        for h, w in zip(hits, mass_weights):
            points = np.asarray(h.island.points)
            m = min(p.cloud_top_m, len(points))
            support = np.argpartition(np.einsum("ij,j->i", points, x), -m)[-m:]
            margin = min(h.raw_similarity - self._probe_floor, h.overlap - p.overlap_threshold)
            gap = 1.0 - min(1.0, max(0.0, margin / p.plateau_margin))
            force = core_scale * w * (gap * gap * (3.0 - 2.0 * gap))
            v = force * tangent(x, points[support].mean(axis=0))
            core += v
            core_info.append({"lineage_id": h.lineage_id, "layer": h.layer, "activity": h.activity,
                              "overlap": h.overlap, "force_norm": float(np.linalg.norm(v)),
                              "support_obs_ids": [h.island.obs_ids[j] for j in support]})
            sources[(h.layer, h.lineage_id)] = h.island
            for layer, neighbor, weight, activity in self._neighbors(h, effective):
                ring_terms.append((h, layer, neighbor, weight, activity))
        ring_scale = p.ring_gain / (2.0 + sum(w * a for _, _, _, w, a in ring_terms))
        for h, layer, neighbor, weight, activity in ring_terms:
            v = ring_scale * p.ring_depth_weights[h.layer] * weight * activity * tangent(x, neighbor.center)
            ring += v
            ring_info.append({"edge": [h.lineage_id, neighbor.island_id], "source_layer": h.layer,
                              "target_layer": layer, "edge_weight": weight, "target_activity": activity,
                              "force_norm": float(np.linalg.norm(v))})
            sources[(layer, neighbor.island_id)] = neighbor
        # Evaluate repeated depths of a lineage once, at its shallowest block.
        strongest = {}
        for h in fatigued:
            strongest.setdefault(h.lineage_id, h)
        for h in strongest.values():
            penalty = self._kappa(h.layer, deep_think, ablate_fatigue) * h.fatigue
            v = -p.repulsion_gain * penalty / (1.0 + penalty) * tangent(x, h.island.center)
            repulsion += v
            fatigue_info.append({"lineage_id": h.lineage_id, "layer": h.layer, "penalty": penalty,
                                 "force_norm": float(np.linalg.norm(v))})
            sources[(h.layer, h.lineage_id)] = h.island
        return core, ring, repulsion, core_info, ring_info, fatigue_info

    def fall_selection_line(self, x0, steps=28, deep_think=False, write_back=True, residual_dir=None,
                            ablate_ring=False, ablate_fatigue=False, rng=None, *, random_walk=False):
        """Integrate tangent forces and return trajectory provenance and landing."""
        if steps < 1:
            raise ValueError("steps must be positive")
        rng = np.random.default_rng(rng)
        p = self.params
        start = x = self._unit(x0)
        initial, _ = self._region(start)
        momentum = np.zeros(self.d) if residual_dir is None or random_walk else tangent(x, self._unit(residual_dir))
        noise = rng.normal(size=(steps, self.d)) * (p.path_noise / np.sqrt(self.d))
        effective = {} if ablate_ring or random_walk else self._effective(deep_think, ablate_fatigue)
        sources, cold_hits, visited, layers, details = {}, set(), [], [], []
        ring_impulse = 0.0
        for i in range(steps):
            layer, hits, fatigued, _ = self._descent(x, deep_think, ablate_fatigue)
            layers.append(layer)
            if hits:
                dominant = max(hits, key=lambda h: h.overlap).lineage_id
                if not visited or visited[-1] != dominant:
                    visited.append(dominant)
                if layer == 3:
                    cold_hits.update(h.lineage_id for h in hits)
            core, ring, repulsion, c_info, r_info, f_info = self._forces(
                x, [] if random_walk else hits, [] if random_walk else fatigued, effective,
                deep_think, ablate_fatigue, sources,
            )
            momentum = p.momentum * momentum + (1.0 - p.momentum) * (core + ring + repulsion)
            momentum -= float(momentum @ x) * x
            noise_i = noise[i] - float(noise[i] @ x) * x
            x = normalize(x + p.path_step * momentum + noise_i)
            norms = [float(np.linalg.norm(v)) for v in (core, ring, repulsion, momentum)]
            ring_impulse += p.path_step * norms[1]
            details.append({"step": i, "hit_layer": layer, "reached_layer": layer if layer >= 0 else 3,
                            "triggered_lineage_ids": [h.lineage_id for h in hits],
                            "fatigued_overlapping": [[h.layer, h.lineage_id] for h in fatigued],
                            "core": c_info, "ring": r_info, "fatigue": f_info,
                            "core_norm": norms[0], "ring_norm": norms[1], "fatigue_norm": norms[2],
                            "momentum_norm": norms[3], "noise_norm": float(np.linalg.norm(noise_i))})
        _, landing = self._region(x)
        landed_id = landing[1].island_id if landing else None
        if landing:
            sources[(landing[0], landed_id)] = landing[1]
        crossed = initial is not None and any(j != initial for j in (*visited, landed_id) if j is not None)
        angle = _angle(start, x)
        deflected = not random_walk and (crossed or (ring_impulse >= p.path_step and angle >= p.path_step))
        level = 3 if deflected and landing else 2 if deflected else 1 if landing else 0
        layers_reached = [3 if layer < 0 else layer for layer in layers]
        result = {
            "x_start": start, "x_end": x, "landed_in_island_region": landing is not None,
            "landed_lineage_id": landed_id, "landed_layer": landing[0] if landing else -1,
            "initial_nearest_lineage_id": initial, "hit_layers_trace": layers,
            "min_layer_reached": min(layers_reached), "max_layer_reached": max(layers_reached),
            "deflection_angle_rad": angle, "crossed_islands": crossed, "visited_lineage_ids": visited,
            "min_dist_to_any_old_point": self._material_distance(x), "aesthetic_level": level,
            "step_explanations": details, "source_obs_ids": [
                {"layer": layer, "lineage_id": lineage, "obs_ids": list(island.obs_ids)}
                for (layer, lineage), island in sources.items()
            ],
            "residual_dir": normalize(momentum),
        }
        if write_back and landing:
            if landing[0] == 3:
                cold_hits.add(landed_id)
            path = visited if visited and visited[-1] == landed_id else [*visited, landed_id]
            self._observe(x.copy(), routed=landed_id, wake=sorted(cold_hits), visited=path)
        return result

    def compete_candidates(self, candidates, steps=120, deep_think=False, write_back=True, residual_state=None,
                           ablate_ring=False, ablate_fatigue=False, rng=None):
        """Integrate an N-way fork driven by independent ocean probes.

        A previous result's residual_state may be passed back. It carries the
        directional history and previous fork origin. Without an explicit
        origin, the normalized candidate mean defines the current fork origin.
        """
        vectors = np.asarray(candidates, dtype=float)
        if vectors.ndim != 2 or vectors.shape[0] < 2 or vectors.shape[1] != self.d:
            raise ValueError(f"candidates must have shape (N, {self.d}) for N >= 2")
        if steps < self.params.stable_steps:
            raise ValueError("steps must allow a full stability window")
        p = self.params
        rng = np.random.default_rng(rng)
        vectors = np.stack([self._unit(v) for v in vectors])
        state = {} if residual_state is None else residual_state
        origin = normalize(vectors.mean(axis=0)) if state.get("x0") is None else self._unit(state["x0"])
        residual = np.zeros(self.d) if state.get("residual_dir") is None else np.asarray(state["residual_dir"], dtype=float)
        if residual.shape != (self.d,) or not np.isfinite(residual).all():
            raise ValueError("invalid residual direction")
        residual = normalize(residual - float(residual @ origin) * origin)
        effective = {} if ablate_ring else self._effective(deep_think, ablate_fatigue)
        drives, records, routes = [], [], []
        for vector in vectors:
            layer, hits, fatigued, _ = self._descent(vector, deep_think, ablate_fatigue)
            # Each term is intrinsic to this candidate and the probe snapshot.
            best = max(hits, key=lambda h: h.overlap * h.activity, default=None)
            routes.append(best)
            core_drive = 0.0 if best is None else 1.0 - exp(-0.55 * best.activity)
            edge_terms = [(h.lineage_id, neighbor.island_id, w * a) for h in hits
                          for _, neighbor, w, a in self._neighbors(h, effective)]
            resonance = 0.20 * (1.0 - exp(-0.15 * sum(w for _, _, w in edge_terms)))
            suppression = 0.0
            if fatigued:
                blocked = max(self._kappa(h.layer, deep_think, ablate_fatigue) * h.fatigue for h in fatigued)
                suppression = 0.24 * (1.0 - exp(-0.3 * blocked))
            alignment = float(tangent(origin, vector) @ residual) if origin.any() else 0.0
            drive = p.drive_gain * max(0.0, core_drive * (1.0 + p.residual_gain * alignment) + resonance - suppression)
            drives.append(drive)
            records.append({"hit_layer": layer, "lineage_id": best.lineage_id if best else None,
                            "core": core_drive, "ring": resonance, "ring_edges": edge_terms,
                            "residual_alignment": alignment, "fatigue_suppression": suppression,
                            "triggered_lineage_ids": [h.lineage_id for h in hits],
                            "fatigued_lineage_ids": [h.lineage_id for h in fatigued]})
        pulse = min(p.pulse_steps, max(0, steps - p.stable_steps))
        # Simultaneous fork cues share a sensory gain pool. Coactive rivals
        # attenuate a cue smoothly, while an isolated cue keeps its full gain.
        drives = np.asarray(drives)
        salience = (drives / max(drives.max(), np.finfo(float).tiny)) ** 10
        pool = salience + p.fork_rival_gain * (salience.sum() - salience)
        drives *= np.divide(salience, pool, out=np.zeros_like(salience), where=pool > 0.0)
        schedule = np.broadcast_to(drives, (1, pulse, len(vectors)))
        result = _integrate(schedule, steps, p, rng, temporal_fatigue=False)
        winner = int(result["winner"][0])
        next_residual = residual
        if winner >= 0:
            if origin.any():
                next_residual = normalize(p.momentum * residual + (1.0 - p.momentum) * tangent(origin, vectors[winner]))
            hit = routes[winner]
            if write_back and hit is not None:
                self._observe(vectors[winner].copy(), routed=hit.lineage_id,
                              wake=(hit.lineage_id,) if hit.layer == 3 else (), choice=True)
        return {"winner": winner, "committed": winner >= 0, "drives": drives,
                "activations": result["activations"][0], "activation_trace": result["activation_trace"][0],
                "candidate_explanations": records, "residual_state": {"residual_dir": next_residual}}


def _integrate(schedule, steps, p, rng, *, temporal_fatigue):
    """Rectified forward integration with an unforced final stability window."""
    batch, pulses, n = schedule.shape
    noise = rng.uniform(-p.ode_noise, p.ode_noise, size=(steps, batch, n))
    a = np.zeros((batch, n))
    fatigue = np.zeros_like(a)
    history = np.empty((batch, steps, n))
    fatigue_trace = np.zeros_like(history) if temporal_fatigue else None
    recovery = exp(-p.temporal_fatigue_recovery * p.ode_step)
    k2 = p.hill_knee ** 2
    for t in range(steps):
        drive = schedule[:, t] if t < pulses else 0.0
        a2 = a * a
        firing = a2 / (k2 + a2)
        recurrent = p.feedback * firing * (1.0 - a)
        loss = p.leak + p.inhibition * (firing.sum(axis=1, keepdims=True) - firing)
        if temporal_fatigue:
            loss += p.temporal_fatigue_strength * fatigue
            fatigue = recovery * fatigue + p.ode_step * (
                p.temporal_activity_gain * a + p.temporal_fatigue_gain * drive / p.drive_gain
            )
            fatigue_trace[:, t] = fatigue
        a = np.clip(a + p.ode_step * (drive + recurrent - loss * a + noise[t]), 0.0, 1.0)
        history[:, t] = a
    tail = history[:, -p.stable_steps:]
    quiet = tail <= p.quiet_level
    unique = ((tail >= p.active_level) & ((quiet.sum(axis=2, keepdims=True) - quiet) == n - 1)).all(axis=1)
    winner = np.where(unique.any(axis=1), unique.argmax(axis=1), -1)
    return {"winner": winner, "activations": a, "activation_trace": history, "fatigue_trace": fatigue_trace}


def compete_temporal_sequence(event_drives, params=None, *, event_steps=1, settle_steps=80,
                              ablate_fatigue=False, rng=None):
    """Replay ordered drive vectors through the same ODE and read its final hold.

    Input has shape (events, N) or (batch, events, N), N >= 2. Each event is
    held for event_steps. Stimulation and firing accumulate per-channel
    fatigue, which adds to the channel's leak.
    The ODE continues without events for settle_steps before the final readout.
    """
    p = KernelParams() if params is None else params
    drives = np.asarray(event_drives, dtype=float)
    scalar = drives.ndim == 2
    if scalar:
        drives = drives[None, :, :]
    if (drives.ndim != 3 or drives.shape[2] < 2 or not np.isfinite(drives).all() or
            (drives < 0.0).any() or event_steps < 1 or settle_steps < p.stable_steps):
        raise ValueError("expected nonnegative temporal drives, positive event_steps and a full settle window")
    schedule = np.repeat(drives, event_steps, axis=1)
    result = _integrate(schedule, schedule.shape[1] + settle_steps, p, np.random.default_rng(rng),
                        temporal_fatigue=not ablate_fatigue)
    if scalar:
        result = {key: value[0] if value is not None else None for key, value in result.items()}
        result["winner"] = int(result["winner"])
    return result


def spearman_corr(x, y):
    """Spearman rank correlation with averaged ties and NaN for undefined cases."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("expected two 1-D arrays of equal length")
    if a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")

    def ranks(values):
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
        ends = np.r_[starts[1:], len(values)]
        average = (starts + ends - 1) * 0.5
        out = np.empty(len(values))
        out[order] = np.repeat(average, ends - starts)
        return out - out.mean()

    a, b = ranks(a), ranks(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float((a @ b) / denom) if denom else float("nan")
