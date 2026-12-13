"""Label-free background calibration and a bipartite visual/semantic ocean."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import combinations
from math import exp, isclose

import numpy as np

from ocean_kernel import KernelParams, MemoryOcean, normalize, sample_params, tangent


@dataclass(frozen=True)
class AdaptiveParams:
    use_quantile_calibration: bool = True
    merge_bg_quantile: float = 0.88
    probe_bg_quantile: float = 0.78
    quantile_floor_margin: float = 0.02
    raw_floor_quantile: float = 0.65
    min_bg_for_quantile: int = 24
    min_merge_overlap: float = -4.0

    def __post_init__(self):
        if not all(0 <= q <= 1 for q in (self.merge_bg_quantile, self.probe_bg_quantile,
                                         self.raw_floor_quantile)):
            raise ValueError("background quantiles must be in [0, 1]")
        if (not np.isfinite(self.quantile_floor_margin) or self.quantile_floor_margin < 0
                or self.min_bg_for_quantile < 2 or not np.isfinite(self.min_merge_overlap)):
            raise ValueError("expected a nonnegative margin and at least two background points")


@dataclass(frozen=True)
class _BackgroundCalibration:
    version: int
    sample_size: int
    vectors: np.ndarray
    obs_indices: dict[str, int]
    all_csls: np.ndarray
    nn_csls: np.ndarray
    raw_floor: float
    merge_overlap: float
    probe_overlap: float


class AdaptiveOcean(MemoryOcean):
    """Use all background pairs to set overlap gates, retaining the raw cosine guard.

    The top-three neighbor distribution is diagnostic. Using it to set the
    gates would make a background match compete with the closest observed pairs.
    """

    def __init__(self, d, params=None, *, adaptive=None, use_local_scale=True):
        super().__init__(d, params, use_local_scale=use_local_scale)
        self.adaptive = adaptive if adaptive is not None else AdaptiveParams()
        self.bg_version = 0
        self._bg_quantiles: _BackgroundCalibration | None = None

    def clone(self):
        """Copy the ocean, including the cached background sample and thresholds."""
        return super().clone()

    def _observe(self, *args, **kwargs):
        lineage = super()._observe(*args, **kwargs)
        self.bg_version += 1
        return lineage

    def ablate_lineage(self, lineage_id):
        removed = super().ablate_lineage(lineage_id)
        if removed:
            self.bg_version += 1
            self._bg_quantiles = None
        return removed

    def _background_quantiles(self):
        a = self.adaptive
        if (not a.use_quantile_calibration or not self._has_local_scale()
                or len(self._background) < a.min_bg_for_quantile):
            return None
        cached = self._bg_quantiles
        if cached is not None and self.bg_version - cached.version < 16:
            return cached

        reservoir = tuple(self._background)
        n = min(256, len(reservoir))
        sample = [reservoir[i] for i in np.linspace(0, len(reservoir) - 1, n, dtype=int)]
        bg = np.stack([point for _, _, point in sample])
        raw = np.clip(bg @ bg.T, -1.0, 1.0)
        valid = raw <= 0.9999  # exclude self and near-identical reservoir entries
        raw_pairs = raw[np.triu(valid, k=1)]
        if raw_pairs.size:
            k = min(self.params.background_k, n - 1)
            ranked = np.partition(np.where(valid, raw, -np.inf), -k, axis=1)[:, -k:]
            kept = np.isfinite(ranked)
            density = np.where(kept, ranked, 0.0).sum(axis=1) / np.maximum(1, kept.sum(axis=1))
            csls = 2 * raw - density[:, None] - density[None, :]
            all_csls = csls[np.triu(valid, k=1)]
            top_three = np.sort(np.where(valid, csls, -np.inf), axis=1)[:, -3:]
            nn_csls = top_three[np.isfinite(top_three)]
            merge = max(a.min_merge_overlap, float(np.quantile(all_csls, a.merge_bg_quantile)))
            probe = float(np.quantile(all_csls, a.probe_bg_quantile)) - a.quantile_floor_margin
            floor = max(0.22, float(np.median(raw_pairs)),
                        float(np.quantile(raw_pairs, a.raw_floor_quantile)))
        else:
            all_csls = nn_csls = np.empty(0)
            floor, merge, probe = 0.22, self.params.merge_overlap, self.params.overlap_threshold
        all_csls.setflags(write=False)
        nn_csls.setflags(write=False)
        bg.setflags(write=False)
        self._bg_quantiles = _BackgroundCalibration(
            self.bg_version, n, bg, {entry[0]: i for i, entry in enumerate(sample)},
            all_csls, nn_csls, floor, merge, probe,
        )
        return self._bg_quantiles

    def _density(self, x, obs_id=None):
        # Use the same snapshot for density and its empirical CSLS cutoff.
        # This prevents a stale cutoff from judging a score on a newer scale.
        cal = self._background_quantiles()
        if cal is None:
            return super()._density(x, obs_id)
        cosine = np.einsum("ij,j->i", cal.vectors, x)
        valid = cosine <= 0.9999
        if obs_id in cal.obs_indices:
            valid[cal.obs_indices[obs_id]] = False
        values = cosine[valid]
        k = min(self.params.background_k, len(values))
        return float(np.partition(values, -k)[-k:].mean()) if k else 0.0

    @property
    def adaptive_merge_overlap(self):
        cal = self._background_quantiles()
        return self.params.merge_overlap if cal is None else cal.merge_overlap

    @property
    def adaptive_probe_overlap(self):
        cal = self._background_quantiles()
        return self.params.overlap_threshold if cal is None else cal.probe_overlap

    @property
    def raw_floor(self):
        """Effective probe cosine floor, including the kernel's spherical-cap bound."""
        cal = self._background_quantiles()
        return self._probe_floor if cal is None else max(self._probe_floor, cal.raw_floor)

    def _merge_match(self, x, calibration, layer):
        cal = self._background_quantiles()
        if cal is None:
            return super()._merge_match(x, calibration, layer)
        view = self._view(layer)
        if not view.islands:
            return None
        raw, _, overlap = self._geometry(x, view, calibration)
        eligible = np.flatnonzero((raw >= max(self._merge_floor, cal.raw_floor)) &
                                  (overlap >= cal.merge_overlap))
        return view.islands[eligible[overlap[eligible].argmax()]] if eligible.size else None

    def _descent(self, x, deep_think, ablate_fatigue, *, obs_id=None, audit=False):
        if self._background_quantiles() is None:
            return super()._descent(x, deep_think, ablate_fatigue, obs_id=obs_id, audit=audit)
        calibration = self._calibration(x, obs_id)
        overlap_floor, raw_floor = self.adaptive_probe_overlap, self.raw_floor
        fatigued, evaluated = [], []
        for layer in range(4):
            view = self._view(layer)
            raw, local, overlap = self._geometry(x, view, calibration)
            activity = np.maximum(0.0, view.heat - self._kappa(layer, deep_think, ablate_fatigue) * view.fatigue)
            gate = self._activity_gate(layer, deep_think)
            spatial = (raw >= raw_floor) & (overlap >= overlap_floor)
            mass = view.mass >= self.params.mass_thresholds[layer]
            active = activity >= gate
            fatigued.extend(self._natural_hit(layer, view, raw, local, overlap, activity, i)
                            for i in np.flatnonzero(spatial & mass & ~active & (view.heat >= gate)))
            hits = np.flatnonzero(spatial & mass & active)
            if audit:
                evaluated.append([
                    {"lineage_id": island.island_id, "raw_similarity": float(raw[i]),
                     "overlap": float(overlap[i]), "mass": int(view.mass[i]), "activity": float(activity[i]),
                     "overlap_pass": bool(spatial[i]), "mass_pass": bool(mass[i]), "activity_pass": bool(active[i])}
                    for i, island in enumerate(view.islands)
                ])
            if hits.size:
                return layer, [self._natural_hit(layer, view, raw, local, overlap, activity, i) for i in hits], fatigued, evaluated
        return -1, [], fatigued, evaluated

    def _region(self, x):
        if self._background_quantiles() is None:
            return super()._region(x)
        calibration = self._calibration(x)
        overlap_floor, raw_floor = self.adaptive_probe_overlap, self.raw_floor
        nearest, nearest_raw, landed, best_overlap = None, -np.inf, None, -np.inf
        for layer in range(4):
            view = self._view(layer)
            if not view.islands:
                continue
            raw, _, overlap = self._geometry(x, view, calibration)
            i = int(raw.argmax())
            if raw[i] > nearest_raw:
                nearest, nearest_raw = view.islands[i].island_id, raw[i]
            for i in np.flatnonzero((view.mass >= self.params.mass_thresholds[layer]) &
                                    (raw >= raw_floor) & (overlap >= overlap_floor)):
                if overlap[i] > best_overlap:
                    landed, best_overlap = (layer, view.islands[i]), overlap[i]
        return nearest, landed

    def _forces(self, x, hits, fatigued, effective, deep_think, ablate_fatigue, sources):
        # MemoryOcean measures its core plateau from its fixed gates. Supply
        # the same distances from our adaptive gates and retain raw audit values.
        raw_shift = self._probe_floor - self.raw_floor
        overlap_shift = self.params.overlap_threshold - self.adaptive_probe_overlap
        shifted = [replace(h, raw_similarity=h.raw_similarity + raw_shift,
                           overlap=h.overlap + overlap_shift) for h in hits]
        result = super()._forces(x, shifted, fatigued, effective, deep_think, ablate_fatigue, sources)
        for hit, entry in zip(hits, result[3]):
            entry["overlap"] = hit.overlap
        return result


DUAL_PARAMETER_RANGES = {
    "cross_gain": (0.65, 1.15),
    "deep_cross_boost": (1.6, 2.5),
    "cross_decay": (0.005, 0.018),
    "sem_ring_hop_gain": (0.45, 0.85),
    "cross_edge_increment": (0.8, 1.2),
    "sem_fatigue_on_cross": (0.20, 0.45),
    "sem_state_decay": (0.86, 0.94),
}


@dataclass(frozen=True)
class DualParams:
    kernel: KernelParams = field(default_factory=KernelParams)
    cross_gain: float = 0.90
    deep_cross_boost: float = 2.05
    cross_decay: float = 0.0115
    sem_ring_hop_gain: float = 0.65
    cross_edge_increment: float = 1.0
    sem_fatigue_on_cross: float = 0.325
    sem_state_decay: float = 0.90

    def __post_init__(self):
        if not 0 < self.sem_state_decay < 1:
            raise ValueError("semantic state decay must be between zero and one")


def sample_dual_params(rng, n_draws):
    """Return independent draws over the kernel and cross-ocean ranges."""
    rng = np.random.default_rng(rng)
    kernels = sample_params(rng, n_draws)
    columns = {name: rng.uniform(*bounds, size=n_draws) for name, bounds in DUAL_PARAMETER_RANGES.items()}
    return [DualParams(kernel, **{name: values[i] for name, values in columns.items()})
            for i, kernel in enumerate(kernels)]


def _angle(a, b):
    return float(2 * np.arcsin(min(1.0, 0.5 * np.linalg.norm(a - b))))


class DualOcean:
    """Learn bidirectional bridges from aligned visual and semantic episodes."""

    def __init__(self, d_v, d_s, params=None, *, visual_adaptive=None, semantic_adaptive=None):
        self.params = params if params is not None else DualParams()
        self.visual = AdaptiveOcean(d_v, self.params.kernel, adaptive=visual_adaptive)
        self.semantic = AdaptiveOcean(d_s, self.params.kernel, adaptive=semantic_adaptive)
        self.cross_edges: dict[tuple[int, int], float] = {}
        self.visual_labels: dict[int, list[str]] = {}
        self.semantic_labels: dict[int, list[str]] = {}
        self._cross_step = -1

    @property
    def step(self):
        return max(self._cross_step, self.visual.step, self.semantic.step)

    def clone(self):
        cloned = DualOcean(self.visual.d, self.semantic.d, self.params)
        cloned.visual, cloned.semantic = self.visual.clone(), self.semantic.clone()
        cloned.cross_edges = self.cross_edges.copy()
        cloned.visual_labels = {lineage: list(labels) for lineage, labels in self.visual_labels.items()}
        cloned.semantic_labels = {lineage: list(labels) for lineage, labels in self.semantic_labels.items()}
        cloned._cross_step = self._cross_step
        return cloned

    def _episode_step(self, step):
        step = self.step + 1 if step is None else step
        if not isinstance(step, (int, np.integer)) or step < 0 or step < self.step:
            raise ValueError("episode steps must be nonnegative, nondecreasing integers")
        return int(step)

    def _cool_cross_to(self, step):
        elapsed = step - max(0, self._cross_step)
        self._cross_step = step
        if elapsed:
            scale = exp(-self.params.cross_decay * elapsed)
            self.cross_edges = {edge: w * scale for edge, w in self.cross_edges.items() if w * scale >= 1e-5}

    def advance(self, step=None):
        """Cool both oceans and their bridges on the shared episode clock."""
        step = self._episode_step(step)
        self.visual.advance(step)
        self.semantic.advance(step)
        self._cool_cross_to(step)

    @staticmethod
    def _track_label(mapping, lineage, label):
        if label is not None:
            labels = mapping.setdefault(lineage, [])
            if label not in labels:
                labels.append(label)

    def observe_multimodal(self, v_vec, sem_vecs, obs_id=None, sem_labels=None, vis_label=None, step=None):
        """Observe one image and its objective visual tags at one logical time."""
        step = self._episode_step(step)
        visual = self.visual._unit(v_vec)
        semantic = [self.semantic._unit(v) for v in sem_vecs]
        labels = [None] * len(semantic) if sem_labels is None else list(sem_labels)
        if len(labels) != len(semantic) or any(label is not None and not isinstance(label, str)
                                             for label in [vis_label, *labels]):
            raise ValueError("labels must be strings or None, with one semantic label per tag")
        if obs_id is not None and (not isinstance(obs_id, str) or obs_id in self.visual._obs_ids):
            raise ValueError("obs_id must be a unique string")
        next_obs = None
        if obs_id is None:
            next_obs = self.visual._next_obs
            while f"observation-{next_obs}" in self.visual._obs_ids:
                next_obs += 1
            obs_id = f"observation-{next_obs}"
        # A length prefix makes the per-image tag IDs unambiguous even when
        # external observation IDs contain punctuation.
        tag_ids = [f"image:{len(obs_id)}:{obs_id}:tag:{i}" for i in range(len(semantic))]
        if any(tag_id in self.semantic._obs_ids for tag_id in tag_ids):
            raise ValueError("semantic observation ID already exists")

        vis_id = self.visual._observe(visual, obs_id, step)
        if next_obs is not None:
            self.visual._next_obs = next_obs + 1
        self._cool_cross_to(step)
        self._track_label(self.visual_labels, vis_id, vis_label)
        sem_ids = []
        # Semantic sequence adjacency belongs to one image. Across images,
        # the graph learns repeated co-occurrence through decay and reinforcement.
        self.semantic._recent.clear()
        for vector, tag_id, label in zip(semantic, tag_ids, labels):
            sem_id = self.semantic._observe(vector, tag_id, step)
            sem_ids.append(sem_id)
            self._track_label(self.semantic_labels, sem_id, label)
        if not sem_ids:
            self.semantic.advance(step)
        unique = sorted(set(sem_ids))
        for sem_id in unique:
            edge = vis_id, sem_id
            self.cross_edges[edge] = self.cross_edges.get(edge, 0.0) + self.params.cross_edge_increment
        for a, b in combinations(unique, 2):
            self.semantic._reinforce(a, b, 0.6)
        self.semantic._ring_adjacency = None
        return {"vis_lineage_id": vis_id, "sem_lineage_ids": sem_ids}

    def inject_semantic_prior_edges(self, edges):
        """Route ③ hook. Add (semantic ID, semantic ID, positive weight) triples.

        Intended for future externally sourced semantic associations between
        existing lineages. The Lab 3 observation path never calls this method.
        """
        edges = list(edges)
        for a, b, weight in edges:
            if (a == b or a not in self.semantic.layers[3] or b not in self.semantic.layers[3]
                    or not np.isfinite(weight) or weight <= 0):
                raise ValueError("expected distinct existing semantic IDs and a finite positive weight")
        for a, b, weight in edges:
            self.semantic._reinforce(a, b, float(weight))
        self.semantic._ring_adjacency = None

    def ablate_cross_edge(self, vis_id, sem_id):
        return self.cross_edges.pop((vis_id, sem_id), None) is not None

    def _ablate_lineage(self, ocean, labels, lineage, edge_index):
        if not ocean.ablate_lineage(lineage):
            return False
        labels.pop(lineage, None)
        self.cross_edges = {edge: w for edge, w in self.cross_edges.items() if edge[edge_index] != lineage}
        return True

    def ablate_semantic_lineage(self, sem_id):
        return self._ablate_lineage(self.semantic, self.semantic_labels, sem_id, 1)

    def ablate_visual_lineage(self, vis_id):
        return self._ablate_lineage(self.visual, self.visual_labels, vis_id, 0)

    def _cross_adjacency(self, vis_eff, sem_eff):
        forward, reverse = defaultdict(list), defaultdict(list)
        for (v, s), w in self.cross_edges.items():
            if s in sem_eff:
                forward[v].append((s, w))
                if v in vis_eff:
                    reverse[s].append((v, w))
        return forward, reverse

    def _projection_alignment(self, x, islands):
        """Resolve competing pulls on the cosine scale of a visual basin."""
        cosine = {vid: float(x @ island.center) for vid, island in islands}
        best = max(cosine.values(), default=0.0)
        width = max(1.0 - self.visual.raw_floor, np.finfo(float).eps)
        return {vid: exp((value - best) / width) for vid, value in cosine.items()}

    def _bridge(self, x, hits, carried, vis_eff, sem_eff, forward, reverse, ring,
                excluded, competing, gain, sources):
        direct, propagated = defaultdict(list), defaultdict(list)
        for hit in hits:
            for sem_id, weight in forward.get(hit.lineage_id, ()):
                _, _, activity = sem_eff[sem_id]
                direct[sem_id].append({"visual_id": hit.lineage_id, "edge_weight": weight,
                                       "activation": hit.activity * weight * activity})
        for sem_id, paths in direct.items():
            activation = sum(path["activation"] for path in paths)
            for target, weight in ring.get(sem_id, ()):
                if target in sem_eff:
                    _, _, activity = sem_eff[target]
                    propagated[target].append({"semantic_id": sem_id, "ring_weight": weight,
                                               "activation": self.params.sem_ring_hop_gain * activation * weight * activity})

        activated, pulls = [], defaultdict(list)
        for sem_id in sorted(carried.keys() | direct.keys() | propagated.keys()):
            paths, hops = direct.get(sem_id, []), propagated.get(sem_id, [])
            retained = carried.get(sem_id, 0.0)
            activation = retained + sum(path["activation"] for path in (*paths, *hops))
            layer, island, activity = sem_eff[sem_id]
            sources["semantic", layer, sem_id] = island
            activated.append({"lineage_id": sem_id, "labels": list(self.semantic_labels.get(sem_id, ())),
                              "layer": layer, "activity": activity, "activation": activation,
                              "carried_activation": retained,
                              "via_ring_hop": bool(hops), "from_visual": paths, "from_semantic_ring": hops})
            for vis_id, weight in reverse.get(sem_id, ()):
                if vis_id not in excluded:
                    pulls[vis_id].append({"semantic_id": sem_id, "edge_weight": weight,
                                          "weight": activation * weight})

        force, targets = np.zeros(self.visual.d), []
        alignment = self._projection_alignment(x, ((vid, vis_eff[vid][1]) for vid in pulls)) if competing else {}
        weights = {vid: sum(term["weight"] for term in terms) for vid, terms in pulls.items()}
        scale = gain / (2.0 + sum(weight * alignment.get(vid, 1.0) for vid, weight in weights.items()))
        for vis_id, terms in sorted(pulls.items()):
            layer, island, _ = vis_eff[vis_id]
            weight, alignment_weight = weights[vis_id], alignment.get(vis_id, 1.0)
            pull = scale * weight * alignment_weight * tangent(x, island.center)
            force += pull
            sources["visual", layer, vis_id] = island
            targets.append({"lineage_id": vis_id, "labels": list(self.visual_labels.get(vis_id, ())),
                            "layer": layer, "weight": weight, "alignment_weight": alignment_weight,
                            "force_norm": float(np.linalg.norm(pull)),
                            "via_semantic_ids": [term["semantic_id"] for term in terms], "from_semantic": terms})
        return force, activated, targets, scale

    def _verify_bridge(self, x, hits, previous, carried, activated, targets, force, scale,
                       gain, excluded, competing, sources):
        """Check that each reported force resolves to live observations and edges."""
        if (carried != {sid: value * self.params.sem_state_decay for sid, value in previous.items()}
                or not carried.keys() <= {entry["lineage_id"] for entry in activated}):
            return False
        hit_activity = {h.lineage_id: h.activity for h in hits}
        direct, total_activation = {}, {}
        for entry in activated:
            sid = entry["lineage_id"]
            direct[sid] = 0.0
            for path in entry["from_visual"]:
                vid, edge = path["visual_id"], path["edge_weight"]
                if (self.cross_edges.get((vid, sid)) != edge or vid not in hit_activity
                        or path["activation"] != hit_activity[vid] * edge * entry["activity"]):
                    return False
                direct[sid] += path["activation"]
        for entry in activated:
            sid = entry["lineage_id"]
            total, hops = direct[sid], entry["from_semantic_ring"]
            for hop in hops:
                other, weight = hop["semantic_id"], hop["ring_weight"]
                edge = min(sid, other), max(sid, other)
                expected = self.params.sem_ring_hop_gain * direct.get(other, 0.0) * weight * entry["activity"]
                if self.semantic.ring_edges.get(edge) != weight or hop["activation"] != expected:
                    return False
                total += expected
            retained = carried.get(sid, 0.0)
            if (retained != entry["carried_activation"] or not isclose(retained + total, entry["activation"])
                    or bool(hops) != entry["via_ring_hop"]):
                return False
            total_activation[sid] = entry["activation"]

        if not isclose(scale * (2.0 + sum(e["weight"] * e["alignment_weight"] for e in targets)), gain):
            return False
        alignment = self._projection_alignment(x, (
            (entry["lineage_id"], sources["visual", entry["layer"], entry["lineage_id"]]) for entry in targets
        )) if competing else {}
        rebuilt = np.zeros(self.visual.d)
        for entry in targets:
            vid, terms = entry["lineage_id"], entry["from_semantic"]
            if vid in excluded or entry["via_semantic_ids"] != [t["semantic_id"] for t in terms]:
                return False
            for term in terms:
                sid, weight = term["semantic_id"], term["edge_weight"]
                if (sid not in total_activation or self.cross_edges.get((vid, sid)) != weight
                        or term["weight"] != total_activation[sid] * weight):
                    return False
            weight = sum(term["weight"] for term in terms)
            island = sources["visual", entry["layer"], vid]
            alignment_weight = alignment.get(vid, 1.0)
            pull = scale * weight * alignment_weight * tangent(x, island.center)
            if (weight != entry["weight"] or alignment_weight != entry["alignment_weight"]
                    or not isclose(np.linalg.norm(pull), entry["force_norm"])):
                return False
            rebuilt += pull
        return bool(np.allclose(rebuilt, force, rtol=1e-12, atol=1e-14))

    def fall_dual_selection_line(self, x0_vis, steps=44, deep_think=False, write_back=False,
                                 residual_dir=None, ablate_cross=False, ablate_semantic_ring=False,
                                 ablate_visual_ring=False, ablate_fatigue=False, rng=None):
        """Follow the visual sphere while auditing each visual→semantic→visual pull.

        Visual hits excite a trajectory-local semantic state. Its decaying
        activation bridges gaps between visual basins and fades at the destination.
        An optional write-back stores a valid visual landing and fatigues the
        semantics that contributed to the pull, on one shared episode clock.
        """
        if steps < 1:
            raise ValueError("steps must be positive")
        visual, semantic, p = self.visual, self.semantic, self.params.kernel
        start = x = visual._unit(x0_vis)
        nearest, start_region = visual._region(x)
        start_id = start_region[1].island_id if start_region else None
        momentum = np.zeros(visual.d) if residual_dir is None else tangent(x, visual._unit(residual_dir))
        random = np.random.default_rng(rng)
        replay_rng = None if ablate_cross or not self.cross_edges else deepcopy(random)
        noise = random.normal(size=(steps, visual.d)) * (p.path_noise / np.sqrt(visual.d))
        vis_eff = visual._effective(deep_think, ablate_fatigue)
        sem_eff = {} if ablate_cross else semantic._effective(False, ablate_fatigue)
        sem_ring = {} if ablate_cross or ablate_semantic_ring else semantic._ring()
        forward, reverse = self._cross_adjacency(vis_eff, sem_eff)
        gain = self.params.cross_gain * (self.params.deep_cross_boost if deep_think else 1.0)
        visual_sources, cross_sources = {}, {}
        visited, trace, cold_hits = [], [], set()
        cross_target_ids = set()
        reached_cross_targets = set()
        fatigue_share = defaultdict(float)
        ring_impulse, cross_impulse = 0.0, 0.0
        provenance_complete = True
        sem_state: dict[int, float] = {}
        departure_vis_ids: set[int] = set()
        destination_id = None
        settling_gain = gain
        decay = self.params.sem_state_decay
        for i in range(steps):
            layer, hits, fatigued, _ = visual._descent(x, deep_think, ablate_fatigue)
            current = {hit.lineage_id for hit in hits}
            if departure_vis_ids and destination_id is None:
                arrivals = [hit for hit in hits
                            if hit.lineage_id in cross_target_ids and hit.lineage_id not in departure_vis_ids]
                if arrivals:
                    destination_id = max(arrivals, key=lambda hit: hit.overlap).lineage_id
            if not departure_vis_ids and any(forward.get(hit.lineage_id) for hit in hits):
                # A single shore may contain several overlapping lineages.
                departure_vis_ids.update(current)
                departure_vis_ids.update(
                    vid for vid, (_, island, _) in vis_eff.items()
                    if any(island.center @ hit.island.center >= visual.raw_floor for hit in hits)
                )
            if hits:
                dominant = max(hits, key=lambda hit: hit.overlap).lineage_id
                if not visited or visited[-1] != dominant:
                    visited.append(dominant)
                if start_id is None:
                    start_id = dominant
                if dominant != start_id and dominant in cross_target_ids:
                    reached_cross_targets.add(dominant)
                if layer == 3:
                    cold_hits.update(h.lineage_id for h in hits)
            # After landfall, end exploratory ring pulls and repulsion from the
            # captured lineage, which may still be fatigue-blocked at a shallower layer.
            core, ring, repel, core_info, ring_info, fatigue_info = visual._forces(
                x, hits, [hit for hit in fatigued if hit.lineage_id != destination_id],
                {} if ablate_visual_ring or destination_id is not None else vis_eff,
                deep_think, ablate_fatigue, visual_sources,
            )
            cross, activated, targets, scale = np.zeros(visual.d), [], [], 0.0
            carried = {sid: value * decay for sid, value in sem_state.items()}
            if carried or (hits and forward):
                launch_hits = hits if destination_id is None else ()
                excluded = departure_vis_ids | current
                if destination_id is not None:
                    # Keep the remaining pull pointed into the destination basin
                    # and fade it as the visual forces take over.
                    excluded = vis_eff.keys() - {destination_id}
                    settling_gain *= decay
                competing = not hits and destination_id is None
                cross, activated, targets, scale = self._bridge(
                    x, launch_hits, carried, vis_eff, sem_eff, forward, reverse, sem_ring,
                    excluded, competing, settling_gain, cross_sources,
                )
                provenance_complete &= self._verify_bridge(
                    x, launch_hits, sem_state, carried, activated, targets, cross, scale,
                    settling_gain, excluded, competing, cross_sources,
                )
                sem_state = {entry["lineage_id"]: entry["activation"] for entry in activated}
            core_norm, ring_norm, repel_norm, cross_norm = map(float, map(np.linalg.norm, (core, ring, repel, cross)))
            if cross_norm > 0:
                cross_target_ids.update(target["lineage_id"] for target in targets if target["force_norm"] > 0)
                if write_back and not ablate_fatigue:
                    for target in targets:
                        for term in target["from_semantic"]:
                            fatigue_share[term["semantic_id"]] += (
                                scale * term["weight"] * target["alignment_weight"] / (steps * gain)
                            )
            momentum = p.momentum * momentum + (1.0 - p.momentum) * (core + ring + repel + cross)
            momentum -= float(momentum @ x) * x
            noise_i = noise[i] - float(noise[i] @ x) * x
            x = normalize(x + p.path_step * momentum + noise_i)
            ring_impulse += p.path_step * ring_norm
            cross_impulse += p.path_step * cross_norm
            trace.append({"step": i, "hit_layer": layer, "reached_layer": 3 if layer < 0 else layer,
                          "triggered_lineage_ids": [h.lineage_id for h in hits],
                          "fatigued_overlapping": [[h.layer, h.lineage_id] for h in fatigued],
                          "core": core_info, "ring": ring_info, "fatigue": fatigue_info,
                          "core_norm": core_norm, "ring_norm": ring_norm, "fatigue_norm": repel_norm,
                          "carried_semantic_state": carried,
                          "departure_vis_ids": sorted(departure_vis_ids), "destination_vis_id": destination_id,
                          "activated_semantics": activated, "pulled_visual_targets": targets,
                          "cross_scale": scale, "cross_force_norm": cross_norm,
                          "momentum_norm": float(np.linalg.norm(momentum)),
                          "noise_norm": float(np.linalg.norm(noise_i))})

        _, landing = visual._region(x)
        landed_id = landing[1].island_id if landing else None
        if landing:
            visual_sources[landing[0], landed_id] = landing[1]
            if start_id is not None and landed_id != start_id and landed_id in cross_target_ids:
                reached_cross_targets.add(landed_id)
        crossed_via_semantic = False
        if reached_cross_targets:
            control = self.fall_dual_selection_line(
                start, steps=steps, deep_think=deep_think, residual_dir=residual_dir, ablate_cross=True,
                ablate_visual_ring=ablate_visual_ring, ablate_fatigue=ablate_fatigue, rng=replay_rng,
            )
            control_targets = {*control["visited_lineage_ids"], control["landed_lineage_id"]}
            crossed_via_semantic = bool(reached_cross_targets - control_targets)
        crossed = start_id is not None and any(other is not None and other != start_id for other in (*visited, landed_id))
        angle = _angle(start, x)
        deflected = crossed or (ring_impulse + cross_impulse >= p.path_step and angle >= p.path_step)
        sources = {("visual", *key): island for key, island in visual_sources.items()}
        sources.update(cross_sources)
        observations = []
        for (ocean_name, layer, lineage), island in sources.items():
            ocean = visual if ocean_name == "visual" else semantic
            archive = ocean.layers[3].get(lineage)
            provenance_complete &= bool(
                archive is not None and island.obs_ids and set(island.obs_ids) <= set(archive.obs_ids)
            )
            observations.append({"ocean": ocean_name, "layer": layer, "lineage_id": lineage,
                                 "obs_ids": list(island.obs_ids)})
        result = {
            "x_start": start, "x_end": x, "residual_dir": normalize(momentum),
            "initial_nearest_lineage_id": nearest, "initial_lineage_id": start_id,
            "landed_in_island_region": landing is not None, "landed_lineage_id": landed_id,
            "landed_layer": landing[0] if landing else -1, "deflection_angle_rad": angle,
            "crossed_islands": crossed, "crossed_via_semantic": crossed_via_semantic,
            "visited_lineage_ids": visited, "hit_layers_trace": [entry["hit_layer"] for entry in trace],
            "aesthetic_level": (3 if deflected else 1) if landing else (2 if deflected else 0),
            "min_dist_to_any_old_point": visual._material_distance(x),
            "step_explanations": trace, "source_obs_ids": observations,
            "provenance_complete": provenance_complete,
        }
        if write_back and landing:
            step = self._episode_step(None)
            if landing[0] == 3:
                cold_hits.add(landed_id)
            path = visited if visited and visited[-1] == landed_id else [*visited, landed_id]
            visual._observe(x.copy(), step=step, routed=landed_id, wake=sorted(cold_hits), visited=path)
            semantic.advance(step)
            self._cool_cross_to(step)
            for sid, share in fatigue_share.items():
                semantic._fatigue[sid] += self.params.sem_fatigue_on_cross * share
                for layer in semantic.layers:
                    if sid in layer:
                        layer[sid].fatigue = semantic._fatigue[sid]
            semantic._invalidate()
        return result
