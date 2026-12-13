"""Three independent visual oceans coupled through one damped semantic ocean.

Use the episode methods to ingest observations so the shared clock and source
ledger advance together. Trajectory probes are read-only by default.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np

# Phase 1 stays read-only, even on a first import. Temporarily add project root
# so Phase 2 modules import cleanly from any working directory.
_ROOT = Path(__file__).resolve().parent.parent
_bytecode, _import_path = sys.dont_write_bytecode, sys.path[:]
sys.dont_write_bytecode = True
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
try:
    from dual_ocean import AdaptiveOcean, DualOcean, DualParams, _BackgroundCalibration, sample_dual_params
    from ocean_kernel import normalize, tangent
    from pelican_svg_trial.damped_dual_ocean import DampedDualOcean
finally:
    sys.dont_write_bytecode = _bytecode
    sys.path[:] = _import_path
del _bytecode, _import_path


EYE_NAMES = ("struct", "color", "tex")
MULTI_EYE_PARAMETER_RANGES = {
    "eye_dominance_gamma": (1.1, 1.9),
    "eye_dominance_inertia": (0.25, 0.50),
    "cross_resonance_gain": (0.8, 1.8),
    "eye_fatigue_on_dominant": (0.15, 0.35),
    "text_prior_alpha": (0.35, 0.75),
}
_VISUAL = "visual_cooccurrence"
_TEXT = "text_reading"
_SEMANTIC_INCREMENT = 0.6


@dataclass(frozen=True)
class MultiEyeParams:
    """A shared Phase 1 climate and five symmetric multi-eye parameters."""

    dual: DualParams = field(default_factory=DualParams)
    eye_dominance_gamma: float = 1.50
    eye_dominance_inertia: float = 0.375
    cross_resonance_gain: float = 1.30
    eye_fatigue_on_dominant: float = 0.25
    text_prior_alpha: float = 0.55

    def __post_init__(self):
        if not math.isfinite(self.eye_dominance_gamma) or self.eye_dominance_gamma <= 0:
            raise ValueError("eye_dominance_gamma must be finite and positive")
        if not 0 <= self.eye_dominance_inertia < 1 or not 0 <= self.text_prior_alpha <= 1:
            raise ValueError("expected inertia in [0, 1) and text alpha in [0, 1]")
        for value in (self.cross_resonance_gain, self.eye_fatigue_on_dominant):
            if not math.isfinite(value) or value < 0:
                raise ValueError("resonance gain and dominant-eye fatigue must be finite and nonnegative")


def sample_multi_eye_params(rng, n_draws):
    """Independently sample each kernel, bridge and dominance parameter."""
    rng = np.random.default_rng(rng)
    duals = sample_dual_params(rng, n_draws)
    columns = {key: rng.uniform(*bounds, size=n_draws) for key, bounds in
               MULTI_EYE_PARAMETER_RANGES.items()}
    return [MultiEyeParams(dual, **{key: column[i] for key, column in columns.items()})
            for i, dual in enumerate(duals)]


@dataclass(frozen=True)
class _SemanticObservation:
    step: int
    lineage: int
    obs_id: str
    vector: np.ndarray
    label: str | None
    source: str


@dataclass(frozen=True)
class _SemanticFatigue:
    lineage: int
    increment: float


def _set_fatigue(ocean, lineage, value):
    ocean._fatigue[lineage] = value
    for layer in ocean.layers:
        if lineage in layer:
            layer[lineage].fatigue = value
    ocean._invalidate()


class MultiEyeAdaptiveOcean(AdaptiveOcean):
    """AdaptiveOcean whose background quantiles calibrate on between-lineage pairs.

    In coherent single-channel streams (where 2-4 large islands account for >25% of
    observations), all-pair quantiles are contaminated by within-island pairs and
    push the probe gate inside the island itself, blinding the most coherent eye.
    Calibrating on unsupervised between-lineage pairs (lineage_i != lineage_j)
    eliminates self-blinding while preserving exact spherical-cap open-sea immunity.
    """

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
        lineages = np.array([lid for _, lid, _ in sample], dtype=np.int64)
        raw = np.clip(bg @ bg.T, -1.0, 1.0)
        valid = raw <= 0.9999
        between = valid & (lineages[:, None] != lineages[None, :])
        between_tri = np.triu(between, k=1)
        between_raw = raw[between_tri]
        if between_raw.size < 6:
            # Too few distinct lineages to estimate an inter-island background:
            # fall back cleanly to Phase-1 MemoryOcean spherical-cap gates.
            return None

        k = min(self.params.background_k, n - 1)
        ranked = np.partition(np.where(valid, raw, -np.inf), -k, axis=1)[:, -k:]
        kept = np.isfinite(ranked)
        density = np.where(kept, ranked, 0.0).sum(axis=1) / np.maximum(1, kept.sum(axis=1))
        csls = 2.0 * raw - density[:, None] - density[None, :]
        between_csls = csls[between_tri]
        top_three = np.sort(np.where(valid, csls, -np.inf), axis=1)[:, -3:]
        nn_csls = top_three[np.isfinite(top_three)]

        # Calibrate gates on between-lineage background, floored by Phase-1 kernel gates
        # so open-sea immunity is never relaxed below the spherical-cap guard.
        merge = max(self.params.merge_overlap, a.min_merge_overlap,
                    float(np.quantile(between_csls, a.merge_bg_quantile)))
        probe = max(self.params.overlap_threshold,
                    float(np.quantile(between_csls, a.probe_bg_quantile)) - a.quantile_floor_margin)
        floor = max(0.22, float(np.median(between_raw)),
                    float(np.quantile(between_raw, a.raw_floor_quantile)))

        between_csls.setflags(write=False)
        nn_csls.setflags(write=False)
        bg.setflags(write=False)
        self._bg_quantiles = _BackgroundCalibration(
            self.bg_version, n, bg, {entry[0]: i for i, entry in enumerate(sample)},
            between_csls, nn_csls, floor, merge, probe,
        )
        return self._bg_quantiles


class MultiEyeDualOcean:
    """Independent Phase 1 eyes with endogenous competition and shared semantics.

    `eye_adaptive` may be a shared AdaptiveParams or a mapping by eye name.
    The insertion order of eye_dims determines the eye indices.
    """

    def __init__(self, eye_dims: dict[str, int], d_s: int, params: MultiEyeParams | None = None,
                 *, eye_adaptive=None, semantic_adaptive=None):
        self.params = params if params is not None else MultiEyeParams()
        kernel = self.params.dual.kernel
        self.eye_names = tuple(eye_dims.keys())
        self.eyes = {
            eye: MultiEyeAdaptiveOcean(dim, kernel, adaptive=eye_adaptive.get(eye)
                                       if isinstance(eye_adaptive, Mapping) else eye_adaptive)
            for eye, dim in eye_dims.items()
        }
        self.semantic = MultiEyeAdaptiveOcean(d_s, kernel, adaptive=semantic_adaptive)
        self.cross_edges: dict[str, dict[tuple[int, int], float]] = {eye: {} for eye in self.eyes}
        self.visual_labels: dict[str, dict[int, list[str]]] = {eye: {} for eye in self.eyes}
        self.semantic_labels: dict[int, list[str]] = {}
        self.semantic_edge_sources: dict[tuple[int, int], dict[str, float]] = {}
        self.semantic_node_sources: dict[int, dict[str, int]] = {}
        self.text_records: dict[str, dict] = {}
        self.ablated_eyes: set[str] = set()
        self._visual_ring: dict[tuple[int, int], float] = {}
        self._text_ring: dict[tuple[int, int], list[str]] = {}
        self._semantic_history: list[int | _SemanticObservation | _SemanticFatigue] = []
        self._step = -1
        self._next_obs = 0
        self._next_doc = 0
        self._image_ids: set[str] = set()

    @property
    def step(self):
        return max(self._step, self.semantic.step, *(ocean.step for ocean in self.eyes.values()))

    def clone(self):
        """Return an independent snapshot, including the episode ledger."""
        return deepcopy(self)

    def _episode_step(self, step):
        return DualOcean._episode_step(self, step)

    def _sync_semantic_ring(self, *, prune=False):
        """Publish the decayed contributions that make up each semantic edge."""
        decay_rate = self.params.dual.kernel.ring_decay
        sources, ring = {}, {}
        for edge in dict.fromkeys((*self._visual_ring, *self._text_ring)):
            visual = self._visual_ring.get(edge, 0.0)
            records = (self.text_records[doc] for doc in self._text_ring.get(edge, ()))
            text = math.fsum(record["edge_increments"][edge]
                             * math.exp(-decay_rate * (self._step - record["step"]))
                             for record in records)
            weight = visual + text
            if weight <= (1e-5 if prune else 0.0):
                self._visual_ring.pop(edge, None)
                self._text_ring.pop(edge, None)
                continue
            sources[edge] = {_VISUAL: visual, _TEXT: text}
            ring[edge] = weight
        self.semantic_edge_sources = sources
        self.semantic.ring_edges = ring
        self.semantic._ring_adjacency = None

    def advance(self, step=None):
        """Cool all oceans and their edges on the shared episode clock."""
        step = self._episode_step(step)
        elapsed = step - max(0, self._step)
        self._step = step
        for ocean in self.eyes.values():
            ocean.advance(step)
        self.semantic.advance(step)
        self._semantic_history.append(step)
        if elapsed:
            dual = self.params.dual
            cross_scale = math.exp(-dual.cross_decay * elapsed)
            for eye, edges in self.cross_edges.items():
                self.cross_edges[eye] = {edge: w * cross_scale for edge, w in edges.items()
                                         if w * cross_scale >= 1e-5}
            semantic_scale = math.exp(-dual.kernel.ring_decay * elapsed)
            self._visual_ring = {edge: w * semantic_scale for edge, w in self._visual_ring.items()}
            self._sync_semantic_ring(prune=True)

    def _prepare_semantics(self, sem_vecs, sem_labels):
        vectors = [self.semantic._unit(vector) for vector in sem_vecs]
        labels = [None] * len(vectors) if sem_labels is None else list(sem_labels)
        if len(labels) != len(vectors) or any(label is not None and not isinstance(label, str)
                                              for label in labels):
            raise ValueError("expected one string or None per semantic vector")
        return vectors, labels

    def _track_semantic_observation(self, event):
        counts = self.semantic_node_sources.setdefault(event.lineage, {_VISUAL: 0, _TEXT: 0})
        counts[event.source] += 1
        DualOcean._track_label(self.semantic_labels, event.lineage, event.label)

    def _observe_semantics(self, vectors, labels, obs_ids, source):
        lineages = []
        for vector, label, obs_id in zip(vectors, labels, obs_ids):
            # All semantic edges are written by the source ledger.
            self.semantic._recent.clear()
            sid = self.semantic._observe(vector, obs_id, self.step)
            event = _SemanticObservation(self.step, sid, obs_id, vector, label, source)
            self._semantic_history.append(event)
            self._track_semantic_observation(event)
            lineages.append(sid)
        self.semantic._recent.clear()
        return lineages

    def observe_multimodal(self, eye_vecs, sem_vecs, obs_id=None, sem_labels=None, vis_label=None, step=None):
        """Observe every enabled eye and the image's tags as one episode."""
        step = self._episode_step(step)
        enabled = self.eyes.keys() - self.ablated_eyes
        if set(eye_vecs) - self.eyes.keys() or enabled - eye_vecs.keys():
            raise ValueError("expected one vector for each enabled eye")
        visual = {eye: ocean._unit(eye_vecs[eye]) for eye, ocean in self.eyes.items() if eye in enabled}
        vectors, labels = self._prepare_semantics(sem_vecs, sem_labels)
        if vis_label is not None and not isinstance(vis_label, str):
            raise ValueError("vis_label must be a string or None")

        def observation_ids(image_id):
            return [f"image:{len(image_id)}:{image_id}:tag:{i}" for i in range(len(vectors))]

        def taken(candidate, tag_ids):
            return (candidate in self._image_ids
                    or any(candidate in ocean._obs_ids for ocean in self.eyes.values())
                    or any(tag_id in self.semantic._obs_ids for tag_id in tag_ids))

        next_obs = self._next_obs
        if obs_id is None:
            obs_id = f"observation-{next_obs}"
            while taken(obs_id, observation_ids(obs_id)):
                next_obs += 1
                obs_id = f"observation-{next_obs}"
            next_obs += 1
        elif not isinstance(obs_id, str) or taken(obs_id, observation_ids(obs_id)):
            raise ValueError("obs_id must be a unique string")
        self._next_obs = next_obs
        self.advance(step)
        self._image_ids.add(obs_id)

        vis_ids = {}
        for eye, vector in visual.items():
            vid = self.eyes[eye]._observe(vector, obs_id, step)
            vis_ids[eye] = vid
            DualOcean._track_label(self.visual_labels[eye], vid, vis_label)
        sem_ids = self._observe_semantics(vectors, labels, observation_ids(obs_id), _VISUAL)
        unique = sorted(set(sem_ids))
        for eye, vid in vis_ids.items():
            edges = self.cross_edges[eye]
            for sid in unique:
                edge = vid, sid
                edges[edge] = edges.get(edge, 0.0) + self.params.dual.cross_edge_increment
        for edge in combinations(unique, 2):
            self._visual_ring[edge] = self._visual_ring.get(edge, 0.0) + _SEMANTIC_INCREMENT
        self._sync_semantic_ring()
        return {"obs_id": obs_id, "vis_lineage_ids": vis_ids, "sem_lineage_ids": sem_ids}

    def observe_text_episode(self, sem_vecs, sem_labels=None, doc_id=None, alpha=None, step=None):
        """Ingest semantic tags only, with an alpha-scaled increment per pair."""
        step = self._episode_step(step)
        if doc_id is not None and (not isinstance(doc_id, str) or not doc_id or doc_id in self.text_records):
            raise ValueError("doc_id must be a unique nonempty string")
        alpha = self.params.text_prior_alpha if alpha is None else float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("text alpha must be in [0, 1]")
        vectors, labels = self._prepare_semantics(sem_vecs, sem_labels)
        next_doc = self._next_doc
        if doc_id is None:
            while f"document-{next_doc}" in self.text_records:
                next_doc += 1
            doc_id = f"document-{next_doc}"
            next_doc += 1
        obs_ids = [f"text:{len(doc_id)}:{doc_id}:tag:{i}" for i in range(len(vectors))]
        if any(obs_id in self.semantic._obs_ids for obs_id in obs_ids):
            raise ValueError("semantic observation ID already exists")
        self.advance(step)
        self._next_doc = next_doc
        sem_ids = self._observe_semantics(vectors, labels, obs_ids, _TEXT)
        increments = dict.fromkeys(combinations(sorted(set(sem_ids)), 2), alpha * _SEMANTIC_INCREMENT)
        record = {"doc_id": doc_id, "source": _TEXT, "step": step, "alpha": alpha,
                  "sem_ids": sem_ids, "obs_ids": obs_ids,
                  "edge_increments": increments}
        self.text_records[doc_id] = record
        if alpha:
            for edge in increments:
                self._text_ring.setdefault(edge, []).append(doc_id)
        self._sync_semantic_ring()
        return deepcopy(record)

    def ablate_eye(self, eye_name):
        """Disable an eye and clear all of its semantic bridges."""
        if eye_name not in self.eyes or eye_name in self.ablated_eyes:
            return False
        self.ablated_eyes.add(eye_name)
        self.cross_edges[eye_name].clear()
        return True

    def ablate_cross_edge(self, eye_name, vis_id, sem_id):
        return self.cross_edges[eye_name].pop((vis_id, sem_id), None) is not None

    def ablate_visual_lineage(self, eye_name, lineage_id, *, preserve_calibration=False):
        """Remove a visual lineage, optionally retaining its calibration sample."""
        ocean = self.eyes[eye_name]
        background, version, quantiles = ocean._background, ocean.bg_version, ocean._bg_quantiles
        if not ocean.ablate_lineage(lineage_id):
            return False
        if preserve_calibration:
            ocean._background, ocean.bg_version, ocean._bg_quantiles = background, version, quantiles
        self.visual_labels[eye_name].pop(lineage_id, None)
        self.cross_edges[eye_name] = {edge: weight for edge, weight in self.cross_edges[eye_name].items()
                                     if edge[0] != lineage_id}
        return True

    def ablate_semantic_lineage(self, sem_id):
        if not self.semantic.ablate_lineage(sem_id):
            return False
        self.semantic_labels.pop(sem_id, None)
        self.semantic_node_sources.pop(sem_id, None)
        self._semantic_history = [event for event in self._semantic_history
                                  if isinstance(event, int) or event.lineage != sem_id]
        self._remove_semantic_edges({sem_id})
        self._sync_semantic_ring()
        return True

    def _remove_semantic_edges(self, removed):
        self._visual_ring = {edge: w for edge, w in self._visual_ring.items() if removed.isdisjoint(edge)}
        self._text_ring = {edge: docs for edge, docs in self._text_ring.items() if removed.isdisjoint(edge)}
        for eye, edges in self.cross_edges.items():
            self.cross_edges[eye] = {edge: w for edge, w in edges.items() if edge[1] not in removed}

    def ablate_text_episode(self, doc_id):
        """Remove exactly the document's edge masses and raw observations.

        Replay the retained observations through the Phase 1 sieves at their
        original steps and lineage IDs. A shared lineage keeps its identity;
        its representatives, heat, fatigue and calibration lose the removed text.
        """
        record = self.text_records.pop(doc_id, None)
        if record is None:
            return False
        for edge in record["edge_increments"]:
            docs = self._text_ring.get(edge, [])
            if doc_id in docs:
                docs.remove(doc_id)
                if not docs:
                    del self._text_ring[edge]
        erased = set(record["obs_ids"])
        old = self.semantic
        history = [event for event in self._semantic_history
                   if not isinstance(event, _SemanticObservation) or event.obs_id not in erased]
        retained = {event.lineage for event in history if isinstance(event, _SemanticObservation)}
        self._semantic_history = [event for event in history if not isinstance(event, _SemanticFatigue)
                                  or event.lineage in retained]
        self.semantic = MultiEyeAdaptiveOcean(old.d, old.params, adaptive=old.adaptive,
                                              use_local_scale=old.use_local_scale)
        self.semantic_labels.clear()
        self.semantic_node_sources.clear()
        for event in self._semantic_history:
            if isinstance(event, int):
                self.semantic.advance(event)
            elif isinstance(event, _SemanticObservation):
                self.semantic._fatigue.setdefault(event.lineage, 0.0)
                self.semantic._recent.clear()
                self.semantic._observe(event.vector, event.obs_id, event.step, routed=event.lineage)
                self._track_semantic_observation(event)
            elif event.lineage in self.semantic._fatigue:
                _set_fatigue(self.semantic, event.lineage,
                             self.semantic._fatigue[event.lineage] + event.increment)
        self.semantic._recent.clear()
        self.semantic._obs_ids = old._obs_ids - erased
        self.semantic._next_lineage, self.semantic._next_obs = old._next_lineage, old._next_obs
        self._remove_semantic_edges(set(old.layers[3]) - retained)
        self._sync_semantic_ring()
        return True

    def fatigue_visual_lineage(self, eye_name, lineage_id):
        """Raise fatigue just beyond the current deep-probe activity gates."""
        ocean = self.eyes[eye_name]
        old = ocean._fatigue[lineage_id]
        thresholds = [(heat - ocean._activity_gate(depth, True)) / ocean._kappa(depth, True, False)
                      for depth in range(4) for island, heat in
                      zip(ocean._view(depth).islands, ocean._view(depth).heat)
                      if island.island_id == lineage_id]
        value = max([old, *thresholds]) + ocean.params.fatigue_gain
        _set_fatigue(ocean, lineage_id, value)
        return {"lineage_id": lineage_id, "fatigue_before": old, "fatigue_after": value}

    def fatigue_eye_shallow(self, eye_name, factor=1.0):
        """Scale the fatigue dose needed to block each currently active shallow lineage."""
        factor = float(factor)
        if not math.isfinite(factor) or factor < 0:
            raise ValueError("fatigue factor must be finite and nonnegative")
        ocean = self.eyes[eye_name]
        changes = []
        shallow = defaultdict(float)
        for depth in range(3):
            view = ocean._view(depth)
            for island, heat, mass in zip(view.islands, view.heat, view.mass):
                if mass >= ocean.params.mass_thresholds[depth]:
                    gate = ocean._activity_gate(depth, False)
                    threshold = (heat - gate) / ocean._kappa(depth, False, False)
                    shallow[island.lineage_id] = max(shallow[island.lineage_id], threshold)
        for lineage, (depth, _, _) in ocean._effective(False, False).items():
            if depth == 3:
                continue
            old = ocean._fatigue[lineage]
            value = old + factor * (max(0.0, shallow[lineage] - old) + ocean.params.fatigue_gain)
            changes.append({"lineage_id": lineage, "fatigue_before": old, "fatigue_after": value})
        for change in changes:
            _set_fatigue(ocean, change["lineage_id"], change["fatigue_after"])
        return changes

    def _degrees(self, eyes):
        return Counter(sid for eye in eyes for _, sid in self.cross_edges[eye])

    def _semantic_paths(self, active, vis_eff, sem_eff, ablate_semantic_ring):
        forward = {eye: defaultdict(list) for eye in active}
        reverse = {eye: defaultdict(list) for eye in active}
        for eye in active:
            for (vid, sid), weight in self.cross_edges[eye].items():
                if sid in sem_eff:
                    forward[eye][vid].append((sid, weight))
                    if vid in vis_eff[eye]:
                        reverse[eye][sid].append((vid, weight))
        transitions = {}
        if not ablate_semantic_ring:
            for sid, outgoing in self.semantic._ring().items():
                denom = max(1.0, math.fsum(w for _, w in outgoing))
                transitions[sid] = []
                for target, weight in outgoing:
                    if target not in sem_eff or weight <= 0:
                        continue
                    edge = min(sid, target), max(sid, target)
                    text_w = self.semantic_edge_sources.get(edge, {}).get(_TEXT, 0.0)
                    transitions[sid].append(
                        (target, weight / denom, min(1.0, max(0.0, text_w / weight))))
        return forward, reverse, transitions

    def _shares(self, raw, previous):
        peak = max(raw.values())
        if peak == 0.0:
            return dict.fromkeys(raw, 0.0)
        powered = {eye: (value / peak)**self.params.eye_dominance_gamma for eye, value in raw.items()}
        total = math.fsum(powered.values())
        inertia = self.params.eye_dominance_inertia if previous else 0.0
        # A failed gate has no share, even if that eye dominated the last step.
        mixed = {eye: ((1 - inertia) * weight / total + inertia * previous.get(eye, 0.0))
                 if raw[eye] > 0 else 0.0 for eye, weight in powered.items()}
        scale = math.fsum(mixed.values())
        return {eye: weight / scale for eye, weight in mixed.items()}

    def _activate_semantics(self, paths, dominance, carried, sem_eff, degrees, transitions):
        """Apply the Phase 1 damped bridge with a source split on each hop."""
        direct, hops = defaultdict(list), defaultdict(list)
        for eye, terms in paths.items():
            for sid, vid, edge, mass in terms:
                direct[sid].append({"eye": eye, "visual_id": vid, "edge_weight": edge,
                                    "activation": dominance[eye] * mass})
        for sid, entries in direct.items():
            drive = math.fsum(entry["activation"] for entry in entries)
            for target, weight, text_fraction in transitions.get(sid, ()):
                activation = self.params.dual.sem_ring_hop_gain * drive * weight * sem_eff[target][2]
                hops[target].append({"semantic_id": sid, "ring_weight": weight, "activation": activation,
                                     "source_fractions": {_VISUAL: 1 - text_fraction, _TEXT: text_fraction}})
        activated = []
        for sid in sorted(carried.keys() | direct.keys() | hops.keys()):
            layer, island, activity = sem_eff[sid]
            retained = carried.get(sid, {_VISUAL: 0.0, _TEXT: 0.0})
            inputs, arrivals = direct.get(sid, []), hops.get(sid, [])
            raw_visual = math.fsum([retained[_VISUAL], *(row["activation"] for row in inputs),
                                    *(row["activation"] * row["source_fractions"][_VISUAL] for row in arrivals)])
            raw_text = math.fsum([retained[_TEXT],
                                  *(row["activation"] * row["source_fractions"][_TEXT] for row in arrivals)])
            raw_total = raw_visual + raw_text
            if raw_total <= 0.0:
                continue
            activated.append({
                "lineage_id": sid, "layer": layer, "activity": activity, "cross_degree": degrees[sid],
                "idf": DampedDualOcean._idf(degrees[sid]), "unbounded_activation": raw_total,
                "from_visual": inputs, "from_semantic_ring": arrivals,
                "carried_activation": math.fsum(retained.values()), "obs_ids": list(island.obs_ids),
                "labels": list(self.semantic_labels.get(sid, ())),
                "node_source_counts": dict(self.semantic_node_sources[sid]),
                "source_fractions": {_VISUAL: raw_visual / raw_total, _TEXT: raw_text / raw_total},
            })
        cap = DampedDualOcean._unit_cap([row["unbounded_activation"] for row in activated])
        for row in activated:
            row["normalization_scale"] = cap
            row["activation"] = row["unbounded_activation"] * cap
        return activated

    def _semantic_pull(self, eye, x, hits, activated, effective, reverse, gain):
        terms = defaultdict(list)
        excluded = {hit.lineage_id for hit in hits}
        for row in activated:
            sid = row["lineage_id"]
            for vid, weight in reverse.get(sid, ()):
                if vid not in excluded:
                    terms[vid].append({"semantic_id": sid, "edge_weight": weight,
                                       "weight": row["activation"] * weight})
        cosine = {vid: float(x @ effective[vid][1].center) for vid in terms}
        best = max(cosine.values(), default=0.0)
        width = max(1.0 - self.eyes[eye].raw_floor, np.finfo(float).eps)
        alignment = {vid: math.exp((value - best) / width) if not hits else 1.0
                     for vid, value in cosine.items()}
        weights = {vid: math.fsum(term["weight"] for term in paths) for vid, paths in terms.items()}
        scale = gain / (2 + math.fsum(weight * alignment[vid] for vid, weight in weights.items()))
        force, targets = np.zeros_like(x), []
        for vid, weight in weights.items():
            layer, island, _ = effective[vid]
            pull = scale * weight * alignment[vid] * tangent(x, island.center)
            force += pull
            targets.append({"lineage_id": vid, "layer": layer, "weight": weight,
                            "alignment_weight": alignment[vid], "force_norm": float(np.linalg.norm(pull)),
                            "obs_ids": list(island.obs_ids), "from_semantic": terms[vid]})
        return force, targets, scale

    def fall_multi_eye_selection_line(self, x0_by_eye, steps=44, deep_think=False, write_back=False,
                                     residual_by_eye=None, ablate_eyes=(), ablate_cross=False,
                                     ablate_semantic_ring=False, ablate_visual_ring=False,
                                     ablate_fatigue=False, rng=None):
        """Integrate one trajectory per enabled eye, returning a joint audit trace.

        Random streams depend on the call seed and eye name. Shared semantic
        forces can still change a connected eye's trajectory after ablation.
        """
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        disabled = self.ablated_eyes | set(ablate_eyes)
        if disabled - set(self.eyes):
            raise ValueError("unknown eye in ablate_eyes")
        active = {eye: ocean for eye, ocean in self.eyes.items() if eye not in disabled}
        if active.keys() - x0_by_eye.keys() or x0_by_eye.keys() - self.eyes.keys():
            raise ValueError("expected a starting vector for each active eye")
        residual_by_eye = {} if residual_by_eye is None else residual_by_eye
        dual, kernel = self.params.dual, self.params.dual.kernel
        start = {eye: ocean._unit(x0_by_eye[eye]) for eye, ocean in active.items()}
        x = start.copy()
        momentum, noise = {}, {}
        seed = np.random.default_rng(rng).bit_generator.random_raw(2).tolist()
        for eye, ocean in active.items():
            stream = np.random.default_rng(np.random.SeedSequence([*seed, *eye.encode("ascii")]))
            noise[eye] = stream.normal(size=(steps, ocean.d)) * (kernel.path_noise / math.sqrt(ocean.d))
            residual = residual_by_eye.get(eye)
            if residual is None:
                momentum[eye] = np.zeros(ocean.d)
            else:
                residual = np.asarray(residual, dtype=float)
                if residual.shape != (ocean.d,) or not np.isfinite(residual).all():
                    raise ValueError(f"invalid residual direction for {eye}")
                momentum[eye] = tangent(x[eye], normalize(residual))
        vis_eff = {eye: ocean._effective(deep_think, ablate_fatigue) for eye, ocean in active.items()}
        degrees = self._degrees(active) if not ablate_cross else Counter()
        sem_eff = {sid: (layer, island, a / (1 + a) * DampedDualOcean._idf(degrees[sid]))
                   for sid, (layer, island, a) in self.semantic._effective(False, ablate_fatigue).items()} if degrees else {}
        forward, reverse, transitions = self._semantic_paths(active, vis_eff, sem_eff, ablate_semantic_ring)
        gain = dual.cross_gain * (dual.deep_cross_boost if deep_think else 1.0)
        trace, state, source_state, previous = [], {}, {}, {}
        visited = {eye: [] for eye in active}
        wakes = {eye: set() for eye in active}
        visual_sources = {eye: {} for eye in active}
        dominant_contacts, semantic_fatigue = defaultdict(float), defaultdict(float)
        for index in range(steps):
            descents, quality, paths = {}, dict.fromkeys(self.eyes, 0.0), {}
            raw, resonance = quality.copy(), dict.fromkeys(self.eyes, 1.0)
            carried = {sid: {src: mass * dual.sem_state_decay for src, mass in shares.items()}
                       for sid, shares in source_state.items()}
            for eye, ocean in active.items():
                layer, hits, fatigued, _ = ocean._descent(x[eye], deep_think, ablate_fatigue)
                descents[eye] = layer, hits, fatigued
                floor = ocean.adaptive_probe_overlap
                quality[eye] = math.fsum(h.activity * math.log1p(h.island.contact_count)
                                         * (1 + max(0.0, h.overlap - floor)) for h in hits)
                paths[eye] = [(sid, hit.lineage_id, weight, hit.activity * weight * sem_eff[sid][2])
                              for hit in hits for sid, weight in forward[eye].get(hit.lineage_id, ())
                              if sem_eff[sid][2] > 0]
                direct = math.fsum(mass for _, _, _, mass in paths[eye])
                retained = math.fsum(mass * state.get(sid, 0.0) * dual.sem_state_decay
                                     for sid, _, _, mass in paths[eye])
                resonance[eye] += self.params.cross_resonance_gain * (direct + 2 * retained)
                raw[eye] = quality[eye] * resonance[eye]
            dominance = self._shares(raw, previous)
            if any(dominance.values()):
                previous = dominance
                leader = max(dominance, key=dominance.get)
                # Split tied dominance symmetrically at write-back.
                for eye, share in dominance.items():
                    if share == dominance[leader]:
                        dominant_contacts[eye] += share / steps
            activated = self._activate_semantics(paths, dominance, carried, sem_eff, degrees, transitions)
            state = {row["lineage_id"]: row["activation"] for row in activated}
            state_mass = sum(state.values())
            assert 0.0 <= state_mass <= 1.0
            source_state = {row["lineage_id"]: {src: ratio * row["activation"] for src, ratio in
                            row["source_fractions"].items()} for row in activated}
            source_mass = {src: math.fsum(masses[src] for masses in source_state.values())
                           for src in (_VISUAL, _TEXT)}
            source_total = math.fsum(source_mass.values())
            per_eye = {eye: {"hit_layer": -1, "triggered_lineage_ids": [], "hits": [],
                             "ablated": eye in disabled} for eye in self.eyes}
            for eye, ocean in active.items():
                layer, hits, fatigued = descents[eye]
                if hits:
                    vid = max(hits, key=lambda hit: hit.overlap).lineage_id
                    if not visited[eye] or visited[eye][-1] != vid:
                        visited[eye].append(vid)
                    if layer == 3:
                        wakes[eye].update(hit.lineage_id for hit in hits)
                core, ring, repel, core_info, ring_info, fatigue_info = ocean._forces(
                    x[eye], hits, fatigued, {} if ablate_visual_ring else vis_eff[eye],
                    deep_think, ablate_fatigue, visual_sources[eye])
                cross, pulls, scale = self._semantic_pull(eye, x[eye], hits, activated,
                                                          vis_eff[eye], reverse[eye], gain)
                if write_back and not ablate_fatigue:
                    for target in pulls:
                        if target["force_norm"] > 0:
                            for term in target["from_semantic"]:
                                semantic_fatigue[term["semantic_id"]] += (
                                    dominance[eye] * scale * term["weight"] * target["alignment_weight"]
                                    / (steps * gain))
                position = x[eye]
                drift = kernel.momentum * momentum[eye] + (1 - kernel.momentum) * (core + ring + repel + cross)
                momentum[eye] = drift - float(drift @ position) * position
                perturb = noise[eye][index]
                perturb = perturb - float(perturb @ position) * position
                x[eye] = normalize(position + kernel.path_step * momentum[eye] + perturb)
                per_eye[eye].update(
                    hit_layer=layer, triggered_lineage_ids=[h.lineage_id for h in hits],
                    hits=[{"lineage_id": h.lineage_id, "layer": h.layer, "activity": h.activity,
                           "contact_count": h.island.contact_count, "overlap": h.overlap,
                           "raw_similarity": h.raw_similarity, "obs_ids": list(h.island.obs_ids)} for h in hits],
                    fatigued_overlapping=[[h.layer, h.lineage_id] for h in fatigued],
                    core=core_info, ring=ring_info, fatigue=fatigue_info,
                    pulled_visual_targets=pulls, cross_scale=scale,
                    cross_force_norm=float(np.linalg.norm(cross)), tangent_noise=perturb,
                    noise=noise[eye][index].copy(),
                )
            trace.append({"step": index, "eye_dominance": dominance, "eye_raw_quality": quality,
                          "eye_raw_scores": raw, "eye_resonance": resonance, "per_eye_hits": per_eye,
                          "activated_semantics": activated, "semantic_state": state,
                          "semantic_state_sum": state_mass,
                          "semantic_source_shares": {src: mass / source_total if source_total else 0.0
                                                    for src, mass in source_mass.items()}})

        landings = {eye: ocean._region(x[eye])[1] for eye, ocean in active.items()}
        written = {}
        if write_back and any(landing and visited[eye] for eye, landing in landings.items()):
            self.advance()
            for eye, landing in landings.items():
                if landing is None or not visited[eye]:
                    continue
                layer, island = landing
                vid = island.lineage_id
                if layer == 3:
                    wakes[eye].add(vid)
                history = visited[eye] if visited[eye][-1] == vid else [*visited[eye], vid]
                ocean = self.eyes[eye]
                ocean._observe(x[eye].copy(), step=self.step, routed=vid, wake=sorted(wakes[eye]), visited=history)
                if not ablate_fatigue:
                    extra = self.params.eye_fatigue_on_dominant * dominant_contacts[eye]
                    _set_fatigue(ocean, vid, ocean._fatigue[vid] + extra)
                written[eye] = vid
            for sid, share in semantic_fatigue.items():
                amount = dual.sem_fatigue_on_cross * share
                _set_fatigue(self.semantic, sid, self.semantic._fatigue[sid] + amount)
                self._semantic_history.append(_SemanticFatigue(sid, amount))
        active_rows = [row for row in trace if any(row["eye_dominance"].values())]
        if active_rows:
            eye_dom_mean = {
                eye: math.fsum(row["eye_dominance"][eye] for row in active_rows) / len(active_rows)
                for eye in self.eyes
            }
            dominant_eye = max(eye_dom_mean, key=eye_dom_mean.get)
        else:
            eye_dom_mean = dict.fromkeys(self.eyes, 0.0)
            dominant_eye = None
        sem_active_rows = [row for row in trace if row["semantic_state_sum"] > 0.0]
        if sem_active_rows:
            sem_src_summary = {
                src: math.fsum(row["semantic_source_shares"][src] for row in sem_active_rows) / len(sem_active_rows)
                for src in (_VISUAL, _TEXT)
            }
        else:
            sem_src_summary = {_VISUAL: 0.0, _TEXT: 0.0}
        provenance_ok = all(0.0 <= row["semantic_state_sum"] <= 1.0 for row in trace)
        for eye, sources in visual_sources.items():
            archive_layer = self.eyes[eye].layers[3]
            for (_, vid), island in sources.items():
                arc = archive_layer.get(vid)
                if arc is None or not island.obs_ids or not (set(island.obs_ids) <= set(arc.obs_ids)):
                    provenance_ok = False
        angles = {eye: 2 * math.asin(min(1.0, np.linalg.norm(x[eye] - pos) / 2))
                  for eye, pos in start.items()}
        landed_by_eye = {
            eye: {
                "landed": landings[eye] is not None,
                "lineage_id": landings[eye][1].lineage_id if landings[eye] else None,
                "layer": landings[eye][0] if landings[eye] else -1,
                "angle_rad": angles[eye],
            }
            for eye in active
        }
        return {
            "x_start_by_eye": start, "x_end_by_eye": x,
            "residual_by_eye": {eye: normalize(direction) for eye, direction in momentum.items()},
            "landed_lineage_ids": {eye: landing[1].lineage_id if landing else None
                                   for eye, landing in landings.items()},
            "landed_by_eye": landed_by_eye,
            "any_landed": any(landing is not None for landing in landings.values()),
            "visited_lineage_ids": visited, "committed": any(visited.values()),
            "deflection_angles_rad": angles,
            "eye_dominance": trace[-1]["eye_dominance"],
            "eye_dominance_mean": eye_dom_mean,
            "eye_dominance_final": trace[-1]["eye_dominance"],
            "dominant_eye": dominant_eye,
            "active_step_count": len(active_rows),
            "semantic_source_summary": sem_src_summary,
            "provenance_complete": provenance_ok,
            "step_explanations": trace,
            "max_semantic_state_sum": max(row["semantic_state_sum"] for row in trace),
            "source_obs_ids": {eye: [{"layer": layer, "lineage_id": vid, "obs_ids": list(island.obs_ids)}
                                     for (layer, vid), island in sources.items()]
                               for eye, sources in visual_sources.items()},
            "written_lineage_ids": written, "ablated_eyes": tuple(eye for eye in self.eyes if eye in disabled),
        }

    def seed_from_semantic_query(self, query_sem_vecs, deep_think=True):
        """Project supported semantic anchors into each eye with an observed bridge."""
        active = [eye for eye in self.eyes if eye not in self.ablated_eyes]
        degrees = self._degrees(active)
        if not degrees:
            raise ValueError("a semantic seed requires observed cross-ocean edges")
        sem_eff = self.semantic._effective(deep_think, False)
        queries, weights = [], defaultdict(float)
        for index, vector in enumerate(query_sem_vecs):
            x = self.semantic._unit(vector)
            probe = self.semantic.probe_layer_descent(x, deep_think=deep_think)
            native = {hit.lineage_id for hit in probe["triggered"]}
            matches = []
            for sid, degree in sorted(degrees.items()):
                layer, island, activity = sem_eff.get(
                    sid, (3, self.semantic.layers[3][sid], self.params.dual.kernel.cold_heat))
                cosine = float(np.clip(x @ island.center, -1, 1))
                floor = self.semantic.raw_floor
                affinity = max(0.0, cosine - floor) / max(1 - floor, np.finfo(float).eps)
                idf = DampedDualOcean._idf(degree)
                weight = affinity * activity / (1 + activity) * idf
                if weight > 0:
                    weights[sid] += weight
                    matches.append({"lineage_id": sid, "layer": layer, "cosine": cosine, "weight": weight,
                                    "native_probe_hit": sid in native, "idf": idf, "cross_degree": degree,
                                    "labels": list(self.semantic_labels.get(sid, ())),
                                    "source_counts": dict(self.semantic_node_sources[sid]),
                                    "obs_ids": list(island.obs_ids)})
            queries.append({"query_index": index, "native_hit_layer": probe["hit_layer"], "matches": matches})
        if not weights:
            raise ValueError("no query anchor matched a bridged semantic lineage")
        total = math.fsum(weights.values())
        semantic_activation = {sid: weight / total for sid, weight in weights.items()}
        seeds, sources = {}, {}
        for eye in active:
            ocean = self.eyes[eye]
            effective = ocean._effective(deep_think, False)
            terms = defaultdict(list)
            for (vid, sid), edge in self.cross_edges[eye].items():
                if sid in semantic_activation:
                    terms[vid].append({"semantic_id": sid, "edge_weight": edge,
                                       "weight": edge * semantic_activation[sid]})
            total = math.fsum(row["weight"] for paths in terms.values() for row in paths)
            center, rows = np.zeros(ocean.d), []
            for vid, paths in terms.items():
                layer, island, _ = effective.get(vid, (3, ocean.layers[3][vid], 0.0))
                weight = math.fsum(term["weight"] for term in paths) / total
                center += weight * island.center
                rows.append({"lineage_id": vid, "layer": layer, "weight": weight, "cross_edges": paths,
                             "obs_ids": list(island.obs_ids)})
            sources[eye] = sorted(rows, key=lambda row: -row["weight"])
            if np.linalg.norm(center) > 1e-14:
                seeds[eye] = ocean._unit(center)
        return seeds, {"queries": queries, "semantic_activations": semantic_activation,
                       "visual_sources": sources, "unsupported_eyes": [eye for eye in active if eye not in seeds]}
