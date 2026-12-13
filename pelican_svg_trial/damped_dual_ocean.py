"""Bounded, provenance-preserving semantic bridges for the photo trial."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dual_ocean import AdaptiveOcean, DualOcean
from ocean_kernel import IslandHit, tangent


class ArchiveEntryHit(IslandHit):
    """An off-domain probe supported by the nearest available photo archive."""


class PhotoVisualOcean(AdaptiveOcean):
    """Allow an off-domain render to enter by its closest active photo archive."""

    archive_entry = False

    def _archive_hit(self, x, deep_think, ablate_fatigue):
        p = self.params
        best = None
        for island in self.layers[3].values():
            heat = p.cold_heat * math.log1p(island.contact_count)
            activity = max(0.0, heat - self._kappa(3, deep_think, ablate_fatigue) * island.fatigue)
            if activity < self._activity_gate(3, deep_think):
                continue
            raw = float(x @ island.center)
            if best is None or raw > best.raw_similarity:
                # The unrelaxed margins retain the kernel's restoring force
                # when this cosine basin starts outside its native capture cap.
                best = ArchiveEntryHit(3, island, raw, raw, self.adaptive_probe_overlap,
                                       activity, heat, island.fatigue)
        return best

    def _descent(self, x, deep_think, ablate_fatigue, *, obs_id=None, audit=False):
        layer, hits, fatigued, evaluated = super()._descent(
            x, deep_think, ablate_fatigue, obs_id=obs_id, audit=audit)
        if self.archive_entry and not hits:
            hit = self._archive_hit(x, deep_think, ablate_fatigue)
            if hit is not None:
                return 3, [hit], fatigued, evaluated
        return layer, hits, fatigued, evaluated

    def _forces(self, x, hits, fatigued, effective, deep_think, ablate_fatigue, sources):
        result = super()._forces(x, hits, fatigued, effective, deep_think, ablate_fatigue, sources)
        for hit, entry in zip(hits, result[3]):
            if isinstance(hit, ArchiveEntryHit):
                entry["archive_entry_cosine"] = hit.raw_similarity
        return result

    def _region(self, x):
        nearest, region = super()._region(x)
        if not self.archive_entry:
            return nearest, region
        if region and region[1].island_id in self._effective(True, False):
            return nearest, region
        _, hits, _, _ = self._descent(x, True, False)
        if hits:
            hit = max(hits, key=lambda item: item.overlap)
            return nearest, (hit.layer, hit.island)
        return nearest, None


class DampedDualOcean(DualOcean):
    """Reuse the parent trajectory, visual forces, observation and write-back."""

    def __init__(self, d_v, d_s, params=None, *, visual_adaptive=None, semantic_adaptive=None):
        super().__init__(d_v, d_s, params, visual_adaptive=visual_adaptive, semantic_adaptive=semantic_adaptive)
        self.visual = PhotoVisualOcean(d_v, self.params.kernel, adaptive=visual_adaptive)

    def clone(self):
        return deepcopy(self)

    def _cross_degrees(self):
        # A dictionary key already identifies a unique visual/semantic pair.
        return Counter(sid for _, sid in self.cross_edges)

    @staticmethod
    def _idf(degree):
        return 1.0 / (1.0 + math.log1p(degree))

    @staticmethod
    def _unit_cap(values):
        total = math.fsum(values)
        scale = 1.0 / max(1.0, total)
        # Respect the bound even when the scaled weights round upward.
        while max(sum(value * scale for value in values),
                  math.fsum(value * scale for value in values)) > 1.0:
            scale = math.nextafter(scale, 0.0)
        return scale

    def _bridge(self, x, hits, carried, vis_eff, sem_eff, forward, reverse, ring,
                excluded, competing, gain, sources):
        degrees = self._cross_degrees()
        damped = {sid: (layer, island, activity / (1.0 + activity) * self._idf(degrees[sid]))
                  for sid, (layer, island, activity) in sem_eff.items()}
        # A mature source may split its impulse across several co-occurrences.
        # Repeated observations strengthen their relative share of that impulse.
        edge_scale = {sid: 1.0 / max(1.0, math.fsum(w for _, w in outgoing))
                      for sid, outgoing in ring.items()}
        transitions = {sid: [(target, weight * edge_scale[sid]) for target, weight in outgoing]
                       for sid, outgoing in ring.items()}
        # The parent applies the target activity both to direct injection and
        # to every receiving ring hop. The source of each hop is already damped.
        force, activated, targets, raw_scale = super()._bridge(
            x, hits, carried, vis_eff, damped, forward, reverse, transitions,
            excluded, competing, gain, sources,
        )
        bound = self._unit_cap([entry["activation"] for entry in activated])
        for entry in activated:
            degree = degrees[entry["lineage_id"]]
            entry.update(cross_degree=degree, idf=self._idf(degree),
                         unbounded_activation=entry["activation"], normalization_scale=bound)
            entry["activation"] *= bound
            for hop in entry["from_semantic_ring"]:
                source, target = sorted((hop["semantic_id"], entry["lineage_id"]))
                hop["observed_ring_weight"] = self.semantic.ring_edges[source, target]

        # One common factor scales all pull weights. Recompute their shared
        # denominator before applying the normalized force to the trajectory.
        raw_mass = math.fsum(t["weight"] * t["alignment_weight"] for t in targets)
        scale = gain / (2.0 + bound * raw_mass)
        force_factor = bound * scale / raw_scale
        for target in targets:
            target["weight"] *= bound
            target["force_norm"] *= force_factor
            for term in target["from_semantic"]:
                term["weight"] *= bound
        return force * force_factor, activated, targets, scale

    def _verify_bridge(self, x, hits, previous, carried, activated, targets, force, scale,
                       gain, excluded, competing, sources):
        degrees = self._cross_degrees()
        bound = self._unit_cap([entry["unbounded_activation"] for entry in activated])
        if (carried != {sid: mass * self.params.sem_state_decay for sid, mass in previous.items()}
                or sum(entry["activation"] for entry in activated) > 1.0
                or not math.isclose(scale * (2 + sum(t["weight"] * t["alignment_weight"]
                                                       for t in targets)), gain)):
            return False
        by_id = {entry["lineage_id"]: entry for entry in activated}
        if not carried.keys() <= by_id.keys():
            return False
        hit_activity = {hit.lineage_id: hit.activity for hit in hits}
        direct = {}
        for entry in activated:
            sid, layer = entry["lineage_id"], entry["layer"]
            island = sources["semantic", layer, sid]
            view = self.semantic._view(layer)
            heat = next(value for candidate, value in zip(view.islands, view.heat) if candidate is island)
            # The supplied activity may come from the ablated-fatigue control.
            activities = (max(0.0, heat - self.semantic._kappa(layer, False, ablated) * island.fatigue)
                          for ablated in (False, True))
            possible = (a / (1.0 + a) * self._idf(degrees[sid]) for a in activities)
            if (entry["cross_degree"] != degrees[sid] or entry["idf"] != self._idf(degrees[sid])
                    or entry["normalization_scale"] != bound
                    or entry["activation"] != entry["unbounded_activation"] * bound
                    or not any(math.isclose(entry["activity"], a) for a in possible)):
                return False
            for path in entry["from_visual"]:
                vid, edge = path["visual_id"], path["edge_weight"]
                if (self.cross_edges.get((vid, sid)) != edge or vid not in hit_activity
                        or not math.isclose(path["activation"], hit_activity[vid] * edge * entry["activity"])):
                    return False
            direct[sid] = math.fsum(path["activation"] for path in entry["from_visual"])
        ring = self.semantic._ring()
        for sid, entry in by_id.items():
            hops = entry["from_semantic_ring"]
            for hop in hops:
                source = hop["semantic_id"]
                raw = self.semantic.ring_edges.get(tuple(sorted((source, sid))))
                if raw is None or raw != hop["observed_ring_weight"]:
                    return False
                transition = raw / max(1.0, math.fsum(w for _, w in ring[source]))
                expected = self.params.sem_ring_hop_gain * direct[source] * transition * entry["activity"]
                if not (math.isclose(transition, hop["ring_weight"]) and math.isclose(expected, hop["activation"])):
                    return False
            retained = carried.get(sid, 0.0)
            total = math.fsum([retained, direct[sid], *(hop["activation"] for hop in hops)])
            if (retained != entry["carried_activation"] or bool(hops) != entry["via_ring_hop"]
                    or not math.isclose(total, entry["unbounded_activation"])):
                return False

        alignment = self._projection_alignment(x, (
            (row["lineage_id"], sources["visual", row["layer"], row["lineage_id"]]) for row in targets
        )) if competing else {}
        rebuilt = np.zeros(self.visual.d)
        for target in targets:
            vid, terms = target["lineage_id"], target["from_semantic"]
            if vid in excluded or target["via_semantic_ids"] != [term["semantic_id"] for term in terms]:
                return False
            for term in terms:
                sid, weight = term["semantic_id"], term["edge_weight"]
                if (self.cross_edges.get((vid, sid)) != weight
                        or not math.isclose(term["weight"], by_id[sid]["activation"] * weight)):
                    return False
            weight = math.fsum(term["weight"] for term in terms)
            aligned = alignment.get(vid, 1.0)
            island = sources["visual", target["layer"], vid]
            pull = scale * weight * aligned * tangent(x, island.center)
            if (not math.isclose(weight, target["weight"]) or aligned != target["alignment_weight"]
                    or not math.isclose(float(np.linalg.norm(pull)), target["force_norm"])):
                return False
            rebuilt += pull
        return bool(np.allclose(rebuilt, force, rtol=1e-12, atol=1e-14))

    def fall_dual_selection_line(self, *args, **kwargs):
        result = super().fall_dual_selection_line(*args, **kwargs)
        totals = []
        for entry in result["step_explanations"]:
            state = {item["lineage_id"]: item["activation"] for item in entry["activated_semantics"]}
            total = sum(state.values())
            if not 0.0 <= total <= 1.0:
                raise ArithmeticError(f"Semantic state exceeded its unit budget: {total}")
            entry.update(semantic_state=state, semantic_state_sum=total)
            totals.append(total)
        result["max_semantic_state_sum"] = max(totals)
        return result

    def seed_from_semantic_query(self, query_sem_vecs, deep_think=True):
        """Project per-anchor semantic probes through actual, weighted bridges."""
        sem_eff = self.semantic._effective(deep_think, False)
        vis_eff = self.visual._effective(deep_think, False)
        degrees = self._cross_degrees()
        if not degrees:
            raise ValueError("A semantic seed requires observed cross-ocean edges")
        hits, semantic_weights = [], defaultdict(float)
        for index, vector in enumerate(query_sem_vecs):
            query = self.semantic._unit(vector)
            probe = self.semantic.probe_layer_descent(query, deep_think=deep_think)
            native_ids = {hit.lineage_id for hit in probe["triggered"]}
            matches = []
            for sid in sorted(degrees):
                layer, island, activity = sem_eff.get(
                    sid, (3, self.semantic.layers[3][sid], self.params.kernel.cold_heat),
                )
                cosine = float(np.clip(query @ island.center, -1, 1))
                affinity = max(0.0, cosine - self.semantic.raw_floor) / (1.0 - self.semantic.raw_floor)
                weight = affinity * activity * self._idf(degrees[sid])
                if weight > 0:
                    matches.append(self._seed_match(sid, layer, island, cosine, weight, degrees[sid], native_ids))
            if not matches:
                # Keep an unsupported anchor visible in the provenance without
                # forcing a weak semantic association onto the starting vector.
                hits.append({"query_index": index, "native_hit_layer": probe["hit_layer"], "matches": []})
                continue
            total = math.fsum(match["weight"] for match in matches)
            for match in matches:
                match["query_weight"] = match["weight"] / total
                semantic_weights[match["lineage_id"]] += match["weight"]
            matches.sort(key=lambda match: -match["weight"])
            hits.append({"query_index": index, "native_hit_layer": probe["hit_layer"], "matches": matches})

        if not semantic_weights:
            raise ValueError("No task anchor matched a bridged semantic island")
        sem_total = math.fsum(semantic_weights.values())
        terms = defaultdict(list)
        for (vid, sid), edge in sorted(self.cross_edges.items()):
            if sid in semantic_weights:
                terms[vid].append({"semantic_id": sid, "edge_weight": edge,
                                   "weight": edge * semantic_weights[sid] / sem_total})
        vis_total = math.fsum(term["weight"] for row in terms.values() for term in row)
        x = np.zeros(self.visual.d)
        visual_sources = []
        for vid, bridges in terms.items():
            layer, island, _ = vis_eff.get(vid, (3, self.visual.layers[3][vid], 0.0))
            weight = math.fsum(term["weight"] for term in bridges) / vis_total
            x += weight * island.center
            visual_sources.append({"lineage_id": vid, "layer": layer, "weight": weight,
                                   "obs_ids": list(island.obs_ids), "cross_edges": bridges})
        visual_sources.sort(key=lambda row: -row["weight"])
        return self.visual._unit(x), {
            "queries": hits,
            "semantic_activations": dict(sorted(((sid, w / sem_total) for sid, w in semantic_weights.items()),
                                                 key=lambda pair: -pair[1])),
            "visual_sources": visual_sources,
        }

    def _seed_match(self, sid, layer, island, cosine, weight, degree, native_ids):
        return {"lineage_id": sid, "layer": layer, "cosine": cosine, "weight": weight,
                "cross_degree": degree, "idf": self._idf(degree), "native_probe_hit": sid in native_ids,
                "obs_ids": list(island.obs_ids), "labels": list(self.semantic_labels.get(sid, ()))}

    def fatigue_visual_lineage(self, lineage_id):
        """Raise the lineage's fatigue enough to block its current deep-probe gates."""
        visual = self.visual
        old = visual._fatigue[lineage_id]
        gates = [(depth, heat) for depth in range(4) for island, heat in
                 zip(visual._view(depth).islands, visual._view(depth).heat) if island.island_id == lineage_id]
        blocked = max((heat - visual._activity_gate(depth, True))
                      / visual._kappa(depth, True, False) for depth, heat in gates)
        archive_heat = visual.params.cold_heat * math.log1p(visual.layers[3][lineage_id].contact_count)
        blocked = max(blocked, (archive_heat - visual._activity_gate(3, True))
                      / visual._kappa(3, True, False))
        value = max(old, blocked) + visual.params.fatigue_gain
        visual._fatigue[lineage_id] = value
        for layer in visual.layers:
            if lineage_id in layer:
                layer[lineage_id].fatigue = value
        visual._invalidate()
        return {"lineage_id": lineage_id, "fatigue_before": old, "fatigue_after": value}
