r"""VisualOcean V3.0 Track B — Cross-Eye Self-Supervised Memory Transformer (Neural Aesthetic Cortex).

Core departure from deterministic state-machine lookup:
1. Learnable Neural Attention over the Hierarchical MoE Ocean (`L0 / L1 / L2` memory tokens):
   - Projects all 6 heterogeneous eyes (`subject:1920`, `semantic_eye:768`, `comp:128`, `color:128`,
     `material:128`, `space:64`) into a shared `d_model=256` latent space.
   - Extracts active memory islands from the individual's rested `EqualizedFiveOcean` (`L0` spark,
     `L1` accumulation, `L2` long-term) as Key/Value tokens carrying learned `(eye_emb, tier_emb)`
     and continuous `(log_mass, log_heat, fatigue)` embeddings.
   - 4-layer Transformer (8 heads) performs Cross-Eye Self-Attention + Hierarchical Memory
     Cross-Attention (with live fatigue logit masking) + nonlinear GELU FFN.
2. Multimodal Spherical Probability Distribution Output (K=4 Mixture Density Heads):
   - For each actuator eye (`comp`, `color`, `material`, `space`), outputs K=4 mixture weights `pi_k`,
     unit-sphere mode centers `mu_k in S^{d-1}`, and learned concentrations `kappa_k` (epistemic
     pickiness / certainty!).
   - Zero human aesthetic labels & zero style words: trained purely via self-supervised Masked
     Cross-Eye Predictive Coding on the individual's developmental life history (`0->8yr`).
   - Supports arbitrary conditioning masks at inference:
     * Round 1 ("from scratch"): mask all 4 actuators, condition on `subject + semantic_eye + MemoryBank`;
     * Refinement rounds: keep already-`HOLD` actuators visible, predict harmonious conditional
       probability distributions for remaining `SHIFT` actuators!
3. Endogenous Probabilistic Satisfaction & Live L3 Cold-Pool Wake:
   - Evaluates exact log-likelihood of the rendered frame under the individual's learned conditional
     distribution `P_theta` -> high probability = `HOLD`, low probability = `SHIFT` toward sampled mode.
   - Waking a rare childhood L3 memory into L0 appends a live `tier=0` token into the KV bank,
     immediately bending Cross-Attention probabilities in real time!
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
PHASE4_DIR = Path(__file__).resolve().parent
ROOT_DIR = PHASE4_DIR.parent
PHASE2_DIR = ROOT_DIR / "phase2"
for p in (ROOT_DIR, PHASE4_DIR, PHASE2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from five_eye_ocean_v5 import EYE_NAMES_V6, EYE_NAMES_V7, EqualizedFiveOcean
from reality_frame_tags import NUM_SOURCE_MEDIA, island_reality_frame_dist

ACTUATOR_EYES: tuple[str, ...] = ("comp", "color", "material", "space")
ACTUATOR_EYES_V7: tuple[str, ...] = ("comp", "color", "material", "space", "entropy")
EYE_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(EYE_NAMES_V7)}
EYE_DIMS_V21: dict[str, int] = {
    "subject": 1920,
    "comp": 128,
    "color": 128,
    "material": 128,
    "semantic_eye": 768,
    "space": 64,
    "entropy": 96,
}
# Intrinsic effective dimensions (Participation Ratios measured on 10x corpus) for calibrated spherical density
EYE_EFF_DIM: dict[str, float] = {
    "comp": 8.0,
    "color": 7.0,
    "material": 8.0,
    "space": 6.0,
    "entropy": 8.0,
}


def extract_ocean_memory_bank(
    ocean: EqualizedFiveOcean,
    *,
    max_per_eye: dict[str, int] | None = None,
    frame_lookup: dict[str, int] | None = None,
) -> dict:
    """Extract active L0 / L1 / L2 memory islands from a 6-eye or 7-eye EqualizedFiveOcean as KV tokens.

    Strictly read-only on the frozen Phase-1/Phase-2 ocean. Preserves exact tier (`0=L0, 1=L1, 2=L2`),
    normalized dynamics `(log_mass, log_heat, fatigue)`, empirical 5-channel `reality_frame_dist`
    (`lived_reality`, `print_art_magazine`, `film_tv`, `game_virtual`, `literary_imagined`),
    and provenance `obs_ids` for stat decoding.
    """
    active_eyes = tuple(e for e in EYE_NAMES_V7 if e in ocean.eyes)
    if max_per_eye is None:
        max_per_eye = {
            "subject": 44,
            "comp": 40,
            "color": 40,
            "material": 44,
            "semantic_eye": 40,
            "space": 44,
            "entropy": 40,
        }

    tokens: list[dict] = []
    for e in active_eyes:
        oc = ocean.eyes[e]
        p = oc.params
        seen: set[int] = set()
        eye_rows: list[tuple[int, float, dict]] = []

        for L in (0, 1, 2):
            gate = p.activity_thresholds[L] + (p.deep_l0_activity_boost if L == 0 else 0.0)
            kappa = p.deep_kappa if L == 0 else p.fatigue_kappa[L]
            for lid, isl in oc.layers[L].items():
                if lid in seen or not isl.points:
                    continue
                act = max(0.0, float(isl.heat) - kappa * float(isl.fatigue))
                if act < gate and not (L == 0 and float(isl.heat) >= 1.0):
                    continue
                if isl.contact_count < p.mass_thresholds[L] and not (L == 0 and float(isl.heat) >= 1.0):
                    continue
                seen.add(lid)
                vec = np.asarray(isl.center, dtype=np.float32)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-10:
                    vec = vec / nrm
                f_dist = (
                    island_reality_frame_dist(isl.obs_ids, frame_lookup)
                    if frame_lookup is not None
                    else np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                )
                eye_rows.append((
                    L,
                    float(isl.heat) + 0.25 * math.log1p(isl.contact_count),
                    {
                        "eye": e,
                        "eye_id": EYE_TO_IDX[e],
                        "tier_id": L,
                        "lineage_id": int(lid),
                        "vec": vec,
                        "meta": np.array([
                            math.log1p(max(1, isl.contact_count)) / 8.0,
                            math.log1p(max(0.0, float(isl.heat))) / 4.0,
                            min(3.0, max(0.0, float(isl.fatigue))),
                        ], dtype=np.float32),
                        "frame_dist": f_dist,
                        "obs_ids": list(isl.obs_ids[-8:]),
                    },
                ))

        eye_rows.sort(key=lambda r: (r[0], -r[1]))
        cap_e = max_per_eye.get(e, 40)
        for _, _, row in eye_rows[:cap_e]:
            tokens.append(row)

    tier_counts = Counter(t["tier_id"] for t in tokens)
    return {
        "eye_names": active_eyes,
        "tokens": tokens,
        "n_tokens": len(tokens),
        "tier_counts": {f"L{k}": int(tier_counts.get(k, 0)) for k in (0, 1, 2)},
    }


def memory_bank_to_tensors(bank: dict, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Pack heterogeneous per-eye memory tokens into padded tensors for fast batched Cross-Attention."""
    tokens = bank["tokens"]
    eye_names = tuple(bank.get("eye_names", EYE_NAMES_V6))
    M = len(tokens)
    eye_ids = torch.tensor([t["eye_id"] for t in tokens], dtype=torch.long, device=device)
    tier_ids = torch.tensor([t["tier_id"] for t in tokens], dtype=torch.long, device=device)
    metas = torch.tensor(np.stack([t["meta"] for t in tokens]), dtype=torch.float32, device=device)
    frame_dists = torch.tensor(np.stack([t["frame_dist"] for t in tokens]), dtype=torch.float32, device=device)
    fatigues = metas[:, 2].clone()  # (M,)

    per_eye_vecs: dict[str, torch.Tensor] = {}
    per_eye_pos: dict[str, torch.Tensor] = {}
    for e in eye_names:
        idxs = [i for i, t in enumerate(tokens) if t["eye"] == e]
        if idxs:
            per_eye_pos[e] = torch.tensor(idxs, dtype=torch.long, device=device)
            per_eye_vecs[e] = torch.tensor(
                np.stack([tokens[i]["vec"] for i in idxs]), dtype=torch.float32, device=device
            )
        else:
            per_eye_pos[e] = torch.empty((0,), dtype=torch.long, device=device)
            per_eye_vecs[e] = torch.empty((0, EYE_DIMS_V21[e]), dtype=torch.float32, device=device)

    return {
        "n_tokens": M,
        "eye_ids": eye_ids,
        "tier_ids": tier_ids,
        "metas": metas,
        "frame_dists": frame_dists,
        "fatigues": fatigues,
        "per_eye_vecs": per_eye_vecs,
        "per_eye_pos": per_eye_pos,
    }


class MemoryCrossAttnBlock(nn.Module):
    """Transformer block: Cross-Eye Self-Attention + Hierarchical Ocean Memory Cross-Attention + FFN."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 1. Cross-Eye Self-Attention
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # 2. Hierarchical Memory Cross-Attention (explicit Q/K/V so we inspect exact L0/L1/L2 attention weights!)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_mem = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        # Learnable fatigue sensitivity & L0 spark salience boost (both positive via softplus)
        self.fatigue_scale_raw = nn.Parameter(torch.tensor(0.35))
        self.l0_salience_raw = nn.Parameter(torch.tensor(0.65))

        # 3. Nonlinear FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None,
        mem_fatigue: torch.Tensor | None = None,
        mem_is_l0: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # 1. Cross-Eye Self-Attention
        h = self.norm1(x)
        sa, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + sa

        # 2. Memory Cross-Attention (skipped cleanly when ablated in NoMem baseline!)
        attn_weights = None
        if mem is not None and mem.shape[1] > 0:
            B, N, D = x.shape
            M = mem.shape[1]
            q = self.q_proj(self.norm2(x)).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, Dh)
            k = self.k_proj(self.norm_mem(mem)).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(self.norm_mem(mem)).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
            logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, N, M)
            if mem_fatigue is not None:
                f_scale = F.softplus(self.fatigue_scale_raw)
                logits = logits - f_scale * mem_fatigue.view(1, 1, 1, M)
            if mem_is_l0 is not None:
                l0_boost = F.softplus(self.l0_salience_raw)
                logits = logits + l0_boost * mem_is_l0.view(B if mem_is_l0.dim() == 2 else 1, 1, 1, M)
            # Memory-token dropout during training (never drop active L0 sparks!)
            if self.training and M > 16:
                drop_mask = torch.rand((B, 1, 1, M), device=logits.device) < 0.20
                if mem_is_l0 is not None:
                    drop_mask = drop_mask & ~(mem_is_l0.view(B if mem_is_l0.dim() == 2 else 1, 1, 1, M) > 0.5)
                logits = logits.masked_fill(drop_mask, -1e4)
            probs = torch.softmax(logits, dim=-1)
            if return_attn:
                attn_weights = probs.mean(dim=1)  # (B, N, M) averaged across heads
            ctx = torch.matmul(self.attn_drop(probs), v).transpose(1, 2).contiguous().view(B, N, D)
            x = x + self.o_proj(ctx)

        # 3. FFN
        x = x + self.ffn(self.norm3(x))
        return x, attn_weights


class SphericalMixtureHead(nn.Module):
    """K-component multimodal probability distribution on unit sphere S^{d-1}."""

    def __init__(self, d_model: int, out_dim: int, n_modes: int = 4):
        super().__init__()
        self.out_dim = out_dim
        self.n_modes = n_modes
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.pi_head = nn.Linear(d_model, n_modes)
        self.mu_head = nn.Linear(d_model, n_modes * out_dim)
        self.kappa_head = nn.Linear(d_model, n_modes)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        B = h.shape[0]
        z = self.proj(h)
        pi_logits = self.pi_head(z)  # (B, K)
        mu_raw = self.mu_head(z).view(B, self.n_modes, self.out_dim)
        mu = F.normalize(mu_raw, p=2, dim=-1, eps=1e-8)
        # Concentration kappa strictly bounded in [2.5, 36.0] via scaled sigmoid
        kappa = 2.5 + 33.5 * torch.sigmoid(self.kappa_head(z))
        return {"pi_logits": pi_logits, "mu": mu, "kappa": kappa}


class CrossEyeMemoryTransformer(nn.Module):
    """Lightweight Cross-Eye Self-Supervised Memory Transformer (supports 6-eye V3.0 & 7-eye + Reality-Frame V3.2)."""

    def __init__(
        self,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        n_modes: int = 4,
        dropout: float = 0.10,
        use_memory: bool = True,
        eye_names: tuple[str, ...] = EYE_NAMES_V6,
        actuator_eyes: tuple[str, ...] | None = None,
        use_reality_frame: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_modes = n_modes
        self.use_memory = use_memory
        self.eye_names = tuple(eye_names)
        self.actuator_eyes = tuple(
            actuator_eyes
            if actuator_eyes is not None
            else (ACTUATOR_EYES_V7 if "entropy" in self.eye_names else ACTUATOR_EYES)
        )
        self.eye_to_idx = {e: i for i, e in enumerate(self.eye_names)}
        self.use_reality_frame = bool(use_reality_frame)

        self.eye_projs = nn.ModuleDict({
            e: nn.Sequential(
                nn.Linear(EYE_DIMS_V21[e], d_model),
                nn.LayerNorm(d_model),
            )
            for e in self.eye_names
        })
        self.eye_emb = nn.Embedding(len(self.eye_names), d_model)
        self.tier_emb = nn.Embedding(4, d_model)  # L0, L1, L2, L3
        self.meta_proj = nn.Linear(3, d_model)
        if self.use_reality_frame:
            self.frame_proj = nn.Linear(NUM_SOURCE_MEDIA, d_model)
        else:
            self.frame_proj = None
        self.mask_tokens = nn.ParameterDict({
            e: nn.Parameter(torch.randn(1, d_model) * 0.04) for e in self.actuator_eyes
        })

        self.blocks = nn.ModuleList([
            MemoryCrossAttnBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleDict({
            e: SphericalMixtureHead(d_model, EYE_DIMS_V21[e], n_modes=n_modes)
            for e in self.actuator_eyes
        })

    def encode_memory_tokens(self, mem_tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        """Project ocean memory tokens into (1, M, d_model) KV bank (including optional Reality-Frame embedding)."""
        M = int(mem_tensors["n_tokens"])
        device = mem_tensors["eye_ids"].device
        mem_h = torch.zeros((M, self.d_model), dtype=torch.float32, device=device)
        for e in self.eye_names:
            pos = mem_tensors["per_eye_pos"].get(e)
            if pos is not None and pos.numel() > 0:
                mem_h[pos] = self.eye_projs[e](mem_tensors["per_eye_vecs"][e])
        mem_h = mem_h + self.eye_emb(mem_tensors["eye_ids"]) + self.tier_emb(mem_tensors["tier_ids"])
        mem_h = mem_h + self.meta_proj(mem_tensors["metas"])
        if self.frame_proj is not None and "frame_dists" in mem_tensors:
            mem_h = mem_h + self.frame_proj(mem_tensors["frame_dists"])
        return mem_h.unsqueeze(0)  # (1, M, d_model)

    def forward(
        self,
        vecs_by_eye: dict[str, torch.Tensor],
        mask_by_eye: dict[str, torch.Tensor],
        mem_tensors: dict[str, torch.Tensor] | None = None,
        *,
        l0_spark_vecs: dict[str, torch.Tensor] | None = None,
        l0_spark_active: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> dict:
        B = next(iter(vecs_by_eye.values())).shape[0]
        device = next(iter(vecs_by_eye.values())).device

        tok_list = []
        for idx_e, e in enumerate(self.eye_names):
            emb_e = self.eye_emb(torch.full((B,), idx_e, dtype=torch.long, device=device))
            proj_e = self.eye_projs[e](vecs_by_eye[e])
            if e in self.actuator_eyes and e in mask_by_eye:
                m = mask_by_eye[e].view(B, 1).float()
                mtok = self.mask_tokens[e].expand(B, -1)
                tok = (1.0 - m) * proj_e + m * mtok + emb_e
            else:
                tok = proj_e + emb_e
            tok_list.append(tok)
        x = torch.stack(tok_list, dim=1)  # (B, n_eyes, d_model)

        mem_kv = None
        mem_fat = None
        mem_is_l0 = None
        if self.use_memory and mem_tensors is not None and mem_tensors["n_tokens"] > 0:
            mem_kv = self.encode_memory_tokens(mem_tensors).expand(B, -1, -1)
            mem_fat = mem_tensors["fatigues"]
            mem_is_l0 = (mem_tensors["tier_ids"] == 0).float()

            if l0_spark_vecs is not None and l0_spark_active is not None:
                spark_toks = []
                t0_emb = self.tier_emb(torch.zeros((B,), dtype=torch.long, device=device))
                meta_spark = torch.tensor([math.log1p(2.0) / 8.0, math.log1p(1.3) / 4.0, 0.0], dtype=torch.float32, device=device)
                meta_emb = self.meta_proj(meta_spark).unsqueeze(0).expand(B, -1)
                for e in self.actuator_eyes:
                    ee = self.eye_emb(torch.full((B,), self.eye_to_idx[e], dtype=torch.long, device=device))
                    spark_toks.append(self.eye_projs[e](l0_spark_vecs[e]) + ee + t0_emb + meta_emb)
                sp_cat = torch.stack(spark_toks, dim=1)  # (B, n_act, D)
                n_sp = len(self.actuator_eyes)
                mem_kv = torch.cat([mem_kv, sp_cat], dim=1)
                mem_fat = torch.cat([mem_fat, torch.zeros((n_sp,), dtype=torch.float32, device=device)], dim=0)
                base_l0 = mem_is_l0.unsqueeze(0).expand(B, -1)
                sp_l0 = l0_spark_active.view(B, 1).float().expand(B, n_sp)
                mem_is_l0 = torch.cat([base_l0, sp_l0], dim=1)

        attn_maps = []
        for blk in self.blocks:
            x, aw = blk(x, mem_kv, mem_fat, mem_is_l0, return_attn=return_attn)
            if return_attn and aw is not None:
                attn_maps.append(aw)

        x = self.out_norm(x)
        preds = {}
        for e in self.actuator_eyes:
            preds[e] = self.heads[e](x[:, self.eye_to_idx[e], :])

        return {
            "preds": preds,
            "attn_maps": attn_maps,
        }


def spherical_mixture_log_prob(
    pred: dict[str, torch.Tensor],
    target: torch.Tensor,
    eff_dim: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact spherical mixture log-density log p(y | pi, mu, kappa) and per-mode log probs."""
    log_pi = F.log_softmax(pred["pi_logits"], dim=-1)  # (B, K)
    mu = pred["mu"]  # (B, K, d)
    kappa = pred["kappa"]  # (B, K)
    y = F.normalize(target, p=2, dim=-1, eps=1e-8).unsqueeze(1)  # (B, 1, d)
    cos_sim = (mu * y).sum(dim=-1).clamp(-1.0, 1.0)  # (B, K)
    # Chordal Gaussian log-density on S^{d-1} with intrinsic effective dimension `eff_dim`
    comp_logp = -kappa * (1.0 - cos_sim) + 0.5 * eff_dim * torch.log(kappa) - 0.5 * eff_dim * math.log(2.0 * math.pi)
    total_logp = torch.logsumexp(log_pi + comp_logp, dim=-1)  # (B,)
    return total_logp, cos_sim


def compute_multimodal_loss(
    preds: dict[str, dict[str, torch.Tensor]],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Self-supervised Masked Cross-Eye NLL + gentle MoE mode-balance & repulsion regularization."""
    total_nll = torch.tensor(0.0, device=next(iter(targets.values())).device)
    total_reg = torch.tensor(0.0, device=total_nll.device)
    metrics: dict[str, float] = {}
    n_active = 0

    for e in preds.keys():
        m = masks[e]
        if not bool(m.any()):
            continue
        n_active += 1
        logp, cos_sim = spherical_mixture_log_prob(preds[e], targets[e], EYE_EFF_DIM[e])
        mf = m.float()
        nll_e = -(logp * mf).sum() / (mf.sum() + 1e-6)
        total_nll = total_nll + nll_e

        # Mode load-balancing entropy (batch-level + gentle per-sample multimodal diversity floor)
        pi = torch.softmax(preds[e]["pi_logits"][m], dim=-1)  # (Bm, K)
        mean_pi = pi.mean(dim=0)
        ent_pi = -(mean_pi * torch.log(mean_pi + 1e-8)).sum()
        max_ent = math.log(pi.shape[-1])
        balance_pen = max_ent - ent_pi
        sample_ent = -(pi * torch.log(pi + 1e-8)).sum(dim=-1)
        sample_floor_pen = F.relu(math.log(2.45) - sample_ent).mean()

        # Gentle mode-diversity repulsion so K=4 modes represent distinct aesthetic possibilities
        mu_m = preds[e]["mu"][m]  # (Bm, K, d)
        gram = torch.matmul(mu_m, mu_m.transpose(-1, -2))  # (Bm, K, K)
        K = gram.shape[-1]
        off_mask = ~torch.eye(K, dtype=torch.bool, device=gram.device).unsqueeze(0)
        repulse = F.relu(gram.masked_select(off_mask) - 0.72).mean()

        total_reg = total_reg + 0.08 * balance_pen + 0.14 * sample_floor_pen + 0.15 * repulse
        with torch.no_grad():
            best_cos = cos_sim[m].max(dim=-1).values.mean().item()
            metrics[f"{e}_nll"] = round(float(nll_e.item()), 4)
            metrics[f"{e}_topK_cos"] = round(float(best_cos), 4)

    loss = (total_nll + total_reg) / max(1, n_active)
    return loss, metrics


class MemoryTransformerProbeEngine:
    """Inference wrapper for Track B Cross-Eye Memory Transformer (compatible with V2.1/V3.0 creation loop)."""

    def __init__(
        self,
        model: CrossEyeMemoryTransformer,
        ocean: EqualizedFiveOcean,
        *,
        apply_rest_steps: int = 3800,
        device: str = "cpu",
        stats_map: dict | None = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.ocean = ocean.clone()
        if apply_rest_steps > 0:
            self.ocean.advance(int(self.ocean.step) + int(apply_rest_steps))
        self.stats_map = stats_map or {}
        self.bank = extract_ocean_memory_bank(self.ocean)
        self.mem_tensors = memory_bank_to_tensors(self.bank, self.device)
        self._l12_centers_cache: dict[str, tuple[np.ndarray, list[list[str]]]] = {}

    def refresh_memory_bank(self) -> None:
        self.bank = extract_ocean_memory_bank(self.ocean)
        self.mem_tensors = memory_bank_to_tensors(self.bank, self.device)

    def wake_cold_memory(self, eye: str, lineage_id: int) -> bool:
        """Wake an archived L3 memory directly into L0 and refresh Transformer KV bank."""
        ok = bool(self.ocean.eyes[eye].wake_from_cold_pool(lineage_id))
        if ok:
            self.refresh_memory_bank()
        return ok

    def _l12_decoder_bank(self, eye: str) -> tuple[np.ndarray, list[list[str]]]:
        if eye in self._l12_centers_cache:
            return self._l12_centers_cache[eye]
        oc = self.ocean.eyes[eye]
        centers, obs_lists = [], []
        seen = set()
        for L in (0, 1, 2, 3):
            for lid, isl in oc.layers[L].items():
                if lid in seen or not isl.points:
                    continue
                seen.add(lid)
                centers.append(np.asarray(isl.center, dtype=np.float64))
                obs_lists.append(list(isl.obs_ids[-8:]))
        C = np.ascontiguousarray(np.stack(centers), dtype=np.float64) if centers else np.empty((0, oc.d))
        self._l12_centers_cache[eye] = (C, obs_lists)
        return C, obs_lists

    @torch.inference_mode()
    def probe_transformer(
        self,
        x0_by_eye: dict[str, np.ndarray],
        *,
        hold_eyes: set[str] | None = None,
        locked_modes: dict[str, int] | None = None,
        sample_temperature: float = 0.85,
        rng: int | np.random.Generator = 42,
        channel_damping: dict[str, float] | None = None,
    ) -> dict:
        """Predict conditional multimodal probability distributions over unsatisfied actuator eyes.

        - Open-sea immunity check: if BOTH `subject` and `semantic_eye` fail ocean `raw_floor`,
          returns `committed=False` (strict 0/64 open-sea false triggers!).
        - Samples (or selects) a mode from each eye's K=4 spherical distribution `P_theta`.
        - Evaluates endogenous satisfaction from how well the current frame fits `P_theta`.
        """
        t0 = perf_counter()
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(int(rng))
        held = set(hold_eyes or set())

        # Strict open-sea gate on anchor eyes (`subject`, `semantic_eye`)
        anchor_hit = False
        for ae in ("subject", "semantic_eye"):
            oc_a = self.ocean.eyes[ae]
            v_a = np.asarray(x0_by_eye[ae], dtype=np.float64)
            v_a = v_a / max(float(np.linalg.norm(v_a)), 1e-12)
            # Check against L0-L2 memory tokens
            C_a, _ = self._l12_decoder_bank(ae)
            if C_a.shape[0] > 0 and float((C_a @ v_a).max()) >= float(oc_a.raw_floor):
                anchor_hit = True
                break
        if not anchor_hit:
            return {
                "engine": "track_b_memory_transformer",
                "committed": False,
                "eye_satisfaction": {e: 0.0 for e in EYE_NAMES_V6},
                "speaking_weights": {e: 0.0 for e in EYE_NAMES_V6},
                "speaking_tension_rad": {e: 0.0 for e in EYE_NAMES_V6},
                "eye_dominance_mean": {e: 0.0 for e in EYE_NAMES_V6},
                "dominant_eye": None,
                "speaking_leader": None,
                "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
            }

        vecs_t = {
            e: torch.tensor(x0_by_eye[e], dtype=torch.float32, device=self.device).unsqueeze(0)
            for e in EYE_NAMES_V6
        }
        # Condition on subject + semantic_eye + any already-HOLD actuator eyes; mask unsatisfied actuators!
        masks_t = {
            e: torch.tensor([e not in held], dtype=torch.bool, device=self.device)
            for e in ACTUATOR_EYES
        }
        out = self.model(vecs_t, masks_t, self.mem_tensors, return_attn=True)
        preds = out["preds"]

        # Aggregate Cross-Attention mass by memory tier (L0 / L1 / L2) from final Transformer layer
        tier_attn = {"L0": 0.0, "L1": 0.0, "L2": 0.0}
        if out["attn_maps"]:
            last_aw = out["attn_maps"][-1][0].mean(dim=0).cpu().numpy()  # (M,)
            t_ids = self.mem_tensors["tier_ids"].cpu().numpy()
            for t_i in (0, 1, 2):
                tier_attn[f"L{t_i}"] = round(float(last_aw[t_ids == t_i].sum()), 4)

        sampled_targets: dict[str, np.ndarray] = {}
        mode_probs_out: dict[str, list[float]] = {}
        mode_kappas_out: dict[str, list[float]] = {}
        chosen_mode_idx: dict[str, int] = {}
        speaking_tension: dict[str, float] = {e: 0.0 for e in EYE_NAMES_V6}
        speaking_urge: dict[str, float] = {e: 0.0 for e in EYE_NAMES_V6}
        eye_satisfaction: dict[str, float] = {e: 0.70 for e in EYE_NAMES_V6}
        ent_modes: dict[str, float] = {}
        top_contributors: dict[str, list[dict]] = {}

        for e in ACTUATOR_EYES:
            p_e = preds[e]
            logits = p_e["pi_logits"][0].cpu().numpy().astype(np.float64)
            mus = p_e["mu"][0].cpu().numpy().astype(np.float64)  # (K, d)
            kappas = p_e["kappa"][0].cpu().numpy().astype(np.float64)  # (K,)

            # Softmax probabilities with temperature
            scaled = (logits - logits.max()) / max(0.05, float(sample_temperature))
            pi = np.exp(scaled)
            pi /= float(pi.sum()) + 1e-12
            mode_probs_out[e] = [round(float(v), 4) for v in pi]
            mode_kappas_out[e] = [round(float(v), 2) for v in kappas]
            h_nats = float(-np.sum(pi * np.log(pi + 1e-12)))
            ent_modes[e] = round(math.exp(h_nats), 2)

            # Sample a target mode from P_theta on initial probe; honor `locked_modes` across
            # refinement rounds (unless that mode's probability collapsed < 0.05) to avoid mid-painting whiplash.
            if locked_modes is not None and e in locked_modes and 0 <= int(locked_modes[e]) < len(pi) and pi[int(locked_modes[e])] >= 0.05:
                k_pick = int(locked_modes[e])
            else:
                k_pick = int(gen.choice(len(pi), p=pi))
            chosen_mode_idx[e] = k_pick
            mu_pick = mus[k_pick]
            sampled_targets[e] = mu_pick

            # Endogenous satisfaction: align target distance consistently with both the chosen mode `mu_pick`
            # and the closest high-probability mode so following decoded cues monotonically improves satisfaction.
            x_cur = np.asarray(x0_by_eye[e], dtype=np.float64)
            x_cur = x_cur / max(float(np.linalg.norm(x_cur)), 1e-12)
            sims_k = np.clip(mus @ x_cur, -1.0, 1.0)
            best_valid_k = int(np.argmax(sims_k + 0.15 * np.log(pi + 1e-6)))
            ang_pick = math.acos(float(np.clip(np.dot(x_cur, mu_pick), -1.0, 1.0)))
            ang_best = math.acos(float(np.clip(np.dot(x_cur, mus[best_valid_k]), -1.0, 1.0)))
            if ang_pick <= ang_best:
                target_ang = ang_pick
                k_ref = k_pick
            else:
                target_ang = ang_best
                k_ref = best_valid_k
            # Natural learned angular scale sigma_k = sqrt(eff_dim / (1.4 * kappa_k)), aligned to [0.84, 1.35] rad
            r_learned = math.sqrt(EYE_EFF_DIM[e] / max(1.0, 1.4 * float(kappas[k_ref])))
            r_ref = max(0.84, min(1.35, r_learned))
            damp = float((channel_damping or {}).get(e, 1.0))
            urge = max(0.0, (target_ang / r_ref) * damp)
            speaking_tension[e] = round(target_ang, 4)
            speaking_urge[e] = round(urge, 4)
            eye_satisfaction[e] = round(math.exp(-0.5 * urge * urge), 4)

            # Decode sampled continuous neural target `mu_pick` into soft nearest L1+L2 exemplars
            C_e, obs_e = self._l12_decoder_bank(e)
            if C_e.shape[0] > 0:
                d_sims = C_e @ mu_pick
                top_j = np.argsort(-d_sims)[:4]
                w_d = np.exp((d_sims[top_j] - float(d_sims[top_j].max())) / 0.08)
                w_d /= float(w_d.sum()) + 1e-12
                top_contributors[e] = [
                    {"prob": round(float(w_d[u]), 4), "obs_ids": obs_e[int(top_j[u])]}
                    for u in range(len(top_j))
                ]
            else:
                top_contributors[e] = []

        # Speaking weights proportional to urge^gamma
        gamma = float(self.ocean.params.eye_dominance_gamma)
        raw_spk = {e: (speaking_urge[e] ** gamma) if speaking_urge[e] > 0 else 0.0 for e in EYE_NAMES_V6}
        tot_spk = sum(raw_spk.values())
        spk_w = {e: round(raw_spk[e] / tot_spk, 4) if tot_spk > 1e-12 else 0.0 for e in EYE_NAMES_V6}
        spk_leader = max(spk_w, key=spk_w.get) if tot_spk > 1e-12 else None

        # Dominance from inverse uncertainty (certainty share across actuators)
        certs = {e: float(np.max(mode_kappas_out[e])) for e in ACTUATOR_EYES}
        tot_c = sum(certs.values()) or 1.0
        dom_mean = {e: round(certs[e] / tot_c, 4) if e in ACTUATOR_EYES else 0.0 for e in EYE_NAMES_V6}
        dom_eye = max(dom_mean, key=dom_mean.get)

        return {
            "engine": "track_b_memory_transformer",
            "committed": True,
            "x_out_by_eye": {**{e: np.asarray(x0_by_eye[e], dtype=np.float64) for e in EYE_NAMES_V6}, **sampled_targets},
            "sampled_targets": sampled_targets,
            "mode_probs": mode_probs_out,
            "mode_kappas": mode_kappas_out,
            "chosen_mode_idx": chosen_mode_idx,
            "effective_modes": ent_modes,
            "tier_attention_mass": tier_attn,
            "top_contributors": top_contributors,
            "eye_dominance_mean": dom_mean,
            "dominant_eye": dom_eye,
            "speaking_weights": spk_w,
            "speaking_leader": spk_leader,
            "speaking_tension_rad": speaking_tension,
            "speaking_urge": speaking_urge,
            "eye_satisfaction": eye_satisfaction,
            "novelty_rad_to_nearest_island": {
                e: round(math.acos(float(np.clip((self._l12_decoder_bank(e)[0] @ sampled_targets[e]).max(), -1.0, 1.0))), 4)
                for e in ACTUATOR_EYES
            },
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
        }
