r"""Phase-4 / V1.0 Fifth Eye: Frozen Bilingual Multimodal Semantic Eye (`semantic_eye`).

Implements Architecture Spec (Option A):
- Frozen `google/siglip2-base-patch16-224` (768-dim shared image + multilingual text space,
  natively supporting Chinese & English Chain-of-Thought, stage reports, and rendered images).
- Zero fine-tuning, zero manual keyword dictionaries, CPU-safe (does NOT contend with local GPU LLM VRAM).
- Supports zero-leakage modality-specific unsupervised DC centering (`mean_img_vec` and `mean_txt_vec`
  frozen strictly on the 260 `p2_*` Phase-2 baseline items) to align image and text spheres onto one
  isotropic unit hypersphere.
- Exposes unified unit-hypersphere encoding for:
  1. `encode_text(text)` / `encode_texts(texts)` -> L2-normalized 768d vector(s) for live CoT & stage reports
  2. `encode_image(img)` / `encode_path(path)`   -> L2-normalized 768d vector for rendered Canvas / corpus images
  3. `encode_joint(img, text)`                   -> objective equal-norm fusion of rendered image + stage report
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True

SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-224"
SEMANTIC_EYE_DIM = 768


def _to_unit_np(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / n if n > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def _extract_feature_tensor(out):
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    return out


class SemanticEye:
    """Frozen bilingual multimodal semantic eye (SigLIP2-base-patch16-224, 768d)."""

    name = "semantic_eye"
    dim = SEMANTIC_EYE_DIM

    def __init__(
        self,
        model_id: str = SIGLIP2_MODEL_ID,
        device: str = "cpu",
        lazy: bool = True,
        mean_vec: np.ndarray | None = None,
        mean_img_vec: np.ndarray | None = None,
        mean_txt_vec: np.ndarray | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None
        self._torch = None
        self.mean_vec = None if mean_vec is None else np.asarray(mean_vec, dtype=np.float64)
        self.mean_img_vec = (
            self.mean_vec if mean_img_vec is None else np.asarray(mean_img_vec, dtype=np.float64)
        )
        self.mean_txt_vec = (
            self.mean_vec if mean_txt_vec is None else np.asarray(mean_txt_vec, dtype=np.float64)
        )
        self._subject_prompt_cache: dict[str, np.ndarray] = {}
        if not lazy:
            self._load()

    def load_frozen_means(self, npz_path: str | Path) -> None:
        z = np.load(npz_path)
        self.mean_img_vec = z["mu_img"].astype(np.float64)
        self.mean_txt_vec = z["mu_txt"].astype(np.float64)
        self.mean_vec = self.mean_img_vec

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        offline = any(
            os.environ.get(key, "").strip().lower() in {"1", "true", "yes", "on"}
            for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        )
        # Prefer a complete local snapshot. On a cache miss the Hub can download
        # the missing files, unless the caller explicitly chose offline mode.
        revision = os.environ.get("VISUALOCEAN_HF_REVISION_SIGLIP2", "").strip() or None

        def load(factory):
            kwargs = {"local_files_only": True, "trust_remote_code": False}
            if revision is not None:
                kwargs["revision"] = revision
            try:
                return factory.from_pretrained(self.model_id, **kwargs)
            except OSError as exc:
                if offline:
                    raise OSError(
                        f"Missing cached files for {self.model_id}. Clear HF_HUB_OFFLINE "
                        "and TRANSFORMERS_OFFLINE for the first run, or provide HF_HUB_CACHE."
                    ) from exc
                kwargs["local_files_only"] = False
                return factory.from_pretrained(self.model_id, **kwargs)

        self._processor = load(AutoProcessor)
        self._model = load(AutoModel)
        self._model.eval()
        self._model.to(self.device)

    def _post(self, vecs: np.ndarray, *, apply_centering: bool = False, modality: str = "image") -> np.ndarray:
        v = _to_unit_np(vecs)
        if apply_centering:
            mu = self.mean_txt_vec if modality == "text" else self.mean_img_vec
            if mu is not None:
                v = _to_unit_np(v - mu)
        return v

    def encode_texts(self, texts: Sequence[str], *, apply_centering: bool = False) -> np.ndarray:
        self._load()
        cleaned = [str(t or "").strip() or " " for t in texts]
        inputs = self._processor(
            text=cleaned,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            feats = _extract_feature_tensor(self._model.get_text_features(**inputs))
            arr = feats.detach().cpu().float().numpy()
        return self._post(arr, apply_centering=apply_centering, modality="text")

    def encode_text(self, text: str, *, apply_centering: bool = False) -> np.ndarray:
        return self.encode_texts([text], apply_centering=apply_centering)[0]

    def encode_images(self, images: Sequence[Image.Image], *, apply_centering: bool = False) -> np.ndarray:
        self._load()
        rgbs = [im.convert("RGB") for im in images]
        inputs = self._processor(images=rgbs, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            feats = _extract_feature_tensor(self._model.get_image_features(**inputs))
            arr = feats.detach().cpu().float().numpy()
        return self._post(arr, apply_centering=apply_centering, modality="image")

    def encode_image(self, image: Image.Image, *, apply_centering: bool = False) -> np.ndarray:
        return self.encode_images([image], apply_centering=apply_centering)[0]

    def encode_path(self, path: str | Path, *, apply_centering: bool = False) -> np.ndarray:
        with Image.open(path) as im:
            return self.encode_image(im, apply_centering=apply_centering)

    def encode_joint(
        self,
        image: Image.Image,
        text: str,
        *,
        apply_centering: bool = False,
    ) -> dict[str, np.ndarray | float]:
        """Encode both rendered image & text report in the same frozen semantic sphere,
        reporting their direct cross-modal alignment (image-vs-report honesty score) and
        equal-norm joint vector (zero arbitrary manual channel bias).
        """
        vi_raw = self.encode_image(image, apply_centering=False)
        vt_raw = self.encode_text(text, apply_centering=False)
        raw_align = float(np.dot(vi_raw, vt_raw))
        if apply_centering and self.mean_img_vec is not None and self.mean_txt_vec is not None:
            vi = self._post(vi_raw, apply_centering=True, modality="image")
            vt = self._post(vt_raw, apply_centering=True, modality="text")
            cen_align = float(np.dot(vi, vt))
            vj = _to_unit_np(vi + vt)
        else:
            vi, vt = vi_raw, vt_raw
            cen_align = raw_align
            vj = _to_unit_np(vi + vt)
        return {
            "img_vec": vi,
            "txt_vec": vt,
            "joint_vec": vj,
            "img_txt_alignment": round(raw_align, 4),
            "img_txt_alignment_centered": round(cen_align, 4),
        }

    def score_subjects(
        self,
        image_or_vec: Image.Image | np.ndarray,
        subject_prompts: dict[str, str],
    ) -> dict[str, float]:
        """Compute raw SigLIP2 cross-modal presence scores for core task subjects (task-agnostic)."""
        if isinstance(image_or_vec, np.ndarray):
            vi = _to_unit_np(image_or_vec)
        else:
            vi = self.encode_image(image_or_vec, apply_centering=False)
        scores: dict[str, float] = {}
        for key, prompt in subject_prompts.items():
            if prompt not in self._subject_prompt_cache:
                self._subject_prompt_cache[prompt] = self.encode_text(prompt, apply_centering=False)
            scores[key] = round(float(np.dot(vi, self._subject_prompt_cache[prompt])), 4)
        return scores

    @staticmethod
    def check_subject_retention(
        prev_scores: dict[str, float] | None,
        curr_scores: dict[str, float],
        *,
        min_prev: float = 0.075,
        max_rel_drop: float = 0.40,
        max_abs_drop: float = 0.035,
    ) -> dict:
        """Stage-boundary Subject-Retention Guard: catches accidental subject disappearance
        during multi-stage code refactoring (e.g., dropping `drawCat()` while adding textures).

        Flags a subject only when it was clearly present in Stage `s-1` (`prev >= min_prev`)
        AND dropped sharply in Stage `s` (both `prev - curr >= max_abs_drop` AND relative drop >= `max_rel_drop`).
        """
        if not prev_scores:
            return {"passed": True, "dropped": [], "dropped_details": ""}
        dropped: list[str] = []
        details: list[str] = []
        for k, prev_v in prev_scores.items():
            if k not in curr_scores:
                continue
            curr_v = float(curr_scores[k])
            prev_f = float(prev_v)
            abs_drop = prev_f - curr_v
            rel_drop = abs_drop / max(prev_f, 1e-6)
            if prev_f >= min_prev and abs_drop >= max_abs_drop and rel_drop >= max_rel_drop:
                dropped.append(k)
                details.append(f"{k}({prev_f:+.3f}->{curr_v:+.3f}, -{rel_drop:.0%})")
        return {
            "passed": len(dropped) == 0,
            "dropped": dropped,
            "dropped_details": ", ".join(details),
        }
