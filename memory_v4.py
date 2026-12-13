# -*- coding: utf-8 -*-
"""memory_v4.py —— 四层背包记忆 + 逐层向下查询（机制版，不生成图）

规则（按 2026-11-01 对齐）：
  · 一种东西一个槽；同种再看见 -> 层数(count)+1，不占新槽。
  · 看见即收（4 个候选全收），不做选择。
  · 每层累计 X_L 次注入压缩一次：精华留在本层（count 归 1，n_folded 累加），
    原始个体整体下沉一层。
  · 冷池（第 4 层）永不压缩，无限容量，只进不出。
  · 层内槽位超容量 -> 最弱的槽整个下沉一层。
  · 检索：从短期开始逐层向下，某层最近邻距离 <= 该层阈值即停。
    阈值按该层距离分布的分位数标定（分值统一，避免"原始总比均值近"的偏差）。

用法：
  python memory_v4.py --replay out_A --child 0      # 用 Run A 的轨迹重放
"""
import os, sys, json, math, hashlib, argparse
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
IMGCACHE = os.path.join(ROOT, "imgcache")
IMG_SIZE, STEPS, GUIDANCE = 768, 24, 7.0
MODEL_SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_EYE = "vit_small_patch14_dinov2.lvd142m"
CANDS = 4


def cache_path(prompt, seed):
    key = hashlib.md5(f"{MODEL_SDXL}|{IMG_SIZE}|{STEPS}|{GUIDANCE}|{prompt}|{seed}".encode(),
                      usedforsecurity=False).hexdigest()
    return os.path.join(IMGCACHE, key + ".png")


# ---------------- 槽 / 层 ----------------
class Slot:
    __slots__ = ("kind", "layer", "count", "n_folded", "proto", "raws",
                 "raw_ids", "prototype_ids", "prototype_sum")

    def __init__(self, kind, layer):
        self.kind = kind
        self.layer = layer
        self.count = 0        # 本压缩周期内注入次数
        self.n_folded = 0     # 历史上被折叠进来的样本总数（压缩不清零）
        self.proto = None     # 精华
        self.raws = []        # 待压缩的原始个体
        self.raw_ids = []
        self.prototype_ids = []
        self.prototype_sum = None

    @property
    def strength(self):
        return self.n_folded + self.count


class Layer:
    def __init__(self, idx, cap, thresh):
        self.idx = idx
        self.cap = cap          # None = 无限
        self.thresh = thresh
        self.slots = {}         # kind -> Slot
        self.inj = 0            # 距上次压缩累计的注入数
        self.n_compress = 0

    def proto_matrix(self):
        ps = [s.proto for s in self.slots.values() if s.proto is not None]
        return np.stack(ps) if ps else None

    def raw_matrix(self):
        rs = [r for s in self.slots.values() for r in s.raws]
        return np.stack(rs) if rs else None


class Memory:
    def __init__(self, X0=8, mult=8, caps=(16, 32, 64, None), verbose=False):
        self.layers = [Layer(i, caps[i], X0 * (mult ** i)) for i in range(4)]
        self.layers[3].thresh = None       # 冷池永不压缩
        self.verbose = verbose
        self.history = []                  # 每步：(层槽数tuple, 冷池碎片数)
        self.observation_vectors = {}

    # ---- 查询（在吸收之前调用）----
    def query(self, x):
        d = []
        for i, L in enumerate(self.layers):
            if i < 3:
                M = L.proto_matrix()
            else:
                M = L.raw_matrix()
            if M is None or len(M) == 0:
                d.append(np.inf)
            else:
                d.append(float(np.min(1.0 - M @ x)))
        return d, self.layer_sizes()

    def layer_sizes(self):
        s = tuple(len(L.slots) for L in self.layers[:3])
        return s + (sum(len(s2.raws) for s2 in self.layers[3].slots.values()),)

    # ---- 吸收 ----
    def observe(self, kind, x, observation_id=None):
        if observation_id is not None:
            if observation_id in self.observation_vectors:
                raise ValueError(f"Observation already recorded: {observation_id}")
            self.observation_vectors[observation_id] = x
        L0 = self.layers[0]
        s = L0.slots.get(kind)
        if s is None:
            s = Slot(kind, 0); L0.slots[kind] = s
        s.raws.append(x); s.count += 1
        s.raw_ids.append(observation_id)
        L0.inj += 1
        if L0.inj >= L0.thresh:
            self._compress(0)
        self._enforce(0)

    def _compress(self, i):
        L = self.layers[i]
        if i >= 3:
            return
        moved = {}
        for kind, s in list(L.slots.items()):
            if not s.raws:
                continue
            if any(ref is not None for ref in s.raw_ids):
                self._merge_prototype(s, s.raw_ids)
            else:
                ess = np.mean(np.stack(s.raws), axis=0)
                ess /= (np.linalg.norm(ess) + 1e-9)
                s.proto = ess.astype(np.float32)
            s.n_folded += len(s.raws)
            s.count = 1
            moved[kind] = (s.raws, s.raw_ids)
            s.raws = []
            s.raw_ids = []
        L.inj = 0
        L.n_compress += 1
        if i + 1 <= 3:
            self._push(i + 1, moved)
            if i + 1 < 3 and self.layers[i + 1].inj >= self.layers[i + 1].thresh:
                self._compress(i + 1)
            self._enforce(i + 1)

    def _push(self, j, moved):
        L = self.layers[j]
        for kind, (raws, raw_ids) in moved.items():
            t = L.slots.get(kind)
            if t is None:
                t = Slot(kind, j); L.slots[kind] = t
            t.raws.extend(raws); t.count += len(raws)
            t.raw_ids.extend(raw_ids)
            L.inj += len(raws)

    def _merge_prototype(self, slot, observation_ids):
        present = set(slot.prototype_ids)
        added = [ref for ref in observation_ids if ref is not None and ref not in present]
        if not added:
            return
        total = np.sum(np.stack([self.observation_vectors[ref] for ref in added]), axis=0)
        slot.prototype_sum = total if slot.prototype_sum is None else slot.prototype_sum + total
        slot.prototype_ids.extend(added)
        slot.proto = (slot.prototype_sum / (np.linalg.norm(slot.prototype_sum) + 1e-9)).astype(np.float32)

    def _enforce(self, i):
        L = self.layers[i]
        if L.cap is None or len(L.slots) <= L.cap:
            return
        while len(L.slots) > L.cap:
            kind = min(L.slots, key=lambda k: (L.slots[k].strength, L.slots[k].count))
            s = L.slots.pop(kind)
            s.layer = i + 1
            if i + 1 > 3:
                return
            self._push(i + 1, {kind: (s.raws, s.raw_ids)})
            s.raws = []
            s.raw_ids = []
            T = self.layers[i + 1]
            t = T.slots[kind]
            t.n_folded += s.n_folded
            if s.prototype_sum is not None:
                self._merge_prototype(t, s.prototype_ids)
            else:
                t.proto = s.proto if t.proto is None else t.proto
            t.count += s.count
            if (t.prototype_ids or any(ref is not None for ref in t.raw_ids)) and T.thresh is not None and T.inj >= T.thresh:
                self._compress(i + 1)
            self._enforce(i + 1)


# ---------------- 眼睛 ----------------
class Eye:
    def __init__(self, device="cuda"):
        import timm, torch
        self.torch = torch
        self.model = timm.create_model(MODEL_EYE, pretrained=True).eval().to(device)
        self.device = device

    def embed_paths(self, paths, whole=False):
        import torchvision.transforms as T
        from PIL import ImageOps
        tf = T.Compose([T.Resize((518, 518)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        out = []
        with self.torch.no_grad():
            for p in paths:
                with Image.open(p) as source:
                    if whole:
                        source.draft("RGB", (518, 518))
                        img = ImageOps.pad(ImageOps.exif_transpose(source).convert("RGB"),
                                           (518, 518), color=(124, 116, 104))
                    else:
                        img = source.convert("RGB")
                if not whole:
                    w, h = img.size
                    cw, ch = int(w * 0.64), int(h * 0.64)
                    img = img.crop(((w - cw) // 2, (h - ch) // 2,
                                    (w - cw) // 2 + cw, (h - ch) // 2 + ch))
                x = tf(img).unsqueeze(0).to(self.device)
                f = self.model.forward_features(x)
                cls, grid = f[:, 0], f[:, 1:]
                hh = int(math.sqrt(grid.shape[1]))
                q = hh // 3
                idx = [(q + q * i) * hh + (q + q * j) for i in range(2) for j in range(2)]
                v = self.torch.cat([cls] + [grid[:, k] for k in idx], dim=1)
                v = v.float().cpu().numpy().ravel().astype(np.float32)
                out.append(v / (np.linalg.norm(v) + 1e-8))
        return np.stack(out)


def load_trail(out, child):
    f = os.path.join(out, f"c{child}_trail.jsonl")
    return [json.loads(l) for l in open(f, encoding="utf-8")]


def get_embeddings(trail, tag):
    npz = os.path.join(ROOT, f"emb_{tag}.npz")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)
        return z["E"], [tuple(x) for x in z["miss"]]

    paths, miss = [], []
    for r in trail:
        for k in range(CANDS):
            p = cache_path(r["p"], r["seed0"] + k)
            if os.path.exists(p):
                paths.append(p)
            else:
                paths.append(None); miss.append((r["r"], k))
    eye = Eye()
    ok = [p for p in paths if p]
    E = eye.embed_paths(ok)
    # 缺失的用 NaN 行占位，重放时跳过
    full = np.full((len(paths), E.shape[1]), np.nan, dtype=np.float32)
    j = 0
    for i, p in enumerate(paths):
        if p:
            full[i] = E[j]; j += 1
    np.savez(npz, E=full, miss=np.array(miss, dtype=object))
    return full, miss


def replay(E, trail, X0, mult, caps, qs):
    mem = Memory(X0=X0, mult=mult, caps=caps)
    rec = []            # (t, [d0,d1,d2,d3], sizes)
    for i, r in enumerate(trail):
        for k in range(CANDS):
            idx = i * CANDS + k
            x = E[idx]
            if np.isnan(x).any():
                continue
            d, sizes = mem.query(x)
            rec.append((idx, d, sizes))
            mem.observe(r["p"], x)
    D = np.array([d for _, d, _ in rec], dtype=np.float64)
    return mem, rec, D


def report(mem, rec, D, qs):
    n = len(rec)
    print(f"\n观测 {n} 次 | 总槽数 {[len(L.slots) for L in mem.layers]}")
    print(f"压缩次数: 短期={mem.layers[0].n_compress} 中期={mem.layers[1].n_compress} "
          f"长期={mem.layers[2].n_compress} 冷池碎片={sum(len(s.raws) for s in mem.layers[3].slots.values())}")

    # 各层槽数与河床
    for i in range(3):
        folds = sorted((s.n_folded for s in mem.layers[i].slots.values()), reverse=True)
        print(f"  层{i}: 槽={len(mem.layers[i].slots):3d} 折叠top5={folds[:5]} 有精华的槽={sum(1 for s in mem.layers[i].slots.values() if s.proto is not None)}")

    # 距离分布（只看有限值）
    print("\n各层最近邻距离(1-cos)分布:")
    for i in range(4):
        v = D[:, i][np.isfinite(D[:, i])]
        if len(v) == 0:
            print(f"  层{i}: 无数据（层空）")
            continue
        print(f"  层{i}: n={len(v):4d} mean={v.mean():.4f} p10={np.percentile(v,10):.4f} "
              f"p50={np.percentile(v,50):.4f} p90={np.percentile(v,90):.4f}")

    # 精华塌缩诊断：同层内不同槽的精华之间有多像
    print("\n层内精华互相相似度（越高=塌缩越严重）:")
    for i in range(3):
        M = mem.layers[i].proto_matrix()
        if M is None or len(M) < 2:
            print(f"  层{i}: 精华不足 2 个，无法比")
            continue
        S = M @ M.T
        off = S[~np.eye(len(M), dtype=bool)]
        print(f"  层{i}: n={len(M):3d} 槽间cos mean={off.mean():.3f} p90={np.percentile(off,90):.3f}")

    # 逐层向下：不同分位阈值下的命中层分布
    print("\n逐层向下命中分布（阈值=各层独立分位；空层不参与）:")
    for q in qs:
        th, live = [], []
        for i in range(4):
            v = D[:, i][np.isfinite(D[:, i])]
            if len(v) == 0:
                th.append(np.inf); live.append(False)
            else:
                th.append(np.percentile(v, q * 100)); live.append(True)
        hits = np.full(n, -1)
        for t in range(n):
            for i in range(4):
                if live[i] and D[t, i] <= th[i]:
                    hits[t] = i; break
        cnt = [int((hits == i).sum()) for i in range(4)] + [int((hits == -1).sum())]
        print(f"  q={q:.2f} θ={[round(x,4) if np.isfinite(x) else 'inf' for x in th]} "
              f"-> 短期{cnt[0]:3d} 中期{cnt[1]:3d} 长期{cnt[2]:3d} 冷池{cnt[3]:3d} 全不中{cnt[4]:3d}")

    # 层槽数随轮次
    print("\n层槽数轨迹（每 10% 采样）: 短期/中期/长期/冷池碎片")
    step = max(1, n // 10)
    for t in range(0, n, step):
        print(f"  t={t:4d} {rec[t][2]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="out_A")
    ap.add_argument("--child", type=int, default=0)
    ap.add_argument("--X0", type=int, default=8)
    ap.add_argument("--mult", type=int, default=8)
    args = ap.parse_args()

    trail = load_trail(args.replay, args.child)
    tag = f"{os.path.basename(args.replay)}_c{args.child}"
    E, miss = get_embeddings(trail, tag)
    if miss:
        print(f"[warn] 缺图 {len(miss)} 张（这些观测跳过）")
    mem, rec, D = replay(E, trail, args.X0, args.mult, (16, 32, 64, None), (0.1, 0.2, 0.3))
    report(mem, rec, D, (0.1, 0.2, 0.3))


if __name__ == "__main__":
    main()
