r"""CLEVR-Hans3 object crops — the image substrate for the CLEVR experiments.

Why CLEVR-Hans and not CLEVR
----------------------------
The scene JSON carries a ``bbox`` per object, so object crops come for free — no detector,
no segmentation model, and therefore no confound between "how good is the reasoning layer"
and "how good is someone else's detector". It also carries every object's shape, colour,
material and size, which gives concept-accuracy ground truth and a perception ceiling.

Key space
---------
CLEVR objects have 3 shapes x 8 colours x 2 materials x 2 sizes = 96 keys. Dropping colour
leaves

.. math:: D = 3 \times 2 \times 2 = 12

which is exactly the $D$ of the ``countdiff`` compilation table, obtained by *ignoring* an
attribute rather than by inventing one. ``KEY_ATTRS`` selects which attributes form the key,
so ``["shape", "material", "size"]`` gives $D{=}12$ and adding ``"colour"`` gives $D{=}96$.

Objects per scene
-----------------
Scenes contain 3-10 objects, ~1100 of each count in the 9000-scene train split. That is too
few to train a CNN at a single $m$, but the perception module is shared across $m$: this
module therefore groups scenes by object count and the trainer compiles one circuit per $m$,
so all 9000 scenes train one encoder. It also means the experiment spans exactly the range a
real CLEVR pipeline has to handle — and ``countdiff`` at $D{=}12$ stops compiling under SDD at
$m{=}8$, so SDD can only train on part of that range.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_ROOT = "data/clevr_hans/CLEVR-Hans3"
CROP_PX = 32

# Attribute value orders — fixed here so the key index is stable across splits and runs.
ATTR_VALUES: dict[str, list[str]] = {
    "shape": ["cube", "sphere", "cylinder"],
    "colour": ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"],
    "material": ["rubber", "metal"],
    "size": ["large", "small"],
}
KEY_ATTRS: list[str] = ["shape", "material", "size"]  # D = 12
_JSON_FIELD = {"shape": "shape", "colour": "color", "material": "material", "size": "size"}


def key_dims(attrs: list[str] = KEY_ATTRS) -> list[int]:
    return [len(ATTR_VALUES[a]) for a in attrs]


def object_key(obj: dict, attrs: list[str] = KEY_ATTRS) -> int:
    """Flat key index of one object, mixed-radix over ``attrs`` in order."""
    k = 0
    for a in attrs:
        k = k * len(ATTR_VALUES[a]) + ATTR_VALUES[a].index(obj[_JSON_FIELD[a]])
    return k


def _crop(img: Image.Image, bbox: list[int]) -> torch.Tensor:
    """``bbox`` is ``[x, y, w, h]``; returns a ``(3, CROP_PX, CROP_PX)`` uint8 tensor."""
    x, y, w, h = bbox
    # Square the box around its centre so the resize does not distort aspect ratio, then
    # clamp to the image: an object's apparent shape is part of what has to be classified.
    cx, cy, side = x + w / 2, y + h / 2, max(w, h) / 2
    box = (max(0, int(cx - side)), max(0, int(cy - side)),
           min(img.width, int(cx + side)), min(img.height, int(cy + side)))
    patch = img.crop(box).resize((CROP_PX, CROP_PX), Image.BILINEAR)
    return torch.from_numpy(
        torch.frombuffer(patch.tobytes(), dtype=torch.uint8).numpy().copy()
    ).reshape(CROP_PX, CROP_PX, 3).permute(2, 0, 1).contiguous()


def build_cache(split: str, root: str = DEFAULT_ROOT,
                attrs: list[str] = KEY_ATTRS) -> Path:
    """Extract every object crop once and memoise; ~58k crops as uint8 is ~180 MB."""
    root_p = Path(root)
    cache = root_p / f"crops_{split}_{'-'.join(attrs)}_{CROP_PX}.pt"
    if cache.exists():
        return cache
    meta = json.load(open(root_p / split / f"CLEVR_HANS_scenes_{split}.json"))

    # The crops do not depend on ``attrs`` -- only the key *indices* do. So if any other
    # attribute set has already been cached for this split, relabel it instead of decoding
    # 58k crops again. Object order within a scene is the JSON's, which is what both caches
    # iterate, so the i-th crop corresponds to the i-th object either way.
    for other in sorted(root_p.glob(f"crops_{split}_*_{CROP_PX}.pt")):
        blob = torch.load(other)
        keys = [object_key(o, attrs) for s in meta["scenes"] for o in s["objects"]]
        if len(keys) != len(blob["crops"]):
            continue
        torch.save({"crops": blob["crops"], "keys": torch.tensor(keys),
                    "offsets": blob["offsets"], "attrs": attrs}, cache)
        return cache

    crops, keys, offsets = [], [], [0]
    for n, scene in enumerate(meta["scenes"]):
        img = Image.open(root_p / split / "images" / scene["image_filename"]).convert("RGB")
        for obj in scene["objects"]:
            crops.append(_crop(img, obj["bbox"]))
            keys.append(object_key(obj, attrs))
        offsets.append(len(crops))
        if (n + 1) % 500 == 0:
            print(f"  {split}: {n + 1}/{len(meta['scenes'])} scenes", flush=True)
    torch.save({"crops": torch.stack(crops), "keys": torch.tensor(keys),
                "offsets": torch.tensor(offsets), "attrs": attrs}, cache)
    return cache


class ClevrHansScenes(Dataset):
    """Scenes with exactly ``m`` objects, as ``(crops, {y, keys})``.

    ``crops`` is ``(m, 3, 32, 32)`` float in [0,1]; ``keys`` is the per-object ground truth,
    used only for the concept metric. ``y`` is the label of the chosen ``program``:
    the number of distinct keys for ``countdiff``, and the all-different bit for ``diff``.
    """

    def __init__(self, split: str, m: int, root: str = DEFAULT_ROOT,
                 attrs: list[str] = KEY_ATTRS, program: str = "countdiff"):
        blob = torch.load(build_cache(split, root, attrs))
        off, keys = blob["offsets"], blob["keys"]
        sizes = off[1:] - off[:-1]
        self.idx = (sizes == m).nonzero(as_tuple=True)[0]
        self.crops, self.keys, self.off, self.m = blob["crops"], keys, off, m
        self.program = program

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        s = int(self.idx[i])
        lo, hi = int(self.off[s]), int(self.off[s + 1])
        k = self.keys[lo:hi]
        n_distinct = int(torch.unique(k).numel())
        y = n_distinct if self.program == "countdiff" else int(n_distinct == self.m)
        return self.crops[lo:hi].float() / 255.0, {"y": y, "keys": k}


def available_m(split: str, root: str = DEFAULT_ROOT,
                attrs: list[str] = KEY_ATTRS) -> dict[int, int]:
    blob = torch.load(build_cache(split, root, attrs))
    off = blob["offsets"]
    sizes = (off[1:] - off[:-1]).tolist()
    return {m: sizes.count(m) for m in sorted(set(sizes))}


class ClevrResampledScenes(Dataset):
    """Scenes assembled by resampling real CLEVR-Hans object crops, at **any** ``m``.

    The training pipeline only ever sees a bag of per-object crops plus a label computed
    from the keys — never the full image — so a scene can be *manufactured* by sampling
    ``m`` crops from the split's crop pool. This removes the two limits of the rendered
    scenes: only ~1,100 scenes per object count (too few for one encoder per ``m``), and
    ``m <= 10``. The cost is scene-level correlations (lighting, occlusion between
    *these* objects), which must be disclosed wherever results are reported. Crops come
    from the same split's pool, so there is no train/test leakage; perception difficulty
    is constant in ``m`` by construction, which isolates the reasoning difficulty.

    ``countdiff`` key sampling is set by ``key_dist`` (see the inline comment for the
    measured reason "natural" is the default and "balanced" is a trap for training):

    * ``natural`` — keys i.i.d. uniform; the label distribution is whatever follows.
    * ``balanced`` — ``Y`` uniform over ``1..min(m, D)``; ``Y`` distinct keys, the other
      ``m - Y`` objects uniform over those keys.
    * ``mixed`` — a ``balanced_frac`` coin between the two, for the ``m`` where the
      natural label degenerates (``m = 64, D = 12``: ~95% of scenes have all 12 kinds).

    ``diff`` always balances its bit — a fair coin between ``m`` distinct keys (needs
    ``m <= D``) and the same with one key overwritten by another; naturally the bit
    would be almost always false, and one duplicated pair is the mildest merge
    pressure possible (measured: trains fine).

    ``seed`` is the **data** seed (offset per split): keep it fixed across methods and
    run seeds so every run sees the same scenes.
    """

    def __init__(self, split: str, m: int, root: str = DEFAULT_ROOT,
                 attrs: list[str] = KEY_ATTRS, program: str = "countdiff",
                 n_scenes: int = 10_000, seed: int = 0,
                 key_dist: str = "natural", balanced_frac: float = 0.3):
        blob = torch.load(build_cache(split, root, attrs))
        self.crops, keys = blob["crops"], blob["keys"]
        D = 1
        for a in attrs:
            D *= len(ATTR_VALUES[a])
        if program == "diff" and m > D:
            raise ValueError(f"diff is unsatisfiable for m={m} > D={D} (pigeonhole)")
        by_key = [(keys == v).nonzero(as_tuple=True)[0] for v in range(D)]
        missing = [v for v in range(D) if len(by_key[v]) == 0]
        if missing:
            raise ValueError(f"split {split!r} has no crops for keys {missing}")
        if key_dist not in ("natural", "balanced", "mixed"):
            raise ValueError(f"unknown key_dist {key_dist!r}")
        g = torch.Generator().manual_seed(seed + (0 if split == "train" else 1))
        scene_keys = []
        for _ in range(n_scenes):
            if program == "countdiff":
                # "natural" = keys i.i.d. uniform. Measured (debug, m=8): the "balanced"
                # construction's duplication-heavy scenes reward merging keys early in
                # training and trap the encoder in a coarse partition (concept 0.52 vs
                # 0.95 natural); a warm-started encoder is NOT trapped, so it is an
                # init-reachable local optimum, not a wrong objective. Natural is
                # therefore the default; "mixed" adds a balanced_frac of balanced
                # scenes only where the natural label degenerates (m=64, D=12: ~95%
                # of natural scenes have all D kinds present).
                bal = key_dist == "balanced" or (
                    key_dist == "mixed"
                    and float(torch.rand((), generator=g)) < balanced_frac)
                if not bal:
                    ks = torch.randint(0, D, (m,), generator=g)
                    scene_keys.append(ks)
                    continue
                y = int(torch.randint(1, min(m, D) + 1, (1,), generator=g))
                distinct = torch.randperm(D, generator=g)[:y]
                extra = distinct[torch.randint(0, y, (m - y,), generator=g)]
                ks = torch.cat([distinct, extra])
            else:
                ks = torch.randperm(D, generator=g)[:m].clone()
                if torch.rand((), generator=g) < 0.5:
                    i, j = torch.randperm(m, generator=g)[:2].tolist()
                    ks[i] = ks[j]
            scene_keys.append(ks[torch.randperm(m, generator=g)])
        self.keys = torch.stack(scene_keys)  # (n_scenes, m)
        # Crop identity is part of the dataset, not of the epoch: pre-sample one crop
        # index per object so every run (and every epoch) sees the same pixels.
        idx = torch.empty(n_scenes, m, dtype=torch.long)
        for v in range(D):
            mask = self.keys == v
            pool = by_key[v]
            idx[mask] = pool[torch.randint(0, len(pool), (int(mask.sum()),), generator=g)]
        self.crop_idx, self.m, self.D, self.program = idx, m, D, program

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        k = self.keys[i]
        n_distinct = int(torch.unique(k).numel())
        y = n_distinct if self.program == "countdiff" else int(n_distinct == self.m)
        return self.crops[self.crop_idx[i]].float() / 255.0, {"y": y, "keys": k}
