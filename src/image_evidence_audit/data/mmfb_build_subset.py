"""Construct a three-class subset from gated MMFakeBench data."""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

LABEL_MAP_REAL = "true"


def find_label_files(root):
    out = {}
    for p in sorted(root.rglob("*.json"), key=lambda q: ("source" not in q.parts, str(q))):
        n = p.name.lower()
        if "val" in n: out.setdefault("val", p)
        elif "test" in n: out.setdefault("test", p)
    return out


def load_records(p):
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        for k in ("data", "annotations", "samples"):
            if k in d and isinstance(d[k], list):
                return d[k]
        if all(isinstance(v, dict) for v in d.values()):
            return [dict(_key=k, **v) for k, v in d.items()]
    return d


def is_real(r):
    g = str(r.get("gt_answers", r.get("gt_answer", r.get("label", "")))).strip().lower()
    fc = str(r.get("fake_cls", "")).strip().lower()
    return g in {"true", "real", "original", "pristine"} or fc in {"original", "real", "none"}


def category(r):
    if is_real(r):
        return "real"
    fc = str(r.get("fake_cls", "")).lower()
    ip = str(r.get("image_path", "")).lower()
    for key, name in [("textual", "textual"), ("visual", "visual"), ("cross", "cross_modal"), ("mismatch", "cross_modal")]:
        if key in fc:
            return name
    for key, name in [("textual_veracity", "textual"), ("visual_veracity", "visual"), ("cross", "cross_modal")]:
        if key in ip:
            return name
    return "unknown"


def sub_type(r):
    parts = Path(str(r.get("image_path", ""))).parts
    return parts[-2] if len(parts) >= 2 else "?"


class Resolver:
    def __init__(self, root, split_dir):
        self.root, self.split_dir = root, split_dir
        self.by_name = defaultdict(list)
        for p in root.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}:
                self.by_name[p.name].append(p)

    def __call__(self, rel):
        rel = str(rel).lstrip("./")
        for base in (self.split_dir, self.root, self.split_dir.parent):
            if (base / rel).exists():
                return (base / rel).resolve()
        cands = self.by_name.get(Path(rel).name, [])
        if len(cands) == 1:
            return cands[0].resolve()
        parent = Path(rel).parent.name
        for c in cands:
            if parent and parent in c.parts:
                return c.resolve()
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/MMFakeBench")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--out_jsonl", default="data/MMFB/processed/full_usable/verite_image_filtered.jsonl")
    ap.add_argument("--out_split", default="data/MMFB/processed/full_usable/verite_dev_test_split.csv")
    ap.add_argument("--n_dev", type=int, default=150, help="Number sampled from validation (class balanced)")
    ap.add_argument("--n_test", type=int, default=900, help="Number sampled from test (class balanced)")
    ap.add_argument("--surplus", type=float, default=0.15, help="Reserve fraction for visual-cue extraction failures")
    ap.add_argument("--mis_regex", default=".", help="Textual subtypes used as miscaptioned (regex; default all)")
    ap.add_argument("--ooc_regex", default="newsclip", help="Cross-modal subtypes used as OOC (case-insensitive regex)")
    ap.add_argument("--true_regex", default=".", help="Real-image subtypes used as True (regex), e.g. \"bbc|guardian|usa_today|wash\"")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path(a.root)
    files = find_label_files(root)
    print("label files:", {k: str(v) for k, v in files.items()})
    assert files, f"{root} contains no *.json labels. Check dataset extraction."

    pools = {}
    for split, p in files.items():
        recs = load_records(p)
        res = Resolver(root, p.parent.parent if p.parent.name == "source" else p.parent)
        print(f"\n===== {split}: {len(recs)} records, keys={sorted(recs[0].keys()) if recs else []}")
        for k in ("gt_answers", "gt_answer", "fake_cls", "text_source", "image_source"):
            if recs and k in recs[0]:
                print(f"  {k}:", dict(Counter(str(r.get(k)) for r in recs).most_common(20)))
        cat_sub = Counter((category(r), sub_type(r)) for r in recs)
        print("  (category, folder):"); [print(f"    {c:12s} {s:35s} {n}") for (c, s), n in sorted(cat_sub.items())]
        if a.inspect:
            miss = sum(res(r.get("image_path")) is None for r in recs[:200])
            print(f"  image resolve failures in first 200: {miss}")
            continue
        pool = defaultdict(lambda: defaultdict(list))  # label -> subtype -> rows
        n_unres = 0
        for i, r in enumerate(recs):
            cat, st = category(r), sub_type(r)
            if is_real(r):
                if not re.search(a.true_regex, st, re.I): continue
                lab = LABEL_MAP_REAL
            elif cat == "textual" and re.search(a.mis_regex, st, re.I): lab = "miscaptioned"
            elif cat == "cross_modal" and re.search(a.ooc_regex, st, re.I): lab = "out-of-context"
            else: continue
            abs_p = res(r.get("image_path"))
            if abs_p is None: n_unres += 1; continue
            txt = str(r.get("text") or r.get("caption") or r.get("claim") or "").strip()
            if not txt: continue
            pool[lab][st].append(dict(
                sample_id=f"mmfb_{split}_{i:05d}", caption=txt, claim=txt,
                image_path=str(abs_p.relative_to(root.resolve())) if str(abs_p).startswith(str(root.resolve())) else str(abs_p),
                abs_image_path=str(abs_p), label=lab, dataset="MMFakeBench", src_split=split,
                fake_cls=r.get("fake_cls"), sub_type=st, text_source=r.get("text_source"),
                image_source=r.get("image_source"), gt_answers=r.get("gt_answers", r.get("gt_answer")),
            ))
        print(f"  usable pool: " + ", ".join(f"{l}={sum(len(v) for v in d.values())}" for l, d in pool.items()) + f" | unresolved images={n_unres}")
        pools[split] = pool
    if a.inspect:
        return

    rng = random.Random(a.seed)
    out_rows, split_rows = [], []
    for split, n_total in (("val", a.n_dev), ("test", a.n_test)):
        if split not in pools: print(f"[warn] {split} missing"); continue
        per_cls = int(round(n_total / 3 * (1 + a.surplus)))
        for lab in ("true", "miscaptioned", "out-of-context"):
            buckets = {k: v[:] for k, v in pools[split][lab].items()}
            for v in buckets.values(): rng.shuffle(v)
            chosen, keys = [], sorted(buckets)
            while len(chosen) < per_cls and any(buckets[k] for k in keys):
                for k in keys:
                    if buckets[k] and len(chosen) < per_cls: chosen.append(buckets[k].pop())
            if len(chosen) < per_cls: print(f"[warn] {split}/{lab}: {len(chosen)} < {per_cls}")
            out_rows += chosen
            split_rows += [dict(sample_id=c["sample_id"], label=lab, image_path=c["image_path"],
                                split="dev" if split == "val" else "test") for c in chosen]
    Path(a.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_jsonl, "w", encoding="utf-8") as f:
        for r in out_rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import csv
    with open(a.out_split, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "label", "image_path", "split"]); w.writeheader(); w.writerows(split_rows)
    print("\nsaved", a.out_jsonl, len(out_rows)); print("saved", a.out_split)
    print(Counter((r["src_split"], r["label"]) for r in out_rows))
    print("sub_type mix:", dict(Counter((r["label"], r["sub_type"]) for r in out_rows)))


if __name__ == "__main__":
    main()
