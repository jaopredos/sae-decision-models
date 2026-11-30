"""Análise offline do patching em `score` (SCORE_PROTOCOL.md): P pooled por soma e IC por bootstrap de casos."""
import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/position_mechanism_score")
rng = np.random.default_rng(0)


def load(stage, keyf):
    """{(chave): {case_id: [num, den]}} somando as linhas de cada caso."""
    out = {}
    for f in (root / stage / "decisions").glob("*.json"):
        d = json.load(open(f))
        for r in d["patches"]:
            k = keyf(r)
            c = out.setdefault(k, {}).setdefault(d["case_id"], [0.0, 0.0])
            c[0] += r["projection_numerator"]; c[1] += r["contrast_sqnorm"]
    return out


def ci(cells, ref=None, n=1000):
    cases = sorted(cells)
    a = np.array([cells[c] for c in cases])
    b = np.array([ref[c] for c in cases]) if ref else None
    stat = lambda i: a[i, 0].sum() / a[i, 1].sum() - ((b[i, 0].sum() / b[i, 1].sum()) if b is not None else 0)
    idx = np.arange(len(cases)); pt = stat(idx)
    bs = [stat(rng.integers(0, len(cases), len(cases))) for _ in range(n)]
    return pt, *np.percentile(bs, [2.5, 97.5])


rows = []
def show(title, table, keys, ref=None):
    print(f"\n## {title}")
    for k in keys:
        pt, lo, hi = ci(table[k], table[ref] if ref else None)
        print(f"{str(k):45s} {pt:7.3f}  [{lo:6.3f}, {hi:6.3f}]"); rows.append((title, str(k), pt, lo, hi))

m = load("markers", lambda r: (r["layer"], r["intervention"].split("_")[0] if r["intervention"].startswith("norm") else r["intervention"]))
layers = sorted({k[0] for k in m}, key=lambda s: (s.startswith("head"), s))
show("Etapa 1: all_markers por camada", m, [(l, "all_markers") for l in layers])
show("Etapa 1: wrong_identity_all por camada", m, [(l, "wrong_identity_all") for l in layers])
show("Etapa 1: ruído de mesma norma por camada", m, [(l, "norm") for l in layers])
f = load("factorial", lambda r: (r["layer"], r["group"], "ruído" if r["intervention"].startswith("noise") else r["intervention"]))
show("Etapa 2: fatorial (aligned)", f, sorted(k for k in f if k[2] == "aligned"))
p = load("path", lambda r: r["condition"].rsplit("_", 1)[0] if r["condition"].startswith("noise") else r["condition"])
show("Etapa 3: path (P)", p, sorted(p))
for c in ("to_markers18", "to_markers18_clamp_attention", "to_markers18_clamp_mlp", "to_nonmarkers18"):
    show(f"Etapa 3: {c} − nonmarkers17 (pareado)", p, [c], ref="nonmarkers17")
json.dump(rows, open(root / "summary.json", "w"), indent=1)
