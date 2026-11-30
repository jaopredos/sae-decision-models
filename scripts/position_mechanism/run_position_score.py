"""Activation patching, fatorial e path patching nas questões `score` (descoberta), local (MPS).

Reaproveita `Runner`, `patching`, `collect_decision` e `collect_path` sem editar os arquivos originais:
só troca `conditions` (que aceita apenas `choice`) e os ids do `Runner`. Ver SCORE_PROTOCOL.md.
"""
import argparse
import copy
import inspect
import json
import hashlib
import textwrap
import time
from pathlib import Path

import scripts.position_mechanism.run_position as rp
import scripts.position_mechanism.run_position_factorial as rf
import scripts.position_mechanism.run_position_path as rpath
from src.position import choose_cases


def score_conditions(question, state, swapped_state, case_id, qid):
    """Uma única condição: a original. O critério de `score` continua lista (o agente exige)."""
    q = copy.deepcopy(question)
    if q["type"] != "score":
        raise ValueError("score only")
    q.pop("option_order", None)
    yield "original", q, state, [str(i) for i in range(len(q["criteria"]))]


def make_runner(agent):
    """Runner com ids '0'..'k-1' e `choice` = argmax das probabilidades (o score não devolve `choice`)."""
    original = agent.predict

    def predict(*a, **k):
        out = original(*a, **k)
        for ans in out["answers"].values():
            if "choice" not in ans:
                ans["choice"] = max(ans["probabilities"], key=ans["probabilities"].get)
        return out
    agent.predict = predict
    src = textwrap.dedent(inspect.getsource(rp.Runner.run))
    old = 'ids = list(q["criteria"])'
    assert old in src, "Runner.run mudou"
    ns = dict(vars(rp))
    exec(src.replace(old, 'ids = [str(i) for i in range(len(q["criteria"]))]'), ns)
    return type("ScoreRunner", (rp.Runner,), {"run": ns["run"]})(agent)


def marker_sweep(runner, case, qid, n_null):
    q = next(score_conditions(case["questions"][qid], case["state"], case["state"], case["case_id"], qid))[1]
    k = len(q["criteria"])
    base, rot = list(range(k)), list(range(1, k)) + [0]
    snaps = {tuple(o): runner.run(case["state"], qid, q, o, keep=True) for o in (base, rot)}
    parity = runner.parity(case["state"], qid, q, snaps[tuple(base)])
    return {"case_id": case["case_id"], "qid": qid, "workflow": case["workflow"], "k": k,
            "gold_id": str(case["gold"][qid]["label"]), "parity_max_probability_error": parity,
            "orders": [{"order": list(o), "logits": s["logits"], "probabilities": s["probabilities"],
                        "pred_index": s["pred_index"], "official_pred_index": s["official_pred_index"]}
                       for o, s in snaps.items()],
            "patches": rp.patching(runner, case, qid, snaps, n_null)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["markers", "factorial", "path"], required=True)
    ap.add_argument("--limit", type=int, default=64, help="casos da descoberta")
    ap.add_argument("--max-decisions", type=int, default=0, help="só para smoke; 0 = todas")
    ap.add_argument("--n-null", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from src.activations import load_agent
    from src.datasets import load_typed_cases, typed_dev_ids
    from src.models import set_all_seeds
    set_all_seeds(0)
    torch.backends.mha.set_fastpath_enabled(False)
    for mod in (rp, rf, rpath):
        mod.conditions = score_conditions
    cases = choose_cases(load_typed_cases("train"), "discovery", typed_dev_ids(), args.limit)
    tasks = [(c, qid) for c in cases for qid, q in c["questions"].items() if q["type"] == "score"]
    if args.max_decisions:
        tasks = tasks[:args.max_decisions]
    out = Path(args.out) / args.stage
    (out / "decisions").mkdir(parents=True, exist_ok=True)
    rp.atomic_json(out / "manifest.json", {"args": vars(args), "torch": torch.__version__,
                   "case_ids": [c["case_id"] for c in cases], "decisions": len(tasks),
                   "protocol_sha256": hashlib.sha256(Path("docs/protocolos/position_mechanism/SCORE_PROTOCOL.md").read_bytes()).hexdigest()})
    runner = make_runner(load_agent(device=args.device))
    fn = {"markers": marker_sweep, "factorial": rf.collect_decision, "path": rpath.collect_path}[args.stage]
    t0 = time.monotonic()
    for i, (case, qid) in enumerate(tasks):
        dest = out / "decisions" / (hashlib.sha256(json.dumps([case["case_id"], qid]).encode()).hexdigest()[:24] + ".json")
        if dest.exists():
            continue
        s = time.monotonic()
        payload = fn(runner, case, qid, args.n_null)
        payload["elapsed_s"] = time.monotonic() - s
        rp.atomic_json(dest, payload)
        print(f"[score:{args.stage}] {i+1}/{len(tasks)} {case['case_id']} {qid} {payload['elapsed_s']:.1f}s "
              f"(total {(time.monotonic()-t0)/60:.1f} min)", flush=True)
    rp.atomic_json(out / "COMPLETE.json", {"decisions": len(tasks), "minutes": (time.monotonic() - t0) / 60})
    print(f"[score:{args.stage}] COMPLETE", flush=True)


if __name__ == "__main__":
    main()
