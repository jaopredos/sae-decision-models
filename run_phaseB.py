"""Phase B: full diagnostic (B1-B6).

Reuses the exact same (seeded) example sets as Phase A, and reuses Phase A's logs/phaseA_*
jsonl files where possible (B4's rotation-average mitigation, B5's accuracy/ECE, B6's
descriptive-noul baseline) instead of re-running inference.

Usage: uv run python3 -m run_phaseB [--n 300] [--only-step b1] [--only-dataset banking20]
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from src.datasets import load_banking20, load_newsgroups, load_typed_decisions
from src.perturbations import (generate_orders, rename_opt_n, decouple_descriptions,
                                subsample_k, CONTENT_FREE_STATES, random_token_state,
                                noul_literal_criteria)
from src.runner import canonical_criteria, predict_record, JsonlWriter, read_jsonl
from src.models import LayaModel, JuliaModel
from src import metrics
import run_phaseA as phaseA

REPO_ROOT = Path(__file__).resolve().parent
LOGS_DIR = REPO_ROOT / "logs"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

DATASET_LOADERS = {
    "banking20": load_banking20,
    "newsgroups": load_newsgroups,
    "typed_decisions": load_typed_decisions,
}
MODELS_B = ["laya_multilingual", "julia1"]
B1_KS = [2, 4, 8, 16, 20]


def b_log_path(step: str, condition: str, model_name: str, dataset: str) -> Path:
    return LOGS_DIR / f"phaseB_{step}_{condition}_{model_name}_{dataset}.jsonl"


def _progress(model_name, i, n, t0):
    if i % 50 == 0:
        print(f"  [{model_name}] {i}/{n} examples, {time.monotonic()-t0:.1f}s elapsed", flush=True)


# ---------------------------------------------------------------- B1 ----
def run_b1(model, dataset_name, examples):
    path = b_log_path("b1", "ksweep", model.name, dataset_name)
    t0 = time.monotonic()
    with JsonlWriter(path, mode="w") as w:
        for i, ex in enumerate(examples, 1):
            if ex["qtype"] == "noul":
                continue
            full_criteria = canonical_criteria(ex)
            for k in B1_KS:
                if k > len(full_criteria):
                    continue
                sub = subsample_k(full_criteria, ex["gold_id"], k, seed=1000 + i)
                ids = list(sub.keys())
                for cond, order in generate_orders(ids):
                    rec = predict_record(model, ex, order, sub, f"k={k}_{cond}")
                    rec["k"] = k
                    w.write(rec)
            _progress(model.name, i, len(examples), t0)
    print(f"  [B1 {model.name}/{dataset_name}] done ({time.monotonic()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------- B2 ----
def run_b2(model, dataset_name, examples):
    renamed_path = b_log_path("b2", "renamed", model.name, dataset_name)
    decoupled_path = b_log_path("b2", "decoupled", model.name, dataset_name)
    t0 = time.monotonic()
    with JsonlWriter(renamed_path, "w") as wr, JsonlWriter(decoupled_path, "w") as wd:
        for i, ex in enumerate(examples, 1):
            if ex["qtype"] == "noul":
                continue
            criteria = canonical_criteria(ex)
            ids = list(criteria.keys())
            for cond, order in generate_orders(ids):
                ordered_desc = {j: criteria[j] for j in order}

                renamed_criteria, new_to_old = rename_opt_n(ordered_desc)
                new_order = list(renamed_criteria.keys())
                new_gold = next(nid for nid, oid in new_to_old.items() if oid == ex["gold_id"])
                rec = predict_record(model, ex, new_order, renamed_criteria,
                                     f"renamed_{cond}", gold_id=new_gold)
                rec["orig_condition"] = cond
                wr.write(rec)

                decoupled_criteria, new_gold_d = decouple_descriptions(
                    ordered_desc, ex["gold_id"], seed=2000 + i)
                rec2 = predict_record(model, ex, order, decoupled_criteria,
                                      f"decoupled_{cond}", gold_id=new_gold_d)
                rec2["orig_condition"] = cond
                rec2["original_gold_id"] = ex["gold_id"]
                rec2["original_gold_position"] = order.index(ex["gold_id"])
                wd.write(rec2)
            _progress(model.name, i, len(examples), t0)
    print(f"  [B2 {model.name}/{dataset_name}] done ({time.monotonic()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------- B3 ----
def run_b3(model, dataset_name, examples):
    t0 = time.monotonic()
    for variant in ["empty", "na", "mask", "random20"]:
        path = b_log_path("b3", variant, model.name, dataset_name)
        with JsonlWriter(path, "w") as w:
            for i, ex in enumerate(examples, 1):
                criteria = canonical_criteria(ex)
                ids = list(criteria.keys())
                state = random_token_state(3000 + i) if variant == "random20" \
                    else CONTENT_FREE_STATES[variant]
                if ex["qtype"] == "noul":
                    rec = predict_record(model, ex, ids, criteria, f"content_free_{variant}",
                                         state_override=state)
                    w.write(rec)
                elif variant == "empty":
                    # full rotation/permutation sweep -> gives prior by id AND by position
                    for cond, order in generate_orders(ids):
                        rec = predict_record(model, ex, order, criteria,
                                             f"content_free_{variant}_{cond}",
                                             state_override=state)
                        w.write(rec)
                else:
                    # secondary variants: canonical order only (content-sensitivity check)
                    rec = predict_record(model, ex, ids, criteria, f"content_free_{variant}",
                                         state_override=state)
                    w.write(rec)
        print(f"  [B3 {model.name}/{dataset_name}/{variant}] done ({time.monotonic()-t0:.1f}s)",
              flush=True)


# ---------------------------------------------------------------- B6 ----
def run_b6(model, typed_examples):
    noul_examples = [e for e in typed_examples if e["qtype"] == "noul"]
    path = b_log_path("b6", "literal", model.name, "typed_decisions")
    t0 = time.monotonic()
    with JsonlWriter(path, "w") as w:
        for ex in noul_examples:
            crit = noul_literal_criteria()
            ids = list(crit.keys())
            rec = predict_record(model, ex, ids, crit, "noul_literal")
            w.write(rec)
    print(f"  [B6 {model.name}] done, {len(noul_examples)} noul examples "
          f"({time.monotonic()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--only-dataset", default=None)
    ap.add_argument("--only-step", default=None, help="b1,b2,b3,b6 (comma-separated)")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    steps = set(args.only_step.split(",")) if args.only_step else {"b1", "b2", "b3", "b6"}

    if args.aggregate_only:
        from analysis_phaseB import run_all_analysis
        run_all_analysis()
        return

    datasets = {args.only_dataset: DATASET_LOADERS[args.only_dataset]} if args.only_dataset \
        else DATASET_LOADERS
    print("Loading datasets...", flush=True)
    examples = {name: loader(n=args.n) for name, loader in datasets.items()}
    for name, exs in examples.items():
        print(f"  {name}: {len(exs)} decisions")

    b1_datasets = {k: v for k, v in examples.items() if k in ("banking20", "newsgroups")}

    for model_key in MODELS_B:
        print(f"\n=== Phase B: {model_key} ===", flush=True)
        model = LayaModel(subfolder="multilingual") if model_key == "laya_multilingual" \
            else JuliaModel()
        try:
            if "b1" in steps:
                for name, exs in b1_datasets.items():
                    run_b1(model, name, exs)
            if "b2" in steps:
                for name, exs in examples.items():
                    run_b2(model, name, exs)
            if "b3" in steps:
                for name, exs in examples.items():
                    run_b3(model, name, exs)
            if "b6" in steps and "typed_decisions" in examples:
                run_b6(model, examples["typed_decisions"])
        finally:
            model.close()

    from analysis_phaseB import run_all_analysis
    run_all_analysis()


if __name__ == "__main__":
    main()
