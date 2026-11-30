"""Aggregation + figures for Phase B (B1-B6). Reads logs/phaseA_* and logs/phaseB_* jsonl,
writes results/phaseB_*.csv and figures/b*.png. Pure analysis, no model inference here.
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from src.runner import read_jsonl
from src import metrics
import run_phaseA as phaseA
from run_phaseB import b_log_path, MODELS_B, B1_KS, DATASET_LOADERS

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
DATASETS = list(DATASET_LOADERS)


def _write_csv(name, rows):
    if not rows:
        print(f"  (skip) {name}: no rows")
        return
    path = RESULTS_DIR / name
    RESULTS_DIR.mkdir(exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path} ({len(rows)} rows)")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES_DIR.mkdir(exist_ok=True)
    return plt


# ============================================================= B1 =====
def b1_analysis():
    rows = []
    pos_rows = []
    for model_name in MODELS_B:
        for dataset in ("banking20", "newsgroups"):
            path = b_log_path("b1", "ksweep", model_name, dataset)
            if not path.exists():
                continue
            records = read_jsonl(path)
            for k in B1_KS:
                k_records = [r for r in records if r.get("k") == k]
                if not k_records:
                    continue
                acc = metrics.accuracy(k_records)
                by_example = defaultdict(list)
                for r in k_records:
                    by_example[r["example_id"]].append(r)
                flip = metrics.flip_rate(by_example)
                pos_dist = metrics.position_choice_distribution(k_records)
                uniform = 1.0 / k
                max_dev = max(abs(p - uniform) for p in pos_dist.values())
                rows.append({"model": model_name, "dataset": dataset, "k": k,
                            "acc": acc * 100, "flip": flip * 100,
                            "max_position_deviation_from_uniform_pct": max_dev * 100})
                for pos, p in pos_dist.items():
                    pos_rows.append({"model": model_name, "dataset": dataset, "k": k,
                                     "position": pos, "p_chosen": p, "p_uniform": uniform})
    _write_csv("phaseB_b1.csv", rows)
    _write_csv("phaseB_b1_position_distribution.csv", pos_rows)

    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for model_name in MODELS_B:
        for dataset in ("banking20", "newsgroups"):
            sub = [r for r in rows if r["model"] == model_name and r["dataset"] == dataset]
            sub.sort(key=lambda r: r["k"])
            if not sub:
                continue
            label = f"{model_name}/{dataset}"
            axes[0].plot([r["k"] for r in sub], [r["acc"] for r in sub], marker="o", label=label)
            axes[1].plot([r["k"] for r in sub], [r["flip"] for r in sub], marker="o", label=label)
    axes[0].set_xlabel("k (número de opções)"); axes[0].set_ylabel("acurácia (%)")
    axes[1].set_xlabel("k (número de opções)"); axes[1].set_ylabel("flip rate (%)")
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "b1_flip_acc_vs_k.png", dpi=150)
    import matplotlib.pyplot as plt2
    plt2.close(fig)

    fig2, axes2 = plt.subplots(1, len(MODELS_B) * 2, figsize=(5 * len(MODELS_B) * 2, 4),
                               squeeze=False)
    idx = 0
    for model_name in MODELS_B:
        for dataset in ("banking20", "newsgroups"):
            sub = [r for r in pos_rows if r["model"] == model_name and r["dataset"] == dataset
                  and r["k"] == 20]
            if not sub:
                idx += 1
                continue
            ax = axes2[0][idx]
            sub.sort(key=lambda r: r["position"])
            ax.bar([r["position"] for r in sub], [r["p_chosen"] * 100 for r in sub],
                  label="observado")
            ax.axhline(100 / 20, color="red", linestyle="--", label="uniforme")
            ax.set_title(f"{model_name}/{dataset} (k=20)", fontsize=9)
            ax.set_xlabel("posição"); ax.set_ylabel("P(escolher) %")
            ax.legend(fontsize=7)
            idx += 1
    fig2.tight_layout()
    fig2.savefig(FIGURES_DIR / "b1_position_preference.png", dpi=150)
    plt2.close(fig2)


# ============================================================= B2 =====
def b2_analysis():
    rows = []
    for model_name in MODELS_B:
        for dataset in DATASETS:
            orig_path = phaseA.log_path(model_name, dataset)
            orig_records = [r for r in read_jsonl(orig_path) if r["qtype"] != "noul"] \
                if orig_path.exists() else []
            orig_acc = metrics.accuracy(orig_records) if orig_records else float("nan")

            renamed_path = b_log_path("b2", "renamed", model_name, dataset)
            ren_acc = metrics.accuracy(read_jsonl(renamed_path)) if renamed_path.exists() \
                else float("nan")

            # NOTE: within any single presented order, an id occupies exactly one slot, so
            # "chosen_id == original_gold_id" and "chosen_position == original_gold_position"
            # are the same event by construction here (decouple_descriptions never moves an
            # id away from its slot, only swaps which description sits at each slot) -- they
            # are NOT independent evidence of "id-driven" vs. "position-driven" choice. We
            # report the single resulting rate as follows_original_slot (id+position
            # confounded); the position-only signal, isolated from any specific id, is the
            # B1/B3 "position preference vs. uniform" result instead (averaged over many ids).
            decoupled_path = b_log_path("b2", "decoupled", model_name, dataset)
            follow_desc = follow_slot = float("nan")
            n_dec = 0
            if decoupled_path.exists():
                dec = read_jsonl(decoupled_path)
                n_dec = len(dec)
                if n_dec:
                    follow_desc = statistics.mean(r["chosen_id"] == r["gold_id"] for r in dec)
                    follow_slot = statistics.mean(
                        r["chosen_id"] == r["original_gold_id"] for r in dec)

            rows.append({
                "model": model_name, "dataset": dataset,
                "acc_orig_pct": orig_acc * 100 if orig_acc == orig_acc else None,
                "acc_renamed_opt_n_pct": ren_acc * 100 if ren_acc == ren_acc else None,
                "n_decoupled_records": n_dec,
                "decoupled_follows_description_pct":
                    follow_desc * 100 if follow_desc == follow_desc else None,
                "decoupled_follows_original_id_and_slot_pct":
                    follow_slot * 100 if follow_slot == follow_slot else None,
            })
    _write_csv("phaseB_b2.csv", rows)


# ============================================================= B3 =====
def _prior_by_id(records):
    totals = defaultdict(float)
    counts = defaultdict(int)
    for r in records:
        for k, v in r["probabilities"].items():
            totals[k] += v
            counts[k] += 1
    return {k: totals[k] / counts[k] for k in totals}


def b3_analysis():
    prior_rows = []
    pos_prior_rows = []
    confusion_rows = []
    noul_rows = []

    for model_name in MODELS_B:
        for dataset in DATASETS:
            empty_path = b_log_path("b3", "empty", model_name, dataset)
            if not empty_path.exists():
                continue
            all_records = read_jsonl(empty_path)
            non_noul = [r for r in all_records if r["qtype"] != "noul"]

            if non_noul:
                pos_dist = metrics.position_choice_distribution(non_noul)
                ks = {len(r["probabilities"]) for r in non_noul}
                for pos, p in pos_dist.items():
                    pos_prior_rows.append({"model": model_name, "dataset": dataset,
                                           "position": pos, "p_chosen": p})

            if dataset in ("banking20", "newsgroups") and non_noul:
                prior = _prior_by_id(non_noul)
                for cid, p in sorted(prior.items(), key=lambda kv: -kv[1]):
                    prior_rows.append({"model": model_name, "dataset": dataset,
                                       "id": cid, "prior_mean_probability": p})

            # noul "neutral rate" across all 4 content-free variants
            noul_probs = []
            for variant in ("empty", "na", "mask", "random20"):
                p = b_log_path("b3", variant, model_name, dataset)
                if p.exists():
                    noul_probs += [r["probabilities"]["true"] for r in read_jsonl(p)
                                  if r["qtype"] == "noul"]
            if noul_probs:
                neutral = statistics.mean(abs(p - 0.5) < 0.1 for p in noul_probs)
                noul_rows.append({"model": model_name, "dataset": dataset,
                                  "n_noul_content_free": len(noul_probs),
                                  "mean_p_true": statistics.mean(noul_probs),
                                  "neutral_rate_pct": neutral * 100})

            # real marginal distribution + confusion matrix (banking20/newsgroups only)
            if dataset in ("banking20", "newsgroups"):
                orig_path = phaseA.log_path(model_name, dataset)
                if orig_path.exists():
                    real_records = [r for r in read_jsonl(orig_path)
                                    if r["qtype"] != "noul" and r["condition"] in
                                    ("rot_0", "perm_0")]
                    real_dist = defaultdict(int)
                    for r in real_records:
                        real_dist[r["gold_id"]] += 1
                    n_real = len(real_records)
                    for cid, c in real_dist.items():
                        confusion_rows.append({"model": model_name, "dataset": dataset,
                                              "id": cid, "real_frequency_pct":
                                              c / n_real * 100 if n_real else None})

    _write_csv("phaseB_b3_prior_by_id.csv", prior_rows)
    _write_csv("phaseB_b3_prior_by_position.csv", pos_prior_rows)
    _write_csv("phaseB_b3_real_class_frequency.csv", confusion_rows)
    _write_csv("phaseB_b3_noul_neutral_rate.csv", noul_rows)

    plt = _mpl()
    datasets_present = sorted({r["dataset"] for r in pos_prior_rows})
    if datasets_present:
        fig, axes = plt.subplots(1, len(datasets_present),
                                 figsize=(6 * len(datasets_present), 4.5), squeeze=False)
        for ax, dataset in zip(axes[0], datasets_present):
            for model_name in MODELS_B:
                sub = [r for r in pos_prior_rows if r["dataset"] == dataset
                      and r["model"] == model_name]
                sub.sort(key=lambda r: r["position"])
                if not sub:
                    continue
                ax.plot([r["position"] for r in sub], [r["p_chosen"] * 100 for r in sub],
                       marker="o", label=model_name)
            if sub:
                k = len(sub)
                ax.axhline(100 / k, color="red", linestyle="--", label="uniforme")
            ax.set_title(dataset); ax.set_xlabel("posição"); ax.set_ylabel("P(escolher) % (sem conteúdo)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "b3_prior_by_position.png", dpi=150)
        import matplotlib.pyplot as plt2
        plt2.close(fig)


# ============================================================= B4 =====
def b4_analysis():
    prior_cache = {}
    for model_name in MODELS_B:
        for dataset in ("banking20", "newsgroups"):
            p = b_log_path("b3", "empty", model_name, dataset)
            if p.exists():
                non_noul = [r for r in read_jsonl(p) if r["qtype"] != "noul"]
                prior_cache[(model_name, dataset)] = _prior_by_id(non_noul)

    rows = []
    for model_name in MODELS_B:
        for dataset in DATASETS:
            orig_path = phaseA.log_path(model_name, dataset)
            if not orig_path.exists():
                continue
            all_records = [r for r in read_jsonl(orig_path) if r["qtype"] != "noul"]
            baseline_records = [r for r in all_records if r["condition"] in ("rot_0", "perm_0")]
            baseline_acc = metrics.accuracy(baseline_records)

            by_example = defaultdict(list)
            for r in all_records:
                by_example[r["example_id"]].append(r)
            baseline_flip = metrics.flip_rate(by_example)

            # rotation averaging
            n_correct_rot = 0
            n_correct_both = 0
            prior = prior_cache.get((model_name, dataset))
            for ex_id, recs in by_example.items():
                avg_probs = metrics.rotation_average_probs(recs)
                gold = recs[0]["gold_id"]
                if metrics.argmax_id(avg_probs) == gold:
                    n_correct_rot += 1
                if prior is not None:
                    cal_recs_probs = [metrics.contextual_calibration(r["probabilities"], prior)
                                      for r in recs]
                    avg_cal = defaultdict(float)
                    for cp in cal_recs_probs:
                        for k, v in cp.items():
                            avg_cal[k] += v / len(cal_recs_probs)
                    if metrics.argmax_id(avg_cal) == gold:
                        n_correct_both += 1
            acc_rot = n_correct_rot / len(by_example) if by_example else float("nan")
            acc_both = n_correct_both / len(by_example) if (prior is not None and by_example) \
                else None

            acc_prior_only = None
            if prior is not None and baseline_records:
                n_correct_prior = 0
                for r in baseline_records:
                    cal = metrics.contextual_calibration(r["probabilities"], prior)
                    if metrics.argmax_id(cal) == r["gold_id"]:
                        n_correct_prior += 1
                acc_prior_only = n_correct_prior / len(baseline_records)

            rows.append({
                "model": model_name, "dataset": dataset,
                "acc_baseline_pct": baseline_acc * 100,
                "flip_baseline_pct": baseline_flip * 100,
                "acc_prior_corrected_pct": acc_prior_only * 100 if acc_prior_only is not None else None,
                "acc_rotation_avg_pct": acc_rot * 100,
                "acc_prior_plus_rotation_avg_pct": acc_both * 100 if acc_both is not None else None,
            })
    _write_csv("phaseB_b4_mitigations.csv", rows)

    plt = _mpl()
    fig, axes = plt.subplots(1, len(MODELS_B), figsize=(8 * len(MODELS_B), 5), squeeze=False)
    for ax, model_name in zip(axes[0], MODELS_B):
        sub = [r for r in rows if r["model"] == model_name]
        labels = [r["dataset"] for r in sub]
        conditions = [("acc_baseline_pct", "antes"), ("acc_prior_corrected_pct", "+prior"),
                     ("acc_rotation_avg_pct", "+rotação"),
                     ("acc_prior_plus_rotation_avg_pct", "+ambos")]
        width = 0.8 / len(conditions)
        for ci, (key, label) in enumerate(conditions):
            vals = [r[key] if r[key] is not None else 0 for r in sub]
            xs = [i + ci * width for i in range(len(sub))]
            ax.bar(xs, vals, width=width, label=label)
        ax.set_xticks([i + width * (len(conditions) - 1) / 2 for i in range(len(sub))])
        ax.set_xticklabels(labels)
        ax.set_title(model_name); ax.set_ylabel("acurácia (%)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "b4_mitigations_before_after.png", dpi=150)
    import matplotlib.pyplot as plt2
    plt2.close(fig)


# ============================================================= B5 =====
def b5_analysis():
    calib_rows = []
    mech_rows = []
    prior_cache = {}
    pref_pos_cache = {}
    for model_name in MODELS_B:
        for dataset in ("banking20", "newsgroups"):
            p = b_log_path("b3", "empty", model_name, dataset)
            if p.exists():
                non_noul = [r for r in read_jsonl(p) if r["qtype"] != "noul"]
                prior_cache[(model_name, dataset)] = _prior_by_id(non_noul)

    for model_name in MODELS_B:
        for dataset in DATASETS:
            orig_path = phaseA.log_path(model_name, dataset)
            if not orig_path.exists():
                continue
            all_records = read_jsonl(orig_path)
            full_sweep = [r for r in all_records if r["qtype"] != "noul"]
            if full_sweep:
                pref_pos_cache[(model_name, dataset)] = metrics.argmax_id(
                    {str(k): v for k, v in
                     metrics.position_choice_distribution(full_sweep).items()})

            baseline = [r for r in all_records if r["condition"] in ("rot_0", "perm_0", "orig")]

            def slice_stats(recs, label_extra=None):
                if not recs:
                    return
                acc = metrics.accuracy(recs)
                maj = metrics.majority_class_baseline(recs)
                rand = metrics.random_baseline(recs)
                row = {"model": model_name, "dataset": dataset, "slice": label_extra or "all",
                      "n": len(recs), "acc_pct": acc * 100,
                      "majority_baseline_pct": maj * 100 if maj == maj else None,
                      "random_baseline_pct": rand * 100 if rand == rand else None,
                      "high_conf_error_rate_pct": high_confidence_error_rate(recs) * 100
                      if recs else None}
                # ECE just needs probabilities + correctness, which every qtype (incl. noul)
                # has, so it is computed over the whole slice, not just choice/score.
                row["ece_15bins"] = metrics.ece(recs) if recs else None
                calib_rows.append(row)

            slice_stats(baseline)
            if dataset == "typed_decisions":
                workflows = sorted({r["workflow"] for r in baseline if r["workflow"]})
                for wf in workflows:
                    slice_stats([r for r in baseline if r["workflow"] == wf], f"workflow={wf}")
                qtypes = sorted({r["qtype"] for r in baseline})
                for qt in qtypes:
                    slice_stats([r for r in baseline if r["qtype"] == qt], f"qtype={qt}")

            # "single mechanism" test on the choice/score baseline
            base_ns = [r for r in baseline if r["qtype"] != "noul"]
            hits = [r for r in base_ns if r["chosen_id"] == r["gold_id"]]
            errs = [r for r in base_ns if r["chosen_id"] != r["gold_id"]]
            pref_pos = pref_pos_cache.get((model_name, dataset))
            prior = prior_cache.get((model_name, dataset))
            for group_name, group in (("hits", hits), ("errors", errs)):
                if not group:
                    continue
                ent = statistics.mean(metrics.entropy(r["probabilities"]) for r in group)
                row = {"model": model_name, "dataset": dataset, "group": group_name,
                      "n": len(group), "mean_entropy": ent}
                if pref_pos is not None:
                    row["agree_with_preferred_position_pct"] = statistics.mean(
                        str(r["chosen_position"]) == pref_pos for r in group) * 100
                if prior is not None:
                    prior_argmax = metrics.argmax_id(prior)
                    row["agree_with_prior_argmax_id_pct"] = statistics.mean(
                        r["chosen_id"] == prior_argmax for r in group) * 100
                mech_rows.append(row)

    _write_csv("phaseB_b5_calibration.csv", calib_rows)
    _write_csv("phaseB_b5_mechanism.csv", mech_rows)

    plt = _mpl()
    fig, ax = plt.subplots(figsize=(10, 5))
    base = [r for r in calib_rows if r["slice"] == "all"]
    names = sorted({r["dataset"] for r in base})
    width = 0.8 / max(len(MODELS_B), 1)
    for mi, model_name in enumerate(MODELS_B):
        vals = []
        for name in names:
            match = [r for r in base if r["model"] == model_name and r["dataset"] == name]
            vals.append(match[0]["ece_15bins"] * 100 if match and match[0]["ece_15bins"] is not None else 0)
        xs = [i + mi * width for i in range(len(names))]
        ax.bar(xs, vals, width=width, label=model_name)
    ax.set_xticks([i + width * (len(MODELS_B) - 1) / 2 for i in range(len(names))])
    ax.set_xticklabels(names)
    ax.set_ylabel("ECE (15 bins, %)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "b5_ece_by_benchmark.png", dpi=150)
    import matplotlib.pyplot as plt2
    plt2.close(fig)

    wf_rows = [r for r in calib_rows if r["dataset"] == "typed_decisions"
              and r["slice"].startswith("workflow=")]
    if wf_rows:
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        wf_names = sorted({r["slice"] for r in wf_rows})
        for mi, model_name in enumerate(MODELS_B):
            vals = []
            for wf in wf_names:
                match = [r for r in wf_rows if r["model"] == model_name and r["slice"] == wf]
                vals.append(match[0]["ece_15bins"] * 100 if match and match[0]["ece_15bins"] is not None else 0)
            xs = [i + mi * width for i in range(len(wf_names))]
            ax2.bar(xs, vals, width=width, label=model_name)
        ax2.set_xticks([i + width * (len(MODELS_B) - 1) / 2 for i in range(len(wf_names))])
        ax2.set_xticklabels([w.replace("workflow=", "") for w in wf_names], rotation=20, ha="right")
        ax2.set_ylabel("ECE (15 bins, %)")
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        fig2.savefig(FIGURES_DIR / "b5_ece_by_workflow.png", dpi=150)
        plt2.close(fig2)


def high_confidence_error_rate(records, threshold=0.9):
    return metrics.high_confidence_error_rate(records, threshold)


# ============================================================= B6 =====
def b6_analysis():
    rows = []
    for model_name in MODELS_B:
        orig_path = phaseA.log_path(model_name, "typed_decisions")
        descriptive = [r for r in read_jsonl(orig_path) if r["qtype"] == "noul"
                       and r["condition"] == "orig"] if orig_path.exists() else []
        literal_path = b_log_path("b6", "literal", model_name, "typed_decisions")
        literal = read_jsonl(literal_path) if literal_path.exists() else []
        acc_desc = metrics.accuracy(descriptive) if descriptive else float("nan")
        acc_lit = metrics.accuracy(literal) if literal else float("nan")
        rows.append({
            "model": model_name,
            "n_descriptive": len(descriptive), "n_literal": len(literal),
            "acc_descriptive_pct": acc_desc * 100 if acc_desc == acc_desc else None,
            "acc_literal_pct": acc_lit * 100 if acc_lit == acc_lit else None,
            "n_correct_descriptive": sum(r["chosen_id"] == r["gold_id"] for r in descriptive),
            "n_correct_literal": sum(r["chosen_id"] == r["gold_id"] for r in literal),
            "official_card_descriptive_483_of_600": True,
            "official_card_literal_391_of_600": True,
        })
    _write_csv("phaseB_b6_noul_literal.csv", rows)


def run_all_analysis():
    print("=== B1 ===", flush=True); b1_analysis()
    print("=== B2 ===", flush=True); b2_analysis()
    print("=== B3 ===", flush=True); b3_analysis()
    print("=== B4 ===", flush=True); b4_analysis()
    print("=== B5 ===", flush=True); b5_analysis()
    print("=== B6 ===", flush=True); b6_analysis()


if __name__ == "__main__":
    run_all_analysis()
