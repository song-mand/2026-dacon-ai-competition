"""Error audit for experiment 21, focused on sess_au domain shift."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from galt_action_graph_27 import (
    ACTIONS,
    load_training_rows,
    reconstruct_attention_oof,
)
from mdeberta_06_multimodal import current_prompt, previous_actions, safe_dict


def source_name(sample_id: str) -> str:
    if sample_id.startswith("sess_au"):
        return "au"
    if sample_id.startswith("sess_sim"):
        return "sim"
    return "other"


def class_rows(labels: np.ndarray, predictions: np.ndarray) -> list[dict[str, Any]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(len(ACTIONS)),
        zero_division=0,
    )
    return [
        {
            "action": action,
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
        }
        for index, action in enumerate(ACTIONS)
    ]


def top_confusions(
    labels: np.ndarray, predictions: np.ndarray, limit: int = 30
) -> list[dict[str, Any]]:
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(ACTIONS)))
    true_support = matrix.sum(axis=1)
    rows: list[dict[str, Any]] = []
    for true_index in range(len(ACTIONS)):
        for predicted_index in range(len(ACTIONS)):
            if true_index == predicted_index or matrix[true_index, predicted_index] == 0:
                continue
            rows.append(
                {
                    "true": ACTIONS[true_index],
                    "predicted": ACTIONS[predicted_index],
                    "count": int(matrix[true_index, predicted_index]),
                    "true_class_rate": float(
                        matrix[true_index, predicted_index] / max(1, true_support[true_index])
                    ),
                }
            )
    return sorted(rows, key=lambda row: row["count"], reverse=True)[:limit]


def metric_profile(
    samples: list[dict[str, Any]], rows: np.ndarray, correct: np.ndarray, margin: np.ndarray
) -> dict[str, Any]:
    subset_correct = correct[rows]
    meta_rows = [safe_dict(samples[index].get("session_meta")) for index in rows]
    turns = np.asarray([int(meta.get("turn_index", 0) or 0) for meta in meta_rows])
    prompt_lengths = np.asarray([len(current_prompt(samples[index])) for index in rows])
    histories = np.asarray([len(previous_actions(samples[index])) for index in rows])
    budgets = np.asarray([
        float(meta.get("budget_tokens_remaining", 0) or 0) for meta in meta_rows
    ])
    result: dict[str, Any] = {
        "rows": int(len(rows)),
        "accuracy": float(subset_correct.mean()),
    }
    for name, values in (
        ("turn", turns),
        ("prompt_chars", prompt_lengths),
        ("history_actions", histories),
        ("budget_tokens", budgets),
        ("confidence_margin", margin[rows]),
    ):
        result[name] = {
            "mean": float(values.mean()),
            "correct_mean": float(values[subset_correct].mean()) if subset_correct.any() else 0.0,
            "wrong_mean": float(values[~subset_correct].mean()) if (~subset_correct).any() else 0.0,
            "p25": float(np.quantile(values, 0.25)),
            "p50": float(np.quantile(values, 0.50)),
            "p75": float(np.quantile(values, 0.75)),
        }
    return result


def representative_errors(
    samples: list[dict[str, Any]],
    labels: np.ndarray,
    predictions: np.ndarray,
    logits: np.ndarray,
    rows: np.ndarray,
    pairs: list[dict[str, Any]],
    examples_per_pair: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for pair in pairs:
        true_index = ACTIONS.index(pair["true"])
        predicted_index = ACTIONS.index(pair["predicted"])
        selected = rows[
            (labels[rows] == true_index) & (predictions[rows] == predicted_index)
        ]
        if len(selected) == 0:
            continue
        pair_margin = logits[selected, predicted_index] - logits[selected, true_index]
        order = np.argsort(-pair_margin)[:examples_per_pair]
        examples: list[dict[str, Any]] = []
        for index in selected[order]:
            sample = samples[int(index)]
            meta = safe_dict(sample.get("session_meta"))
            prompt = " ".join(current_prompt(sample).split())
            examples.append(
                {
                    "id": str(sample.get("id", "")),
                    "prompt": prompt[:500],
                    "history_actions": previous_actions(sample)[-6:],
                    "turn_index": int(meta.get("turn_index", 0) or 0),
                    "pred_minus_true_logit": float(
                        logits[index, predicted_index] - logits[index, true_index]
                    ),
                }
            )
        output.append({**pair, "examples": examples})
    return output


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Experiment 28 domain audit",
        "",
        f"Model-21 OOF macro F1: {report['macro_f1']:.6f}",
        "",
        "## Domain summary",
        "",
        "| source | rows | accuracy | macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("sim", "au"):
        domain = report["domains"][name]
        lines.append(
            f"| {name} | {domain['rows']:,} | {domain['accuracy']:.6f} | {domain['macro_f1']:.6f} |"
        )
    for name in ("sim", "au"):
        lines.extend(["", f"## {name} per-class F1", "", "| action | support | precision | recall | F1 |", "|---|---:|---:|---:|---:|"])
        for row in report["domains"][name]["per_class"]:
            lines.append(
                f"| {row['action']} | {row['support']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
            )
    lines.extend(["", "## AU top confusions", "", "| true | predicted | count | true-class rate |", "|---|---|---:|---:|"])
    for row in report["domains"]["au"]["top_confusions"]:
        lines.append(
            f"| {row['true']} | {row['predicted']} | {row['count']} | {row['true_class_rate']:.3f} |"
        )
    lines.extend(["", "## Label-prior ratio AU / SIM", "", "| action | sim | au | ratio |", "|---|---:|---:|---:|"])
    for row in report["prior_shift"]:
        lines.append(
            f"| {row['action']} | {row['sim_rate']:.4f} | {row['au_rate']:.4f} | {row['au_to_sim_ratio']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--attention-cache", type=Path, default=Path("./artifacts/cache/attention_residual_21.safetensors"))
    parser.add_argument("--attention-validation", type=Path, default=Path("./artifacts/attention_residual_21_validation.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("./analysis/domain_audit_28"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--example-pairs", type=int, default=12)
    parser.add_argument("--examples-per-pair", type=int, default=4)
    args = parser.parse_args()

    samples, labels, groups = load_training_rows(args.data_dir, None)
    logits, _, _ = reconstruct_attention_oof(
        samples,
        labels,
        groups,
        args.attention_cache,
        args.attention_validation,
        args.folds,
        args.seed,
        args.batch_size,
    )
    predictions = logits.argmax(axis=1)
    ordered = np.sort(logits, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    correct = predictions == labels
    sources = np.asarray([source_name(str(sample.get("id", ""))) for sample in samples])
    report: dict[str, Any] = {
        "rows": len(samples),
        "macro_f1": float(
            precision_recall_fscore_support(
                labels, predictions, labels=np.arange(len(ACTIONS)), average="macro", zero_division=0
            )[2]
        ),
        "domains": {},
    }
    source_rows: dict[str, np.ndarray] = {}
    for source in ("sim", "au"):
        rows = np.flatnonzero(sources == source)
        source_rows[source] = rows
        domain_macro = precision_recall_fscore_support(
            labels[rows],
            predictions[rows],
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )[2]
        report["domains"][source] = {
            "rows": int(len(rows)),
            "accuracy": float(correct[rows].mean()),
            "macro_f1": float(domain_macro),
            "per_class": class_rows(labels[rows], predictions[rows]),
            "top_confusions": top_confusions(labels[rows], predictions[rows]),
            "profile": metric_profile(samples, rows, correct, margin),
        }

    sim_counts = np.bincount(labels[source_rows["sim"]], minlength=len(ACTIONS))
    au_counts = np.bincount(labels[source_rows["au"]], minlength=len(ACTIONS))
    sim_rates = sim_counts / sim_counts.sum()
    au_rates = au_counts / au_counts.sum()
    report["prior_shift"] = [
        {
            "action": action,
            "sim_count": int(sim_counts[index]),
            "au_count": int(au_counts[index]),
            "sim_rate": float(sim_rates[index]),
            "au_rate": float(au_rates[index]),
            "au_to_sim_ratio": float(au_rates[index] / max(1e-9, sim_rates[index])),
        }
        for index, action in enumerate(ACTIONS)
    ]
    au_pairs = report["domains"]["au"]["top_confusions"][: args.example_pairs]
    report["au_representative_errors"] = representative_errors(
        samples,
        labels,
        predictions,
        logits,
        source_rows["au"],
        au_pairs,
        args.examples_per_pair,
    )
    report["au_history_last_action"] = Counter(
        previous_actions(samples[index])[-1] if previous_actions(samples[index]) else "<none>"
        for index in source_rows["au"]
    ).most_common()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "report.json"
    markdown_path = args.output_dir / "report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    print(f"report_json={json_path} report_markdown={markdown_path}")
    print(f"model21_macro_f1={report['macro_f1']:.6f}")
    for source in ("sim", "au"):
        domain = report["domains"][source]
        print(
            f"source={source} rows={domain['rows']:,} accuracy={domain['accuracy']:.6f} "
            f"macro_f1={domain['macro_f1']:.6f}"
        )
        print("lowest_f1=", [
            (row["action"], round(row["f1"], 4), row["support"])
            for row in sorted(domain["per_class"], key=lambda value: value["f1"])[:6]
        ])
    print("au_top_confusions=")
    for row in report["domains"]["au"]["top_confusions"][:15]:
        print(
            f"  {row['true']:18s} -> {row['predicted']:18s} "
            f"count={row['count']:4d} rate={row['true_class_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
