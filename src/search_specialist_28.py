"""Honest four-way search specialist over the frozen experiment-28 cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import classification_report, f1_score
from torch import nn

from mdeberta_06_multimodal import ACTIONS, load_jsonl
from mdeberta_11_cached_reuse import cached_loader, collect_head_logits, load_head


SEARCH_COUNT = 4


def fixed_macro(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        f1_score(
            labels,
            predictions,
            labels=np.arange(len(ACTIONS)),
            average="macro",
            zero_division=0,
        )
    )


class SearchSpecialist(nn.Module):
    def __init__(self, fusion_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.global_branch = nn.Sequential(
            nn.LayerNorm(SEARCH_COUNT), nn.Linear(SEARCH_COUNT, 32), nn.GELU()
        )
        self.residual = nn.Sequential(
            nn.Linear(hidden_dim + 32, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, SEARCH_COUNT),
        )
        self.scale = nn.Parameter(torch.tensor(-1.5))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, fusion: torch.Tensor, global_logits: torch.Tensor) -> torch.Tensor:
        centered = global_logits - global_logits.mean(dim=1, keepdim=True)
        hidden = torch.cat((self.fusion(fusion), self.global_branch(centered)), dim=1)
        return global_logits + torch.sigmoid(self.scale) * self.residual(hidden)


@torch.no_grad()
def global_head_logits(
    cache: dict[str, torch.Tensor], head_dir: Path, batch_size: int, device: torch.device
) -> np.ndarray:
    model, config = load_head(head_dir, device)
    rows = np.arange(len(cache["labels"]))
    loader = cached_loader(
        cache["fusion"], cache["base_logits"], cache["labels"].long(),
        rows, batch_size, False,
    )
    head_logits, base_logits, _ = collect_head_logits(model, loader, device)
    weight = float(config.get("correction_weight", 1.0))
    bias = np.asarray(config.get("class_bias", [0.0] * len(ACTIONS)), dtype=np.float32)
    return base_logits + weight * (head_logits - base_logits) + bias[None, :]


def read_ids(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def split_rows(samples: list[dict], dev_path: Path, eval_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = [str(sample.get("id", "")) for sample in samples]
    dev_ids = read_ids(dev_path)
    eval_ids = read_ids(eval_path)
    dev_mask = np.asarray([sample_id in dev_ids for sample_id in ids])
    eval_mask = np.asarray([sample_id in eval_ids for sample_id in ids])
    train_rows = np.flatnonzero(~dev_mask & ~eval_mask)
    dev_rows = np.flatnonzero(dev_mask)
    eval_rows = np.flatnonzero(eval_mask)
    if len(dev_rows) != len(dev_ids) or len(eval_rows) != len(eval_ids):
        raise ValueError("Specialist manifest row mismatch")
    return train_rows, dev_rows, eval_rows


@torch.no_grad()
def predict_specialist(
    model: SearchSpecialist,
    fusion: torch.Tensor,
    global_logits: torch.Tensor,
    rows: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    output: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        selected = torch.as_tensor(rows[start : start + batch_size], dtype=torch.long)
        logits = model(
            fusion[selected].to(device=device, dtype=torch.float32),
            global_logits[selected].to(device=device, dtype=torch.float32)[:, :SEARCH_COUNT],
        )
        output.append(logits.cpu().numpy())
    return np.concatenate(output)


def routed_predictions(
    global_logits: np.ndarray, specialist_logits: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, int]:
    predictions = global_logits[rows].argmax(axis=1)
    routed = predictions < SEARCH_COUNT
    predictions[routed] = specialist_logits[routed].argmax(axis=1)
    return predictions, int(routed.sum())


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    samples = load_jsonl(args.data_dir / "train.jsonl")
    train_rows, dev_rows, _ = split_rows(samples, args.dev_ids, args.eval_ids)
    cache = load_file(args.cache, device="cpu")
    labels = cache["labels"].long()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_np = global_head_logits(cache, args.head_dir, args.eval_batch_size, device)
    global_logits = torch.from_numpy(global_np)
    search_train = train_rows[labels[train_rows].numpy() < SEARCH_COUNT]
    model = SearchSpecialist(
        int(cache["fusion"].shape[1]), args.hidden_dim, args.dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    counts = torch.bincount(labels[search_train], minlength=SEARCH_COUNT).float()
    weights = counts.rsqrt()
    weights /= weights.mean()
    weights = weights.to(device)
    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    train_tensor = torch.as_tensor(search_train, dtype=torch.long)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = train_tensor[torch.randperm(len(train_tensor))]
        total_loss = 0.0
        batches = 0
        for start in range(0, len(permutation), args.batch_size):
            selected = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                cache["fusion"][selected].to(device=device, dtype=torch.float32),
                global_logits[selected].to(device=device, dtype=torch.float32)[:, :SEARCH_COUNT],
            )
            target = labels[selected].to(device)
            loss = nn.functional.cross_entropy(
                output, target, weight=weights, label_smoothing=args.label_smoothing
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        scheduler.step()
        model.eval()
        specialist = predict_specialist(
            model, cache["fusion"], global_logits, dev_rows,
            args.eval_batch_size, device,
        )
        predictions, routed = routed_predictions(global_np, specialist, dev_rows)
        score = fixed_macro(labels[dev_rows].numpy(), predictions)
        base_score = fixed_macro(
            labels[dev_rows].numpy(), global_np[dev_rows].argmax(axis=1)
        )
        print(
            f"epoch={epoch}/{args.epochs} loss={total_loss/max(1,batches):.5f} "
            f"base_macro_f1={base_score:.6f} specialist_macro_f1={score:.6f} "
            f"delta={score-base_score:+.6f} routed={routed:,}"
        )
        if score > best_score + args.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
                break
    if best_state is None:
        raise RuntimeError("No specialist checkpoint was selected")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensor.to(torch.float16).contiguous() for name, tensor in best_state.items()},
        args.output_dir / "search_specialist.safetensors",
    )
    config = {
        "fusion_dim": int(cache["fusion"].shape[1]),
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "best_epoch": best_epoch,
        "dev_macro_f1": best_score,
        "actions": list(ACTIONS[:SEARCH_COUNT]),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"specialist_saved={args.output_dir} best_epoch={best_epoch} dev_macro_f1={best_score:.6f}")


def evaluate(args: argparse.Namespace) -> None:
    samples = load_jsonl(args.data_dir / "train.jsonl")
    _, _, eval_rows = split_rows(samples, args.dev_ids, args.eval_ids)
    cache = load_file(args.cache, device="cpu")
    labels = cache["labels"].long()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_np = global_head_logits(cache, args.head_dir, args.eval_batch_size, device)
    global_logits = torch.from_numpy(global_np)
    config = json.loads((args.output_dir / "config.json").read_text(encoding="utf-8"))
    model = SearchSpecialist(
        int(config["fusion_dim"]), int(config["hidden_dim"]), float(config["dropout"])
    )
    state = load_file(args.output_dir / "search_specialist.safetensors", device="cpu")
    model.load_state_dict({name: value.float() for name, value in state.items()}, strict=True)
    model.to(device).eval()
    specialist = predict_specialist(
        model, cache["fusion"], global_logits, eval_rows,
        args.eval_batch_size, device,
    )
    predictions, routed = routed_predictions(global_np, specialist, eval_rows)
    base_predictions = global_np[eval_rows].argmax(axis=1)
    final_labels = labels[eval_rows].numpy()
    base_score = fixed_macro(final_labels, base_predictions)
    score = fixed_macro(final_labels, predictions)
    print(
        f"final_eval rows={len(eval_rows):,} base_macro_f1={base_score:.6f} "
        f"specialist_macro_f1={score:.6f} delta={score-base_score:+.6f} "
        f"routed={routed:,} changes={(predictions != base_predictions).sum():,}"
    )
    print(
        classification_report(
            final_labels, predictions, labels=np.arange(len(ACTIONS)),
            target_names=ACTIONS, digits=4, zero_division=0,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--head-dir", type=Path, required=True)
    parser.add_argument("--dev-ids", type=Path, required=True)
    parser.add_argument("--eval-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
