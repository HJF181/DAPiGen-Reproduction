import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPRO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.modules.Earlystopping import EarlyStopping
from repro.modules.FraGAT import NewFraGATNet
from repro.modules.Set_Seed_Reproducibility import set_seed
from repro.modules.atom_featurizer import classic_atom_featurizer
from repro.modules.bond_featurizer import classic_bond_featurizer
from repro.modules.count_parameters import count_parameters
from repro.modules.csv_dataset import MoleculeCSVDataset
from repro.modules.dgltools import collate_fraggraphs
from repro.modules.group_splitter import build_group_keys, group_split_dataset
from repro.modules.junctiontree_encoder import JT_SubGraph
from repro.modules.mol2graph import smiles_2_bigraph
from repro.modules.mol_featurizer import classic_mol_featurizer
from repro.modules.piplines import PreFetch, evaluate_frag, train_epoch_frag
from repro.modules.scaler import Standardization

ATOM_REMOVE = ["Sn", "As", "Ti", "Ca", "Fe"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_clean_strength(csv_path: Path):
    df_raw = pd.read_csv(csv_path)
    counts = {"raw_rows": int(len(df_raw))}
    df = df_raw.dropna(subset=["smile", "value_mean"]).copy()
    df["smile"] = df["smile"].astype(str)
    for elem in ATOM_REMOVE:
        mask = df["smile"].str.contains(elem, regex=False)
        if int(mask.sum()) > 0:
            df = df.loc[~mask].copy()
    valid_smiles, valid_rows = [], []
    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["smile"])
        if mol is not None:
            valid_smiles.append(Chem.MolToSmiles(mol))
            valid_rows.append(idx)
    df = df.loc[valid_rows].copy().reset_index(drop=True)
    df["smile"] = valid_smiles
    counts["after_canonicalize"] = int(len(df))
    return df, counts


def metrics_to_dict(m):
    return {
        "R2": round(float(m.R2), 4), "MAE": round(float(m.MAE), 3),
        "RMSE": round(float(m.RMSE), 3), "MAPE": round(float(m.MAPE), 4),
        "MaxErr": round(float(m.MaxErr), 3),
    }


def main():
    default_prop_dir = REPRO_DIR / "outputs" / "FraGAT" / "strength"
    parser = argparse.ArgumentParser(description="Train FraGAT for strength with group split.")
    parser.add_argument("--group-by", choices=["formula_value", "murcko"], default="formula_value")
    parser.add_argument("--data", type=Path, default=REPRO_DIR / "data" / "strength.csv")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=default_prop_dir / "cache")
    parser.add_argument("--split-seed", type=int, default=331)
    parser.add_argument("--model-seed", type=int, default=2023)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = full batch")
    parser.add_argument("--max-epoch", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--init-lr", type=float, default=2e-3)
    parser.add_argument("--lr-reduce-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=30)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else default_prop_dir / f"out_group_{args.group_by}"
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA is not available!"
    set_seed(seed=args.model_seed)

    df, counts = load_and_clean_strength(args.data)
    fragmentation = JT_SubGraph(scheme="MG_plus_reference")
    cache_path = str(args.cache_dir / "strength_frag_graphs.bin")
    err_log = str(out_dir / "featurize_errors.csv")
    dataset = MoleculeCSVDataset(
        df, smiles_2_bigraph, classic_atom_featurizer, classic_bond_featurizer, classic_mol_featurizer,
        cache_path, load=True, error_log=err_log, fragmentation=fragmentation,
    )
    assert len(dataset.motif_graphs) == len(dataset.smiles) == len(dataset), "Fragmentation count mismatch!"
    counts["after_graph_featurize"] = int(len(dataset))
    counts["frag_dim"] = int(fragmentation.frag_dim)

    raw_vals = dataset.values.numpy().flatten()
    group_keys = build_group_keys(dataset.smiles, raw_vals, group_by=args.group_by)
    train_set, val_set, test_set, raw_set, group_info = group_split_dataset(
        dataset, group_keys, seed=args.split_seed, frac_train=0.8, frac_val=0.1
    )
    counts.update(group_info)

    scaling = Standardization(dataset.values[train_set.indices].numpy())
    dataset.values = (dataset.values - float(scaling.mu)) / float(scaling.dev)
    counts["train_n"] = int(len(train_set))
    counts["val_n"] = int(len(val_set))
    counts["test_n"] = int(len(test_set))
    counts["scaler_mu_train"] = round(float(scaling.mu), 4)
    counts["scaler_dev_train"] = round(float(scaling.dev), 4)

    scaler_path = out_dir / "strength_scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaling, f)

    bs = len(train_set) if args.batch_size <= 0 else args.batch_size
    train_loader = DataLoader(train_set, collate_fn=collate_fraggraphs, batch_size=bs, shuffle=False)
    val_loader = DataLoader(val_set, collate_fn=collate_fraggraphs, batch_size=len(val_set), shuffle=False)
    test_loader = DataLoader(test_set, collate_fn=collate_fraggraphs, batch_size=len(test_set), shuffle=False)
    raw_loader = DataLoader(raw_set, collate_fn=collate_fraggraphs, batch_size=bs, shuffle=False)
    fetched = PreFetch(train_loader, val_loader, test_loader, raw_loader, frag=1)

    net_params = {
        "num_atom_type": 36, "num_bond_type": 12, "frag_dim": int(fragmentation.frag_dim),
        "hidden_dim": args.hidden_dim, "num_heads": args.num_heads,
        "dropout": args.dropout, "depth": args.depth, "layers": args.layers,
        "sigmoid": False, "residual": False, "batch_norm": False, "layer_norm": False, "device": "cuda",
    }
    model = NewFraGATNet(net_params).to(device="cuda")
    n_param = int(count_parameters(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_reduce_factor, patience=args.lr_patience, verbose=False
    )
    ckpt_path = out_dir / "best_strength_fragat.pt"
    early_stopping = EarlyStopping(patience=args.patience, path=str(ckpt_path))

    history = []
    best_epoch, best_val_loss, stop_reason = 0, float("inf"), "max_epoch"
    for epoch in range(1, args.max_epoch + 1):
        model, tr_loss, tr_m = train_epoch_frag(
            model, optimizer, scaling, fetched.train_iter,
            fetched.train_batched_origin_graph_list, fetched.train_batched_frag_graph_list,
            fetched.train_batched_motif_graph_list, fetched.train_targets_list, fetched.train_smiles_list, n_param,
        )
        va_loss, va_m = evaluate_frag(
            model, scaling, fetched.val_iter,
            fetched.val_batched_origin_graph_list, fetched.val_batched_frag_graph_list,
            fetched.val_batched_motif_graph_list, fetched.val_targets_list, fetched.val_smiles_list, n_param,
        )
        lr = float(optimizer.param_groups[0]["lr"])
        history.append({
            "epoch": epoch, "lr": lr, "train_loss": float(tr_loss), "val_loss": float(va_loss),
            "train_R2": float(tr_m.R2), "val_R2": float(va_m.R2),
            "train_RMSE": float(tr_m.RMSE), "val_RMSE": float(va_m.RMSE),
        })
        if va_loss < best_val_loss:
            best_val_loss, best_epoch = float(va_loss), epoch
        scheduler.step(va_loss)
        if optimizer.param_groups[0]["lr"] < args.min_lr:
            stop_reason = f"min_lr_at_epoch_{epoch}"
            break
        early_stopping(va_loss, model)
        if early_stopping.early_stop:
            stop_reason = f"early_stop_at_epoch_{epoch}"
            break

    model = early_stopping.load_checkpoint(model)
    results, pred_rows = {}, []
    for split_name, it, og, fg, mg, ys, smis in [
        ("train", fetched.train_iter, fetched.train_batched_origin_graph_list, fetched.train_batched_frag_graph_list,
         fetched.train_batched_motif_graph_list, fetched.train_targets_list, fetched.train_smiles_list),
        ("val", fetched.val_iter, fetched.val_batched_origin_graph_list, fetched.val_batched_frag_graph_list,
         fetched.val_batched_motif_graph_list, fetched.val_targets_list, fetched.val_smiles_list),
        ("test", fetched.test_iter, fetched.test_batched_origin_graph_list, fetched.test_batched_frag_graph_list,
         fetched.test_batched_motif_graph_list, fetched.test_targets_list, fetched.test_smiles_list),
        ("all", fetched.all_iter, fetched.all_batched_origin_graph_list, fetched.all_batched_frag_graph_list,
         fetched.all_batched_motif_graph_list, fetched.all_targets_list, fetched.all_smiles_list),
    ]:
        loss, m, pred, true, s_batches = evaluate_frag(model, scaling, it, og, fg, mg, ys, smis, n_param, flag=True)
        results[split_name] = {"loss": round(float(loss), 5), **metrics_to_dict(m)}
        if split_name != "all":
            flat_s = [s for bs in s_batches for s in bs]
            for smi, yt, yp in zip(flat_s, true.numpy().flatten(), pred.numpy().flatten()):
                pred_rows.append({
                    "split": split_name, "smile": smi,
                    "y_true": round(float(yt), 3), "y_pred": round(float(yp), 3),
                    "residual": round(float(yp - yt), 3),
                })

    hist_df = pd.DataFrame(history)
    hist_path = out_dir / "strength_history.csv"
    hist_df.to_csv(hist_path, index=False)
    pred_df = pd.DataFrame(pred_rows)
    pred_path = out_dir / "strength_pred_vs_true.csv"
    pred_df.to_csv(pred_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"Best ep={best_epoch}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (standardized)")
    axes[0].set_title(f"Strength FraGAT ({args.group_by}) Curve")
    axes[0].legend(frameon=False)
    for split_name, color in [("train", "#4C78A8"), ("val", "#F58518"), ("test", "#E45756")]:
        sub = pred_df[pred_df["split"] == split_name]
        axes[1].scatter(sub["y_true"], sub["y_pred"], s=14, alpha=0.65, color=color,
                        label=f"{split_name} (R2={results[split_name]['R2']:.3f}, RMSE={results[split_name]['RMSE']:.1f})")
    lo_raw = min(pred_df["y_true"].min(), pred_df["y_pred"].min())
    hi_raw = max(pred_df["y_true"].max(), pred_df["y_pred"].max())
    pad = max(5.0, 0.05 * (hi_raw - lo_raw))
    axes[1].plot([lo_raw - pad, hi_raw + pad], [lo_raw - pad, hi_raw + pad], "k--", linewidth=1)
    axes[1].set_xlim(lo_raw - pad, hi_raw + pad)
    axes[1].set_ylim(lo_raw - pad, hi_raw + pad)
    axes[1].set_xlabel("True Strength")
    axes[1].set_ylabel("Predicted Strength")
    axes[1].set_title(f"Strength FraGAT Parity ({args.group_by})")
    axes[1].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    fig_path = out_dir / "strength_parity_and_loss.png"
    plt.savefig(fig_path)
    plt.close(fig)

    summary = {
        "model": "FraGAT", "property": "strength", "split_mode": f"group_{args.group_by}",
        "input_csv": str(args.data), "input_sha256": sha256_file(args.data),
        "out_dir": str(out_dir), "device": torch.cuda.get_device_name(0), "n_params": n_param,
        "params": {
            "group_by": args.group_by, "split_seed": args.split_seed, "model_seed": args.model_seed,
            "batch_size": bs, "max_epoch": args.max_epoch, "patience": args.patience,
            "init_lr": args.init_lr, "lr_reduce_factor": args.lr_reduce_factor,
            "lr_patience": args.lr_patience, "min_lr": args.min_lr, "weight_decay": args.weight_decay,
            "y_scaler": "Standardization_train_only",
        },
        "net_params": net_params, "counts": counts,
        "epochs_run": int(len(history)), "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 5), "stop_reason": stop_reason,
        "elapsed_sec": round(time.time() - t_start, 2), "metrics": results,
        "output_sha256": {
            "best_strength_fragat.pt": sha256_file(ckpt_path),
            "strength_scaler.pkl": sha256_file(scaler_path),
            "strength_pred_vs_true.csv": sha256_file(pred_path),
            "strength_history.csv": sha256_file(hist_path),
            "strength_parity_and_loss.png": sha256_file(fig_path),
        },
    }
    (out_dir / "strength_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
