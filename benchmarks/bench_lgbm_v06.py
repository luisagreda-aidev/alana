"""Control 3 (Salto C): LightGBM (floating-point GBDT) evaluated on the EXACT same 104-feature
LOBO bit matrices exported by `alana06 bench-corpus --export-lgbm <dir>`.
Applies exact `pack_bit_stats` range parity clipping (tot<=24, blk<=16, min<=23) on training rows
so GBDT is never unfairly penalized by the 12-bit table packing ceiling between `mem_lobo` and
`compact_mem`, and passes `pstate`/`prev_class` as native categorical features.
Supports multi-shard test evaluation (`<dir1> [<dir2> ...]`) to keep peak disk usage low.
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np


def apply_pack_parity_clip(x: np.ndarray) -> np.ndarray:
    """Clip train `tot`, `blk`, and `min` buckets to exact 12-bit/4-bit CompactBitMemory06 ceilings."""
    for ch in range(14):
        base = 4 + 7 * ch if ch < 12 else (89 if ch == 12 else 97)
        np.minimum(x[:, base], 24.0, out=x[:, base])
        np.minimum(x[:, base + 1], 16.0, out=x[:, base + 1])
        np.minimum(x[:, base + 6], 23.0, out=x[:, base + 6])
    return x


def run_lgbm(train_dir: Path, test_dirs: list[Path], out_json: Path):
    meta_tr = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    nf = meta_tr["n_feats"]
    test_metas = [json.loads((td / "meta.json").read_text(encoding="utf-8")) for td in test_dirs]
    n_test = sum(m["n_test_bytes"] for m in test_metas)
    print(f"=== LightGBM Parity Control ({train_dir.name}) | n_feats={nf} | test_bytes={n_test:,} ===")

    total_train_s = 0.0
    total_infer_s = 0.0
    total_model_bytes = 0
    byte_losses = np.zeros(n_test, dtype=np.float64)
    byte_margins = np.zeros(n_test, dtype=np.float64)
    bit_margins = np.empty(n_test * 8, dtype=np.float64)
    bit_correct = np.empty(n_test * 8, dtype=np.uint8)

    for k in range(8):
        x_tr = np.fromfile(train_dir / f"x_tr_b{k}.u8", dtype=np.uint8).reshape(-1, nf).astype(np.float32)
        apply_pack_parity_clip(x_tr)
        y_tr = np.fromfile(train_dir / f"y_tr_b{k}.u8", dtype=np.uint8)

        t0 = time.perf_counter()
        dtrain = lgb.Dataset(x_tr, label=y_tr, categorical_feature=[1, 2], free_raw_data=True)
        params = {
            "objective": "binary",
            "num_leaves": 63,
            "learning_rate": 0.08,
            "min_data_in_leaf": 25,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.5,
            "num_threads": 8,
            "seed": 1729 + k,
            "verbose": -1,
        }
        bst = lgb.train(params, dtrain, num_boost_round=120)
        total_train_s += time.perf_counter() - t0
        total_model_bytes += len(bst.model_to_string().encode("utf-8"))

        p_tr = np.clip(bst.predict(x_tr[:50000], num_threads=4), 1e-6, 1.0 - 1e-6)
        tr_loss = float(-np.log2(np.where(y_tr[:50000] == 1, p_tr, 1.0 - p_tr)).mean())
        del x_tr, y_tr

        # Score across test shard(s) in strict single-thread CPU mode
        off = 0
        bit_loss_sum = 0.0
        bit_y_sum = 0.0
        bit_p_sum = 0.0
        for td in test_dirs:
            x_te = np.fromfile(td / f"x_te_b{k}.u8", dtype=np.uint8).reshape(-1, nf).astype(np.float32)
            y_te = np.fromfile(td / f"y_te_b{k}.u8", dtype=np.uint8)
            m = len(y_te)
            ti0 = time.perf_counter()
            p1 = np.clip(bst.predict(x_te, num_threads=1), 1e-6, 1.0 - 1e-6)
            total_infer_s += time.perf_counter() - ti0
            p_true = np.where(y_te == 1, p1, 1.0 - p1)
            loss = -np.log2(p_true)
            margin = np.abs(2.0 * p1 - 1.0)
            byte_losses[off : off + m] += loss
            byte_margins[off : off + m] += margin
            bit_margins[k * n_test + off : k * n_test + off + m] = margin
            bit_correct[k * n_test + off : k * n_test + off + m] = ((p1 >= 0.5).astype(np.uint8) == y_te).astype(np.uint8)
            bit_loss_sum += float(loss.sum())
            bit_y_sum += float(y_te.sum())
            bit_p_sum += float(p1.sum())
            off += m
            del x_te, y_te

        print(
            f"    bit {k}: train_loss={tr_loss:.4f} b | test_loss={bit_loss_sum/n_test:.4f} b | "
            f"mean_y={bit_y_sum/n_test:.4f} | mean_p={bit_p_sum/n_test:.4f}",
            flush=True,
        )

    bpb = float(byte_losses.mean())
    order = np.argsort(-byte_margins)
    k80 = max(1, int(round(n_test * 0.80)))
    bpb_sel80 = float(byte_losses[order[:k80]].mean())
    border = np.argsort(-bit_margins)
    kb80 = max(1, int(round(len(bit_margins) * 0.80)))
    hc80 = float(bit_correct[border[:kb80]].mean())
    bps = n_test / max(total_infer_s, 1e-9)
    us_per_byte = 1e6 / max(bps, 1.0)

    res = {
        "model": "LightGBM-GBDT-120x63-parity",
        "n_test_bytes": n_test,
        "bpb": round(bpb, 5),
        "bpb_sel80": round(bpb_sel80, 5),
        "hc80_acc": round(hc80, 5),
        "train_secs": round(total_train_s, 2),
        "infer_secs_1core": round(total_infer_s, 3),
        "bps_1core": round(bps, 1),
        "us_per_byte_1core": round(us_per_byte, 3),
        "model_text_mb": round(total_model_bytes / (1024 * 1024), 3),
        "flops_note": "Floating-point GBDT (120 trees x 8 bits + sigmoid, exact pack-ceiling parity + categorical pstate)",
    }
    print(
        f"  [LightGBM] BPB={bpb:.4f} (sel80={bpb_sel80:.4f}, hc80={hc80*100:.2f}%) | "
        f"train={total_train_s:.1f}s | 1-core={bps:.0f} B/s ({us_per_byte:.1f} us/B)"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    out_j = Path(sys.argv[-1])
    dirs = [Path(a) for a in sys.argv[1:-1]]
    run_lgbm(dirs[0], dirs, out_j)
