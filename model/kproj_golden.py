"""BitNet b1.58 2B4T k_proj (2560 -> 640) on the tile in stream mode (spec 6.2): golden outputs and .hex vectors.

Usage: python model/kproj_golden.py [--seed 0] [--tokens 1] [--out model/vectors/kproj]

Weights are synthetic ternary with a fixed seed. Host side:
  s_x = 127 / max(max|x|, 1e-5)   (float32, per token)
  x_q = clip(rint(x * s_x), -128, 127)   (rint = round-half-even)
  acc = W_q . x_q                        (tile, INT32, bit-exact)
  y   = acc / s_x * gamma                (float32, gamma = weight_scale)
"""

import argparse
from pathlib import Path

import numpy as np

import tile_ref as tr

HERE = Path(__file__).resolve().parent
K_IN, N_OUT = 2560, 640                       # hidden size -> 5 KV heads x 128


def quant_act(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    x = np.asarray(x, dtype=np.float32)
    s_x = np.float32(127.0) / np.maximum(np.max(np.abs(x)), np.float32(1e-5))
    return np.clip(np.rint(x * s_x), -128, 127).astype(np.int64), s_x


def build(seed: int = 0, tokens: int = 1, k: int = K_IN, n: int = N_OUT) -> dict:
    rng = np.random.default_rng(seed)
    w_q = rng.choice(np.array([-1, 0, 1]), size=(n, k), p=[0.3, 0.4, 0.3])
    gamma = np.float32(rng.uniform(0.5, 3.0))
    words = tr.pack_words(w_q)
    runs = []
    for _ in range(tokens):
        x = rng.standard_normal(k).astype(np.float32)
        x[rng.choice(k, 8, replace=False)] *= 20                      # activation outliers, as in LLMs
        x_q, s_x = quant_act(x)
        cfg = {"SRC": 1, "out": 1, "relu": 0, "K": k, "N": n, "T": 1, "X_STRIDE": 0,
               "W_BASE": 0, "X_BASE": 0, "Y_BASE": 0, "P_BASE": 0}
        acc = tr.run_tile(words, x_q, cfg)[0]
        if not (acc == w_q @ x_q).all():
            raise AssertionError("tile loop differs from W_q @ x_q")
        y = (acc.astype(np.float32) / s_x * gamma).astype(np.float32)
        y_fp = (w_q.astype(np.float32) @ x) * gamma                    # unquantised activation, for reference
        runs.append({"cfg": cfg, "x": x_q, "acc": acc, "y": y, "s_x": float(s_x),
                     "rel_err": float(np.linalg.norm(y - y_fp) / np.linalg.norm(y_fp))})
    return {"words": words, "gamma": float(gamma), "runs": runs}


def export(res: dict, out: Path) -> None:
    tr.write_hex(out / "w.hex", res["words"], tr.WW)                   # stream order = SRAM order
    for i, run in enumerate(res["runs"]):
        d = out / f"tok{i}"
        tr.write_hex(d / "x.hex", run["x"], 8)
        tr.write_hex(d / "y.hex", run["acc"], 32)                      # INT32 tile output
        tr.write_hex(d / "y_f32.hex", run["y"].view(np.uint32), 32)    # host float32 result, IEEE 754 bits
        tr.write_cfg(d / "cfg.json", {**run["cfg"], "s_x": run["s_x"], "gamma": res["gamma"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--out", type=Path, default=HERE / "vectors" / "kproj")
    args = ap.parse_args()
    res = build(args.seed, args.tokens)
    export(res, args.out)
    for i, run in enumerate(res["runs"]):
        print(f"tok{i}: s_x {run['s_x']:.4f}, acc range [{run['acc'].min()}, {run['acc'].max()}], "
              f"rel err vs float activation {run['rel_err']:.4f}")
    print(f"{len(res['words'])} weight words, gamma {res['gamma']:.4f}, written to {args.out}")


if __name__ == "__main__":
    main()
