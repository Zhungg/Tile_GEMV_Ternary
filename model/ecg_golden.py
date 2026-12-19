"""ECG CNN Lite conv0-conv3 on the tile (spec 6.1): golden outputs and .hex test vectors.

Usage: python model/ecg_golden.py [--out model/vectors/ecg]

Input: model/data/ecg_ternary.npz, model/data/ecg_beats4.npz (from ecg_ternarize.py).
Output per layer: <layer>/w.hex, <layer>/p.hex; per beat: <layer>/<beat>/{x.hex, y.hex, cfg.json}.
Each layer input is the previous tile output after host MaxPool(2), so the chain is bit-exact end to end.
"""

import argparse
from pathlib import Path

import numpy as np

import tile_ref as tr
from ecg_ternarize import N_CONV, CLASSES, conv_direct, maxpool2

HERE = Path(__file__).resolve().parent


def build(data_dir: Path = HERE / "data") -> dict:
    """Run all beats through conv0-conv3 on the tile; check each layer against a direct conv."""
    prm = np.load(data_dir / "ecg_ternary.npz")
    beats = np.load(data_dir / "ecg_beats4.npz")
    names = [f"{CLASSES[c]}_beat{b}" for c, b in zip(beats["label"], beats["beat_id"])]
    res = {"layers": [], "names": names}
    xs = [z[None, :].astype(np.int64) for z in beats["z_q"]]          # (Cin, L) per beat
    for i in range(N_CONV):
        t = prm[f"conv{i}.t"].astype(np.int64)
        co, cin, ks = t.shape
        bias, m, sh = prm[f"conv{i}.bias"], prm[f"conv{i}.M"], prm[f"conv{i}.SH"]
        words = tr.pack_words(tr.conv_matrix(t))
        params = tr.pack_params(bias, m, sh)
        layer = {"name": f"conv{i}", "words": words, "params": params, "runs": []}
        nxt = []
        for x in xs:
            buf, k_pad = tr.conv_x_buffer(x, ks)
            cfg = {"SRC": 0, "out": 0, "relu": 1, "K": k_pad, "N": co, "T": x.shape[1], "X_STRIDE": cin,
                   "W_BASE": 0, "X_BASE": 0, "Y_BASE": 0, "P_BASE": 0}
            y = tr.run_tile(words, buf, cfg, params)                    # (T, Cout)
            ref = conv_direct(x[None], t, lambda a: tr.requant(a, bias[None, :, None], m[None, :, None],
                                                                sh[None, :, None], True))[0]
            if not (y.T == ref).all():
                raise AssertionError(f"conv{i}: tile loop differs from direct conv")
            layer["runs"].append({"cfg": cfg, "x": buf, "y": y})
            out = y.T[None]
            nxt.append((maxpool2(out) if prm[f"conv{i}.pool"] else out)[0])
        res["layers"].append(layer)
        xs = nxt
    return res


def export(res: dict, out: Path) -> None:
    for layer in res["layers"]:
        d = out / layer["name"]
        tr.write_hex(d / "w.hex", layer["words"], tr.WW)
        tr.write_hex(d / "p.hex", layer["params"], 64)
        for name, run in zip(res["names"], layer["runs"]):
            tr.write_hex(d / name / "x.hex", run["x"], 8)
            tr.write_hex(d / name / "y.hex", run["y"].reshape(-1), 8)    # Y[t][co], time-major
            tr.write_cfg(d / name / "cfg.json", run["cfg"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "vectors" / "ecg")
    args = ap.parse_args()
    res = build()
    export(res, args.out)
    for layer in res["layers"]:
        r = layer["runs"][0]["cfg"]
        print(f"{layer['name']}: {len(layer['words'])} words, K_pad {r['K']}, N {r['N']}, T {r['T']}")
    print(f"vectors for {', '.join(res['names'])} written to {args.out}")


if __name__ == "__main__":
    main()
