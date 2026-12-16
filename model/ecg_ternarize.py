"""Ternarise Serminal CNN Lite conv0-conv3 (spec 6.1) and save the tile parameters plus 4 test beats.

Usage: python model/ecg_ternarize.py --serminal PATH/TO/Serminal---Biodimedical-Electronics

Reads FPGA/ECG_TILE/params/model.npz and golden/{beats,layers}.npz from Serminal. Writes
model/data/ecg_ternary.npz and model/data/ecg_beats4.npz. Also checks that the INT8 conv convention
reproduces Serminal's golden layers and reports the accuracy of the ternary network on all beats.
"""

import argparse
from pathlib import Path

import numpy as np

import tile_ref as tr

HERE = Path(__file__).resolve().parent
N_CONV = 4
BEATS = {"N": 0, "S": 121, "V": 224, "F": 413}       # same beats as Serminal golden/tile_trace
CLASSES = "NSVF"


def rshift_round(acc, s):
    """Serminal convention: (acc + 2^(s-1)) >> s, acc for s == 0, acc << -s for s < 0."""
    s = int(s)
    if s > 0:
        return (acc + (1 << (s - 1))) >> s
    return acc if s == 0 else acc << -s


def ternarize(w_q, b_q, k, a_in, a_out):
    """Per output channel absmean (spec 6.1)."""
    co = w_q.shape[0]
    gamma = np.abs(w_q).reshape(co, -1).mean(axis=1)
    t = np.clip(np.rint(w_q / gamma[:, None, None]), -1, 1).astype(np.int8)
    s = k + a_in - a_out
    bias = np.floor(b_q / gamma + 0.5).astype(np.int64)
    m, sh = zip(*(tr.fit_scale(g * 2.0 ** -int(sc)) for g, sc in zip(gamma, s)))
    return t, bias, np.array(m, dtype=np.int64), np.array(sh, dtype=np.int64), gamma


def conv_direct(x, w, post):
    """'same' 1D conv over a batch (B, Cin, L) with int64 accumulation; post(acc) applies bias + requant."""
    co, ci, ks = w.shape
    p = ks // 2
    length = x.shape[2]
    xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
    acc = np.zeros((x.shape[0], co, length), dtype=np.int64)
    for kk in range(ks):
        acc += np.einsum("oc,bct->bot", w[:, :, kk].astype(np.int64), xp[:, :, kk:kk + length])
    return post(acc)


def maxpool2(x):
    n = x.shape[2] // 2 * 2
    return np.maximum(x[:, :, 0:n:2], x[:, :, 1:n:2])


def head(m, x, rr_q):
    """Serminal FC1/FC2 integer head on the conv3 output (host side)."""
    gap = x.sum(axis=2)
    h = np.zeros((len(x), m["fc1.wg_q"].shape[0]), dtype=np.int64)
    for o in range(h.shape[1]):
        acc = (rshift_round(gap @ m["fc1.wg_q"][o], m["fc1.Eg"][o] - m["fc1.E"][o])
               + rshift_round(rr_q @ m["fc1.wr_q"][o], m["fc1.Er"][o] - m["fc1.E"][o]) + m["fc1.b_q"][o])
        h[:, o] = np.clip(rshift_round(acc, m["fc1.E"][o] - m["fc1.a_out"]), 0, 127)
    return h @ m["fc2.w_q"].T + m["fc2.b_q"]


def macro_f1(y, p, n_cls=4):
    f1 = []
    for c in range(n_cls):
        tp = np.sum((p == c) & (y == c))
        den = np.sum(p == c) + np.sum(y == c)
        f1.append(2 * tp / den if den else 0.0)
    return float(np.mean(f1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serminal", type=Path, required=True, help="Serminal repo root")
    ap.add_argument("--out", type=Path, default=HERE / "data")
    args = ap.parse_args()

    tile = args.serminal / "FPGA" / "ECG_TILE"
    m = dict(np.load(tile / "params" / "model.npz"))
    beats = np.load(tile / "golden" / "beats.npz")
    layers = np.load(tile / "golden" / "layers.npz")

    # 1. INT8 convention check against Serminal golden layers
    x = layers["z_q"][:, None, :]
    for i in range(N_CONV):
        s = m[f"conv{i}.k"] + m[f"conv{i}.a_in"] - m[f"conv{i}.a_out"]
        b = m[f"conv{i}.b_q"]
        y = conv_direct(x, m[f"conv{i}.w_q"],
                        lambda acc: np.clip(np.stack([rshift_round(acc[:, c] + b[c], s[c]) for c in range(len(b))], 1), 0, 127))
        if not (y == layers[f"conv{i}"]).all():
            raise SystemExit(f"conv{i}: INT8 convention does not match Serminal golden")
        x = maxpool2(y) if m[f"conv{i}.pool"] else y
    print("INT8 conv0-conv3 match Serminal golden/layers.npz")

    # 2. ternarise
    out = {}
    for i in range(N_CONV):
        t, bias, mm, sh, gamma = ternarize(m[f"conv{i}.w_q"], m[f"conv{i}.b_q"], m[f"conv{i}.k"],
                                           int(m[f"conv{i}.a_in"]), int(m[f"conv{i}.a_out"]))
        out.update({f"conv{i}.t": t, f"conv{i}.bias": bias, f"conv{i}.M": mm, f"conv{i}.SH": sh,
                    f"conv{i}.gamma": gamma, f"conv{i}.pool": m[f"conv{i}.pool"]})
        nz = float(np.mean(t != 0))
        print(f"conv{i}: {t.shape}, nonzero {nz:.2f}, SH {sh.min()}-{sh.max()}, M {mm.min()}-{mm.max()}")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "ecg_ternary.npz", **out)

    # 3. pick 4 beats
    idx = np.array(list(BEATS.values()))
    lab = beats["label"][idx]
    if [CLASSES[c] for c in lab] != list(BEATS):
        raise SystemExit(f"unexpected labels {lab} for beats {idx}")
    np.savez_compressed(args.out / "ecg_beats4.npz", z_q=beats["z_q"][idx].astype(np.int8),
                        rr_q=beats["rr_q"][idx], label=lab, beat_id=idx)

    # 4. accuracy of the ternary network on all beats (Serminal head on host)
    ok = beats["label"] >= 0
    preds = {}
    for name in ("int8", "ternary"):
        x = beats["z_q"][:, None, :]
        for i in range(N_CONV):
            if name == "int8":
                s = m[f"conv{i}.k"] + m[f"conv{i}.a_in"] - m[f"conv{i}.a_out"]
                b = m[f"conv{i}.b_q"]
                post = lambda acc: np.clip(np.stack([rshift_round(acc[:, c] + b[c], s[c]) for c in range(len(b))], 1), 0, 127)
                w = m[f"conv{i}.w_q"]
            else:
                p = {f: out[f"conv{i}.{f}"] for f in ("bias", "M", "SH")}
                post = lambda acc: tr.requant(acc, p["bias"][None, :, None], p["M"][None, :, None], p["SH"][None, :, None], True)
                w = out[f"conv{i}.t"]
            y = conv_direct(x, w, post)
            x = maxpool2(y) if m[f"conv{i}.pool"] else y
        preds[name] = head(m, x, beats["rr_q"]).argmax(axis=1)
        acc = float(np.mean(preds[name][ok] == beats["label"][ok]))
        print(f"{name}: accuracy {acc:.3f}, macro-F1 {macro_f1(beats['label'][ok], preds[name][ok]):.3f} on {ok.sum()} beats")
    if not (preds["int8"] == beats["pred"]).all():
        raise SystemExit("INT8 head does not match Serminal golden predictions")


if __name__ == "__main__":
    main()
