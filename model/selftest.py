"""Self-test of the golden model. Needs only NumPy and the committed model/data, model/vectors/ecg.

Usage: python model/selftest.py
"""

import tempfile
from pathlib import Path

import numpy as np

import ecg_golden
import kproj_golden
import tile_ref as tr

HERE = Path(__file__).resolve().parent


def test_codes():
    assert list(tr.encode([0, 1, -1])) == [0b00, 0b01, 0b11]
    assert list(tr.decode([0b00, 0b01, 0b11, 0b10])) == [0, 1, -1, 0]


def test_pack_roundtrip():
    rng = np.random.default_rng(1)
    w = rng.integers(-1, 2, size=(37, 23))
    wp = tr.pad_matrix(w)
    words = tr.pack_words(w)
    nkb = wp.shape[1] // tr.K_PAR
    assert len(words) == wp.shape[0] // tr.N_LANE * nkb
    for i, word in enumerate(words):
        rg, kb = divmod(i, nkb)
        blk = wp[rg * tr.N_LANE:(rg + 1) * tr.N_LANE, kb * tr.K_PAR:(kb + 1) * tr.K_PAR]
        assert (tr.decode(tr.unpack_word(word)) == blk).all()
    # byte `lane` of a word holds the 4 codes of that lane, little-endian
    w1 = np.zeros((16, 4), dtype=int)
    w1[3, 2] = -1
    assert tr.pack_words(w1) == [0b11 << ((3 * 4 + 2) * 2)]


def test_requant():
    assert tr.requant(5, 0, 1, 1, False) == 3                 # 2.5 -> 3, half up
    assert tr.requant(-5, 0, 1, 1, False) == -2               # -2.5 -> -2, half up
    assert tr.requant(-7, 0, 1, 2, False) == -2               # -1.75 -> -2
    assert tr.requant(100, 27, 2, 0, False) == 127            # SH = 0, saturate
    assert tr.requant(-1000, 0, 1, 0, False) == -128
    assert tr.requant(-1000, 0, 1, 0, True) == 0              # ReLU
    e = tr.pack_params([-3], [65535], [31])[0]
    assert tr.unpack_param(e) == (-3, 65535, 31)


def test_gemv_random():
    rng = np.random.default_rng(2)
    for n, k in [(16, 4), (48, 100), (64, 2560)]:
        w = rng.integers(-1, 2, size=(n, k))
        x = rng.integers(-128, 128, size=k)
        k_pad = tr.ceil_to(k, tr.K_PAR)
        cfg = {"SRC": 1, "out": 1, "relu": 0, "K": k_pad, "N": n, "T": 1, "X_STRIDE": 0,
               "W_BASE": 0, "X_BASE": 0, "Y_BASE": 0, "P_BASE": 0}
        y = tr.run_tile(tr.pack_words(w), np.pad(x, (0, k_pad - k)), cfg)[0]
        assert (y == w @ x).all()
    # all +1 x -128 and all -1 x -128: accumulator extremes
    for s in (1, -1):
        cfg = {"SRC": 1, "out": 1, "relu": 0, "K": 2560, "N": 16, "T": 1, "X_STRIDE": 0,
               "W_BASE": 0, "X_BASE": 0, "Y_BASE": 0, "P_BASE": 0}
        y = tr.run_tile(tr.pack_words(np.full((16, 2560), s)), np.full(2560, -128), cfg)[0]
        assert (y == -128 * 2560 * s).all()


def test_ecg_vectors_reproducible():
    with tempfile.TemporaryDirectory() as d:
        ecg_golden.export(ecg_golden.build(), Path(d))
        committed = HERE / "vectors" / "ecg"
        files = sorted(p.relative_to(d) for p in Path(d).rglob("*") if p.is_file())
        assert files == sorted(p.relative_to(committed) for p in committed.rglob("*") if p.is_file())
        for f in files:
            assert (Path(d) / f).read_bytes() == (committed / f).read_bytes(), f"{f} differs from committed"


def test_kproj_small():
    res = kproj_golden.build(seed=3, tokens=2, k=256, n=32)
    for run in res["runs"]:
        assert run["acc"].shape == (32,)
        assert run["rel_err"] < 0.2
    x_q, s_x = kproj_golden.quant_act(np.array([0.5, 1.5, 2.5, -2.5, 127.0], dtype=np.float32))
    assert s_x == 1 and list(x_q) == [0, 2, 2, -2, 127]      # round-half-even


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
