# model

Golden model NumPy bit-exact theo `docs/spec_v1.md` mục 4-6, và bộ sinh test vector `.hex`.

| File | Vai trò |
|---|---|
| `tile_ref.py` | mã ternary, đóng gói từ 128 bit, requant, vòng lặp chuẩn của tile, đọc/ghi `.hex` |
| `ecg_ternarize.py` | đọc Serminal, ternary hóa CNN Lite conv0-conv3, ghi `data/*.npz` |
| `ecg_golden.py` | chạy 4 beat qua conv0-conv3 trên tile, ghi `vectors/ecg/` |
| `kproj_golden.py` | BitNet `k_proj` 2560→640 trọng số tổng hợp (seed), ghi `vectors/kproj/` |
| `selftest.py` | kiểm tra đóng gói, requant, GEMV và tính tái lập của vector ECG |

## Chạy

```sh
pip install -r model/requirements.txt
python model/ecg_ternarize.py --serminal PATH/TO/Serminal---Biodimedical-Electronics   # chỉ khi đổi trọng số
python model/ecg_golden.py
python model/kproj_golden.py --seed 0 --tokens 1
python model/selftest.py
```

`vectors/ecg/` được commit. `vectors/kproj/` không commit (khoảng 1 MB, sinh lại bằng seed).

## Định dạng vector

`vectors/ecg/<conv>/w.hex`, `p.hex` dùng chung cho mọi beat. `vectors/ecg/<conv>/<beat>/` gồm `x.hex` (X buffer đã đệm), `y.hex` (`Y[t][co]`, INT8) và `cfg.json` (giá trị CSR). `vectors/kproj/tok<i>/y.hex` là INT32; `y_f32.hex` là kết quả float32 của host.

## Dữ liệu

`data/ecg_ternary.npz` được suy ra từ trọng số CNN Lite của Serminal (repo của tác giả). `data/ecg_beats4.npz` chứa 4 beat (N, S, V, F) từ MIT-BIH Arrhythmia Database (PhysioNet, giấy phép ODC-By 1.0): Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50 (2001).
