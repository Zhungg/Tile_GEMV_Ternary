# Tile_GEMV_Ternary

Accelerator tile GEMV ternary (trọng số {-1, 0, +1}) × INT8 cho thiết bị edge, theo hướng BitNet b1.58.
Khóa luận: RTL SystemVerilog đến layout. Phạm vi là một tile GEMV, không phải toàn bộ LLM.

Workload mục tiêu:

- ECG 1D-CNN (CNN Lite từ Serminal, conv0-conv3) với trọng số ternary nằm trong SRAM on-chip.
- BitNet b1.58 2B4T `k_proj` (2560 → 640) với trọng số stream từ ngoài.

Đặc tả: `docs/spec_v1.md`.
