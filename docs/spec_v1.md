# Đặc tả Tile GEMV Ternary v1

Phiên bản: v1 (2026-12-17). Trạng thái: bản nháp, chờ duyệt.

## 1. Phạm vi

Tile tính `y = requant(W · x + b)` với `W` ternary {-1, 0, +1}, `x` INT8, `b` INT32.

- Workload A, ECG 1D-CNN: CNN Lite của Serminal, 4 lớp conv0-conv3. Trọng số ternary nằm trong Weight SRAM on-chip 32 KB. Tile tính conv như chuỗi GEMV trên cửa sổ trượt. MaxPool, GAP và head FC chạy trên host.
- Workload B, BitNet b1.58 2B4T `k_proj` (2560 → 640): trọng số stream từ ngoài qua SPI, ra INT32 thô. Host nhân `γ / s_x`.

Ngoài phạm vi: attention, softmax, RMSNorm, KV cache, toàn bộ LLM.

## 2. Mục tiêu triển khai

| Mục | Giá trị |
|---|---|
| ASIC | 200 MHz, công nghệ 28 nm (N28) |
| FPGA | 50 MHz |
| Giao tiếp chính | SPI (ASIC và FPGA) |
| Giao tiếp phụ | UART (chỉ FPGA, debug và nạp dữ liệu) |
| Reset | đồng bộ, active-low `rst_n`, một miền clock `clk` |

## 3. Tham số

Mọi tham số là `parameter` trong `rtl/tile_pkg.sv`. Giá trị mặc định:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `N_LANE` | 16 | số hàng output tính song song |
| `K_PAR` | 4 | số phần tử input mỗi lane xử lý mỗi chu kỳ |
| `W_BITS` | 2 | bit mỗi trọng số ternary |
| `X_W` | 8 | độ rộng activation INT8 |
| `ACC_W` | 24 | độ rộng accumulator có dấu |
| `M_W` | 16 | độ rộng hệ số requant `M` (không dấu) |
| `SH_W` | 5 | độ rộng `shift` (0-31) |
| `N_RQ` | 1 | số đơn vị requant chạy song song |
| `WSRAM_BYTES` | 32768 | Weight SRAM |
| `XBUF_BYTES` | 4096 | buffer activation vào |
| `YBUF_BYTES` | 8192 | buffer output |
| `PARAM_DEPTH` | 256 | số entry tham số theo kênh |

Đại lượng suy ra:

- Từ Weight SRAM: `WW = N_LANE * K_PAR * W_BITS` = 128 bit. Độ sâu `WSRAM_BYTES * 8 / WW` = 2048 từ (địa chỉ 11 bit).
- Thông lượng đỉnh: `N_LANE * K_PAR` = 64 MAC ternary mỗi chu kỳ. Tương đương 12.8 GMAC/s ở 200 MHz, 3.2 GMAC/s ở 50 MHz.
- Tổng SRAM on-chip: 32 + 4 + 8 + 2 KB = 46 KB.

## 4. Mã hóa trọng số ternary

| `w[1:0]` | Giá trị |
|---|---|
| `2'b00` | 0 |
| `2'b01` | +1 |
| `2'b11` | -1 |
| `2'b10` | dự trữ, giải mã thành 0 |

Giải mã: `bit0` = khác 0, `bit1` = dấu. `2'b11` là -1 theo bù 2.

### 4.1 Bố cục từ Weight SRAM (128 bit)

Từ chứa trọng số của một nhóm hàng `rg` (16 hàng) và một khối cột `kb` (4 cột):

```
bit[(lane*K_PAR + j)*2 +: 2] = W[rg*N_LANE + lane][kb*K_PAR + j]
lane = 0..N_LANE-1, j = 0..K_PAR-1
```

Byte thứ `lane` của từ chứa 4 trọng số của lane đó. Từ được nạp và stream theo little-endian: byte 0 là `bit[7:0]`.

Thứ tự từ cho một ma trận `N × K_pad`: `addr = W_BASE + rg*(K_pad/K_PAR) + kb`, với `rg` ở vòng ngoài và `kb` ở vòng trong.

Đệm (padding):

- `K_pad = ceil(K / K_PAR) * K_PAR`. Cột đệm có trọng số `2'b00`.
- `N` phải là bội của `N_LANE`. Hàng đệm có trọng số 0. Host bỏ output của hàng đệm.

## 5. Datapath

### 5.1 Vòng lặp chuẩn

Kết quả RTL phải bằng đúng kết quả của vòng lặp sau. Golden model `model/tile_ref.py` cài đặt nguyên vòng lặp này.

```
for t in 0..T-1:                              # vị trí output (T = 1 cho GEMV)
  for rg in 0..N/N_LANE-1:
    acc[0..N_LANE-1] = 0
    for kb in 0..K_pad/K_PAR-1:
      wd = W[W_BASE + rg*(K_pad/K_PAR) + kb]  # SRAM, hoặc từ kế tiếp của FIFO stream
      for lane, j:
        acc[lane] += dec(wd, lane, j) * X[X_BASE + t*X_STRIDE + kb*K_PAR + j]
    for lane:
      Y[t][rg*N_LANE + lane] = out(acc[lane], P[P_BASE + rg*N_LANE + lane])
```

- Mỗi lane mỗi chu kỳ cộng 4 số hạng thuộc {x, -x, 0}. Không có bộ nhân.
- `|acc| ≤ K_pad * 128`. Với `K_pad ≤ 65532`, `|acc| < 2^23`, nên `ACC_W = 24` không tràn. `DIM_K` tối đa 65532.

### 5.2 Conv 1D như GEMV

Activation trong X buffer theo thứ tự thời gian trước: `X[t][ci]`. Host đệm sẵn `p = Ksize/2` hàng 0 ở hai đầu (padding 'same').

Trọng số conv `w[co][ci][k]` trải phẳng theo chỉ số `j = k*Cin + ci` (thứ tự kci). Cửa sổ của output `t` là đoạn liên tiếp `X[t*Cin .. t*Cin + K_pad - 1]`. Vì vậy conv chỉ cần `X_STRIDE = Cin` và `K = Ksize*Cin`.

Ràng buộc X buffer: `(T-1)*X_STRIDE + K_pad ≤ XBUF_BYTES`. Byte đọc thừa do `K_pad > K` nhân với trọng số 0 nhưng phải nằm trong buffer. Host ghi 0 vào các byte này.

Output `Y[t][co]` cũng theo thứ tự thời gian trước. Host đọc Y, làm MaxPool(2), ghi lại làm input lớp sau.

### 5.3 Output và requant

Entry tham số `P` (64 bit) theo từng kênh output:

| Bit | Trường |
|---|---|
| `[31:0]` | `bias`, INT32 có dấu |
| `[47:32]` | `M`, không dấu 16 bit |
| `[52:48]` | `SH`, 0-31 |
| `[63:53]` | dự trữ, ghi 0 |

`MODE.OUT = 0` (INT8 requant):

```
z = acc + bias                           # có dấu, 33 bit
p = z * M                                # có dấu, 49 bit
r = (p + (1 << (SH-1))) >>> SH  nếu SH > 0;  r = p nếu SH = 0
y = clamp(r, lo, 127),  lo = 0 nếu MODE.RELU = 1, ngược lại lo = -128
```

`>>>` là dịch phải số học (floor). Phép làm tròn là round-half-up: điểm giữa làm tròn về +∞. Ràng buộc: `N ≤ PARAM_DEPTH`.

Thông lượng requant: tile có `N_RQ` đơn vị requant pipelined, mỗi đơn vị nhận 1 lane mỗi chu kỳ. Accumulator có double-buffer. Khi row-group `rg` tích lũy xong, `acc` chuyển sang buffer phụ và được requant trong `N_LANE/N_RQ` chu kỳ, cùng lúc row-group `rg+1` tích lũy vào buffer chính. Nếu `rg+1` xong trước khi buffer phụ được requant hết, datapath stall. Do đó mỗi row-group tốn `max(K_pad/K_PAR, N_LANE/N_RQ)` chu kỳ, cộng thêm phần drain của row-group cuối. Với `N_RQ = 1`, stall chỉ xảy ra khi `K_pad < 64`. Chế độ INT32 thô dùng cùng đường ghi Y nên có cùng giới hạn này.

`MODE.OUT = 1` (INT32 thô): `Y = acc`, mở rộng dấu từ `ACC_W` lên 32 bit. Không cộng bias, không đọc P. Mỗi output chiếm 4 byte little-endian.

## 6. Ánh xạ workload

### 6.1 ECG CNN Lite (Serminal)

Nguồn: `FPGA/ECG_TILE/params/model.npz` của Serminal. Input là beat 360 mẫu, MIT-BIH 360 Hz, `z_q` INT8.

Serminal lượng tử theo lũy thừa 2: trọng số `w_q * 2^-k_c`, activation `a * 2^-a`. Ternary hóa từng kênh output theo absmean của BitNet:

```
γ_c   = mean(|w_q[c,:,:]|)
t     = clip(rint(w_q / γ_c), -1, 1)                  # rint = round-half-even
s_c   = k_c + a_in - a_out
bias' = floor(b_q / γ_c + 0.5)
SH    = số lớn nhất ≤ 31 sao cho floor(γ_c * 2^(SH - s_c) + 0.5) ≤ 65535
M     = floor(γ_c * 2^(SH - s_c) + 0.5)
```

`MODE`: `OUT = 0`, `RELU = 1`.

| Lớp | Cin→Cout | Ksize | T | K | K_pad | Số từ W | Chu kỳ |
|---|---|---|---|---|---|---|---|
| conv0 | 1→16 | 7 | 360 | 7 | 8 | 2 | 5 760 |
| conv1 | 16→32 | 5 | 180 | 80 | 80 | 40 | 7 200 |
| conv2 | 32→64 | 3 | 90 | 96 | 96 | 96 | 8 640 |
| conv3 | 64→64 | 3 | 45 | 192 | 192 | 192 | 8 640 |
| Tổng | | | | | | 330 (5 280 B) | 30 240 |

Chu kỳ = `T * (N/N_LANE) * max(K_pad/K_PAR, N_LANE/N_RQ)` (mục 5.3), chưa tính I/O, drain và overhead điều khiển. Với `N_RQ = 1`, conv0 bị giới hạn bởi requant (16 thay vì 2 chu kỳ mỗi row-group). Các lớp còn lại bị giới hạn bởi MAC. Ước lượng: 151 µs ở 200 MHz, 605 µs ở 50 MHz. MaxPool(2) sau conv0-conv2 chạy trên host.

### 6.2 BitNet b1.58 2B4T `k_proj`

`K = 2560`, `N = 640` (5 KV head × 128). `MODE`: `SRC = 1` (stream), `OUT = 1` (INT32), `T = 1`.

Lượng tử activation trên host, theo từng token:

```
s_x = 127 / max(max|x|, 1e-5)                       # float32
x_q = clip(rint(x * s_x), -128, 127)                # rint = round-half-even
acc = W_q · x_q                                     # tile, INT32, bit-exact
y   = acc / s_x * γ                                 # host, float32; γ = weight_scale
```

- Khối lượng: 640 × 640 = 25 600 chu kỳ (`K_pad/K_PAR = 640 ≥ 16`, requant không gây stall), tức 128 µs ở 200 MHz.
- Trọng số: 409 600 B mỗi token. SPI 1 bit ở 50 MHz cần khoảng 65.5 ms, nên workload này bị giới hạn bởi I/O.

## 7. Bản đồ địa chỉ

Không gian địa chỉ 32 bit, dùng chung cho SPI và UART.

| Base | Vùng | Kích thước | Truy cập |
|---|---|---|---|
| `0x0000_0000` | CSR | 64 B | R/W |
| `0x1000_0000` | Weight SRAM | 32 KB | R/W khi `BUSY = 0` |
| `0x2000_0000` | X buffer | 4 KB | R/W khi `BUSY = 0` |
| `0x3000_0000` | Y buffer | 8 KB | R/W khi `BUSY = 0` |
| `0x4000_0000` | Param (`PARAM_DEPTH` × 8 B) | 2 KB | R/W khi `BUSY = 0` |
| `0x5000_0000` | Cổng FIFO stream trọng số | 1 cổng | chỉ ghi |

Truy cập SRAM khi `BUSY = 1`: ghi bị bỏ, đọc trả 0, đặt `STATUS.ERR` với mã `0x2`.

## 8. CSR

Thanh ghi 32 bit, offset tính từ `0x0000_0000`.

| Offset | Tên | Bit | Truy cập | Mô tả |
|---|---|---|---|---|
| `0x00` | `ID` | `[31:0]` | RO | `0x5447_5431` ("TGT1") |
| `0x04` | `CTRL` | `[0]` START | W1S, tự xóa | bắt đầu chạy |
| | | `[1]` SOFT_RST | W1S, tự xóa | reset FSM, FIFO và STATUS; SRAM giữ nguyên |
| | | `[2]` IRQ_EN | RW | bật chân `irq` khi `DONE` |
| `0x08` | `STATUS` | `[0]` BUSY | RO | |
| | | `[1]` DONE | W1C | |
| | | `[2]` ERR | W1C | |
| | | `[7:4]` ERR_CODE | RO | 1 = tham số sai, 2 = truy cập khi BUSY, 3 = FIFO cạn quá thời hạn |
| `0x0C` | `MODE` | `[0]` SRC | RW | 0 = Weight SRAM, 1 = stream |
| | | `[1]` OUT | RW | 0 = INT8 requant, 1 = INT32 thô |
| | | `[2]` RELU | RW | kẹp dưới về 0 khi OUT = 0 |
| `0x10` | `DIM_K` | `[15:0]` | RW | `K_pad`, bội của `K_PAR` |
| `0x14` | `DIM_N` | `[15:0]` | RW | `N`, bội của `N_LANE` |
| `0x18` | `DIM_T` | `[15:0]` | RW | số vị trí output. Bắt buộc bằng 1 khi SRC = 1 |
| `0x1C` | `X_STRIDE` | `[15:0]` | RW | byte giữa hai vị trí output (= Cin cho conv) |
| `0x20` | `W_BASE` | `[10:0]` | RW | địa chỉ từ trong Weight SRAM |
| `0x24` | `X_BASE` | `[11:0]` | RW | địa chỉ byte trong X buffer |
| `0x28` | `Y_BASE` | `[12:0]` | RW | địa chỉ byte trong Y buffer |
| `0x2C` | `P_BASE` | `[7:0]` | RW | chỉ số entry param |
| `0x30` | `CYCLES` | `[31:0]` | RO | số chu kỳ của lần chạy gần nhất |
| `0x34` | `WFIFO_LVL` | `[7:0]` | RO | số từ đang có trong FIFO stream |

START kiểm tra tham số. Nếu sai (`DIM_K` không là bội của `K_PAR`, vượt buffer, `N > PARAM_DEPTH` khi OUT = 0, `T ≠ 1` khi SRC = 1), tile không chạy và đặt `DONE = 1`, `ERR = 1`, `ERR_CODE = 1`.

## 9. SPI (giao tiếp chính)

- Slave, mode 0 (CPOL = 0, CPHA = 0), MSB trước, `cs_n` active-low.
- `sclk ≤ f_clk / 4`: tối đa 50 MHz ở ASIC, 12.5 MHz ở FPGA. `sclk` được đồng bộ vào miền `clk`.
- Khung lệnh:

| Lệnh | Mã | Khung |
|---|---|---|
| WRITE | `0x02` | `cmd`, `addr[31:0]` (big-endian), dữ liệu N byte |
| READ | `0x03` | `cmd`, `addr[31:0]`, 1 byte dummy, dữ liệu N byte |
| STATUS | `0x05` | `cmd`, đọc 1 byte = `STATUS[7:0]` |

- Địa chỉ tự tăng mỗi byte. Riêng cổng FIFO `0x5000_0000` không tăng.
- Dữ liệu nhiều byte trong bộ nhớ và CSR là little-endian.
- Ghi vào FIFO stream: mỗi 16 byte tạo một từ 128 bit. Khi FIFO đầy, host chờ theo `WFIFO_LVL`.

## 10. UART (FPGA)

- 8N1, mặc định 1 000 000 baud (50 MHz / 50).
- Khung: `cmd`, `addr[31:0]` (big-endian), `len[15:0]` (big-endian, số byte), rồi dữ liệu với lệnh WRITE.
- Mã lệnh giống SPI. Tile trả 1 byte ACK `0xA5` sau WRITE. Với READ, tile trả `0xA5` rồi `len` byte dữ liệu. Lỗi khung trả `0xEE`.

## 11. Golden model và test vector

`model/` chứa golden model NumPy bit-exact theo mục 5. Test vector dạng `.hex`, mỗi dòng một phần tử, bù 2, đọc bằng `$readmemh`:

| File | Mỗi dòng |
|---|---|
| `w.hex` | 1 từ 128 bit (32 chữ số hex) |
| `x.hex` | 1 byte INT8 |
| `p.hex` | 1 entry param 64 bit |
| `y.hex` | 1 byte INT8 hoặc 1 từ INT32 (theo `MODE.OUT`) |
| `cfg.json` | giá trị CSR của lần chạy |

## 12. Vấn đề còn mở

1. Ternary PTQ từ trọng số INT8 của CNN Lite theo quy tắc mục 6.1 làm macro-F1 tụt từ 0.741 xuống 0.261, accuracy từ 0.786 xuống 0.555 (đo trên 1302 beat có nhãn trong `golden/beats.npz`, head FC chạy trên host). Cần huấn luyện QAT ternary bên Serminal. Golden model vẫn bit-exact với bất kỳ bộ trọng số ternary nào.
2. Kích thước X/Y buffer và `PARAM_DEPTH` là đề xuất trong v1. Cần chốt sau khi có ước lượng diện tích.
3. `k_proj` bị giới hạn bởi I/O khi dùng SPI 1 bit. Có thể cân nhắc Quad-SPI hoặc nén trọng số base-3 (1.6 bit).
4. Trọng số `k_proj` trong golden model là ngẫu nhiên có seed. Có thể nạp trọng số thật của BitNet 2B4T sau.
5. Clock gating và chế độ năng lượng thấp chưa được đặc tả.
