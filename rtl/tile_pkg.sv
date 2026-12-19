// Tile GEMV ternary: shared parameters. Defaults follow docs/spec_v1.md section 3.
// Not every module uses every parameter, so UNUSEDPARAM is off for the package.
/* verilator lint_off UNUSEDPARAM */
package tile_pkg;

  parameter int N_LANE      = 16;     // output rows computed in parallel
  parameter int K_PAR       = 4;      // input elements per lane per cycle
  parameter int W_BITS      = 2;      // ternary weight code width
  parameter int X_W         = 8;      // INT8 activation
  parameter int ACC_W       = 24;     // signed accumulator, |acc| <= 65532 * 128 < 2^23
  parameter int M_W         = 16;     // requant multiplier (unsigned)
  parameter int SH_W        = 5;      // requant shift, 0..31
  parameter int N_RQ        = 1;      // parallel requant units, N_LANE / N_RQ cycles per row group
  parameter int WSRAM_BYTES = 32768;
  parameter int XBUF_BYTES  = 4096;
  parameter int YBUF_BYTES  = 8192;
  parameter int PARAM_DEPTH = 256;

  // Weight SRAM word: N_LANE * K_PAR codes, bit[(lane*K_PAR + j)*2 +: 2]
  localparam int WW          = N_LANE * K_PAR * W_BITS;
  localparam int WSRAM_DEPTH = WSRAM_BYTES * 8 / WW;

  // Ternary codes: bit0 = nonzero, bit1 = sign; 2'b10 is reserved and decodes to 0
  localparam logic [W_BITS-1:0] W_ZERO = 2'b00;
  localparam logic [W_BITS-1:0] W_POS  = 2'b01;
  localparam logic [W_BITS-1:0] W_NEG  = 2'b11;

endpackage
/* verilator lint_on UNUSEDPARAM */
