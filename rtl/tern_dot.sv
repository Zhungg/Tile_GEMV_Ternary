// One lane, one cycle: sum of KP ternary x INT8 products. No multipliers.
module tern_dot
  import tile_pkg::*;
#(
  parameter  int KP = K_PAR,
  parameter  int XW = X_W,
  localparam int SW = XW + $clog2(KP) + 1   // |sum| <= KP * 2^(XW-1)
) (
  input  logic [KP*W_BITS-1:0] w,
  input  logic [KP*XW-1:0]     x,
  output logic signed [SW-1:0] sum
);

  logic signed [SW-1:0] xe [KP];

  always_comb begin
    sum = '0;
    for (int j = 0; j < KP; j++) begin
      xe[j] = SW'($signed(x[j*XW +: XW]));
      unique case (w[j*W_BITS +: W_BITS])
        W_POS:   sum = sum + xe[j];
        W_NEG:   sum = sum - xe[j];
        default: ;   // W_ZERO and reserved 2'b10
      endcase
    end
  end

endmodule
