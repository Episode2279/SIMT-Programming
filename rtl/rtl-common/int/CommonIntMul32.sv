/* verilator lint_off DECLFILENAME */
// One exact unsigned 32x32 multiplier per physical lane. The optional output
// format exposes the last two carry-save rows so an existing client pipeline
// boundary can precede the final carry-propagate addition. It is not another
// multiplier, request slot or architectural register bank.
module Common_intMul32 #(
    parameter bit CARRY_SAVE_OUTPUT = 1'b0
) (
    input logic [31:0] i_a, i_b,
    output logic [(CARRY_SAVE_OUTPUT ? 128 : 64)-1:0] o_product
);
    function automatic integer row_count(input integer level);
        integer n;
        n = 32;
        for (integer s = 0; s < level; s = s + 1)
            n = (n / 3) * 2 + (n % 3);
        return n;
    endfunction

    // 32 -> 22 -> 15 -> 10 -> 7 -> 5 -> 4 -> 3 -> 2 rows.
    // At every level, sum(rows_next) == sum(rows_current) modulo 2^64.
    // Separate generate-local arrays express the acyclic stage dependency
    // directly, rather than an array-level apparent combinational feedback.
    wire [63:0] partial_rows [0:31];
    for (genvar bit_index = 0; bit_index < 32; bit_index++) begin : gen_partial
        assign partial_rows[bit_index] =
            {32'b0, (i_b & {32{i_a[bit_index]}})} << bit_index;
    end
    for (genvar level = 0; level < 8; level++) begin : gen_level
        localparam integer N = row_count(level);
        localparam integer GROUPS = N / 3;
        localparam integer NEXT_N = row_count(level + 1);
        wire [63:0] in_rows [0:N-1];
        wire [63:0] out_rows [0:NEXT_N-1];
        for (genvar row_index = 0; row_index < N; row_index++) begin : gen_input
            if (level == 0) begin : gen_first
                assign in_rows[row_index] = partial_rows[row_index];
            end else begin : gen_later
                assign in_rows[row_index] = gen_level[level-1].out_rows[row_index];
            end
        end
        for (genvar group_index = 0; group_index < GROUPS; group_index++) begin : gen_csa
            wire [63:0] a = in_rows[3*group_index];
            wire [63:0] b = in_rows[3*group_index+1];
            wire [63:0] c = in_rows[3*group_index+2];
            assign out_rows[2*group_index] = a ^ b ^ c;
            assign out_rows[2*group_index+1] =
                ((a & b) | (a & c) | (b & c)) << 1;
        end
        for (genvar rest = 0; rest < N % 3; rest++) begin : gen_rest
            assign out_rows[2*GROUPS+rest] = in_rows[3*GROUPS+rest];
        end
    end
    if (CARRY_SAVE_OUTPUT) begin : gen_rows
        assign o_product = {gen_level[7].out_rows[1], gen_level[7].out_rows[0]};
    end else begin : gen_product
        assign o_product = gen_level[7].out_rows[0] + gen_level[7].out_rows[1];
    end
endmodule
/* verilator lint_on DECLFILENAME */
