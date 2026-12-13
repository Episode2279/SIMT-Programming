/* verilator lint_off DECLFILENAME */

// Architecture-neutral selector for one configurable global-memory line.
// All active lanes in the selected line are serviced together.  The caller
// keeps the remaining mask and invokes the selector again for another line.
module Common_lsuCoalescer #(
    parameter int unsigned LANES          = 4,
    parameter int unsigned LINE_BYTES     = 16,
    parameter int unsigned DATA_ADDR      = 16,
    parameter int unsigned DATA_MEM_DEPTH = 16384,
    parameter bit          EXTERNAL_MEM   = 1'b0,
    parameter bit          CHECK_ADDRESS_RANGE = !EXTERNAL_MEM
) (
    input  logic [LANES-1:0]     i_remaining,
    input  logic                 i_req_load,
    input  logic                 i_req_store,
    input  logic [1:0]           i_req_size,
    input  logic [LANES*32-1:0]  i_req_addr,
    output logic [LANES-1:0]     o_fault_mask,
    output logic                 o_group_valid,
    output logic [LANES-1:0]     o_group_mask,
    output logic [DATA_ADDR-$clog2(LINE_BYTES)-1:0] o_group_line_addr
);
    localparam int unsigned LINE_OFF_W = $clog2(LINE_BYTES);
    localparam logic [1:0] MEM_HALF = 2'd1;
    localparam logic [1:0] MEM_WORD = 2'd2;

    logic [LANES-1:0] lane_valid;

    initial begin
        if ((LINE_BYTES < 4) || ((LINE_BYTES & (LINE_BYTES - 1)) != 0) ||
            (DATA_ADDR <= LINE_OFF_W) || (DATA_ADDR > 32))
            $error("Common_lsuCoalescer requires a power-of-two line >=4 bytes within the address space");
        if ((DATA_MEM_DEPTH == 0) ||
            (64'(DATA_MEM_DEPTH) * 4 > (64'd1 << DATA_ADDR)))
            $fatal(1, "Common_lsuCoalescer memory depth exceeds its byte address width");
    end

    always_comb begin
        lane_valid        = '0;
        o_fault_mask      = '0;
        o_group_valid     = 1'b0;
        o_group_mask      = '0;
        o_group_line_addr = '0;

        for (int lane = 0; lane < LANES; lane++) begin
            logic [31:0] lane_addr;
            logic misaligned;
            logic out_of_range;

            lane_addr = i_req_addr[(lane * 32) +: 32];
            misaligned = ((i_req_size == MEM_HALF) && lane_addr[0]) ||
                         ((i_req_size == MEM_WORD) &&
                          (lane_addr[1:0] != 2'b00));
            // Even when an external memory owns its depth check, never silently
            // truncate architectural addresses to the physical port width.
            // Otherwise an address above the main memory could alias the host port.
            out_of_range = (64'(lane_addr) >= (64'd1 << DATA_ADDR)) ||
                (CHECK_ADDRESS_RANGE &&
                 (int'(lane_addr[31:2]) >= DATA_MEM_DEPTH));

            if (i_remaining[lane]) begin
                if (misaligned || out_of_range ||
                    !(i_req_load ^ i_req_store)) begin
                    o_fault_mask[lane] = 1'b1;
                end else begin
                    lane_valid[lane] = 1'b1;
                    if (!o_group_valid) begin
                        o_group_valid = 1'b1;
                        o_group_line_addr = lane_addr[DATA_ADDR-1:LINE_OFF_W];
                    end
                end
            end
        end

        for (int lane = 0; lane < LANES; lane++) begin
            if (lane_valid[lane] &&
                (i_req_addr[(lane * 32) + LINE_OFF_W +: DATA_ADDR-LINE_OFF_W] ==
                 o_group_line_addr)) begin
                o_group_mask[lane] = 1'b1;
            end
        end
    end
endmodule

/* verilator lint_on DECLFILENAME */
