/* verilator lint_off DECLFILENAME */

// Simulation only: the ideal-memory engine of Common_globalLsu (IDEAL_MEM, the 11-07 unlimited-bandwidth
// special case). It holds the DPI imports through which the engine reads and writes the harness's data
// memory (workloads/runtime/ideal_sim.cpp, tests/assumption1/rvv_common_rf_ideal_sim.cpp). No core
// filelist lists this file: the simulation builds that link one of those harnesses add it, and
// synthesis never reads it (Common_globalLsu instantiates the engine only in its IDEAL_MEM branch).
//
// A request group (mask: the lanes that access memory, the faulting lanes already removed) is accepted
// whenever fewer than DEPTH groups are in flight; every lane of an accepted group reads or writes the
// harness memory in the acceptance cycle, in lane order. The response enters a FIFO stamped with the
// cycle LATENCY cycles after the request cycle and leaves in request order. Loads return the aligned
// words with each lane's byte offset, the size and the signedness; the LSU extracts bytes and half
// words. Several engines in one core share the harness memory; same-cycle accesses of different engines
// have no defined order, so the core must not accept dependent accesses on different engines in one
// cycle. A store to byte address TOHOST_ADDR is reported on the host port two cycles later (when the
// pipelined engine's stage M write would).
module Common_idealLsuEngine #(
    parameter int unsigned LANES   = 4,
    parameter int unsigned META_W  = 1,
    parameter int unsigned DEPTH   = 64,
    parameter logic [31:0] TOHOST_ADDR = 32'h0000_fff8,  // byte address of the host port, a word of main memory
    parameter int unsigned LATENCY = 4
) (
    input  logic                  i_clk,
    input  logic                  i_rst,
    input  logic                  i_req_valid,
    output logic                  o_req_ready,
    input  logic [LANES-1:0]      i_req_mask,
    input  logic [LANES-1:0]      i_req_fault,
    input  logic                  i_req_load,
    input  logic [1:0]            i_req_size,
    input  logic                  i_req_unsigned,
    input  logic [META_W-1:0]     i_req_meta,
    input  logic [LANES*32-1:0]   i_req_addr,
    input  logic [LANES*32-1:0]   i_req_data,
    output logic                  o_rsp_valid,
    input  logic                  i_rsp_ready,
    output logic [LANES-1:0]      o_rsp_mask,
    output logic [LANES-1:0]      o_rsp_fault,
    output logic                  o_rsp_load,
    output logic [META_W-1:0]     o_rsp_meta,
    output logic [LANES*32-1:0]   o_rsp_word,
    output logic [LANES*2-1:0]    o_rsp_offset,
    output logic [1:0]            o_rsp_size,
    output logic                  o_rsp_unsigned,
    output logic                  o_tohost_valid,
    output logic [31:0]           o_tohost_data,
    output logic                  o_idle
);
    import "DPI-C" function int ideal_dmem_read(input int byte_addr);
    import "DPI-C" function void ideal_dmem_write(input int byte_addr, input int data, input int byte_mask);

    // Access sizes of the common LSU request (Common_globalLsu MEM_BYTE, MEM_HALF; else a word).
    localparam logic [1:0] SIZE_BYTE = 2'd0;
    localparam logic [1:0] SIZE_HALF = 2'd1;
    localparam int unsigned PTR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int unsigned COUNT_W = $clog2(DEPTH + 1);
    typedef struct packed {
        logic [31:0]           ready_at;
        logic [LANES-1:0]      mask;
        logic [LANES-1:0]      fault;
        logic                  load;
        logic [META_W-1:0]     meta;
        logic [1:0]            size;
        logic                  is_unsigned;
        logic [LANES*2-1:0]    offset;
        logic [LANES*32-1:0]   word;
    } entry_t;
    entry_t q [0:DEPTH-1];
    logic [PTR_W-1:0] head_q, tail_q;
    logic [COUNT_W-1:0] count_q;
    logic [31:0] now_q;
    logic accept, pop, head_ready;
    logic [1:0] tohost_valid_q;
    logic [31:0] tohost_data_q [0:1];

    initial begin
        if ((DEPTH & (DEPTH - 1)) != 0)
            $error("Common_idealLsuEngine requires a power-of-two DEPTH");
    end

    assign o_req_ready = (count_q < COUNT_W'(DEPTH));
    assign accept = i_req_valid && o_req_ready;
    assign head_ready = (count_q != 0) && (now_q >= q[head_q].ready_at);
    assign pop = head_ready && i_rsp_ready;

    always_ff @(posedge i_clk or negedge i_rst) begin
        if (!i_rst) begin
            head_q <= '0;
            tail_q <= '0;
            count_q <= '0;
            now_q <= '0;
            tohost_valid_q <= '0;
            tohost_data_q[0] <= '0;
            tohost_data_q[1] <= '0;
        end else begin
            now_q <= now_q + 1'b1;
            tohost_valid_q <= {tohost_valid_q[0], 1'b0};
            tohost_data_q[1] <= tohost_data_q[0];
            if (accept) begin
                entry_t e;
                e = '0;
                e.ready_at = now_q + 32'(LATENCY);
                e.load = i_req_load;
                e.meta = i_req_meta;
                e.fault = i_req_fault;
                e.mask = i_req_mask;
                e.size = i_req_size;
                e.is_unsigned = i_req_unsigned;
                for (int lane = 0; lane < LANES; lane++) begin
                    if (e.mask[lane]) begin
                        logic [31:0] a;
                        logic [3:0] bytes;
                        a = i_req_addr[(lane * 32) +: 32];
                        if (i_req_load) begin
                            e.word[(lane * 32) +: 32] = 32'(ideal_dmem_read(int'({a[31:2], 2'b00})));
                            e.offset[(lane * 2) +: 2] = a[1:0];
                        end else begin
                            bytes = (i_req_size == SIZE_BYTE) ? (4'b0001 << a[1:0]) :
                                    (i_req_size == SIZE_HALF) ? (4'b0011 << a[1:0]) : 4'b1111;
                            ideal_dmem_write(int'({a[31:2], 2'b00}),
                                             int'(i_req_data[(lane * 32) +: 32] << (8 * a[1:0])),
                                             int'({28'b0, bytes}));
                            if (a == TOHOST_ADDR) begin
                                tohost_valid_q[0] <= 1'b1;
                                tohost_data_q[0] <= i_req_data[(lane * 32) +: 32];
                            end
                        end
                    end
                end
                q[tail_q] <= e;
                tail_q <= tail_q + 1'b1;
            end
            if (pop) head_q <= head_q + 1'b1;
            count_q <= count_q + COUNT_W'(accept) - COUNT_W'(pop);
        end
    end

    assign o_rsp_valid = head_ready;
    assign o_rsp_mask = q[head_q].mask;
    assign o_rsp_fault = q[head_q].fault;
    assign o_rsp_load = q[head_q].load;
    assign o_rsp_meta = q[head_q].meta;
    assign o_rsp_word = q[head_q].word;
    assign o_rsp_offset = q[head_q].offset;
    assign o_rsp_size = q[head_q].size;
    assign o_rsp_unsigned = q[head_q].is_unsigned;
    assign o_tohost_valid = tohost_valid_q[1];
    assign o_tohost_data = tohost_data_q[1];
    assign o_idle = (count_q == 0);
endmodule
