/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
// Stream semantic registers (SSR) of one GPU partition (Gpu_partitionCore SSR=1; semantics in
// docs/ssr_frep.md, section 5.2 for the SIMT rules). A context is one instruction stream: BEATS warps of
// LANES threads (SL threads). Per context there are two read streams (ft0, ft1) and one write stream
// (ft2), each with a descriptor (per-lane base, warp-uniform repeat/bounds/strides/shape) and an
// address generator; read streams have a DEPTH-entry FIFO of SL-lane elements and the write stream a
// WDEPTH-entry FIFO.
//
// Element requests leave as synthesized FLW (read) or SW (write) commands through the partition's
// memory admission unit (Gpu_issueMem), offered round-robin over the contexts' streams. A read
// element command allocates one FIFO entry for all its beats; its responses (rd 0/1, in request order
// per warp, one per beat with all its lanes, as the partition's memory port returns them: the cache-less
// shared LSU, or the partition's source on the scratchpad, Gpu_partitionedCore SSR) fill the entry beat
// by beat. A read command is
// offered only while its FIFO has a free entry and every beat's warp is within its load budget
// (budget_ok); a write command only when every armed live lane has pushed the head element.
//
// Consumption is per lane: each lane has its own cursor (window base, offset in the window, repeat
// count, window iteration), advanced when an instruction that names the stream register retires
// (pop_fire, the instruction buffer's pop), for the lanes that executed it (acc_q collects the lanes
// of every legally executed beat). An entry (or a window of entries) is released when every armed
// live lane has moved past it. With repeat, each element is delivered repeat+1 times; with window
// replay (at least two dimensions and shape bit 4 or stride[1] = 0, window of bound[0]+1 <= DEPTH/2
// elements), dimension 1 re-delivers the dim-0 window from the FIFO and is not fetched.
//
// FP results written to ft2 (wb_ssr) are pushed into the lane's next write-FIFO slot; the push credit
// (a free slot) is checked when the instruction executes (p_wait), and the core's ft2 scoreboard keeps
// at most one push per lane in flight.
module Gpu_ssr #(
    parameter int unsigned LANES = 4,
    parameter int unsigned BEATS = 1,
    parameter int unsigned STREAMS = 1,
    parameter int unsigned SLICE_W = 1,
    parameter int unsigned STREAM_W = 1,
    parameter int unsigned DEPTH = 8,
    parameter int unsigned WDEPTH = 4,
    localparam int unsigned SL = LANES * BEATS,
    localparam int unsigned BW = (BEATS > 1) ? $clog2(BEATS) : 1,
    localparam int unsigned SLICES = STREAMS * BEATS,
    localparam int unsigned IW = 4
) (
    input  logic clk, rst_n,
    input  logic [STREAMS*SL-1:0] live,
    // A stream load of warp w may be issued (loads in flight below the warp's budget).
    input  logic [SLICES-1:0] budget_ok,
    // Per context: an FP write of ft2 in flight; an explicit FP load of ft0/ft1 in flight.
    input  logic [STREAMS-1:0] f2_busy, f01_load,
    // The presented instruction: beat p_beat (lanes p_mask) of context p_ctx.
    input  logic [STREAM_W-1:0] p_ctx,
    input  logic [BW-1:0] p_beat,
    input  logic [LANES-1:0] p_mask,
    input  logic p_src0, p_src1, p_dst2,
    input  logic p_csr, p_csr_write,
    input  logic [11:0] p_csr_addr,
    input  logic [1:0] p_csr_op,
    input  logic [LANES*32-1:0] p_csr_src,
    input  logic [31:0] p_pc,
    output logic p_on, p_illegal, p_wait,
    output logic [LANES*32-1:0] p_data0, p_data1,
    output logic [31:0] p_csr_rdata,
    // ex_fire: the presented instruction executes legally; pop_fire: an instruction of pop_ctx retires
    // (it is the presented one).
    input  logic ex_fire, pop_fire,
    input  logic [STREAM_W-1:0] pop_ctx,
    // The raw fetch head (overlap collection and wide commands): r_ok per lane of context r_ctx.
    input  logic [STREAM_W-1:0] r_ctx,
    input  logic r_src0, r_src1, r_dst2,
    output logic r_on,
    output logic [SL-1:0] r_ok,
    // drained: the write FIFO is empty; stuck: it holds no element that can be stored now.
    output logic [STREAMS-1:0] on, drained, stuck,
    output logic [SLICES-1:0][IW:0] load_inflight,
    // Command offer and the memory admission unit's current command.
    output logic o_valid,
    output logic [STREAM_W-1:0] o_ctx,
    output logic [SL-1:0] o_mask,
    output logic o_store, o_rd,
    input  logic u_busy, u_sel, u_take, u_req, u_finish,
    input  logic [SLICE_W-1:0] u_warp,
    output logic c_imp, c_store, c_ready,
    output logic [LANES*32-1:0] c_addr, c_wdata,
    // LSU response (rsp_ssr: the presented response belongs to a read stream; independent of rsp_valid,
    // which the partition's response valid already combines with its ready) and FP result channel
    // (wb_ssr: a push).
    input  logic rsp_valid, rsp_side, rsp_load, rsp_fp,
    input  logic [4:0] rsp_rd,
    input  logic [SLICE_W-1:0] rsp_warp,
    input  logic [LANES-1:0] rsp_mask,
    input  logic [LANES*32-1:0] rsp_data,
    output logic rsp_ssr,
    input  logic [LANES-1:0] wb_mask,
    input  logic [SLICE_W-1:0] wb_warp,
    input  logic [4:0] wb_rd,
    input  logic [LANES*32-1:0] wb_data,
    output logic wb_ssr
);
    localparam int unsigned PW = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int unsigned CW = $clog2(DEPTH + 1);
    localparam int unsigned WPW = (WDEPTH > 1) ? $clog2(WDEPTH) : 1;
    localparam int unsigned WCW = $clog2(WDEPTH + 1);
    localparam int unsigned NCAND = 3 * STREAMS;
    localparam int unsigned RRW = $clog2(NCAND + 1);

    initial begin
        if ((DEPTH & (DEPTH - 1)) != 0 || DEPTH < 2 || (WDEPTH & (WDEPTH - 1)) != 0 || WDEPTH < 2)
            $fatal(1, "Gpu_ssr: DEPTH and WDEPTH must be powers of two >= 2");
        if (DEPTH / 2 > 4) $fatal(1, "Gpu_ssr: the window offset counter covers windows of at most 4 elements");
    end

    // Descriptors (stream 0, 1 read; 2 write).
    logic [31:0] base_q [3][STREAMS][SL];
    logic [7:0] rep_q [3][STREAMS];
    logic [15:0] bound_q [3][STREAMS][4];
    logic [31:0] stride_q [3][STREAMS][4];
    logic [8:0] shape_q [3][STREAMS];
    // Address generators.
    logic armed_q [3][STREAMS];
    logic [SL-1:0] smask_q [3][STREAMS];
    logic gdone_q [3][STREAMS];
    logic [15:0] idx_q [3][STREAMS][4];
    logic [31:0] off_q [3][STREAMS][4];
    logic replay_q [2][STREAMS];
    logic [2:0] win_q [2][STREAMS];
    // Read FIFOs, response pointers (per beat) and per-lane cursors.
    logic [31:0] rdata_q [2][STREAMS][DEPTH][SL];
    logic [SL-1:0] rvalid_q [2][STREAMS][DEPTH];
    logic [PW-1:0] rhead_q [2][STREAMS], rtail_q [2][STREAMS];
    logic [CW-1:0] rcount_q [2][STREAMS];
    logic [PW-1:0] rptr_q [2][STREAMS][BEATS];
    logic [CW-1:0] woff_q [2][STREAMS][SL];
    logic [1:0] eoff_q [2][STREAMS][SL];
    logic [7:0] repc_q [2][STREAMS][SL];
    logic [15:0] itr_q [2][STREAMS][SL];
    // Write FIFO and per-lane push positions.
    logic [31:0] wdata_q [STREAMS][WDEPTH][SL];
    logic [WPW-1:0] whead_q [STREAMS];
    logic [WCW-1:0] wpos_q [STREAMS][SL];
    // Elements of the write stream (product of the bounds at arming, saturating) and elements stored.
    logic [31:0] wtot_q [STREAMS], wstored_q [STREAMS];
    logic [STREAMS-1:0] on_q;
    // Lanes that executed the head instruction of a context (released at its pop).
    logic [SL-1:0] acc_q [STREAMS];
    // A CSR's value before its instruction (read by the later beats: the first beat may have written it).
    logic [31:0] csr_old_q [STREAMS];
    logic [IW-1:0] sinfl_q [SLICES][2];
    // The memory admission unit's current command.
    logic cmd_imp_q, cmd_store_q, cmd_rd_q;
    logic [STREAM_W-1:0] cmd_ctx_q;
    logic [31:0] cmd_off_q;
    logic [RRW-1:0] rr_q;

    function automatic logic [SL-1:0] place(input logic [BW-1:0] beat, input logic [LANES-1:0] m);
        return SL'(m) << (int'(beat) * LANES);
    endfunction
    function automatic int ctx_of(input logic [SLICE_W-1:0] w);
        return int'(w) / BEATS;
    endfunction
    function automatic int beat_of(input logic [SLICE_W-1:0] w);
        return int'(w) % BEATS;
    endfunction
    function automatic logic [SL-1:0] live_of(input int c);
        return live[c*SL +: SL];
    endfunction

    // Derived per-stream and per-lane state.
    logic rdone [2][STREAMS];
    logic [STREAMS-1:0] wempty, wdone, whc, wbusy;
    logic [SL-1:0] rok [2][STREAMS], ravail [2][STREAMS];
    logic [31:0] rcur [2][STREAMS][SL];
    logic [SL-1:0] wok [STREAMS], wcred [STREAMS];
    logic [31:0] goff [3][STREAMS];
    always_comb begin
        for (int c = 0; c < STREAMS; c++) begin
            logic [SL-1:0] need;
            for (int r = 0; r < 2; r++) begin
                rdone[r][c] = !armed_q[r][c] || (gdone_q[r][c] && rcount_q[r][c] == '0);
                for (int l = 0; l < SL; l++) begin
                    logic [CW:0] slot;
                    logic [PW-1:0] phys;
                    slot = (CW+1)'(woff_q[r][c][l]) + (CW+1)'(eoff_q[r][c][l]);
                    phys = rhead_q[r][c] + PW'(slot);
                    rok[r][c][l] = armed_q[r][c] && smask_q[r][c][l] &&
                        !(gdone_q[r][c] && slot >= (CW+1)'(rcount_q[r][c]));
                    ravail[r][c][l] = rok[r][c][l] && slot < (CW+1)'(rcount_q[r][c]) && rvalid_q[r][c][phys][l];
                    rcur[r][c][l] = rdata_q[r][c][phys][l];
                end
            end
            wempty[c] = 1'b1;
            whc[c] = 1'b1;
            need = smask_q[2][c] & live_of(c);
            for (int l = 0; l < SL; l++) begin
                if (wpos_q[c][l] != '0) wempty[c] = 1'b0;
                if (need[l] && wpos_q[c][l] == '0) whc[c] = 1'b0;
            end
            if (need == '0) whc[c] = 1'b0;
            wdone[c] = !armed_q[2][c] || (gdone_q[2][c] && wempty[c]);
            for (int l = 0; l < SL; l++) begin
                // A push must name an element of the stream: the lane's pushes stay below its length.
                wok[c][l] = armed_q[2][c] && smask_q[2][c][l] && !wdone[c] &&
                    33'(wstored_q[c]) + 33'(wpos_q[c][l]) < 33'(wtot_q[c]);
                wcred[c][l] = int'(wpos_q[c][l]) < WDEPTH;
            end
            // An implicit store of this context is in the memory admission unit.
            wbusy[c] = u_busy && cmd_imp_q && cmd_store_q && int'(cmd_ctx_q) == c;
            for (int s = 0; s < 3; s++)
                goff[s][c] = off_q[s][c][0] + off_q[s][c][1] + off_q[s][c][2] + off_q[s][c][3];
        end
    end
    assign on = on_q;
    assign drained = wempty;
    assign stuck = ~whc & ~wbusy;
    for (genvar w = 0; w < SLICES; w++) begin : g_inflight
        assign load_inflight[w] = (IW+1)'(sinfl_q[w][0]) + (IW+1)'(sinfl_q[w][1]);
    end

    // Presented instruction: stream legality and readiness, operand data, CSR access.
    logic [1:0] csr_s;
    logic [3:0] csr_f;
    logic csr_is_on, csr_first;
    logic [31:0] csr_v;
    logic [LANES*32-1:0] csr_lane_new;
    logic csr_nonuniform, csr_new_on;
    always_comb begin
        int pc, pb, s;
        logic ill, wt;
        logic [31:0] field;
        pc = int'(p_ctx);
        pb = (BEATS > 1) ? int'(p_beat) : 0;
        ill = 1'b0;
        wt = 1'b0;
        p_on = on_q[pc];
        for (int l = 0; l < LANES; l++) begin
            p_data0[l*32 +: 32] = rcur[0][pc][pb*LANES + l];
            p_data1[l*32 +: 32] = rcur[1][pc][pb*LANES + l];
            if (p_mask[l] && on_q[pc]) begin
                if (p_src0) begin
                    if (!rok[0][pc][pb*LANES + l]) ill = 1'b1;
                    else if (!ravail[0][pc][pb*LANES + l]) wt = 1'b1;
                end
                if (p_src1) begin
                    if (!rok[1][pc][pb*LANES + l]) ill = 1'b1;
                    else if (!ravail[1][pc][pb*LANES + l]) wt = 1'b1;
                end
                if (p_dst2) begin
                    if (!wok[pc][pb*LANES + l]) ill = 1'b1;
                    else if (!wcred[pc][pb*LANES + l]) wt = 1'b1;
                end
            end
        end
        // CSR: 0x7C0 (ssr) or 0x7D0 + 16*s + f. The value before the instruction: the current one at its
        // first beat, the one saved then at a later beat (the first beat may have written the field).
        csr_s = p_csr_addr[5:4];
        csr_f = p_csr_addr[3:0];
        csr_is_on = csr_s == 2'd0;
        s = (csr_s == 2'd0) ? 0 : int'(csr_s) - 1;
        csr_first = acc_q[pc] == '0;
        case (csr_f)
            4'd1: field = 32'(rep_q[s][pc]);
            4'd2, 4'd3, 4'd4, 4'd5: field = 32'(bound_q[s][pc][2'(csr_f - 4'd2)]);
            4'd6, 4'd7, 4'd8, 4'd9: field = stride_q[s][pc][2'(csr_f - 4'd6)];
            4'd10: field = 32'(shape_q[s][pc]);
            default: field = 32'(s < 2 ? rdone[s][pc] : wdone[pc]);
        endcase
        p_csr_rdata = !csr_first ? csr_old_q[pc] : csr_is_on ? 32'(on_q[pc]) : field;
        // New value per lane (CSRRW/CSRRS/CSRRC and immediate forms), limited to the field's width.
        for (int l = 0; l < LANES; l++) begin
            logic [31:0] nv;
            case (p_csr_op)
                2'b10: nv = p_csr_rdata | p_csr_src[l*32 +: 32];
                2'b11: nv = p_csr_rdata & ~p_csr_src[l*32 +: 32];
                default: nv = p_csr_src[l*32 +: 32];
            endcase
            if (csr_is_on) nv = 32'(nv[0]);
            else case (csr_f)
                4'd1: nv = 32'(nv[7:0]);
                4'd2, 4'd3, 4'd4, 4'd5: nv = 32'(nv[15:0]);
                4'd10: nv = nv & 32'h113;
                default: ;
            endcase
            csr_lane_new[l*32 +: 32] = nv;
        end
        csr_v = '0;
        begin
            logic found;
            found = 1'b0;
            for (int l = 0; l < LANES; l++)
                if (p_mask[l] && !found) begin
                    found = 1'b1;
                    csr_v = csr_lane_new[l*32 +: 32];
                end
        end
        csr_nonuniform = 1'b0;
        for (int l = 0; l < LANES; l++)
            if (p_mask[l] && csr_lane_new[l*32 +: 32] != csr_v) csr_nonuniform = 1'b1;
        csr_new_on = csr_v[0];
        if (p_csr && p_csr_write) begin
            if (csr_is_on) begin
                if (csr_nonuniform || (!csr_first && csr_new_on != on_q[pc])) ill = 1'b1;
                if (csr_new_on != on_q[pc])
                    wt |= csr_new_on ? (f2_busy[pc] || f01_load[pc]) : (f2_busy[pc] || !wempty[pc]);
            end else begin
                if (s < 2 ? !rdone[s][pc] : !wdone[pc]) ill = 1'b1;
                if (csr_f != 4'd0 && (csr_nonuniform || (!csr_first && csr_v != field))) ill = 1'b1;
                if (csr_f > 4'd10) ill = 1'b1;
                if (csr_f == 4'd0) begin
                    // Arming: replay1 needs a read stream of at least two dimensions whose dim-0 window
                    // fits in half of the FIFO; 64-bit elements are not supported (v1).
                    if (shape_q[s][pc][4] && (s == 2 || shape_q[s][pc][1:0] == 2'd0 ||
                                              int'(bound_q[s][pc][0]) + 1 > DEPTH / 2)) ill = 1'b1;
                    if (shape_q[s][pc][8]) ill = 1'b1;
                    // A read stream's arming waits until the previous arming's requests have left the
                    // memory admission unit and their responses have returned.
                    if (s < 2) begin
                        for (int b = 0; b < BEATS; b++)
                            if (sinfl_q[pc*BEATS + b][s] != '0) wt = 1'b1;
                        if (u_busy && cmd_imp_q && !cmd_store_q && int'(cmd_ctx_q) == pc && int'(cmd_rd_q) == s)
                            wt = 1'b1;
                    end
                end
            end
        end
        p_illegal = ill;
        p_wait = wt;
    end

    // Raw head: per lane, whether the stream operands are available and the push has a slot.
    always_comb begin
        int rc;
        rc = int'(r_ctx);
        r_on = on_q[rc];
        for (int l = 0; l < SL; l++)
            r_ok[l] = !on_q[rc] || ((!r_src0 || ravail[0][rc][l]) && (!r_src1 || ravail[1][rc][l]) &&
                                    (!r_dst2 || (wok[rc][l] && wcred[rc][l])));
    end

    // Command offer: round-robin over (context, stream).
    logic [NCAND-1:0] cand;
    logic [RRW-1:0] sel;
    logic [31:0] o_off;
    always_comb begin
        for (int c = 0; c < STREAMS; c++) begin
            for (int r = 0; r < 2; r++) begin
                logic budget;
                logic [SL-1:0] lanes;
                lanes = smask_q[r][c] & live_of(c);
                budget = 1'b1;
                for (int b = 0; b < BEATS; b++)
                    if (lanes[b*LANES +: LANES] != '0 && !budget_ok[c*BEATS + b]) budget = 1'b0;
                cand[c*3 + r] = on_q[c] && armed_q[r][c] && !gdone_q[r][c] &&
                    int'(rcount_q[r][c]) < DEPTH && lanes != '0 && budget;
            end
            cand[c*3 + 2] = armed_q[2][c] && !gdone_q[2][c] && whc[c] && !wbusy[c];
        end
        sel = '0;
        o_valid = 1'b0;
        for (int k = 0; k < NCAND; k++) begin
            int i;
            i = int'(rr_q) + k;
            if (i >= NCAND) i -= NCAND;
            if (!o_valid && cand[i]) begin
                o_valid = 1'b1;
                sel = RRW'(i);
            end
        end
        o_ctx = STREAM_W'(int'(sel) / 3);
        o_store = int'(sel) % 3 == 2;
        o_rd = int'(sel) % 3 == 1;
        o_mask = smask_q[int'(sel) % 3][int'(sel) / 3];
        o_off = goff[int'(sel) % 3][int'(sel) / 3];
    end

    // The admission unit's current command (the offered one while it is idle).
    always_comb begin
        int cc, ck, cb;
        logic [31:0] coff;
        cc = u_busy ? int'(cmd_ctx_q) : int'(o_ctx);
        c_store = u_busy ? cmd_store_q : o_store;
        ck = c_store ? 2 : (u_busy ? int'(cmd_rd_q) : int'(o_rd));
        coff = u_busy ? cmd_off_q : o_off;
        c_imp = u_busy ? cmd_imp_q : u_sel;
        cb = beat_of(u_warp);
        for (int l = 0; l < LANES; l++) begin
            c_addr[l*32 +: 32] = base_q[ck][cc][cb*LANES + l] + coff;
            // Store data of the head element (0 for a load: the request's data field stays stable).
            c_wdata[l*32 +: 32] = c_store ? wdata_q[cc][whead_q[cc]][cb*LANES + l] : 32'd0;
        end
        c_ready = c_store || budget_ok[u_warp];
    end

    logic rsp_fire;
    assign rsp_ssr = !rsp_side && rsp_load && rsp_fp && rsp_rd[4:1] == '0 && sinfl_q[rsp_warp][rsp_rd[0]] != '0;
    assign rsp_fire = rsp_valid && rsp_ssr;
    assign wb_ssr = (|wb_mask) && wb_rd == 5'd2 && on_q[ctx_of(wb_warp)];

    // Data arrays (not reset: an entry is valid only after its response or push).
    always_ff @(posedge clk) begin
        if (rsp_fire) begin
            int r, c, b;
            r = int'(rsp_rd[0]);
            c = ctx_of(rsp_warp);
            b = beat_of(rsp_warp);
            for (int l = 0; l < LANES; l++)
                if (rsp_mask[l]) rdata_q[r][c][rptr_q[r][c][b]][b*LANES + l] <= rsp_data[l*32 +: 32];
        end
        if (wb_ssr) begin
            int c, b;
            c = ctx_of(wb_warp);
            b = beat_of(wb_warp);
            for (int l = 0; l < LANES; l++)
                if (wb_mask[l])
                    wdata_q[c][whead_q[c] + WPW'(wpos_q[c][b*LANES + l])][b*LANES + l] <= wb_data[l*32 +: 32];
        end
        if (ex_fire && p_csr && p_csr_write && !csr_is_on && csr_f == 4'd0) begin
            int pb;
            pb = (BEATS > 1) ? int'(p_beat) : 0;
            for (int l = 0; l < LANES; l++)
                if (p_mask[l]) base_q[int'(csr_s) - 1][int'(p_ctx)][pb*LANES + l] <= csr_lane_new[l*32 +: 32];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            on_q <= '0;
            cmd_imp_q <= 1'b0; cmd_store_q <= 1'b0; cmd_rd_q <= 1'b0; cmd_ctx_q <= '0; cmd_off_q <= '0;
            rr_q <= '0;
            for (int c = 0; c < STREAMS; c++) begin
                acc_q[c] <= '0;
                csr_old_q[c] <= '0;
                whead_q[c] <= '0;
                wtot_q[c] <= '0;
                wstored_q[c] <= '0;
                for (int l = 0; l < SL; l++) wpos_q[c][l] <= '0;
                for (int s = 0; s < 3; s++) begin
                    rep_q[s][c] <= '0;
                    shape_q[s][c] <= '0;
                    armed_q[s][c] <= 1'b0;
                    smask_q[s][c] <= '0;
                    gdone_q[s][c] <= 1'b0;
                    for (int d = 0; d < 4; d++) begin
                        bound_q[s][c][d] <= '0;
                        stride_q[s][c][d] <= '0;
                        idx_q[s][c][d] <= '0;
                        off_q[s][c][d] <= '0;
                    end
                end
                for (int r = 0; r < 2; r++) begin
                    replay_q[r][c] <= 1'b0;
                    win_q[r][c] <= 3'd1;
                    rhead_q[r][c] <= '0;
                    rtail_q[r][c] <= '0;
                    rcount_q[r][c] <= '0;
                    for (int e = 0; e < DEPTH; e++) rvalid_q[r][c][e] <= '0;
                    for (int b = 0; b < BEATS; b++) rptr_q[r][c][b] <= '0;
                    for (int l = 0; l < SL; l++) begin
                        woff_q[r][c][l] <= '0;
                        eoff_q[r][c][l] <= '0;
                        repc_q[r][c][l] <= '0;
                        itr_q[r][c][l] <= '0;
                    end
                end
            end
            for (int w = 0; w < SLICES; w++) begin
                sinfl_q[w][0] <= '0;
                sinfl_q[w][1] <= '0;
            end
        end else begin
            int pc, pb;
            logic [SL-1:0] lanes_now;
            pc = int'(p_ctx);
            pb = (BEATS > 1) ? int'(p_beat) : 0;
            lanes_now = ex_fire ? place(BW'(pb), p_mask) : '0;

            // Lanes that executed the head instruction; cleared at its pop.
            if (ex_fire) acc_q[pc] <= acc_q[pc] | lanes_now;
            if (ex_fire && p_csr && csr_first) csr_old_q[pc] <= p_csr_rdata;
            if (pop_fire) acc_q[int'(pop_ctx)] <= '0;

            // CSR writes (each beat of the instruction).
            if (ex_fire && p_csr && p_csr_write) begin
                if (csr_is_on) begin
                    // The streams keep their state while ssr is clear (no new element requests then).
                    on_q[pc] <= csr_new_on;
                end else begin
                    int s;
                    s = int'(csr_s) - 1;
                    case (csr_f)
                        4'd1: rep_q[s][pc] <= csr_v[7:0];
                        4'd2, 4'd3, 4'd4, 4'd5: bound_q[s][pc][2'(csr_f - 4'd2)] <= csr_v[15:0];
                        4'd6, 4'd7, 4'd8, 4'd9: stride_q[s][pc][2'(csr_f - 4'd6)] <= csr_v;
                        4'd10: shape_q[s][pc] <= csr_v[8:0];   // bits 8, 4, 1:0 (csr_lane_new)
                        default: ;
                    endcase
                end
            end

            // Arm at the retirement of a base write: the lanes that executed it.
            if (pop_fire && p_csr && p_csr_write && !csr_is_on && csr_f == 4'd0) begin
                int s;
                logic [SL-1:0] m;
                s = int'(csr_s) - 1;
                m = (acc_q[pc] | lanes_now) & live_of(pc);
                armed_q[s][pc] <= 1'b1;
                smask_q[s][pc] <= m;
                gdone_q[s][pc] <= m == '0;
                for (int d = 0; d < 4; d++) begin
                    idx_q[s][pc][d] <= '0;
                    off_q[s][pc][d] <= '0;
                end
                if (s < 2) begin
                    logic rp;
                    rp = shape_q[s][pc][1:0] != 2'd0 && (shape_q[s][pc][4] || stride_q[s][pc][1] == '0) &&
                        int'(bound_q[s][pc][0]) + 1 <= DEPTH / 2;
                    replay_q[s][pc] <= rp;
                    win_q[s][pc] <= rp ? 3'(bound_q[s][pc][0] + 16'd1) : 3'd1;
                    rhead_q[s][pc] <= '0;
                    rtail_q[s][pc] <= '0;
                    rcount_q[s][pc] <= '0;
                    for (int e = 0; e < DEPTH; e++) rvalid_q[s][pc][e] <= '0;
                    for (int b = 0; b < BEATS; b++) rptr_q[s][pc][b] <= '0;
                    for (int l = 0; l < SL; l++) begin
                        woff_q[s][pc][l] <= '0;
                        eoff_q[s][pc][l] <= '0;
                        repc_q[s][pc][l] <= '0;
                        itr_q[s][pc][l] <= '0;
                    end
                end else begin
                    logic [63:0] tot;
                    tot = 64'd1;
                    for (int d = 0; d < 4; d++)
                        if (d <= int'(shape_q[2][pc][1:0])) tot = tot * (64'(bound_q[2][pc][d]) + 64'd1);
                    wtot_q[pc] <= (tot > 64'hffff_ffff) ? 32'hffff_ffff : tot[31:0];
                    wstored_q[pc] <= '0;
                    whead_q[pc] <= '0;
                    for (int l = 0; l < SL; l++) wpos_q[pc][l] <= '0;
                end
            end

            // Admission of a stream command; the current command for the address/data overrides.
            if (u_take) begin
                cmd_imp_q <= u_sel;
                if (u_sel) begin
                    // Generator step: the next element (dimension 1 is skipped with window replay).
                    int s, c, dims;
                    logic carry, skip1;
                    cmd_ctx_q <= o_ctx;
                    cmd_store_q <= o_store;
                    cmd_rd_q <= o_rd;
                    cmd_off_q <= o_off;
                    rr_q <= (int'(sel) + 1 >= NCAND) ? '0 : sel + RRW'(1);
                    s = o_store ? 2 : int'(o_rd);
                    c = int'(o_ctx);
                    skip1 = !o_store && replay_q[int'(o_rd)][c];
                    dims = int'(shape_q[s][c][1:0]) + 1;
                    carry = 1'b1;
                    for (int d = 0; d < 4; d++)
                        if (carry && d < dims && !(skip1 && d == 1)) begin
                            if (idx_q[s][c][d] == bound_q[s][c][d]) begin
                                idx_q[s][c][d] <= '0;
                                off_q[s][c][d] <= '0;
                            end else begin
                                idx_q[s][c][d] <= idx_q[s][c][d] + 16'd1;
                                off_q[s][c][d] <= off_q[s][c][d] + stride_q[s][c][d];
                                carry = 1'b0;
                            end
                        end
                    if (carry) gdone_q[s][c] <= 1'b1;
                end
            end

            // Stream loads in flight per warp and stream.
            for (int w = 0; w < SLICES; w++)
                for (int r = 0; r < 2; r++)
                    sinfl_q[w][r] <= sinfl_q[w][r] +
                        IW'(u_req && c_imp && !c_store && int'(u_warp) == w && (u_busy ? int'(cmd_rd_q) : int'(o_rd)) == r) -
                        IW'(rsp_fire && int'(rsp_warp) == w && int'(rsp_rd[0]) == r);

            // Read streams: allocation, responses, pops (per lane) and window release.
            for (int c = 0; c < STREAMS; c++)
                for (int r = 0; r < 2; r++) begin
                    logic alloc, rel, pop;
                    logic [SL-1:0] need, popm;
                    logic [SL-1:0] valid_set [DEPTH];
                    int w;
                    if (pop_fire && p_csr && p_csr_write && !csr_is_on && csr_f == 4'd0 &&
                        int'(csr_s) - 1 == r && c == pc) begin
                        // Armed above.
                    end else begin
                        w = int'(win_q[r][c]);
                        alloc = u_take && u_sel && !o_store && int'(o_rd) == r && int'(o_ctx) == c;
                        need = smask_q[r][c] & live_of(c);
                        rel = armed_q[r][c] && int'(rcount_q[r][c]) >= w;
                        for (int l = 0; l < SL; l++)
                            if (need[l] && int'(woff_q[r][c][l]) < w) rel = 1'b0;
                        pop = pop_fire && int'(pop_ctx) == c && on_q[c] && (r == 0 ? p_src0 : p_src1);
                        popm = pop ? ((acc_q[c] | lanes_now) & smask_q[r][c]) : '0;
                        if (alloc) rtail_q[r][c] <= rtail_q[r][c] + PW'(1);
                        rcount_q[r][c] <= rcount_q[r][c] + CW'(alloc) - (rel ? CW'(w) : CW'(0));
                        if (rel) rhead_q[r][c] <= rhead_q[r][c] + PW'(w);
                        for (int e = 0; e < DEPTH; e++) valid_set[e] = rvalid_q[r][c][e];
                        if (rel)
                            for (int k = 0; k < 4; k++)
                                if (k < w) valid_set[rhead_q[r][c] + PW'(k)] = '0;
                        if (rsp_fire && int'(rsp_rd[0]) == r && ctx_of(rsp_warp) == c && armed_q[r][c]) begin
                            int b;
                            b = beat_of(rsp_warp);
                            valid_set[rptr_q[r][c][b]] = valid_set[rptr_q[r][c][b]] |
                                place(BW'(b), rsp_mask);
                            rptr_q[r][c][b] <= rptr_q[r][c][b] + PW'(1);
                        end
                        for (int e = 0; e < DEPTH; e++) rvalid_q[r][c][e] <= valid_set[e];
                        for (int l = 0; l < SL; l++) begin
                            logic [CW-1:0] wo;
                            wo = woff_q[r][c][l];
                            if (popm[l]) begin
                                if (repc_q[r][c][l] != rep_q[r][c]) repc_q[r][c][l] <= repc_q[r][c][l] + 8'd1;
                                else begin
                                    repc_q[r][c][l] <= '0;
                                    if (int'(eoff_q[r][c][l]) + 1 < w) eoff_q[r][c][l] <= eoff_q[r][c][l] + 2'd1;
                                    else begin
                                        eoff_q[r][c][l] <= '0;
                                        if (replay_q[r][c] && itr_q[r][c][l] != bound_q[r][c][1])
                                            itr_q[r][c][l] <= itr_q[r][c][l] + 16'd1;
                                        else begin
                                            itr_q[r][c][l] <= '0;
                                            wo = wo + CW'(w);
                                        end
                                    end
                                end
                            end
                            if (rel && smask_q[r][c][l]) wo = (int'(wo) >= w) ? wo - CW'(w) : '0;
                            woff_q[r][c][l] <= wo;
                        end
                    end
                end

            // Write streams: pushes and store completion.
            for (int c = 0; c < STREAMS; c++) begin
                logic rel;
                if (pop_fire && p_csr && p_csr_write && !csr_is_on && csr_f == 4'd0 &&
                    int'(csr_s) - 1 == 2 && c == pc) begin
                    // Armed above.
                end else begin
                    rel = u_finish && cmd_imp_q && cmd_store_q && int'(cmd_ctx_q) == c;
                    if (rel) begin
                        whead_q[c] <= whead_q[c] + WPW'(1);
                        wstored_q[c] <= wstored_q[c] + 32'd1;
                    end
                    for (int l = 0; l < SL; l++) begin
                        logic [WCW-1:0] p;
                        p = wpos_q[c][l];
                        if (wb_ssr && ctx_of(wb_warp) == c && l / LANES == beat_of(wb_warp) && wb_mask[l % LANES])
                            p = p + WCW'(1);
                        if (rel && wpos_q[c][l] != '0) p = p - WCW'(1);
                        wpos_q[c][l] <= p;
                    end
                end
            end
        end
    end

`ifndef SYNTHESIS
    // The PC of the instruction that set acc_q (checked: no other instruction executes before its pop).
    logic [31:0] acc_pc_q [STREAMS];
    always_ff @(posedge clk) if (ex_fire) acc_pc_q[int'(p_ctx)] <= p_pc;
    // Events of this cycle (Gpu_partitionCore kev): lane pops over both read streams, lane pushes.
    logic [7:0] ev_pop, ev_push;
    always_comb begin
        logic [SL-1:0] m;
        m = (acc_q[int'(pop_ctx)] | (ex_fire ? place(p_beat, p_mask) : '0));
        ev_pop = '0;
        if (pop_fire && on_q[int'(pop_ctx)])
            for (int r = 0; r < 2; r++)
                if (r == 0 ? p_src0 : p_src1) ev_pop += 8'($countones(m & smask_q[r][int'(pop_ctx)]));
        ev_push = wb_ssr ? 8'($countones(wb_mask)) : 8'd0;
    end
    always_ff @(posedge clk) if (rst_n) begin
        if (pop_fire) assert(pop_ctx == p_ctx) else $fatal(1, "GPU SSR: pop of another context than the presented one");
        if (ex_fire && acc_q[int'(p_ctx)] != '0)
            assert(p_pc == acc_pc_q[int'(p_ctx)])
                else $fatal(1, "GPU SSR: a new instruction executed before the previous one retired");
        if (u_take && u_sel) assert(o_valid) else $fatal(1, "GPU SSR: command taken without an offer");
        if (wb_ssr)
            for (int l = 0; l < LANES; l++)
                if (wb_mask[l])
                    assert(int'(wpos_q[ctx_of(wb_warp)][beat_of(wb_warp)*LANES + l]) < WDEPTH)
                        else $fatal(1, "GPU SSR: push without a write-FIFO slot");
        if (pop_fire && on_q[int'(pop_ctx)])
            for (int r = 0; r < 2; r++)
                if (r == 0 ? p_src0 : p_src1)
                    for (int l = 0; l < SL; l++)
                        if ((acc_q[int'(pop_ctx)][l] || (ex_fire && l / LANES == int'(p_beat) % BEATS && p_mask[l % LANES])) &&
                            smask_q[r][int'(pop_ctx)][l])
                            assert(ravail[r][int'(pop_ctx)][l])
                                else $fatal(1, "GPU SSR: lane %0d consumed stream %0d without data", l, r);
        for (int c = 0; c < STREAMS; c++)
            for (int r = 0; r < 2; r++)
                assert(int'(rcount_q[r][c]) <= DEPTH) else $fatal(1, "GPU SSR: read FIFO overflow");
    end
`endif
endmodule
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
