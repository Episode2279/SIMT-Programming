// Conservative in-order D arithmetic microsequencer, instantiated inside EACH partition.
// Four lane requests compete only for that partition's physical FP64 units. FLD and FSD never
// start here: they go through the partition's memory admission unit (Gpu_issueMem).
// DIVSQRT_SHARED (fp_resources pool_scope core_shared): DIV/SQRT lane requests leave through div_*
// to the core-shared pool (Gpu_fp64DivSqrtPool in Gpu_partitionedCore) and the local cluster has
// FP64_DIVSQRT_UNITS (0) DIV/SQRT workers; FMA and the other D operations stay local. 0: unchanged.
// Register pairs (GpuCommonFpRf FLEN 64): a/b/c arrive as complete doubles {f[r+1], f[r]}, both words
// collected with the instruction; FCVT.D.S takes the single in bits 31:0 of a as it is (no NaN-box
// check). A result is 64 bits; the core writes its low word only for a single result (FCVT.S.D) and
// bits 31:0 for an integer result.
module Gpu_fp64Engine #(
    parameter int LANES=4, FP64_FMA_UNITS=2, FP64_DIVSQRT_UNITS=1,
    parameter bit DIVSQRT_SHARED=0
) (
    input logic clk,rst_n,start,finish,
    input Gpu_types::gpu_decode_t dec,
    input logic [LANES-1:0] mask,
    input logic [LANES*64-1:0] a,b,c,
    input logic [LANES*32-1:0] x,
    input logic [LANES*3-1:0] rm,
    output logic busy,done,
    output logic [LANES*64-1:0] result,
    output logic [LANES*5-1:0] flags,
    output logic [LANES-1:0] fault,
    // DIVSQRT_SHARED: one outstanding DIV/SQRT per lane; a response is taken only in ARITH.
    output logic [LANES-1:0] div_valid,
    input logic [LANES-1:0] div_ready,
    output logic [LANES-1:0][4:0] div_op,
    output logic [LANES-1:0][63:0] div_a,div_b,
    output logic [LANES-1:0][2:0] div_rm,
    input logic [LANES-1:0] div_rsp_valid,
    output logic [LANES-1:0] div_rsp_ready,
    input logic [LANES-1:0][63:0] div_rsp_result,
    input logic [LANES-1:0][4:0] div_rsp_flags,
    input logic [LANES-1:0] div_rsp_illegal
);
    import Common_fp64_types::*;
    typedef enum logic[1:0] {IDLE,ARITH,DONE} state_t;
    state_t state;
    logic [LANES-1:0] active_q,sent_q,received_q;
    logic [LANES-1:0][4:0] op_q;
    logic [LANES-1:0][63:0] a_q,b_q,c_q;
    logic [LANES-1:0][2:0] rm_q;
    logic [LANES-1:0] signed_q;
    logic [LANES-1:0] req_valid,req_ready,ret_valid,ret_illegal;
    logic [LANES-1:0][63:0] ret_result;
    logic [LANES-1:0][4:0] ret_flags;
    logic [LANES-1:0][0:0] ret_tag;
    // The local cluster's side of the lane requests (all of them unless DIVSQRT_SHARED routes DIV/SQRT out).
    logic [LANES-1:0] loc_valid,loc_ready,loc_ret_valid,loc_ret_illegal;
    logic [LANES-1:0][63:0] loc_result;
    logic [LANES-1:0][4:0] loc_flags;
    assign busy=state!=IDLE;
    assign done=state==DONE;
    assign req_valid=state==ARITH ? active_q & ~sent_q : '0;
    CommonFp64Cluster #(.REQUEST_PORTS(LANES),.NUM_FMA_UNITS(FP64_FMA_UNITS),
        .NUM_DIVSQRT_UNITS(FP64_DIVSQRT_UNITS),.TAG_WIDTH(1)) u_local_units (
        .i_clk(clk),.i_rst_n(rst_n),.i_valid(loc_valid),.o_ready(loc_ready),
        .i_op(op_q),.i_a(a_q),.i_b(b_q),.i_c(c_q),.i_rm(rm_q),
        .i_int64('0),.i_signed(signed_q),.i_tag('0),
        .o_valid(loc_ret_valid),.i_ready({LANES{state==ARITH}}),
        .o_result(loc_result),.o_fflags(loc_flags),.o_illegal(loc_ret_illegal),.o_tag(ret_tag));
    if(DIVSQRT_SHARED)begin:g_shared_divsqrt
        // Every lane of one D instruction has the same operation.
        wire is_div=op_q[0]==FP64_DIV || op_q[0]==FP64_SQRT;
        assign loc_valid=is_div ? '0 : req_valid;
        assign div_valid=is_div ? req_valid : '0;
        assign req_ready=is_div ? div_ready : loc_ready;
        assign div_op=op_q;assign div_a=a_q;assign div_b=b_q;assign div_rm=rm_q;
        assign div_rsp_ready={LANES{state==ARITH}};
        for(genvar l=0;l<LANES;l++)begin:g_lane
            assign ret_valid[l]=loc_ret_valid[l]||div_rsp_valid[l];
            assign ret_result[l]=div_rsp_valid[l] ? div_rsp_result[l] : loc_result[l];
            assign ret_flags[l]=div_rsp_valid[l] ? div_rsp_flags[l] : loc_flags[l];
            assign ret_illegal[l]=div_rsp_valid[l] ? div_rsp_illegal[l] : loc_ret_illegal[l];
        end
`ifndef SYNTHESIS
        initial if(FP64_DIVSQRT_UNITS!=0)$fatal(1,"Shared FP64 DIV/SQRT needs no local DIV/SQRT unit");
        always_ff @(posedge clk)if(rst_n)begin
            assert(!(|(div_rsp_valid&loc_ret_valid)))else $fatal(1,"FP64 lane with a local and a pool response");
            if(state!=ARITH)assert(div_rsp_valid=='0)else $fatal(1,"FP64 pool response outside ARITH");
        end
`endif
    end else begin:g_local_divsqrt
        assign loc_valid=req_valid;assign req_ready=loc_ready;
        assign ret_valid=loc_ret_valid;assign ret_result=loc_result;
        assign ret_flags=loc_flags;assign ret_illegal=loc_ret_illegal;
        assign div_valid='0;assign div_op='0;assign div_a='0;assign div_b='0;assign div_rm='0;
        assign div_rsp_ready='0;
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE;
            active_q<='0;sent_q<='0;received_q<='0;op_q<='0;a_q<='0;b_q<='0;c_q<='0;
            rm_q<='0;signed_q<='0;result<='0;flags<='0;fault<='0;
        end else begin
            if(state==IDLE && start) begin
                active_q<=mask; sent_q<='0;received_q<='0;fault<='0;flags<='0;result<='0;
                rm_q<=rm;b_q<=b;c_q<=c;
                state<=ARITH;
                for(int l=0;l<LANES;l++) begin
                    op_q[l]<=dec.fp64_op;signed_q[l]<=!dec.fp64_unsigned;
                    a_q[l]<=dec.fp64_op==FP64_FROM_INT ? {32'b0,x[l*32+:32]} : a[l*64+:64];
                    // FCVT.D.S consumes the single in the source word (every word counts as NaN-boxed).
                    if(dec.fp64_op==FP64_FROM_F32)
                        a_q[l]<={32'b0,a[l*64+:32]};
                end
                if(mask=='0)state<=DONE;
            end
            if(state==ARITH) begin
                sent_q<=sent_q|(req_valid&req_ready);
                received_q<=received_q|ret_valid;
                for(int l=0;l<LANES;l++)if(ret_valid[l]) begin
                    result[l*64+:64]<=ret_result[l];
                    flags[l*5+:5]<=ret_flags[l];fault[l]<=ret_illegal[l];
                end
                if(((received_q|ret_valid)&active_q)==active_q)state<=DONE;
            end
            if(state==DONE && finish)state<=IDLE;
        end
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk)if(rst_n&&start)
        assert(!dec.fp64_load&&!dec.fp64_store)else $fatal(1,"GPU FP64 engine: FLD/FSD belong to the memory admission unit");
`endif
endmodule
