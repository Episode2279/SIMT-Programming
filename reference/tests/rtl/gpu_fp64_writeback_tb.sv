/* verilator lint_off PINMISSING */
// Exact-cycle response injection into the real core writeback arbitration.
// Full-core programs exercise request/response history separately. FP64 register pairs: a D result with a
// double destination is a pair write (o_cluster_rf_wb_pair, upper word to rd|1); any other FP write is one
// word (the upper half of the channel data is then unused).
module Gpu_fp64_writeback_tb;
    import Gpu_types::*;
    logic clk=0,rst=1;
    gpu_decode_t instruction;
    logic execute=0,load_fire=0,fp_fire=0;
    Gpu_partitionCore #(.SLICE_COUNT(2),.ENABLE_FP64(1),.FP64_FMA_UNITS(1),
        .ISSUE_SLOTS(1),.EXTERNAL_MEM(1))dut(
        .i_clk(clk),.i_rst(rst),.i_fetch_req_ready(1'b1));
    initial begin
        #1;rst=0;
        force dut.dec=instruction;
        force dut.execute_fire=execute;
        force dut.fetch_rsp_valid=1;
        force dut.rf_operands_ready=1;
        force dut.load_policy_block=0;
        force dut.rf_wb_ready=1;
        force dut.d_done=1;
        force dut.group_mask_q=4'b1111;
        force dut.group_warp_q=0;
        force dut.d_fault=0;
        force dut.d_result={4{64'h0123456789abcdef}};
        force dut.lsu_load_x_fire=load_fire;
        force dut.lsu_load_f_fire=0;
        force dut.lsu_rsp_mask=4'b1010;
        force dut.lsu_rsp_fault_mask=0;
        force dut.lsu_rsp_warp=1;
        force dut.lsu_rsp_rd=17;
        force dut.lsu_rsp_data=128'h112233445566778899aabbccddeeff00;
        force dut.mul_rsp_fire=0;
        force dut.convert_rsp_fire=0;
        force dut.collective_rsp_fire=0;
        force dut.im_wb_fire=0;
        force dut.fp_rsp_fire=fp_fire;
        force dut.fp_rsp_mask=4'b0101;
        force dut.fp_rsp_warp=1;
        force dut.fp_rsp_rd=18;
        force dut.fp_rsp_results={4{32'h40000000}};
        instruction='0;instruction.legal=1;instruction.fp64=1;instruction.write_f=1;instruction.rd=3;
        execute=1;load_fire=1;
        #1;
        assert(dut.instruction_ready)else $fatal(1,"Independent XRF/FRF completions were blocked");
        assert(dut.x_wb_mask==4'b1010&&dut.x_wb_warp==1&&dut.x_wb_rd==17&&
               dut.x_wb_data==128'h112233445566778899aabbccddeeff00)
            else $fatal(1,"FP64 FP completion overwrote ordinary integer load writeback");
        assert(dut.f_wb_mask==4'b1111&&dut.f_full_wb=={4{64'h0123456789abcdef}}&&dut.o_cluster_rf_wb_pair)
            else $fatal(1,"FP64 pair result missing beside integer load");
        instruction.write_f=0;instruction.write_x=1;execute=0;
        #1;
        assert(!dut.instruction_ready)else $fatal(1,"FP64 integer completion did not wait for XRF owner");
        assert(dut.x_wb_mask==4'b1010&&dut.x_wb_rd==17)
            else $fatal(1,"Ordinary load lost while FP64 integer completion waited");
        load_fire=0;execute=1;fp_fire=1;
        #1;
        assert(dut.instruction_ready&&dut.x_wb_mask==4'b1111&&dut.x_wb_rd==3&&
               dut.x_wb_data=={4{32'h89abcdef}})else $fatal(1,"FP64 integer result was not written");
        assert(dut.f_wb_mask==4'b0101&&dut.f_wb_warp==1&&dut.f_wb_rd==18&&!dut.o_cluster_rf_wb_pair&&
               dut.f_wb_data=={4{32'h40000000}})
            else $fatal(1,"FP64 integer completion overwrote the ordinary FP result or made it a pair write");
        instruction.write_f=1;instruction.write_x=0;execute=0;
        #1;
        assert(!dut.instruction_ready&&dut.f_wb_mask==4'b0101&&dut.f_wb_rd==18)
            else $fatal(1,"Two result-channel writers were not arbitrated");
        $display("PASS GPU FP64 exact-cycle writeback arbitration: 4 completion combinations");
        $finish;
    end
endmodule
