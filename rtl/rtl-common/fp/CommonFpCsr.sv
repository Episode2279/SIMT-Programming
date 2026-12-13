/* verilator lint_off DECLFILENAME */
// One architectural thread's FP environment. Pending counts are ordering
// metadata, NOT completion capacity. An issue is counted even when rd=x0.
module Common_fpCsr #(
    parameter int COUNT_W=7
) (
    input logic i_clk, i_rst,
    input logic i_issue,
    input logic [3:0] i_retire_count,
    input logic [4:0] i_retire_flags,
    input logic i_csr_fire,
    input logic [11:0] i_csr_addr,
    input logic [1:0] i_csr_op,
    input logic [31:0] i_csr_value,
    output logic [2:0] o_frm,
    output logic [4:0] o_fflags,
    output logic o_pending
);
    logic [COUNT_W-1:0] pending_q;
    logic [7:0] env_q, env_d;
    logic [7:0] mask, operand;
    assign o_frm=env_q[7:5];
    assign o_fflags=env_q[4:0];
    assign o_pending=pending_q!='0;
    always_comb begin
        env_d=env_q | {3'b0,i_retire_flags};
        mask='0; operand='0;
        case(i_csr_addr)
            12'h001: begin mask=8'h1f; operand={3'b0,i_csr_value[4:0]}; end
            12'h002: begin mask=8'he0; operand={i_csr_value[2:0],5'b0}; end
            12'h003: begin mask=8'hff; operand=i_csr_value[7:0]; end
            default: ;
        endcase
        if(i_csr_fire) case(i_csr_op)
            1: env_d=(env_d & ~mask) | (operand & mask);
            2: env_d=env_d | (operand & mask);
            3: env_d=env_d & ~(operand & mask);
            default: ;
        endcase
    end
    always_ff @(posedge i_clk or negedge i_rst) begin
        if(!i_rst) begin pending_q<='0; env_q<='0; end
        else begin
            pending_q<=pending_q + COUNT_W'(i_issue) - COUNT_W'(i_retire_count);
            env_q<=env_d;
`ifndef SYNTHESIS
            assert(int'(pending_q)+int'(i_issue)>=int'(i_retire_count))
                else $fatal(1,"FP CSR retirement without issue");
            assert(!i_csr_fire || !o_pending)
                else $fatal(1,"FP CSR overtook unfinished arithmetic");
            assert(!(&pending_q) || !i_issue || i_retire_count!=0)
                else $fatal(1,"FP CSR pending counter overflow");
`endif
        end
    end
endmodule
