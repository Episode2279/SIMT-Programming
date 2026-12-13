/* verilator lint_off DECLFILENAME */
// Shared numerical completion storage and admission ledger.
// A credit is reserved before launching non-backpressurable arithmetic and
// released only when the registered result is consumed. Pipeline + FIFO <= K.
// One completion packet per cycle; adapters must arbitrate launch collisions.
// Reset is the only cancellation mechanism: it flushes the entire owner domain.
module Common_computeQueue #(
    parameter int LANES=4, K=4, TAG_W=1,
    parameter int COUNT_W=$clog2(K+1)
) (
    input logic i_clk, i_rst,
    input logic i_reserve,
    output logic o_reserve_ready,
    input logic i_finish,
    input logic [TAG_W-1:0] i_tag,
    input logic [LANES*32-1:0] i_results,
    input logic [LANES*5-1:0] i_flags,
    output logic o_valid,
    input logic i_ready,
    output logic [TAG_W-1:0] o_tag,
    output logic [LANES*32-1:0] o_results,
    output logic [LANES*5-1:0] o_flags,
    output logic [COUNT_W-1:0] o_outstanding
);
    localparam int PTR_W=K>1?$clog2(K):1;
    logic [PTR_W-1:0] head_q,tail_q;
    logic [COUNT_W-1:0] used_q;
    logic [TAG_W-1:0] tags [0:K-1];
    logic [LANES*32-1:0] results [0:K-1];
    logic [LANES*5-1:0] flags [0:K-1];
    wire pop=o_valid && i_ready;
    assign o_valid=used_q!=0;
    assign o_reserve_ready=o_outstanding<COUNT_W'(K) || pop;
    assign o_tag=tags[head_q];
    assign o_results=results[head_q];
    assign o_flags=flags[head_q];
    function automatic logic [PTR_W-1:0] step(input logic [PTR_W-1:0] p);
        return int'(p)==K-1 ? '0 : p+PTR_W'(1);
    endfunction
    initial if(K<1 || LANES<1) $fatal(1,"Completion queue requires positive dimensions");
    always_ff @(posedge i_clk or negedge i_rst) begin
        if(!i_rst) begin
            head_q<='0; tail_q<='0; used_q<='0; o_outstanding<='0;
            for(int n=0;n<K;n++) begin tags[n]<='0; results[n]<='0; flags[n]<='0; end
        end else begin
            o_outstanding<=o_outstanding+COUNT_W'(i_reserve)-COUNT_W'(pop);
            used_q<=used_q+COUNT_W'(i_finish)-COUNT_W'(pop);
            if(i_finish) begin
                tags[tail_q]<=i_tag; results[tail_q]<=i_results; flags[tail_q]<=i_flags;
                tail_q<=step(tail_q);
            end
            if(pop) head_q<=step(head_q);
`ifndef SYNTHESIS
            assert(!i_reserve || o_reserve_ready) else $fatal(1,"Compute admission without credit");
            assert(!i_finish || int'(used_q)<K || pop) else $fatal(1,"Completion overflow");
            assert(int'(o_outstanding)+int'(i_reserve)>=int'(used_q)+int'(i_finish))
                else $fatal(1,"Completion without reservation");
            assert(used_q<=o_outstanding) else $fatal(1,"Completion accounting underflow");
`endif
        end
    end
endmodule
