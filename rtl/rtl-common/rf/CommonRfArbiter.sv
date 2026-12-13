// Multi-grant round-robin arbiter. Enabled grants are consumed this cycle.
// The cursor moves past the last request granted in the cycle.
module CommonRfArbiter #(
    parameter int INPUTS = 8,
    parameter int GRANTS = 3,
    localparam int IW = (INPUTS > 1) ? $clog2(INPUTS) : 1
) (
    input logic clk, rst_n,
    input logic [INPUTS-1:0] request,
    input logic [GRANTS-1:0] enable,
    output logic [GRANTS-1:0][INPUTS-1:0] grant
);
    logic [IW-1:0] next_q, next_d;
    logic [INPUTS-1:0] used;
    // Candidate k: the (k+1)-th request in rotation order from the cursor (one-hot,
    // or zero when there are fewer requests). Rotation order is one ascending
    // sequence of 2*INPUTS positions: the requests at or after the cursor, then
    // those before it. A prefix network counts the requests up to every position
    // as a thermometer that saturates at GRANTS, and a position holds candidate k
    // when exactly k requests precede it: ceil(log2(2*INPUTS)) stages for all
    // candidates together, instead of one selection after the other.
    localparam int POSITIONS = 2*INPUTS;
    function automatic logic [GRANTS-1:0][INPUTS-1:0] ranked(
        input logic [INPUTS-1:0] requests, input logic [IW-1:0] cursor);
        logic [POSITIONS-1:0] ordered;
        // count[i][j]: more than j requests among the positions counted into i.
        logic [POSITIONS-1:0][GRANTS-1:0] count;
        logic [GRANTS-1:0] upper, lower, joined;
        logic [GRANTS:0] preceding;
        logic [IW-1:0] normalized;
        normalized = cursor;
        if ({1'b0,cursor} >= (IW+1)'(INPUTS))
            normalized = IW'({1'b0,cursor} - (IW+1)'(INPUTS));
        for (int p = 0; p < INPUTS; p++) begin
            ordered[p] = requests[p] && IW'(p) >= normalized;
            ordered[INPUTS+p] = requests[p] && !(IW'(p) >= normalized);
        end
        for (int i = 0; i < POSITIONS; i++) count[i] = GRANTS'(ordered[i]);
        // Every position in the upper half of a block of 2*step positions adds the
        // total of the lower half (its last position, complete after the earlier stages).
        for (int step = 1; step < POSITIONS; step *= 2)
            for (int i = 0; i < POSITIONS; i++)
                if ((i / step) % 2 == 1) begin
                    upper = count[i];
                    lower = count[(i/step)*step - 1];
                    for (int j = 0; j < GRANTS; j++) begin
                        joined[j] = upper[j] | lower[j];
                        for (int a = 0; a < j; a++) joined[j] |= upper[a] & lower[j-a-1];
                    end
                    count[i] = joined;
                end
        ranked = '0;
        for (int i = 0; i < POSITIONS; i++) begin
            // preceding[k]: at least k requests before position i.
            preceding = (i == 0) ? (GRANTS+1)'(1) : {count[i-1], 1'b1};
            for (int k = 0; k < GRANTS; k++)
                if (ordered[i] && preceding[k] && !preceding[k+1]) ranked[k][i % INPUTS] = 1'b1;
        end
    endfunction
    always_comb begin
        grant = '0;
        used = '0;
        next_d = next_q;
        if (IW <= 30) begin : prefix_selection
            // The enabled grant ports take the requests in rotation order: the
            // k-th enabled port gets the k-th request. The candidates by rank and
            // their successors depend on the requests alone; the enables only
            // select among them, so a late enable passes no selection network.
            logic [GRANTS-1:0][INPUTS-1:0] candidate;
            logic [GRANTS-1:0][IW-1:0] successor;
            logic [GRANTS-1:0] rank;
            candidate = ranked(request, next_q);
            for (int k = 0; k < GRANTS; k++) begin
                successor[k] = '0;
                for (int p = 0; p < INPUTS; p++)
                    successor[k] |= {IW{candidate[k][p]}} & IW'((p+1)%INPUTS);
            end
            // rank[k]: k enabled grant ports below this one (one-hot).
            rank = GRANTS'(1);
            for (int g = 0; g < GRANTS; g++) begin
                for (int k = 0; k <= g; k++) begin
                    grant[g] |= {INPUTS{enable[g] && rank[k]}} & candidate[k];
                    if (enable[g] && rank[k] && (|candidate[k])) next_d = successor[k];
                end
                if (enable[g]) rank = rank << 1;
            end
        end else begin : legacy_pointer_domain
            for (int g = 0; g < GRANTS; g++) begin
                for (int off = 0; off < INPUTS; off++) begin
                    // Retain signed-int overflow semantics for impractically large
                    // parameterizations outside the bounded unsigned proof domain.
                    if (enable[g] && !(|grant[g]) &&
                        request[(int'(next_q)+off)%INPUTS] &&
                        !used[(int'(next_q)+off)%INPUTS]) begin
                        grant[g][(int'(next_q)+off)%INPUTS] = 1'b1;
                        used[(int'(next_q)+off)%INPUTS] = 1'b1;
                        next_d = IW'((int'(next_q)+off+1)%INPUTS);
                    end
                end
            end
        end
    end
    always_ff @(posedge clk) begin
        if (!rst_n) next_q <= '0;
        else next_q <= next_d;
    end
    initial begin
        if (INPUTS < 1 || GRANTS < 1) $fatal(1, "RF arbiter dimensions must be positive");
    end
endmodule
