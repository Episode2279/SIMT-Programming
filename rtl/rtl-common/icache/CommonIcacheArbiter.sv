// Fetch arbiter of one instruction-cache instance (rtl-common/icache/README.md): PORTS line requests
// onto BANKS line-interleaved banks (bank = line % BANKS), one lookup per bank per cycle.
//
// A request is eligible when its line has no outstanding miss in its bank (such a request waits
// for the fill without using the bank) and its bank is not writing a fill this cycle. Each bank
// looks up the line of its first eligible port in round-robin order from the bank's pointer; the
// pointer then moves past that winner. With MERGE, every eligible port asking for the winner's
// line is granted by the same lookup and receives the same response (broadcast); without MERGE
// only the winner is. A granted port is accepted (ready) if the lookup hits; on a miss the bank
// allocates an MSHR and the port waits. Requests are evaluated afresh every cycle (they need not
// be held), and a port that is not accepted simply stalls.
module CommonIcacheArbiter #(
    parameter int PORTS = 1,
    parameter int BANKS = 1,
    parameter int LW = 11,
    parameter int MSHRS = 2,
    parameter bit MERGE = 1'b1,
    localparam int B_W = (BANKS > 1) ? $clog2(BANKS) : 1,
    localparam int P_W = (PORTS > 1) ? $clog2(PORTS) : 1
) (
    input logic clk,
    input logic rst_n,
    input logic [PORTS-1:0] req_valid,
    input logic [PORTS-1:0][LW-1:0] req_line,
    output logic [PORTS-1:0] req_ready,
    output logic [PORTS-1:0][B_W-1:0] req_bank,
    input logic [BANKS-1:0] bank_busy,
    input logic [BANKS-1:0][MSHRS-1:0] bank_m_valid,
    input logic [BANKS-1:0][MSHRS-1:0][LW-1:0] bank_m_line,
    output logic [BANKS-1:0] lookup_valid,
    output logic [BANKS-1:0][LW-1:0] lookup_line,
    input logic [BANKS-1:0] lookup_hit,
    // Per port, one-hot when the port requests and is not accepted, except merged (granted by
    // another port's hit) and miss (granted, lookup missed): merged, conflict (the bank looked up
    // a different line), same_line (the same line for another port, MERGE off), pending
    // (outstanding miss), busy (fill write), miss.
    output logic [PORTS-1:0] ev_merged,
    output logic [PORTS-1:0] ev_conflict,
    output logic [PORTS-1:0] ev_same_line,
    output logic [PORTS-1:0] ev_pending,
    output logic [PORTS-1:0] ev_busy,
    output logic [PORTS-1:0] ev_miss
);
    logic [BANKS-1:0][P_W-1:0] rr_q, winner;
    logic [PORTS-1:0] pending, eligible, grant;

    always_comb begin
        for (int s = 0; s < PORTS; s++) begin
            req_bank[s] = (BANKS > 1) ? B_W'(req_line[s] % LW'(BANKS)) : '0;
            pending[s] = 1'b0;
            for (int m = 0; m < MSHRS; m++)
                if (bank_m_valid[req_bank[s]][m] && bank_m_line[req_bank[s]][m] == req_line[s]) pending[s] = 1'b1;
            eligible[s] = req_valid[s] && !pending[s] && !bank_busy[req_bank[s]];
        end
        for (int b = 0; b < BANKS; b++) begin
            lookup_valid[b] = 1'b0;
            winner[b] = '0;
            // Highest priority last: the first eligible port at or after the pointer wins.
            for (int k = PORTS - 1; k >= 0; k--) begin
                int s;
                s = (int'(rr_q[b]) + k) % PORTS;
                if (eligible[s] && int'(req_bank[s]) == b) begin
                    lookup_valid[b] = 1'b1;
                    winner[b] = P_W'(s);
                end
            end
            lookup_line[b] = req_line[winner[b]];
        end
    end
    always_comb begin
        for (int s = 0; s < PORTS; s++) begin
            logic same;
            same = req_line[s] == lookup_line[req_bank[s]];
            grant[s] = eligible[s] && lookup_valid[req_bank[s]] &&
                       (int'(winner[req_bank[s]]) == s || (MERGE && same));
            req_ready[s] = grant[s] && lookup_hit[req_bank[s]];
            ev_merged[s] = req_ready[s] && int'(winner[req_bank[s]]) != s;
            ev_miss[s] = grant[s] && !lookup_hit[req_bank[s]];
            ev_conflict[s] = eligible[s] && !grant[s] && !same;
            ev_same_line[s] = eligible[s] && !grant[s] && same;
            ev_pending[s] = req_valid[s] && pending[s];
            ev_busy[s] = req_valid[s] && !pending[s] && bank_busy[req_bank[s]];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) rr_q <= '0;
        else for (int b = 0; b < BANKS; b++)
            if (lookup_valid[b]) rr_q[b] <= P_W'((int'(winner[b]) + 1) % PORTS);
    end
endmodule
