// Single-stage network of the common interconnect library (rtl-common/interconnect/README.md)
// between CLIENTS client ports and BANKS banks, in either direction:
//   DIRECTION 0 (requests):  sources = clients, destinations = banks.
//   DIRECTION 1 (responses): sources = bank ports (bank*BANK_PORTS+port), destinations = clients.
// Each source offers at most one item per cycle (valid, destination, payload). Destination d sees one
// candidate link per connected source (link index = source index) and grants links through dst_ready;
// grants return combinationally as src_ready. The network never blocks by itself: contention is resolved
// by the destination's allocator. Payloads carry whatever the destination needs.
// CONNECTIVITY (client c, bank b): 0 crossbar (all), 1 grouped (contiguous client and bank groups),
// 2 local (c % BANKS == b). An unreachable offer is never granted; the caller asserts reachability on
// its clock, so it is a simulation error rather than a silent wait.
module CommonNetCrossbar #(
    parameter int CLIENTS = 8,
    parameter int BANKS = 8,
    parameter int BANK_PORTS = 1,
    parameter int DIRECTION = 0,
    parameter int PAYLOAD_BITS = 8,
    parameter int CONNECTIVITY = 0,
    parameter int GROUPS = 1,
    localparam int SOURCES = DIRECTION == 0 ? CLIENTS : BANKS * BANK_PORTS,
    localparam int DESTS = DIRECTION == 0 ? BANKS : CLIENTS,
    localparam int DEST_BITS = (DESTS > 1) ? $clog2(DESTS) : 1,
    localparam int LINKS = SOURCES
) (
    input logic [SOURCES-1:0] src_valid,
    input logic [SOURCES-1:0][DEST_BITS-1:0] src_dest,
    input logic [SOURCES-1:0][PAYLOAD_BITS-1:0] src_payload,
    output logic [SOURCES-1:0] src_ready,
    output logic [DESTS-1:0][LINKS-1:0] dst_valid,
    output logic [DESTS-1:0][LINKS-1:0][PAYLOAD_BITS-1:0] dst_payload,
    input logic [DESTS-1:0][LINKS-1:0] dst_ready
);
    function automatic bit connected(input int client, bank);
        case (CONNECTIVITY)
            0: return 1'b1;
            1: return (client / (CLIENTS/GROUPS)) == (bank / (BANKS/GROUPS));
            2: return (client % BANKS) == bank;
            default: return 1'b0;
        endcase
    endfunction
    function automatic bit linked(input int source, dest);
        return DIRECTION == 0 ? connected(source, dest) : connected(dest, source / BANK_PORTS);
    endfunction

    for (genvar d = 0; d < DESTS; d++) begin : g_dest
        for (genvar s = 0; s < SOURCES; s++) begin : g_link
            if (linked(s, d)) begin : g_present
                assign dst_valid[d][s] = src_valid[s] && int'(src_dest[s]) == d;
                assign dst_payload[d][s] = src_payload[s];
            end else begin : g_absent
                assign dst_valid[d][s] = 1'b0;
                assign dst_payload[d][s] = '0;
            end
        end
    end
    always_comb begin
        src_ready = '0;
        for (int d = 0; d < DESTS; d++) src_ready |= dst_valid[d] & dst_ready[d];
    end

    initial begin
        if (CLIENTS < 1 || BANKS < 1 || BANK_PORTS < 1 || PAYLOAD_BITS < 1 || DIRECTION < 0 || DIRECTION > 1)
            $fatal(1, "Invalid crossbar dimensions");
        if (CONNECTIVITY < 0 || CONNECTIVITY > 2 || GROUPS < 1 ||
            (CONNECTIVITY == 1 && (BANKS % GROUPS != 0 || CLIENTS % GROUPS != 0)))
            $fatal(1, "Invalid crossbar connectivity");
        if (CONNECTIVITY == 2 && CLIENTS < BANKS)
            $fatal(1, "Local connectivity requires coverage of all banks");
    end
endmodule
