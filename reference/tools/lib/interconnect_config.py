"""Networks and bank mappings of the common interconnect library (rtl-common/interconnect/README.md).

One registry for the register-file fabric and the data cache: a network or mapping is a name here plus its
RTL implementation. rf_network_config(c) validates the optional RF keys of experiment.json and rejects
combinations whose banks some ingress could not reach (static legality, derived from each core's
ingress numbering and physical register layout; the fabric's reachability assertions remain the
simulation backstop). rf_network_params() encodes them as integer core parameters.
"""

# RTL encodings (CommonNetCrossbar CONNECTIVITY for the single-stage networks).
NETWORKS = {"crossbar": 0, "grouped": 1, "local": 2}
# M0: bank = word address mod banks (each core's own layout). M1 (GPU and RVV): M0 with the bank indices and fabric
# ports renumbered lane-major (GPU-RTL/backend/GpuCommonFpRf.sv and RVV-RTL/exe/vector/RvvCommonVrf.sv BANK_MAPPING);
# same words per bank, same conflicts.
MAPPINGS = {"M0": 0, "M1": 1}
RF_DEFAULTS = {"read_network": "crossbar", "write_network": "crossbar", "network_groups": 1, "mapping": "M0"}
RF_KEYS = tuple(RF_DEFAULTS)


def _choice(value, choices, name):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)} (implemented); got {value!r}")


# The GPU's FP register-file fabric as GpuPartitionedCore instantiates GpuCommonFpRf: 4 lanes per partition, both
# write channels (SPLIT_WRITES 1: results and FP load data), BEATS = WARP_SLICES (default 1).
GPU_PARTITION_LANES = 4
GPU_WRITE_CHANNELS = 2


def _gpu_fabric(p, banks, mapping, beats):
    """The fabric clients of the GPU's FP register file, by fabric port, each with the set of banks it must reach:
    (read clients, write clients). The port order and bank numbering of GPU-RTL/backend/GpuCommonFpRf.sv:
      - reads: q*ITEMS + i for item i of partition q (physical lane 4q + i % 4; ITEMS = 12*BEATS), then one
        store-read port per physical lane L (P*ITEMS/4 + L);
      - writes: channel*P + L (the result channel, then the FP-load channel);
      - M0: the words of lane L are in the banks (k*P + L) % B, k any register and warp;
      - M1 (fabric_read_port, fabric_write_port, fabric_address): lane L's read ports L*(ITEMS/4 + 1) + m, its
        write ports L*2 + channel, and M0 bank b renumbered (b % P)*(B/P) + b // P."""
    lanes, items = GPU_PARTITION_LANES, 3 * GPU_PARTITION_LANES * beats
    partitions, per_lane, lane_banks = p // lanes, items // lanes + 1, max(banks // p, 1)

    def needed(lane):
        m0 = {(k * p + lane) % banks for k in range(banks)}
        return m0 if mapping == "M0" else {(b % p) * lane_banks + b // p for b in m0}

    reads, writes = {}, {}
    for q in range(partitions):
        for i in range(items):
            lane = q * lanes + i % lanes
            reads[q * items + i if mapping == "M0" else lane * per_lane + i // lanes] = needed(lane)
    for lane in range(p):
        reads[partitions * items + lane if mapping == "M0" else lane * per_lane + items // lanes] = needed(lane)
    for channel in range(GPU_WRITE_CHANNELS):
        for lane in range(p):
            writes[channel * p + lane if mapping == "M0" else lane * GPU_WRITE_CHANNELS + channel] = needed(lane)
    return [reads[port] for port in range(len(reads))], [writes[port] for port in range(len(writes))]


def _connected(network, client, bank, clients, banks, groups):
    """rtl-common/interconnect/CommonNetCrossbar.sv CONNECTIVITY: whether client may reach bank."""
    if network == "crossbar":
        return True
    if network == "grouped":
        return client // (clients // groups) == bank // (banks // groups)
    return client % banks == bank


def _reachable(core, p, banks, network, groups, direction, mapping="M0", beats=1):
    """Why `network` cannot serve `core` at P lanes and B banks under the mapping (None if it can).

    RVV: ingress s*P+lane (reads; source-major) and lane (writes) always access bank lane % B when B | P.
    GPU: every fabric port against every bank it may need (_gpu_fabric), with the RTL connectivity (_connected).
    Carillon: collectors are allocated dynamically, so any ingress may need any bank.
    """
    if mapping == "M1" and core not in ("gpu", "rvv"):
        return f"M1 is the GPU's and the RVV core's lane-major mapping; {core} has no such renumbering"
    if mapping == "M1" and banks % p:
        return f"M1 needs banks a multiple of P (each lane owns banks/P contiguous banks); B={banks}, P={p}"
    if network == "crossbar":
        return None
    if core == "gpu":
        clients = _gpu_fabric(p, banks, mapping, beats)[0 if direction == "read" else 1]
        if network == "grouped" and len(clients) % groups:
            return f"GPU grouped needs groups dividing the {len(clients)} {direction} ports; groups={groups}"
        if network == "local" and len(clients) < banks:
            return f"GPU local needs at least B {direction} ports; {len(clients)} ports, B={banks}"
        for port, needed in enumerate(clients):
            missing = sorted(b for b in needed if not _connected(network, port, b, len(clients), banks, groups))
            if missing:
                return (f"{direction} port {port} of {len(clients)} must reach banks {sorted(needed)} under {mapping} "
                        f"and cannot reach {missing}" + (" (M1, the lane-major renumbering, makes lane groups)"
                                                         if mapping == "M0" else ""))
        return None
    if core == "rvv" and mapping == "M1":
        if network == "grouped":
            return None if p % groups == 0 else (f"RVV grouped under M1 needs groups dividing P (lane groups); "
                                                 f"P={p}, groups={groups}")
        return "RVV local under M1 is grouped with groups = P"
    if core == "rvv":
        if network == "local":
            return None if p % banks == 0 else f"RVV local needs B | P (lane % B fixed per ingress); B={banks}, P={p}"
        return "RVV grouped is unreachable: ingresses are source-major while banks follow lanes"
    return f"Carillon {network} needs bank-aware collector allocation (not implemented)"


def rf_network_config(c):
    """Validated RF network keys with defaults; raises on unknown names or unreachable banks."""
    rf = c["rf"]
    out = {key: rf.get(key, default) for key, default in RF_DEFAULTS.items()}
    for side in ("read_network", "write_network"):
        _choice(out[side], NETWORKS, f"rf.{side}")
    _choice(out["mapping"], MAPPINGS, "rf.mapping")
    groups, banks, p = out["network_groups"], rf["banks"], c["physical_lanes"]
    if type(groups) is not int or groups < 1 or banks % groups:
        raise ValueError("rf.network_groups must be a positive integer dividing rf.banks")
    if groups != 1 and "grouped" not in (out["read_network"], out["write_network"]):
        raise ValueError("rf.network_groups applies only to a grouped network")
    # (M1 is a renumbering, not a row-dependent mapping: every network legal under it is checked below.)
    for core in c["architectures"]:
        for side in ("read_network", "write_network"):
            reason = _reachable(core, p, banks, out[side], groups, side.split("_")[0], out["mapping"],
                                c.get("core_overrides", {}).get("gpu", {}).get("WARP_SLICES", 1))
            if reason:
                raise ValueError(f"rf.{side}={out[side]} is not legal for {core}: {reason}")
    return out


def rf_network_params(c):
    """Integer core parameters, only for keys the config sets (absent keys keep the RTL defaults)."""
    if not any(key in c["rf"] for key in RF_KEYS):
        return {}
    cfg = rf_network_config(c)
    # RF_BANK_MAPPING joins these with the mapping RTL (interconnect_design.md §6, step 4); only M0 exists now.
    params = {"RF_READ_NETWORK": NETWORKS[cfg["read_network"]], "RF_WRITE_NETWORK": NETWORKS[cfg["write_network"]],
              "RF_NETWORK_GROUPS": cfg["network_groups"]}
    if cfg["mapping"] != "M0":
        # Only the GPU and the RVV core have the parameter (validated above: M1 is rejected for Carillon).
        params["RF_BANK_MAPPING"] = MAPPINGS[cfg["mapping"]]
    return params
