#!/usr/bin/env python3
"""Validate common RF physical resources. Does not choose architecture mappings.

Generate parameter records and an SV package in a fresh directory. The emitted
Verilator argument list targets CommonRfSubsystem, not an architecture core.
"""

# Support direct CLI execution and relocated source snapshots.
if __package__ in (None, ""):
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath
    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path

from tools.lib import experiment_config

ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    'schema_version', 'data_bits', 'word_bits', 'banks', 'read_ports_per_bank',
    'write_ports_per_bank', 'read_request_ports', 'write_request_ports',
    'items_per_group', 'collector_slots', 'writeback_depth_per_port',
    'metadata_bits', 'topology', 'groups', 'bank_read_latency',
    'reset_storage', 'measure_enable',
}
TOPOLOGIES = {'full': 0, 'grouped': 1, 'local': 2}


def validate(config):
    c = dict(config)
    if set(c) != FIELDS:
        raise ValueError(f'Unexpected/missing configuration keys: {set(c) ^ FIELDS}')
    for key in FIELDS - {'topology', 'reset_storage', 'measure_enable'}:
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('reset_storage', 'measure_enable'):
        if type(c[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if c['schema_version'] != 1 or c['word_bits'] != 32:
        raise ValueError('Only schema 1 and 32-bit words are implemented')
    if c['bank_read_latency'] != 1:
        raise ValueError('Only one-cycle bank reads are implemented')
    b = c['banks']
    if b & (b - 1):
        raise ValueError('Bank count must be a power of two')
    if c['data_bits'] % (b * c['word_bits']):
        raise ValueError('Capacity must divide exactly into complete bank words')
    if c['topology'] not in TOPOLOGIES:
        raise ValueError('Unknown topology')
    if c['topology'] == 'grouped':
        if any(c[k] % c['groups'] for k in ('banks', 'read_request_ports', 'write_request_ports')):
            raise ValueError('Grouped topology requires divisible bank and ingress counts')
    elif c['groups'] != 1:
        raise ValueError('groups must be 1 outside grouped topology')
    if c['topology'] == 'local' and min(c['read_request_ports'], c['write_request_ports']) < b:
        raise ValueError('Local topology must expose an ingress for every bank')
    return c


def parameters(config):
    c = validate(config)
    return dict(TOTAL_WORDS=c['data_bits']//c['word_bits'], BANKS=c['banks'],
                BANK_READ_PORTS=c['read_ports_per_bank'], BANK_WRITE_PORTS=c['write_ports_per_bank'],
                READ_PORTS=c['read_request_ports'],
                WRITE_PORTS=c['write_request_ports'], ITEMS=c['items_per_group'],
                COLLECTOR_SLOTS=c['collector_slots'], WB_DEPTH=c['writeback_depth_per_port'],
                META_BITS=c['metadata_bits'], TOPOLOGY=TOPOLOGIES[c['topology']], GROUPS=c['groups'],
                RESET_STORAGE=int(c['reset_storage']), MEASURE_ENABLE=int(c['measure_enable']))


def resource_summary(config):
    """Capacity is independent of bandwidth; low-port configurations serialize.

    Every accepted group reserves its own item slots, including not-yet-issued
    and in-flight reads. This data budget excludes tags, control and writeback.
    """
    c = validate(config)
    return dict(bank_depth=c['data_bits']//(c['word_bits']*c['banks']),
                physical_read_ports=c['banks']*c['read_ports_per_bank'],
                physical_write_ports=c['banks']*c['write_ports_per_bank'],
                physical_read_response_slots=c['banks']*c['read_ports_per_bank'],
                collector_reserved_words=c['collector_slots']*c['items_per_group'],
                collector_operand_data_bits=c['collector_slots']*c['items_per_group']*c['word_bits'],
                read_peak_can_cover_ingresses=c['banks']*c['read_ports_per_bank'] >= c['read_request_ports'],
                write_peak_can_cover_ingresses=c['banks']*c['write_ports_per_bank'] >= c['write_request_ports'])


def connections(config, direction):
    c = validate(config)
    if direction not in ('read', 'write'):
        raise ValueError('direction must be read or write')
    ports = c[direction + '_request_ports']
    banks = c['banks']
    return [[c['topology'] == 'full' or
             (c['topology'] == 'local' and p % banks == b) or
             (c['topology'] == 'grouped' and p//(ports//c['groups']) == b//(banks//c['groups']))
             for b in range(banks)] for p in range(ports)]


def verilator_args(params):
    return [f"-G{k}=1'b{v}" if k in ('RESET_STORAGE', 'MEASURE_ENABLE') else f'-G{k}={v}'
            for k, v in params.items()]


def check_item_addresses(config, addresses, mask=None):
    """Check one physical group. Does NOT claim logical mapping injectivity."""
    c = validate(config)
    if len(addresses) != c['items_per_group']:
        raise ValueError('Wrong operand item count')
    if mask is None:
        mask = [True] * len(addresses)
    if len(mask) != len(addresses):
        raise ValueError('Wrong mask length')
    edges = connections(c, 'read')
    for item, (addr, used) in enumerate(zip(addresses, mask)):
        if not used:
            continue
        if type(addr) is not int or not 0 <= addr < c['data_bits']//c['word_bits']:
            raise ValueError(f'Item {item}: address outside RF')
        if not edges[item % c['read_request_ports']][addr % c['banks']]:
            raise ValueError(f'Item {item}: unreachable bank')


def load(path):
    """Unit-testbench RF settings: checks.common_rf_unit of an experiment.json, or a standalone copy."""
    value = json.loads(Path(path).read_text())
    return value["checks"]["common_rf_unit"] if value.get("schema_version") == 2 else value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=experiment_config.PATH)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    c = validate(load(a.config))
    params = parameters(c)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    record = dict(config=c, rtl_parameters=params,
                  config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
                  **resource_summary(c),
                  read_connections=connections(c, 'read'), write_connections=connections(c, 'write'),
                  scope='Physical resources only; architecture mapping and hazards are not implemented here.')
    (a.out_dir/'config.json').write_text(json.dumps(record, indent=2)+'\n')
    args = verilator_args(params)
    (a.out_dir/'verilator_args.json').write_text(json.dumps(args, indent=2)+'\n')
    (a.out_dir/'CommonRfConfig.sv').write_text('package CommonRfConfig;\n'+''.join(
        f'    localparam int {k} = {v};\n' for k, v in params.items())+'endpackage\n')
    print(json.dumps(params, indent=2))


if __name__ == '__main__':
    main()
