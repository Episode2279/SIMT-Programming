"""FP arithmetic resource contract for the opt-in development integration.

GPU resources belong to a four-lane execution partition (pool_scope
partition_local).  The one exception is pool_scope core_shared (11-08): the FP64
DIV/SQRT units form one pool per core that serves the D engines of every
partition (fp64_divsqrt_units_per_core); FP32 and FP64 FMA units stay
partition-local.  No other global GPU FP pool is permitted.  RVV and Carillon
match the derived aggregate resource counts, without inheriting the GPU's
scheduling or routing organization.

FP64 capability and timing qualification are separate from resource counts.
Enabled profiles must select the actual FP64 core parameters and filelists;
the old FP32 profile may never be used as an implicit fallback.
"""

from collections.abc import Mapping
from fractions import Fraction


GPU_FIELDS = {
    'pool_scope', 'fp32_fma_units_per_partition',
    'fp64_fma_units_per_partition', 'fp64_divsqrt_units_per_partition',
}
# pool_scope core_shared: the DIV/SQRT count is per core instead of per partition.
GPU_SHARED_FIELDS = GPU_FIELDS - {'fp64_divsqrt_units_per_partition'} | {'fp64_divsqrt_units_per_core'}
POOL_SCOPES = ('partition_local', 'core_shared')
TOTAL_FIELDS = {'fp32_fma_units', 'fp64_fma_units', 'fp64_divsqrt_units'}
SECTION_FIELDS = {'schema_version', 'enabled', 'gpu'}
PARTITION_LANES = 4
PHYSICAL_LANES = (4, 8, 16)
FP64_FMA_COUNTS = (0, 1, 2, 4)


def _integer(value, name, minimum=0):
    # bool is an int subclass; accepting it silently changes hardware counts.
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be an object')
    return dict(value)


def _keys(value, required, name, optional=()):
    missing = required - value.keys()
    unexpected = value.keys() - required - set(optional)
    if missing or unexpected:
        raise ValueError(
            f'{name}: missing keys {sorted(missing)!r}; '
            f'unexpected keys {sorted(unexpected)!r}'
        )


def _check_physical_lanes(physical_lanes):
    _integer(physical_lanes, 'physical_lanes', 1)
    if physical_lanes not in PHYSICAL_LANES:
        raise ValueError('physical_lanes must be 4, 8 or 16 in this contract')


def baseline_fp_resources():
    """Return a fresh, explicitly disabled legacy FP32 configuration."""
    return {
        'schema_version': 1,
        'enabled': False,
        'gpu': {
            'pool_scope': 'partition_local',
            'fp32_fma_units_per_partition': 4,
            'fp64_fma_units_per_partition': 0,
            'fp64_divsqrt_units_per_partition': 0,
        },
    }


def resolve_fp_resources(section, physical_lanes):
    """Validate and derive resource counts without claiming RTL support.

    ``section`` is the root configuration's ``fp_resources`` object, or None
    for an old configuration without that object.  All GPU counts in an
    explicit section are required.  The optional ``matched_core_totals`` is a
    checked assertion, never a second way to configure hidden replicas.

    FP32 FMA count is currently fixed at four per partition because existing
    P4/P8/P16 execution datapaths do not independently parameterize it.  This
    restriction is explicit rather than silently ignoring a requested count.
    """
    _check_physical_lanes(physical_lanes)
    section = baseline_fp_resources() if section is None else _mapping(
        section, 'fp_resources')
    _keys(section, SECTION_FIELDS, 'fp_resources', {'matched_core_totals'})
    _integer(section['schema_version'], 'fp_resources.schema_version', 1)
    if section['schema_version'] != 1:
        raise ValueError('Only fp_resources schema_version 1 is supported')
    if type(section['enabled']) is not bool:
        raise ValueError('fp_resources.enabled must be boolean')

    gpu = _mapping(section['gpu'], 'fp_resources.gpu')
    if type(gpu.get('pool_scope')) is not str or gpu['pool_scope'] not in POOL_SCOPES:
        raise ValueError(
            'GPU FP resources must be partition_local, or core_shared for the FP64 DIV/SQRT '
            'units only; global sharing is not supported')
    shared = gpu['pool_scope'] == 'core_shared'
    fields = GPU_SHARED_FIELDS if shared else GPU_FIELDS
    _keys(gpu, fields, 'fp_resources.gpu')
    for key in fields - {'pool_scope'}:
        _integer(gpu[key], f'fp_resources.gpu.{key}')
    if gpu['fp32_fma_units_per_partition'] != PARTITION_LANES:
        raise ValueError(
            'fp32_fma_units_per_partition must be 4: independent FP32 execution '
            'width is not implemented in the current P4/P8/P16 datapaths')
    u64 = gpu['fp64_fma_units_per_partition']
    d64 = gpu['fp64_divsqrt_units_per_core' if shared else 'fp64_divsqrt_units_per_partition']
    if u64 not in FP64_FMA_COUNTS:
        raise ValueError('fp64_fma_units_per_partition must be 0, 1, 2 or 4')
    if section['enabled'] and u64 == 0:
        raise ValueError('Enabled FP64 requires a nonzero FP64 FMA count per partition')
    if not section['enabled'] and (u64 != 0 or d64 != 0):
        raise ValueError('Disabled FP64 requires zero FP64 FMA and DIV/SQRT resources')
    if shared and not section['enabled']:
        raise ValueError('pool_scope core_shared (shared FP64 DIV/SQRT) requires enabled FP64')

    partitions = physical_lanes // PARTITION_LANES
    totals = {
        'fp32_fma_units': partitions * gpu['fp32_fma_units_per_partition'],
        'fp64_fma_units': partitions * u64,
        'fp64_divsqrt_units': d64 if shared else partitions * d64,
    }
    if 'matched_core_totals' in section:
        expected = _mapping(section['matched_core_totals'], 'matched_core_totals')
        _keys(expected, TOTAL_FIELDS, 'matched_core_totals')
        for key in TOTAL_FIELDS:
            _integer(expected[key], f'matched_core_totals.{key}')
            if expected[key] != totals[key]:
                raise ValueError(
                    f'matched_core_totals.{key}={expected[key]} disagrees with '
                    f'{partitions} GPU partitions: expected {totals[key]}')

    normalized = {
        'schema_version': 1,
        'enabled': section['enabled'],
        'gpu': dict(gpu),
    }
    if 'matched_core_totals' in section:
        normalized['matched_core_totals'] = dict(totals)
    return {
        'configuration': normalized,
        'physical_lanes': physical_lanes,
        'gpu_partitions': partitions,
        'core_totals': totals,
        'per_architecture': {arch: dict(totals) for arch in ('rvv', 'gpu', 'carillon')},
        'implementation_status': (
            'integrated_development' if section['enabled'] else 'disabled_fp32_baseline'),
        'scope': (
            'Arithmetic resource counts only; no throughput, timing, FP64 ISA '
            'coverage, or implementation equivalence is implied. GPU resources '
            'are partition-local' + (' except the core-shared FP64 DIV/SQRT pool' if shared else '')
            + '; RVV/Carillon aggregate counts are matching targets.'),
    }


def gpu_divsqrt_shared(resources):
    """True when a resolved record puts the GPU FP64 DIV/SQRT units in one core-shared pool."""
    return resources['configuration']['gpu']['pool_scope'] == 'core_shared'


def assert_fp_resources_executable(resources):
    """Revalidate the resource contract before selecting executable RTL.

    Re-resolve the actual configuration instead of trusting a caller-supplied
    implementation_status or derived resource total.  This guard is specific
    to the three-way flow, not the independent RVV FP64 development profile.
    """
    resources = _mapping(resources, 'resolved fp_resources')
    if 'configuration' not in resources or 'physical_lanes' not in resources:
        raise ValueError('Expected a record returned by resolve_fp_resources')
    checked = resolve_fp_resources(resources['configuration'], resources['physical_lanes'])
    return checked


def rf_fma_supply_limit(banks, read_ports_per_bank, write_ports_per_bank,
                        *, word_bits=32, operand_bits=64, source_operands=3):
    """Nominal sustained RF bandwidth bound, not delivered FMA throughput.

    Assumes fresh operands, one result, no bank conflicts and no competing
    accesses.  It excludes routing/ingress limits, forwarding and reuse.  A
    fractional bound is intentional: banks can serve the operands over several
    cycles.  It does not reject slower but otherwise legal resource designs.
    """
    for name, value in (
        ('banks', banks), ('read_ports_per_bank', read_ports_per_bank),
        ('write_ports_per_bank', write_ports_per_bank), ('word_bits', word_bits),
        ('operand_bits', operand_bits), ('source_operands', source_operands),
    ):
        _integer(value, name, 1)
    if word_bits != 32 or operand_bits not in (32, 64):
        raise ValueError('Only 32-bit RF words with FP32 or FP64 operands are modeled')
    words_per_operand = operand_bits // word_bits
    read_words = banks * read_ports_per_bank
    write_words = banks * write_ports_per_bank
    read_bound = Fraction(read_words, source_operands * words_per_operand)
    write_bound = Fraction(write_words, words_per_operand)
    bound = min(read_bound, write_bound)
    return {
        'physical_read_bytes_per_cycle': read_words * (word_bits // 8),
        'physical_write_bytes_per_cycle': write_words * (word_bits // 8),
        'read_bytes_per_fma': source_operands * (operand_bits // 8),
        'write_bytes_per_fma': operand_bits // 8,
        'fma_per_cycle_upper_bound': float(bound),
        'exact_upper_bound': {'numerator': bound.numerator, 'denominator': bound.denominator},
        'scope': 'Bandwidth-only upper bound; excludes bank conflicts and routing/ingress limits.',
    }


def rvv_fp64_lmul(task_count, physical_lanes, *, max_lmul=8, hardware_elements=None):
    """Minimum integer LMUL for e64 at VLEN=32*hardware_elements (default P).

    More capacity does not increase the RF bandwidth or execution throughput.
    Fractional LMUL is not required for this integer task-count design space.
    """
    _check_physical_lanes(physical_lanes)
    hardware_elements = physical_lanes if hardware_elements is None else hardware_elements
    if (type(hardware_elements) is not int or hardware_elements < physical_lanes or
            hardware_elements % physical_lanes or hardware_elements // physical_lanes not in (1, 2, 4, 8, 16)):
        raise ValueError('hardware_elements must be P times 1, 2, 4, 8 or 16')
    _integer(task_count, 'task_count', 1)
    _integer(max_lmul, 'max_lmul', 1)
    if max_lmul not in (1, 2, 4, 8):
        raise ValueError('max_lmul must be 1, 2, 4 or 8')
    lmul = 1
    while task_count * 64 > hardware_elements * 32 * lmul:
        lmul *= 2
    if lmul > max_lmul:
        raise ValueError(
            f'e64 VL{task_count} needs LMUL={lmul} with VLEN={hardware_elements * 32}, '
            f'exceeding MAX_LMUL={max_lmul}')
    return lmul


def rvv_fp64_lmul_or_none(task_count, physical_lanes, *, max_lmul=8, hardware_elements=None):
    """rvv_fp64_lmul, or None when VL task_count at e64 needs LMUL > max_lmul.

    For metadata of runs that do not execute an RVV FP64 program (FP32 workloads on
    FP64 hardware, or runs without RVV), where an unrepresentable e64 VL is not an error.
    """
    try:
        return rvv_fp64_lmul(task_count, physical_lanes, max_lmul=max_lmul, hardware_elements=hardware_elements)
    except ValueError as error:
        if 'exceeding MAX_LMUL' not in str(error):
            raise
        return None

