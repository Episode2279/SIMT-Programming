"""Elaborated instance hierarchy from Verilator's linked JSON (--json-only)."""


def json_cells(netlist, top):
    """Expand instances, not module definitions, from Verilator's linked JSON.

    Recent Verilator removed XML output. Following modp is essential: simply
    counting CELL nodes undercounts modules instantiated multiple times.
    """
    modules = {m['addr']: m for m in netlist['modulesp']}
    root = [m for m in modules.values() if m.get('name') == top]
    if len(root) != 1:
        raise ValueError(f'Expected one elaborated top: {top}')

    def children(node, prefix):
        if isinstance(node, list):
            for item in node:
                yield from children(item, prefix)
        elif isinstance(node, dict):
            if node.get('type') == 'CELL':
                yield node, prefix + '.' + node['name']
                return
            if node.get('type') == 'BEGIN' and node.get('name'):
                prefix += '.' + node['name']
            for value in node.values():
                if isinstance(value, (list, dict)):
                    yield from children(value, prefix)

    def expand(module, path, ancestors):
        if module['addr'] in ancestors:
            raise ValueError('Recursive hardware hierarchy')
        yield {'hier': path, 'submodname': module.get('origName', module['name'])}
        for cell, child_path in children(module.get('stmtsp', []), path):
            if cell['modp'] not in modules:
                raise ValueError(f'Unlinked cell: {child_path}')
            yield from expand(modules[cell['modp']], child_path, ancestors | {module['addr']})
    return list(expand(root[0], top, set()))
