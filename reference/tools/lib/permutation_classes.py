"""Classes and network routability of lane-to-bank maps (the 2026-11-03 permutation pilot).

A map is a tuple with one entry per lane: None for a don't-care lane, or (bank, row). N is the
network radix, a power of two at least as large as both sides; the smaller side is padded with
don't-care ports. Classes are tried from the cheapest hardware up and the first match wins, but they
are not nested (a rotation is not a BPC in general), so hardware coverage comes from routing a map
through each network (`passes`), never from comparing class names.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

CLASSES = ("empty", "single", "identity", "broadcast", "rotation", "bpc", "affine", "permutation", "repeated")
NETWORKS = ("crossbar", "butterfly", "omega", "barrel")


def radix(lanes, banks):
    n = 1
    while n < max(lanes, banks):
        n *= 2
    return n


@lru_cache(maxsize=None)
def bpc_maps(n):
    """Every bit-permute-complement map on n ports: 48 for n=8, 46,080 for n=64."""
    bits = n.bit_length() - 1
    maps = []
    for order in permutations(range(bits)):
        base = [sum(((j >> order[b]) & 1) << b for b in range(bits)) for j in range(n)]
        maps += [tuple(x ^ complement for x in base) for complement in range(n)]
    return tuple(maps)


def _independent(vector, basis):
    """Reduce vector by basis; return the remainder, zero when it is dependent."""
    for b in basis:
        vector = min(vector, vector ^ b)
    return vector


def affine_completes(pairs, n):
    """Is there an invertible A and a c over GF(2) with s = A*j + c on every (j, s) pair?"""
    bits = n.bit_length() - 1
    choices = []
    for b in range(bits):
        fits = []
        for a in range(1, n):
            for c in (0, 1):
                if all((bin(a & j).count("1") + c) % 2 == (s >> b) & 1 for j, s in pairs):
                    fits.append(a)
                    break
        if not fits:
            return False
        choices.append(fits)

    def choose(index, basis):
        if index == bits:
            return True
        for a in choices[index]:
            rest = _independent(a, basis)
            if rest and choose(index + 1, sorted(basis + [rest], reverse=True)):
                return True
        return False

    return choose(0, [])


@lru_cache(maxsize=None)
def classify(entries, n):
    """Class of one map: the first in CLASSES that can implement it."""
    lanes = [(j, e) for j, e in enumerate(entries) if e is not None]
    if not lanes:
        return "empty"
    if len(lanes) == 1:
        return "single"
    if all(e[0] == j for j, e in lanes):
        return "identity"
    if len({e for _, e in lanes}) == 1:
        return "broadcast"
    j0, e0 = lanes[0]
    if all(e[0] == (j + e0[0] - j0) % n for j, e in lanes):
        return "rotation"
    injective = len({e[0] for _, e in lanes}) == len(lanes)
    if injective:
        if any(all(m[j] == e[0] for j, e in lanes) for m in bpc_maps(n)):
            return "bpc"
        if affine_completes([(j, e[0]) for j, e in lanes], n):
            return "affine"
        return "permutation"
    return "repeated"


def conflict(entries, ports=1):
    """Passes a crossbar needs: distinct rows wanted from the busiest bank, divided by its ports."""
    rows = {}
    for e in entries:
        if e is not None:
            rows.setdefault(e[0], set()).add(e[1])
    busiest = max((len(r) for r in rows.values()), default=0)
    return -(-busiest // ports)


def _links(network, lane, bank, n):
    """Links of the destination-tag route, MSB first. Two networks differ only in lane numbering."""
    bits = n.bit_length() - 1
    position = lane
    links = []
    for stage in range(bits):
        bit = (bank >> (bits - 1 - stage)) & 1
        if network == "omega":
            position = ((position << 1) | (position >> (bits - 1))) & (n - 1)
            position = (position & ~1) | bit
        else:
            mask = 1 << (bits - 1 - stage)
            position = (position & ~mask) | (bit * mask)
        links.append((stage, position))
    return links


@lru_cache(maxsize=None)
def passes(network, entries, n):
    """Cycles to serve a map with one port per bank, greedily in lane order.

    Lanes that want the same (bank, row) share one bank access. A blocking network may also merge
    them where their routes meet, but different requests can never share a link.
    """
    pending = [(j, e) for j, e in enumerate(entries) if e is not None]
    if network == "crossbar":
        return conflict(entries)
    if not pending:
        return 0
    count = 0
    while pending:
        count += 1
        served, links, banks = [], {}, {}
        shift = None
        for j, e in pending:
            if banks.get(e[0], e) != e:
                continue
            if network == "barrel":
                amount = (e[0] - j) % n
                if shift is None:
                    shift = amount
                if amount != shift:
                    continue
            else:
                route = _links(network, j, e[0], n)
                if any(links.get(link, e) != e for link in route):
                    continue
                for link in route:
                    links[link] = e
            banks[e[0]] = e
            served.append((j, e))
        pending = [x for x in pending if x not in served]
    return count
