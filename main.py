"""Exact minimum vertex cover solver (make.fun entry).

Reads the single batch file in the input directory and writes one integer
per graph: the size of a minimum vertex cover.  N <= 40, T <= 64.

Algorithm (all exact, deterministic, bitmask based):
  * Parse all ints at once; build one adjacency bitmask per vertex
    (duplicate edges collapse naturally in the bitmask).
  * Drop isolated vertices and split each graph into connected
    components; the cover size is the sum over components.
  * Bipartite components are solved by Koenig's theorem: the size of a
    maximum matching, found with Hopcroft-Karp.  This covers trees,
    forests, grids, cubes and every other bipartite family instantly.
  * Most non-bipartite components are solved on the complement graph:
    a minimum vertex cover is the complement of a maximum independent
    set, i.e. of a maximum clique in the complement.  A Tomita-style
    bit-parallel branch and bound with greedy colouring bounds (BBMC),
    vertices relabelled by decreasing complement degree and seeded
    with a greedy clique, finds it.  On 40-vertex graphs this engine
    wins at every density except the very sparse ones below.
  * Very sparse components with many low-degree vertices are solved
    by a maximum independent set branch-and-reduce search:
    degree-0/1 vertices are taken into the independent set at once,
    a degree-2 vertex whose neighbours are adjacent is taken, and a
    degree-2 vertex with non-adjacent neighbours is folded (the
    vertex and its two neighbours merge into one, worth exactly one
    independent vertex) -- all safe rules.  An upper bound comes from
    a greedy clique cover of the remaining graph (each clique
    contributes at most one independent vertex), and the search
    branches on a maximum-degree vertex (take it, or drop it),
    trying the take branch first to raise the incumbent.

The answer for a component with n vertices is n - alpha, where alpha
is the size of a maximum independent set (or the matching size in the
bipartite case, by Koenig).
"""

import os
import sys
from collections import deque


# ----------------------------------------------------------------------
# Maximum independent set: branch and reduce (sparse / medium graphs)
# ----------------------------------------------------------------------

def _clique_cover_bound(adj, mask):
    """Upper bound on alpha(G[mask]): greedily partition into cliques.

    Repeatedly grow a maximal clique from the remaining vertices; the
    number of cliques bounds the independence number, because an
    independent set meets each clique in at most one vertex.
    """
    count = 0
    rest = mask
    while rest:
        count += 1
        # Grow one maximal clique starting from the lowest vertex.
        cand = rest
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            rest ^= lsb
            cand &= adj[v]
    return count


def _mis_size(adj, mask):
    """Size of a maximum independent set of G[mask] (exact).

    Branch and reduce.  adj is a list of neighbour bitmasks that the
    search may replace locally when folding; the caller's list is
    never mutated (folding works on a copy).
    """
    best = [0]

    def search(adj, mask, cur):
        # Reductions, applied until none fires.
        while True:
            if not mask:
                if cur > best[0]:
                    best[0] = cur
                return
            m = mask
            action = None
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nb = adj[v] & mask
                d = nb.bit_count()
                if d <= 1:
                    action = (v, nb)
                    break
                if d == 2 and action is None:
                    action = (v, nb)  # remember, but prefer degree <= 1
            if action is None:
                break
            v, nb = action
            vbit = 1 << v
            if not nb:
                # Degree 0: always take it.
                mask ^= vbit
                cur += 1
            elif nb & (nb - 1) == 0:
                # Degree 1: some maximum independent set contains v,
                # so take v and drop v and its only neighbour.
                mask &= ~vbit & ~nb
                cur += 1
            else:
                # Degree 2, neighbours a and b.
                abit = nb & -nb
                a = abit.bit_length() - 1
                bbit = nb ^ abit
                b = bbit.bit_length() - 1
                if adj[a] & bbit:
                    # Triangle: some maximum independent set contains
                    # v (swap a or b for v), so take v, drop all three.
                    mask &= ~vbit & ~nb
                    cur += 1
                else:
                    # Folding: merge v, a, b into one vertex (kept at
                    # v's index) adjacent to (N(a) | N(b)) minus the
                    # three.  alpha(G) = alpha(folded) + 1.
                    merged = (adj[a] | adj[b]) & mask & ~vbit & ~nb
                    new_adj = list(adj)
                    new_adj[v] = merged
                    mm = merged
                    while mm:
                        wb = mm & -mm
                        w = wb.bit_length() - 1
                        mm ^= wb
                        new_adj[w] = (adj[w] | vbit) & ~abit & ~bbit
                    search(new_adj, mask & ~abit & ~bbit, cur + 1)
                    return

        if not mask:
            if cur > best[0]:
                best[0] = cur
            return

        # Bound: even taking one vertex per clique cannot beat best.
        if cur + _clique_cover_bound(adj, mask) <= best[0]:
            return

        # Branch on a maximum-degree vertex.
        m = mask
        bv = -1
        bd = -1
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (adj[v] & mask).bit_count()
            if d > bd:
                bd = d
                bv = v
        vbit = 1 << bv
        # Take bv: drop bv and all its neighbours.
        search(adj, mask & ~vbit & ~adj[bv], cur + 1)
        # Drop bv.
        search(adj, mask & ~vbit, cur)

    search(adj, mask, 0)
    return best[0]


# ----------------------------------------------------------------------
# Maximum clique on the complement (dense graphs): bit-parallel Tomita
# ----------------------------------------------------------------------

def _max_clique_size(cadj_in, n):
    """Size of a maximum clique; cadj_in[v] is v's neighbour bitmask."""
    # Relabel vertices by decreasing degree: colouring then extracts
    # high-degree vertices first, which tightens the bound early.
    order = sorted(range(n), key=lambda v: -cadj_in[v].bit_count())
    rank = [0] * n
    for i, v in enumerate(order):
        rank[v] = i
    cadj = [0] * n
    for i, v in enumerate(order):
        m = cadj_in[v]
        nm = 0
        while m:
            b = m & -m
            nm |= 1 << rank[b.bit_length() - 1]
            m ^= b
        cadj[i] = nm

    # Greedy clique lower bounds (the incumbent the search must beat):
    # (1) walk vertices in degree order, keeping each one adjacent to
    # everything kept so far; (2) repeatedly take a candidate of
    # maximum degree within the remaining candidates.  A strong
    # incumbent prunes most of the search tree on sparse complements.
    best = [0]
    cand = (1 << n) - 1
    size = 0
    while cand:
        lsb = cand & -cand
        v = lsb.bit_length() - 1
        size += 1
        cand &= cadj[v]
    best[0] = size
    cand = (1 << n) - 1
    size = 0
    while cand:
        bv = -1
        bd = -1
        m = cand
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (cadj[v] & cand).bit_count()
            if d > bd:
                bd = d
                bv = v
        size += 1
        cand &= cadj[bv]
    if size > best[0]:
        best[0] = size

    def colour_sort(p):
        """Greedy colouring of candidate bitmask p.

        Returns (verts, colours): verts ordered so colours are
        non-decreasing; colours[i] bounds any clique inside verts[:i+1].
        """
        verts = []
        colours = []
        colour = 0
        rest = p
        while rest:
            colour += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colours.append(colour)
                rest ^= lsb
                avail &= ~lsb & ~cadj[v]
        return verts, colours

    def expand(size, p):
        verts, colours = colour_sort(p)
        for i in range(len(verts) - 1, -1, -1):
            if size + colours[i] <= best[0]:
                return
            v = verts[i]
            new_p = p & cadj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best[0]:
                best[0] = size + 1
            p &= ~(1 << v)

    full = (1 << n) - 1
    expand(0, full)
    return best[0]


# ----------------------------------------------------------------------
# Bipartite components: Hopcroft-Karp maximum matching (Koenig)
# ----------------------------------------------------------------------

def _bipartite_cover(adj, n):
    """If the graph on vertices 0..n-1 is bipartite, return its
    minimum vertex cover size (a maximum matching, by Koenig);
    otherwise return None."""
    # Two-colouring by bitmask frontier expansion.
    black = 0
    white = 0
    seen = 0
    full = (1 << n) - 1
    while seen != full:
        start = (full & ~seen) & -(full & ~seen)
        black |= start
        seen |= start
        frontier = start
        parity = 0
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            if parity == 0:
                if nxt & black:
                    return None
                nxt &= ~seen
                white |= nxt
            else:
                if nxt & white:
                    return None
                nxt &= ~seen
                black |= nxt
            seen |= nxt
            frontier = nxt
            parity ^= 1

    # Hopcroft-Karp from the black side, arrays indexed by vertex.
    pair_u = [-1] * n
    pair_v = [-1] * n
    dist = [0] * n
    left = []
    m = black
    while m:
        b = m & -m
        left.append(b.bit_length() - 1)
        m ^= b

    def bfs():
        dq = deque()
        for u in left:
            if pair_u[u] == -1:
                dist[u] = 0
                dq.append(u)
            else:
                dist[u] = -1
        found = False
        while dq:
            u = dq.popleft()
            nb = adj[u]
            while nb:
                lsb = nb & -nb
                v = lsb.bit_length() - 1
                nb ^= lsb
                pu = pair_v[v]
                if pu == -1:
                    found = True
                elif dist[pu] == -1:
                    dist[pu] = dist[u] + 1
                    dq.append(pu)
        return found

    def dfs(u):
        nb = adj[u]
        while nb:
            lsb = nb & -nb
            v = lsb.bit_length() - 1
            nb ^= lsb
            pu = pair_v[v]
            if pu == -1 or (dist[pu] == dist[u] + 1 and dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = -1
        return False

    matching = 0
    while bfs():
        for u in left:
            if pair_u[u] == -1 and dfs(u):
                matching += 1
    return matching


# ----------------------------------------------------------------------
# Per-graph driver
# ----------------------------------------------------------------------

def solve_graph(n, adj):
    """Minimum vertex cover size of the graph given by bitmasks adj."""
    # Vertices with at least one neighbour.
    active = 0
    for v in range(n):
        if adj[v]:
            active |= 1 << v
    if not active:
        return 0

    total = 0
    rest = active
    while rest:
        # One connected component by flood fill.
        lsb = rest & -rest
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                v = b.bit_length() - 1
                f ^= b
                nxt |= adj[v]
            nxt &= rest & ~comp
            comp |= nxt
            frontier = nxt
        rest &= ~comp

        # Remap the component to local indices 0..cn-1.
        verts = []
        m = comp
        while m:
            b = m & -m
            verts.append(b.bit_length() - 1)
            m ^= b
        cn = len(verts)
        if cn == 1:
            continue  # isolated vertex (cannot happen: active only)
        index = {v: i for i, v in enumerate(verts)}
        ladj = [0] * cn
        edges = 0
        for i, v in enumerate(verts):
            nb = adj[v] & comp
            lm = 0
            while nb:
                b = nb & -nb
                lm |= 1 << index[b.bit_length() - 1]
                nb ^= b
            ladj[i] = lm
            edges += lm.bit_count()
        edges //= 2

        cover = _bipartite_cover(ladj, cn)
        if cover is not None:
            total += cover
            continue

        # Engine choice, from local benchmarks on 40-vertex graphs:
        # the complement max-clique search wins everywhere except on
        # very sparse graphs rich in low-degree vertices, where the
        # independent-set reductions shrink the graph fastest.
        avg_deg = 2.0 * edges / cn
        low_deg = 0
        for i in range(cn):
            if ladj[i].bit_count() <= 2:
                low_deg += 1
        if avg_deg <= 3.6 or (avg_deg <= 4.5 and low_deg >= 6):
            alpha = _mis_size(ladj, (1 << cn) - 1)
        else:
            full = (1 << cn) - 1
            cadj = [full & ~(1 << i) & ~ladj[i] for i in range(cn)]
            alpha = _max_clique_size(cadj, cn)
        total += cn - alpha
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"

    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        # The input directory holds exactly one batch file; fall back
        # to it whatever its suffix.
        for name in os.listdir(in_dir):
            if os.path.isfile(os.path.join(in_dir, name)):
                in_name = name
                break
    if in_name is None:
        return
    with open(os.path.join(in_dir, in_name), "rb") as fh:
        data = fh.read()

    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(solve_graph(n, adj)))

    base = in_name[:-3] if in_name.endswith(".in") else in_name.rsplit(".", 1)[0]
    out_name = base + ".out"
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
