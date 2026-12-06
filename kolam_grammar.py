"""Closed-curve tile grammar for Sikku-inspired Kolam drawings.

Each dot occupies the centre of one square tile. Four mid-edge ports are
connected in one of two non-crossing quarter-circle pairings. Every interior
port joins its neighbour, while exterior ports are paired around the border.
The resulting network is a collection of mathematically closed, crossing-free
curves. A local flip merges two distinct loops when possible. This is a
Sikku-inspired generative grammar, *not* a certified traditional Kolam grammar.
"""
from functools import lru_cache
import numpy as np

# Directions: North, East, South, West
N, E, S, W = range(4)
PAIRINGS = (((N,E),(S,W)), ((N,W),(E,S)))


def _id(n, r, c, d):
    return 4 * (r*n + c) + d


@lru_cache(maxsize=24)
def port_neighbors(n):
    """Partner for every port outside a tile, including rounded boundary turns."""
    if n < 3 or n > 15:
        raise ValueError('Grid size must be between 3 and 15')
    partners = [-1]*(4*n*n)
    boundary = []
    for r in range(n):
        for c in range(n):
            for d, dr, dc in ((N,-1,0),(E,0,1),(S,1,0),(W,0,-1)):
                p=_id(n,r,c,d); nr=r+dr; nc=c+dc
                if 0 <= nr < n and 0 <= nc < n:
                    partners[p] = _id(n,nr,nc,(d+2)%4)
    # Walk clockwise along the outside of the square. Every edge has n ports.
    boundary += [_id(n,0,c,N) for c in range(n)]
    boundary += [_id(n,r,n-1,E) for r in range(n)]
    boundary += [_id(n,n-1,c,S) for c in range(n-1,-1,-1)]
    boundary += [_id(n,r,0,W) for r in range(n-1,-1,-1)]
    for a,b in zip(boundary[::2],boundary[1::2]):
        partners[a]=b;partners[b]=a
    assert all(v>=0 for v in partners)
    return tuple(partners)


def tile_partners(bits):
    n=bits.shape[0]
    p=[-1]*(4*n*n)
    for r in range(n):
        for c in range(n):
            for a,b in PAIRINGS[int(bits[r,c])]:
                x=_id(n,r,c,a); y=_id(n,r,c,b)
                p[x]=y;p[y]=x
    return p


def extract_cycles(bits):
    """List all cycles; each step is (tile-port A, tile-port B) for one curved tile arc."""
    n=bits.shape[0]
    outside=port_neighbors(n)
    inside=tile_partners(bits)
    unseen=set(range(4*n*n))
    loops=[]
    while unseen:
        start=min(unseen); p=start; segments=[]
        while True:
            if p not in unseen:
                if p != start:
                    raise RuntimeError('Broken port network detected')
                break
            q=inside[p]
            unseen.discard(p); unseen.discard(q)
            segments.append((p,q))
            p=outside[q]
            if p==start:break
        loops.append(segments)
    return loops


def _cycle_ids(cycles,n):
    ids={}
    for k,cyc in enumerate(cycles):
        for p,q in cyc:
            ids[p]=k; ids[q]=k
    return ids


def make_grammar(n=7, seed=0, detail=3, symmetry='Mirror both'):
    """Generate noncrossing closed loops, then greedily merge cycles using local tile flips.

    Symmetry controls initial tile assignment; loop merging can modify it, so final
    symmetry is measured rather than assumed. Default attempts produce multiple
    visually distinct but valid loops when a single loop cannot be reached.
    """
    if not isinstance(n,int) or not 3<=n<=15:raise ValueError('Grid: 3–15')
    if not 1<=detail<=5:raise ValueError('Detail: 1–5')
    if symmetry not in ('None','Mirror both','Rotation 4-fold'):raise ValueError('Bad symmetry')
    rng=np.random.default_rng(seed)
    bits=(rng.random((n,n)) < (0.27+0.10*detail)).astype(np.uint8)
    if symmetry!='None':
        for r in range(n):
            for c in range(n):
                # Reflection reverses the two quarter-arc options.
                # Under 90-degree rotation the two options also exchange.
                if symmetry=='Mirror both':
                    rr=min(r,n-1-r);cc=min(c,n-1-c)
                    bits[r,c]=bits[rr,cc] ^ (int(r!=rr) ^ int(c!=cc))
                else:
                    orbit=[];y,x=r,c
                    for _ in range(4):
                        orbit.append((y,x));y,x=x,n-1-y
                    ar,ac=min(orbit)
                    bits[r,c]=bits[ar,ac] ^ (orbit.index((r,c))%2)
    loops=extract_cycles(bits)
    # Flip a tile only when its two arcs belong to DIFFERENT loops. Such a
    # flip merges two loops into one and cannot introduce an open endpoint.
    steps=0
    target=1
    for _ in range(n*n*2):
        if len(loops)<=target:break
        ids=_cycle_ids(loops,n)
        candidates=[]
        for r in range(n):
            for c in range(n):
                arc0=PAIRINGS[int(bits[r,c])][0]
                arc1=PAIRINGS[int(bits[r,c])][1]
                if ids[_id(n,r,c,arc0[0])] != ids[_id(n,r,c,arc1[0])]:
                    # Prefer nearer centre for balanced, compact composition.
                    bias=(abs(r-(n-1)/2)+abs(c-(n-1)/2))/n
                    candidates.append((float(rng.random())+0.20*bias,r,c))
        if not candidates:break
        _,r,c=min(candidates)
        bits[r,c]^=1
        loops=extract_cycles(bits)
        steps+=1
    return {'bits':bits,'cycles':loops,'n':n,'seed':seed,'detail':detail,'symmetry_requested':symmetry,'merge_steps':steps}
