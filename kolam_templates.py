"""Deterministic hand-defined Kolam-inspired template geometry.

These are *not* certified copies of historical Kolams. Unlike the older
random-motif generator, each family has a fixed, inspectable dot/path grammar.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

@dataclass(frozen=True)
class Template:
    name: str
    family: str
    dots: tuple
    paths: tuple  # Each path is explicitly closed, as tuples of (x,y).
    symmetry: str


def _closed(a):
    a = np.asarray(a, dtype=float)
    if np.linalg.norm(a[0] - a[-1]) > 1e-9:
        a = np.vstack((a, a[0]))
    return tuple(map(tuple, a.round(7)))


def _ellipse(cx, cy, rx, ry, count=96, rotation=0):
    t = np.linspace(0, 2*np.pi, count, endpoint=False)
    x, y = rx*np.cos(t), ry*np.sin(t)
    c, s = np.cos(rotation), np.sin(rotation)
    return _closed(np.column_stack((cx + x*c - y*s, cy + x*s + y*c)))


def _rounded_square(radius, corner=0.42, count=28):
    centers = [(radius-corner, -radius+corner), (radius-corner, radius-corner),
               (-radius+corner, radius-corner), (-radius+corner, -radius+corner)]
    arcs=[]
    for (cx,cy),start in zip(centers, [-np.pi/2, 0, np.pi/2, np.pi]):
        t=np.linspace(start,start+np.pi/2,count,endpoint=False)
        arcs.extend(zip(cx+corner*np.cos(t),cy+corner*np.sin(t)))
    return _closed(arcs)


def _sikku():
    # Diamond pulli grid, and linked-looking eye curves wrapped around the dots.
    # Stable dot/loop relationship; closed curves with visual fourfold symmetry.
    dots=[]
    for y in range(-2,3):
        count=5-abs(y)*2
        for x in range(-(count//2),count//2+1):
            dots.append((float(x),float(y)))
    paths=[]
    for x,y in dots:
        # Squircle-like eye enclosing each dot; alternation avoids uniform rings.
        a=0.44 if (int(x+y)%2) else 0.40
        paths.append(_ellipse(x,y,a*1.30,a*0.72,96,rotation=(np.pi/4 if int(x+y)%2 else -np.pi/4)))
    # Paired arch shapes in empty corners connect the visual rhythm.
    for cx,cy in [(0,-0.5),(0,0.5),(-0.5,0),(0.5,0)]:
        paths.append(_ellipse(cx,cy,0.18,0.28,72,rotation=np.pi/4 if cx else -np.pi/4))
    return Template('Diamond Pulli Weave','sikku',tuple(dots),tuple(paths),'rot4')


def _lotus():
    # A central lotus petal family with explicit 1-3-5-3-1 pulli positions.
    dots = [(0.,0.)]
    for r in (1.2,2.4):
        for a in (0,np.pi/2,np.pi,3*np.pi/2):
            dots.append((round(r*np.cos(a),7),round(r*np.sin(a),7)))
    paths=[]
    for a in np.arange(0,2*np.pi,np.pi/4):
        cx,cy=1.45*np.cos(a),1.45*np.sin(a)
        paths.append(_ellipse(cx,cy,0.49,0.72,96,rotation=a))
    paths += [_ellipse(0,0,0.62,0.62,128),_ellipse(0,0,3.23,3.23,180)]
    return Template('Eight Petal Pulli Lotus','pulli',tuple(dots),tuple(paths),'rot4')


def _padi():
    # Stepped / nested square enclosure; no forced grid through linework.
    paths=tuple(_rounded_square(r,corner=0.16 if i%2 else 0.34)
                for i,r in enumerate((1.1,1.75,2.4,3.05)))
    dots=tuple((x,y) for x,y in ((0.,0.),(-0.4,0.),(0.4,0.),(0.,-0.4),(0.,0.4)))
    return Template('Layered Padi Square','padi',dots,paths,'rot4')


@lru_cache(maxsize=1)
def load_templates():
    t=(_sikku(),_lotus(),_padi())
    return {v.name:v for v in t}
