"""Structure-preserving rigid transforms for template-guided designs."""
from dataclasses import replace
import numpy as np


def transformed(template, rotation=0, mirror=False, scale=1.0):
    # Keep every dot and curve under the SAME transform, preserving clearance.
    a=np.deg2rad(int(rotation)%360)
    c,s=np.cos(a),np.sin(a)
    matrix=np.array([[c,-s],[s,c]])*float(scale)
    if mirror: matrix=matrix @ np.diag([-1,1])
    def transform(points):
        arr=np.asarray(points,float) @ matrix.T
        return tuple(map(tuple, np.round(arr,7)))
    return replace(template,dots=transform(template.dots),
                   paths=tuple(transform(p) for p in template.paths),
                   name=f'{template.name} · {rotation}°'+(' · mirrored' if mirror else ''))


def variation(template, seed):
    # Geometrically safe transforms only. A 90-degree symmetric template is
    # invariant under 90° rotations, so use 45° for visible orientation changes.
    rng=np.random.default_rng(int(seed))
    rotation=int(rng.choice([0,45,90,135,180,225,270,315]))
    mirror=bool(rng.integers(2))
    return transformed(template,rotation,mirror)
