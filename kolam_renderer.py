"""Antialiased clean, rice-flour, or festive raster output from generated closed paths."""
import math
import cv2
import numpy as np

# Coordinates: each tile centre is (column, row), edge midpoint is 0.5 unit away.
DXY=((0,-0.5),(0.5,0),(0,0.5),(-0.5,0))


def port_point(n,p):
    tile,d=divmod(p,4);r,c=divmod(tile,n)
    return np.array((c+DXY[d][0],r+DXY[d][1]),float)


def tile_arc(n,p,q,steps=12):
    """True circular quarter arc inside a tile, with tangents aligned at ports."""
    start=port_point(n,p);end=port_point(n,q)
    # The quarter-circle centre is the intersection of the two offset side lines.
    d1=p%4;d2=q%4
    tile=p//4;r,c=divmod(tile,n)
    cx=c + (0.5 if 1 in (d1,d2) else -0.5)
    cy=r + (0.5 if 2 in (d1,d2) else -0.5)
    centre=np.array((cx,cy),float)
    a=math.atan2(start[1]-cy,start[0]-cx)
    b=math.atan2(end[1]-cy,end[0]-cx)
    delta=(b-a+math.pi)%(2*math.pi)-math.pi
    ang=a+np.linspace(0,delta,steps)
    return np.column_stack((cx+0.5*np.cos(ang),cy+0.5*np.sin(ang)))


def exterior_connection(n,p,q,steps=20):
    """Smooth outer U-turn or rounded corner between adjacent perimeter ports."""
    a=port_point(n,p);b=port_point(n,q)
    dr1=p%4;dr2=q%4
    # Ports on same side form an outward bulging half ellipse.
    if dr1==dr2:
        mid=(a+b)/2
        norm={0:(0,-1),1:(1,0),2:(0,1),3:(-1,0)}[dr1]
        t=np.linspace(0,math.pi,steps)
        return mid+np.outer(np.cos(t),(a-b)/2)+np.outer(np.sin(t),np.array(norm)*0.46)
    # Adjacent sides: exact quarter circle, tangent-matched to tile arcs.
    centre=np.array((b[0],a[1])) if dr1 in (0,2) else np.array((a[0],b[1]))
    av=a-centre;bv=b-centre
    angle0=math.atan2(av[1],av[0]);angle1=math.atan2(bv[1],bv[0])
    delta=(angle1-angle0+math.pi)%(2*math.pi)-math.pi
    radius=float(np.linalg.norm(av))
    t=angle0+np.linspace(0,delta,steps)
    return centre+np.column_stack((radius*np.cos(t),radius*np.sin(t)))


def loop_coordinates(geom):
    """Build actual continuous sampled polylines from port cycles."""
    n=geom['n'];all_loops=[]
    for segs in geom['cycles']:
        chunks=[]
        for i,(p,q) in enumerate(segs):
            chunks.append(tile_arc(n,p,q))
            next_p=segs[(i+1)%len(segs)][0]
            # Adjacent interior tile ports share one coordinate. Boundary pairs
            # can belong to the SAME corner tile, but still need an outer arc.
            a=port_point(n,q);b=port_point(n,next_p)
            if np.linalg.norm(a-b)>1e-8:
                chunks.append(exterior_connection(n,q,next_p))
        line=np.concatenate(chunks,axis=0)
        all_loops.append(line)
    return all_loops


def render_kolam(geom,style='Rice flour on stone',scale=1,show_dots=True):
    if style not in ('Clean digital','Rice flour on stone','Festival colour'):
        raise ValueError('Unknown render style')
    if scale not in (1,2,3):raise ValueError('Scale must be 1,2,3')
    n=geom['n'];step=max(48,int(650/n))*scale; margin=int(1.02*step)
    size=(n-1)*step+2*margin
    if style=='Clean digital':
        bg=(18,18,18);stroke=(250,250,250);dot=(155,155,155)
    elif style=='Festival colour':
        bg=(37,24,26);stroke=(75,230,255);dot=(65,170,245)
    else:
        bg=(52,49,46);stroke=(232,237,240);dot=(180,188,196)
    img=np.full((size,size,3),bg,np.uint8)
    rng=np.random.default_rng(geom['seed']+207)
    if style!='Clean digital':
        noise=rng.normal(0,3.3 if style=='Rice flour on stone' else 2.0,(size,size,1))
        img=np.clip(img.astype(np.float32)+noise,0,255).astype(np.uint8)
    # draw all geometry as smooth anti-aliased curves, never scale up raster art
    sw=max(2,int(step*0.065))
    paths=loop_coordinates(geom)
    for coords in paths:
        xy=np.rint(coords*step+margin).astype(np.int32).reshape(-1,1,2)
        if style=='Rice flour on stone':
            cv2.polylines(img,[xy],True,(120,123,128),sw+max(2,sw//2),cv2.LINE_AA)
        cv2.polylines(img,[xy],True,stroke,sw,cv2.LINE_AA)
    if show_dots:
        radius=max(2,int(step*0.065))
        for r in range(n):
            for c in range(n):
                pt=(margin+c*step,margin+r*step)
                cv2.circle(img,pt,radius,dot,-1,cv2.LINE_AA)
    return img
