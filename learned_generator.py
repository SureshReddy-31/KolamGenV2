"""Data-driven reference-structure generator for KOLAM GEN.

Uses genuine user-labelled photographs as the basis of a *learned exemplar bank*:
- Extracts high contrast Kolam linework from each photo.
- Normalizes artwork position/scale and stores a raster approximation of its curves.
- Learns a within-class structural-detail ranking for the three complexity settings.
- Creates geometrically consistent transformations preserving existing intersections.

This is NOT a trained neural image generator. Output will strongly resemble an
uploaded design; this method cannot infer a fully general Kolam grammar from a small prototype dataset.
"""
from pathlib import Path
from secrets import randbelow
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_prototype'
BANK_FILE = ROOT / 'kolam_structure_bank.npz'
FAMILIES = ('Padi','Pulli','Sikku','Lotus')
COMPLEXITIES = ('Simple','Medium','Complex')
MASK_SIZE = 512
# Curated from a contact-sheet review: reject photos with frames, text, or
# strong background texture that foreground separation could not remove.
GOOD_SOURCES = {
    'Padi': {'reference_01.png', 'uploaded_padi_01.png', 'uploaded_padi_03.png',
             'uploaded_padi_06.png','uploaded_padi_08.png','uploaded_padi_09.png',
             'uploaded_padi_10.png','uploaded_padi_12.png','uploaded_padi_13.png'},
    'Pulli': {'pulli_03.png','pulli_04.png','pulli_07.png','pulli_09.png',
              'pulli_10.png','pulli_11.png','pulli_12.png','pulli_13.png',
              'pulli_14.png','pulli_16.png','uploaded_pulli_01.png',
              'uploaded_pulli_02.png','uploaded_pulli_03.png','uploaded_pulli_04.png',
              'uploaded_pulli_05.png','uploaded_pulli_06.png','uploaded_pulli_09.png',
              'uploaded_pulli_10.png','uploaded_pulli_12.png'},
    'Sikku': {'sikku_02.png','sikku_03.png','sikku_05.png','sikku_06.png',
              'sikku_08.png','sikku_11.png','sikku_12.png','sikku_14.png',
              'sikku_15.png','sikku_16.png',
              'sikku_batch_01.png', 'sikku_batch_06.png', 'sikku_batch_08.png', 'sikku_batch_09.png', 'sikku_batch_14.png'},
    'Lotus': {'lotus_02.png','lotus_05.png','lotus_06.png','lotus_07.png',
              'lotus_08.png','lotus_09.png','lotus_10.png','lotus_11.png',
              'lotus_12.png','lotus_13.png','lotus_15.png','lotus_16.png',
              'reference_01.png','lotus_batch_01.png','lotus_batch_02.png',
             'lotus_batch_05.png'},
}


def _decode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data,cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Cannot decode: '+str(path))
    return img


def extract_structure(image):
    """Recover visible chalk and saturated-colour strokes while rejecting textures.

    Uses foreground colour contrast and local line response, then identifies the
    main drawing cluster. Exact curve tracing requires manual review.
    """
    h,w=image.shape[:2]
    # Use only the central field; logos and corner decorations are frequently not Kolam.
    my,mx=round(h*.07),round(w*.07)
    image=image[my:max(my+1,h-my),mx:max(mx+1,w-mx)]
    h,w=image.shape[:2]
    scale=min(1.,700/max(h,w))
    if scale<1.:
        image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    sat=hsv[:,:,1]
    val=hsv[:,:,2]
    hh,ww=gray.shape
    border=np.concatenate((gray[:max(2,hh//14),:].ravel(),gray[-max(2,hh//14):,:].ravel(),
                           gray[:,:max(2,ww//14)].ravel(),gray[:,-max(2,ww//14):].ravel()))
    median_border=float(np.median(border))
    low_sat=(sat<105)
    # Bright light-coloured rice-flour/chalk on dark backgrounds.
    if median_border<165:
        dynamic_limit=max(149,int(np.percentile(gray,67)+28))
        white=(low_sat & (gray>dynamic_limit))
        # Kolam coloured petals on dark floors.
        saturated=(sat>115)&(val>105)
        # Keep coloured regions only if within main cluster, later.
        initial=white | saturated
    else:
        # On a bright background, coloured artwork and truly dark strokes contrast.
        white=(gray<median_border-60)&(sat<90)
        saturated=(sat>112)&(val>75)
        initial=white|saturated
    mask=np.uint8(initial)*255
    # Remove tiny high-frequency flecks, retaining narrow but coherent strokes.
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
    minimal=max(5,round(mask.size*.000014))
    cleaned=np.zeros_like(mask)
    for i in range(1,n):
        x,y,cw,ch,area=stats[i]
        if area>=minimal and (cw>=3 or ch>=3):
            cleaned[lab==i]=255
    # Link neighbouring elements at design scale to identify the central figure.
    radius=max(7,int(min(hh,ww)*.028))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius|1,radius|1))
    fused=cv2.dilate(cleaned,kernel)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(fused,8)
    candidates=[]
    for i in range(1,n):
        area=stats[i,cv2.CC_STAT_AREA]
        if area<80: continue
        x,y,cw,ch,_=stats[i]
        center=centroids[i]; dist=np.hypot((center[0]-ww/2)/ww,(center[1]-hh/2)/hh)
        # Penalize thin border lines and components far from central drawing.
        compact=min(cw,ch)/max(cw,ch)
        score=area*(0.2+compact)*(1.2-max(dist,0))
        candidates.append((score,i))
    if not candidates:
        raise ValueError('No Kolam-like foreground region found')
    best=max(candidates)[1]
    selected=cv2.bitwise_and(cleaned,cleaned,mask=np.uint8(labels==best)*255)
    # Densely patterned design may contain small isolated components (dots).
    # Near the main drawing, keep nearby components, but not distant title text.
    yy,xx=np.where(selected>0)
    if len(xx)<65:
        raise ValueError('Too few recovered Kolam strokes')
    x0,x1=np.percentile(xx,[1,99]);y0,y1=np.percentile(yy,[1,99])
    pad=max(8,int(min(hh,ww)*.034))
    x0=max(0,int(x0)-pad);x1=min(ww-1,int(x1)+pad)
    y0=max(0,int(y0)-pad);y1=min(hh-1,int(y1)+pad)
    # Use original foreground within the artwork box, preserving isolated dots.
    selected=cleaned[y0:y1+1,x0:x1+1]
    height,width=selected.shape
    usable=round(MASK_SIZE*.84)
    k=min(usable/max(height,1),usable/max(width,1))
    resized=cv2.resize(selected,(max(1,round(width*k)),max(1,round(height*k))),interpolation=cv2.INTER_AREA)
    canvas=np.zeros((MASK_SIZE,MASK_SIZE),np.uint8)
    oy=(MASK_SIZE-resized.shape[0])//2;ox=(MASK_SIZE-resized.shape[1])//2
    canvas[oy:oy+resized.shape[0],ox:ox+resized.shape[1]]=resized
    return canvas


def _detail(mask):
    # foreground occupancy + contour detail from spatially distributed edge/stroke pixels
    bw=mask>85
    frac=float(np.mean(bw))
    block=cv2.resize(mask,(32,32),interpolation=cv2.INTER_AREA)
    occupancy=float(np.mean(block>42))
    transitions=float(np.count_nonzero(np.diff((block>45).astype(np.int8),axis=0)) +
                      np.count_nonzero(np.diff((block>45).astype(np.int8),axis=1)))/2048
    return frac*.5+occupancy*.2+transitions*.3


def train_bank(dataset=DATASET,bank_path=BANK_FILE):
    """Fit an exemplar model; cache recovered curves and detail statistics."""
    masks=[];labels=[];detail=[];sources=[];failed=[]
    for family in FAMILIES:
        paths=sorted(p for p in (Path(dataset)/family.lower()).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        if not paths: raise ValueError(f'No examples for {family}')
        for path in paths:
            try:
                mask=extract_structure(_decode(path))
                masks.append(mask);labels.append(family);detail.append(_detail(mask));sources.append(path.name)
            except Exception as e:
                failed.append((family,path.name,str(e)))
    pkg={'masks':np.stack(masks),'labels':np.asarray(labels),'detail':np.array(detail,np.float32),
         'sources':np.asarray(sources),'version':np.asarray([1])}
    np.savez_compressed(bank_path,**pkg)
    return {'trained_examples':len(masks),'counts':{f:labels.count(f) for f in FAMILIES},'failures':failed}


def _load(bank_path=BANK_FILE):
    if not Path(bank_path).is_file():
        raise FileNotFoundError('Structure bank unavailable; run learned_generator.py once to train it.')
    with np.load(bank_path,allow_pickle=False) as z:
        return {key:z[key] for key in z.files}


def generate(kolam_type,complexity,bank_path=BANK_FILE):
    """Render a variation informed by one actual training example.

    Preserves extracted topology where possible (rigid transforms only).
    Does NOT recombine independent curves into an unverified Sikku knot.
    """
    if kolam_type not in FAMILIES: raise ValueError('This family has no learned structure bank')
    if complexity not in COMPLEXITIES: raise ValueError('Invalid complexity')
    data=_load(bank_path)
    idx=np.flatnonzero(data['labels']==kolam_type)
    if not len(idx): raise ValueError('No trained examples for '+kolam_type)
    # Match a human-reviewed subset; uncurated noisy records remain in the bank
    # for later improvements to the segmentation pipeline.
    good=[i for i in idx if str(data['sources'][i]) in GOOD_SOURCES[kolam_type]]
    if good: idx=np.asarray(good,dtype=np.int64)
    ranks=idx[np.argsort(data['detail'][idx])]
    bins=np.array_split(ranks,3)
    group=bins[COMPLEXITIES.index(complexity)]
    if not len(group): group=ranks
    picked=int(group[randbelow(len(group))])
    src=data['masks'][picked].copy()
    src=np.rot90(src,randbelow(4)).copy()
    if randbelow(2): src=cv2.flip(src,1)
    # Resize the entire reference geometry uniformly: never random-warp a loop.
    out_size=1024
    canvas=np.full((out_size,out_size,3),(39,34,33),dtype=np.uint8)
    padded=np.zeros((out_size,out_size),np.uint8)
    draw_size=round(out_size*.90)
    resized=cv2.resize(src,(draw_size,draw_size),interpolation=cv2.INTER_CUBIC)
    offset=(out_size-draw_size)//2
    padded[offset:offset+draw_size,offset:offset+draw_size]=resized
    strength=cv2.GaussianBlur(padded,(3,3),.6)
    alpha=np.clip(strength.astype(np.float32)/255,0,1)*.96
    foreground=np.array((239,242,244),np.float32)
    canvas=(canvas.astype(np.float32)*(1-alpha[:,:,None])+foreground*alpha[:,:,None]).astype(np.uint8)
    return {'image':canvas, 'type':kolam_type,'complexity':complexity,
            'source':str(data['sources'][picked]),
            'note':('Reference-derived Kolam: extracted stroke geometry transformed from a labelled example. '
                    'It is not a novel, neural-network-generated design; photo artifacts may remain.')}


if __name__=='__main__':
    print(train_bank())
