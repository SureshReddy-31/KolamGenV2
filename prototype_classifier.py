"""Four-class *prototype* Kolam classifier.

The model is trained on a small labelled set of real Kolam images plus
synthetic transforms. Augmentations are not independent data. Training-image
classification does not establish real-world accuracy. The reference images are
used for *classification*, not generation.
"""
from pathlib import Path
import pickle
import cv2
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASSES = ("Pulli", "Sikku", "Padi", "Lotus")
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_prototype'
MODEL_FILE = ROOT / 'kolam_four_class_prototype.pkl'
MODEL_VERSION = 3


def decode(data):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None or min(im.shape[:2]) < 32:
        raise ValueError('Please upload a valid Kolam JPG or PNG (at least 32 pixels each side).')
    return im


def normalize(im):
    """Create square representation, retaining the whole drawing and some background."""
    h, w = im.shape[:2]
    side = max(h, w)
    fill = tuple(int(v) for v in np.median(im.reshape(-1,3)[::50],axis=0))
    canvas = np.full((side,side,3),fill,dtype=np.uint8)
    y, x = (side-h)//2,(side-w)//2
    canvas[y:y+h,x:x+w] = im
    return cv2.resize(canvas,(128,128),interpolation=cv2.INTER_AREA)


HOG = cv2.HOGDescriptor((128,128),(32,32),(16,16),(16,16),9)


def features(im):
    """Combine stroke gradients, foreground distribution and colour information."""
    im = normalize(im)
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8)).apply(gray)
    grad = HOG.compute(gray).reshape(-1).astype(np.float32)
    grad /= max(float(np.linalg.norm(grad)),1e-7)
    edges = cv2.Canny(gray,65,155)
    small = cv2.resize(edges,(16,16),interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)/255.0
    hsv = cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    sat = hsv[:,:,1]/255.0
    val = hsv[:,:,2]/255.0
    color = np.array([sat.mean(),sat.std(),val.mean(),val.std(),
                      np.mean(sat>.3),np.mean(val>.72)],dtype=np.float32)
    # The gradient/shape dominates; colour helps distinguish floral colour design.
    return np.concatenate((grad*4,small*0.6,color*1.4))


def augment(img, rng, count=32):
    base=normalize(img)
    yield base
    for _ in range(count-1):
        # Kolams can be photographed at any right-angle orientation.
        angle=float(90 * int(rng.integers(0, 4)) + rng.uniform(-12,12))
        scale=float(rng.uniform(.92,1.07))
        tx,ty=rng.uniform(-4,4,size=2)
        mat=cv2.getRotationMatrix2D((64,64),angle,scale)
        mat[:,2]+=[tx,ty]
        out=cv2.warpAffine(base,mat,(128,128),flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
        if rng.random()<.35: out=cv2.flip(out,1)
        alpha=float(rng.uniform(.85,1.13))
        beta=float(rng.uniform(-10,10))
        out=cv2.convertScaleAbs(out,alpha=alpha,beta=beta)
        yield out


def train(dataset=DATASET, model_path=MODEL_FILE, variants_per_image=32):
    """Train an SVM on labelled originals + synthetic transforms, then save it."""
    rng=np.random.default_rng(2026)
    X,y=[],[]
    originals={}
    for label in CLASSES:
        folder=Path(dataset)/label.lower()
        paths=sorted(p for p in folder.glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        if not paths:
            raise ValueError(f'Missing labelled example for {label}: {folder}')
        originals[label]=len(paths)
        for p in paths:
            img=decode(p.read_bytes())
            for a in augment(img,rng,variants_per_image):
                X.append(features(a))
                y.append(label)
    # Balanced SVM; scores are not statistical confidence or a validated accuracy.
    model=make_pipeline(StandardScaler(),SVC(C=1.5,kernel='rbf',gamma='scale',class_weight='balanced'))
    model.fit(np.asarray(X,np.float32),np.asarray(y))
    package={'model':model,'version':MODEL_VERSION,'classes':CLASSES,
             'original_counts':originals,'augmented_samples':len(y),
             'warning':'Prototype dataset with real labelled examples. Generalization on unseen photos has not been independently validated.'}
    with open(model_path,'wb') as f: pickle.dump(package,f,protocol=pickle.HIGHEST_PROTOCOL)
    return package


def load(model_path=MODEL_FILE):
    with open(model_path,'rb') as f: package=pickle.load(f)
    if package.get('version') != MODEL_VERSION: raise ValueError('Model version mismatch. Retrain the prototype.')
    return package


def predict(package, img):
    """Rotation-aware ensemble inference over the same model.

    An SVM trained on uneven and very small class samples cannot be validated. This
    check looks for agreement across 90-degree rotations and reflections and
    abstains instead of showing an overconfident class when they disagree.
    """
    base = normalize(img)
    views = [np.rot90(base, k).copy() for k in range(4)]
    views += [cv2.flip(view, 1) for view in views]
    X = np.asarray([features(view) for view in views], dtype=np.float32)
    votes = [str(x) for x in package['model'].predict(X)]
    tally = {name: votes.count(name) for name in CLASSES}
    label = max(CLASSES, key=lambda name: tally[name])
    agreement = tally[label] / len(votes)
    # Abstention reduces unsupported positive claims, but is not a statistical confidence estimate.
    is_consistent = tally[label] >= 6
    return {
        'label': label if is_consistent else 'Uncertain',
        'candidate': label,
        'agreement': agreement,
        'consistent': is_consistent,
        'note': ('Tentative rotation-consistent match; not independently validated.'
                 if is_consistent else
                 'Different orientations produce conflicting labels. Add more real training examples.'),
    }


if __name__=='__main__':
    p=train()
    print('Saved:',MODEL_FILE)
    print('Originals:',p['original_counts'],'synthetic training samples:',p['augmented_samples'])
