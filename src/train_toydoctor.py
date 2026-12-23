"""Complementary supervised diagnostic for the single LEAN TRONIC toy model.
Does not replace the healthy-only anomaly detectors from train_lean.py.
"""
import argparse, io, json, zipfile, collections
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score

CLASSES = {1:"correcto",2:"falta parabrisas",3:"falta paragolpes delantero",4:"falta paragolpes trasero",5:"falta rueda"}
NAMES = {1:"Aucun défaut connu proposé",2:"Pare-brise manquant",3:"Pare-chocs avant manquant",4:"Pare-chocs arrière manquant",5:"Roue manquante"}

def crop_with_box(image):
    """Color based foreground crop, independent from annotations."""
    image=image.convert("RGB")
    small=ImageOps.contain(image,(320,320))
    rgb=np.asarray(small,dtype=np.int16)
    m=(rgb.max(axis=2)-rgb.min(axis=2))>40
    m=ndi.binary_dilation(m,iterations=2)
    labels,n=ndi.label(m)
    box=(0,0,image.width,image.height)
    if n:
        counts=np.bincount(labels.ravel());counts[0]=0
        iy,ix=np.where(labels==counts.argmax())
        if len(ix):
            l,r,t,b=ix.min(),ix.max()+1,iy.min(),iy.max()+1
            cx,cy=(l+r)/2,(t+b)/2
            side=max(r-l,b-t)*1.50
            sx=image.width/small.width;sy=image.height/small.height
            trial=(max(0,int((cx-side/2)*sx)),max(0,int((cy-side/2)*sy)),
                   min(image.width,int((cx+side/2)*sx)),min(image.height,int((cy+side/2)*sy)))
            if trial[2]>trial[0] and trial[3]>trial[1]:box=trial
    return image.crop(box).resize((128,128),Image.Resampling.BILINEAR),box

def descriptor(crop):
    low=np.asarray(crop.resize((24,24),Image.Resampling.BILINEAR),dtype=np.float32)/255
    hsv=np.asarray(crop.convert("HSV"))
    gray=ndi.median_filter(np.asarray(crop.convert("L"),dtype=np.float32),size=3)/255
    gy,gx=np.gradient(gray)
    mag=np.hypot(gx,gy); angle=((np.arctan2(gy,gx)%np.pi)*9/np.pi).astype(int).clip(0,8)
    output=[low.ravel()]
    for y in range(0,128,32):
        for x in range(0,128,32):
            sl=np.s_[y:y+32,x:x+32]
            p=gray[sl];sat=hsv[sl][...,1];hue=hsv[sl][...,0]
            gh=np.histogram(p,bins=8,range=(0,1))[0]/p.size
            sh=np.histogram(sat,bins=8,range=(0,256))[0]/p.size
            hh=np.histogram(hue[sat>60],bins=12,range=(0,256))[0]/p.size
            hog=np.bincount(angle[sl].ravel(),weights=mag[sl].ravel(),minlength=9)
            hog=hog/(hog.sum()+1e-8)
            output.append(np.r_[gh,sh,hh,hog,p.mean(),p.std(),mag[sl].mean(),(sat>60).mean()])
    return np.concatenate(output).astype(np.float32)

def normalized_bbox(bbox,crop_box):
    l,t,r,b=crop_box;w=max(r-l,1);h=max(b-t,1)
    x,y,bw,bh=bbox
    return np.array([(x+bw/2-l)/w,(y+bh/2-t)/h,bw/w,bh/h],dtype=np.float32)

def absolute_bbox(box,crop_box,image_size):
    cx,cy,w,h=box;l,t,r,b=crop_box
    cw,ch=r-l,b-t
    x1=np.clip(l+(cx-w/2)*cw,0,image_size[0]-1)
    y1=np.clip(t+(cy-h/2)*ch,0,image_size[1]-1)
    x2=np.clip(l+(cx+w/2)*cw,x1+1,image_size[0])
    y2=np.clip(t+(cy+h/2)*ch,y1+1,image_size[1])
    return [float(x1),float(y1),float(x2-x1),float(y2-y1)]

def iou(a,b):
    ax,ay,aw,ah=a;bx,by,bw,bh=b
    ix=max(0,min(ax+aw,bx+bw)-max(ax,bx))
    iy=max(0,min(ay+ah,by+bh)-max(ay,by))
    return ix*iy/max(aw*ah+bw*bh-ix*iy,1e-8)

def crop_jpeg(crop):
    buf=io.BytesIO();crop.save(buf,"JPEG",quality=88);return buf.getvalue()

def infer(image,bundle):
    crop,box=crop_with_box(image)
    x=descriptor(crop).reshape(1,-1)
    prob=bundle["classifier"].predict_proba(x)[0]
    i=int(np.argmax(prob)); label=int(bundle["classifier"].classes_[i])
    confidence=float(prob[i])
    region=None
    if label in bundle["regressors"]:
        region=absolute_bbox(bundle["regressors"][label].predict(x)[0],box,image.size)
    # Compare against the nearest healthy TRAIN crop, never a test reference.
    bank=bundle["reference_features"]
    distance=np.mean((bank-x[0])**2,axis=1)
    idx=int(distance.argmin())
    ref=Image.open(io.BytesIO(bundle["reference_images"][idx])).convert("RGB")
    return {"label":label,"type":NAMES[label],"vote":confidence,"bbox":region,
            "reference":ref,"reference_path":bundle["reference_paths"][idx],"crop":crop}

def draw_prediction(image,result):
    im=image.copy().convert("RGB")
    d=ImageDraw.Draw(im)
    if result["bbox"] is not None:
        x,y,w,h=result["bbox"]
        # Marker corresponds to a model estimate, not a dataset annotation.
        d.rectangle((int(x),int(y),int(x+w),int(y+h)),outline="#FF453A",width=max(3,im.width//140))
    return im

def load_data(archive):
    X=[];rows=[];refs=[];rx=[]
    with zipfile.ZipFile(archive) as z:
        seen={}
        for split in ("train","valid","test"):
            data=json.loads(z.read(f"{split}/_annotations.coco.json"))
            anns=collections.defaultdict(list)
            for a in data["annotations"]:anns[a["image_id"]].append(a)
            for i in data["images"]:
                ann=anns[i["id"]]
                labels=set(a["category_id"] for a in ann)
                if len(labels)!=1:continue
                c=next(iter(labels))
                if c not in CLASSES:continue
                group=(i.get("extra",{}).get("name",i["file_name"].split(".rf.")[0]),c)
                if seen.setdefault(group,split)!=split:raise ValueError(f"Cross-split source: {group}")
                path=split+"/"+i["file_name"]
                im=Image.open(io.BytesIO(z.read(path))).convert("RGB")
                crop,box=crop_with_box(im)
                x=descriptor(crop)
                boxes=[a["bbox"] for a in ann if a.get("bbox") and a["bbox"][2]>0 and a["bbox"][3]>0]
                main=max(boxes,key=lambda b:b[2]*b[3]) if boxes else None
                X.append(x);rows.append(dict(split=split,label=c,path=path,crop_box=box,size=im.size,bboxes=boxes,
                                            target=normalized_bbox(main,box) if main is not None else None))
                if split=="train" and c==1:
                    rx.append(x);refs.append((path,crop_jpeg(crop)))
            print("Extracted",split,flush=True)
    return np.stack(X),rows,np.stack(rx),refs

def evaluate(clf,reg,X,rows,split):
    idx=[i for i,r in enumerate(rows) if r["split"]==split]
    p=clf.predict(X[idx]);y=np.array([rows[i]["label"] for i in idx])
    scores=[];out=[]
    for i,pred in zip(idx,p):
        row=rows[i];box=None;overlap=None
        if pred in reg:box=absolute_bbox(reg[pred].predict(X[i:i+1])[0],row["crop_box"],row["size"])
        if row["label"]!=1:
            overlap=max([iou(box,b) for b in row["bboxes"]],default=0) if box is not None and pred==row["label"] else 0
            scores.append(overlap)
        out.append({"split":split,"image":row["path"],"actual":int(row["label"]),"predicted":int(pred),"box":str(box),"type_and_iou":overlap})
    return {"split":split,"images":len(y),"type_accuracy":accuracy_score(y,p),
       "balanced_accuracy":balanced_accuracy_score(y,p),"macro_f1":f1_score(y,p,average="macro"),
       "anomaly_recall":recall_score(y!=1,p!=1),"type_and_mean_iou":float(np.mean(scores)),
       "type_and_iou_at_0_3":float(np.mean(np.array(scores)>=.3))},out

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--output-root",type=Path,default=root)
    args=parser.parse_args()
    files=list((root/"data"/"raw").glob("*LEAN*TRONIC*.zip"))
    archive=args.archive or (files[0] if len(files)==1 else None)
    if archive is None:raise FileNotFoundError("Place LEAN TRONIC ZIP in data/raw.")
    X,rows,rx,refs=load_data(archive)
    tr=np.array([r["split"]=="train" for r in rows]);y=np.array([r["label"] for r in rows])
    clf=ExtraTreesClassifier(n_estimators=180,max_features="sqrt",class_weight="balanced",random_state=42,n_jobs=-1)
    clf.fit(X[tr],y[tr])
    regressors={}
    for c in range(2,6):
        idx=[i for i,r in enumerate(rows) if r["split"]=="train" and r["label"]==c and r["target"] is not None]
        reg=ExtraTreesRegressor(n_estimators=120,max_features=.5,random_state=42,n_jobs=-1)
        reg.fit(X[idx],np.stack([rows[i]["target"] for i in idx]))
        regressors[c]=reg
    bundle={"classifier":clf,"regressors":regressors,"reference_features":rx,
            "reference_paths":[r[0] for r in refs],"reference_images":[r[1] for r in refs],
            "dataset":archive.name,"scope":"One blue construction toy car; supervised auxiliary model"}
    (args.output_root/"models").mkdir(parents=True,exist_ok=True)
    (args.output_root/"reports").mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,args.output_root/"models"/"toydoctor_supervised.joblib",compress=3)
    metrics=[];preds=[]
    for split in ("valid","test"):
        m,p=evaluate(clf,regressors,X,rows,split);metrics.append(m);preds.extend(p);print(m,flush=True)
    pd.DataFrame(metrics).to_csv(args.output_root/"reports"/"toydoctor_supervised_metrics.csv",index=False)
    pd.DataFrame(preds).to_csv(args.output_root/"reports"/"toydoctor_supervised_predictions.csv",index=False)
    print("TOY DOCTOR - Auxiliary diagnostic trained")
    print("Saved: models/toydoctor_supervised.joblib")
if __name__=="__main__":main()
