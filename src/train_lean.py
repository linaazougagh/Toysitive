import argparse, json, zipfile, io, collections
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import balanced_accuracy_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def crop_toy(image):
    rgb = np.asarray(image.convert("RGB"))
    m = (rgb.max(axis=2).astype(float)-rgb.min(axis=2)) > 40
    m = ndi.binary_dilation(m, iterations=3)
    labs,n=ndi.label(m)
    if n:
        counts=np.bincount(labs.ravel());counts[0]=0
        iy,ix=np.where(labs==counts.argmax())
        if len(ix):
            l,r,t,b=ix.min(),ix.max()+1,iy.min(),iy.max()+1
            cx,cy=(l+r)/2,(t+b)/2
            side=max(r-l,b-t)*1.30
            box=(max(0,int(cx-side/2)),max(0,int(cy-side/2)),min(image.width,int(cx+side/2)),min(image.height,int(cy+side/2)))
            return image.crop(box).resize((128,128))
    return image.resize((128,128))

def features(image):
    crop=crop_toy(image)
    hsv=np.asarray(crop.convert("HSV"))
    gray=ndi.median_filter(np.asarray(crop.convert("L")),size=3).astype(float)/255
    gy,gx=np.gradient(gray)
    mag=np.hypot(gx,gy)
    angle=((np.arctan2(gy,gx)%np.pi)*9/np.pi).astype(int).clip(0,8)
    v=[]
    for i in range(4):
        for j in range(4):
            y,x=i*32,j*32
            sl=np.s_[y:y+32,x:x+32]
            p=gray[sl];sat=hsv[sl][...,1];hue=hsv[sl][...,0]
            gh=np.histogram(p,bins=8,range=(0,1))[0]/p.size
            sh=np.histogram(sat,bins=8,range=(0,256))[0]/p.size
            hh=np.histogram(hue[sat>60],bins=12,range=(0,256))[0]/p.size
            hog=np.bincount(angle[sl].ravel(),weights=mag[sl].ravel(),minlength=9)
            hog=hog/(hog.sum()+1e-8)
            v.extend(np.r_[gh,sh,hh,hog,p.mean(),p.std(),mag[sl].mean(),(sat>60).mean()])
    return np.asarray(v,dtype=np.float32)

def load(archive):
    rows=[]; X=[]; seen={}
    with zipfile.ZipFile(archive) as z:
        for split in ('train','valid','test'):
            d=json.loads(z.read(f'{split}/_annotations.coco.json'))
            cat={c['id']:c['name'] for c in d['categories']}
            ann=collections.defaultdict(set)
            for a in d['annotations']: ann[a['image_id']].add(a['category_id'])
            for i in d['images']:
                if len(ann[i['id']])!=1: continue
                c=next(iter(ann[i['id']]))
                if c not in range(1,6):continue
                group=(i.get("extra",{}).get("name",i["file_name"].split(".rf.")[0]),c)
                previous=seen.setdefault(group,split)
                if previous!=split: raise ValueError(f"Source overlap: {group}")
                if split=='train' and c!=1:continue
                path=split+'/'+i['file_name']
                img=Image.open(io.BytesIO(z.read(path))).convert('RGB')
                X.append(features(img))
                rows.append(dict(split=split,label=int(c!=1),defect=cat[c],path=path,origin=i['extra']['name']))
    return np.stack(X),pd.DataFrame(rows)
def threshold_for(y,s):
    u=np.unique(s)
    ts=np.r_[np.nextafter(u[0],-np.inf),(u[:-1]+u[1:])/2,u[-1]]
    return max(ts,key=lambda t:(balanced_accuracy_score(y,s>t),recall_score(y,s>t,zero_division=0)))

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--output-root",type=Path,default=root)
    args=parser.parse_args()
    if args.archive is None:
        candidates=list((root/"data"/"raw").glob("*LEAN*TRONIC*.zip"))
        if len(candidates)!=1:
            raise FileNotFoundError("Place one LEAN TRONIC ZIP in data/raw.")
        archive=candidates[0]
    else:
        archive=args.archive
    out=args.output_root
    (out/"models").mkdir(parents=True,exist_ok=True)
    (out/"reports").mkdir(parents=True,exist_ok=True)
    X,df=load(archive)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite features")
    print(df.groupby(["split","label"]).size(),flush=True)
    print("Feature matrix:",X.shape,flush=True)
    tr=df.split=="train";va=df.split=="valid";te=df.split=="test"
    if not (df.loc[tr,"label"]==0).all():
        raise ValueError("Training must use healthy images only")
    bundle={"models":{},"feature_count":X.shape[1],"dataset":archive.name,
            "scope":"Single blue construction toy car; controlled background"}
    reports=[];predictions=[]
    for name,model in [
        ("OneClassSVM",make_pipeline(StandardScaler(),OneClassSVM(nu=.05,gamma="scale"))),
        ("IsolationForest",IsolationForest(n_estimators=100,random_state=42,n_jobs=-1))
    ]:
        model.fit(X[tr])
        val_scores=-model.score_samples(X[va]);val_y=df.label[va]
        threshold=float(threshold_for(val_y,val_scores))
        val_bacc=balanced_accuracy_score(val_y,val_scores>threshold)
        test_scores=-model.score_samples(X[te]);y=df.label[te];pred=test_scores>threshold
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        result=dict(algorithm=name,validation_balanced_accuracy=val_bacc,
                    accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                    recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
                    auroc=roc_auc_score(y,test_scores),balanced_accuracy=balanced_accuracy_score(y,pred),
                    false_positive_rate=fp/max(tn+fp,1),TN=tn,FP=fp,FN=fn,TP=tp)
        reports.append(result)
        print("\n",name,flush=True)
        for k,v in result.items():
            if k!="algorithm": print(k,":",v,flush=True)
        bundle["models"][name]={"model":model,"threshold":threshold}
        p=df.loc[te].copy()
        p["algorithm"]=name;p["score"]=test_scores;p["threshold"]=threshold;p["prediction"]=pred.astype(int)
        predictions.append(p)
    joblib.dump(bundle,out/"models"/"lean_models.joblib",compress=3)
    pd.DataFrame(reports).to_csv(out/"reports"/"lean_evaluation.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/"reports"/"lean_test_predictions.csv",index=False)
    df.to_csv(out/"reports"/"lean_manifest.csv",index=False)
    print("\nLEAN TRONIC - Training completed")
    print("Saved: models/lean_models.joblib")
    print("Saved: reports/lean_evaluation.csv")

if __name__=="__main__":
    main()
