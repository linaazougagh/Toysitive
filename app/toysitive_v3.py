"""TOYSITIVE V3 - local academic prototype. Run from TOYSITIVE/app."""
from pathlib import Path
import sys, json, zipfile, io, hashlib, sqlite3, uuid, html, base64, os
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage as ndi
import joblib
import streamlit as st

ROOT = Path(os.environ.get("TOYSITIVE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from train_lean import features, crop_toy
from train_toydoctor import infer as diagnose, draw_prediction, crop_with_box, NAMES

RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
DB = REPORTS / "toysitive_inspections.sqlite3"
CATEGORIES = ["Voiture miniature", "Lapin", "Panda", "Peluche", "Poupée", "Autre jouet"]
DECISIONS = ["En attente de contrôle", "Réparation à envisager", "Écarter du don", "Contrôle visuel terminé — autres contrôles requis"]
DEFECT_NAMES = {"correcto": "Aucun défaut annoté", "falta parabrisas": "Pare-brise manquant", "falta paragolpes delantero": "Pare-chocs avant manquant", "falta paragolpes trasero": "Pare-chocs arrière manquant", "falta rueda": "Roue manquante"}
FIELDS = ["id","toy_id","category","source","is_demo","stage","date","algorithm","score","threshold","signal","decision","note","image_hash"]

CSS = """
<style>
:root { --ink:#243e37; --green:#157b65; --cream:#fbfaf5; --muted:#637b73; }
.stApp { background:#fbfaf5; color:#243e37; }
[data-testid="stSidebar"] { background:#173d35; border-right:0; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#f4f8ef !important; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:9px 5px; font-weight:600; }
[data-testid="stSidebar"] hr { border-color:#ffffff30; }
.block-container { max-width:1200px; padding-top:2.2rem; padding-bottom:3rem; }
h1,h2,h3 { color:#243e37; letter-spacing:-.025em; }
[data-testid="stMetric"] { background:#ffffff; border:1px solid #dfe8e1; border-radius:16px; padding:16px; }
[data-testid="stMetricValue"] { color:#157b65; font-weight:750; }
[data-testid="stMetricLabel"] { color:#51665e; }
[data-testid="stImage"] img { border-radius:12px; }
.stButton button[kind="primary"], .stDownloadButton button { background:#157b65; color:white; border:1px solid #157b65; border-radius:10px; font-weight:650; }
.stButton button:hover,.stDownloadButton button:hover { border-color:#157b65; }
.hero { padding:29px 32px; border-radius:22px; background:#17463c; color:#fff; margin-bottom:23px; }
.hero h1 { font-size:2.45rem; line-height:1.13; margin:8px 0; color:white; }
.hero p { color:#e0eee7; max-width:720px; margin:10px 0 0; }
.kicker { font-size:.77rem; letter-spacing:.13em; font-weight:700; color:#c3e4cc; }
.softcard { padding:19px; background:#fff; border:1px solid #dee8df; border-radius:15px; min-height:116px; }
.softcard strong { font-size:1.1rem; color:#17463c; }
.softcard p { font-size:.91rem; color:#637b73; margin-top:8px; }
.brand { padding:4px 0 8px; font-size:1.65rem; font-weight:800; letter-spacing:.03em; color:#f9fff3; }
.brand span { color:#bce9a1 !important; }
.small { font-size:.85rem; color:#637b73; }
</style>
"""

def root_folder():
    REPORTS.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS inspections (
          id TEXT PRIMARY KEY, toy_id TEXT NOT NULL, category TEXT NOT NULL,
          source TEXT NOT NULL, is_demo INTEGER NOT NULL, stage TEXT NOT NULL,
          date TEXT NOT NULL, algorithm TEXT NOT NULL, score REAL, threshold REAL,
          signal TEXT NOT NULL, decision TEXT NOT NULL, note TEXT NOT NULL,
          image_hash TEXT NOT NULL, image_blob BLOB NOT NULL, reference_blob BLOB
        )""")

def photo_bytes(image):
    buf = io.BytesIO()
    ImageOps.contain(image.convert("RGB"), (1000,1000)).save(buf, "JPEG", quality=88)
    return buf.getvalue()

def open_photo(data):
    with Image.open(io.BytesIO(data)) as img:
        out = ImageOps.exif_transpose(img).convert("RGB")
        out.thumbnail((1600,1600))
        return out

def save_inspection(result, toy_id, stage, decision, note):
    root_folder()
    pic = photo_bytes(result["image"])
    ref = photo_bytes(result["reference"]) if result.get("reference") is not None else None
    entry = dict(id=uuid.uuid4().hex[:16], toy_id=toy_id.strip(), category=result["category"],
                 source=result["source"], is_demo=int(result["is_demo"]), stage=stage,
                 date=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                 algorithm=result["algorithm"], score=result.get("score"), threshold=result.get("threshold"),
                 signal=result["signal"], decision=decision, note=note,
                 image_hash=hashlib.sha256(pic).hexdigest())
    if not entry["toy_id"] or len(entry["toy_id"])>80:
        raise ValueError("Identifiant de jouet invalide.")
    with sqlite3.connect(DB) as con:
        con.execute("INSERT INTO inspections ("+",".join(FIELDS)+",image_blob,reference_blob) VALUES ("+
                    ",".join(["?"]*(len(FIELDS)+2))+")",
                    [entry[k] for k in FIELDS]+[pic, ref])
    return entry["id"]

def history():
    root_folder()
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query("SELECT "+",".join(FIELDS)+" FROM inspections ORDER BY date,id",con)

def saved_photo(entry_id):
    with sqlite3.connect(DB) as con:
        row = con.execute("SELECT image_blob FROM inspections WHERE id=?",(entry_id,)).fetchone()
    return open_photo(row[0]) if row else None

def locate(pattern):
    files = sorted(RAW.glob(pattern))
    return files[0] if files else None

@st.cache_resource
def load_models(path, modified):
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def coco_index(path, modified, splits):
    rows=[]
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        for split in splits:
            member=f"{split}/_annotations.coco.json"
            if member not in names:
                continue
            data=json.loads(z.read(member))
            cats={c["id"]:c["name"] for c in data["categories"]}
            anns=defaultdict(list)
            for a in data["annotations"]:
                anns[a["image_id"]].append({"category":cats[a["category_id"]],"bbox":a.get("bbox")})
            for i in data["images"]:
                filename=f"{split}/{i['file_name']}"
                if filename in names:
                    labels=sorted(set(a["category"] for a in anns[i["id"]]))
                    rows.append({"path":filename,"split":split,"labels":labels,"annotations":anns[i["id"]]})
    return rows

@st.cache_data(show_spinner=False)
def zip_photo(path, modified, member):
    with zipfile.ZipFile(path) as z:
        return z.read(member)

def get_zip_image(path, member):
    return open_photo(zip_photo(str(path),path.stat().st_mtime,member))

def gallery_crop(image, annotation):
    box=annotation.get("bbox")
    if not box:
        return ImageOps.fit(image,(420,300))
    x,y,w,h=box
    pad=max(w,h)*.12
    l=max(0,int(x-pad));t=max(0,int(y-pad))
    r=min(image.width,int(x+w+pad));b=min(image.height,int(y+h+pad))
    if r<=l or b<=t:
        return ImageOps.fit(image,(420,300))
    return ImageOps.pad(image.crop((l,t,r,b)),(420,300),color="#f5f3ed")

def annotated(image,row):
    canvas=image.copy()
    draw=ImageDraw.Draw(canvas)
    for a in row["annotations"]:
        if a["category"]=="correcto" or not a.get("bbox"):
            continue
        x,y,w,h=a["bbox"]
        draw.rectangle((x,y,x+w,y+h),outline="#ef4444",width=max(3,image.width//130))
    return canvas

def canvas(image,size=320):
    return np.asarray(ImageOps.pad(image.convert("RGB"),(size,size),color=(128,128,128)),dtype=np.float32)/255

def compare_photos(reference, inspected):
    """Translation-only phase registration, then exploratory RGB difference."""
    a,b=canvas(reference),canvas(inspected)
    ga=a.mean(axis=2);gb=b.mean(axis=2)
    fa=ga-ndi.gaussian_filter(ga,3)
    fb=gb-ndi.gaussian_filter(gb,3)
    window=np.outer(np.hanning(ga.shape[0]),np.hanning(ga.shape[1]))
    fft=np.fft.fft2(fa*window)*np.conj(np.fft.fft2(fb*window))
    if np.max(np.abs(fft))<1e-8:
        return {"ok":False,"reason":"Images sans texture suffisante."}
    corr=np.fft.ifft2(fft/(np.abs(fft)+1e-10)).real
    dy,dx=np.unravel_index(corr.argmax(),corr.shape)
    if dy>ga.shape[0]//2:dy-=ga.shape[0]
    if dx>ga.shape[1]//2:dx-=ga.shape[1]
    if max(abs(dx),abs(dy))>30:
        return {"ok":False,"reason":"Décalage trop important : reprendre les photos."}
    shifted=ndi.shift(b,(dy,dx,0),order=1,mode="nearest",prefilter=False)
    valid=ndi.shift(np.ones_like(ga),(dy,dx),order=0,mode="constant",cval=0)>0.5
    fc=shifted.mean(axis=2);fc=fc-ndi.gaussian_filter(fc,3)
    q=float(np.corrcoef(fa[valid],fc[valid])[0,1])
    if not np.isfinite(q) or q<.65:
        return {"ok":False,"reason":"Photos insuffisamment comparables (pose, cadre ou lumière)."}
    delta=ndi.median_filter(np.mean(np.abs(a-shifted),axis=2),size=3)
    mask=(delta>0.16)&valid
    labs,n=ndi.label(mask)
    if n:
        counts=np.bincount(labs.ravel()); keep=counts>=24;keep[0]=False;mask=keep[labs]
    overlay=shifted.copy()
    overlay[mask]=overlay[mask]*.4+np.array([1,.21,.18],dtype=np.float32)*.6
    as_image=lambda arr:Image.fromarray(np.uint8(np.clip(arr,0,1)*255))
    return {"ok":True,"aligned":as_image(shifted),"overlay":as_image(overlay),"quality":q,
            "fraction":float(mask.sum()/max(valid.sum(),1)),"dx":int(dx),"dy":int(dy)}

def fingerprint(*values):
    h=hashlib.sha256()
    for v in values:
        h.update(v if isinstance(v,bytes) else str(v).encode())
        h.update(b"\0")
    return h.hexdigest()

def hero(title,subtitle,kicker="TOYSITIVE • VISION & SOLIDARITÉ"):
    st.markdown(f'<div class="hero"><div class="kicker">{html.escape(kicker)}</div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)

def go_doctor():
    st.session_state["nav_page"]="Toy Doctor"

def home():
    hero("Une seconde vie pour chaque jouet.","Inspecter, réparer et documenter les jouets destinés aux dons, avec une assistance visuelle et une décision humaine.")
    st.button("Démarrer une inspection",type="primary",on_click=go_doctor,key="home_cta")
    h=history()
    live=h[h.is_demo==0]
    c1,c2,c3=st.columns(3)
    c1.metric("Jouets enregistrés",live.toy_id.nunique())
    c2.metric("Inspections réelles/importées",len(live))
    c3.metric("Exercices de démonstration",int((h.is_demo==1).sum()))
    st.subheader("Des jouets, pas seulement des pixels")
    archive=locate("toys.v1i.coco*.zip")
    if archive:
        try:
            rows=coco_index(str(archive),archive.stat().st_mtime,("valid","test","train"))
            cols=st.columns(3)
            for col,(label,title) in zip(cols,[("Car","Voitures miniatures"),("Rabbit","Figurines lapins"),("Panda","Figurines pandas")]):
                with col:
                    row=next((r for r in rows if label in r["labels"]),None)
                    if row:
                        im=get_zip_image(archive,row["path"])
                        an=next(a for a in row["annotations"] if a["category"]==label)
                        st.image(gallery_crop(im,an),caption=title)
                    else:
                        st.caption(title+" — non disponible")
            st.caption("Exemples du dataset Toys Roboflow (khn, CC BY 4.0). L'état des jouets n'est pas annoté.")
        except Exception as exc:st.warning(f"Galerie indisponible : {exc}")
    else:st.info("Ajoute le ZIP Toys Roboflow dans data/raw pour afficher les photos.")
    st.subheader("Parcours d'une inspection")
    cols=st.columns(3)
    for col,(a,b) in zip(cols,[("1 · Inspecter","Analyse expérimentale ou comparaison de deux photos."),("2 · Vérifier","Un bénévole observe le jouet et consigne sa décision."),("3 · Suivre","Passeport, historique et nouvelle inspection après intervention.")]):
        with col:st.markdown(f'<div class="softcard"><strong>{a}</strong><p>{b}</p></div>',unsafe_allow_html=True)
    st.info("Prototype académique : aucune décision automatique de donation et aucune certification de sécurité.")

def review_form(result):
    st.divider()
    st.subheader("Validation humaine & passeport")
    st.caption("L'enregistrement ajoute une photo et une inspection à l'historique local. Les exemples des datasets sont identifiés comme démonstrations.")
    key=result["key"][:12]
    with st.form("review_"+key):
        toy_id=st.text_input("Identifiant du jouet",value="DEMO-001" if result["is_demo"] else "",placeholder="Ex. TOY-001")
        stage=st.radio("Étape",["Inspection initiale","Après intervention"],horizontal=True)
        decision=st.selectbox("Avis du bénévole",DECISIONS)
        note=st.text_area("Observations / réparation effectuée",placeholder="Décrire ce qui a réellement été observé.")
        consent=st.checkbox("J'accepte d'enregistrer localement cette photo et ces observations.")
        submit=st.form_submit_button("Enregistrer dans le Donation Passport",type="primary")
    if submit:
        if not consent or not toy_id.strip():
            st.error("Renseigne l'identifiant et accepte l'enregistrement.")
        else:
            previous=history()
            initial=previous[(previous.toy_id==toy_id.strip())&(previous.is_demo==int(result["is_demo"]))&(previous.stage=="Inspection initiale")]
            if stage=="Après intervention" and initial.empty:
                st.error("Enregistre d'abord une inspection initiale du même jouet.")
                return
            try:
                entry=save_inspection(result,toy_id,stage,decision,note)
                st.success("Inspection enregistrée. Identifiant : "+entry)
            except Exception as exc: st.error(str(exc))

def ai_mode():
    st.subheader("Inspection IA — voiture LEAN TRONIC")
    st.caption("Modèle expérimental appris sur une seule voiture de construction bleue, dans un environnement contrôlé.")
    model_path=ROOT/"models"/"lean_models.joblib"
    if not model_path.exists():
        st.error("Lance d'abord src/train_lean.py.");return
    bundle=load_models(str(model_path),model_path.stat().st_mtime)
    archive=locate("*LEAN*TRONIC*.zip")
    algo=st.selectbox("Algorithme",["OneClassSVM","IsolationForest"],key="ai_algo")
    source=st.radio("Image à inspecter",["Exemple annoté LEAN TRONIC","Importer une photo du même modèle"],horizontal=True,key="ai_source")
    row=None;pic=None;data=None
    if source.startswith("Exemple"):
        if not archive:
            st.error("ZIP LEAN TRONIC absent de data/raw.");return
        rows=coco_index(str(archive),archive.stat().st_mtime,("test",))
        if not rows:
            st.error("Aucun exemple test trouvé.");return
        group=st.selectbox("Exemples",["Tous","Sains annotés","Défauts annotés"],key="ai_example_type")
        if group=="Sains annotés":rows=[r for r in rows if r["labels"]==["correcto"]]
        elif group=="Défauts annotés":rows=[r for r in rows if "correcto" not in r["labels"] and r["labels"]]
        if not rows:
            st.info("Aucun exemple dans ce groupe.");return
        selected=st.selectbox("Photo",range(len(rows)),format_func=lambda i:Path(rows[i]["path"]).name,key="ai_sample")
        row=rows[selected]
        data=zip_photo(str(archive),archive.stat().st_mtime,row["path"])
    else:
        f=st.file_uploader("Photo de la voiture",type=["jpg","jpeg","png","webp"],key="ai_photo")
        if f: data=f.getvalue()
    if not data:return
    try:pic=open_photo(data)
    except Exception:st.error("Image illisible.");return
    key=fingerprint(data,algo,source)
    a,b=st.columns(2)
    a.image(ImageOps.contain(pic,(360,360)),caption="Photo inspectée")
    b.image(crop_toy(pic).resize((320,320)),caption="Recadrage automatique (entrée du modèle)")
    if st.button("Analyser le jouet",type="primary",key="ai_run"):
        with st.spinner("Extraction des caractéristiques et inférence..."):
            info=bundle["models"][algo]
            vector=features(pic).reshape(1,-1)
            score=float(-info["model"].score_samples(vector)[0])
            threshold=float(info["threshold"])
            detected=score>threshold
            st.session_state["ai_result"]=dict(key=key,image=pic,reference=None,category="Voiture miniature",
                         source="Démonstration LEAN TRONIC" if row else "Photo importée — voiture",
                         is_demo=bool(row),algorithm=algo,score=score,threshold=threshold,
                         signal="Anomalie potentielle" if detected else "Alerte non déclenchée")
    result=st.session_state.get("ai_result")
    if result and result["key"]==key:
        if result["score"]>result["threshold"]:st.warning("Anomalie potentielle — vérifier les pièces du jouet.")
        else:st.info("Alerte non déclenchée. Un défaut peut malgré tout être présent.")
        x,y=st.columns(2)
        x.metric("Score du modèle",f'{result["score"]:.4f}')
        y.metric("Seuil calibré",f'{result["threshold"]:.4f}')
        st.caption("Le score n'est pas une probabilité. Performances limitées à un petit jeu de test.")
        if row:
            with st.expander("Voir l'annotation réelle (évaluation uniquement)"):
                st.write(", ".join(DEFECT_NAMES.get(v,v) for v in row["labels"]))
                st.image(annotated(pic,row),caption="Rectangle rouge : annotation de défaut, et non prédiction IA.")
        review_form(result)

def smart_mode():
    st.subheader("Inspection intelligente")
    st.caption("Voiture LEAN TRONIC : comparaison automatique avec une référence saine issue de l'entraînement, contrôle One-Class SVM / Isolation Forest et estimation supervisée du type et de la zone.")
    model_path=ROOT/"models"/"lean_models.joblib"
    diagnostic_path=ROOT/"models"/"toydoctor_supervised.joblib"
    if not model_path.exists() or not diagnostic_path.exists():
        st.error("Entraîne d'abord src/train_lean.py puis src/train_toydoctor.py.")
        return
    bundle=load_models(str(model_path),model_path.stat().st_mtime)
    diagnostic=load_models(str(diagnostic_path),diagnostic_path.stat().st_mtime)
    archive=locate("*LEAN*TRONIC*.zip")
    source=st.radio("Source",["Exemple annoté LEAN TRONIC","Importer une photo du même modèle"],horizontal=True,key="smart_source")
    row=None;data=None
    if source.startswith("Exemple"):
        if not archive:st.error("ZIP LEAN TRONIC absent.");return
        rows=coco_index(str(archive),archive.stat().st_mtime,("test",))
        group=st.selectbox("Cas de démonstration",["Défauts annotés","Sains annotés","Tous"],key="smart_group")
        if group=="Défauts annotés":rows=[r for r in rows if "correcto" not in r["labels"] and r["labels"]]
        elif group=="Sains annotés":rows=[r for r in rows if r["labels"]==["correcto"]]
        if not rows:st.info("Aucun exemple disponible.");return
        selected=st.selectbox("Choisir la photo",range(len(rows)),format_func=lambda i:Path(rows[i]["path"]).name,key="smart_sample")
        row=rows[selected]
        data=zip_photo(str(archive),archive.stat().st_mtime,row["path"])
    else:
        upload=st.file_uploader("Photo du même modèle de voiture bleue",type=["jpg","jpeg","png","webp"],key="smart_upload")
        if upload:data=upload.getvalue()
        st.info("Pour les autres voitures, peluches et figurines, utilise le mode comparaison avec référence.")
    if not data:return
    try:pic=open_photo(data)
    except Exception:st.error("Image illisible.");return
    selected_algo=st.selectbox("Détecteur appris uniquement sur des images saines",["OneClassSVM","IsolationForest"],key="smart_algorithm")
    key=fingerprint(data,selected_algo,source,"smart")
    with st.expander("Voir la photo originale",expanded=False):
        st.image(ImageOps.contain(pic,(480,480)))
    if st.button("Comparer et identifier la zone suspecte",type="primary",key="smart_run"):
        with st.spinner("Recherche d'une référence saine, analyse des caractéristiques et localisation..."):
            d=diagnose(pic,diagnostic)
            info=bundle["models"][selected_algo]
            score=float(-info["model"].score_samples(features(pic).reshape(1,-1))[0])
            threshold=float(info["threshold"])
            alarm=score>threshold
            det=d["label"]!=1
            signal=("Alerte du détecteur sain" if alarm else "Alerte du détecteur sain non déclenchée")+" | Hypothèse supervisée : "+d["type"]
            st.session_state["smart_result"]=dict(key=key,image=pic,reference=d["reference"],category="Voiture miniature",
                    source="Démonstration LEAN TRONIC" if row else "Photo importée — voiture",is_demo=bool(row),
                    algorithm=selected_algo+" + diagnostic supervisé",score=score,threshold=threshold,signal=signal,diagnostic=d)
    result=st.session_state.get("smart_result")
    if not result or result["key"]!=key:return
    d=result["diagnostic"]
    st.divider();st.subheader("Résultat de la comparaison")
    left,right=st.columns(2)
    with left:
        st.markdown("**Référence saine la plus proche**")
        st.image(d["reference"].resize((400,400)),caption="Photo normale d'entraînement — pose proche estimée")
    with right:
        st.markdown("**Jouet inspecté & région prédite**")
        annotated_photo=draw_prediction(pic,d)
        _,cropbox=crop_with_box(pic)
        if d["bbox"] is not None:
            x,y,w,h=d["bbox"]
            cropbox=(int(max(0,min(cropbox[0],x-5))),int(max(0,min(cropbox[1],y-5))),
                     int(min(pic.width,max(cropbox[2],x+w+5))),int(min(pic.height,max(cropbox[3],y+h+5))))
        caption="Rectangle rouge : estimation du modèle, non annotation réelle." if d["bbox"] is not None else "Aucune région défectueuse proposée."
        st.image(ImageOps.pad(annotated_photo.crop(cropbox),(400,400),color="#f5f3ed"),caption=caption)
    defect=d["label"]!=1
    if defect:st.warning("Défaut suspecté : "+d["type"])
    else:st.info("Aucun des quatre défauts connus n'est proposé par le classifieur. Contrôle humain nécessaire.")
    a,b,c=st.columns(3)
    a.metric("Vote du classifieur",f'{d["vote"]:.0%}')
    b.metric("Score de détection",f'{result["score"]:.4f}')
    c.metric("Seuil calibré",f'{result["threshold"]:.4f}')
    st.caption("Le vote des arbres n'est pas une probabilité calibrée. La classification/localisation auxiliaire est supervisée : elle ne remplace pas le modèle One-Class SVM ou Isolation Forest.")
    if defect!=(result["score"]>result["threshold"]):
        st.warning("Les deux méthodes ne sont pas d'accord : vérifier visuellement le jouet.")
    if row:
        with st.expander("Évaluation : afficher l'annotation réelle séparément"):
            st.write(", ".join(DEFECT_NAMES.get(v,v) for v in row["labels"]))
            st.image(annotated(pic,row),caption="Masque rectangulaire provenant des annotations COCO du dataset.")
    review_form(result)

def reference_mode():
    st.subheader("Inspection assistée — comparer deux photos")
    st.caption("Même modèle de jouet, même angle, même fond et éclairage. Le résultat est une carte exploratoire d'écarts, pas une certification ni un diagnostic.")
    source=st.radio("Source des photos",["Importer deux photos","Exemple annoté LEAN TRONIC"],horizontal=True,key="ref_source")
    a,b=st.columns(2)
    if source.startswith("Exemple"):
        archive=locate("*LEAN*TRONIC*.zip")
        if not archive:st.error("ZIP LEAN TRONIC absent.");return
        rows=coco_index(str(archive),archive.stat().st_mtime,("test",))
        clean=[r for r in rows if r["labels"]==["correcto"]]
        defects=[r for r in rows if r["labels"] and "correcto" not in r["labels"]]
        if not clean or not defects:st.error("Exemples annotés indisponibles.");return
        with a:
            i=st.selectbox("Référence annotée saine",range(len(clean)),format_func=lambda i:Path(clean[i]["path"]).name,key="ref_clean_lean")
        with b:
            j=st.selectbox("Photo annotée avec défaut",range(len(defects)),format_func=lambda j:", ".join(DEFECT_NAMES.get(v,v) for v in defects[j]["labels"])+" · "+Path(defects[j]["path"]).name,key="ref_defect_lean")
        d1=zip_photo(str(archive),archive.stat().st_mtime,clean[i]["path"])
        d2=zip_photo(str(archive),archive.stat().st_mtime,defects[j]["path"])
        category="Voiture miniature"
        demo=True
        st.caption("Deux acquisitions annotées d'un même modèle. Ce n'est pas la preuve d'une réparation du même objet.")
    else:
        category=st.selectbox("Type de jouet",CATEGORIES,key="ref_cat")
        with a: f1=st.file_uploader("Photo de référence saine",type=["png","jpg","jpeg","webp"],key="ref_healthy")
        with b: f2=st.file_uploader("Photo du jouet à inspecter",type=["png","jpg","jpeg","webp"],key="ref_query")
        if not f1 or not f2:
            st.info("Importe deux photos comparables. Tu peux utiliser ton propre jouet.");return
        d1,d2=f1.getvalue(),f2.getvalue()
        demo=st.checkbox("Ces photos sont uniquement un exercice de démonstration.",key="ref_demo")
    try:
        ref=open_photo(d1);pic=open_photo(d2)
    except Exception:st.error("Une image est illisible.");return
    a.image(ImageOps.contain(ref,(420,420)),caption="Référence saine (déclarée ou annotée)")
    b.image(ImageOps.contain(pic,(420,420)),caption="Jouet inspecté")
    confirmed=st.checkbox("Il s'agit du même modèle photographié sous un angle comparable.",key="ref_confirm")
    key=fingerprint(d1,d2,category,demo,source)
    if st.button("Comparer les photos",type="primary",disabled=not confirmed,key="ref_run"):
        comparison=compare_photos(ref,pic)
        st.session_state["ref_result"]=dict(key=key,image=pic,reference=ref,category=category,
               source="Comparaison de démonstration" if demo else "Comparaison de photos importées",
               is_demo=demo,algorithm="Comparaison RGB + alignement",score=None,threshold=None,
               signal="Écarts visuels exploratoires" if comparison["ok"] else "Comparaison non fiable",
               comparison=comparison)
    result=st.session_state.get("ref_result")
    if result and result["key"]==key and confirmed:
        info=result["comparison"]
        if info["ok"]:
            a,b=st.columns(2)
            a.image(info["aligned"],caption="Vue inspectée après alignement")
            b.image(info["overlay"],caption="Rouge : différences visuelles observées")
            st.metric("Pixels différents (seuil exploratoire)",f'{info["fraction"]:.1%}')
            st.caption("Les différences de lumière, position ou matière peuvent aussi apparaître en rouge.")
        else:st.warning(info["reason"]+" L'inspection humaine côte à côte reste possible.")
        review_form(result)

def doctor():
    hero("Toy Doctor","Observer les indices visuels et aider le bénévole à décider des vérifications nécessaires.","INSPECTION")
    mode=st.radio("Mode d'inspection",["Comparaison intelligente","Comparaison de deux photos"],horizontal=True)
    if mode=="Comparaison intelligente":smart_mode()
    else:reference_mode()

def choose_toy(h,key):
    if h.empty:return None
    options=list(h[["toy_id","is_demo"]].drop_duplicates().itertuples(index=False,name=None))
    chosen=st.selectbox("Jouet enregistré",options,format_func=lambda t:t[0]+(" · Démonstration" if t[1] else " · Photo importée"),key=key)
    return h[(h.toy_id==chosen[0])&(h.is_demo==chosen[1])].sort_values(["date","id"])

def journey():
    hero("Rescue Journey","Suivre le même jouet de sa première inspection à une nouvelle vérification après intervention.","SUIVI")
    selected=choose_toy(history(),"journey_toy")
    if selected is None:
        st.info("Aucune inspection enregistrée. Commence dans Toy Doctor.");return
    st.dataframe(selected[["date","stage","signal","decision","note"]],hide_index=True)
    first=selected[selected.stage=="Inspection initiale"]
    later=selected[selected.stage=="Après intervention"]
    if first.empty or later.empty:
        st.info("Ajoute une nouvelle inspection après intervention avec le même identifiant pour comparer les deux photos.");return
    before_id=st.selectbox("Inspection initiale",first.id.tolist(),format_func=lambda i:first.loc[first.id==i,"date"].iloc[0],key="journey_before")
    later=later[later.date>=first.loc[first.id==before_id,"date"].iloc[0]]
    if later.empty:st.warning("Aucune réinspection postérieure à cette inspection.");return
    after_id=st.selectbox("Inspection après intervention",later.id.tolist(),format_func=lambda i:later.loc[later.id==i,"date"].iloc[0],key="journey_after")
    before=first[first.id==before_id].iloc[0];after=later[later.id==after_id].iloc[0]
    a,b=st.columns(2)
    for col,r,title in [(a,before,"Avant"),(b,after,"Après")]:
        with col:
            st.subheader(title);im=saved_photo(r.id)
            if im:st.image(ImageOps.contain(im,(450,450)))
            st.caption(r.date);st.write(r.decision);st.write(r.note or "Aucune note")
    if before.image_hash==after.image_hash:
        st.warning("Les deux photos sont identiques : aucune amélioration visuelle ne peut être déduite.")
    if before.is_demo:
        st.warning("Parcours de démonstration : les images peuvent être des acquisitions distinctes, et non une vraie réparation.")
    st.info("Le suivi documente les inspections et les interventions déclarées. Il ne certifie pas qu'un jouet est réparé ou sûr.")

def passport_html(selected):
    last=selected.iloc[-1]
    esc=lambda x:html.escape("" if pd.isna(x) else str(x))
    im=saved_photo(last.id)
    b64=base64.b64encode(photo_bytes(im)).decode() if im is not None else ""
    rows="".join("<tr>"+"".join("<td>"+esc(r[k])+"</td>" for k in ["date","stage","algorithm","signal","decision","note"])+"</tr>" for _,r in selected.iterrows())
    return f"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>TOYSITIVE - Passeport</title><style>body{{font-family:Arial,sans-serif;color:#243e37;margin:35px}}header{{background:#17463c;color:white;padding:24px;border-radius:12px}}img{{max-width:220px;max-height:220px;margin:14px 0}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{border:1px solid #cfded6;padding:8px;text-align:left}}th{{background:#e5f3e9}}.notice{{background:#fff3d5;padding:12px}}</style><header><h1>TOYSITIVE — Donation Passport</h1><p>Jouet : {esc(last.toy_id)} | {esc(last.category)} | {"Démonstration" if last.is_demo else "Photo importée"}</p></header><img src="data:image/jpeg;base64,{b64}" alt="Dernière photographie"><h2>Dernière inspection</h2><p>{esc(last.date)} — {esc(last.decision)}</p><h2>Historique</h2><table><thead><tr><th>Date</th><th>Étape</th><th>Méthode</th><th>Signal</th><th>Avis humain</th><th>Notes</th></tr></thead><tbody>{rows}</tbody></table><p class="notice">Fiche de suivi académique, non assimilable à une certification de sécurité. Des vérifications humaines supplémentaires sont nécessaires avant le don.</p></html>"""

def passport():
    hero("Donation Passport","Une fiche de suivi pour chaque jouet. Exporter les observations et garder la traçabilité.","TRAÇABILITÉ")
    h=history()
    selected=choose_toy(h,"passport_toy")
    if selected is None:st.info("Enregistre une inspection depuis Toy Doctor pour créer un passeport.");return
    last=selected.iloc[-1];a,b=st.columns([1,2])
    with a:
        im=saved_photo(last.id)
        if im:st.image(ImageOps.contain(im,(350,350)))
    with b:
        st.subheader(last.toy_id)
        st.write(last.category);st.write(last.decision)
        st.caption("Démonstration" if last.is_demo else "Photo importée")
        st.metric("Inspections enregistrées",len(selected))
    st.dataframe(selected[["date","stage","algorithm","signal","decision","note"]],hide_index=True)
    a,b=st.columns(2)
    a.download_button("Télécharger le passeport imprimable",passport_html(selected),file_name="donation_passport.html",mime="text/html",key="passport_html")
    b.download_button("Exporter l'historique CSV",selected.to_csv(index=False).encode("utf-8-sig"),file_name="donation_passport.csv",mime="text/csv",key="passport_csv")
    st.caption("Ouvre le passeport HTML dans un navigateur puis utilise Imprimer → Enregistrer en PDF. Aucune certification de sécurité n'est délivrée.")

def ai_lab():
    hero("AI Lab","Comparer les résultats réels de nos expérimentations et leurs limites.","LABORATOIRE")
    st.subheader("Expérience 1 · Real-IAD")
    p=REPORTS/"evaluation_summary.csv"
    if p.exists():
        report=pd.read_csv(p)
        columns=[c for c in ["algorithm","accuracy","precision","recall","f1","auroc_macro","false_positive_rate"] if c in report]
        st.dataframe(report[columns],hide_index=True)
        st.caption("11 335 images de test ; AUROC moyenne par catégorie et angle.")
    else:st.info("Résultats Real-IAD non trouvés.")
    with st.expander("Localisation exploratoire Real-IAD"):
        m=REPORTS/"localization_metrics.csv"
        if m.exists():
            d=pd.read_csv(m)
            a,b,c=st.columns(3)
            a.metric("IoU moyenne",f'{d.iou.mean():.2%}')
            b.metric("Pixel AUROC",f'{d.pixel_auroc.mean():.2%}')
            c.metric("Top patch hit",f'{d.top_patch_hit.mean():.2%}')
        p=REPORTS/"toy_doctor.png"
        if p.exists():st.image(str(p))
        st.caption("Les masques réels sont des annotations utilisées uniquement pour évaluer la méthode. Localisation insuffisamment fiable.")
    st.subheader("Expérience 2 · LEAN TRONIC")
    p=REPORTS/"lean_evaluation.csv"
    if p.exists():
        report=pd.read_csv(p)
        cols=[c for c in ["algorithm","accuracy","precision","recall","f1","auroc","balanced_accuracy","false_positive_rate"] if c in report]
        st.dataframe(report[cols],hide_index=True)
        st.bar_chart(report.set_index("algorithm")[["precision","recall","f1","auroc"]].T)
        st.caption("258 images saines utilisées à l'entraînement (augmentations comprises), 50 en validation, 25 en test dont seulement 4 saines.")
        st.warning("One-Class SVM détecte 18/21 défauts, mais toutes les images saines du test déclenchent une alerte. Isolation Forest ne détecte que 7/21 défauts.")
    st.subheader("Expérience 3 · Diagnostic supervisé complémentaire")
    p=REPORTS/"toydoctor_supervised_metrics.csv"
    if p.exists():
        report=pd.read_csv(p)
        st.dataframe(report,hide_index=True)
        st.caption("Le classifieur apprend avec les catégories de défaut et les régressions avec les rectangles annotés. Type proposé et IoU sont évalués sur les mêmes splits officiels LEAN TRONIC. La métrique type_and_iou_at_0_3 compte les photos défectueuses dont le type est correct et le rectangle recouvre suffisamment une annotation (IoU ≥ 0,3).")
        st.warning("Évaluation exploratoire : peu de photographies test, un seul modèle de jouet. Certaines régions ou catégories peuvent être incorrectes.")
    else:st.info("Entraîner src/train_toydoctor.py pour afficher les résultats complémentaires.")
    st.subheader("Dataset complémentaire · Toys Roboflow")
    st.write("2 383 images exportées ; reconnaissance de catégories uniquement. Aucune annotation d'état et aucune performance de détection de défaut revendiquée.")
    st.caption("Sources : Real-IAD (Wang et al., CVPR 2024) ; Toys (khn, Roboflow Universe, CC BY 4.0) ; LEAN TRONIC Quality Control (EDP, Roboflow Universe, CC BY 4.0).")

def main():
    st.set_page_config(page_title="TOYSITIVE",page_icon="🧸",layout="wide")
    root_folder()
    st.markdown(CSS,unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="brand">TOY<span>SITIVE</span></div>',unsafe_allow_html=True)
        st.caption("Une seconde vie pour chaque jouet")
        st.divider()
        page=st.radio("Navigation",["Accueil","Toy Doctor","Rescue Journey","Donation Passport","AI Lab"],label_visibility="collapsed",key="nav_page")
        st.divider()
        st.caption("Projet de vision par ordinateur · Sujet 16")
        st.caption("Lina · Asmae · Adam")
        st.caption("Prototype académique — contrôle humain indispensable")
    {"Accueil":home,"Toy Doctor":doctor,"Rescue Journey":journey,"Donation Passport":passport,"AI Lab":ai_lab}[page]()

if __name__=="__main__":
    main()
