# infer.py
import os, cv2, csv, joblib, numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet

def crop_box(img, box):
    x,y,w,h = box
    x,y = max(0,x), max(0,y)
    return img[y:y+h, x:x+w]

def main():
    import argparse, datetime
    p=argparse.ArgumentParser()
    p.add_argument("--photo", required=True)
    p.add_argument("--model_dir", default="models")
    p.add_argument("--out_csv", default="attendance.csv")
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--unknown_dir", default="data/unknown")
    args=p.parse_args()

    svc = joblib.load(os.path.join(args.model_dir,"svm_model.pkl"))
    le = joblib.load(os.path.join(args.model_dir,"label_encoder.pkl"))
    embedder = FaceNet()
    detector = MTCNN()

    img_bgr = cv2.imread(args.photo)
    if img_bgr is None: raise SystemExit("Photo not found.")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    detections = detector.detect_faces(img_rgb)
    os.makedirs(args.unknown_dir, exist_ok=True)
    present=[]

    for i,d in enumerate(detections):
        box = d["box"]
        crop = crop_box(img_rgb, box)
        try: crop_resized = cv2.resize(crop,(160,160))
        except: continue
        emb = embedder.embeddings([crop_resized])[0].reshape(1,-1)
        probs = svc.predict_proba(emb)[0]
        idx = probs.argmax(); prob = float(probs[idx])
        label = le.inverse_transform([idx])[0]
        if prob >= args.threshold:
            present.append((label, prob))
        else:
            cv2.imwrite(os.path.join(args.unknown_dir, f"unknown_{i}.jpg"),
                        cv2.cvtColor(crop_resized, cv2.COLOR_RGB2BGR))
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    out_file = args.out_csv; rows=[]
    if os.path.exists(out_file):
        with open(out_file,"r",newline="",encoding="utf-8") as f:
            rows = list(csv.reader(f))
    with open(out_file,"a",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        if os.path.getsize(out_file)==0:
            writer.writerow(["date","student","prob"])
        for name,prob in present:
            duplicate=False
            for r in rows:
                if len(r)>=2 and r[0]==today and r[1]==name:
                    duplicate=True; break
            if not duplicate:
                writer.writerow([today, name, f"{prob:.3f}"])
    print("Done. Present:", present)
    print("Unknowns saved to", args.unknown_dir)

if __name__=="__main__":
    main()
