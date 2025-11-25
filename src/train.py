# train.py
import os, cv2, joblib, numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from keras_facenet import FaceNet

def load_images(dataset_dir, target_size=(160,160)):
    X, y = [], []
    for label in sorted(os.listdir(dataset_dir)):
        p = os.path.join(dataset_dir, label)
        if not os.path.isdir(p): continue
        for fn in os.listdir(p):
            if not fn.lower().endswith((".pgm",".jpg",".jpeg",".png")): continue
            img = cv2.imread(os.path.join(p,fn))
            if img is None: continue
            if len(img.shape)==2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img, target_size)
            X.append(img); y.append(label)
    return np.array(X), np.array(y)

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/dataset")
    p.add_argument("--model_dir", default="models")
    args=p.parse_args()
    os.makedirs(args.model_dir, exist_ok=True)
    print("Loading images...")
    X, y = load_images(args.dataset)
    if len(X)==0: raise SystemExit("No images found.")
    print("Images:", X.shape, "Unique labels:", len(np.unique(y)))
    print("Computing embeddings...")
    embedder = FaceNet()
    embeddings = embedder.embeddings(list(X))
    le = LabelEncoder(); y_enc = le.fit_transform(y)
    print("Training SVM...")
    svc = SVC(kernel="linear", probability=True)
    svc.fit(embeddings, y_enc)
    joblib.dump(svc, os.path.join(args.model_dir,"svm_model.pkl"))
    joblib.dump(le, os.path.join(args.model_dir,"label_encoder.pkl"))
    print("Saved models to", args.model_dir)

if __name__=="__main__":
    main()
