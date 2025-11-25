# Script to create a collage from student images
# ...implement logic here...
# create_collage.py
import os, cv2, math, numpy as np, argparse

def make_collage(input_dir, out_path="data/group.jpg", per_row=4, thumb_size=(300,300)):
    folders = sorted([d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir,d))])
    imgs = []
    for f in folders:
        files = [x for x in os.listdir(os.path.join(input_dir,f)) if x.lower().endswith((".pgm",".jpg",".jpeg",".png"))]
        if not files: continue
        p = os.path.join(input_dir,f,files[0])
        img = cv2.imread(p)
        if img is None: continue
        if len(img.shape)==2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, thumb_size)
        imgs.append(img)
    if not imgs:
        raise SystemExit("No images found to make collage.")
    n = len(imgs); cols = per_row; rows = math.ceil(n/cols)
    w, h = thumb_size
    collage = 255 * np.ones((rows*h, cols*w, 3), dtype=imgs[0].dtype)
    for idx,img in enumerate(imgs):
        r = idx // cols; c = idx % cols
        collage[r*h:r*h+h, c*w:c*w+w] = img
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, collage)
    print("Saved collage:", out_path)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="data/group.jpg")
    p.add_argument("--per_row", type=int, default=4)
    p.add_argument("--thumb", type=int, default=300)
    args=p.parse_args()
    make_collage(args.dataset, args.out, args.per_row, (args.thumb,args.thumb))
