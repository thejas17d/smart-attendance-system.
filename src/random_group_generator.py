import os
import random
import cv2
import numpy as np

# Calculate absolute paths relative to this script's location
# Script is in src/, so we go up one level to find data/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET = os.path.join(BASE_DIR, "data", "dataset")
DEFAULT_OUT = os.path.join(BASE_DIR, "data", "random_group.jpg")

def generate_random_group(dataset_path=DEFAULT_DATASET, out_path=DEFAULT_OUT, per_row=5, thumb=300):
    # Get all person folders
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path not found: {dataset_path}")
        return
    persons = [p for p in os.listdir(dataset_path)
               if os.path.isdir(os.path.join(dataset_path, p))]

    # Pick 10 random persons
    selected = random.sample(persons, 10)

    images = []

    for person in selected:
        folder = os.path.join(dataset_path, person)
        imgs = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]

        if not imgs:
            print(f"No valid images found for {person}")
            continue

        # Pick 1 random image for this person
        chosen = random.choice(imgs)
        img_path = os.path.join(folder, chosen)

        img = cv2.imread(img_path)
        if img is None:
            print(f"Error loading image: {img_path}")
            continue

        # Resize thumbnail
        img = cv2.resize(img, (thumb, thumb))
        images.append(img)

    # If fewer than 10, pad with white boxes
    while len(images) < 10:
        images.append(255 * np.ones((thumb, thumb, 3), dtype=np.uint8))

    # Arrange into a grid (2 rows × 5 columns)
    rows = []
    for i in range(0, 10, per_row):
        row = np.hstack(images[i:i+per_row])
        rows.append(row)

    group_img = np.vstack(rows)

    cv2.imwrite(out_path, group_img)
    print(f"Random group photo saved to: {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to dataset folder")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Path to output image")
    args = parser.parse_args()

    generate_random_group(dataset_path=args.dataset, out_path=args.out)
