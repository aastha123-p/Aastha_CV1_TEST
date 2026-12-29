import os
import random
import shutil

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
# TEST_RATIO = 0.10 (remainder)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE_DIR, "Dataset", "images")
LBL_DIR = os.path.join(BASE_DIR, "Dataset", "labels")


def main():
    imgs = {
        os.path.splitext(f)[0]: f
        for f in os.listdir(IMG_DIR)
        if os.path.isfile(os.path.join(IMG_DIR, f))
    }
    lbls = {
        os.path.splitext(f)[0]: f
        for f in os.listdir(LBL_DIR)
        if os.path.isfile(os.path.join(LBL_DIR, f))
    }

    matched = sorted(set(imgs) & set(lbls))
    unmatched_imgs = sorted(set(imgs) - set(lbls))
    unmatched_lbls = sorted(set(lbls) - set(imgs))

    print(f"Matched pairs: {len(matched)}")
    print(f"Unmatched images (kept in root): {len(unmatched_imgs)} -> {unmatched_imgs}")
    print(f"Unmatched labels (kept in root): {len(unmatched_lbls)} -> {unmatched_lbls}")

    rng = random.Random(SEED)
    rng.shuffle(matched)

    n = len(matched)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": matched[:n_train],
        "val": matched[n_train : n_train + n_val],
        "test": matched[n_train + n_val :],
    }

    for split_name, stems in splits.items():
        img_dst_dir = os.path.join(IMG_DIR, split_name)
        lbl_dst_dir = os.path.join(LBL_DIR, split_name)
        os.makedirs(img_dst_dir, exist_ok=True)
        os.makedirs(lbl_dst_dir, exist_ok=True)

        for stem in stems:
            shutil.move(os.path.join(IMG_DIR, imgs[stem]), os.path.join(img_dst_dir, imgs[stem]))
            shutil.move(os.path.join(LBL_DIR, lbls[stem]), os.path.join(lbl_dst_dir, lbls[stem]))

        print(f"Split '{split_name}': {len(stems)} image-label pairs")


if __name__ == "__main__":
    main()
