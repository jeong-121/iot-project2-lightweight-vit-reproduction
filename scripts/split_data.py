"""Kvasir-Capsule labelled images -> 9 classes x 500 images -> train/val/test (350/75/75).

Usage:
    python split_data.py <압축 푼 labelled images 폴더> <출력 폴더>
    예) python split_data.py C:\\kvasir\\labelled_images C:\\kvasir\\data

The paper (Sec. 3.1) uses the top 9 classes, 500 images each (4,500 total).
The split ratio is not stated in the paper, so 70/15/15 is used here (seed fixed).
"""
import os, re, sys, random, shutil

CLASSES = {  # normalized folder name -> class name
    "normalcleanmucosa": "Normal clean mucosa", "normal": "Normal clean mucosa",
    "ileocecalvalve": "Ileocecal valve",
    "reducedmucosalview": "Reduced mucosal view",
    "pylorus": "Pylorus",
    "angiectasia": "Angiectasia",
    "ulcer": "Ulcer",
    "foreignbody": "Foreign body", "foreignbodies": "Foreign body",
    "lymphangiectasia": "Lymphangiectasia",
    "erosion": "Erosion",
}
IMG_EXT = (".jpg", ".jpeg", ".png")
N_TRAIN, N_VAL, N_TEST = 350, 75, 75


def norm(name):
    return re.sub(r"[^a-z]", "", name.lower())


def main(src, dst):
    found = {}
    for root, _, files in os.walk(src):
        key = norm(os.path.basename(root))
        imgs = [f for f in files if f.lower().endswith(IMG_EXT)]
        if key in CLASSES and imgs:
            found.setdefault(CLASSES[key], []).extend(os.path.join(root, f) for f in imgs)

    for c in sorted(set(CLASSES.values())):
        print(f"{c:22s} {len(found.get(c, [])):6d} images")
    missing = [c for c in set(CLASSES.values()) if len(found.get(c, [])) < 500]
    if missing:
        sys.exit(f"Missing or fewer than 500 images: {missing} (check folder names)")

    random.seed(42)
    shutil.rmtree(dst, ignore_errors=True)
    for c, paths in found.items():
        pick = random.sample(sorted(paths), 500)
        parts = {"train": pick[:N_TRAIN],
                 "val": pick[N_TRAIN:N_TRAIN + N_VAL],
                 "test": pick[N_TRAIN + N_VAL:]}
        for split, ps in parts.items():
            d = os.path.join(dst, split, c)
            os.makedirs(d, exist_ok=True)
            for p in ps:
                shutil.copy(p, d)
    for split in ["train", "val", "test"]:
        n = sum(len(fs) for _, _, fs in os.walk(os.path.join(dst, split)))
        print(f"{split}: {n} images")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
