#!/usr/bin/env python3
"""Prepare the VOT-LT2020 sequences for the one-shot video detection experiments.

Every sequence is treated as its own one-class dataset: the first frame is the
1-shot support image and all remaining frames form the test set.

Steps (all four run by default; work that is already done is skipped):
  annotations  download the COCO annotation files (JSON) of all sequences
  download     fetch the frames of every sequence listed in datasets/votlt2020/videos.txt
  organize     place the frames in <datasets>/<sequence>/{train,test}
  configs      write configs/<sequence>/vitl_shot1_<sequence>_finetune.yaml

Examples (run from the repository root):
  python tools/prepare_votlt2020.py
  python tools/prepare_votlt2020.py --keep-raw              # keep the unpacked download of each sequence
  python tools/prepare_votlt2020.py --sequences ballet car1

All sequences must be prepared before training or testing, because
detectron2/data/datasets/builtin.py registers every one of them on import.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import urllib.request
import zipfile

try:
    import gdown
except ImportError:
    gdown = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META_DIR = os.path.join(REPO_ROOT, "datasets", "votlt2020")
STEPS = ("annotations", "download", "organize", "configs")
ANNOTATION_FILES = ("1_shot.json", "train.json", "test.json")

# Google Drive archive with <sequence>/annotations/{1_shot,train,test}.json for the 50 sequences.
ANNOTATIONS_ID = "1Ek_D4vIxhEJ72kJETCYg_Sjp4NCYgPct"
ANNOTATIONS_URL = "https://drive.google.com/uc?export=download&id=" + ANNOTATIONS_ID
ANNOTATIONS_FOLDER = "https://drive.google.com/drive/folders/1xHhZIGbFfx8LDHHus2ZiL7J8FGFl3169"

CONFIG_TEMPLATE = """_BASE_: "../Base-RCNN-C4.yaml"
DE:
  CLASS_PROTOTYPES: "prototypes_init/{cls}_1shot.vitl14.bbox.p1.sk.pkl"
  BG_PROTOTYPES: "weights/initial/background/background_prototypes.vitl14.pth"
  BG_CLS_LOSS_WEIGHT: 0.2
  TOPK: 1
  SET_CD_VITO: True
  ATTN_FUSE_RATIO: 0.7
MODEL:
  META_ARCHITECTURE: "OpenSetDetectorWithExamples"
  BACKBONE:
    NAME: "build_dino_v2_vit"
    TYPE: "large" # base, small
  WEIGHTS: ""
  MASK_ON: False
  RPN:
    HEAD_NAME: StandardRPNHead
    IN_FEATURES: ["res4"]
  ROI_HEADS:
    SCORE_THRESH_TEST: 0.001
  ROI_BOX_HEAD:
    NAME: ""
    NUM_FC: 0
    POOLER_RESOLUTION: 7
    CLS_AGNOSTIC_BBOX_REG: True
  PIXEL_MEAN: [0.48145466, 0.4578275, 0.40821073]
  PIXEL_STD: [0.26862954, 0.26130258, 0.27577711]
DATASETS:
  TRAIN: ("{cls}_1shot",)
  TEST: ("{cls}_test",)
TEST:
  EVAL_PERIOD: 100
SOLVER:
  IMS_PER_BATCH: 8
  BASE_LR: 0.001
  STEPS: (20, 80)
  MAX_ITER: 100
  WARMUP_ITERS: 10
  CHECKPOINT_PERIOD: 10000
INPUT:
  MIN_SIZE_TRAIN_SAMPLING: choice
  MIN_SIZE_TRAIN: (640, 672, 704, 736, 768, 800)
  MAX_SIZE_TRAIN: 1333
  MIN_SIZE_TEST: 800
  MAX_SIZE_TEST: 1333
  FORMAT: "RGB"
"""


def read_sequences(list_file):
    """Return {sequence name: download url} from a 'name: url' text file."""
    sequences = {}
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, url = line.split(": ", 1)
            sequences[name] = url
    return sequences


def fetch(url, path):
    """Download url to path."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(path + ".part", "wb") as f:
        shutil.copyfileobj(response, f, 1024 * 1024)
    os.replace(path + ".part", path)


def has_annotations(name, data_root):
    ann_dir = os.path.join(data_root, name, "annotations")
    return all(os.path.isfile(os.path.join(ann_dir, n)) for n in ANNOTATION_FILES)


def fetch_annotations(url, names, data_root):
    """Download the annotation archive and unpack it into data_root."""
    if all(has_annotations(name, data_root) for name in names):
        return False
    os.makedirs(data_root, exist_ok=True)
    zip_path = os.path.join(data_root, "votlt2020_annotations.zip")
    try:
        if url == ANNOTATIONS_URL and gdown is not None:
            gdown.download(id=ANNOTATIONS_ID, output=zip_path, quiet=True)
        else:
            fetch(url, zip_path)
    except Exception as e:
        print(f"  [warning] download failed: {type(e).__name__}: {e}")
    if not os.path.isfile(zip_path) or not zipfile.is_zipfile(zip_path):
        if os.path.isfile(zip_path):
            os.remove(zip_path)
        raise RuntimeError(
            f"the annotation archive could not be downloaded.\n"
            f"Download votlt2020_annotations.zip from {ANNOTATIONS_FOLDER} "
            f"and unpack it into {data_root}")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(data_root)
    os.remove(zip_path)
    missing = [name for name in names if not has_annotations(name, data_root)]
    if missing:
        raise RuntimeError(f"no annotation files in the archive for: {', '.join(missing)}")
    return True


def download(name, url, raw_dir):
    """Download one sequence archive and unpack its frames into raw_dir/name."""
    target = os.path.join(raw_dir, name)
    marker = os.path.join(target, ".complete")
    if os.path.exists(marker):
        return False
    os.makedirs(target, exist_ok=True)
    zip_path = os.path.join(raw_dir, name + ".zip")
    fetch(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(target)
    os.remove(zip_path)
    open(marker, "w").close()
    return True


def load_frame_lists(name, data_root):
    """Return (train file names, test file names, test frames without a box) from the annotation files."""
    ann_dir = os.path.join(data_root, name, "annotations")
    with open(os.path.join(ann_dir, "1_shot.json"), "r") as f:
        train = json.load(f)
    with open(os.path.join(ann_dir, "test.json"), "r") as f:
        test = json.load(f)
    annotated = {ann["image_id"] for ann in test["annotations"]}
    without_box = sum(1 for img in test["images"] if img["id"] not in annotated)
    return ([img["file_name"] for img in train["images"]],
            [img["file_name"] for img in test["images"]], without_box)


def is_organized(name, data_root):
    """True when the annotation files and the frames of a sequence are all in place."""
    if not has_annotations(name, data_root):
        return False
    try:
        train_names, test_names, _ = load_frame_lists(name, data_root)
    except (OSError, ValueError, KeyError):
        return False
    num_train_files = len(glob.glob(os.path.join(data_root, name, "train", "*.jpg")))
    num_test_files = len(glob.glob(os.path.join(data_root, name, "test", "*.jpg")))
    return num_train_files == len(train_names) and num_test_files == len(test_names)


def organize(name, raw_dir, data_root):
    """Copy the first frame of a sequence to train/ and the remaining frames to test/."""
    if not has_annotations(name, data_root):
        raise FileNotFoundError(f"no annotation files for {name}; run the annotations step first")
    img_dir = os.path.join(raw_dir, name)
    images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if not images:
        raise FileNotFoundError(f"no frames in {img_dir}; run the download step first")

    train_names, test_names, without_box = load_frame_lists(name, data_root)
    if [os.path.basename(p) for p in images] != train_names + test_names:
        raise ValueError(f"{len(images)} frames in {img_dir} do not match the "
                         f"{len(train_names) + len(test_names)} frames listed in the annotation files")

    train_dir = os.path.join(data_root, name, "train")
    test_dir = os.path.join(data_root, name, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    for idx, img_path in enumerate(images):
        out_dir = train_dir if idx < len(train_names) else test_dir
        shutil.copy2(img_path, os.path.join(out_dir, os.path.basename(img_path)))

    return len(train_names), len(test_names), without_box


def write_config(name, configs_dir):
    out_dir = os.path.join(configs_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"vitl_shot1_{name}_finetune.yaml")
    with open(out_path, "w", newline="\n") as f:
        f.write(CONFIG_TEMPLATE.format(cls=name))
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS),
                        help="steps to run (default: all)")
    parser.add_argument("--sequences", nargs="+", default=None,
                        help="only these sequences (default: every sequence in the list file)")
    parser.add_argument("--list-file", default=os.path.join(META_DIR, "videos.txt"),
                        help="text file with one 'name: url' line per sequence")
    parser.add_argument("--annotations-url", default=ANNOTATIONS_URL,
                        help="archive with the annotation files of all sequences")
    parser.add_argument("--raw-dir", default=os.path.join(REPO_ROOT, "VOT"),
                        help="where the downloaded frames are unpacked")
    parser.add_argument("--datasets-dir",
                        default=os.getenv("DETECTRON2_DATASETS", os.path.join(REPO_ROOT, "datasets")),
                        help="dataset root read by the training code")
    parser.add_argument("--configs-dir", default=os.path.join(REPO_ROOT, "configs"))
    parser.add_argument("--keep-raw", action="store_true",
                        help="keep the unpacked download of a sequence after it is organized")
    parser.add_argument("--force", action="store_true",
                        help="redo sequences that are already organized")
    args = parser.parse_args()

    sequences = read_sequences(args.list_file)
    names = args.sequences if args.sequences else list(sequences)
    unknown = [n for n in names if n not in sequences]
    if unknown:
        sys.exit(f"not in {args.list_file}: {', '.join(unknown)}")

    if "annotations" in args.steps:
        try:
            if fetch_annotations(args.annotations_url, names, args.datasets_dir):
                print("annotation files downloaded")
            else:
                print("annotation files already in place")
        except Exception as e:
            sys.exit(f"annotations: FAILED - {type(e).__name__}: {e}")

    failed = []
    for i, name in enumerate(names, 1):
        prefix = f"[{i}/{len(names)}] {name}"
        try:
            done = is_organized(name, args.datasets_dir) and not args.force
            if "download" in args.steps:
                if done:
                    print(f"{prefix}: already organized, download skipped")
                elif download(name, sequences[name], args.raw_dir):
                    print(f"{prefix}: downloaded")
                else:
                    print(f"{prefix}: frames already downloaded")
            if "organize" in args.steps:
                if done:
                    print(f"{prefix}: already organized")
                else:
                    n_train, n_test, without_box = organize(name, args.raw_dir, args.datasets_dir)
                    print(f"{prefix}: train={n_train} img, test={n_test} img ({without_box} without box)")
                if not args.keep_raw and is_organized(name, args.datasets_dir):
                    shutil.rmtree(os.path.join(args.raw_dir, name), ignore_errors=True)
            if "configs" in args.steps:
                write_config(name, args.configs_dir)
        except Exception as e:  # keep going so that one bad sequence does not stop the rest
            failed.append(name)
            print(f"{prefix}: FAILED - {type(e).__name__}: {e}")

    if "configs" in args.steps:
        print(f"configs written for {len(names) - len(failed)} sequence(s) in {args.configs_dir}")
    if failed:
        sys.exit(f"{len(failed)} sequence(s) failed: {', '.join(failed)}")
    print("Done.")


if __name__ == "__main__":
    main()
