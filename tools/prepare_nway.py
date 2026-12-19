#!/usr/bin/env python3
"""Prepare FSVOD-500 or FSYTV-40 for the N-way K-shot experiments.

Only the test split (the novel classes) of the dataset is used. Its videos are divided
into two groups, with the videos of every class shared as evenly as possible:

  part 1: K support annotations per class are sampled from group A, group B is tested
  part 2: K support annotations per class are sampled from group B, group A is tested

Every video is therefore tested exactly once, and the support and test videos of a part
never overlap. The detections of the two parts are evaluated together with
tools/merge_split_eval.py.

By default the script downloads the annotation files of the split used in the paper
(1-shot and 5-shot) and collects the images they list. For FSVOD-500 the frames are
downloaded as well (GOT-10k.zip, LaSOT.zip and TAO.zip, about 11 GB). For FSYTV-40 the
frames come from YouTube-VIS and their folder is given with --image-root:

  python tools/prepare_nway.py --dataset FSVOD500
  python tools/prepare_nway.py --dataset FSYTV40 --image-root FSYTV-40

Frames of FSVOD-500 that are already on disk can be used with --got10k-root, --lasot-root
and --tao-root. With --annotations and --shot the script generates a split from the
annotation file of the test split instead (fsvod_test.json or fsvis_test.json):

  python tools/prepare_nway.py --dataset FSVOD500 --annotations fsvod_test.json --shot 5

Output (under --datasets-dir):
  <DATASET>-part1/train/                 support images of part 1
  <DATASET>-part1/test/                  test images of part 1
  <DATASET>-part1/annotations/           <K>_shot.json, test.json, id_to_combined.json
  <DATASET>-part2/...                    the same for part 2
  <DATASET>-combined/annotations/test.json   annotations of all videos
"""
import argparse
import copy
import json
import os
import glob
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict

try:
    import gdown
except ImportError:
    gdown = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Google Drive archives with the annotation files of the split used in the paper:
# dataset -> (archive name, file id, folder that holds the archive)
SPLIT_ARCHIVES = {
    "FSVOD500": ("fsvod500_annotations.zip", "1F9Gyqq0lFkxpyGVvX08eO-0tvZjQxeVs",
                 "https://drive.google.com/drive/folders/1S-YntNWIdkUil7zM0s1NDK4jwsnxl4pe"),
    "FSYTV40": ("fsytv40_annotations.zip", "1Tny3MTvdlp1W2ZibuIqeWW3OvTlIxfsC",
                "https://drive.google.com/drive/folders/1CWiMdE0juFlAbk9qoTrgi1PYkRXNJm_P"),
}

# Google Drive archives with the frames of FSVOD-500: first folder of the file names -> (archive name, file id)
FRAME_ARCHIVES = {
    "GOT-10k": ("GOT-10k.zip", "1zXuauPnnVE-NtlrEIXb2npTBlbCuFlsK"),
    "LaSOT": ("LaSOT.zip", "1NxMW_Ti3lKT17yCx4WPzc19F36EtatKB"),
    "TAO": ("TAO.zip", "1sgE04TwATOKf45j5gSIBCl33oxlrs5hV"),
}
FRAME_FOLDER = "https://drive.google.com/drive/folders/1DDQ81A8yVj7D8vLUS01657ATr2sK1zgC"

# Fields of the original annotation files that are dropped.
REMOVED_KEYS = {
    "FSVOD500": {"image": [], "annotation": []},
    "FSYTV40": {"image": ["frame_index", "video", "_scale_task_id", "license"],
                "annotation": ["_scale_uuid", "scale_category"]},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(REMOVED_KEYS))
    parser.add_argument("--annotations",
                        help="generate a split from this annotation file of the test split "
                             "instead of downloading the split used in the paper")
    parser.add_argument("--shot", type=int,
                        help="with --annotations: number of support annotations per class (K)")
    parser.add_argument("--seed", type=int, default=42,
                        help="with --annotations: random seed of the video split and of the support selection")
    parser.add_argument("--split-url", help="download the split archive from this address")
    parser.add_argument("--got10k-root", help="FSVOD500: folder with the GOT-10k training videos")
    parser.add_argument("--lasot-root", help="FSVOD500: LaSOT folder")
    parser.add_argument("--tao-root", help="FSVOD500: TAO folder")
    parser.add_argument("--image-root", help="FSYTV40: folder with the FSYTV-40 images")
    parser.add_argument("--datasets-dir",
                        default=os.getenv("DETECTRON2_DATASETS", os.path.join(REPO_ROOT, "datasets")),
                        help="dataset root read by the training code")
    parser.add_argument("--raw-dir",
                        help="FSVOD500: folder of the downloaded frames (default: <datasets-dir>/FSVOD500-raw)")
    parser.add_argument("--keep-raw", action="store_true",
                        help="FSVOD500: keep the downloaded archives and frames after the images are copied")
    parser.add_argument("--dry-run", action="store_true",
                        help="write the annotation files without copying the images")
    args = parser.parse_args()
    if args.annotations and args.shot is None:
        parser.error("--annotations needs --shot")
    if args.raw_dir is None:
        args.raw_dir = os.path.join(args.datasets_dir, "FSVOD500-raw")
    args.download_frames = False

    if args.dataset == "FSVOD500":
        roots = {"GOT-10k": args.got10k_root, "LaSOT": args.lasot_root, "TAO": args.tao_root}
        missing = [name for name, root in roots.items() if root is None]
        if missing and len(missing) < len(roots):
            parser.error("give --got10k-root, --lasot-root and --tao-root together, "
                         "or none of them to download the frames")
        args.download_frames = bool(missing) and not args.dry_run
        args.source_roots = roots
    else:
        if args.image_root is None and not args.dry_run:
            parser.error("FSYTV40 needs --image-root")
        args.source_roots = None
    return args


def resolve_source_path(file_name, args):
    """Return the path of an image in the original dataset folders."""
    if args.source_roots is None:
        return os.path.join(args.image_root, file_name)
    prefix = file_name.split("/")[0]
    if prefix not in args.source_roots:
        raise ValueError(f"Unknown source prefix '{prefix}' in: {file_name}")
    relative = "/".join(file_name.split("/")[1:])
    return os.path.join(args.source_roots[prefix], relative)


def copy_image(file_name, split, target_dir, args):
    dst = os.path.join(target_dir, split, file_name)
    if args.dry_run:
        return dst
    src = resolve_source_path(file_name, args)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy2(src, dst)
    return dst


def split_videos_balanced(cat_to_videos, seed):
    """Divide the videos into two groups so that every class has about half of its videos in each.

    The classes are visited from the one with the fewest videos to the one with the most.
    A video that belongs to several classes stays in the group it was first assigned to.
    """
    rng = random.Random(seed)
    assigned = {}  # video_id -> 'A' or 'B'

    sorted_cats = sorted(cat_to_videos.keys(), key=lambda c: len(cat_to_videos[c]))
    for cat_id in sorted_cats:
        videos = list(cat_to_videos[cat_id])
        rng.shuffle(videos)

        unassigned = [v for v in videos if v not in assigned]
        already_a = sum(1 for v in videos if assigned.get(v) == 'A')
        target_a = len(videos) // 2
        need_a = max(0, target_a - already_a)

        for i, v in enumerate(unassigned):
            assigned[v] = 'A' if i < need_a else 'B'

    group_a = {v for v, g in assigned.items() if g == 'A'}
    group_b = {v for v, g in assigned.items() if g == 'B'}
    return group_a, group_b


def build_part_dataset(annotations, images, categories, group_support_vids, group_query_vids,
                       K, seed, target_dir, removed_image_keys, args):
    """Write one part: K support annotations per class from one group, all annotations of the other."""
    rng = random.Random(seed)

    image_id_to_image = {img["id"]: img for img in images}
    image_id_to_video = {img["id"]: img["video_id"] for img in images}

    # support: K annotations per class from the support group
    support_pool = [
        ann for ann in annotations
        if image_id_to_video.get(ann["image_id"]) in group_support_vids
    ]
    cat_to_pool = defaultdict(list)
    for ann in support_pool:
        cat_to_pool[ann["category_id"]].append(ann)

    support_anns = []
    for cat_id in sorted(cat_to_pool.keys()):
        anns = cat_to_pool[cat_id]
        rng.shuffle(anns)
        if len(anns) <= K:
            print(f"    [warning] class {cat_id}: only {len(anns)} annotations in the support group, "
                  f"using all of them (requested {K})")
            support_anns.extend(anns)
        else:
            support_anns.extend(anns[:K])

    # test: every annotation of the other group
    query_anns = [
        ann for ann in annotations
        if image_id_to_video.get(ann["image_id"]) in group_query_vids
    ]

    support_img_ids = sorted(set(ann["image_id"] for ann in support_anns))
    query_img_ids = sorted(set(ann["image_id"] for ann in query_anns))
    print(f"    support: {len(support_anns)} annotations, {len(support_img_ids)} images")
    print(f"    test:    {len(query_anns)} annotations, {len(query_img_ids)} images")

    for subdir in ["train", "test", "annotations"]:
        os.makedirs(os.path.join(target_dir, subdir), exist_ok=True)
    for img_id in support_img_ids:
        copy_image(image_id_to_image[img_id]["file_name"], "train", target_dir, args)
    for img_id in query_img_ids:
        copy_image(image_id_to_image[img_id]["file_name"], "test", target_dir, args)

    # support annotation file
    sup_images = []
    old_to_new_sup = {}
    for new_id, img_id in enumerate(support_img_ids, start=1):
        img_copy = copy.deepcopy(image_id_to_image[img_id])
        old_to_new_sup[img_id] = new_id
        img_copy["id"] = new_id
        for key in removed_image_keys:
            img_copy.pop(key, None)
        sup_images.append(img_copy)

    sup_anns_out = []
    for i, ann in enumerate(support_anns, start=1):
        ann_copy = copy.deepcopy(ann)
        ann_copy["image_id"] = old_to_new_sup[ann["image_id"]]
        ann_copy["id"] = i
        sup_anns_out.append(ann_copy)

    support_json = {"images": sup_images, "annotations": sup_anns_out, "categories": categories}
    for path in [os.path.join(target_dir, "annotations", f"{K}_shot.json"),
                 os.path.join(target_dir, "annotations", "train.json")]:
        with open(path, "w") as f:
            json.dump(support_json, f, indent=2)

    # test annotation file: the images are ordered video by video and frame by frame,
    # and every image keeps its video_id
    q_images_raw = [copy.deepcopy(image_id_to_image[img_id]) for img_id in query_img_ids]
    q_images_raw.sort(key=lambda img: (img["video_id"], img["file_name"]))

    old_to_new_q = {}
    for new_id, img in enumerate(q_images_raw, start=1):
        old_to_new_q[img["id"]] = new_id
        img["id"] = new_id
        for key in removed_image_keys:
            img.pop(key, None)

    q_anns_out = []
    for i, ann in enumerate(query_anns, start=1):
        ann_copy = copy.deepcopy(ann)
        ann_copy["image_id"] = old_to_new_q[ann["image_id"]]
        ann_copy["id"] = i
        q_anns_out.append(ann_copy)

    query_json = {"images": q_images_raw, "annotations": q_anns_out, "categories": categories}
    with open(os.path.join(target_dir, "annotations", "test.json"), "w") as f:
        json.dump(query_json, f, indent=2)

    print(f"    saved {K}_shot.json ({len(sup_images)} images, {len(sup_anns_out)} annotations)")
    print(f"    saved test.json ({len(q_images_raw)} images, {len(q_anns_out)} annotations)")
    return query_json


def has_split(dataset, datasets_dir):
    """True when the annotation files of both parts and of the combined set are in place."""
    for part in ("part1", "part2"):
        ann_dir = os.path.join(datasets_dir, f"{dataset}-{part}", "annotations")
        if not all(os.path.isfile(os.path.join(ann_dir, n)) for n in ("test.json", "id_to_combined.json")):
            return False
        if not glob.glob(os.path.join(ann_dir, "*_shot.json")):
            return False
    return os.path.isfile(os.path.join(datasets_dir, f"{dataset}-combined", "annotations", "test.json"))


def fetch_split(dataset, datasets_dir, url=None):
    """Download the annotation files of the split used in the paper and unpack them into datasets_dir."""
    if has_split(dataset, datasets_dir):
        return False
    archive_name, file_id, folder = SPLIT_ARCHIVES[dataset]
    os.makedirs(datasets_dir, exist_ok=True)
    zip_path = os.path.join(datasets_dir, archive_name)
    try:
        if url is None and gdown is not None:
            gdown.download(id=file_id, output=zip_path, quiet=True)
        else:
            if url is None:
                url = "https://drive.google.com/uc?export=download&id=" + file_id
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request) as response, open(zip_path, "wb") as f:
                shutil.copyfileobj(response, f, 1024 * 1024)
    except Exception as e:
        print(f"  [warning] download failed: {type(e).__name__}: {e}")
    if not os.path.isfile(zip_path) or not zipfile.is_zipfile(zip_path):
        if os.path.isfile(zip_path):
            os.remove(zip_path)
        raise SystemExit(f"The annotation archive could not be downloaded.\n"
                         f"Download {archive_name} from {folder} and unpack it into {datasets_dir}")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(datasets_dir)
    os.remove(zip_path)
    if not has_split(dataset, datasets_dir):
        raise SystemExit(f"{archive_name} does not contain the annotation files of {dataset}")
    return True


def fetch_frames(args, file_names):
    """Download the frame archives of FSVOD-500 and unpack the listed images into args.raw_dir."""
    if gdown is None:
        raise SystemExit("gdown is needed to download the frames: pip install gdown")
    needed = defaultdict(set)
    for file_name in file_names:
        prefix, relative = file_name.split("/", 1)
        if prefix not in FRAME_ARCHIVES:
            raise SystemExit(f"Unknown source prefix '{prefix}' in: {file_name}")
        needed[prefix].add(relative)

    os.makedirs(args.raw_dir, exist_ok=True)
    for prefix in sorted(needed):
        relatives = sorted(needed[prefix])
        archive_name, file_id = FRAME_ARCHIVES[prefix]
        target = os.path.join(args.raw_dir, prefix)
        args.source_roots[prefix] = target
        if all(os.path.isfile(os.path.join(target, r)) for r in relatives):
            continue

        zip_path = os.path.join(args.raw_dir, archive_name)
        if not (os.path.isfile(zip_path) and zipfile.is_zipfile(zip_path)):
            print(f"Downloading {archive_name} ...")
            try:
                gdown.download(id=file_id, output=zip_path, quiet=False)
            except Exception as e:
                print(f"  [warning] download failed: {type(e).__name__}: {e}")
        if not os.path.isfile(zip_path) or not zipfile.is_zipfile(zip_path):
            if os.path.isfile(zip_path):
                os.remove(zip_path)
            raise SystemExit(f"{archive_name} could not be downloaded.\n"
                             f"Download it from {FRAME_FOLDER} into {args.raw_dir} and run the script again.")

        print(f"Unpacking {len(relatives)} images of {archive_name} ...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            members = set(zip_ref.namelist())
            # folder inside the archive that holds the paths of the annotation files
            first = relatives[0]
            base = next((m[:-len(first)] for m in sorted(members)
                         if m == first or m.endswith("/" + first)), None)
            missing = [r for r in relatives if base is None or base + r not in members]
            if missing:
                raise SystemExit(f"{len(missing)} images were not found in {archive_name}, "
                                 f"for example {missing[0]}")
            for relative in relatives:
                dst = os.path.join(target, relative)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with zip_ref.open(base + relative) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1024 * 1024)
        if not args.keep_raw:
            os.remove(zip_path)


def remove_raw(args):
    """Remove the downloaded frames once the images are copied."""
    if args.download_frames and not args.keep_raw:
        shutil.rmtree(args.raw_dir, ignore_errors=True)


def read_split_images(dataset, part, datasets_dir):
    """Return the support and test file names of one part."""
    part_dir = os.path.join(datasets_dir, f"{dataset}-{part}")
    support = set()
    for path in sorted(glob.glob(os.path.join(part_dir, "annotations", "*_shot.json"))):
        with open(path, "r") as f:
            support.update(img["file_name"] for img in json.load(f)["images"])
    with open(os.path.join(part_dir, "annotations", "test.json"), "r") as f:
        test = [img["file_name"] for img in json.load(f)["images"]]
    return sorted(support), test


def copy_split_images(dataset, args):
    """Copy the support and test images listed in the annotation files of both parts."""
    splits = {part: read_split_images(dataset, part, args.datasets_dir) for part in ("part1", "part2")}
    if args.download_frames:
        in_place = all(os.path.isfile(os.path.join(args.datasets_dir, f"{dataset}-{part}", split, name))
                       for part, (support, test) in splits.items()
                       for split, names in (("train", support), ("test", test)) for name in names)
        if in_place:
            print("images already in place")
            return
        fetch_frames(args, [name for support, test in splits.values() for name in support + test])

    for part in ("part1", "part2"):
        part_dir = os.path.join(args.datasets_dir, f"{dataset}-{part}")
        support, test = splits[part]
        for subdir in ["train", "test"]:
            os.makedirs(os.path.join(part_dir, subdir), exist_ok=True)

        missing = []
        for split, names in (("train", support), ("test", test)):
            for file_name in names:
                try:
                    copy_image(file_name, split, part_dir, args)
                except OSError:
                    missing.append(resolve_source_path(file_name, args))
        if missing:
            raise SystemExit(f"{len(missing)} images of {dataset}-{part} were not found, for example {missing[0]}")
        print(f"  {dataset}-{part}: {len(support)} support images, {len(test)} test images")
    remove_raw(args)


def main():
    args = parse_args()
    if not args.annotations:
        if fetch_split(args.dataset, args.datasets_dir, args.split_url):
            print("annotation files downloaded")
        else:
            print("annotation files already in place")
        if not args.dry_run:
            copy_split_images(args.dataset, args)
        print("Done.")
        return

    K = args.shot
    removed = REMOVED_KEYS[args.dataset]
    random.seed(args.seed)

    print(f"Reading {args.annotations} ...")
    with open(args.annotations, "r") as f:
        data = json.load(f)
    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]

    # category ids: 0-based -> 1-based
    for cat in categories:
        cat["id"] += 1
    for ann in annotations:
        ann["category_id"] += 1

    if args.download_frames:
        fetch_frames(args, [img["file_name"] for img in images])

    for ann in annotations:
        ann.pop("segmentation", None)
        for key in removed["annotation"]:
            ann.pop(key, None)

    image_id_to_video = {img["id"]: img["video_id"] for img in images}
    print(f"  images: {len(images)}, annotations: {len(annotations)}, classes: {len(categories)}")

    cat_to_videos = defaultdict(set)
    for ann in annotations:
        cat_to_videos[ann["category_id"]].add(image_id_to_video[ann["image_id"]])
    print(f"  videos: {len(set(img['video_id'] for img in images))}")

    print("\nDividing the videos into two groups ...")
    group_a, group_b = split_videos_balanced(cat_to_videos, args.seed)
    print(f"  group A: {len(group_a)} videos")
    print(f"  group B: {len(group_b)} videos")
    for cat_id in sorted(cat_to_videos.keys()):
        vids = cat_to_videos[cat_id]
        if len(vids & group_a) == 0 or len(vids & group_b) == 0:
            cat_name = next((c["name"] for c in categories if c["id"] == cat_id), "?")
            print(f"  [warning] class {cat_id} ({cat_name}): "
                  f"{len(vids & group_a)} videos in group A, {len(vids & group_b)} in group B")

    part1_dir = os.path.join(args.datasets_dir, f"{args.dataset}-part1")
    print(f"\nPart 1: support from group A, test on group B -> {part1_dir}")
    q1 = build_part_dataset(annotations, images, categories, group_a, group_b,
                            K, args.seed, part1_dir, removed["image"], args)

    part2_dir = os.path.join(args.datasets_dir, f"{args.dataset}-part2")
    print(f"\nPart 2: support from group B, test on group A -> {part2_dir}")
    q2 = build_part_dataset(annotations, images, categories, group_b, group_a,
                            K, args.seed + 1, part2_dir, removed["image"], args)

    # annotations of all videos, for the joint evaluation of the two parts
    combined_dir = os.path.join(args.datasets_dir, f"{args.dataset}-combined", "annotations")
    os.makedirs(combined_dir, exist_ok=True)

    all_images_raw = [copy.deepcopy(img) for img in images]
    all_images_raw.sort(key=lambda img: (img["video_id"], img["file_name"]))
    old_to_new_all = {}
    for new_id, img in enumerate(all_images_raw, start=1):
        old_to_new_all[img["id"]] = new_id
        img["id"] = new_id
        for key in removed["image"]:
            img.pop(key, None)

    all_anns_out = []
    for i, ann in enumerate(annotations, start=1):
        ann_copy = copy.deepcopy(ann)
        ann_copy["image_id"] = old_to_new_all[ann["image_id"]]
        ann_copy["id"] = i
        all_anns_out.append(ann_copy)

    combined_json = {"images": all_images_raw, "annotations": all_anns_out, "categories": categories}
    combined_path = os.path.join(combined_dir, "test.json")
    with open(combined_path, "w") as f:
        json.dump(combined_json, f, indent=2)
    print(f"\nCombined: {combined_path} ({len(all_images_raw)} images, {len(all_anns_out)} annotations)")

    # image id of every test image of a part -> its image id in the combined file
    combined_fname_to_id = {img["file_name"]: img["id"] for img in all_images_raw}
    for part_name, part_query_json in [("part1", q1), ("part2", q2)]:
        mapping = {}
        for img in part_query_json["images"]:
            fname = img["file_name"]
            if fname in combined_fname_to_id:
                mapping[img["id"]] = combined_fname_to_id[fname]
        map_path = os.path.join(args.datasets_dir, f"{args.dataset}-{part_name}",
                                "annotations", "id_to_combined.json")
        with open(map_path, "w") as f:
            json.dump(mapping, f)
        print(f"  saved {map_path} ({len(mapping)} entries)")

    remove_raw(args)
    print("\nDone.")


if __name__ == "__main__":
    main()
