#!/usr/bin/env python3
"""Evaluate the two parts of an N-way K-shot experiment together.

The detections of part 1 and part 2 (see tools/prepare_nway.py) are merged, their
image ids are mapped to the combined annotation file, and a single COCO evaluation is
run over all videos.

Example (run from the repository root):
  python tools/merge_split_eval.py --dataset FSVOD500 --shot 5
"""
import argparse
import json
import os

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_part(output_dir, dataset_dir):
    """Return the detections of one part with the image ids of the combined annotation file."""
    with open(os.path.join(output_dir, "inference", "coco_instances_results.json")) as f:
        predictions = json.load(f)
    with open(os.path.join(dataset_dir, "annotations", "id_to_combined.json")) as f:
        id_map = {int(k): v for k, v in json.load(f).items()}

    mapped, unmapped = [], 0
    for pred in predictions:
        if pred["image_id"] in id_map:
            pred = pred.copy()
            pred["image_id"] = id_map[pred["image_id"]]
            mapped.append(pred)
        else:
            unmapped += 1
    return mapped, unmapped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="FSVOD500 or FSYTV40")
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--model", default="vitl")
    parser.add_argument("--output-root", default=os.path.join(REPO_ROOT, "output"),
                        help="folder with <model>/<dataset>-part{1,2}_<shot>shot")
    parser.add_argument("--datasets-dir",
                        default=os.getenv("DETECTRON2_DATASETS", os.path.join(REPO_ROOT, "datasets")))
    parser.add_argument("--per-class", action="store_true", help="also print the AP50 of every class")
    args = parser.parse_args()

    merged = []
    for part in ("part1", "part2"):
        output_dir = os.path.join(args.output_root, args.model, f"{args.dataset}-{part}_{args.shot}shot")
        dataset_dir = os.path.join(args.datasets_dir, f"{args.dataset}-{part}")
        predictions, unmapped = load_part(output_dir, dataset_dir)
        print(f"{part}: {len(predictions)} detections" + (f" ({unmapped} without a mapped image id)" if unmapped else ""))
        merged.extend(predictions)

    merged_dir = os.path.join(args.output_root, args.model, f"{args.dataset}-combined_{args.shot}shot")
    os.makedirs(merged_dir, exist_ok=True)
    merged_path = os.path.join(merged_dir, "coco_instances_results.json")
    with open(merged_path, "w") as f:
        json.dump(merged, f)
    print(f"merged: {len(merged)} detections on {len(set(p['image_id'] for p in merged))} images -> {merged_path}")

    coco_gt = COCO(os.path.join(args.datasets_dir, f"{args.dataset}-combined", "annotations", "test.json"))
    coco_dt = coco_gt.loadRes(merged_path)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    names = ("AP", "AP50", "AP75", "APs", "APm", "APl")
    print(f"\n{args.dataset} {args.shot}-shot, both parts ({args.model})")
    for name, value in zip(names, coco_eval.stats[:6]):
        print(f"  {name}: {value * 100:.2f}")

    if args.per_class:
        # precision has shape [IoU thresholds, recall thresholds, classes, areas, max detections]
        precisions = coco_eval.eval["precision"]
        per_class = []
        for idx, cat_id in enumerate(coco_gt.getCatIds()):
            precision = precisions[0, :, idx, 0, 2]
            precision = precision[precision > -1]
            per_class.append((coco_gt.cats[cat_id]["name"], np.mean(precision) * 100 if precision.size else 0.0))
        per_class.sort(key=lambda x: x[1], reverse=True)
        print(f"\n{'class':<30} {'AP50':>8}")
        for name, ap in per_class:
            print(f"{name:<30} {ap:>8.2f}")
        print(f"{'mean':<30} {np.mean([ap for _, ap in per_class]):>8.2f}")


if __name__ == "__main__":
    main()
