"""
Video-aware inference for CD-ViTemp.

The frames of a test set are processed in order, and model.reset_video_state() is
called whenever a new video starts, so that the online prototype adaptation of one
video does not carry over to the next one.

The images of the COCO-format test annotation file must carry a "video_id" field
(and optionally a "video" name).
"""
import datetime
import json
import logging
import time
from contextlib import ExitStack

import torch
import torch.nn as nn

from detectron2.evaluation import DatasetEvaluators
from detectron2.evaluation.evaluator import inference_context
from detectron2.utils.logger import log_every_n_seconds

logger = logging.getLogger("detectron2.video_inference")


def build_video_id_lookup(json_path):
    """Return ({image_id: video_id}, {video_id: video name}) from a COCO-format annotation file."""
    with open(json_path, "r") as f:
        data = json.load(f)

    video_id_map = {}
    video_name_map = {}
    for img in data["images"]:
        vid_id = img.get("video_id", -1)
        video_id_map[img["id"]] = vid_id
        if vid_id not in video_name_map:
            video_name_map[vid_id] = img.get("video", f"unknown_video_{vid_id}")

    logger.info(f"{json_path}: {len(video_id_map)} images, {len(video_name_map)} videos")
    return video_id_map, video_name_map


def video_inference_on_dataset(model, data_loader, evaluator, video_id_map, video_name_map=None):
    """
    Run the model on the data loader and evaluate, like detectron2's inference_on_dataset,
    but call model.reset_video_state() at every video boundary.

    Args:
        model: a model with a reset_video_state() method
        data_loader: test data loader that yields one frame at a time, video by video
        evaluator: a DatasetEvaluator
        video_id_map: {image_id: video_id}
        video_name_map: {video_id: video name}, only used for logging
    """
    if video_name_map is None:
        video_name_map = {}

    total = len(data_loader)
    logger.info(f"Start video-aware inference on {total} batches")

    if evaluator is None:
        evaluator = DatasetEvaluators([])
    if isinstance(evaluator, (list, tuple)):
        evaluator = DatasetEvaluators(list(evaluator))
    evaluator.reset()

    num_warmup = min(5, total - 1)
    start_time = time.perf_counter()
    total_compute_time = 0

    current_video_id = None
    num_videos = 0
    num_frames = 0

    def end_video():
        logger.info(f"video {num_videos}: {video_name_map.get(current_video_id, '?')}, {num_frames} frames")
        if hasattr(model, "reset_video_state"):
            model.reset_video_state()

    with ExitStack() as stack:
        if isinstance(model, nn.Module):
            stack.enter_context(inference_context(model))
        stack.enter_context(torch.no_grad())

        for idx, inputs in enumerate(data_loader):
            if idx == num_warmup:
                start_time = time.perf_counter()
                total_compute_time = 0

            img_id = inputs[0].get("image_id", None)
            if img_id is None:
                logger.warning(f"batch {idx}: no image_id in the inputs")
            else:
                vid_id = video_id_map.get(img_id, -1)
                if vid_id != current_video_id:
                    if current_video_id is not None:
                        end_video()
                    current_video_id = vid_id
                    num_videos += 1
                    num_frames = 0
                num_frames += 1

            start_compute_time = time.perf_counter()
            outputs = model(inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_compute_time += time.perf_counter() - start_compute_time

            evaluator.process(inputs, outputs)

            iters_after_start = idx + 1 - num_warmup * int(idx >= num_warmup)
            compute_seconds_per_iter = total_compute_time / iters_after_start
            total_seconds_per_iter = (time.perf_counter() - start_time) / iters_after_start
            if idx >= num_warmup * 2 or compute_seconds_per_iter > 5:
                eta = datetime.timedelta(seconds=int(total_seconds_per_iter * (total - idx - 1)))
                log_every_n_seconds(
                    logging.INFO,
                    f"Video-aware inference {idx + 1}/{total}. "
                    f"Inference: {compute_seconds_per_iter:.4f} s/iter. ETA={eta}. Videos: {num_videos}",
                    n=5,
                )

    if current_video_id is not None:
        end_video()

    total_time = datetime.timedelta(seconds=int(time.perf_counter() - start_time))
    logger.info(f"Video-aware inference done: {num_videos} videos, {total} frames, {total_time}")

    results = evaluator.evaluate()
    if results is None:
        results = {}
    return results
