#!/usr/bin/env python3
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, cast

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUTF8", "1")
if hasattr(sys.stdout, "reconfigure"):
    cast(Any, sys.stdout).reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    cast(Any, sys.stderr).reconfigure(encoding="utf-8", errors="replace")

from PIL import Image

from libreyolo import LibreYOLO
from libreyolo.utils.drawing import draw_boxes


@dataclass
class ModelPipeline:
    model_name: Optional[str]
    model: Any


def load_model_pipeline(model_name: Optional[str] = None) -> ModelPipeline:
    model = LibreYOLO(model_name) if model_name else LibreYOLO()
    return ModelPipeline(model_name=model_name, model=model)


def load_model_pipelines(model_names: List[Optional[str]]) -> List[ModelPipeline]:
    return [load_model_pipeline(name) for name in model_names]


def detect_image(input_path: str, output_path: str, pipeline: ModelPipeline, iou: float = 0.45) -> None:
    image = Image.open(input_path).convert("RGB")
    result = pipeline.model.predict(input_path, iou=iou)
    boxes = result.boxes.xyxy.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    annotated = draw_boxes(image, boxes, scores, classes)
    annotated.save(output_path)
    print(f"saved {output_path} ({len(boxes)} detections) for model={pipeline.model_name}")


def detect_images(input_paths: List[str], output_dir: str | Path, pipelines: List[ModelPipeline], iou: float = 0.45) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for pipeline in pipelines:
        suffix = pipeline.model_name or "default"
        for input_path in input_paths:
            input_path = Path(input_path)
            output_path = output_dir / f"{input_path.stem}_{suffix}{input_path.suffix}"
            detect_image(str(input_path), str(output_path), pipeline, iou=iou)


def detect_images_threaded(
    input_paths: List[str],
    output_dir: str | Path,
    pipelines: List[ModelPipeline],
    max_workers: Optional[int] = None,
    iou: float = 0.45,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    with ThreadPoolExecutor(max_workers=max_workers or len(pipelines)) as executor:
        for pipeline in pipelines:
            suffix = pipeline.model_name or "default"
            for input_path in input_paths:
                input_path = Path(input_path)
                output_path = output_dir / f"{input_path.stem}_{suffix}{input_path.suffix}"
                tasks.append(executor.submit(detect_image, str(input_path), str(output_path), pipeline, iou))
        for future in as_completed(tasks):
            future.result()


def main(input_path: str, output_path: str, model_name: str | None = None, iou: float = 0.45) -> None:
    model_names: List[Optional[str]] = [name.strip() for name in (model_name or "").split(",") if name.strip()]
    if not model_names:
        model_names = [None]
    pipelines = load_model_pipelines(model_names)
    if len(pipelines) == 1:
        detect_image(input_path, output_path, pipelines[0], iou=iou)
    else:
        detect_images([input_path], output_path, pipelines, iou=iou)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(prog="yolo.py")
    parser.add_argument("input", help="input image path")
    parser.add_argument("output", help="output image path")
    parser.add_argument("model", nargs="?", default=None, help="model name or path (comma-separated for multi-model)")
    parser.add_argument("--no-nms", action="store_true", help="disable NMS (sets iou=1.0)")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS (default: 0.45)")
    args = parser.parse_args()

    effective_iou = 1.0 if args.no_nms else args.iou
    main(args.input, args.output, args.model, iou=effective_iou)
