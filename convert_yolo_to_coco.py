"""Convert local YOLO detection or polygon labels to COCO detection data."""

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

from PIL import Image


SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_boxes(label_path, width, height, *, clip_labels=False):
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        location = f"{label_path}:{line_number}"
        try:
            class_id = int(fields[0])
            coordinates = [float(field) for field in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{location}: expected a class ID followed by numeric coordinates") from exc
        if class_id < 0:
            raise ValueError(f"{location}: class ID must be nonnegative, got {class_id}")
        for index, value in enumerate(coordinates, 1):
            if not math.isfinite(value):
                raise ValueError(f"{location}: coordinate {index} must be finite, got {fields[index]}")
            if not clip_labels and not 0 <= value <= 1:
                raise ValueError(
                    f"{location}: coordinate {index} is outside [0, 1]: {fields[index]}. "
                    "Use --clip-labels for normalized annotations crossing the image boundary."
                )

        if len(coordinates) == 4:
            center_x, center_y, box_width, box_height = coordinates
            if box_width <= 0 or box_height <= 0:
                raise ValueError(f"{location}: box width and height must be positive")
            x1, x2 = center_x - box_width / 2, center_x + box_width / 2
            y1, y2 = center_y - box_height / 2, center_y + box_height / 2
        elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
            xs, ys = coordinates[::2], coordinates[1::2]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
        else:
            raise ValueError(f"{location}: expected four box values or at least three polygon points")

        left, right = max(0, x1) * width, min(1, x2) * width
        top, bottom = max(0, y1) * height, min(1, y2) * height
        if right <= left or bottom <= top:
            raise ValueError(f"{location}: annotation has an empty bounding box")
        yield class_id, [left, top, right - left, bottom - top]


def read_yolo_split(source, split, *, clip_labels=False):
    source_images = source / "images" / split
    source_labels = source / "labels" / split
    for directory in (source_images, source_labels):
        if not directory.is_dir():
            raise ValueError(f"Missing split directory: {directory}")
    image_paths = sorted(
        path.relative_to(source_images)
        for path in source_images.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if split != "test" and not image_paths:
        raise ValueError(f"No images in {source_images}")

    paired_labels = {path.with_suffix(".txt") for path in image_paths}
    if len(paired_labels) != len(image_paths):
        raise ValueError(f"Images share a label filename in {source_images}")
    for path in source_labels.rglob("*.txt"):
        if path.is_file() and path.relative_to(source_labels) not in paired_labels:
            raise ValueError(f"Label has no matching image: {path}")

    images, annotations = [], []
    missing_labels = 0
    for image_id, relative_path in enumerate(image_paths, 1):
        source_image = source_images / relative_path
        with Image.open(source_image) as image:
            width, height = image.size
        images.append({
            "id": image_id, "file_name": relative_path.as_posix(), "width": width, "height": height,
        })
        label_path = (source_labels / relative_path).with_suffix(".txt")
        if label_path.is_file():
            for class_id, box in read_boxes(label_path, width, height, clip_labels=clip_labels):
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id, "category_id": class_id,
                    "bbox": box, "area": box[2] * box[3], "iscrowd": 0,
                })
        else:
            missing_labels += 1
    if split == "train" and not annotations:
        raise ValueError("The training split has no annotated objects")
    return images, annotations, missing_labels


def load_yolo_dataset(source, splits, class_names=None, *, clip_labels=False):
    converted = {split: read_yolo_split(source, split, clip_labels=clip_labels) for split in splits}
    observed = {
        annotation["category_id"]
        for _, annotations, _ in converted.values()
        for annotation in annotations
    }
    if class_names is None:
        names = {class_id: f"class_{class_id}" for class_id in sorted(observed)}
    else:
        names = {
            class_id: name.strip()
            for class_id, name in enumerate(class_names.read_text(encoding="utf-8-sig").splitlines())
        }
        if not all(names.values()) or not observed.issubset(names):
            raise ValueError("Class names must be nonempty and cover every observed YOLO class ID")
    category_ids = {original_id: category_id for category_id, original_id in enumerate(names)}
    categories = [
        {"id": category_ids[original_id], "name": name, "supercategory": "object"}
        for original_id, name in names.items()
    ]
    documents, missing_labels = {}, {}
    for split, (images, annotations, missing) in converted.items():
        for annotation in annotations:
            annotation["category_id"] = category_ids[annotation["category_id"]]
        documents[split] = {
            "info": {"description": "Converted YOLO bounding boxes"},
            "images": images, "annotations": annotations, "categories": categories,
        }
        missing_labels[split] = missing
    return documents, missing_labels


def convert_dataset(source, destination, class_names, *, link_images=False, clip_labels=False):
    source = source.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}")
    if any(destination.is_relative_to(source / name) for name in ("images", "labels")):
        raise ValueError("Place the output outside the source images and labels directories")
    documents, missing_labels = load_yolo_dataset(source, SPLITS, class_names, clip_labels=clip_labels)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        output = Path(temporary) / "dataset"
        annotations_dir = output / "annotations"
        annotations_dir.mkdir(parents=True)
        for split, folder in SPLITS.items():
            source_images = source / "images" / split
            output_images = output / folder
            document = documents[split]
            if link_images:
                output_images.symlink_to(source_images, target_is_directory=True)
            else:
                output_images.mkdir()
                for image in document["images"]:
                    relative_path = image["file_name"]
                    target_image = output_images / relative_path
                    target_image.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_images / relative_path, target_image)
            (annotations_dir / f"instances_{folder}.json").write_text(
                json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if destination.exists():
            raise ValueError(f"Output already exists: {destination}")
        output.rename(destination)

    print(f"COCO dataset: {destination}")
    print(f"Classes: {len(documents['train']['categories'])}")
    for split, document in documents.items():
        print(
            f"{split}: {len(document['images'])} images, {len(document['annotations'])} boxes, "
            f"{missing_labels[split]} images without a label file"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="YOLO dataset root")
    parser.add_argument("--output", required=True, type=Path, help="New COCO dataset directory")
    parser.add_argument("--class-names", type=Path, help="Optional UTF-8 file with one name per YOLO class ID")
    parser.add_argument("--link-images", action="store_true", help="Reference the source image folders with symlinks")
    parser.add_argument("--clip-labels", action="store_true", help="Clip normalized annotations crossing image boundaries")
    args = parser.parse_args()
    try:
        convert_dataset(
            args.input, args.output, args.class_names, link_images=args.link_images,
            clip_labels=args.clip_labels,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")


if __name__ == "__main__":
    main()
