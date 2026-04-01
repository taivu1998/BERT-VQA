import argparse
import ast
import json
import os
import sys
from collections import OrderedDict

import numpy as np
import torch

from processing_image import Preprocess
from utils import Config


"""
USAGE:
``python extracting_data.py -i <img_dir> -o <dataset_file>.datasets <batch_size>``
"""


TEST = False
MODEL_NAME = "unc-nlp/frcnn-vg-finetuned"
_CONFIG = None
_DEFAULT_SCHEMA = None

try:
    import datasets
except ImportError:  # pragma: no cover - exercised indirectly in import-safe tests
    datasets = None


def _require_datasets():
    if datasets is None:
        raise ImportError("The 'datasets' package is required to extract features.")
    return datasets


def get_config():
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config.from_pretrained(MODEL_NAME)
    return _CONFIG


def get_default_schema(config=None):
    global _DEFAULT_SCHEMA
    config = config if config is not None else get_config()
    if _DEFAULT_SCHEMA is None or _DEFAULT_SCHEMA["boxes"].shape[0] != config.MAX_DETECTIONS:
        ds = _require_datasets()
        _DEFAULT_SCHEMA = ds.Features(
            OrderedDict(
                {
                    "attr_ids": ds.Sequence(length=config.MAX_DETECTIONS, feature=ds.Value("float32")),
                    "attr_probs": ds.Sequence(length=config.MAX_DETECTIONS, feature=ds.Value("float32")),
                    "boxes": ds.Array2D((config.MAX_DETECTIONS, 4), dtype="float32"),
                    "img_id": ds.Value("int32"),
                    "obj_ids": ds.Sequence(length=config.MAX_DETECTIONS, feature=ds.Value("float32")),
                    "obj_probs": ds.Sequence(length=config.MAX_DETECTIONS, feature=ds.Value("float32")),
                    "roi_features": ds.Array2D((config.MAX_DETECTIONS, 2048), dtype="float32"),
                    "sizes": ds.Sequence(length=2, feature=ds.Value("float32")),
                    "preds_per_image": ds.Value(dtype="int32"),
                }
            )
        )
    return _DEFAULT_SCHEMA


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Extract FRCNN region features for a directory of images.")
    parser.add_argument("-i", "--inputdir", required=True, help="Directory containing images to process.")
    parser.add_argument("-o", "--outfile", required=True, help="Output .datasets file to create.")
    parser.add_argument(
        "-b",
        "--batch_size",
        type=int,
        default=1,
        help="Number of images to process at once. Values <= 0 default to 1.",
    )
    parser.add_argument(
        "-s",
        "--subset_list",
        help="Optional file containing image ids or filenames to keep.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args(argv)


def parse_subset_entries(text):
    text = text.strip()
    if not text:
        return []

    parsers = (json.loads, ast.literal_eval)
    for parser in parsers:
        try:
            parsed = parser(text)
            break
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            parsed = None
    if parsed is None:
        return text.replace("\n", " ").split()
    if isinstance(parsed, dict):
        return list(parsed.keys())
    if isinstance(parsed, (list, tuple, set)):
        return list(parsed)
    return [parsed]


def _entry_to_img_id(entry):
    if isinstance(entry, dict):
        for key in ("img_id", "image_id", "id", "file", "filename", "image"):
            if key in entry:
                entry = entry[key]
                break
        else:
            raise ValueError(f"Unsupported subset entry: {entry!r}")
    if isinstance(entry, (int, np.integer)):
        return int(entry)
    if isinstance(entry, str):
        normalized = os.path.basename(entry.strip())
        if not normalized:
            raise ValueError("Subset entry cannot be empty.")
        stem = normalized.split(".")[0]
        stem = stem.split("_")[-1]
        return int(stem)
    raise ValueError(f"Unsupported subset entry type: {type(entry).__name__}")


def parse_subset_ids(stream):
    return {_entry_to_img_id(entry) for entry in parse_subset_entries(stream.read())}


def tryload(stream):
    return parse_subset_entries(stream.read())


class Extract:
    def __init__(
        self,
        argv=sys.argv[1:],
        *,
        config=None,
        model=None,
        preprocess=None,
        schema=None,
    ):
        args = parse_args(argv)
        if not os.path.isdir(args.inputdir):
            raise FileNotFoundError(f"Input directory does not exist: {args.inputdir}")
        if os.path.exists(args.outfile) and not args.overwrite:
            raise FileExistsError(f"Output file already exists: {args.outfile}")

        self.inputdir = os.path.realpath(args.inputdir)
        self.outputfile = os.path.realpath(args.outfile)
        self.batch = args.batch_size if args.batch_size > 0 else 1
        self.subset_list = None
        if args.subset_list is not None:
            with open(os.path.realpath(args.subset_list)) as stream:
                self.subset_list = parse_subset_ids(stream)

        self.config = config if config is not None else get_config()
        if torch.cuda.is_available():
            self.config.MODEL.DEVICE = "cuda"
        self.schema = schema if schema is not None else get_default_schema(self.config)
        self.preprocess = preprocess if preprocess is not None else Preprocess(self.config)

        if model is None:
            from modeling_frcnn import GeneralizedRCNN

            model = GeneralizedRCNN.from_pretrained(MODEL_NAME, config=self.config)
        self.model = model

    def _vqa_file_split(self, file):
        img_id = _entry_to_img_id(file)
        filepath = os.path.join(self.inputdir, file)
        return (img_id, filepath)

    def _iter_input_files(self):
        for file in sorted(os.listdir(self.inputdir)):
            filepath = os.path.join(self.inputdir, file)
            if os.path.isfile(filepath):
                yield file

    @property
    def file_generator(self):
        batch = []
        for file in self._iter_input_files():
            img_id, filepath = self._vqa_file_split(file)
            if self.subset_list is not None and img_id not in self.subset_list:
                continue
            batch.append((img_id, filepath))
            if len(batch) == self.batch:
                yield [list(items) for items in zip(*batch)]
                batch = []

        if batch:
            yield [list(items) for items in zip(*batch)]

    def __call__(self):
        ds = _require_datasets()
        writer = None
        completed = False
        try:
            if not TEST:
                writer = ds.ArrowWriter(features=self.schema, path=self.outputfile)
            for img_ids, filepaths in self.file_generator:
                images, sizes, scales_yx = self.preprocess(filepaths)
                output_dict = self.model(
                    images,
                    sizes,
                    scales_yx=scales_yx,
                    padding="max_detections",
                    max_detections=self.config.MAX_DETECTIONS,
                    pad_value=0,
                    return_tensors="np",
                    location="cpu",
                )
                output_dict["boxes"] = output_dict.pop("normalized_boxes")
                if not TEST:
                    output_dict["img_id"] = np.array(img_ids)
                    batch = self.schema.encode_batch(output_dict)
                    writer.write_batch(batch)
                if TEST:
                    break
            completed = True
        finally:
            if not TEST and writer is not None and completed:
                num_examples, num_bytes = writer.finalize()
                print(f"Success! You wrote {num_examples} entry(s) and {num_bytes >> 20} mb")


if __name__ == "__main__":
    extract = Extract(sys.argv[1:])
    extract()
    if not TEST:
        dataset = _require_datasets().Dataset.from_file(extract.outputfile)
        # wala!
        # print(np.array(dataset[0:2]["roi_features"]).shape)
