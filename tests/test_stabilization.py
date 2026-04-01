import importlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch


def install_stub_modules():
    if "cv2" not in sys.modules:
        cv2_stub = types.SimpleNamespace()
        cv2_stub.COLOR_BGR2RGB = 1
        cv2_stub.imread = lambda path: None
        cv2_stub.cvtColor = lambda img, code: img[:, :, ::-1]
        cv2_stub.imwrite = lambda path, data: True
        cv2_stub.resize = lambda img, size: img
        sys.modules["cv2"] = cv2_stub

    if "wget" not in sys.modules:
        sys.modules["wget"] = types.SimpleNamespace(download=lambda url: None)

    if "requests" not in sys.modules:
        requests_stub = types.ModuleType("requests")

        class _Response:
            status_code = 200
            headers = {}
            content = b""

            def raise_for_status(self):
                return None

            def json(self):
                raise ValueError

            def close(self):
                return None

            def iter_content(self, chunk_size=1024):
                return iter(())

        requests_stub.get = lambda *args, **kwargs: _Response()
        requests_stub.head = lambda *args, **kwargs: _Response()
        requests_stub.exceptions = types.SimpleNamespace(RequestException=Exception, Timeout=Exception)
        sys.modules["requests"] = requests_stub

    if "filelock" not in sys.modules:
        filelock_stub = types.ModuleType("filelock")

        class _FileLock:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        filelock_stub.FileLock = _FileLock
        sys.modules["filelock"] = filelock_stub

    if "yaml" not in sys.modules:
        yaml_stub = types.ModuleType("yaml")
        yaml_stub.Loader = object
        yaml_stub.dump = lambda data, stream: stream.write(str(data))
        yaml_stub.load = lambda stream, Loader=None: {}
        sys.modules["yaml"] = yaml_stub

    if "tqdm.auto" not in sys.modules:
        tqdm_auto_stub = types.ModuleType("tqdm.auto")

        class _Tqdm:
            def __init__(self, *args, **kwargs):
                pass

            def update(self, *args, **kwargs):
                return None

            def close(self):
                return None

        tqdm_auto_stub.tqdm = _Tqdm
        sys.modules["tqdm.auto"] = tqdm_auto_stub

    if "torchvision" not in sys.modules:
        torchvision_stub = types.ModuleType("torchvision")
        ops_stub = types.ModuleType("torchvision.ops")
        boxes_stub = types.ModuleType("torchvision.ops.boxes")

        class _FakeRoIPool:
            def __init__(self, *args, **kwargs):
                pass

        ops_stub.RoIPool = _FakeRoIPool
        boxes_stub.batched_nms = lambda *args, **kwargs: torch.tensor([], dtype=torch.int64)
        boxes_stub.nms = lambda *args, **kwargs: torch.tensor([], dtype=torch.int64)
        torchvision_stub.ops = ops_stub
        sys.modules["torchvision"] = torchvision_stub
        sys.modules["torchvision.ops"] = ops_stub
        sys.modules["torchvision.ops.boxes"] = boxes_stub


def import_fresh(module_name):
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


class StabilizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        install_stub_modules()
        cls.utils = import_fresh("utils")
        cls.processing_image = import_fresh("processing_image")
        cls.extracting_data = import_fresh("extracting_data")
        cls.visualizing_image = import_fresh("visualizing_image")
        cls.modeling_frcnn = import_fresh("modeling_frcnn")

    def test_parse_subset_ids_supports_space_delimited_filenames(self):
        subset_ids = self.extracting_data.parse_subset_ids(io.StringIO("120611.png 70182.png img_9.png"))
        self.assertEqual(subset_ids, {120611, 70182, 9})

    def test_parse_subset_ids_supports_structured_payloads(self):
        payload = '[{"img_id": 5}, {"filename": "abc_7.png"}, 11]'
        subset_ids = self.extracting_data.parse_subset_ids(io.StringIO(payload))
        self.assertEqual(subset_ids, {5, 7, 11})

    def test_file_generator_sorts_files_and_skips_empty_tail_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for filename in ("img_2.png", "img_1.png", "img_3.png"):
                open(os.path.join(tmpdir, filename), "w").close()

            extract = self.extracting_data.Extract.__new__(self.extracting_data.Extract)
            extract.inputdir = tmpdir
            extract.subset_list = None
            extract.batch = 2

            batches = list(extract.file_generator)

        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0][0], [1, 2])
        self.assertEqual(batches[1][0], [3])

    def test_pad_uses_dynamic_image_shape(self):
        class _Cfg:
            class INPUT:
                MIN_SIZE_TEST = 2
                MAX_SIZE_TEST = 10
                FORMAT = "BGR"

            class MODEL:
                DEVICE = "cpu"
                PIXEL_STD = [1.0, 1.0, 1.0]
                PIXEL_MEAN = [0.0, 0.0, 0.0]

            SIZE_DIVISIBILITY = 0
            PAD_VALUE = 0

        preprocess = self.processing_image.Preprocess(_Cfg)
        image_a = torch.ones(3, 4, 5)
        image_b = torch.ones(3, 2, 3)
        padded, sizes = preprocess.pad([image_a, image_b])

        self.assertEqual(tuple(padded.shape), (2, 3, 4, 5))
        self.assertEqual(sizes.tolist(), [[4, 5], [2, 3]])

    def test_resize_shortest_edge_keeps_zero_size_images_in_output_list(self):
        aug = self.processing_image.ResizeShortestEdge([0, 0], max_size=10)
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        output = aug([image])
        self.assertEqual(len(output), 1)
        self.assertTrue(np.array_equal(output[0], image))

    def test_get_data_parses_local_json_safely(self):
        with tempfile.NamedTemporaryFile("w+", delete=False) as handle:
            handle.write('["a", "b"]')
            path = handle.name
        try:
            parsed = self.utils.get_data(path)
        finally:
            os.unlink(path)

        self.assertEqual(parsed, ["a", "b"])

    def test_img_tensorize_validates_input_and_preserves_requested_format(self):
        fake_bgr = np.array([[[1, 2, 3]]], dtype=np.uint8)
        fake_cv2 = types.SimpleNamespace(
            COLOR_BGR2RGB=1,
            imread=lambda path: fake_bgr.copy(),
            cvtColor=lambda img, code: img[:, :, ::-1],
        )

        with mock.patch.object(self.utils, "cv2", fake_cv2):
            rgb = self.utils.img_tensorize("fake.png", input_format="RGB")
            bgr = self.utils.img_tensorize("fake.png", input_format="BGR")

        self.assertTrue(np.array_equal(rgb, fake_bgr[:, :, ::-1]))
        self.assertTrue(np.array_equal(bgr, fake_bgr))

    def test_img_tensorize_accepts_lowercase_format_names(self):
        fake_bgr = np.array([[[1, 2, 3]]], dtype=np.uint8)
        fake_cv2 = types.SimpleNamespace(
            COLOR_BGR2RGB=1,
            imread=lambda path: fake_bgr.copy(),
            cvtColor=lambda img, code: img[:, :, ::-1],
        )

        with mock.patch.object(self.utils, "cv2", fake_cv2):
            rgb = self.utils.img_tensorize("fake.png", input_format="rgb")

        self.assertTrue(np.array_equal(rgb, fake_bgr[:, :, ::-1]))

    def test_draw_boxes_allows_box_only_rendering(self):
        viz = self.visualizing_image.SingleImageViz(np.zeros((8, 8, 3), dtype=np.uint8))
        viz.draw_boxes(np.array([[1.0, 1.0, 6.0, 6.0]], dtype=np.float32))

    def test_pad_list_tensors_returns_padded_lists_without_mutating_input(self):
        first = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        second = torch.tensor([[5.0, 6.0]])
        tensors = [first, second]
        preds = torch.tensor([2, 1])

        padded = self.modeling_frcnn.pad_list_tensors(
            tensors,
            preds,
            max_detections=2,
            return_tensors=None,
            padding="max_detections",
            pad_value=0,
            location="cpu",
        )

        self.assertEqual(len(tensors), 2)
        self.assertEqual(padded, [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [0.0, 0.0]]])

    def test_pad_list_tensors_supports_numpy_conversion_without_padding(self):
        arrays = self.modeling_frcnn.pad_list_tensors(
            [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])],
            None,
            return_tensors="np",
            padding=None,
            location="cpu",
        )

        self.assertEqual(arrays.shape, (2, 2))

    def test_extract_call_finalizes_only_after_success(self):
        class FakeWriter:
            def __init__(self, features=None, path=None):
                self.write_calls = 0
                self.finalized = False

            def write_batch(self, batch):
                self.write_calls += 1

            def finalize(self):
                self.finalized = True
                return 1, 1024

        class FakeFeatures:
            def encode_batch(self, batch):
                return batch

        fake_writer = FakeWriter()
        fake_datasets = types.SimpleNamespace(
            ArrowWriter=lambda features, path: fake_writer,
            Dataset=types.SimpleNamespace(from_file=lambda path: None),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "img_1.png"), "w").close()
            extract = self.extracting_data.Extract.__new__(self.extracting_data.Extract)
            extract.inputdir = tmpdir
            extract.outputfile = os.path.join(tmpdir, "out.datasets")
            extract.batch = 1
            extract.subset_list = None
            extract.schema = FakeFeatures()
            extract.config = types.SimpleNamespace(MAX_DETECTIONS=2)
            extract.preprocess = lambda filepaths: ("images", "sizes", "scales")
            extract.model = lambda *args, **kwargs: {"normalized_boxes": np.zeros((1, 2, 4), dtype=np.float32)}

            with mock.patch.object(self.extracting_data, "datasets", fake_datasets):
                self.extracting_data.TEST = False
                extract()

        self.assertEqual(fake_writer.write_calls, 1)
        self.assertTrue(fake_writer.finalized)

    def test_extract_call_does_not_finalize_on_failure(self):
        class FakeWriter:
            def __init__(self, features=None, path=None):
                self.finalized = False

            def write_batch(self, batch):
                raise RuntimeError("boom")

            def finalize(self):
                self.finalized = True
                return 1, 1024

        class FakeFeatures:
            def encode_batch(self, batch):
                return batch

        fake_writer = FakeWriter()
        fake_datasets = types.SimpleNamespace(
            ArrowWriter=lambda features, path: fake_writer,
            Dataset=types.SimpleNamespace(from_file=lambda path: None),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "img_1.png"), "w").close()
            extract = self.extracting_data.Extract.__new__(self.extracting_data.Extract)
            extract.inputdir = tmpdir
            extract.outputfile = os.path.join(tmpdir, "out.datasets")
            extract.batch = 1
            extract.subset_list = None
            extract.schema = FakeFeatures()
            extract.config = types.SimpleNamespace(MAX_DETECTIONS=2)
            extract.preprocess = lambda filepaths: ("images", "sizes", "scales")
            extract.model = lambda *args, **kwargs: {"normalized_boxes": np.zeros((1, 2, 4), dtype=np.float32)}

            with mock.patch.object(self.extracting_data, "datasets", fake_datasets):
                self.extracting_data.TEST = False
                with self.assertRaises(RuntimeError):
                    extract()

        self.assertFalse(fake_writer.finalized)


if __name__ == "__main__":
    unittest.main()
