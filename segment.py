"""Запуск предобученной SAM 2.1 для сегментации по точкам на RGB-снимке."""

import numpy as np
import onnxruntime as ort
from PIL import Image

from download_model import ASSETS


INPUT_SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CONTRAST_OFFSET = np.array([20, 32, 45], dtype=np.float32)
CONTRAST_GAIN = 3.1


def enhance_contrast(rgb: np.ndarray) -> np.ndarray:
    """Единое фотометрическое преобразование TCI для демонстрационных участков."""
    return np.clip((rgb.astype(np.float32) - CONTRAST_OFFSET) * CONTRAST_GAIN, 0, 255).astype(np.uint8)


class Segmenter:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(ASSETS / "encoder.onnx"), options, providers=providers)
        self.decoder = ort.InferenceSession(str(ASSETS / "decoder.onnx"), options, providers=providers)

    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        resized = Image.fromarray(rgb).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
        normalized = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        values = self.encoder.run(None, {"image": tensor})
        return {output.name: value for output, value in zip(self.encoder.get_outputs(), values, strict=True)}

    def candidates(self, rgb: np.ndarray, embeddings: dict[str, np.ndarray], points: list[tuple[int, int, int]]) -> list[np.ndarray]:
        height, width = rgb.shape[:2]
        coordinates = np.array([[x * INPUT_SIZE / width, y * INPUT_SIZE / height] for x, y, _ in points], dtype=np.float32)
        labels = np.array([label for _, _, label in points], dtype=np.int64)
        logits, scores = self.decoder.run(["mask_logits", "iou"], {
            **embeddings, "point_coords": coordinates[None], "point_labels": labels[None],
        })
        # Один клик может соответствовать нескольким объектам. Упорядочиваем маски по оценке модели.
        indices = [1 + index for index in np.argsort(-scores[0, 1:], kind="stable")] if len(points) == 1 else [0]
        masks = []
        for index in indices:
            image = Image.fromarray(logits[0, index]).resize((width, height), Image.Resampling.BILINEAR)
            masks.append(np.asarray(image) > 0)
        return masks
