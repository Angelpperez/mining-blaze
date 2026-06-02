from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms


@dataclass
class AugmentedView:
    image: np.ndarray
    metadata: dict


def make_simclr_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.35),
            transforms.RandomRotation(degrees=10, fill=0),
            transforms.ColorJitter(brightness=0.25, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def make_eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def random_ssl_view(
    intensity_uint8: np.ndarray,
    confidence: np.ndarray,
    image_size: int,
    min_confidence: float,
    rng: np.random.Generator,
    max_attempts: int = 80,
) -> AugmentedView:
    if intensity_uint8.shape[:2] != confidence.shape[:2]:
        raise ValueError("Intensity and confidence images must have matching height and width.")

    source_h, source_w = intensity_uint8.shape[:2]
    crop_x, crop_y, crop_w, crop_h, mean_confidence = _sample_confident_crop(
        confidence, image_size, min_confidence, rng, max_attempts
    )

    crop = intensity_uint8[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
    crop = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
    crop = crop.astype(np.float32)

    brightness_factor = float(rng.uniform(0.7, 1.3))
    contrast_factor = float(rng.uniform(0.7, 1.4))
    crop = (crop - 127.5) * contrast_factor + 127.5
    crop = crop * brightness_factor

    blur_kernel = int(rng.choice([0, 3, 5]))
    if blur_kernel > 0:
        crop = cv2.GaussianBlur(crop, (blur_kernel, blur_kernel), sigmaX=0)

    dust_level = float(rng.uniform(0.0, 0.35))
    if dust_level > 0:
        crop = _apply_synthetic_dust(crop, dust_level, rng)

    noise_sigma = float(rng.uniform(0.0, 8.0))
    if noise_sigma > 0:
        crop += rng.normal(0.0, noise_sigma, size=crop.shape).astype(np.float32)

    rotation_deg = float(rng.uniform(-12.0, 12.0))
    crop = _rotate(crop, rotation_deg)

    occlusion = bool(rng.random() < 0.35)
    if occlusion:
        crop = _apply_random_occlusion(crop, rng)

    crop = np.clip(crop, 0, 255).astype(np.uint8)
    metadata = {
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "brightness_factor": brightness_factor,
        "contrast_factor": contrast_factor,
        "dust_level": dust_level,
        "blur_kernel": blur_kernel,
        "occlusion": int(occlusion),
        "rotation_deg": rotation_deg,
        "mean_confidence": mean_confidence,
        "source_width": source_w,
        "source_height": source_h,
    }
    return AugmentedView(image=crop, metadata=metadata)


def _sample_confident_crop(
    confidence: np.ndarray,
    image_size: int,
    min_confidence: float,
    rng: np.random.Generator,
    max_attempts: int,
) -> tuple[int, int, int, int, float]:
    height, width = confidence.shape[:2]
    min_side = max(8, min(height, width, image_size))
    max_side = min(height, width)

    best: tuple[int, int, int, int, float] | None = None
    for _ in range(max_attempts):
        side = int(rng.integers(min_side, max_side + 1))
        aspect = float(rng.uniform(0.75, 1.33))
        crop_w = int(np.clip(side * aspect, 8, width))
        crop_h = int(np.clip(side / aspect, 8, height))
        crop_x = int(rng.integers(0, max(1, width - crop_w + 1)))
        crop_y = int(rng.integers(0, max(1, height - crop_h + 1)))
        mean_confidence = float(np.mean(confidence[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]))
        candidate = (crop_x, crop_y, crop_w, crop_h, mean_confidence)
        if best is None or mean_confidence > best[-1]:
            best = candidate
        if mean_confidence >= min_confidence:
            return candidate

    if best is None:
        return 0, 0, width, height, float(np.mean(confidence))
    return best


def _apply_synthetic_dust(image: np.ndarray, dust_level: float, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    low_res = rng.uniform(120, 255, size=(max(2, height // 16), max(2, width // 16))).astype(np.float32)
    haze = cv2.resize(low_res, (width, height), interpolation=cv2.INTER_CUBIC)
    return image * (1.0 - dust_level) + haze * dust_level


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _apply_random_occlusion(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    rect_w = int(rng.integers(max(4, width // 12), max(5, width // 3)))
    rect_h = int(rng.integers(max(4, height // 12), max(5, height // 3)))
    x0 = int(rng.integers(0, max(1, width - rect_w + 1)))
    y0 = int(rng.integers(0, max(1, height - rect_h + 1)))
    fill_value = float(rng.uniform(0, 80))
    output = image.copy()
    output[y0 : y0 + rect_h, x0 : x0 + rect_w] = fill_value
    return output


def to_pil_grayscale(image: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L")
