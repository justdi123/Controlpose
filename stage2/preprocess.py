"""Minimal image preprocessing for Stage 2 sketch-to-SMPL inference."""
from typing import Tuple, Union

import cv2
import numpy as np
import torch

IMG_RES = 224
IMG_NORM_MEAN = (0.485, 0.456, 0.406)
IMG_NORM_STD = (0.229, 0.224, 0.225)


def _get_transform(center: np.ndarray, scale: float, res: Tuple[int, int]) -> np.ndarray:
    h = 200.0 * scale
    t = np.zeros((3, 3), dtype=np.float64)
    t[0, 0] = float(res[1]) / h
    t[1, 1] = float(res[0]) / h
    t[0, 2] = res[1] * (-float(center[0]) / h + 0.5)
    t[1, 2] = res[0] * (-float(center[1]) / h + 0.5)
    t[2, 2] = 1.0
    return t


def _transform_pt(pt: Tuple[float, float], center: np.ndarray, scale: float, res: Tuple[int, int], invert: bool = False) -> np.ndarray:
    t = _get_transform(center, scale, res)
    if invert:
        t = np.linalg.inv(t)
    new_pt = np.dot(t, np.array([pt[0] - 1.0, pt[1] - 1.0, 1.0]))
    return new_pt[:2].astype(int) + 1


def crop_image(img: np.ndarray, center: np.ndarray, scale: float, res: Tuple[int, int] = (IMG_RES, IMG_RES)) -> np.ndarray:
    """Crop and resize an image around (center, scale) matching SPIN / BaseDataset."""
    ul = _transform_pt((1, 1), center, scale, res, invert=True) - 1
    br = _transform_pt((res[0] + 1, res[1] + 1), center, scale, res, invert=True) - 1

    new_h, new_w = int(br[1] - ul[1]), int(br[0] - ul[0])
    if new_h <= 0 or new_w <= 0 or new_h > 15000 or new_w > 15000:
        return cv2.resize(img, (res[1], res[0]))

    new_shape = (new_h, new_w, img.shape[2]) if img.ndim == 3 else (new_h, new_w)
    new_img = np.zeros(new_shape, dtype=img.dtype)

    h, w = img.shape[:2]
    new_x0, new_x1 = max(0, -ul[0]), min(br[0], w) - ul[0]
    new_y0, new_y1 = max(0, -ul[1]), min(br[1], h) - ul[1]
    old_x0, old_x1 = max(0, ul[0]), min(w, br[0])
    old_y0, old_y1 = max(0, ul[1]), min(h, br[1])

    if (new_y1 - new_y0) == (old_y1 - old_y0) and (new_x1 - new_x0) == (old_x1 - old_x0) and new_y1 > new_y0 and new_x1 > new_x0:
        new_img[new_y0:new_y1, new_x0:new_x1] = img[old_y0:old_y1, old_x0:old_x1]
    else:
        return cv2.resize(img, (res[1], res[0]))

    return cv2.resize(new_img, (res[1], res[0]))


def auto_crop_sketch(img_rgb: np.ndarray, bbox_scale: float = 1.0, img_res: int = IMG_RES) -> np.ndarray:
    """Detect foreground bounding box (works for both black-on-white and white-on-black) and crop."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > 5 if gray.mean() < 128 else gray < 250
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return cv2.resize(img_rgb, (img_res, img_res))

    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
    scale = max(x2 - x1, y2 - y1) / 200.0 * bbox_scale
    if scale <= 1e-4:
        return cv2.resize(img_rgb, (img_res, img_res))
    return crop_image(img_rgb, center, scale, (img_res, img_res))


def preprocess_sketch(
    image: Union[str, np.ndarray],
    crop_mode: str = "auto",
    bbox_scale: float = 1.0,
    invert: bool = False,
    img_res: int = IMG_RES,
) -> torch.Tensor:
    """Load and preprocess a sketch into a normalized (1, 3, H, W) tensor.

    Args:
        image: File path or uint8 BGR/RGB numpy array (if str, read via cv2 and converted to RGB;
            if ndarray, assumed to be RGB).
        crop_mode: 'auto' (tight foreground crop, matching BaseDataset auto_crop) or 'resize'.
        bbox_scale: Expansion factor for auto crop bounding box.
        invert: If True, invert pixel values (255 - img), useful when converting between
            white-background and black-background sketches.
        img_res: Model input resolution (default 224).

    Returns:
        Float32 tensor of shape (1, 3, img_res, img_res).
    """
    if isinstance(image, str):
        img_bgr = cv2.imread(image)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {image}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = image.copy()
        if img_rgb.ndim == 2:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)

    if invert:
        img_rgb = 255 - img_rgb

    if crop_mode == "auto":
        img_rgb = auto_crop_sketch(img_rgb, bbox_scale=bbox_scale, img_res=img_res)
    elif crop_mode == "resize":
        img_rgb = cv2.resize(img_rgb, (img_res, img_res))
    else:
        raise ValueError(f"Unsupported crop_mode: {crop_mode!r}. Expected 'auto' or 'resize'.")

    tensor = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMG_NORM_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMG_NORM_STD, dtype=torch.float32).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0)
