import base64
import io
from functools import lru_cache
from typing import Literal

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, ImageFilter
from rembg import new_session, remove

router = APIRouter(prefix="/studio", tags=["AI Photo Studio"])

CANVAS_SIZE = 1200

BACKDROPS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "ivory_studio": ((250, 248, 244), (232, 226, 216)),
    "warm_sandstone": ((236, 220, 200), (205, 180, 152)),
    "slate_gallery": ((66, 72, 82), (38, 42, 48)),
    "terracotta_wall": ((196, 126, 102), (148, 86, 68)),
    "linen_daylight": ((242, 244, 240), (218, 222, 214)),
}


@lru_cache(maxsize=2)
def _get_rembg_session(model_name: str):
    """Lazily initialize the U2-Net or IS-Net ONNX segmentation session."""
    return new_session(model_name)


def score_photo_quality(image_bytes: bytes) -> dict:
    """Compute a 0–100 photo quality score using OpenCV metrics."""
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image bytes.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    sharpness_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    sharpness_score = min(35.0, (sharpness_var / 300.0) * 35.0)
    brightness_score = max(0.0, 25.0 - abs(brightness - 135.0) * 0.25)
    contrast_score = min(20.0, (contrast / 65.0) * 20.0)
    min_dim = min(width, height)
    resolution_score = 20.0 if min_dim >= 800 else max(5.0, (min_dim / 800.0) * 20.0)

    total = int(round(min(100.0, max(0.0, sharpness_score + brightness_score + contrast_score + resolution_score))))

    tips = []
    if sharpness_var < 120:
        tips.append("Hold the phone steady or tap to focus — image looks slightly blurry.")
    if brightness < 85:
        tips.append("Move closer to natural daylight — image is underexposed.")
    elif brightness > 205:
        tips.append("Reduce direct glare — highlights are washed out.")
    if min_dim < 800:
        tips.append("Shoot at a higher resolution for sharper marketplace zoom.")
    if not tips:
        tips.append("Good lighting, focus, and framing for studio compositing.")

    return {
        "score": total,
        "resolution": f"{width}x{height}",
        "metrics": {
            "sharpness_laplacian": round(sharpness_var, 2),
            "brightness_mean": round(brightness, 2),
            "contrast_std": round(contrast, 2),
        },
        "coaching_tips": tips,
    }


def build_backdrop(name: str, size: int = CANVAS_SIZE) -> Image.Image:
    """Generate a smooth 1200x1200 vertical-gradient studio backdrop."""
    top_rgb, bottom_rgb = BACKDROPS.get(name, BACKDROPS["ivory_studio"])
    y_ratio = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    top = np.array(top_rgb, dtype=np.float32).reshape(1, 1, 3)
    bottom = np.array(bottom_rgb, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip(top * (1.0 - y_ratio) + bottom * y_ratio, 0, 255).astype(np.uint8)
    rgb = np.broadcast_to(rgb, (size, size, 3)).copy()
    return Image.fromarray(rgb, mode="RGB").convert("RGBA")


def composite_product_shot(image_bytes: bytes, backdrop_name: str, model_name: str) -> bytes:
    """Remove background with rembg (ONNX) and place product with a soft drop shadow."""
    session = _get_rembg_session(model_name)
    cutout_bytes = remove(image_bytes, session=session)

    cutout = Image.open(io.BytesIO(cutout_bytes)).convert("RGBA")
    bbox = cutout.getbbox()
    if bbox:
        cutout = cutout.crop(bbox)

    target_box = int(CANVAS_SIZE * 0.78)
    cw, ch = cutout.size
    scale = min(target_box / max(cw, 1), target_box / max(ch, 1))
    new_size = (max(1, int(cw * scale)), max(1, int(ch * scale)))
    cutout = cutout.resize(new_size, Image.Resampling.LANCZOS)

    pos_x = (CANVAS_SIZE - new_size[0]) // 2
    pos_y = (CANVAS_SIZE - new_size[1]) // 2

    backdrop = build_backdrop(backdrop_name, CANVAS_SIZE)

    alpha = cutout.split()[3]
    shadow_layer = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (0, 0, 0, 0))
    shadow_fill = Image.new("RGBA", cutout.size, (20, 20, 20, 95))
    shadow_layer.paste(shadow_fill, (pos_x + 18, pos_y + 26), mask=alpha)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=22))

    canvas = Image.alpha_composite(backdrop, shadow_layer)
    canvas.alpha_composite(cutout, dest=(pos_x, pos_y))

    out = io.BytesIO()
    canvas.convert("RGB").save(out, format="JPEG", quality=92)
    return out.getvalue()


@router.post("/process")
async def process_studio_image(
    image: UploadFile = File(...),
    backdrop: str = Form("ivory_studio"),
    model: Literal["u2net", "isnet-general-use"] = Form("u2net"),
):
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    try:
        quality = score_photo_quality(raw_bytes)
        studio_bytes = composite_product_shot(raw_bytes, backdrop, model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "backdrop": backdrop if backdrop in BACKDROPS else "ivory_studio",
        "available_backdrops": list(BACKDROPS.keys()),
        "segmentation_model": model,
        "onnx_providers": ort.get_available_providers(),
        "quality": quality,
        "studio_image_base64": base64.b64encode(studio_bytes).decode("utf-8"),
    }