import io
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageOps

@dataclass
class VisionConfig:
    brightness: float = 0.6  # 0..1 darker, >1 brighter
    normalize: bool = False

def make_smiley(size=96) -> Image.Image:
    img = Image.new('L', (size,size), color=255)
    d = ImageDraw.Draw(img)
    d.ellipse((16,16,40,40), fill=0)
    d.ellipse((56,16,80,40), fill=0)
    d.arc((20,36,76,84), start=200, end=340, fill=0, width=6)
    return img

def apply_brightness(img: Image.Image, factor: float) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    arr = np.clip(arr * factor, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def naive_smile_detector(img: Image.Image) -> float:
    # very silly proxy: average darkness in the lower half (assumes smile arc)
    arr = np.array(img).astype(np.float32)
    lower = arr[arr.shape[0]//2:, :]
    score = (255.0 - lower.mean())/255.0  # higher is "more smile"
    return float(score)

def run(config: VisionConfig) -> Tuple[Image.Image, float, float]:
    base = make_smiley()
    dark = apply_brightness(base, config.brightness)
    if config.normalize:
        # simple brightness normalization
        dark = ImageOps.autocontrast(dark)
    base_score = naive_smile_detector(base)
    dark_score = naive_smile_detector(dark)
    return dark, base_score, dark_score
