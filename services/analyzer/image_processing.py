from pathlib import Path
from datetime import datetime
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

def create_result_paths(image_path):

    name = Path(image_path).stem

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_name = (
        f"{name}_{timestamp}_{uuid4().hex[:6]}"
    )

    paths = {
        "processed": (
            RESULTS_DIR / "processed"
            / f"{run_name}.png"
        ),
        "table": (
            RESULTS_DIR / "tables"
            / f"{run_name}.csv"
        )
    }

    for path in paths.values():

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    return paths

def load_rgb(image_path):

    with Image.open(image_path) as image:

        return np.array(
            image.convert("RGB")
        )

def adjust_image(
    image,
    brightness=50,
    contrast=50,
    noise=0
):

    alpha = contrast / 50
    beta = (brightness - 50) * 2.55

    result = image.astype(np.float32)

    result = (
        (result - 127.5) * alpha
        + 127.5 + beta
    )

    result = np.clip(
        result, 0, 255
    ).astype(np.uint8)

    if noise > 0:

        kernel = 2 * (noise // 10) + 1
        kernel = max(3, kernel)

        result = cv2.GaussianBlur(
            result,
            (kernel, kernel),
            0
        )

    return result


