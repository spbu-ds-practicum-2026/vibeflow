from math import hypot

import cv2
import numpy as np
from PIL import Image

from analyzer.classification import classify_object

def get_brightness_ratio(gray, contour):
    rect = cv2.minAreaRect(contour)
    (cx, cy), (w, h), angle = rect

    if min(w, h) < 1:
        return 1.0

    x, y, bw, bh = cv2.boundingRect(contour)
    fragment = gray[y:y+bh, x:x+bw]

    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.drawContours(
        mask, [contour - [x, y]], -1, 255, -1
    )

    direction = np.array([
        np.cos(np.radians(angle)),
        np.sin(np.radians(angle))
    ])

    if h > w:
        direction = np.array([
            -direction[1], direction[0]
        ])

    yy, xx = np.nonzero(mask)

    if len(xx) < 10:
        return 1.0

    positions = xx * direction[0] + yy * direction[1]

    low = np.percentile(positions, 20)
    high = np.percentile(positions, 80)

    first = fragment[yy[positions <= low], xx[positions <= low]]
    last = fragment[yy[positions >= high], xx[positions >= high]]

    if len(first) == 0 or len(last) == 0:
        return 1.0

    b1 = float(np.mean(first))
    b2 = float(np.mean(last))

    return max(b1, b2) / max(1.0, min(b1, b2))

def find_contours(gray, closing=False):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if closing:
        background = cv2.GaussianBlur(gray, (101, 101), 0)
        processed = cv2.subtract(gray, background)
    else:
        processed = blurred

    _, binary = cv2.threshold(
        processed,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    if closing:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (15, 3)
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours


def detect_objects(crop):
    with Image.open(crop["path"]) as image:
        rgb = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contours = find_contours(gray)

    objects = []
    small_points = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 10:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(contour)

        if area <= 100:
            small_points.append((cx, cy))
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / perimeter**2

        x, y, w, h = cv2.boundingRect(contour)
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        aspect_ratio = max(width, height) / max(1, min(width, height))
        
        fragment = gray[y:y+h, x:x+w]
        mask = np.zeros((h, w), dtype=np.uint8)

        cv2.drawContours(
            mask, [contour - [x, y]], -1, 255, -1
        )

        brightness = cv2.mean(fragment, mask=mask)[0]

        brightness_ratio = 1.0
        if aspect_ratio > 3:
            brightness_ratio = get_brightness_ratio(gray, contour)
        objects.append({
            "type": classify_object(
                area, circularity, aspect_ratio, brightness_ratio
            ),
            "x": int(cx) + crop["x"],
            "y": int(cy) + crop["y"],
            "radius": max(1, int(np.ceil(radius))),
            "area": round(area, 2),
            "brightness": round(brightness, 2),
            "crop": crop["path"]
        })

    # Локальные звёздные поля
    height, width = gray.shape
    cell_size = 250

    for top in range(0, height, cell_size):
        for left in range(0, width, cell_size):
            points = [
                (x, y) for x, y in small_points
                if left <= x < left + cell_size
                and top <= y < top + cell_size
            ]

            if len(points) < 40:
                continue

            xs, ys = zip(*points)
            cx = int(np.mean(xs))
            cy = int(np.mean(ys))

            radius = max(
                1,
                int(max(
                    hypot(x - cx, y - cy)
                    for x, y in points
                ))
            )

            objects.append({
                "type": "Звёздное поле",
                "x": cx + crop["x"],
                "y": cy + crop["y"],
                "radius": radius,
                "area": 0,
                "brightness": round(
                    float(gray[
                        top:min(top + cell_size, height),
                        left:min(left + cell_size, width)
                    ].mean()), 2
                ),
                "crop": crop["path"]
            })

    return objects


def detect_large_objects(image_path):
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Сильное размытие для выделения крупных структур
    blurred = cv2.GaussianBlur(gray, (101, 101), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = gray.shape
    image_area = width * height

    objects = []

    for contour in contours:
        area = cv2.contourArea(contour)

        relative_area = area / image_area

        # Рассматриваем только очень крупные области
        if relative_area < 0.15:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(contour)

        objects.append({
            "type": "Неопределённый",
            "x": int(cx),
            "y": int(cy),
            "radius": max(1, int(np.ceil(radius))),
            "area": round(area, 2),
            "brightness": round(
                float(cv2.mean(gray)[0]), 2
            ),
            "crop": "Полное изображение"
        })

    return objects


def merge_objects(objects):
    result = []

    for obj in sorted(
        objects,
        key=lambda item: item["radius"],
        reverse=True
    ):
        if any(
            obj["type"] == saved["type"]
            and hypot(
                obj["x"] - saved["x"],
                obj["y"] - saved["y"]
            ) < min(obj["radius"], saved["radius"]) * 0.5
            and abs(obj["radius"] - saved["radius"])
            < max(obj["radius"], saved["radius"]) * 0.5
            for saved in result
        ):
            continue

        result.append(obj)

    return result

def detect_comet_candidates(image_path):
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Убираем плавно меняющийся фон
    background = cv2.GaussianBlur(gray, (101, 101), 0)
    difference = cv2.subtract(gray, background)

    # Метод Оцу
    _, binary = cv2.threshold(
        difference, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Соединяем небольшие разрывы
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (15, 3)
    )

    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    objects = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 500:
            continue

        rect = cv2.minAreaRect(contour)
        width, height = rect[1]

        aspect_ratio = max(width, height) / max(
            1, min(width, height)
        )

        # Только длинные вытянутые области
        if aspect_ratio < 3 or max(width, height) < 200:
            continue

        brightness_ratio = get_brightness_ratio(gray, contour)

        (cx, cy), radius = cv2.minEnclosingCircle(contour)

        objects.append({
            "type": "Комета",
            "x": int(cx),
            "y": int(cy),
            "radius": max(1, int(np.ceil(radius))),
            "area": round(area, 2),
            "brightness": round(
                float(gray[
                    max(0, int(cy-radius)):
                    min(gray.shape[0], int(cy+radius)+1),
                    max(0, int(cx-radius)):
                    min(gray.shape[1], int(cx+radius)+1)
                ].mean()), 2
            ),
            "crop": "Полное изображение"
        })

    return objects
