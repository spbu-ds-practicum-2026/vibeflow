def classify_object(area, circularity, aspect_ratio, brightness_ratio):
    if area < 15:
        return "Неопределённый"

    if aspect_ratio > 3 and brightness_ratio > 1.3:
        return "Комета"

    if circularity < 0.65 and area > 1000 and aspect_ratio < 2:
        return "Галактика"

    if area > 300 and circularity > 0.65 and aspect_ratio < 1.5:
        return "Планета"

    return "Неопределённый"
