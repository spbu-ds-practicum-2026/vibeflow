from math import hypot

from config import REGION_PADDING

def touches_boundary(obj, bounds, width, height):

    left, top, right, bottom = bounds

    x = obj["x"]
    y = obj["y"]
    radius = obj["radius"]

    return (
        (left > 0 and x - radius <= left)
        or
        (top > 0 and y - radius <= top)
        or
        (right < width and x + radius >= right - 1)
        or
        (bottom < height and y + radius >= bottom - 1)
    )

def get_region(obj, width, height):

    x = obj["x"]
    y = obj["y"]
    radius = obj["radius"]

    return [
        max(0, x - radius - REGION_PADDING),
        max(0, y - radius - REGION_PADDING),
        min(width, x + radius + REGION_PADDING + 1),
        min(height, y + radius + REGION_PADDING + 1)
    ]

def intersects(first, second):

    return (
        first[0] < second[2]
        and first[2] > second[0]
        and first[1] < second[3]
        and first[3] > second[1]
    )

def union_regions(first, second):

    return [
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3])
    ]

def merge_regions(regions):

    result = []

    for region in regions:

        index = 0

        while index < len(result):

            if intersects(region, result[index]):

                region = union_regions(
                    region,
                    result.pop(index)
                )

                index = 0

            else:
                index += 1

        result.append(region)

    return result

def find_boundary_regions(chunks, width, height):

    regions = []

    for chunk in chunks:

        bounds = chunk["bounds"]

        for obj in chunk["objects"]:

            if touches_boundary(
                obj,
                bounds,
                width,
                height
            ):

                regions.append(
                    get_region(
                        obj,
                        width,
                        height
                    )
                )

    return merge_regions(regions)

def same_region_object(first, second):

    distance = hypot(
        first["x"] - second["x"],
        first["y"] - second["y"]
    )

    return distance <= max(
        first["radius"],
        second["radius"]
    )

def replace_boundary_objects(
    chunks,
    refined_objects,
    width,
    height
):

    objects = []

    for chunk in chunks:

        bounds = chunk["bounds"]

        for obj in chunk["objects"]:

            boundary = touches_boundary(
                obj,
                bounds,
                width,
                height
            )

            replaced = boundary and any(
                same_region_object(obj, refined)
                for refined in refined_objects
            )

            if not replaced:
                objects.append(obj)

    objects.extend(refined_objects)

    return objects
