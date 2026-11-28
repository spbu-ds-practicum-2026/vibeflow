import json
import socket
import tempfile

import cv2
import numpy as np

from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from config import TASKS_QUEUE

from messaging.broker import (
    connect,
    send_event
)

from storage.storage import (
    download_original,
    upload_result,
    download_result
)

from analyzer.image_processing import (
    load_rgb,
    adjust_image
)

from analyzer.object_detection import (
    detect_objects,
    detect_large_objects,
    detect_comet_candidates,
    merge_objects
)

from analyzer.regions import (
    find_boundary_regions,
    replace_boundary_objects
)

COLORS = {
    "Комета": (0, 255, 255),
    "Галактика": (255, 0, 0),
    "Планета": (0, 255, 0),
    "Звёздное поле": (0, 0, 255),
    "Неопределённый": (255, 255, 255)
}

def prepare_image(task, directory):

    original_path = directory / "original"

    download_original(
        task["image_key"],
        original_path
    )

    image = load_rgb(original_path)

    adjusted = adjust_image(
        image,
        *task["parameters"]
    )

    return adjusted

def save_report(data, directory, key):

    report_path = directory / "report.json"

    report_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    upload_result(key, report_path)

    return key

def read_report(key, directory):

    path = directory / "input.json"

    download_result(key, path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )

def process_chunk(task, directory, prefix):

    adjusted = prepare_image(
        task,
        directory
    )

    left, top, right, bottom = task["bounds"]

    chunk = adjusted[
        top:bottom,
        left:right
    ]

    crop_path = directory / task["crop_name"]

    Image.fromarray(chunk).save(crop_path)

    objects = detect_objects({
        "path": str(crop_path),
        "x": left,
        "y": top
    })

    for obj in objects:
        obj["crop"] = crop_path.name

    chunk_key = f"{prefix}/chunk.png"

    upload_result(
        chunk_key,
        crop_path
    )

    report = {
        "bounds": task["bounds"],
        "chunk_key": chunk_key,
        "objects": objects
    }

    return save_report(
        report,
        directory,
        f"{prefix}/regions.json"
    )

def merge_regions(task, directory, prefix):

    chunks = []

    for key in task["inputs"]:

        chunks.append(
            read_report(key, directory)
        )

    regions = find_boundary_regions(
        chunks,
        task["width"],
        task["height"]
    )

    print(
        f"Областей повторного анализа: {len(regions)}",
        flush=True
    )

    return save_report(
        regions,
        directory,
        f"{prefix}/regions.json"
    )

def classify_region(task, directory, prefix):

    adjusted = prepare_image(
        task,
        directory
    )

    left, top, right, bottom = task["bounds"]

    region = adjusted[
        top:bottom,
        left:right
    ]

    region_path = directory / task["crop_name"]

    Image.fromarray(region).save(region_path)

    objects = detect_objects({
        "path": str(region_path),
        "x": left,
        "y": top
    })

    for obj in objects:
        obj["crop"] = region_path.name

    return save_report(
        objects,
        directory,
        f"{prefix}/regions.json"
    )

def assemble_image(task, directory, prefix):

    width = task["width"]
    height = task["height"]

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    chunks = []

    for key in task["chunks"]:

        report = read_report(
            key,
            directory
        )

        chunks.append(report)

        chunk_path = directory / "chunk.png"

        download_result(
            report["chunk_key"],
            chunk_path
        )

        chunk = load_rgb(chunk_path)

        left, top, right, bottom = (
            report["bounds"]
        )

        if chunk.shape != (
            bottom - top,
            right - left,
            3
        ):
            raise ValueError(
                "Некорректный размер фрагмента"
            )

        image[
            top:bottom,
            left:right
        ] = chunk


    refined_objects = []

    for key in task["regions"]:

        refined_objects.extend(
            read_report(key, directory)
        )

    objects = replace_boundary_objects(
        chunks,
        refined_objects,
        width,
        height
    )

    assembled_path = directory / "assembled.png"

    Image.fromarray(image).save(
        assembled_path
    )

    objects.extend(
        detect_large_objects(
            assembled_path
        )
    )

    objects.extend(
        detect_comet_candidates(
            assembled_path
        )
    )

    objects = merge_objects(objects)

    objects = sorted(
        objects,
        key=lambda obj: (
            obj["y"],
            obj["x"]
        )
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    for obj in objects:

        if not (
            obj["type"] == "Неопределённый"
            and obj["radius"] < 15
        ):

            cv2.circle(
                image,
                (obj["x"], obj["y"]),
                obj["radius"],
                COLORS[obj["type"]],
                2,
                lineType=cv2.LINE_AA
            )

    final_path = directory / "final.png"

    if not cv2.imwrite(
        str(final_path),
        image
    ):
        raise RuntimeError(
            "Не удалось сохранить изображение"
        )

    upload_result(
        f"{prefix}/final.png",
        final_path
    )

    return save_report(
        objects,
        directory,
        f"{prefix}/report.json"
    )

def execute(task):

    with tempfile.TemporaryDirectory() as tmp:

        directory = Path(tmp)

        prefix = (
            f"{task['job_id']}/"
            f"{task['task_id']}"
        )

        kind = task["kind"]

        if kind == "PROCESS_CHUNK":

            return process_chunk(
                task,
                directory,
                prefix
            )

        elif kind == "MERGE_REGIONS":

            return merge_regions(
                task,
                directory,
                prefix
            )

        elif kind == "CLASSIFY_REGION":

            return classify_region(
                task,
                directory,
                prefix
            )

        elif kind == "ASSEMBLE_IMAGE":

            return assemble_image(
                task,
                directory,
                prefix
            )

        else:
            raise ValueError(
                f"Неизвестный тип задачи: {kind}"
            )

def main():

    worker_id = socket.gethostname()

    connection, channel = connect()

    channel.basic_qos(
        prefetch_count=1
    )

    print(
        f"Worker запущен: {worker_id}",
        flush=True
    )

    try:

        with ThreadPoolExecutor(
            max_workers=1
        ) as pool:

            def callback(
                ch,
                method,
                properties,
                body
            ):

                task = json.loads(body)

                event = {
                    "job_id": task["job_id"],
                    "task_id": task["task_id"],
                    "worker_id": worker_id
                }

                print(
                    f"Получена задача: "
                    f"{task['kind']} "
                    f"{task['task_id']}",
                    flush=True
                )

                send_event(ch, {
                    **event,
                    "status": "PROCESSING"
                })

                future = pool.submit(
                    execute,
                    task
                )

                while not future.done():
                    connection.sleep(0.2)

                try:

                    result_key = future.result()

                    event["status"] = "COMPLETED"
                    event["result_key"] = result_key

                except Exception as error:

                    event["status"] = "FAILED"
                    event["error"] = str(error)

                send_event(ch, event)

                ch.basic_ack(
                    delivery_tag=method.delivery_tag
                )

                print(event, flush=True)

            channel.basic_consume(
                queue=TASKS_QUEUE,
                on_message_callback=callback,
                auto_ack=False
            )

            channel.start_consuming()

    except KeyboardInterrupt:

        print("Worker остановлен")

    finally:

        if connection.is_open:
            connection.close()

if __name__ == "__main__":
    main()
