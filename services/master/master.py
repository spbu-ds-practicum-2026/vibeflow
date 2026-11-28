import json
import time
import tempfile

from pathlib import Path
from uuid import uuid4
from PIL import Image

from config import (TASK_TIMEOUT, MASTER_QUEUE)

from master.database import (
    init_database, add_image, get_image,
    add_job, add_task, update_job,
    update_task, get_tasks
)

from messaging.broker import (
    connect, send_task
)

from storage.storage import (
    init_storage, upload_original, download_result
)

def initialize():
    init_database()
    init_storage()

def save_image(image_path):
    image_path = Path(image_path)

    with Image.open(image_path) as image:

        if image.format not in ("PNG", "JPEG", "JPG"):
            raise ValueError(
                "Поддерживаются только PNG, JPG и JPEG"
            )

        width, height = image.size

        if image.format == "PNG":
            extension = ".png"
        else:
            extension = image_path.suffix.lower()

            if extension not in (".jpg", ".jpeg"):
                extension = ".jpg"

        image.load()

    image_id = uuid4().hex

    object_key = (
        f"{image_id}/original{extension}"
    )

    upload_original(object_key, image_path)

    add_image(
        image_id,
        image_path.name,
        object_key,
        width,
        height
    )

    return image_id

def create_task(
    channel,
    job_id,
    image_key,
    kind,
    parameters,
    bounds=None,
    **extra
):
    task_id = uuid4().hex

    task = {
        "task_id": task_id,
        "job_id": job_id,
        "image_key": image_key,
        "kind": kind,
        "parameters": parameters,
        "bounds": bounds,
        **extra
    }

    add_task(
        task_id,
        job_id,
        kind,
        json.dumps(bounds)
        if bounds is not None else None
    )

    update_task(task_id, "QUEUED")

    try:
        send_task(channel, task)

    except Exception as error:
        update_task(
            task_id,
            "FAILED",
            error=str(error)
        )
        raise

    return task_id

def create_chunk_tasks(
    channel,
    job_id,
    image,
    rows,
    cols,
    parameters
):
    width = image["width"]
    height = image["height"]

    task_ids = []

    for row in range(rows):
        for col in range(cols):
            left = max(0, col * width // cols)
            top = max(0, row * height // rows)
            right = min(width, (col + 1) * width // cols)
            bottom = min(height, (row + 1) * height // rows)

            task_id = create_task(
                channel,
                job_id,
                image["object_key"],
                "PROCESS_CHUNK",
                parameters,
                bounds=[
                    left,
                    top,
                    right,
                    bottom
                ],
                crop_name=f"crop_{row}_{col}.png"
            )

            task_ids.append(task_id)

    return task_ids

def wait_tasks(
    connection, channel, job_id,
    task_ids, progress, start=0, span=100):
    pending = set(task_ids)

    deadline = (
        time.monotonic() + TASK_TIMEOUT
    )

    while pending:

        if time.monotonic() > deadline:
            raise TimeoutError(
                "Превышено время ожидания задач"
            )

        method, properties, body = (
            channel.basic_get(
                queue=MASTER_QUEUE,
                auto_ack=False
            )
        )

        if method is None:
            connection.sleep(0.2)
            continue

        event = json.loads(body)

        task_id = event["task_id"]

        if (
            event["job_id"] != job_id
            or task_id not in pending
        ):
            channel.basic_ack(
                delivery_tag=method.delivery_tag
            )
            continue

        status = event["status"]

        update_task(
            task_id,
            status,
            worker_id=event["worker_id"],
            result_key=event.get("result_key"),
            error=event.get("error")
        )

        channel.basic_ack(
            delivery_tag=method.delivery_tag
        )

        if status == "FAILED":
            raise RuntimeError(
                event.get(
                    "error",
                    "Ошибка выполнения задачи"
                )
            )

        if status == "COMPLETED":
            pending.remove(task_id)

            completed = (
                len(task_ids) - len(pending)
            )

            progress(
                start + int(
                    span * completed / len(task_ids)
                )
            )

    tasks = {
        task["task_id"]: task
        for task in get_tasks(job_id)
    }

    return [
        tasks[task_id]["result_key"]
        for task_id in task_ids
    ]

def read_result(key):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "result.json"
        download_result(key, path)
        return json.loads(path.read_text(encoding="utf-8"))

def analyze(
    image_id, rows, cols,
    parameters, paths, progress):
    image = get_image(image_id)

    if image is None:
        raise ValueError(
            "Изображение не найдено"
        )

    if not (1 <= rows <= 10 and 1 <= cols <= 10):
        raise ValueError(
            "Недопустимый размер сетки"
        )

    width = image["width"]
    height = image["height"]

    if rows > height or cols > width:
        raise ValueError(
            "Сетка больше размеров изображения"
        )

    job_id = uuid4().hex

    add_job(
        job_id,
        image_id,
        json.dumps({
            "rows": rows,
            "cols": cols,
            "processing": parameters
        })
    )

    connection = None

    try:

        connection, channel = connect()


        task_ids = create_chunk_tasks(
            channel,
            job_id,
            image,
            rows,
            cols,
            parameters
        )

        update_job(job_id, "QUEUED")
        update_job(job_id, "PROCESSING")

        chunk_keys = wait_tasks(
            connection,
            channel,
            job_id,
            task_ids,
            progress,
            start=0,
            span=60
        )

        update_job(job_id, "MERGING")

        merge_task = create_task(
            channel,
            job_id,
            image["object_key"],
            "MERGE_REGIONS",
            parameters,
            inputs=chunk_keys,
            width=width,
            height=height
        )

        merge_keys = wait_tasks(
            connection,
            channel,
            job_id,
            [merge_task],
            progress,
            start=60,
            span=10
        )

        regions = read_result(merge_keys[0])


        classify_tasks = []

        for index, bounds in enumerate(regions):

            task_id = create_task(
                channel,
                job_id,
                image["object_key"],
                "CLASSIFY_REGION",
                parameters,
                bounds=bounds,
                crop_name=f"region_{index}.png"
            )

            classify_tasks.append(task_id)

        classify_keys = []

        if classify_tasks:

            classify_keys = wait_tasks(
                connection,
                channel,
                job_id,
                classify_tasks,
                progress,
                start=70,
                span=20
            )

        else:
            progress(90)

        assemble_task = create_task(
            channel,
            job_id,
            image["object_key"],
            "ASSEMBLE_IMAGE",
            parameters,
            chunks=chunk_keys,
            regions=classify_keys,
            width=width,
            height=height
        )

        final_keys = wait_tasks(
            connection,
            channel,
            job_id,
            [assemble_task],
            progress,
            start=90,
            span=9
        )

        report_key = final_keys[0]

        result_key = (
            report_key.rsplit("/", 1)[0]
            + "/final.png"
        )

        update_job(
            job_id,
            "COMPLETED",
            result_key=result_key,
            report_key=report_key
        )

    except Exception as error:

        update_job(
            job_id,
            "FAILED",
            error=str(error)
        )

        raise

    finally:

        if (
            connection is not None
            and connection.is_open
        ):
            connection.close()
            
    report_path = Path(
        paths["processed"]
    ).with_suffix(".json")

    download_result(
        result_key,
        paths["processed"]
    )

    download_result(
        report_key,
        report_path
    )

    objects = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    progress(100)

    return objects
