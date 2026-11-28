import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "interstellar.db"

def connect():
    DATA_DIR.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")

    return db

def init_database():
    db = connect()
    try:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS images (
                image_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                object_key TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                parameters TEXT NOT NULL,
                status TEXT NOT NULL,
                result_key TEXT,
                report_key TEXT,
                error TEXT,

                FOREIGN KEY (image_id)
                    REFERENCES images(image_id)
            );

            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                bounds TEXT,
                status TEXT NOT NULL,
                worker_id TEXT,
                result_key TEXT,
                error TEXT,

                FOREIGN KEY (job_id)
                    REFERENCES jobs(job_id)
            );
        """)

        db.commit()

    finally:
        db.close()

def add_image(image_id, filename, object_key,
              width, height):
    db = connect()

    try:
        db.execute("""
            INSERT INTO images (
                image_id,
                filename,
                object_key,
                width,
                height
            )
            VALUES (?, ?, ?, ?, ?)
                """, (
            image_id, filename, object_key,
            width, height))

        db.commit()

    finally:
        db.close()

def get_image(image_id):
    db = connect()

    try:
        return db.execute("""
            SELECT *
            FROM images
            WHERE image_id = ?
        """, (image_id,)).fetchone()

    finally:
        db.close()

def add_job(job_id, image_id, parameters):
    db = connect()

    try:
        db.execute("""
            INSERT INTO jobs (
                job_id,
                image_id,
                parameters,
                status
            )
            VALUES (?, ?, ?, ?)
        """, (
            job_id, image_id, parameters, "CREATED"))

        db.commit()

    finally:
        db.close()

def add_task(task_id, job_id, kind, bounds=None):
    db = connect()

    try:
        db.execute("""
            INSERT INTO tasks (
                task_id,
                job_id,
                kind,
                bounds,
                status
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            task_id, job_id, kind,
            bounds, "CREATED"))

        db.commit()

    finally:
        db.close()

def update_job(
    job_id,
    status,
    result_key=None,
    report_key=None,
    error=None
):
    db = connect()

    try:
        db.execute("""
            UPDATE jobs
            SET status = ?,
                result_key = ?,
                report_key = ?,
                error = ?
            WHERE job_id = ?
        """, (
            status, result_key, report_key,
            error, job_id))

        db.commit()

    finally:
        db.close()

def update_task(
    task_id,
    status,
    worker_id=None,
    result_key=None,
    error=None
):
    db = connect()

    try:
        db.execute("""
            UPDATE tasks
            SET status = ?,
                worker_id = COALESCE(?, worker_id),
                result_key = COALESCE(?, result_key),
                error = ?
            WHERE task_id = ?
              AND status NOT IN ('COMPLETED', 'FAILED')
        """, (
            status, worker_id, result_key,
            error, task_id))

        db.commit()

    finally:
        db.close()

def get_job(job_id):
    db = connect()

    try:
        return db.execute("""
            SELECT *
            FROM jobs
            WHERE job_id = ?
        """, (job_id,)).fetchone()

    finally:
        db.close()

def get_tasks(job_id):
    db = connect()

    try:
        return db.execute("""
            SELECT *
            FROM tasks
            WHERE job_id = ?
            ORDER BY rowid
        """, (job_id,)).fetchall()

    finally:
        db.close()


