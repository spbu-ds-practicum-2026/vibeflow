import io
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager, closing
from pathlib import Path

import httpx
import pika
from fastapi import FastAPI, File, UploadFile, Header, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from PIL import Image

from common import (MASTER, DEMO, LEASE, MAX_BYTES, sha, storage_call,
                    RemoteError, log, get, results, RESULTS, QUEUE, connect)

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
 image_id TEXT PRIMARY KEY, sha256 TEXT NOT NULL, filename TEXT NOT NULL,
 status TEXT NOT NULL, raft_index INTEGER, term INTEGER, error TEXT);
CREATE TABLE IF NOT EXISTS jobs (
 job_id TEXT PRIMARY KEY, image_id TEXT REFERENCES images(image_id),
 params TEXT NOT NULL, status TEXT NOT NULL, stage TEXT NOT NULL,
 created REAL NOT NULL, error TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS tasks (
 task_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(job_id),
 stage TEXT NOT NULL, seq INTEGER NOT NULL, payload TEXT NOT NULL,
 status TEXT NOT NULL, fencing_token INTEGER NOT NULL DEFAULT 0,
 worker TEXT, lease_until REAL, result TEXT, error TEXT,
 UNIQUE(job_id, stage, seq));
CREATE TABLE IF NOT EXISTS attempts (
 task_id TEXT REFERENCES tasks(task_id), fencing_token INTEGER,
 worker TEXT NOT NULL, started REAL NOT NULL, ended REAL,
 status TEXT NOT NULL, PRIMARY KEY(task_id, fencing_token));
CREATE TABLE IF NOT EXISTS outbox (
 id TEXT PRIMARY KEY, task_id TEXT REFERENCES tasks(task_id),
 created REAL NOT NULL, sent INTEGER NOT NULL DEFAULT 0, sent_at REAL);
CREATE INDEX IF NOT EXISTS tasks_job ON tasks(job_id,stage,status);
CREATE INDEX IF NOT EXISTS outbox_unsent ON outbox(sent,created);
"""

def dumps(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)

def loads(x):
    return json.loads(x) if x else None

class DB:
    def __init__(self, path=None):
        self.path = path or os.getenv("DB_PATH", "/data/interstellar.db")

    def connect(self):
        c = sqlite3.connect(self.path, timeout=15)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=15000")
        return c

    def init(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        c = self.connect()
        try:
            c.execute("BEGIN IMMEDIATE")
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    def query(self, sql, args=()):
        with closing(self.connect()) as c:
            return [dict(row) for row in c.execute(sql,args)]

    def image_begin(self, image_id, digest, name):
        with self.tx() as c:
            row = c.execute("SELECT * FROM images WHERE image_id=?", (image_id,)).fetchone()
            if row:
                if row["sha256"] != digest:
                    raise ValueError("image_id уже связан с другим файлом")
                return dict(row)
            c.execute("INSERT INTO images VALUES(?,?,?,'PENDING',NULL,NULL,NULL)", (image_id,digest,name))
            return None

    def image_ready(self, image_id, meta):
        with self.tx() as c:
            c.execute("UPDATE images SET status='READY',raft_index=?,term=?,error=NULL WHERE image_id=?",
                      (meta["index"],meta["term"],image_id))
        log("IMAGE_READY", image_id=image_id, raft_index=meta["index"], term=meta["term"])

    def image_error(self, image_id, error):
        with self.tx() as c:
            c.execute("UPDATE images SET status='PENDING',error=? WHERE image_id=? AND status!='READY'",
                      (str(error),image_id))

    def publish_later(self, c, task):
        c.execute("INSERT INTO outbox(id,task_id,created) VALUES(?,?,?)", (uuid.uuid4().hex,task,time.time()))

    def create_tasks(self, c, job, stage, payloads):
        c.execute("UPDATE jobs SET stage=? WHERE job_id=?", (stage,job))
        for seq,payload in enumerate(payloads):
            task = f"{job}:{stage}:{seq}"
            inserted = c.execute("""INSERT OR IGNORE INTO tasks(task_id,job_id,stage,seq,payload,status)
                                    VALUES(?,?,?,?,?,'PENDING')""",
                                 (task,job,stage,seq,dumps(payload))).rowcount
            if inserted:
                self.publish_later(c, task)

    def new_job(self, image_id, params):
        job = uuid.uuid4().hex
        with self.tx() as c:
            image = c.execute("SELECT * FROM images WHERE image_id=?", (image_id,)).fetchone()
            if not image or image["status"] != "READY":
                raise ValueError("Изображение не READY")
            c.execute("INSERT INTO jobs VALUES(?,?,?,'RUNNING','PREPARE_IMAGE',?,NULL,NULL)",
                      (job,image_id,dumps(params),time.time()))
            self.create_tasks(c, job, "PREPARE_IMAGE", [{"image_id": image_id, "params": params}])
        return job

    def get_job(self, job):
        rows = self.query("SELECT * FROM jobs WHERE job_id=?", (job,))
        if not rows:
            return None
        row = rows[0]
        row["params"] = loads(row["params"])
        row["result"] = loads(row["result"])
        tasks = self.query("SELECT stage,status,COUNT(*) n FROM tasks WHERE job_id=? GROUP BY stage,status", (job,))
        row["tasks"] = tasks
        weights = {"PREPARE_IMAGE":(0,10), "PROCESS_CHUNK":(10,65), "MERGE_REGIONS":(75,5),
                   "CLASSIFY_REGION":(80,10), "ASSEMBLE_IMAGE":(90,10)}
        start, span = weights[row["stage"]]
        current = [t for t in tasks if t["stage"] == row["stage"]]
        row["progress"] = 100 if row["status"] == "COMPLETED" else int(start + span *
            sum(t["n"] for t in current if t["status"] == "COMPLETED")/max(1,sum(t["n"] for t in current)))
        return row

    def expire(self, c, row):
        c.execute("UPDATE attempts SET status='EXPIRED',ended=? WHERE task_id=? AND fencing_token=? AND status='RUNNING'",
                  (time.time(),row["task_id"],row["fencing_token"]))
        c.execute("UPDATE tasks SET status='PENDING',worker=NULL,lease_until=NULL WHERE task_id=?", (row["task_id"],))
        self.publish_later(c,row["task_id"])
        log("LEASE_EXPIRED", task_id=row["task_id"], fencing_token=row["fencing_token"])

    def expire_leases(self):
        with self.tx() as c:
            for row in c.execute("""SELECT t.* FROM tasks t JOIN jobs j USING(job_id)
                 WHERE t.status='RUNNING' AND t.lease_until<=? AND j.status='RUNNING'""",
                                 (time.time(),)).fetchall():
                self.expire(c,row)

    def acquire(self, task, worker):
        with self.tx() as c:
            row = c.execute("""SELECT t.*,j.status AS job_status FROM tasks t JOIN jobs j USING(job_id)
                               WHERE task_id=?""", (task,)).fetchone()
            if not row or row["job_status"] != "RUNNING" or row["status"] in ("COMPLETED","FAILED","CANCELLED"):
                return {"state":"obsolete"}
            now = time.time()
            if row["status"] == "RUNNING":
                if row["lease_until"] > now:
                    return {"state":"busy"}
                self.expire(c,row)
            token = row["fencing_token"]+1
            c.execute("UPDATE tasks SET status='RUNNING',worker=?,fencing_token=?,lease_until=? WHERE task_id=?",
                      (worker,token,now+LEASE,task))
            c.execute("INSERT INTO attempts VALUES(?,?,?,?,NULL,'RUNNING')",(task,token,worker,now))
            log("LEASE_ACQUIRED", task_id=task, worker=worker, fencing_token=token)
            return {"state":"acquired","token":token,"stage":row["stage"],
                    "job_id":row["job_id"],"payload":loads(row["payload"])}

    def valid(self,c,task,token,worker):
        return c.execute("""SELECT t.* FROM tasks t JOIN jobs j USING(job_id)
                            WHERE task_id=? AND fencing_token=? AND worker=?
                            AND t.status='RUNNING' AND j.status='RUNNING' AND lease_until>?""",
                         (task,token,worker,time.time())).fetchone()

    def renew(self,task,token,worker):
        with self.tx() as c:
            if not self.valid(c,task,token,worker):
                return False
            c.execute("UPDATE tasks SET lease_until=? WHERE task_id=?",(time.time()+LEASE,task))
            return True

    def mark_rejected(self,c,task,token):
        c.execute("""UPDATE attempts SET status='REJECTED',ended=? WHERE task_id=? AND fencing_token=?
                     AND status IN ('RUNNING','EXPIRED')""",(time.time(),task,token))

    def check(self,task,token,worker):
        with self.tx() as c:
            ok = bool(self.valid(c,task,token,worker))
            if not ok:
                self.mark_rejected(c,task,token)
            log("CHECK_LEASE", task_id=task, fencing_token=token, worker=worker, allowed=ok)
            return ok

    def complete(self,task,token,worker,result=None,error=None):
        with self.tx() as c:
            row = self.valid(c,task,token,worker)
            if not row:
                existing = c.execute("SELECT status FROM attempts WHERE task_id=? AND fencing_token=? AND worker=?",
                                     (task,token,worker)).fetchone()
                if existing and existing["status"] == "ACCEPTED":
                    return True
                self.mark_rejected(c,task,token)
                log("RESULT_REJECTED", task_id=task, fencing_token=token, worker=worker)
                return False
            c.execute("UPDATE attempts SET status=?,ended=? WHERE task_id=? AND fencing_token=?",
                      ("FAILED" if error else "ACCEPTED",time.time(),task,token))
            if error:
                c.execute("UPDATE tasks SET status='FAILED',error=? WHERE task_id=?",(error,task))
                c.execute("UPDATE jobs SET status='FAILED',error=? WHERE job_id=?",(error,row["job_id"]))
                c.execute("UPDATE tasks SET status='CANCELLED' WHERE job_id=? AND status IN ('PENDING','RUNNING')",
                          (row["job_id"],))
                log("TASK_FAILED", task_id=task,error=error)
            else:
                c.execute("UPDATE tasks SET status='COMPLETED',result=?,lease_until=NULL WHERE task_id=?",
                          (dumps(result),task))
                log("RESULT_ACCEPTED", task_id=task, fencing_token=token, worker=worker)
                self.advance(c,row["job_id"],row["stage"])
            return True

    def advance(self,c,job,stage):
        tasks = c.execute("SELECT * FROM tasks WHERE job_id=? AND stage=? ORDER BY seq",(job,stage)).fetchall()
        if not tasks or any(t["status"]!="COMPLETED" for t in tasks):
            return
        results = [loads(t["result"]) for t in tasks]
        def output(previous):
            return loads(c.execute("SELECT result FROM tasks WHERE job_id=? AND stage=? ORDER BY seq LIMIT 1",
                                   (job,previous)).fetchone()[0])
        if stage == "PREPARE_IMAGE":
            prep = results[0]
            self.create_tasks(c,job,"PROCESS_CHUNK",[{"prep":prep,"chunk":r} for r in prep["chunks"]])
        elif stage == "PROCESS_CHUNK":
            self.create_tasks(c,job,"MERGE_REGIONS",[{"prep":output("PREPARE_IMAGE"),"parts":results}])
        elif stage == "MERGE_REGIONS":
            merge = results[0]
            if merge["regions"]:
                self.create_tasks(c,job,"CLASSIFY_REGION",[{"prep":output("PREPARE_IMAGE"),"region":r}
                                                           for r in merge["regions"]])
            else:
                self.create_tasks(c,job,"ASSEMBLE_IMAGE",[{"prep":output("PREPARE_IMAGE"),"merge":merge,"classified":[]}])
        elif stage == "CLASSIFY_REGION":
            self.create_tasks(c,job,"ASSEMBLE_IMAGE",[{"prep":output("PREPARE_IMAGE"),
                                                       "merge":output("MERGE_REGIONS"),"classified":results}])
        elif stage == "ASSEMBLE_IMAGE":
            c.execute("UPDATE jobs SET status='COMPLETED',result=? WHERE job_id=?",(dumps(results[0]),job))
            log("JOB_COMPLETED",job_id=job)

def publish_loop(db, stop):
    while not stop.is_set():
        connection = None
        try:
            connection, channel = connect()
            channel.confirm_delivery()
            while not stop.wait(0.15):
                connection.process_data_events(time_limit=0)
                for row in db.query("SELECT * FROM outbox WHERE sent=0 ORDER BY created LIMIT 50"):
                    task = row["task_id"]
                    channel.basic_publish("",QUEUE,json.dumps({"task_id":task}).encode(),
                        pika.BasicProperties(delivery_mode=2,message_id=task,content_type="application/json"),
                        mandatory=True)
                    with db.tx() as c:
                        c.execute("UPDATE outbox SET sent=1,sent_at=? WHERE id=?",(time.time(),row["id"]))
                    log("OUTBOX_SENT",task_id=task,outbox_id=row["id"])
        except Exception as e:
            log("BROKER_RETRY",component="outbox",error=str(e))
            stop.wait(1)
        finally:
            if connection and connection.is_open:
                try:
                    connection.close()
                except Exception:
                    pass

db = DB()
stop = threading.Event()

def sweeper():
    while not stop.wait(0.25):
        try:
            db.expire_leases()
        except Exception as e:
            log("SWEEPER_ERROR",error=str(e))

@asynccontextmanager
async def lifespan(app):
    db.init()
    stop.clear()
    for fn,args in [(sweeper,()),(publish_loop,(db,stop))]:
        threading.Thread(target=fn,args=args,daemon=True).start()
    yield
    stop.set()

app = FastAPI(title="Interstellar Master",lifespan=lifespan)

class Params(BaseModel):
    brightness: int = Field(50,ge=0,le=100)
    contrast: int = Field(50,ge=0,le=100)
    noise: int = Field(0,ge=0,le=100)
    sharpness: int = Field(0,ge=0,le=100)
    highlights: int = Field(50,ge=0,le=100)
    shadows: int = Field(50,ge=0,le=100)
    gamma: int = Field(50,ge=0,le=100)
    rows: int = Field(4,ge=1,le=8)
    cols: int = Field(4,ge=1,le=8)
    scale: int = Field(100,ge=25,le=200)

class JobRequest(BaseModel):
    image_id: str
    params: Params

class Attempt(BaseModel):
    task_id: str
    token: int
    worker: str

class Completion(Attempt):
    result: dict | None = None
    error: str | None = None

def validate(data):
    try:
        if not data or len(data)>MAX_BYTES:
            raise ValueError("Размер файла превышает 25 МБ или файл пуст")
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ("PNG","JPEG") or img.width*img.height>16_000_000:
                raise ValueError("Нужен PNG/JPEG не более 16 млн пикселей")
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
    except Exception as e:
        raise HTTPException(422,f"Повреждённое или неподдерживаемое изображение: {e}")

@app.get("/health")
def health():
    return {"ok":True}

@app.post("/images")
def upload(file: UploadFile=File(...), x_test_image_id: str|None=Header(None)):
    data = file.file.read(MAX_BYTES+1)
    validate(data)
    digest=sha(data)
    image_id=x_test_image_id if DEMO and x_test_image_id else digest
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}",image_id):
        raise HTTPException(400,"Некорректный image_id")
    try:
        db.image_begin(image_id,digest,file.filename or "image")
    except ValueError as e:
        raise HTTPException(409,str(e))
    try:
        meta=storage_call("/images/"+image_id,raw=data,timeout=22)
        db.image_ready(image_id,meta)
        return {"image_id":image_id,"status":"READY","sha256":digest,"raft_index":meta["index"]}
    except RemoteError as e:
        db.image_error(image_id,str(e))
        raise HTTPException(e.status,str(e))

@app.get("/images/{image_id}")
def image_status(image_id:str):
    rows=db.query("SELECT * FROM images WHERE image_id=?",(image_id,))
    if not rows:
        raise HTTPException(404,"Изображение не найдено")
    return rows[0]

@app.post("/jobs")
def job_create(body: JobRequest):
    try:
        job=db.new_job(body.image_id,body.params.model_dump())
        return {"job_id":job,"status":"RUNNING"}
    except ValueError as e:
        raise HTTPException(409,str(e))

@app.get("/jobs/{job_id}")
def job_status(job_id:str):
    row=db.get_job(job_id)
    if row is None:
        raise HTTPException(404,"Job не найден")
    return row

@app.get("/jobs/{job_id}/{kind}")
def artifact(job_id:str,kind:str):
    job=db.get_job(job_id)
    if not job or job["status"]!="COMPLETED":
        raise HTTPException(409,"Job не завершён")
    if kind not in ("image","report"):
        raise HTTPException(404)
    try:
        data=get(results(),RESULTS,job["result"][kind])
        return Response(data,media_type="image/png" if kind=="image" else "application/json")
    except Exception as e:
        raise HTTPException(503,f"Results недоступно: {e}")

@app.post("/internal/acquire")
def acquire(body:dict):
    return db.acquire(body["task_id"],body["worker"])

@app.post("/internal/renew")
def renew(a:Attempt):
    return {"ok":db.renew(a.task_id,a.token,a.worker)}

@app.post("/internal/check")
def check(a:Attempt):
    return {"ok":db.check(a.task_id,a.token,a.worker)}

@app.post("/internal/complete")
def complete(a:Completion):
    return {"ok":db.complete(a.task_id,a.token,a.worker,a.result,a.error)}

gateway = FastAPI(title="Interstellar API Gateway")

@gateway.api_route("/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, req: Request):
    if path == "health":
        return {"ok": True}
    if path.split("/")[0] not in ("images", "jobs", "preview"):
        raise HTTPException(404)
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.request(req.method, f"{MASTER}/{path}",
                params=req.query_params, content=await req.body(),
                headers={k: v for k, v in req.headers.items() if k.lower() in ("content-type", "x-test-image-id")})
        return Response(response.content, response.status_code, media_type=response.headers.get("content-type"))
    except httpx.RequestError as e:
        raise HTTPException(503, f"Master недоступен: {e}")
