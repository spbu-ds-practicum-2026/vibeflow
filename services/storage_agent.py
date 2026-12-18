import json
import os
import random
import re
import threading
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response
from common import (AGENTS, DEMO, MAX_BYTES, parallel, request, RemoteError,
                    sha, log, client, get, put, missing, BUCKET)

class Raft:
    def __init__(self, node_id, path, rpc, demo=DEMO):
        self.id = node_id
        self.peers = [i for i in (1, 2, 3) if i != node_id]
        self.path = Path(path)
        self.rpc = rpc
        self.demo = demo
        self.lock = threading.RLock()
        self.peer_locks = {i: threading.Lock() for i in self.peers}
        self.role = "follower"
        self.leader = None
        self.term = 0
        self.vote = None
        self.entries = [{"term": 0, "kind": "sentinel"}]
        self.commit = 0
        if self.path.exists():
            s = json.loads(self.path.read_text())
            self.term, self.vote, self.entries, self.commit = (s["term"], s["vote"], s["entries"], s["commit_index"])
        self.next_index = {}
        self.match = {}
        self.stopped = threading.Event()
        self.heartbeat_due = 0
        self.reset_timer()

    def persist(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w") as f:
            json.dump({"term": self.term, "vote": self.vote, "entries": self.entries, "commit_index": self.commit}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def reset_timer(self):
        t = {1: 2, 2: 15, 3: 4}[self.id] if self.demo else random.uniform(1.5, 3.0)
        self.deadline = time.monotonic() + t

    def follower(self, term, leader=None, reset=True):
        changed = term > self.term
        if changed:
            self.term = term
            self.vote = None
            self.persist()
        self.role = "follower"
        self.leader = leader
        if reset:
            self.reset_timer()

    def status(self):
        with self.lock:
            return {"id": self.id, "term": self.term, "role": self.role,
                    "leader": self.leader, "voted_for": self.vote,
                    "commit_index": self.commit,
                    "log": [dict(index=i, **e) for i, e in enumerate(self.entries) if i]}

    def metadata(self):
        with self.lock:
            return {e["image_id"]: dict(e, index=i)
                    for i, e in enumerate(self.entries[:self.commit+1])
                    if e["kind"] == "image"}

    def vote_request(self, data):
        with self.lock:
            if data["term"] > self.term:
                self.follower(data["term"], reset=False)
            current = self.entries[-1]["term"], len(self.entries)-1
            candidate = data["last_term"], data["last_index"]
            grant = data["term"] == self.term and self.vote in (None, data["candidate"]) and candidate >= current
            if grant:
                self.vote = data["candidate"]
                self.persist()
                self.reset_timer()
            log("VOTE", agent=self.id, term=self.term, candidate=data["candidate"],
                granted=grant, reason="stale_log" if candidate < current else
                ("granted" if grant else "term_or_vote"))
            return {"term": self.term, "granted": grant}

    def advance_commit(self, index):
        if index > self.commit:
            self.commit = index
            self.persist()
            log("RAFT_COMMIT", agent=self.id, term=self.term, commit_index=self.commit, entry=self.entries[self.commit])

    def append_entries(self, data):
        with self.lock:
            if data["term"] < self.term:
                return {"term": self.term, "ok": False}
            self.follower(data["term"], data["leader"])
            prev = data["prev_index"]
            if prev >= len(self.entries) or self.entries[prev]["term"] != data["prev_term"]:
                return {"term": self.term, "ok": False, "next": min(prev, len(self.entries))}
            changed = False
            for index, entry in enumerate(data["entries"], prev+1):
                if index < len(self.entries) and self.entries[index] != entry:
                    if index <= self.commit:
                        raise RuntimeError("Attempt to overwrite committed entry")
                    self.entries = self.entries[:index]
                    changed = True
                if index == len(self.entries):
                    self.entries.append(entry)
                    changed = True
            if changed:
                self.persist()
            match = prev + len(data["entries"])
            self.advance_commit(min(data["commit_index"], match))
            return {"term": self.term, "ok": True, "match": match}

    def elect(self):
        with self.lock:
            if self.role == "leader" or time.monotonic() < self.deadline:
                return
            self.role = "candidate"
            self.leader = None
            self.term += 1
            self.vote = self.id
            self.reset_timer()
            self.persist()
            term = self.term
            msg = {"term": term, "candidate": self.id, "last_index": len(self.entries)-1,
                   "last_term": self.entries[-1]["term"]}
        log("ELECTION", agent=self.id, term=term, **{"last_index": msg["last_index"]})
        responses = parallel(self.peers, lambda peer: self.rpc(peer, "/raft/vote", msg))
        with self.lock:
            for r in responses.values():
                if r["term"] > self.term:
                    self.follower(r["term"])
            if self.role != "candidate" or self.term != term:
                return
            if 1 + sum(r["granted"] for r in responses.values()) < 2:
                return
            self.role = "leader"
            self.leader = self.id
            self.next_index = {p: len(self.entries) for p in self.peers}
            self.match = {p: 0 for p in self.peers}
            self.entries.append({"term": term, "kind": "noop"})
            self.persist()
            self.heartbeat_due = 0
            log("LEADER", agent=self.id, term=term, votes=1+sum(r["granted"] for r in responses.values()))

    def replicate(self, peer, term):
        with self.peer_locks[peer]:
            while True:
                with self.lock:
                    if self.role != "leader" or self.term != term:
                        return False
                    start = self.next_index[peer]
                    msg = {"term": term, "leader": self.id, "prev_index": start-1,
                           "prev_term": self.entries[start-1]["term"],
                           "entries": self.entries[start:], "commit_index": self.commit}
                try:
                    r = self.rpc(peer, "/raft/append", msg)
                except Exception:
                    return False
                with self.lock:
                    if r["term"] > self.term:
                        self.follower(r["term"])
                    if self.role != "leader" or self.term != term:
                        return False
                    if r["ok"]:
                        self.match[peer] = r["match"]
                        self.next_index[peer] = r["match"] + 1
                        for i in range(len(self.entries)-1, self.commit, -1):
                            if self.entries[i]["term"] == term and 1 + sum(n >= i for n in self.match.values()) >= 2:
                                self.advance_commit(i)
                                break
                        return True
                    if start == 1:
                        return False
                    self.next_index[peer] = max(1, min(start-1, r.get("next", start-1)))

    def round(self, term):
        responses = parallel(self.peers, lambda p: self.replicate(p, term))
        with self.lock:
            return (self.role == "leader" and self.term == term and 1 + sum(bool(x) for x in responses.values()) >= 2)

    def barrier(self):
        with self.lock:
            if self.role != "leader":
                return None
            term = self.term
        if self.round(term):
            with self.lock:
                if (self.role == "leader" and self.term == term and self.entries[self.commit]["term"] == term):
                    return term
        return None

    def propose(self, term, payload):
        with self.lock:
            if self.role != "leader" or self.term != term:
                return None
            index = len(self.entries)
            self.entries.append(dict(payload, term=term))
            self.persist()
        self.round(term)
        with self.lock:
            if self.role == "leader" and self.term == term and self.commit >= index:
                return index
        return None

    def tick(self):
        with self.lock:
            leader = self.role == "leader"
            term = self.term
            now = time.monotonic()
            due = now >= self.heartbeat_due
            if leader and due:
                self.heartbeat_due = now + 0.3
        if leader and due:
            self.round(term)
        elif not leader:
            self.elect()

    def run(self):
        while not self.stopped.wait(0.05):
            try:
                self.tick()
            except Exception as e:
                log("RAFT_ERROR", agent=self.id, error=str(e))

ID = int(os.environ.get("AGENT_ID", "1"))
S3 = client(f"originals-{ID}:9000")
RAFT = Raft(ID, os.getenv("RAFT_PATH", "/data/raft.json"),
            lambda peer, path, data: request(AGENTS[peer]+path, data, timeout=0.65))
WRITE_LOCK = threading.Lock()
REPAIR_OFF = Path("/tmp/demo-repair-off")

def validate_id(image_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", image_id):
        raise HTTPException(400, "Invalid image id")

def local_get(key):
    try:
        return get(S3, BUCKET, key)
    except Exception as e:
        if missing(e):
            return None
        raise

def fetch_copy(peer, key):
    if peer == ID:
        return local_get(key)
    try:
        return request(AGENTS[peer]+"/copies/"+key, timeout=4)
    except RemoteError as e:
        if e.status == 404:
            return None
        raise

def write_copy(peer, key, data):
    if peer == ID:
        put(S3, BUCKET, key, data)
        if sha(get(S3, BUCKET, key)) != sha(data):
            raise IOError("hash mismatch")
    else:
        request(AGENTS[peer]+"/copies/"+key, raw=data, method="PUT", timeout=7)
    return True

def read_copies(meta):
    copies = parallel(list(AGENTS), lambda i: fetch_copy(i, meta["key"]))
    valid = {i: data for i, data in copies.items() if data is not None and sha(data) == meta["sha256"]}
    log("READ_QUORUM", agent=ID, image_id=meta["image_id"], replies=sorted(copies),
        valid=sorted(valid), missing=[i for i in copies if i not in valid])
    if len(copies) < 2 or not valid:
        raise HTTPException(503, "Нет кворума чтения или целой копии")
    source = ID if ID in valid else min(valid)
    return source, valid[source], copies, valid

def repair_loop():
    while not RAFT.stopped.wait(2):
        if DEMO and REPAIR_OFF.exists():
            continue
        for meta in RAFT.metadata().values():
            if DEMO and REPAIR_OFF.exists():
                break
            try:
                data = local_get(meta["key"])
                if data is not None and sha(data) == meta["sha256"]:
                    continue
                source, data, _, _ = read_copies(meta)
                if DEMO and REPAIR_OFF.exists():
                    break
                write_copy(ID, meta["key"], data)
                log("BACKGROUND_REPAIR", agent=ID, source=source, image_id=meta["image_id"], sha256=sha(data))
            except Exception:
                continue

@asynccontextmanager
async def lifespan(app):
    threads = [threading.Thread(target=RAFT.run, daemon=True), threading.Thread(target=repair_loop, daemon=True)]
    for thread in threads:
        thread.start()
    yield
    RAFT.stopped.set()

app = FastAPI(title=f"Storage Agent {ID}", lifespan=lifespan)

@app.get("/status")
def status():
    return RAFT.status()

@app.post("/raft/vote")
def vote(data: dict):
    return RAFT.vote_request(data)

@app.post("/raft/append")
def append(data: dict):
    return RAFT.append_entries(data)

@app.get("/copies/{key:path}")
def copy_get(key: str):
    try:
        data = local_get(key)
    except Exception as e:
        raise HTTPException(503, str(e))
    if data is None:
        raise HTTPException(404, "Copy missing")
    return Response(data, media_type="application/octet-stream")

@app.put("/copies/{key:path}")
async def copy_put(key: str, req: Request):
    data = await req.body()
    if len(data) > MAX_BYTES or key.split("/")[-1] != sha(data):
        raise HTTPException(400, "Invalid object hash")
    from starlette.concurrency import run_in_threadpool
    try:
        await run_in_threadpool(write_copy, ID, key, data)
    except Exception as e:
        raise HTTPException(503, str(e))
    return {"ok": True, "sha256": sha(data)}

def write_image(image_id, data):
    digest = sha(data)
    validate_id(image_id)
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(400, "Invalid image size")
    with WRITE_LOCK:
        term = RAFT.barrier()
        if term is None:
            raise HTTPException(503, "Нет кворума Raft")
        old = RAFT.metadata().get(image_id)
        if old is not None:
            if old["sha256"] != digest:
                raise HTTPException(409, "image_id уже связан с другим файлом")
            return old
        key = f"{image_id}/{digest}"
        copies = parallel(list(AGENTS), lambda peer: write_copy(peer, key, data))
        log("WRITE_QUORUM", agent=ID, image_id=image_id, confirmed=sorted(copies), sha256=digest)
        if len(copies) < 2:
            raise HTTPException(503, "Нет кворума записи W=2")
        payload = {"kind": "image", "image_id": image_id, "sha256": digest, "key": key, "size": len(data)}
        index = RAFT.propose(term, payload)
        if index is None:
            raise HTTPException(503, "Метаданные не зафиксированы")
        log("IMAGE_COMMITTED", agent=ID, term=term, index=index, image_id=image_id)
        return dict(payload, term=term, index=index)

@app.post("/images/{image_id}")
async def upload(image_id: str, req: Request):
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(write_image, image_id, await req.body())

@app.get("/images/{image_id}")
def download(image_id: str):
    validate_id(image_id)
    term = RAFT.barrier()
    if term is None:
        raise HTTPException(503, "Нет кворума Raft")
    meta = RAFT.metadata().get(image_id)
    if meta is None:
        raise HTTPException(404, "Нет зафиксированных метаданных")
    source, data, copies, valid = read_copies(meta)
    if RAFT.barrier() != term:
        raise HTTPException(503, "Лидер сменился")
    log("ORIGINAL_READ", agent=ID, source=source, image_id=image_id, sha256=sha(data))
    for peer in copies:
        if peer not in valid:
            try:
                write_copy(peer, meta["key"], data)
                log("READ_REPAIR", agent=ID, target=peer, source=source, image_id=image_id, sha256=sha(data))
            except Exception as e:
                log("READ_REPAIR_FAILED", target=peer, error=str(e))
    return Response(data, media_type="application/octet-stream")
