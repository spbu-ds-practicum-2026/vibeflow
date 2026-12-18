import hashlib
import io
import json
import os
import urllib.request
import urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import httpx
import pika
import urllib3
from minio import Minio
from minio.error import S3Error

AGENTS = {i: f"http://storage-agent-{i}:8000" for i in (1, 2, 3)}
MASTER = os.getenv("MASTER_URL", "http://master:8000")
DEMO = os.getenv("DEMO_MODE", "0") == "1"
LEASE = 5.0
RENEW = 1.0
HEARTBEAT = 60
MAX_BYTES = 25 * 1024 * 1024
ANALYSIS_VERSION = "circles-8"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def log(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, default=str), flush=True)

class RemoteError(Exception):
    def __init__(self, status, message):
        super().__init__(str(message))
        self.status = status

def request(url, data=None, *, raw=None, method=None, timeout=3):
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    headers = {"Content-Type": "application/octet-stream" if raw is not None else "application/json"}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            result = response.read()
            if "application/json" in response.headers.get("Content-Type", ""):
                return json.loads(result)
            return result
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("detail", str(e))
        except Exception:
            msg = str(e)
        raise RemoteError(e.code, msg) from e
    except (OSError, TimeoutError) as e:
        raise RemoteError(503, f"{url}: {e}") from e

def parallel(items, fn):
    with ThreadPoolExecutor(max_workers=max(1, len(items))) as pool:
        futures = {item: pool.submit(fn, item) for item in items}
        result = {}
        for item, future in futures.items():
            try:
                result[item] = future.result()
            except Exception:
                pass
        return result

def storage_call(path, *, raw=None, timeout=15):
    statuses = parallel(list(AGENTS), lambda i: request(AGENTS[i] + "/status", timeout=1))
    leaders = sorted((s for s in statuses.values() if s["role"] == "leader"), key=lambda s: s["term"], reverse=True)
    if not leaders:
        raise RemoteError(503, "Нет лидера Storage Agents")
    last = None
    for status in leaders:
        try:
            return request(AGENTS[status["id"]] + path, raw=raw, timeout=timeout)
        except RemoteError as e:
            if e.status in (400, 404, 409, 422):
                raise
            last = e
    raise last or RemoteError(503, "Нет доступного кворума")

def client(endpoint):
    return Minio(endpoint, access_key=os.getenv("S3_USER", "interstellaradmin"),
                 secret_key=os.getenv("S3_PASSWORD", "interstellar-demo-password"),
                 secure=False, http_client=urllib3.PoolManager(
                     timeout=urllib3.Timeout(connect=0.8, read=2.5), retries=False))

def put(s3, bucket, key, data, content_type="application/octet-stream"):
    if not s3.bucket_exists(bucket):
        try:
            s3.make_bucket(bucket)
        except S3Error as e:
            if e.code not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                raise
    s3.put_object(bucket, key, io.BytesIO(data), len(data), content_type=content_type)

def get(s3, bucket, key):
    resp = s3.get_object(bucket, key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()

def missing(e):
    return isinstance(e, S3Error) and e.code in ("NoSuchKey", "NoSuchBucket", "NoSuchObject")

def results():
    return client(os.getenv("RESULTS_ENDPOINT", "results:9000"))

BUCKET = "originals"
RESULTS = "results"

QUEUE = "interstellar.tasks"

def connect():
    params = pika.URLParameters(os.getenv("AMQP_URL","amqp://interstellar:interstellar@rabbitmq:5672/%2F"))
    params.heartbeat = HEARTBEAT
    params.socket_timeout = 3
    params.blocked_connection_timeout = 5
    connection = pika.BlockingConnection(params)
    channel = connection.channel()
    channel.queue_declare(queue=QUEUE, durable=True)
    return connection, channel

class Client:
    def __init__(self,url="http://127.0.0.1:8080"):
        self.url=url.rstrip("/")
    def call(self,method,path,**kwargs):
        with httpx.Client(timeout=50,trust_env=False) as client:
            response=client.request(method,self.url+path,**kwargs)
        if response.is_error:
            try:
                error=response.json().get("detail",response.text)
            except Exception:
                error=response.text
            raise RuntimeError(f"HTTP {response.status_code}: {error}")
        return response
    def upload(self,path,image_id=None):
        path=Path(path)
        headers={"X-Test-Image-Id":image_id} if image_id else {}
        with path.open("rb") as f:
            return self.call("POST","/images",files={"file":(path.name,f)},headers=headers).json()
    def analyze(self,image_id,params):
        return self.call("POST","/jobs",json={"image_id":image_id,"params":params}).json()
    def job(self,job):
        return self.call("GET",f"/jobs/{job}").json()
    def artifact(self,job,kind):
        return self.call("GET",f"/jobs/{job}/{kind}").content
