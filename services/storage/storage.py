from minio import Minio

from config import (
    ORIGINALS_ENDPOINT, RESULTS_ENDPOINT,
    ORIGINALS_BUCKET, RESULTS_BUCKET,
    SILO_USER, SILO_PASSWORD)

def create_client(endpoint):
    return Minio(
        endpoint, access_key=SILO_USER,
        secret_key=SILO_PASSWORD, secure=False)

def init_storage():
    originals = create_client(ORIGINALS_ENDPOINT)
    results = create_client(RESULTS_ENDPOINT)

    if not originals.bucket_exists(ORIGINALS_BUCKET):
        originals.make_bucket(ORIGINALS_BUCKET)

    if not results.bucket_exists(RESULTS_BUCKET):
        results.make_bucket(RESULTS_BUCKET)

def upload_original(key, path):
    client = create_client(ORIGINALS_ENDPOINT)

    client.fput_object(ORIGINALS_BUCKET, key, str(path))

def download_original(key, path):
    client = create_client(ORIGINALS_ENDPOINT)

    client.fget_object(ORIGINALS_BUCKET, key, str(path))

def upload_result(key, path):
    client = create_client(RESULTS_ENDPOINT)

    client.fput_object(RESULTS_BUCKET, key, str(path))

def download_result(key, path):
    client = create_client(RESULTS_ENDPOINT)

    client.fget_object(RESULTS_BUCKET, key, str(path))
