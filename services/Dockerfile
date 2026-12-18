FROM debian:bookworm-slim AS minio
ARG TARGETARCH=amd64
ARG MINIO_RELEASE=RELEASE.2025-09-07T16-13-09Z
ADD https://github.com/minio/minio/releases/download/${MINIO_RELEASE}/minio.linux-${TARGETARCH}.${MINIO_RELEASE} /usr/local/bin/minio
RUN chmod 0755 /usr/local/bin/minio
ENTRYPOINT ["/usr/local/bin/minio"]

FROM python:3.12-slim AS app
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
