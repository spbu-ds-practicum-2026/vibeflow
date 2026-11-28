import json
import pika

from config import (
    RABBIT_HOST, RABBIT_PORT, RABBIT_USER,
    RABBIT_PASSWORD, MASTER_EXCHANGE,
    WORKER_EXCHANGE, TASKS_QUEUE, MASTER_QUEUE)

def connect():
    credentials = pika.PlainCredentials(
        RABBIT_USER,
        RABBIT_PASSWORD
    )

    parameters = pika.ConnectionParameters(
        host=RABBIT_HOST, port=RABBIT_PORT,
        credentials=credentials, heartbeat=60,
        socket_timeout=10, blocked_connection_timeout=30
    )

    connection = pika.BlockingConnection(parameters)
    channel = connection.channel()

    channel.exchange_declare(
        exchange=MASTER_EXCHANGE,
        exchange_type="direct",
        durable=True
    )

    channel.exchange_declare(
        exchange=WORKER_EXCHANGE,
        exchange_type="direct",
        durable=True
    )

    channel.queue_declare(
        queue=TASKS_QUEUE, durable=True
    )

    channel.queue_declare(
        queue=MASTER_QUEUE, durable=True
    )

    channel.queue_bind(
        exchange=MASTER_EXCHANGE,
        queue=TASKS_QUEUE, routing_key=TASKS_QUEUE
    )

    channel.queue_bind(
        exchange=WORKER_EXCHANGE,
        queue=MASTER_QUEUE, routing_key=MASTER_QUEUE
    )

    channel.confirm_delivery()

    return connection, channel

def publish(channel, exchange, routing_key, message):
    channel.basic_publish(
        exchange=exchange,
        routing_key=routing_key,
        body=json.dumps(message, ensure_ascii=False).encode("utf-8"),
        properties=pika.BasicProperties(
            delivery_mode=2, content_type="application/json"), mandatory=True)

def send_task(channel, task):
    publish(
        channel, MASTER_EXCHANGE,
        TASKS_QUEUE, task
    )

def send_event(channel, event):
    publish(
        channel, WORKER_EXCHANGE,
        MASTER_QUEUE, event
    )



