
## Подготовка и запуск

Необходимы Python 3.12, PySide6 (Qt) и Docker с Docker Compose v2.
Все команды выполняются из папки проекта.

```bash
python -m pip install -r requirements.txt
python -m pip install PySide6-Essentials
docker compose -p interstellar-normal up -d --build
python interface.py
```
Остановка с сохранением данных:
```bash
docker compose -p interstellar-normal down
```

Нербходимо дождаться запуска контейнеров, загрузить изображение, настроить параметры, выбрать сетку и запустить анализ. После завершения доступны изображение с отмеченными объектами и отчёт JSON.
Объекты выделяются цветными окружностями без подписей, категории и количество показаны в превью отчета. Кнопка «Сохранить PNG и отчёт» экспортирует оба файла.


## Файлы

| Файл | Назначение |
|---|---|
| `common.py` | HTTP, S3, RabbitMQ, общие настройки |
| `master.py` | Gateway, Master, SQLite, Outbox |
| `storage_agent.py` | Raft, репликация, кворумы и восстановление |
| `worker.py` | Алгоритм обработки и распределённые задачи |
| `interface.py` | Qt-клиент и панель тестирования |
| `tests.py` | Все тесты и диагностические проверки |
| `compose.yaml` | Контейнеры и постоянные тома |
| `Dockerfile` | Общий образ Python-сервисов |
| `nginx.conf` | Настройки прокси |
|  `requirements.txt` | Python-зависимости |

