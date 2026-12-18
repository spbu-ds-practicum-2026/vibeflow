import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import cv2
from PIL import Image
from PySide6.QtCore import QObject, QRect, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QTextCursor
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

from common import Client, MAX_BYTES, ANALYSIS_VERSION
from worker import decode, preview, COLORS

ROOT = Path(__file__).resolve().parent
DISPLAY_SIZE = 1600

def fit_rgb(rgb):
    h, w = rgb.shape[:2]
    factor = min(1, DISPLAY_SIZE / max(h, w))
    if factor < 1:
        return cv2.resize(rgb, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
    return rgb

def to_image(rgb):
    rgb = fit_rgb(rgb)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()

def load_preview(path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Размер файла превышает 25 МБ")
    with Image.open(path) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError("Изображение слишком большое")
    rgb = decode(path.read_bytes())
    return fit_rgb(rgb), rgb.shape[:2]

def result_preview(raw):
    with Image.open(io.BytesIO(raw)) as image:
        image.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS)
        image = image.convert("RGB")
        return QImage(image.tobytes(), image.width, image.height, image.width * 3, QImage.Format.Format_RGB888).copy()

class Background(QObject):
    finished = Signal(object, object)

    def __init__(self, parent):
        super().__init__(parent)
        self.finished.connect(self.dispatch, Qt.ConnectionType.QueuedConnection)

    @Slot(object, object)
    def dispatch(self, callback, value):
        callback(value)

    def run(self, fn, ok, err):
        def work():
            try:
                value, callback = fn(), ok
            except Exception as e:
                value, callback = str(e), err
            try:
                self.finished.emit(callback, value)
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()

class ImageCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()

    def set_image(self, image=None):
        self.image = image if image is not None else QImage()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111923"))
        if self.image.isNull():
            painter.setPen(QColor("#a9b5c5"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет изображения")
        else:
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            rect = QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                         size.width(), size.height())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(rect, self.image)

class ImageView(QScrollArea):
    def __init__(self):
        super().__init__()
        self.zoom = 100
        self.analysis_scale = 100
        self.canvas = ImageCanvas()
        self.setWidget(self.canvas)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(180, 160)
        self.viewport().setStyleSheet("background: #111923;")

    @property
    def image(self):
        return self.canvas.image

    def set_image(self, image=None, scale=None):
        if scale is not None:
            self.analysis_scale = scale
        self.canvas.set_image(image)
        self.resize_canvas()

    def set_scale(self, scale):
        self.analysis_scale = scale
        self.resize_canvas()

    def set_zoom(self, zoom):
        self.zoom = zoom
        self.resize_canvas()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_canvas()

    def resize_canvas(self):
        if not hasattr(self, "canvas"):
            return
        available = self.maximumViewportSize()
        available = QSize(max(1, available.width()), max(1, available.height()))
        if self.image.isNull():
            size = available
        else:
            base = self.image.size().scaled(available, Qt.AspectRatioMode.KeepAspectRatio)
            factor = self.zoom * self.analysis_scale / 10000
            size = QSize(max(1, round(base.width() * factor)), max(1, round(base.height() * factor)))
        if size == self.canvas.size():
            return
        bars = self.horizontalScrollBar(), self.verticalScrollBar()
        positions = [(bar.value() + bar.pageStep() / 2) / max(1, bar.maximum() + bar.pageStep()) for bar in bars]
        self.canvas.resize(size)
        for bar, position in zip(bars, positions):
            bar.setValue(round(position * (bar.maximum() + bar.pageStep()) - bar.pageStep() / 2))


def button(label, action, layout):
    b = QPushButton(label)
    b.clicked.connect(action)
    layout.addWidget(b)
    return b

def group(title, parent_layout):
    box = QGroupBox(title)
    layout = QVBoxLayout(box)
    parent_layout.addWidget(box)
    return layout

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.api = Client()
        self.background = Background(self)
        self.path = None
        self.rgb = None
        self.original_size = None
        self.image_id = None
        self.job = None
        self.result = None
        self.artifacts = None
        self.params = {}
        self.zoom = 100
        self.count_labels = {}
        self.jobs = {}
        self.busy = False
        self.polling = False
        self.preview_running = False
        self.preview_revision = 0
        self.file_revision = 0
        self.setWindowTitle("Interstellar — анализ космических изображений • " + ANALYSIS_VERSION)
        self.resize(1200, 760)
        self.setMinimumSize(860, 560)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel("Interstellar")
        title.setStyleSheet("font-size: 22px; font-weight: bold;")
        header.addWidget(title)
        header.addWidget(QLabel("Распределённый анализ изображений"))
        header.addStretch()
        self.file_label = QLabel("Файл не выбран")
        header.addWidget(self.file_label)
        layout.addLayout(header)

        body = QHBoxLayout()
        layout.addLayout(body, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(280)
        side = QWidget()
        sidebar = QVBoxLayout(side)
        scroll.setWidget(side)
        body.addWidget(scroll)
        panel = group("Исходное изображение", sidebar)
        self.open_btn = button("Загрузить / заменить файл", self.choose, panel)
        self.retry_btn = button("Повторить загрузку", self.upload, panel)
        settings = group("Параметры анализа", sidebar)
        settings.setSpacing(3)
        for key, label, value, lo, hi in [
            ("brightness", "Яркость", 50, 0, 100), ("contrast", "Контраст", 50, 0, 100),
            ("noise", "Шумоподавление", 0, 0, 100), ("scale", "Масштаб анализа, %", 100, 25, 200),
            ("sharpness", "Резкость", 0, 0, 100), ("gamma", "Гамма", 50, 0, 100),
            ("highlights", "Блики", 50, 0, 100), ("shadows", "Тени", 50, 0, 100)]:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addStretch()
            number = QLabel(str(value))
            row.addWidget(number)
            settings.addLayout(row)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(value)
            slider.valueChanged.connect(lambda value, n=number: n.setText(str(value)))
            slider.valueChanged.connect(self.schedule_preview)
            settings.addWidget(slider)
            self.params[key] = slider
        grid = QHBoxLayout()
        for key, label in [("rows", "Строки"), ("cols", "Столбцы")]:
            spin = QSpinBox()
            spin.setRange(1, 8)
            spin.setValue(4)
            self.params[key] = spin
            grid.addWidget(QLabel(label))
            grid.addWidget(spin)
        settings.addLayout(grid)
        self.analyze_btn = button("Запустить анализ", self.analyze, sidebar)
        self.progress = QProgressBar()
        sidebar.addWidget(self.progress)
        self.status = QLabel("Выберите PNG или JPEG")
        self.status.setWordWrap(True)
        sidebar.addWidget(self.status)
        sidebar.addStretch()

        main = QVBoxLayout()
        body.addLayout(main, 1)
        images = QSplitter(Qt.Orientation.Horizontal)
        for key, label in [("preview", "Предварительный просмотр"), ("output", "Результат анализа")]:
            frame = QGroupBox(label)
            panel = QVBoxLayout(frame)
            view = ImageView()
            setattr(self, key + "_view", view)
            panel.addWidget(view, 1)
            if key == "preview":
                self.preview_status = QLabel("")
                self.preview_status.setWordWrap(True)
                panel.addWidget(self.preview_status)
            images.addWidget(frame)
        images.setChildrenCollapsible(False)
        images.setSizes([450, 450])
        main.addWidget(images, 1)
        zoomrow = QHBoxLayout()
        zoomrow.addWidget(QLabel("Масштаб просмотра:"))
        button("−", lambda: self.change_zoom(-25), zoomrow).setFixedWidth(35)
        self.zoom_label = QLabel("100%")
        zoomrow.addWidget(self.zoom_label)
        button("+", lambda: self.change_zoom(25), zoomrow).setFixedWidth(35)
        button("100%", lambda: self.change_zoom(100 - self.zoom), zoomrow)
        zoomrow.addStretch()
        main.addLayout(zoomrow)
        self.params["scale"].valueChanged.connect(self.preview_view.set_scale)
        legend = QGridLayout()
        for i, (name, color) in enumerate(COLORS.items()):
            row = QHBoxLayout()
            chip = QLabel()
            chip.setFixedSize(12, 12)
            chip.setStyleSheet(f"background: {color}; border: 1px solid #888888; border-radius: 2px;")
            row.addWidget(chip)
            label = QLabel(f"{name}: 0")
            self.count_labels[name] = label
            row.addWidget(label)
            row.addStretch()
            legend.addLayout(row, i // 3, i % 3)
        main.addLayout(legend)
        self.total_label = QLabel("Всего: 0")
        main.addWidget(self.total_label)
        jobsrow = QHBoxLayout()
        jobsrow.addWidget(QLabel("История Job"))
        self.history = QComboBox()
        self.history.setMinimumWidth(140)
        self.history.currentIndexChanged.connect(self.select_job)
        jobsrow.addWidget(self.history, 1)
        self.export_btn = button("Сохранить PNG и отчёт", self.export, jobsrow)
        self.export_btn.setEnabled(False)
        main.addLayout(jobsrow)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setUndoRedoEnabled(False)
        self.report.setMaximumHeight(180)
        main.addWidget(self.report)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.update_preview)
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start(600)
        self.set_busy(False)

    def change_zoom(self, step):
        self.zoom = max(25, min(400, self.zoom + step))
        self.zoom_label.setText(f"{self.zoom}%")
        self.preview_view.set_zoom(self.zoom)
        self.output_view.set_zoom(self.zoom)

    def update_counts(self, counts):
        for name, label in self.count_labels.items():
            label.setText(f"{name}: {counts.get(name, 0)}")
        self.total_label.setText(f"Всего: {sum(counts.values())}")

    def set_busy(self, flag):
        self.busy = flag
        self.open_btn.setEnabled(not flag)
        self.retry_btn.setEnabled(bool(self.path) and not flag)
        self.analyze_btn.setEnabled(bool(self.image_id) and not flag)
        self.history.setEnabled(not flag)
        self.export_btn.setEnabled(bool(self.result and self.result == self.job) and not flag)

    def error(self, msg):
        self.status.setText(msg)
        self.set_busy(False)

    def clear_result(self):
        self.result = None
        self.artifacts = None
        self.output_view.set_image()
        self.report.clear()
        self.update_counts({})
        self.export_btn.setEnabled(False)
        self.progress.setValue(0)

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", str(ROOT), "PNG/JPEG (*.png *.jpg *.jpeg);;Все файлы (*)")
        if not path:
            return
        self.path = Path(path)
        self.file_label.setText(self.path.name[:60])
        self.file_label.setToolTip(str(self.path))
        self.file_revision += 1
        revision = self.file_revision
        self.preview_revision += 1
        self.preview_view.set_image()
        self.change_zoom(100 - self.zoom)
        self.preview_status.setText("Загрузка предпросмотра…")
        self.rgb = None
        self.original_size = None
        self.image_id = None
        self.job = None
        self.history.setCurrentIndex(-1)
        self.clear_result()

        def loaded(data):
            if revision == self.file_revision:
                self.rgb, self.original_size = data
                self.schedule_preview()

        def failed(message):
            if revision == self.file_revision:
                self.preview_status.setText(message)

        self.background.run(lambda: load_preview(Path(path)), loaded, failed)
        self.upload()

    def upload(self):
        if not self.path or self.busy:
            return
        path = self.path
        self.image_id = None
        self.set_busy(True)
        self.status.setText("Запись изображения и фиксация метаданных…")

        def ready(result):
            self.image_id = result["image_id"]
            self.status.setText("READY • " + self.image_id[:12])
            self.set_busy(False)
        self.background.run(lambda: self.api.upload(path), ready, self.error)

    def settings(self):
        return {key: control.value() for key, control in self.params.items()}

    def schedule_preview(self, *_):
        self.preview_revision += 1
        self.preview_timer.start(160)

    def update_preview(self):
        if self.rgb is None or self.preview_running:
            return
        revision = self.preview_revision
        rgb, params = self.rgb, self.settings()
        h, w = self.original_size
        self.preview_running = True
        self.preview_status.setText("Обновление предпросмотра…")

        def run():
            scale = params["scale"] / 100
            if max(1, round(h * scale)) * max(1, round(w * scale)) > 20_000_000:
                raise ValueError("После масштабирования изображение слишком большое")
            return to_image(preview(rgb, params))

        def complete(image, error=None):
            self.preview_running = False
            if revision == self.preview_revision:
                if image is not None:
                    self.preview_view.set_image(image, params["scale"])
                scale = params["scale"] / 100
                size = f"Для анализа: {max(1, round(w * scale))} × {max(1, round(h * scale))} px"
                self.preview_status.setText(error or size + (" • уменьшенный предпросмотр" if max(h, w) > DISPLAY_SIZE else ""))
            elif self.rgb is not None and not self.preview_timer.isActive():
                self.preview_timer.start(0)

        self.background.run(run, complete, lambda message: complete(None, message))

    def analyze(self):
        if not self.image_id or self.busy:
            return
        image_id, settings = self.image_id, self.settings()
        self.job = None
        self.history.setCurrentIndex(-1)
        self.clear_result()
        self.set_busy(True)
        self.status.setText("Создание Job…")

        def created(result):
            job_id = result["job_id"]
            self.jobs[job_id] = result
            self.history.addItem(job_id)
            self.history.setCurrentText(job_id)
            self.set_busy(False)
            self.poll()

        self.background.run(lambda: self.api.analyze(image_id, settings), created, self.error)

    def select_job(self, index):
        self.job = self.history.itemText(index) if index >= 0 else None
        self.clear_result()
        if self.job:
            row = self.jobs.get(self.job, {})
            if "progress" in row:
                self.show_status(row)
            self.poll()

    def show_status(self, row):
        self.progress.setValue(int(row.get("progress", 0)))
        if row.get("display_error"):
            self.status.setText(row["display_error"])
            return
        self.status.setText(f"{row['status']} • {row.get('stage', '')}\n{row.get('error') or ''}".strip())

    def poll(self):
        if not self.job or self.polling or self.busy:
            return
        current = self.job
        cached = self.jobs.get(current, {})
        if cached.get("status") == "FAILED" or cached.get("display_error") or self.result == current:
            return
        self.polling = True

        def run():
            row = self.api.job(current)
            artifacts, image, report, counts, scale = None, None, "", {}, 100
            if row["status"] == "COMPLETED":
                raw_report = self.api.artifact(current, "report")
                data = json.loads(raw_report)
                if data.get("analysis_version") != ANALYSIS_VERSION:
                    row["display_error"] = "Результат старого Worker. Обновите контейнеры и запустите новый анализ."
                    return row, None, None, "", {}, 100
                artifacts = self.api.artifact(current, "image"), raw_report
                image = result_preview(artifacts[0])
                counts = data.get("counts", {})
                scale = data.get("params", {}).get("scale", 100)
                report = data["message"] + "\n" + json.dumps(data, ensure_ascii=False, indent=2)
                if len(report) > 160_000:
                    report = report[:160_000] + "\n… Полный отчёт доступен при сохранении."
            return row, artifacts, image, report, counts, scale

        def done(data):
            self.polling = False
            row, artifacts, image, report, counts, scale = data
            self.jobs[current] = row
            if self.job != current or self.busy:
                return
            self.show_status(row)
            if artifacts is not None:
                self.result, self.artifacts = current, artifacts
                self.output_view.set_image(image, scale)
                self.update_counts(counts)
                self.report.setPlainText(report)
                self.export_btn.setEnabled(True)

        def failed(message):
            self.polling = False
            if self.job == current and not self.busy:
                self.status.setText(message)
        self.background.run(run, done, failed)

    def export(self):
        if self.result != self.job or not self.result:
            return
        directory = QFileDialog.getExistingDirectory(self, "Сохранить PNG и отчёт")
        if not directory:
            return
        target = Path(directory) / self.job
        artifacts = self.artifacts
        self.set_busy(True)

        def save():
            target.mkdir(exist_ok=True, parents=True)
            (target / "image.png").write_bytes(artifacts[0])
            (target / "report.json").write_bytes(artifacts[1])
            return str(target)

        def saved(path):
            self.set_busy(False)
            QMessageBox.information(self, "Сохранено", path)
        self.background.run(save, saved, self.error)

class Demo(QWidget):
    command_output = Signal(str)
    command_done = Signal(int)

    def __init__(self):
        super().__init__()
        self.busy = False
        self.buttons = []
        self.pending_output = []
        self.setWindowTitle("Interstellar — панель тестирования • DEMO_MODE=1")
        self.resize(1160, 760)
        self.setMinimumSize(880, 560)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel("Панель тестирования")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        header.addWidget(title)
        header.addStretch()
        self.status = QLabel("Готово")
        header.addWidget(self.status)
        layout.addLayout(header)

        system = group("Система", layout)
        row = QHBoxLayout()
        for label, args in [
            ("Запустить систему", ["up", "-d"]), ("Остановить систему", ["stop"]),
            ("Добавить Worker", ["up", "-d", "worker-4"]), ("Состояние контейнеров", ["ps", "-a"])]:
            self.command_button(label, args, row)
        system.addLayout(row)
        row = QHBoxLayout()
        self.command_button("Остановить RabbitMQ", ["stop", "rabbitmq"], row)
        self.command_button("Запустить RabbitMQ", ["start", "rabbitmq"], row)
        button("Открыть клиент", self.client, row)
        system.addLayout(row)

        nodes = QHBoxLayout()
        for title, service, num, actions in [
            ("Storage Agents", "storage-agent", 3, [("Остановить Agent", "stop"), ("Запустить Agent", "start")]),
            ("Silo Originals", "originals", 3, [("Остановить Silo", "stop"), ("Запустить Silo", "start")]),
            ("Workers", "worker", 4, [("Приостановить Worker", "pause"), ("Возобновить Worker", "unpause"),
                                     ("Остановить Worker", "stop"), ("Запустить Worker", "start")])]:
            panel = group(title, nodes)
            selector = QComboBox()
            selector.addItems([str(i) for i in range(1, num + 1)])
            panel.addWidget(selector)
            action_grid = QGridLayout()
            for i, (label, action) in enumerate(actions):
                b = QPushButton(label + " N")
                b.clicked.connect(lambda checked=False, a=action, s=service, v=selector: self.command([a, f"{s}-{v.currentText()}"]))
                action_grid.addWidget(b, i // 2 if num == 4 else i, i % 2 if num == 4 else 0)
                self.buttons.append(b)
            panel.addLayout(action_grid)
        layout.addLayout(nodes)

        switches = group("Управление сценариями", layout)
        row = QHBoxLayout()
        for label, args in [
            ("Задержать Task", ["exec", "-T", "worker-1", "touch", "/tmp/demo-task-hold"]),
            ("Снять задержку", ["exec", "-T", "worker-1", "rm", "-f", "/tmp/demo-task-hold"]),
            ("Отключить синхронизацию", ["exec", "-T", "storage-agent-3", "touch", "/tmp/demo-repair-off"]),
            ("Включить синхронизацию", ["exec", "-T", "storage-agent-3", "rm", "-f", "/tmp/demo-repair-off"])]:
            self.command_button(label, args, row)
        switches.addLayout(row)

        checks = group("Проверки (без изменения данных)", layout)
        grid = QGridLayout()
        actions = [(label, ["exec", "-T", "master", "python", "-m", "tests", "verify", arg]) for label, arg in
                   [("Проверить копии", "copies"), ("Проверить SQLite", "states"), ("Журнал Raft / commit_index", "raft"),
                    ("Проверить Results", "results")]]
        actions += [("Тесты", ["exec", "-T", "master", "python", "-m", "unittest", "tests", "-v"]),
                    ("Журналы", ["logs", "--no-color", "--tail", "500"])]
        for i, (label, args) in enumerate(actions):
            b = QPushButton(label)
            b.clicked.connect(lambda checked=False, a=args: self.command(a))
            self.buttons.append(b)
            grid.addWidget(b, i // 3, i % 3)
        checks.addLayout(grid)

        footer = QHBoxLayout()
        footer.addWidget(QLabel("Контрольные изображения A–E: fixtures/"))
        footer.addStretch()
        button("Очистить вывод", self.clear_output, footer)
        self.buttons.append(button("Сбросить данные", self.reset, footer))
        layout.addLayout(footer)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setUndoRedoEnabled(False)
        self.output.setMaximumBlockCount(12000)
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.output.setFont(QFont("monospace", 10))
        self.output.setStyleSheet("background: #132033; color: #e2ecf6;")
        layout.addWidget(self.output, 1)
        self.command_output.connect(self.append, Qt.ConnectionType.QueuedConnection)
        self.command_done.connect(self.finished, Qt.ConnectionType.QueuedConnection)
        self.flush_timer = QTimer(self)
        self.flush_timer.timeout.connect(self.flush_output)
        self.flush_timer.start(100)

    def command_button(self, label, args, layout):
        self.buttons.append(button(label, lambda: self.command(args), layout))

    def clear_output(self):
        self.pending_output.clear()
        self.output.clear()

    def append(self, text):
        self.pending_output.append(text)

    def flush_output(self):
        if not self.pending_output:
            return
        text = "".join(self.pending_output)
        self.pending_output.clear()
        bar = self.output.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 2
        cursor = QTextCursor(self.output.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        if follow:
            bar.setValue(bar.maximum())

    def command(self, args):
        if self.busy:
            return
        argv = ["compose", "-p", "interstellar", *args]
        self.busy = True
        self.status.setText("Выполняется…")
        for b in self.buttons:
            b.setEnabled(False)
        self.append("$ docker " + " ".join(argv) + "\n")
        env = dict(os.environ, DEMO_MODE="1", AGENT_STOP_GRACE_PERIOD="1s")
        def work():
            code = 1
            try:
                with subprocess.Popen(["docker", *argv], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
                    for line in process.stdout:
                        self.command_output.emit(line)
                    code = process.wait()
            except OSError as e:
                self.command_output.emit(str(e) + "\n")
            self.command_done.emit(code)
        threading.Thread(target=work, daemon=True).start()

    def finished(self, code):
        self.append(f"\nКод завершения: {code}\n")
        self.busy = False
        self.status.setText("Готово" if code == 0 else "Ошибка команды")
        for b in self.buttons:
            b.setEnabled(True)
        self.flush_output()

    def client(self):
        try:
            subprocess.Popen([sys.executable, str(ROOT / "interface.py")], cwd=ROOT)
        except OSError as e:
            QMessageBox.warning(self, "Ошибка", str(e))

    def reset(self):
        answer = QMessageBox.question(self, "Сброс", "Удалить контейнеры, все изображения, SQLite и Raft-журналы тестового проекта?")
        if answer == QMessageBox.StandardButton.Yes:
            self.command(["--profile", "extra", "down", "-v", "--remove-orphans"])

    def closeEvent(self, event):
        if self.busy:
            QMessageBox.information(self, "Interstellar", "Дождитесь завершения команды Docker.")
            event.ignore()
        else:
            event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    if "--demo" in sys.argv:
        from tests import generate_fixtures
        generate_fixtures(ROOT / "fixtures", overwrite=False)
        window = Demo()
    else:
        window = App()
    window.show()
    sys.exit(app.exec())
