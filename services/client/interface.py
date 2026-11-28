import csv
import shutil
import numpy as np

from pathlib import Path
from collections import Counter
from PIL import Image

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage

from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton,
    QSpinBox, QSlider, QFileDialog,
    QVBoxLayout, QHBoxLayout,
    QProgressBar, QTableWidget,
    QTableWidgetItem, QMessageBox,
    QScrollArea, QGroupBox
)

from analyzer.image_processing import (
    create_result_paths,
    load_rgb,
    adjust_image
)

from master.master import (
    save_image,
    analyze
)

COLORS = {
    "Комета": (0, 255, 255),
    "Галактика": (255, 0, 0),
    "Планета": (0, 255, 0),
    "Звёздное поле": (0, 0, 255),
    "Неопределённый": (255, 255, 255)
}

class AnalysisThread(QThread):

    progress = pyqtSignal(int)
    completed = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(
        self,
        image_id,
        rows,
        cols,
        parameters,
        paths
    ):
        super().__init__()

        self.image_id = image_id
        self.rows = rows
        self.cols = cols
        self.parameters = parameters
        self.paths = paths

    def run(self):
        try:
            objects = analyze(
                self.image_id,
                self.rows,
                self.cols,
                self.parameters,
                self.paths,
                self.progress.emit
            )

            self.completed.emit(objects)

        except Exception as error:
            self.failed.emit(str(error))

class AstroAnalyzer(QWidget):

    def __init__(self):
        super().__init__()

        self.image_id = None
        self.image_path = None
        self.paths = None

        self.objects = []
        self.thread = None

        self.preview = None
        self.result_image = None

        self.zoom = 100

        self.setWindowTitle("Interstellar")
        self.resize(1250, 850)

        self.init_ui()

    def init_ui(self):

        layout = QVBoxLayout(self)

        buttons = QHBoxLayout()

        self.load_button = QPushButton("Загрузить")
        self.analyze_button = QPushButton("Анализировать")
        self.export_button = QPushButton("Экспорт CSV")
        self.save_button = QPushButton("Сохранить изображение")

        self.load_button.clicked.connect(
            self.load_image
        )

        self.analyze_button.clicked.connect(
            self.analyze_image
        )

        self.export_button.clicked.connect(
            self.export_table
        )

        self.save_button.clicked.connect(
            self.save_result
        )

        for button in (
            self.load_button,
            self.analyze_button,
            self.export_button,
            self.save_button
        ):
            buttons.addWidget(button)

        layout.addLayout(buttons)
        content = QHBoxLayout()
        left = QVBoxLayout()

        settings = QHBoxLayout()

        self.rows_spin = QSpinBox()
        self.cols_spin = QSpinBox()

        for spin in (
            self.rows_spin,
            self.cols_spin
        ):
            spin.setRange(1, 10)
            spin.setValue(3)

        settings.addWidget(QLabel("Строки:"))
        settings.addWidget(self.rows_spin)

        settings.addWidget(QLabel("Столбцы:"))
        settings.addWidget(self.cols_spin)

        left.addLayout(settings)
        
        self.image_label = QLabel(
            "Загрузите изображение"
        )

        self.image_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.image_label.setStyleSheet(
            "background: #202020; color: white;"
        )

        self.scroll = QScrollArea()

        self.scroll.setWidget(
            self.image_label
        )

        self.scroll.setWidgetResizable(False)

        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.scroll.setMinimumHeight(350)

        left.addWidget(self.scroll, 1)

        zoom_layout = QHBoxLayout()

        self.zoom_out = QPushButton("−")
        self.zoom_in = QPushButton("+")
        self.zoom_label = QLabel("100%")

        self.zoom_out.clicked.connect(
            lambda: self.change_zoom(-25)
        )

        self.zoom_in.clicked.connect(
            lambda: self.change_zoom(25)
        )

        zoom_layout.addWidget(
            QLabel("Масштаб:")
        )

        zoom_layout.addWidget(self.zoom_out)
        zoom_layout.addWidget(self.zoom_label)
        zoom_layout.addWidget(self.zoom_in)

        zoom_layout.addStretch()

        left.addLayout(zoom_layout)

        self.progress_bar = QProgressBar()

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        left.addWidget(self.progress_bar)


        self.table = QTableWidget()

        self.table.setColumnCount(7)

        self.table.setHorizontalHeaderLabels([
            "Тип",
            "X",
            "Y",
            "Радиус",
            "Площадь",
            "Яркость",
            "Кроп"
        ])

        self.table.setMinimumHeight(180)

        left.addWidget(self.table)

        self.status_label = QLabel(
            "Изображение не загружено"
        )

        left.addWidget(self.status_label)

        content.addLayout(left, 4)

        panel = QVBoxLayout()

        parameters = QGroupBox(
            "Параметры изображения"
        )

        parameter_layout = QVBoxLayout(
            parameters
        )

        self.brightness_slider = self.add_slider(
            parameter_layout,
            "Яркость",
            50
        )

        self.contrast_slider = self.add_slider(
            parameter_layout,
            "Контрастность",
            50
        )

        self.noise_slider = self.add_slider(
            parameter_layout,
            "Шумоподавление",
            0
        )

        self.reset_button = QPushButton(
            "Сбросить настройки"
        )

        self.reset_button.clicked.connect(
            self.reset_settings
        )

        parameter_layout.addWidget(
            self.reset_button
        )

        panel.addWidget(parameters)

        counts_group = QGroupBox(
            "Найденные объекты"
        )

        counts_layout = QVBoxLayout(
            counts_group
        )

        self.count_labels = {}

        for name, color in COLORS.items():

            b, g, r = color

            hex_color = (
                f"#{r:02x}{g:02x}{b:02x}"
            )

            label = QLabel(f"●  {name}: 0")

            label.setStyleSheet(
                f"color: {hex_color};"
                "font-size: 13px;"
                "padding: 3px;"
            )

            self.count_labels[name] = label

            counts_layout.addWidget(label)

        self.total_label = QLabel("Всего: 0")

        counts_layout.addWidget(
            self.total_label
        )

        panel.addWidget(counts_group)
        panel.addStretch()

        content.addLayout(panel, 1)

        layout.addLayout(content)

        self.analyze_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.save_button.setEnabled(False)

        self.rows_spin.valueChanged.connect(
            self.update_preview
        )

        self.cols_spin.valueChanged.connect(
            self.update_preview
        )

    def add_slider(self, layout, name, default):

        label = QLabel(
            f"{name}: {default}%"
        )

        slider = QSlider(
            Qt.Orientation.Horizontal
        )

        slider.setRange(0, 100)
        slider.setValue(default)

        slider.valueChanged.connect(lambda value: label.setText(
                f"{name}: {value}%"))

        slider.valueChanged.connect(
            self.update_preview
        )

        layout.addWidget(label)
        layout.addWidget(slider)

        return slider

    def get_parameters(self):

        return (
            self.brightness_slider.value(),
            self.contrast_slider.value(),
            self.noise_slider.value()
        )

    def reset_settings(self):

        self.brightness_slider.setValue(50)
        self.contrast_slider.setValue(50)
        self.noise_slider.setValue(0)

    def clear_results(self):

        self.objects = []
        self.result_image = None
        self.paths = None

        self.table.setRowCount(0)
        self.progress_bar.setValue(0)

        self.export_button.setEnabled(False)
        self.save_button.setEnabled(False)

        self.update_counts()

    def load_image(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение",
            "",
            "Изображения (*.png *.jpg *.jpeg *.PNG *.JPG *.JPEG)"
        )

        if not path:
            return

        try:
            with Image.open(path) as image:

                if image.format not in (
                    "PNG", "JPEG", "JPG"
                ):
                    raise ValueError(
                        "Поддерживаются только PNG, JPEG и JPG"
                    )

                image = image.convert("RGB")

                image.thumbnail((1000, 700))

                preview = np.array(image)


            image_id = save_image(path)

        except Exception as error:

            QMessageBox.critical(
                self,
                "Ошибка загрузки",
                str(error)
            )

            return

        self.image_id = image_id
        self.image_path = path
        self.preview = preview

        self.zoom = 100

        self.zoom_label.setText("100%")

        self.clear_results()
        self.update_preview()

        self.analyze_button.setEnabled(True)

        self.status_label.setText(
            f"{Path(path).name} — "
            "сохранено в Silo Originals"
        )

    def update_preview(self, *args):

        if self.preview is None:
            return

        self.clear_results()

        adjusted = adjust_image(
            self.preview,
            *self.get_parameters()
        )

        self.display_image(adjusted)

        self.status_label.setText(
            "Изображение готово к анализу"
        )

    def display_image(self, rgb):

        height, width = rgb.shape[:2]

        qimage = QImage(
            rgb.tobytes(),
            width,
            height,
            width * 3,
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(qimage)

        pixmap = pixmap.scaled(
            max(1, int(width * self.zoom / 100)),
            max(1, int(height * self.zoom / 100)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self.image_label.setPixmap(pixmap)

        self.image_label.resize(
            pixmap.size()
        )

    def change_zoom(self, step):

        self.zoom = max(
            25,
            min(400, self.zoom + step)
        )

        self.zoom_label.setText(
            f"{self.zoom}%"
        )

        if self.result_image is not None:

            self.display_image(
                self.result_image
            )

        elif self.preview is not None:

            adjusted = adjust_image(
                self.preview,
                *self.get_parameters()
            )

            self.display_image(adjusted)

    def analyze_image(self):

        if self.image_id is None:

            QMessageBox.warning(
                self,
                "Ошибка",
                "Сначала загрузите изображение"
            )


            return

        if (
            self.thread is not None
            and self.thread.isRunning()
        ):
            return

        self.clear_results()

        try:
            self.paths = create_result_paths(
                self.image_path
            )

        except Exception as error:
            self.analysis_failed(str(error))
            return

        self.lock_controls()

        self.thread = AnalysisThread(
            self.image_id,
            self.rows_spin.value(),
            self.cols_spin.value(),
            self.get_parameters(),
            self.paths
        )

        self.thread.progress.connect(
            self.progress_bar.setValue
        )

        self.thread.completed.connect(
            self.show_results
        )

        self.thread.failed.connect(
            self.analysis_failed
        )

        self.thread.finished.connect(
            self.analysis_finished
        )

        self.thread.finished.connect(
            self.thread.deleteLater
        )

        self.status_label.setText(
            "Идёт распределённый анализ..."
        )

        self.thread.start()

    def lock_controls(self):

        for widget in (
            self.load_button,
            self.analyze_button,
            self.export_button,
            self.save_button,
            self.rows_spin,
            self.cols_spin,
            self.brightness_slider,
            self.contrast_slider,
            self.noise_slider,
            self.reset_button
        ):
            widget.setEnabled(False)

    def unlock_controls(self):

        for widget in (
            self.load_button,
            self.rows_spin,
            self.cols_spin,
            self.brightness_slider,
            self.contrast_slider,
            self.noise_slider,
            self.reset_button
        ):
            widget.setEnabled(True)

        self.analyze_button.setEnabled(
            self.image_id is not None
        )

        result_ready = (
            self.result_image is not None
        )

        self.export_button.setEnabled(
            result_ready
        )

        self.save_button.setEnabled(
            result_ready
        )

    def analysis_finished(self):

        self.thread = None

        self.unlock_controls()

    def analysis_failed(self, message):

        self.status_label.setText(
            "Ошибка анализа"
        )

        QMessageBox.critical(
            self,
            "Ошибка анализа",
            message
        )

    def update_counts(self):

        counts = Counter(
            obj["type"]
            for obj in self.objects
        )

        for name, label in self.count_labels.items():

            label.setText(
                f"●  {name}: {counts[name]}"
            )

        self.total_label.setText(
            f"Всего: {len(self.objects)}"
        )

    def show_results(self, objects):

        try:

            self.objects = sorted(
                objects,
                key=lambda obj: (
                    obj["y"],
                    obj["x"]
                )
            )

            result_image = load_rgb(
                self.paths["processed"]
            )

            self.table.setRowCount(
                len(self.objects)
            )

            for row, obj in enumerate(
                self.objects
            ):

                values = [
                    obj["type"],
                    obj["x"],
                    obj["y"],
                    obj["radius"],
                    obj["area"],
                    obj["brightness"],
                    Path(obj["crop"]).name
                ]

                for col, value in enumerate(
                    values
                ):

                    self.table.setItem(
                        row,
                        col,
                        QTableWidgetItem(str(value)))

            self.save_table(
                self.paths["table"]
            )

            self.result_image = result_image

            self.display_image(
                self.result_image
            )

            self.update_counts()

            self.progress_bar.setValue(100)

            if self.objects:

                self.status_label.setText(
                    f"Найдено объектов: "
                    f"{len(self.objects)}"
                )

            else:

                self.status_label.setText(
                    "Космические объекты не обнаружены"
                )

        except Exception as error:

            self.clear_results()
            self.analysis_failed(str(error))

    def save_table(self, path):

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Тип",
                "X",
                "Y",
                "Радиус",
                "Площадь",
                "Яркость",
                "Кроп"
            ])

            for obj in self.objects:

                writer.writerow([
                    obj["type"],
                    obj["x"],
                    obj["y"],
                    obj["radius"],
                    obj["area"],
                    obj["brightness"],
                    obj["crop"]
                ])

    def export_table(self):

        if self.result_image is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить таблицу",
            "objects.csv",
            "CSV (*.csv)"
        )

        if not path:
            return

        try:

            self.save_table(path)

            QMessageBox.information(
                self,
                "Экспорт",
                "Таблица успешно сохранена"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Ошибка экспорта",
                str(error)
            )

    def save_result(self):

        if self.result_image is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить изображение",
            "result.png",
            "PNG (*.png)"
        )

        if not path:
            return

        try:

            shutil.copyfile(
                self.paths["processed"],
                path
            )

            QMessageBox.information(
                self,
                "Сохранение",
                "Изображение успешно сохранено"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Ошибка сохранения",
                str(error)
            )

    def closeEvent(self, event):

        if (
            self.thread is not None
            and self.thread.isRunning()
        ):

            QMessageBox.warning(
                self,
                "Анализ",
                "Дождитесь завершения анализа"
            )

            event.ignore()

        else:
            event.accept()
