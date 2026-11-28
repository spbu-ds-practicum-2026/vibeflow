import sys

from PyQt6.QtWidgets import (
    QApplication,
    QMessageBox
)

from client.interface import AstroAnalyzer

from master.master import initialize

def main():

    app = QApplication(sys.argv)

    try:

        initialize()

    except Exception as error:

        QMessageBox.critical(
            None,
            "Ошибка запуска Interstellar",
            str(error)
        )

        return 1

    window = AstroAnalyzer()

    window.show()

    return app.exec()

if __name__ == "__main__":
    sys.exit(main())
