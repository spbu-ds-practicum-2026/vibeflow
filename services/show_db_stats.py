import sqlite3

from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "data" / "interstellar.db"

REPORT_PATH = BASE_DIR / "database_report.xlsx"

def create_sheet(workbook, connection, title, query):

    sheet = workbook.create_sheet(title)

    cursor = connection.execute(query)

    columns = [
        column[0]
        for column in cursor.description
    ]

    sheet.append(columns)

    for row in cursor:
        sheet.append(row)

    for cell in sheet[1]:

        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            fill_type="solid",
            fgColor="305496"
        )

    for column in sheet.columns:

        width = max(
            len(str(cell.value))
            if cell.value is not None else 0
            for cell in column
        )

        letter = get_column_letter(
            column[0].column
        )

        sheet.column_dimensions[letter].width = min(
            width + 3, 70
        )

    sheet.freeze_panes = "A2"

    sheet.auto_filter.ref = sheet.dimensions

def main():

    if not DB_PATH.exists():
        print("База данных не найдена")
        return

    connection = sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )

    workbook = Workbook()

    workbook.remove(workbook.active)

    try:

        connection.execute("BEGIN")

        create_sheet(
            workbook,
            connection,
            "Изображения",
            "SELECT * FROM images"
        )

        create_sheet(
            workbook,
            connection,
            "Анализы",
            "SELECT * FROM jobs"
        )

        create_sheet(
            workbook,
            connection,
            "Задания",
            "SELECT * FROM tasks"
        )

        create_sheet(
            workbook,
            connection,
            "Статистика Workers",
            """
            SELECT worker_id,
                   COUNT(*) AS completed_tasks
            FROM tasks
            WHERE status = 'COMPLETED'
            GROUP BY worker_id
            """
        )

        create_sheet(
            workbook,
            connection,
            "Типы заданий",
            """
            SELECT kind,
                   status,
                   COUNT(*) AS count
            FROM tasks
            GROUP BY kind, status
            """
        )

        create_sheet(
            workbook,
            connection,
            "Последний анализ",
            """
            SELECT worker_id,
                   kind,
                   COUNT(*) AS completed_tasks
            FROM tasks
            WHERE status = 'COMPLETED'
              AND job_id = (
                  SELECT job_id
                  FROM jobs
                  ORDER BY rowid DESC
                  LIMIT 1
              )
            GROUP BY worker_id, kind
            """
        )

    finally:
        connection.close()

    workbook.save(REPORT_PATH)

    print("Отчёт успешно сформирован:")
    print(REPORT_PATH)

if __name__ == "__main__":
    main()
