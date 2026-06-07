import csv
import os
from pathlib import Path
from typing import List

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QFileDialog,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.city import City
from core.genetic_algorithm import GAParams, GAResult
from core.metrics import calculate_efficiency, calculate_speedup
from core.tsp import generate_cities
from gui.charts_widget import ChartsWidget
from gui.route_canvas import RouteCanvas
from gui.worker import ExperimentWorker


class MainWindow(QMainWindow):
    """Главное окно исследовательского приложения."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Генетический алгоритм для задачи коммивояжёра")
        self.resize(1200, 780)

        self.cities: List[City] = []
        self.last_result: GAResult | None = None
        self.baseline_result: GAResult | None = None
        self.parallel_results: list[GAResult] = []
        self.worker: ExperimentWorker | None = None
        self.max_process_count = max(1, os.cpu_count() or 1)
        self.process_checkboxes: list[QCheckBox] = []

        self._init_widgets()
        self._connect_signals()
        self._generate_cities()

    def _init_widgets(self) -> None:
        """Создать и расположить элементы интерфейса."""
        central_widget = QWidget()
        root_layout = QHBoxLayout(central_widget)

        left_panel = QVBoxLayout()
        left_panel.addWidget(self._create_problem_group())
        left_panel.addWidget(self._create_algorithm_group())
        left_panel.addWidget(self._create_run_group())
        left_panel.addStretch()

        self.tabs = QTabWidget()
        self.route_canvas = RouteCanvas()
        self.history_chart = ChartsWidget()
        self.comparison_chart = ChartsWidget()
        self.tabs.addTab(self.route_canvas, "Маршрут")
        self.tabs.addTab(self.history_chart, "Динамика решения")
        self.tabs.addTab(self.comparison_chart, "Сравнение")

        right_panel = QVBoxLayout()
        right_panel.addWidget(self.tabs, stretch=3)
        right_panel.addWidget(self._create_results_table(), stretch=1)

        root_layout.addLayout(left_panel, stretch=0)
        root_layout.addLayout(right_panel, stretch=1)
        self.setCentralWidget(central_widget)

    def _create_problem_group(self) -> QGroupBox:
        """Создать группу параметров задачи."""
        group = QGroupBox("Параметры задачи")
        layout = QFormLayout(group)

        self.city_count_spin = QSpinBox()
        self.city_count_spin.setRange(5, 1000)
        self.city_count_spin.setValue(80)

        self.area_size_spin = QSpinBox()
        self.area_size_spin.setRange(100, 10000)
        self.area_size_spin.setValue(1000)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1_000_000)
        self.seed_spin.setValue(42)

        self.generate_button = QPushButton("Сгенерировать города")

        layout.addRow("Количество городов:", self.city_count_spin)
        layout.addRow("Размер области:", self.area_size_spin)
        layout.addRow("Seed:", self.seed_spin)
        layout.addRow(self.generate_button)
        return group

    def _create_algorithm_group(self) -> QGroupBox:
        """Создать группу параметров генетического алгоритма."""
        group = QGroupBox("Параметры генетического алгоритма")
        layout = QFormLayout(group)

        self.population_spin = QSpinBox()
        self.population_spin.setRange(10, 10000)
        self.population_spin.setValue(400)

        self.generations_spin = QSpinBox()
        self.generations_spin.setRange(1, 5000)
        self.generations_spin.setValue(250)

        self.mutation_spin = QDoubleSpinBox()
        self.mutation_spin.setRange(0.0, 1.0)
        self.mutation_spin.setSingleStep(0.01)
        self.mutation_spin.setDecimals(3)
        self.mutation_spin.setValue(0.05)

        self.elite_spin = QSpinBox()
        self.elite_spin.setRange(0, 1000)
        self.elite_spin.setValue(5)

        self.process_spin = QSpinBox()
        self.process_spin.setRange(1, self.max_process_count)
        self.process_spin.setValue(min(4, self.max_process_count))

        self.process_checkboxes = []
        process_widget = QWidget()
        process_layout = QVBoxLayout(process_widget)
        process_layout.setContentsMargins(0, 0, 0, 0)
        process_grid = QGridLayout()
        process_grid.setContentsMargins(0, 0, 0, 0)
        process_grid.setHorizontalSpacing(8)
        process_grid.setVerticalSpacing(2)

        for process_count in range(1, self.max_process_count + 1):
            checkbox = QCheckBox(str(process_count))
            checkbox.setChecked(process_count in {1, 2, 4})
            self.process_checkboxes.append(checkbox)
            row = (process_count - 1) // 6
            column = (process_count - 1) % 6
            process_grid.addWidget(checkbox, row, column)

        process_buttons_layout = QHBoxLayout()
        process_buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.select_all_processes_button = QPushButton("Выбрать все")
        self.reset_processes_button = QPushButton("Сброс")
        process_buttons_layout.addWidget(self.select_all_processes_button)
        process_buttons_layout.addWidget(self.reset_processes_button)

        process_layout.addLayout(process_grid)
        process_layout.addLayout(process_buttons_layout)

        layout.addRow("Размер популяции:", self.population_spin)
        layout.addRow("Количество поколений:", self.generations_spin)
        layout.addRow("Вероятность мутации:", self.mutation_spin)
        layout.addRow("Элитные индивидуумы:", self.elite_spin)
        layout.addRow("Процессы для запуска:", self.process_spin)
        layout.addRow("Процессы для сравнения:", process_widget)
        return group

    def _create_run_group(self) -> QGroupBox:
        """Создать группу кнопок запуска."""
        group = QGroupBox("Запуск экспериментов")
        layout = QVBoxLayout(group)

        self.run_sequential_button = QPushButton("Запустить последовательную версию")
        self.run_parallel_button = QPushButton("Запустить параллельную версию")
        self.compare_button = QPushButton("Запустить сравнение")
        self.clear_table_button = QPushButton("Очистить таблицу")
        self.export_csv_button = QPushButton("Экспорт результатов в CSV")
        self.export_graphs_button = QPushButton("Экспорт графиков")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.status_label = QLabel("Готово")
        self.status_label.setWordWrap(True)

        layout.addWidget(self.run_sequential_button)
        layout.addWidget(self.run_parallel_button)
        layout.addWidget(self.compare_button)
        layout.addWidget(self.clear_table_button)
        layout.addWidget(self.export_csv_button)
        layout.addWidget(self.export_graphs_button)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        return group

    def _create_results_table(self) -> QTableWidget:
        """Создать таблицу результатов запусков."""
        self.results_table = QTableWidget(0, 7)
        self.results_table.setHorizontalHeaderLabels(
            [
                "Режим",
                "Процессы",
                "Города",
                "Время, с",
                "Длина маршрута",
                "Ускорение",
                "Эффективность",
            ]
        )
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.results_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        return self.results_table

    def _connect_signals(self) -> None:
        """Связать сигналы элементов интерфейса с обработчиками."""
        self.generate_button.clicked.connect(self._generate_cities)
        self.run_sequential_button.clicked.connect(lambda: self._start_worker("sequential"))
        self.run_parallel_button.clicked.connect(lambda: self._start_worker("parallel"))
        self.compare_button.clicked.connect(lambda: self._start_worker("compare"))
        self.clear_table_button.clicked.connect(lambda: self.results_table.setRowCount(0))
        self.export_csv_button.clicked.connect(self._export_results_to_csv)
        self.export_graphs_button.clicked.connect(self._export_graphs)
        self.select_all_processes_button.clicked.connect(self._select_all_processes)
        self.reset_processes_button.clicked.connect(self._reset_processes)

    def _generate_cities(self) -> None:
        """Сгенерировать новый набор городов."""
        self.cities = generate_cities(
            self.city_count_spin.value(),
            self.area_size_spin.value(),
            self.seed_spin.value(),
        )
        self.last_result = None
        self.baseline_result = None
        self.parallel_results = []
        self.route_canvas.draw_route(self.cities, title="Сгенерированный набор городов")
        self.history_chart.plot_history(None)
        self.comparison_chart.plot_comparison(None, [])
        self.status_label.setText("Города сгенерированы")

    def _collect_params(self) -> GAParams:
        """Считать параметры генетического алгоритма из интерфейса."""
        return GAParams(
            population_size=self.population_spin.value(),
            generations=self.generations_spin.value(),
            mutation_rate=self.mutation_spin.value(),
            elite_size=self.elite_spin.value(),
            seed=self.seed_spin.value(),
            processes=self.process_spin.value(),
        )

    def _select_all_processes(self) -> None:
        """Выбрать все варианты числа процессов для сравнительного эксперимента."""
        for checkbox in self.process_checkboxes:
            checkbox.setChecked(True)

    def _reset_processes(self) -> None:
        """Сбросить выбор процессов к базовому набору 1, 2 и 4."""
        default_values = {1, 2, 4}
        for index, checkbox in enumerate(self.process_checkboxes, start=1):
            checkbox.setChecked(index in default_values and index <= self.max_process_count)

    def _parse_process_list(self) -> list[int]:
        """Считать отмеченные чекбоксы числа процессов для сравнения."""
        process_counts = [
            index
            for index, checkbox in enumerate(self.process_checkboxes, start=1)
            if checkbox.isChecked()
        ]

        if 1 not in process_counts:
            process_counts.insert(0, 1)

        return sorted(set(process_counts))

    def _start_worker(self, mode: str) -> None:
        """Запустить выбранный эксперимент в фоновом потоке."""
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(self, "Выполнение", "Эксперимент уже выполняется.")
            return

        try:
            params = self._collect_params()
            process_list = self._parse_process_list() if mode == "compare" else []
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка параметров", str(exc))
            return

        self._set_controls_enabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Выполнение эксперимента...")

        self.worker = ExperimentWorker(self.cities, params, mode, process_list)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_progress(self, generation: int, best_distance: float, avg_distance: float, label: str) -> None:
        """Обновить индикатор прогресса."""
        total_generations = max(1, self.generations_spin.value())
        progress = int(generation / total_generations * 100)
        self.progress_bar.setValue(min(100, progress))
        self.status_label.setText(
            f"{label}: поколение {generation}, лучший маршрут {best_distance:.2f}, "
            f"среднее {avg_distance:.2f}"
        )

    def _on_finished(self, payload: object) -> None:
        """Обработать результат выполнения эксперимента."""
        self._set_controls_enabled(True)
        self.progress_bar.setValue(100)

        data = dict(payload)
        mode = data.get("mode")

        if mode in {"sequential", "parallel"}:
            result: GAResult = data["result"]
            self.last_result = result
            self._add_result_row(result)
            self.route_canvas.draw_route(self.cities, result.best_route, result.mode, result.best_distance)
            self.history_chart.plot_history(result)
            self.tabs.setCurrentWidget(self.route_canvas)
            self.status_label.setText(f"Готово: {result.mode}, время {result.elapsed_time:.3f} с")
            return

        if mode == "compare":
            self.baseline_result = data["baseline"]
            self.parallel_results = data["parallel_results"]
            all_results = [self.baseline_result] + self.parallel_results
            self.last_result = min(all_results, key=lambda result: result.best_distance)

            self._add_result_row(self.baseline_result)
            for result in self.parallel_results:
                self._add_result_row(result, self.baseline_result)

            self.route_canvas.draw_route(
                self.cities,
                self.last_result.best_route,
                "Лучший маршрут по результатам сравнения",
                self.last_result.best_distance,
            )
            self.history_chart.plot_history(self.last_result)
            self.comparison_chart.plot_comparison(self.baseline_result, self.parallel_results)
            self.tabs.setCurrentWidget(self.comparison_chart)
            self.status_label.setText("Сравнительный эксперимент завершён")

    def _on_failed(self, message: str) -> None:
        """Показать сообщение об ошибке."""
        self._set_controls_enabled(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Ошибка выполнения")
        QMessageBox.critical(self, "Ошибка", message)

    def _add_result_row(self, result: GAResult, baseline: GAResult | None = None) -> None:
        """Добавить строку результата в таблицу."""
        row = self.results_table.rowCount()
        self.results_table.insertRow(row)

        if baseline is None or result.mode == "Последовательный":
            speedup_text = "1.000"
            efficiency_text = "1.000"
        else:
            speedup = calculate_speedup(baseline.elapsed_time, result.elapsed_time)
            efficiency = calculate_efficiency(speedup, result.processes)
            speedup_text = f"{speedup:.3f}"
            efficiency_text = f"{efficiency:.3f}"

        values = [
            result.mode,
            str(result.processes),
            str(result.city_count),
            f"{result.elapsed_time:.3f}",
            f"{result.best_distance:.2f}",
            speedup_text,
            efficiency_text,
        ]

        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.results_table.setItem(row, column, item)

        self.results_table.resizeColumnsToContents()

    def _export_results_to_csv(self) -> None:
        """Экспортировать таблицу результатов в CSV-файл."""
        if self.results_table.rowCount() == 0:
            QMessageBox.information(self, "Экспорт результатов", "Таблица результатов пуста.")
            return

        file_name, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить результаты эксперимента",
            "results.csv",
            "CSV files (*.csv);;All files (*.*)",
        )
        if not file_name:
            return

        if not file_name.lower().endswith(".csv"):
            file_name += ".csv"

        try:
            with open(file_name, "w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.writer(csv_file, delimiter=";")
                headers = [
                    self.results_table.horizontalHeaderItem(column).text()
                    for column in range(self.results_table.columnCount())
                ]
                writer.writerow(headers)

                for row in range(self.results_table.rowCount()):
                    row_values = []
                    for column in range(self.results_table.columnCount()):
                        item = self.results_table.item(row, column)
                        row_values.append(item.text() if item is not None else "")
                    writer.writerow(row_values)

            self.status_label.setText(f"Результаты экспортированы: {file_name}")
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _export_graphs(self) -> None:
        """Экспортировать основные графики приложения в изображения PNG."""
        directory = QFileDialog.getExistingDirectory(self, "Выбрать папку для сохранения графиков")
        if not directory:
            return

        output_dir = Path(directory)
        figures = [
            ("route.png", self.route_canvas.figure),
            ("history.png", self.history_chart.figure),
            ("comparison.png", self.comparison_chart.figure),
        ]

        try:
            for file_name, figure in figures:
                figure.savefig(output_dir / file_name, dpi=300, bbox_inches="tight")

            self.status_label.setText(f"Графики экспортированы в папку: {output_dir}")
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _set_controls_enabled(self, enabled: bool) -> None:
        """Включить или выключить элементы управления на время вычислений."""
        for widget in [
                          self.generate_button,
                          self.run_sequential_button,
                          self.run_parallel_button,
                          self.compare_button,
                          self.clear_table_button,
                          self.export_csv_button,
                          self.export_graphs_button,
                          self.city_count_spin,
                          self.area_size_spin,
                          self.seed_spin,
                          self.population_spin,
                          self.generations_spin,
                          self.mutation_spin,
                          self.elite_spin,
                          self.process_spin,
                          self.select_all_processes_button,
                          self.reset_processes_button,
                      ] + self.process_checkboxes:
            widget.setEnabled(enabled)
