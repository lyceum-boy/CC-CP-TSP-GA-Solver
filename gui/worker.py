from typing import Sequence

from PyQt6.QtCore import QThread, pyqtSignal

from core.city import City
from core.genetic_algorithm import GAParams, GAResult
from core.parallel_solver import solve_parallel
from core.sequential_solver import solve_sequential


class ExperimentWorker(QThread):
    """Фоновый поток PyQt для запуска длительных вычислений без зависания окна."""

    progress = pyqtSignal(int, float, float, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
            self,
            cities: Sequence[City],
            params: GAParams,
            mode: str,
            process_list: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.cities = list(cities)
        self.params = params
        self.mode = mode
        self.process_list = list(process_list or [])

    def run(self) -> None:
        """Запустить выбранный режим вычислений."""
        try:
            if self.mode == "sequential":
                result = solve_sequential(self.cities, self.params, self._make_callback("Последовательный"))
                self.finished.emit({"mode": self.mode, "result": result})
                return

            if self.mode == "parallel":
                result = solve_parallel(self.cities, self.params, self._make_callback("Параллельный"))
                self.finished.emit({"mode": self.mode, "result": result})
                return

            if self.mode == "compare":
                baseline_params = GAParams(**vars(self.params))
                baseline_params.processes = 1
                baseline = solve_sequential(
                    self.cities,
                    baseline_params,
                    self._make_callback("1 процесс"),
                )

                parallel_results: list[GAResult] = []
                for process_count in self.process_list:
                    if process_count <= 1:
                        continue
                    parallel_params = GAParams(**vars(self.params))
                    parallel_params.processes = process_count
                    parallel_results.append(
                        solve_parallel(
                            self.cities,
                            parallel_params,
                            self._make_callback(f"{process_count} процессов"),
                        )
                    )

                self.finished.emit(
                    {"mode": self.mode, "baseline": baseline, "parallel_results": parallel_results}
                )
                return

            raise ValueError(f"Неизвестный режим запуска: {self.mode}")
        except Exception as exc:  # pragma: no cover - сообщение важно показать пользователю.
            self.failed.emit(str(exc))

    def _make_callback(self, label: str):
        """Создать функцию обратного вызова для передачи прогресса в интерфейс."""

        def callback(generation: int, best_distance: float, avg_distance: float) -> None:
            self.progress.emit(generation, best_distance, avg_distance, label)

        return callback
