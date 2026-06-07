import csv
from pathlib import Path
from typing import Iterable

from core.genetic_algorithm import GAResult
from core.metrics import calculate_efficiency, calculate_speedup


def export_results_to_csv(path: str | Path, baseline: GAResult, results: Iterable[GAResult]) -> None:
    """Сохранить результаты экспериментов в CSV-файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(
            [
                "Режим",
                "Процессы",
                "Города",
                "Популяция",
                "Поколения",
                "Время, с",
                "Длина маршрута",
                "Ускорение",
                "Эффективность",
            ]
        )

        writer.writerow(
            [
                baseline.mode,
                baseline.processes,
                baseline.city_count,
                baseline.population_size,
                baseline.generations,
                f"{baseline.elapsed_time:.6f}",
                f"{baseline.best_distance:.6f}",
                "1.000000",
                "1.000000",
            ]
        )

        for result in results:
            speedup = calculate_speedup(baseline.elapsed_time, result.elapsed_time)
            efficiency = calculate_efficiency(speedup, result.processes)
            writer.writerow(
                [
                    result.mode,
                    result.processes,
                    result.city_count,
                    result.population_size,
                    result.generations,
                    f"{result.elapsed_time:.6f}",
                    f"{result.best_distance:.6f}",
                    f"{speedup:.6f}",
                    f"{efficiency:.6f}",
                ]
            )
