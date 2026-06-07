from typing import Sequence

from core.city import City
from core.genetic_algorithm import GAParams, GAResult, ProgressCallback, run_genetic_algorithm


def solve_sequential(
        cities: Sequence[City],
        params: GAParams,
        progress_callback: ProgressCallback | None = None,
) -> GAResult:
    """Запустить последовательное решение задачи коммивояжёра."""
    return run_genetic_algorithm(cities, params, parallel=False, progress_callback=progress_callback)
