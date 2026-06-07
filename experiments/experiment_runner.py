from typing import Iterable

from core.genetic_algorithm import GAParams, GAResult
from core.parallel_solver import solve_parallel
from core.sequential_solver import solve_sequential
from core.tsp import generate_cities


def run_process_count_experiment(
        city_count: int,
        area_size: int,
        params: GAParams,
        process_counts: Iterable[int],
) -> tuple[GAResult, list[GAResult]]:
    """Запустить серию экспериментов для разных чисел процессов без GUI."""
    cities = generate_cities(city_count, area_size, params.seed)

    sequential_params = GAParams(**vars(params))
    sequential_params.processes = 1
    baseline = solve_sequential(cities, sequential_params)

    parallel_results: list[GAResult] = []
    for process_count in sorted(set(process_counts)):
        if process_count <= 1:
            continue
        parallel_params = GAParams(**vars(params))
        parallel_params.processes = process_count
        parallel_results.append(solve_parallel(cities, parallel_params))

    return baseline, parallel_results
