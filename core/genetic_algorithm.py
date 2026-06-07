import concurrent.futures
import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Sequence

from core.city import City
from core.tsp import DistanceMatrix, Route, build_distance_matrix, route_length


@dataclass
class GAParams:
    """Параметры генетического алгоритма."""

    population_size: int = 200
    generations: int = 200
    mutation_rate: float = 0.05
    elite_size: int = 5
    tournament_size: int = 3
    seed: int = 42
    processes: int = 2


@dataclass
class GAResult:
    """Результат выполнения генетического алгоритма."""

    mode: str
    processes: int
    best_route: Route
    best_distance: float
    best_history: List[float] = field(default_factory=list)
    avg_history: List[float] = field(default_factory=list)
    elapsed_time: float = 0.0
    city_count: int = 0
    population_size: int = 0
    generations: int = 0


ProgressCallback = Callable[[int, float, float], None]


def _create_initial_population(city_count: int, population_size: int, rng: random.Random) -> List[Route]:
    """Создать начальную популяцию случайных маршрутов."""
    base_route = list(range(city_count))
    population: List[Route] = []

    for _ in range(population_size):
        route = base_route[:]
        rng.shuffle(route)
        population.append(route)

    return population


def _nearest_neighbor_route(distance_matrix: DistanceMatrix, start_city: int) -> Route:
    """Построить маршрут жадным методом ближайшего соседа."""
    city_count = len(distance_matrix)
    visited = [False] * city_count
    route = [start_city]
    visited[start_city] = True
    current_city = start_city

    for _ in range(city_count - 1):
        next_city = -1
        best_distance = float("inf")

        for candidate in range(city_count):
            if not visited[candidate] and distance_matrix[current_city][candidate] < best_distance:
                next_city = candidate
                best_distance = distance_matrix[current_city][candidate]

        route.append(next_city)
        visited[next_city] = True
        current_city = next_city

    return route


def _inject_heuristic_routes(population: List[Route], distance_matrix: DistanceMatrix, rng: random.Random) -> None:
    """Добавить в начальную популяцию несколько эвристических маршрутов.

    Эвристические маршруты улучшают качество стартовой популяции, но их число
    ограничено, чтобы не увеличивать время запуска эксперимента слишком сильно.
    """
    if not population:
        return

    city_count = len(distance_matrix)
    heuristic_count = min(4, max(1, len(population) // 20), city_count)
    chosen_starts = rng.sample(range(city_count), heuristic_count)

    for population_index, start_city in enumerate(chosen_starts):
        population[population_index] = _nearest_neighbor_route(distance_matrix, start_city)


def _tournament_selection(
        population: Sequence[Route],
        distances: Sequence[float],
        tournament_size: int,
        rng: random.Random,
) -> Route:
    """Выбрать родителя с помощью турнирного отбора."""
    best_index = rng.randrange(len(population))

    for _ in range(max(1, tournament_size) - 1):
        candidate_index = rng.randrange(len(population))
        if distances[candidate_index] < distances[best_index]:
            best_index = candidate_index

    return list(population[best_index])


def _ordered_crossover(parent_a: Route, parent_b: Route, rng: random.Random) -> Route:
    """Выполнить упорядоченное скрещивание маршрутов.

    Метод сохраняет корректность маршрута: каждый город встречается ровно один раз.
    """
    size = len(parent_a)
    start = rng.randrange(size)
    end = rng.randrange(size)
    if start > end:
        start, end = end, start

    child: List[int | None] = [None] * size
    child[start: end + 1] = parent_a[start: end + 1]

    used = set(city for city in child if city is not None)
    insert_position = (end + 1) % size

    for city in parent_b:
        if city in used:
            continue
        child[insert_position] = city
        used.add(city)
        insert_position = (insert_position + 1) % size

    return [int(city) for city in child]


def _mutate(route: Route, mutation_rate: float, rng: random.Random) -> None:
    """Выполнить мутацию маршрута.

    Для TSP полезны две простые мутации: обмен двух городов и инверсия участка.
    """
    if rng.random() >= mutation_rate or len(route) < 2:
        return

    if rng.random() < 0.5:
        first, second = rng.sample(range(len(route)), 2)
        route[first], route[second] = route[second], route[first]
        return

    start, end = sorted(rng.sample(range(len(route)), 2))
    route[start: end + 1] = reversed(route[start: end + 1])


def _two_opt_improve(route: Route, distance_matrix: DistanceMatrix, max_swaps: int = 8) -> Route:
    """Локально улучшить маршрут ограниченным числом 2-opt обменов."""
    best_route = list(route)
    size = len(best_route)
    swaps_done = 0

    for i in range(size - 1):
        if swaps_done >= max_swaps:
            break

        for j in range(i + 2, size):
            if i == 0 and j == size - 1:
                continue

            a = best_route[i]
            b = best_route[(i + 1) % size]
            c = best_route[j]
            d = best_route[(j + 1) % size]

            old_edges = distance_matrix[a][b] + distance_matrix[c][d]
            new_edges = distance_matrix[a][c] + distance_matrix[b][d]

            if new_edges + 1e-9 < old_edges:
                best_route[i + 1: j + 1] = reversed(best_route[i + 1: j + 1])
                swaps_done += 1
                break

    return best_route


def _evaluate_population_sequential(population: Sequence[Route], distance_matrix: DistanceMatrix) -> List[float]:
    """Вычислить длины маршрутов последовательно."""
    return [route_length(route, distance_matrix) for route in population]


def _validate_params(cities: Sequence[City], params: GAParams) -> None:
    """Проверить корректность параметров перед запуском алгоритма."""
    if len(cities) < 2:
        raise ValueError("Для задачи коммивояжёра требуется не менее двух городов.")
    if params.population_size < 2:
        raise ValueError("Размер популяции должен быть не меньше двух.")
    if params.generations < 1:
        raise ValueError("Количество поколений должно быть положительным.")
    if not 0 <= params.mutation_rate <= 1:
        raise ValueError("Вероятность мутации должна быть в диапазоне от 0 до 1.")
    if params.elite_size < 0:
        raise ValueError("Размер элиты не может быть отрицательным.")
    if params.elite_size >= params.population_size:
        raise ValueError("Размер элиты должен быть меньше размера популяции.")


def _run_single_population_ga(
        cities: Sequence[City],
        params: GAParams,
        mode: str,
        processes: int,
        progress_callback: ProgressCallback | None = None,
        apply_local_search: bool = True,
) -> GAResult:
    """Выполнить генетический алгоритм в одном процессе для одной популяции."""
    rng = random.Random(params.seed)
    distance_matrix = build_distance_matrix(cities)
    population = _create_initial_population(len(cities), params.population_size, rng)
    _inject_heuristic_routes(population, distance_matrix, rng)

    best_route: Route = []
    best_distance = float("inf")
    best_history: List[float] = []
    avg_history: List[float] = []

    started_at = time.perf_counter()

    for generation in range(1, params.generations + 1):
        distances = _evaluate_population_sequential(population, distance_matrix)

        generation_best_index = min(range(len(distances)), key=distances.__getitem__)
        generation_best_distance = distances[generation_best_index]
        generation_avg_distance = sum(distances) / len(distances)

        if generation_best_distance < best_distance:
            best_distance = generation_best_distance
            best_route = list(population[generation_best_index])

        best_history.append(best_distance)
        avg_history.append(generation_avg_distance)

        if progress_callback is not None:
            progress_callback(generation, best_distance, generation_avg_distance)

        if generation == params.generations:
            break

        sorted_indices = sorted(range(len(distances)), key=distances.__getitem__)
        elite_count = min(params.elite_size, params.population_size)
        new_population = [list(population[index]) for index in sorted_indices[:elite_count]]

        while len(new_population) < params.population_size:
            parent_a = _tournament_selection(population, distances, params.tournament_size, rng)
            parent_b = _tournament_selection(population, distances, params.tournament_size, rng)
            child = _ordered_crossover(parent_a, parent_b, rng)
            _mutate(child, params.mutation_rate, rng)
            new_population.append(child)

        population = new_population

    if apply_local_search and best_route:
        improved_route = _two_opt_improve(best_route, distance_matrix)
        improved_distance = route_length(improved_route, distance_matrix)
        if improved_distance < best_distance:
            best_route = improved_route
            best_distance = improved_distance
            if best_history:
                best_history[-1] = best_distance

    elapsed_time = time.perf_counter() - started_at

    return GAResult(
        mode=mode,
        processes=processes,
        best_route=best_route,
        best_distance=best_distance,
        best_history=best_history,
        avg_history=avg_history,
        elapsed_time=elapsed_time,
        city_count=len(cities),
        population_size=params.population_size,
        generations=params.generations,
    )


def _make_island_params(base_params: GAParams, island_index: int, island_population: int) -> GAParams:
    """Создать параметры отдельного острова параллельного алгоритма."""
    island_params = GAParams(**vars(base_params))
    island_params.population_size = island_population
    island_params.elite_size = min(base_params.elite_size, max(1, island_population // 10))
    island_params.seed = base_params.seed + 1009 * (island_index + 1)
    island_params.processes = 1
    return island_params


def _run_island_worker(cities: Sequence[City], params: GAParams, island_index: int) -> GAResult:
    """Запустить один остров генетического алгоритма в дочернем процессе."""
    return _run_single_population_ga(
        cities,
        params,
        mode=f"Остров {island_index + 1}",
        processes=1,
        progress_callback=None,
        apply_local_search=False,
    )


def _split_population_size(population_size: int, process_count: int) -> List[int]:
    """Распределить общий размер популяции между островами."""
    process_count = max(1, min(process_count, population_size // 2))
    base_size = population_size // process_count
    remainder = population_size % process_count

    sizes = []
    for index in range(process_count):
        sizes.append(base_size + (1 if index < remainder else 0))

    return sizes


def _combine_histories(results: Sequence[GAResult], generations: int) -> tuple[List[float], List[float]]:
    """Объединить истории нескольких островов для отображения на графике."""
    best_history: List[float] = []
    avg_history: List[float] = []

    for generation_index in range(generations):
        generation_bests = [result.best_history[generation_index] for result in results]
        generation_avgs = [result.avg_history[generation_index] for result in results]
        best_history.append(min(generation_bests))
        avg_history.append(sum(generation_avgs) / len(generation_avgs))

    return best_history, avg_history


def _run_parallel_island_ga(
        cities: Sequence[City],
        params: GAParams,
        progress_callback: ProgressCallback | None = None,
) -> GAResult:
    """Выполнить параллельную версию в виде островной модели.

    В отличие от отправки маршрутов в процессы на каждом поколении, островная
    модель запускает несколько независимых подпопуляций. Это резко снижает
    накладные расходы multiprocessing и лучше демонстрирует ускорение в Python.
    """
    started_at = time.perf_counter()
    population_sizes = _split_population_size(params.population_size, max(1, params.processes))
    process_count = len(population_sizes)

    island_params = [
        _make_island_params(params, island_index, island_population)
        for island_index, island_population in enumerate(population_sizes)
    ]

    completed_results: List[GAResult] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=process_count) as executor:
        future_to_index = {
            executor.submit(_run_island_worker, list(cities), island_params[index], index): index
            for index in range(process_count)
        }

        for completed_count, future in enumerate(concurrent.futures.as_completed(future_to_index), start=1):
            result = future.result()
            completed_results.append(result)

            if progress_callback is not None:
                generation_progress = max(1, int(params.generations * completed_count / process_count))
                current_best = min(completed_results, key=lambda item: item.best_distance)
                current_avg = sum(item.best_distance for item in completed_results) / len(completed_results)
                progress_callback(generation_progress, current_best.best_distance, current_avg)

    completed_results.sort(key=lambda item: item.best_distance)
    best_result = completed_results[0]
    best_history, avg_history = _combine_histories(completed_results, params.generations)

    distance_matrix = build_distance_matrix(cities)
    best_route = list(best_result.best_route)
    best_distance = best_result.best_distance

    improved_route = _two_opt_improve(best_route, distance_matrix)
    improved_distance = route_length(improved_route, distance_matrix)
    if improved_distance < best_distance:
        best_route = improved_route
        best_distance = improved_distance
        if best_history:
            best_history[-1] = best_distance

    elapsed_time = time.perf_counter() - started_at

    return GAResult(
        mode="Параллельный",
        processes=process_count,
        best_route=best_route,
        best_distance=best_distance,
        best_history=best_history,
        avg_history=avg_history,
        elapsed_time=elapsed_time,
        city_count=len(cities),
        population_size=params.population_size,
        generations=params.generations,
    )


def run_genetic_algorithm(
        cities: Sequence[City],
        params: GAParams,
        parallel: bool = False,
        progress_callback: ProgressCallback | None = None,
) -> GAResult:
    """Запустить последовательную или параллельную версию генетического алгоритма."""
    _validate_params(cities, params)

    if parallel and params.processes > 1:
        return _run_parallel_island_ga(cities, params, progress_callback)

    return _run_single_population_ga(
        cities,
        params,
        mode="Последовательный" if not parallel else "Параллельный",
        processes=1,
        progress_callback=progress_callback,
        apply_local_search=True,
    )
