import math
import random
from typing import List, Sequence

from core.city import City

DistanceMatrix = List[List[float]]
Route = List[int]


def generate_cities(count: int, area_size: int, seed: int | None = None) -> List[City]:
    """Сгенерировать список городов в квадратной области area_size x area_size."""
    if count < 2:
        raise ValueError("Количество городов должно быть не меньше двух.")
    if area_size <= 0:
        raise ValueError("Размер области должен быть положительным.")

    rng = random.Random(seed)
    return [City(rng.uniform(0, area_size), rng.uniform(0, area_size)) for _ in range(count)]


def build_distance_matrix(cities: Sequence[City]) -> DistanceMatrix:
    """Построить матрицу евклидовых расстояний между городами."""
    size = len(cities)
    matrix: DistanceMatrix = [[0.0 for _ in range(size)] for _ in range(size)]

    for i in range(size):
        for j in range(i + 1, size):
            distance = math.hypot(cities[i].x - cities[j].x, cities[i].y - cities[j].y)
            matrix[i][j] = distance
            matrix[j][i] = distance

    return matrix


def route_length(route: Sequence[int], distance_matrix: DistanceMatrix) -> float:
    """Вычислить длину замкнутого маршрута коммивояжёра."""
    if not route:
        return 0.0

    total = 0.0
    for index in range(len(route)):
        current_city = route[index]
        next_city = route[(index + 1) % len(route)]
        total += distance_matrix[current_city][next_city]
    return total
