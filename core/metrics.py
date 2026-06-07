def calculate_speedup(sequential_time: float, parallel_time: float) -> float:
    """Рассчитать ускорение параллельной реализации."""
    if parallel_time <= 0:
        return 0.0
    return sequential_time / parallel_time


def calculate_efficiency(speedup: float, process_count: int) -> float:
    """Рассчитать эффективность использования процессов."""
    if process_count <= 0:
        return 0.0
    return speedup / process_count
