from typing import Sequence

from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from core.genetic_algorithm import GAResult
from core.metrics import calculate_efficiency, calculate_speedup


class ChartsWidget(FigureCanvas):
    """Виджет matplotlib для отображения графиков экспериментов."""

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setParent(parent)

    def _smooth_values(self, values: Sequence[float]) -> list[float]:
        """Сгладить ряд скользящим средним для более читаемого графика."""
        if len(values) < 10:
            return list(values)

        window = max(3, min(15, len(values) // 25))
        smoothed: list[float] = []

        for index in range(len(values)):
            left = max(0, index - window + 1)
            fragment = values[left: index + 1]
            smoothed.append(sum(fragment) / len(fragment))

        return smoothed

    def _set_axis_limits_with_margin(
            self,
            axes: Axes,
            values: Sequence[float],
            padding_ratio: float = 0.18,
            min_bottom: float | None = None,
    ) -> None:
        """Настроить пределы оси Y с дополнительным отступом сверху и снизу."""
        clean_values = [value for value in values if value is not None]
        if not clean_values:
            return

        minimum = min(clean_values)
        maximum = max(clean_values)

        if maximum == minimum:
            margin = max(abs(maximum) * padding_ratio, 1.0)
        else:
            margin = (maximum - minimum) * padding_ratio

        bottom = minimum - margin
        top = maximum + margin

        if min_bottom is not None:
            bottom = max(min_bottom, bottom)

        if top <= bottom:
            top = bottom + 1.0

        axes.set_ylim(bottom, top)

    def _set_robust_history_limits(self, values: list[float]) -> None:
        """Настроить пределы оси Y так, чтобы резкие выбросы не портили график."""
        clean_values = [value for value in values if value > 0]
        if len(clean_values) < 5:
            self._set_axis_limits_with_margin(self.axes, clean_values)
            return

        sorted_values = sorted(clean_values)
        low = sorted_values[max(0, int(len(sorted_values) * 0.02) - 1)]
        high = sorted_values[min(len(sorted_values) - 1, int(len(sorted_values) * 0.96))]

        if high > low:
            margin = (high - low) * 0.18
            self.axes.set_ylim(max(0, low - margin), high + margin)
        else:
            self._set_axis_limits_with_margin(self.axes, clean_values)

    def plot_history(self, result: GAResult | None) -> None:
        """Построить график изменения длины маршрута по поколениям."""
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)

        if result is None or not result.best_history:
            self.axes.set_title("Нет данных для построения графика")
            self.axes.grid(True)
            self.draw()
            return

        generations = list(range(1, len(result.best_history) + 1))
        smoothed_avg_history = self._smooth_values(result.avg_history)

        self.axes.plot(generations, result.best_history, linewidth=2.0, label="Лучший найденный маршрут")
        self.axes.plot(
            generations,
            smoothed_avg_history,
            linewidth=1.4,
            alpha=0.9,
            label="Среднее по популяции (сглажено)",
        )
        self.axes.set_title("Динамика улучшения решения")
        self.axes.set_xlabel("Поколение")
        self.axes.set_ylabel("Длина маршрута")
        self.axes.grid(True)
        self.axes.legend()
        self.axes.margins(x=0.02)

        # В начальных поколениях среднее значение может резко отличаться от
        # дальнейшей динамики, поэтому шкала выбирается по устойчивой части ряда.
        self._set_robust_history_limits(result.best_history + smoothed_avg_history)

        self.figure.tight_layout()
        self.draw()

    def plot_comparison(self, baseline: GAResult | None, parallel_results: Sequence[GAResult]) -> None:
        """Построить графики времени, ускорения и эффективности."""
        self.figure.clear()
        time_axes = self.figure.add_subplot(311)
        speedup_axes = self.figure.add_subplot(312)
        efficiency_axes = self.figure.add_subplot(313)
        self.axes = time_axes

        if baseline is None:
            time_axes.set_title("Нет данных последовательного запуска")
            self.draw()
            return

        processes = [1]
        times = [baseline.elapsed_time]
        speedups = [1.0]
        efficiencies = [1.0]

        for result in parallel_results:
            processes.append(result.processes)
            times.append(result.elapsed_time)
            speedup = calculate_speedup(baseline.elapsed_time, result.elapsed_time)
            speedups.append(speedup)
            efficiencies.append(calculate_efficiency(speedup, result.processes))

        time_axes.plot(processes, times, marker="o")
        time_axes.set_title("Время выполнения")
        time_axes.set_ylabel("Время, с")
        time_axes.grid(True)
        time_axes.margins(x=0.06)
        self._set_axis_limits_with_margin(time_axes, times, padding_ratio=0.22)

        speedup_axes.plot(processes, speedups, marker="o")
        speedup_axes.set_title("Ускорение")
        speedup_axes.set_ylabel("S(p)")
        speedup_axes.grid(True)
        speedup_axes.margins(x=0.06)
        self._set_axis_limits_with_margin(speedup_axes, speedups, padding_ratio=0.22)

        efficiency_axes.plot(processes, efficiencies, marker="o")
        efficiency_axes.set_title("Эффективность")
        efficiency_axes.set_xlabel("Число процессов")
        efficiency_axes.set_ylabel("E(p)")
        efficiency_axes.grid(True)
        efficiency_axes.margins(x=0.06)
        self._set_axis_limits_with_margin(efficiency_axes, efficiencies, padding_ratio=0.22, min_bottom=0.0)

        self.figure.tight_layout()
        self.draw()
