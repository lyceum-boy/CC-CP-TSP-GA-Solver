from textwrap import wrap
from typing import Sequence

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from core.city import City


class RouteCanvas(FigureCanvas):
    """Виджет matplotlib для отображения городов и найденного маршрута."""

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(6, 5))
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setParent(parent)

    def _annotation_step(self, city_count: int) -> int:
        """Определить шаг подписей для уменьшения визуальной перегрузки."""
        if city_count <= 40:
            return 1
        if city_count <= 120:
            return 4
        if city_count <= 250:
            return 10
        return 0

    def _arrow_step(self, city_count: int) -> int:
        """Определить шаг отрисовки стрелок направления маршрута."""
        if city_count <= 30:
            return 1
        if city_count <= 80:
            return 2
        if city_count <= 200:
            return 4
        if city_count <= 500:
            return 7
        if city_count <= 1000:
            return 8
        return max(10, city_count // 100)

    def _arrow_size(self, city_count: int) -> int:
        """Определить размер наконечников стрелок."""
        if city_count <= 40:
            return 10
        if city_count <= 120:
            return 9
        if city_count <= 300:
            return 8
        return 7

    def _format_title(self, title: str, distance: float | None) -> str:
        """Сформировать заголовок без выхода за границы области построения."""
        if distance is not None:
            if len(title) > 38:
                return f"{title}\nДлина маршрута: {distance:.2f}"
            return f"{title}. Длина: {distance:.2f}"

        if len(title) > 72:
            return "\n".join(wrap(title, width=72))

        return title

    def _draw_direction_arrows(self, route_x: list[float], route_y: list[float], city_count: int) -> None:
        """Нарисовать небольшие стрелки направления на части рёбер маршрута."""
        step = self._arrow_step(city_count)
        mutation_scale = self._arrow_size(city_count)
        arrow_color = "#d95f02"

        for index in range(0, len(route_x) - 1, step):
            x0, y0 = route_x[index], route_y[index]
            x1, y1 = route_x[index + 1], route_y[index + 1]
            dx = x1 - x0
            dy = y1 - y0

            # Стрелка рисуется на коротком центральном фрагменте ребра:
            # направление видно, но график не перегружается крупными наконечниками.
            start = (x0 + dx * 0.43, y0 + dy * 0.43)
            end = (x0 + dx * 0.64, y0 + dy * 0.64)

            arrow = FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=mutation_scale,
                linewidth=0.55,
                color=arrow_color,
                alpha=0.9,
                zorder=4,
            )
            self.axes.add_patch(arrow)

    def _move_legend_below(self, has_route: bool) -> None:
        """Вынести легенду под график, чтобы она не перекрывала маршрут и не сжимала карту по ширине."""
        handles, labels = self.axes.get_legend_handles_labels()

        if has_route:
            direction_handle = Line2D(
                [0],
                [0],
                color="#d95f02",
                marker=">",
                linestyle="None",
                markersize=7,
                label="Направление движения",
            )
            handles.append(direction_handle)
            labels.append("Направление движения")

        self.axes.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=min(4, len(handles)),
            borderaxespad=0.0,
            framealpha=0.9,
        )

        # Ручная настройка полей стабильнее tight_layout: заголовок не уходит
        # за верхнюю границу, а легенда остаётся вне области построения.
        self.figure.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.20)

    def draw_route(
            self,
            cities: Sequence[City],
            route: Sequence[int] | None = None,
            title: str = "Маршрут коммивояжёра",
            distance: float | None = None,
    ) -> None:
        """Нарисовать города и, если он задан, замкнутый маршрут."""
        self.axes.clear()

        if not cities:
            self.axes.set_title("Города не сгенерированы")
            self.axes.grid(True)
            self.figure.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.12)
            self.draw()
            return

        city_count = len(cities)
        x_values = [city.x for city in cities]
        y_values = [city.y for city in cities]

        if city_count <= 80:
            point_size = 30
        elif city_count <= 250:
            point_size = 18
        else:
            point_size = 10

        self.axes.scatter(x_values, y_values, s=point_size, alpha=0.82, label="Города", zorder=3)

        annotation_step = self._annotation_step(city_count)
        if annotation_step > 0:
            for index, city in enumerate(cities):
                if index % annotation_step == 0:
                    self.axes.annotate(
                        str(index),
                        (city.x, city.y),
                        textcoords="offset points",
                        xytext=(3, 3),
                        fontsize=8,
                        alpha=0.85,
                    )

        has_route = bool(route)
        if has_route:
            route_x = [cities[index].x for index in route] + [cities[route[0]].x]
            route_y = [cities[index].y for index in route] + [cities[route[0]].y]
            line_width = 0.9 if city_count <= 120 else 0.5

            self.axes.plot(
                route_x,
                route_y,
                linewidth=line_width,
                color="#4d4d4d",
                alpha=0.5,
                label="Маршрут",
                zorder=2,
            )
            self._draw_direction_arrows(route_x, route_y, city_count)

            # Звёздочка стартового города всегда рисуется поверх маршрута и точек.
            start_city = cities[route[0]]
            self.axes.scatter(
                [start_city.x],
                [start_city.y],
                s=130,
                marker="*",
                color="#ff7f0e",
                edgecolors="#7f3b08",
                linewidths=0.9,
                label="Старт",
                zorder=10,
            )

        self.axes.set_title(self._format_title(title, distance), fontsize=12, pad=10)
        self.axes.set_xlabel("X")
        self.axes.set_ylabel("Y")
        self.axes.grid(True, alpha=0.35)
        self.axes.set_aspect("equal", adjustable="box")

        self._move_legend_below(has_route)
        self.draw()
