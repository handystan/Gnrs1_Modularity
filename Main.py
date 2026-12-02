"""
Примеры работы алгоритма максимизации модулярности графов Джонсона.

Запуск:
    python Main.py            — все примеры подряд
    python Main.py 3          — только пример номер 3

Класс Main собирает примеры в виде отдельных методов; порядок примеров
повторяет логику раздела 4 статьи: сначала таблица результатов, затем
подробный разбор одного графа, потом частные случаи (вырожденность,
понижение порога на этапе 3, случай s >= 2) и масштабируемость.
"""

from __future__ import annotations

import sys
import time
from fractions import Fraction

from JohnsonGraph import JohnsonGraph


class Main:
    """Коллекция примеров; каждый метод печатает свой блок в консоль."""

    # Графы из таблицы результатов статьи.
    ARTICLE_TABLE = ((38, 6, 1), (50, 7, 1), (84, 9, 1), (27, 5, 1),
                     (18, 4, 1), (39, 6, 1), (52, 7, 1))

    # ───────────────────────────── вспомогательное ───────────────────────────

    @staticmethod
    def _title(text: str) -> None:
        print()
        print(text)
        print('=' * len(text))

    # ───────────────────────────── пример 1 ──────────────────────────────────

    def table(self, graphs=ARTICLE_TABLE) -> None:
        """
        Сводная таблица: для каждого графа — порог Кошелева [c n] и его
        модулярность, оптимальный порог m* и его модулярность, порог лестницы
        и итоговая оценка Q.
        """
        self._title('Пример 1. Сводная таблица (графы из статьи)')
        header = (f'{"Граф":<13} {"N":>14} {"[cn]":>5} {"q([cn])":>11} '
                  f'{"m*":>4} {"q(m*)":>11} {"m лестн.":>8} {"окон":>5} '
                  f'{"Q итог":>11} {"прирост":>11}')
        print(header)
        print('-' * len(header))
        for n, r, s in graphs:
            graph = JohnsonGraph(n, r, s)
            res = graph.optimize()
            print(f'G({n},{r},{s})'.ljust(13) +
                  f' {graph.vertex_count:>14,}'.replace(',', ' ') +
                  f' {res.m_koshelev:>5} {float(res.q_koshelev):>11.6f}'
                  f' {res.m_star:>4} {float(res.q_star):>11.6f}'
                  f' {res.threshold:>8} {len(res.windows):>5}'
                  f' {float(res.q):>11.6f} {float(res.total_gain):>+11.6f}')

    # ───────────────────────────── пример 2 ──────────────────────────────────

    def detailed(self, n=38, r=6, s=1) -> None:
        """Подробный отчёт по одному графу со списком всех окон лестницы."""
        self._title(f'Пример 2. Подробный разбор G({n}, {r}, {s})')
        graph = JohnsonGraph(n, r, s)
        res = graph.optimize()
        print(res.report())
        sizes = graph.cluster_sizes(res)
        print()
        print(f'Кластеров в итоговом разбиении: {len(sizes)}')
        shown = sizes if len(sizes) <= 10 else sizes[:5] + ['...'] + sizes[-4:]
        print(f'Размеры (блок, затем слои снизу вверх): {shown}')
        print(f'Сумма размеров совпадает с N: {sum(sizes) == graph.vertex_count}')

    # ───────────────────────────── пример 3 ──────────────────────────────────

    def threshold_profile(self, n=27, r=5, s=1) -> None:
        """
        Как ведёт себя q(m) вокруг оптимума: печатается окрестность порога m*.
        Видно, что m* — действительно точка максимума пороговой модулярности,
        и видно, насколько мала разница между m* и m*-1 — именно поэтому
        этап 3 вообще имеет смысл.
        """
        self._title(f'Пример 3. Профиль пороговой модулярности G({n}, {r}, {s})')
        graph = JohnsonGraph(n, r, s)
        m_star = graph.optimal_threshold()
        print(f'{"m":>5} {"q(m)":>12} {"q(m) - q(m*)":>14}')
        print('-' * 33)
        q_star = graph.threshold_modularity(m_star)
        for m in range(max(graph.r, m_star - 4), min(graph.n, m_star + 4) + 1):
            q = graph.threshold_modularity(m)
            mark = '   <- m*' if m == m_star else ''
            print(f'{m:>5} {float(q):>12.6f} {float(q - q_star):>+14.3e}{mark}')

    # ───────────────────────────── пример 4 ──────────────────────────────────

    def stage3_cases(self) -> None:
        """
        Этап 3 в действии. На большинстве графов быстрый тест
        sigma_{m*-1} >= omega(m*) проходит и порог остаётся равным m*.
        Для G(28,5,1) и G(50,7,1) тест не проходит, точное сравнение Q
        понижает порог до m*-1, и итоговая модулярность растёт.
        """
        self._title('Пример 4. Совместный выбор порога и лестницы (этап 3)')
        for n, r, s in ((28, 5, 1), (50, 7, 1), (38, 6, 1), (18, 4, 1)):
            graph = JohnsonGraph(n, r, s)
            res = graph.optimize()
            n_sq = graph.vertex_count ** 2
            weight_down, _ = graph.ladder_weight(res.m_star - 1)
            weight_up, _ = graph.ladder_weight(res.m_star)
            q_up = graph.threshold_modularity(res.m_star) + Fraction(weight_up, n_sq)
            q_dn = (graph.threshold_modularity(res.m_star - 1)
                    + Fraction(weight_down, n_sq))
            print(f'G({n},{r},{s}): m* = {res.m_star}, '
                  f'Q(m*) = {float(q_up):.6f}, Q(m*-1) = {float(q_dn):.6f} '
                  f'-> порог {res.threshold}')
            print(f'    {res.stage3}')

    # ───────────────────────────── пример 5 ──────────────────────────────────

    def degenerate(self) -> None:
        """
        Граница применимости. При n*s <= r^2 всё пороговое семейство даёт
        q <= 0 и алгоритм возвращает тривиальное разбиение; при n*s = r^2 + 1
        положительная модулярность уже появляется, но она крайне мала.
        """
        self._title('Пример 5. Вырожденные и почти вырожденные случаи')
        for n, r, s in ((9, 3, 1), (10, 3, 1), (16, 4, 1), (17, 4, 1),
                        (12, 4, 2), (30, 4, 2)):
            res = JohnsonGraph(n, r, s).optimize()
            status = ('вырожден (n*s <= r^2)' if res.degenerate
                      else f'порог {res.threshold}, Q = {float(res.q):.3e}')
            print(f'G({n},{r},{s}): n*s = {n * s:>3}, r^2 = {r * r:>3}  —  {status}')

    # ───────────────────────────── пример 6 ──────────────────────────────────

    def general_s(self) -> None:
        """
        Случай s >= 2: работает только этап 1 (лестничные переносы при s >= 2
        не определены, так как вершина серии меняет число соседей в слоях).
        Алгоритм честно возвращает лучший пороговый результат.
        """
        self._title('Пример 6. Графы со s >= 2 (работает только этап 1)')
        header = (f'{"Граф":<13} {"[cn]":>5} {"q([cn])":>11} {"m*":>4} '
                  f'{"q(m*)":>11} {"прирост":>11}')
        print(header)
        print('-' * len(header))
        for n, r, s in ((30, 3, 2), (60, 4, 2), (100, 5, 2), (60, 5, 3),
                        (120, 6, 3), (200, 7, 4)):
            res = JohnsonGraph(n, r, s).optimize()
            print(f'G({n},{r},{s})'.ljust(13) +
                  f' {res.m_koshelev:>5} {float(res.q_koshelev):>11.6f}'
                  f' {res.m_star:>4} {float(res.q_star):>11.6f}'
                  f' {float(res.total_gain):>+11.6f}')

    # ───────────────────────────── пример 7 ──────────────────────────────────

    def small_graph_partition(self, n=13, r=3, s=1) -> None:
        """
        Предъявление самого разбиения на малом графе и независимая проверка:
        модулярность, посчитанная алгоритмом по формулам, сравнивается с
        модулярностью того же разбиения, посчитанной прямым перебором всех
        пар вершин. Совпадение точное, так как обе величины рациональны.
        """
        self._title(f'Пример 7. Явное разбиение малого графа G({n}, {r}, {s})')
        graph = JohnsonGraph(n, r, s)
        res = graph.optimize()
        partition = graph.build_partition(res)
        show = lambda vs: ' '.join('{' + ','.join(map(str, v)) + '}' for v in vs)
        for key in sorted(partition):
            name = f'блок B_{key}' if key == res.threshold else f'слой A_{key}'
            vertices = sorted(partition[key])
            text = (show(vertices) if len(vertices) <= 10
                    else show(vertices[:5]) + ' ... ' + show(vertices[-2:]))
            print(f'  {name:<10} ({len(vertices):>3}): {text}')
        print()
        print('Перенесённые лестничные вершины:')
        for window in res.windows:
            print(f'  {window}')
            for d, t in enumerate(window.volumes, start=1):
                series = tuple(range(window.layer, window.layer + d + 1))
                moved = [v for v in partition[window.layer] if v[-d - 1:] == series]
                print(f'    из A_{window.layer + d} в кластер слоя {window.layer} '
                      f'({t} шт.): {show(sorted(moved))}')
        direct = brute_force_modularity(graph, partition)
        print()
        print(f'Q по формулам алгоритма:   {float(res.q):.9f}')
        print(f'q прямым перебором рёбер:  {float(direct):.9f}')
        print(f'Совпадение: {res.q == direct}')

    # ───────────────────────────── пример 8 ──────────────────────────────────

    def scalability(self) -> None:
        """
        Масштабируемость. Граф не строится, поэтому время работы не зависит
        от числа вершин: для G(300,12,1) вершин около 10^20, а ответ
        получается за те же миллисекунды.
        """
        self._title('Пример 8. Масштабируемость (граф не строится)')
        header = f'{"Граф":<15} {"N":>26} {"m лестн.":>8} {"Q":>11} {"время, с":>9}'
        print(header)
        print('-' * len(header))
        for n, r, s in ((20, 4, 1), (84, 9, 1), (150, 10, 1), (300, 12, 1),
                        (1000, 15, 1)):
            graph = JohnsonGraph(n, r, s)
            start = time.perf_counter()
            res = graph.optimize()
            elapsed = time.perf_counter() - start
            print(f'G({n},{r},{s})'.ljust(15) +
                  f' {graph.vertex_count:>26.6e}'
                  f' {res.threshold:>8} {float(res.q):>11.6f} {elapsed:>9.4f}')

    # ─────────────────────────────── запуск ──────────────────────────────────

    def run_all(self) -> None:
        self.table()
        self.detailed()
        self.threshold_profile()
        self.stage3_cases()
        self.degenerate()
        self.general_s()
        self.small_graph_partition()
        self.scalability()

    EXAMPLES = ('table', 'detailed', 'threshold_profile', 'stage3_cases',
                'degenerate', 'general_s', 'small_graph_partition', 'scalability')


def brute_force_modularity(graph: JohnsonGraph, partition) -> Fraction:
    """
    Независимая проверка на малом графе: модулярность считается по
    определению, прямым перебором пар вершин. Нужна только для примера 7 —
    сам алгоритм в переборе не нуждается.
    """
    clusters = list(partition.values())
    total_edges = 0
    inner_edges = 0
    index = {}
    for number, cluster in enumerate(clusters):
        for vertex in cluster:
            index[tuple(vertex)] = number
    vertices = list(index)
    for i, u in enumerate(vertices):
        for v in vertices[i + 1:]:
            if len(set(u) & set(v)) == graph.s:
                total_edges += 1
                if index[u] == index[v]:
                    inner_edges += 1
    sizes2 = sum(len(cluster) ** 2 for cluster in clusters)
    return (Fraction(inner_edges, total_edges)
            - Fraction(sizes2, len(vertices) ** 2))


if __name__ == '__main__':
    main = Main()
    if len(sys.argv) > 1:
        number = int(sys.argv[1])
        getattr(main, Main.EXAMPLES[number - 1])()
    else:
        main.run_all()
