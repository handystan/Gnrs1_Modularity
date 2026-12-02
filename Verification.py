"""
Независимая проверка алгоритма.

Каждая формула, которой пользуется JohnsonGraph, здесь проверяется «в лоб»:
модулярность — прямым перебором пар вершин, оптимальный порог — перебором
всех порогов, объёмы переносов внутри окна — перебором всех допустимых
объёмов, расстановка окон — перебором всех наборов непересекающихся окон
произвольной глубины, выбор порога на этапе 3 — перебором всех порогов
с их лестницами. Проверки идут на малых графах, где перебор возможен.

Запуск:
    python Verification.py
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product

from JohnsonGraph import JohnsonGraph, binom

SMALL_GRAPHS = [(10, 3, 1), (11, 3, 1), (12, 3, 1), (13, 3, 1), (14, 3, 1),
                (15, 3, 1), (17, 4, 1), (18, 4, 1), (19, 4, 1), (20, 4, 1),
                (21, 4, 1), (12, 4, 2), (14, 4, 2), (12, 5, 2), (11, 4, 3),
                (10, 4, 2), (9, 3, 2), (12, 3, 2)]


def direct_modularity(graph: JohnsonGraph, clusters) -> Fraction:
    """Модулярность набора кластеров по определению, прямым перебором пар."""
    index = {}
    for number, cluster in enumerate(clusters):
        for vertex in cluster:
            index[tuple(vertex)] = number
    vertices = list(index)
    total = inner = 0
    for i, u in enumerate(vertices):
        set_u = set(u)
        for v in vertices[i + 1:]:
            if len(set_u & set(v)) == graph.s:
                total += 1
                inner += index[u] == index[v]
    sizes2 = sum(len(cluster) ** 2 for cluster in clusters)
    return Fraction(inner, total) - Fraction(sizes2, len(vertices) ** 2)


def all_vertices(graph: JohnsonGraph):
    return list(combinations(range(1, graph.n + 1), graph.r))


def threshold_clusters(graph: JohnsonGraph, m: int):
    """Пороговое разбиение P_m как список кластеров."""
    vertices = all_vertices(graph)
    clusters = [[v for v in vertices if v[-1] <= m]]
    clusters += [[v for v in vertices if v[-1] == i]
                 for i in range(m + 1, graph.n + 1)]
    return [c for c in clusters if c]


# ─────────────────── 1. формула q(m) против прямого счёта ────────────────────

def check_threshold_modularity() -> int:
    """q(m) из формул = q(P_m), посчитанная прямым перебором рёбер."""
    errors = 0
    for n, r, s in SMALL_GRAPHS:
        graph = JohnsonGraph(n, r, s)
        if graph.vertex_count > 1500:
            continue
        for m in range(r, n + 1):
            formula = graph.threshold_modularity(m)
            direct = (Fraction(0) if m == n
                      else direct_modularity(graph, threshold_clusters(graph, m)))
            if formula != direct:
                print(f'  ОШИБКА q(m): G({n},{r},{s}), m = {m}: '
                      f'{formula} != {direct}')
                errors += 1
    print(f'1. формула q(m) против прямого счёта: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


# ────────────────── 2. оптимальный порог против перебора ─────────────────────

def check_optimal_threshold() -> int:
    """m* из этапа 1 = argmax q(m) по всем порогам (при неубывании q — наименьший)."""
    errors = 0
    for n, r, s in SMALL_GRAPHS + [(27, 5, 1), (38, 6, 1), (50, 7, 1),
                                   (30, 3, 2), (60, 4, 2), (84, 9, 1)]:
        graph = JohnsonGraph(n, r, s)
        best_m, best_q = n, Fraction(0)
        for m in range(r, n + 1):
            q = graph.threshold_modularity(m)
            if q > best_q:
                best_m, best_q = m, q
        if graph.is_degenerate():
            expected = n                      # все пороги дают q <= 0
        else:
            expected = best_m
        if graph.optimal_threshold() != expected:
            print(f'  ОШИБКА m*: G({n},{r},{s}): {graph.optimal_threshold()} '
                  f'!= {expected}')
            errors += 1
    print(f'2. оптимальный порог против перебора всех порогов: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


# ──────────────── 3. объёмы переносов внутри окна против перебора ────────────

def window_capacity(graph: JohnsonGraph, k: int, depth: int) -> int:
    """|X_{k,depth}| = C(k-1, r-depth-1) — сколько вершин можно перенести."""
    return binom(k - 1, graph.r - depth - 1)


def window_weight(graph: JohnsonGraph, k: int, volumes) -> int:
    """Вес переносов (t_1, ..., t_d) в кластер слоя k, по общей формуле."""
    deltas = [binom(k + j - 1, graph.r - 1) - binom(k - 1, graph.r - 1)
              for j in range(1, len(volumes) + 1)]
    total = sum(volumes)
    return (2 * sum(t * d for t, d in zip(volumes, deltas))
            - total ** 2 - sum(t * t for t in volumes))


def best_window(graph: JohnsonGraph, k: int, depth: int):
    """
    Точный максимум веса окна глубины depth с целевым слоем k, найденный
    независимо от формул класса: перебираются все допустимые объёмы
    t_2, ..., t_d, а объём первой ступени t_1 при фиксированных остальных
    находится из условия обращения производной в нуль (функция веса строго
    вогнута по t_1), с округлением в обе стороны и обрезкой по ёмкости.
    Для глубин 1 и 2 это и есть полный перебор.
    """
    capacities = [window_capacity(graph, k, j) for j in range(1, depth + 1)]
    deltas = [binom(k + j - 1, graph.r - 1) - binom(k - 1, graph.r - 1)
              for j in range(1, depth + 1)]
    best, argbest = 0, tuple([0] * depth)
    for tail in product(*[range(c + 1) for c in capacities[1:]]):
        rest = sum(tail)
        for t1 in {max(0, min(capacities[0], (deltas[0] - rest) // 2)),
                   max(0, min(capacities[0], (deltas[0] - rest + 1) // 2))}:
            volumes = (t1,) + tail
            weight = window_weight(graph, k, volumes)
            if weight > best:
                best, argbest = weight, volumes
    return best, argbest


def exhaustive_window(graph: JohnsonGraph, k: int, depth: int) -> int:
    """Совсем полный перебор объёмов — им проверяется сам best_window."""
    capacities = [window_capacity(graph, k, j) for j in range(1, depth + 1)]
    return max(window_weight(graph, k, volumes)
               for volumes in product(*[range(c + 1) for c in capacities]))


def check_window_formulas() -> int:
    """Замкнутые формулы P(k) и T(k) против точного максимума по объёмам."""
    errors = 0
    for r in (3, 4):                     # проверяем сам перебор best_window
        graph = JohnsonGraph(30, r, 1)
        for k in range(max(3, 2 * r - 3), 12):
            for depth in (1, 2, 3):
                if best_window(graph, k, depth)[0] != exhaustive_window(
                        graph, k, depth):
                    print(f'  ОШИБКА best_window: r = {r}, k = {k}, d = {depth}')
                    errors += 1
    for r in (3, 4, 5):
        graph = JohnsonGraph(60, r, 1)
        for k in range(max(3, 2 * r - 3), 15):
            pair = graph.pair_window(k)
            brute, _ = best_window(graph, k, 1)
            if pair.weight != brute or pair.weight != window_weight(
                    graph, k, pair.volumes):
                print(f'  ОШИБКА P(k): r = {r}, k = {k}: {pair.weight} != {brute}')
                errors += 1
            triple = graph.triple_window(k)
            brute, _ = best_window(graph, k, 2)
            if triple.weight != brute or triple.weight != window_weight(
                    graph, k, triple.volumes):
                print(f'  ОШИБКА T(k): r = {r}, k = {k}: {triple.weight} != {brute}')
                errors += 1
    print(f'3. формулы P(k), T(k) против перебора объёмов: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


# ───────────── 4. расстановка окон против перебора всех расстановок ──────────

def best_placement(graph: JohnsonGraph, m: int) -> int:
    """
    Перебор всех наборов попарно непересекающихся окон произвольной глубины
    на слоях {m+1, ..., n}; вес каждого окна берётся максимальный по объёмам.
    Рекурсия по нижнему свободному слою: слой либо пропускается, либо
    становится целевым слоем окна той или иной глубины.
    """
    memo = {}

    def best_from(k: int) -> int:
        if k > graph.n:
            return 0
        if k in memo:
            return memo[k]
        value = best_from(k + 1)                       # слой пропущен
        for depth in range(1, graph.n - k + 1):        # окно {k, ..., k+depth}
            weight, _ = best_window(graph, k, depth)
            if weight:
                value = max(value, weight + best_from(k + depth + 1))
        memo[k] = value
        return value

    return best_from(m + 1)


def check_placement() -> int:
    """
    Правило чередования и УДП дают тот же суммарный вес, что полный перебор
    расстановок. Проверяются оба режима: m >= 11r-23 (замкнутое правило) и
    m < 11r-23 (динамическое программирование).
    """
    errors = 0
    cases = [(n, 3) for n in range(10, 22)] + [(n, 4) for n in range(17, 26)] \
            + [(n, 5) for n in range(26, 32)]
    for n, r in cases:
        graph = JohnsonGraph(n, r, 1)
        for m in (graph.optimal_threshold(), graph.optimal_threshold() - 1):
            if m < r * (r - 1) or n - m > 9:
                continue
            weight, _ = graph.ladder_weight(m)
            brute = best_placement(graph, m)
            if weight != brute:
                print(f'  ОШИБКА Lambda: G({n},{r},1), m = {m}: '
                      f'{weight} != {brute}')
                errors += 1
    print(f'4. расстановка окон против перебора всех расстановок: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


# ──────────────── 5. этап 3: выбор порога против перебора порогов ────────────

def check_joint_choice() -> int:
    """
    Теорема о совместном выборе: max_m [ q(m) + Lambda(m)/N^2 ] по всем
    m >= r(r-1) достигается на m* или m*-1 — и именно это значение возвращает
    optimize().
    """
    errors = 0
    cases = [(n, r, 1) for r in (3, 4, 5) for n in range(r * r + 1, r * r + 18)]
    cases += [(38, 6, 1), (39, 6, 1), (50, 7, 1), (52, 7, 1), (84, 9, 1),
              (27, 5, 1), (28, 5, 1), (18, 4, 1)]
    for n, r, s in cases:
        graph = JohnsonGraph(n, r, s)
        if graph.is_degenerate():
            continue
        n_sq = graph.vertex_count ** 2
        best = max(graph.threshold_modularity(m) + Fraction(
            graph.ladder_weight(m)[0], n_sq)
            for m in range(r * (r - 1), n + 1))
        result = graph.optimize()
        if result.q != best:
            print(f'  ОШИБКА Q: G({n},{r},{s}): {float(result.q):.9f} != '
                  f'{float(best):.9f} (порог {result.threshold})')
            errors += 1
    print(f'5. этап 3 против перебора всех порогов с лестницами: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


# ──────────── 6. итоговое разбиение: формулы против прямого счёта ────────────

def check_final_partition() -> int:
    """
    Разбиение, которое строит build_partition, действительно имеет
    модулярность Q, посчитанную алгоритмом по формулам.
    """
    errors = 0
    for n, r, s in SMALL_GRAPHS:
        graph = JohnsonGraph(n, r, s)
        if graph.vertex_count > 1500:
            continue
        result = graph.optimize()
        partition = graph.build_partition(result)
        sizes = sorted(len(c) for c in partition.values() if c)
        if sorted(x for x in graph.cluster_sizes(result) if x) != sizes:
            print(f'  ОШИБКА размеров: G({n},{r},{s})')
            errors += 1
        direct = direct_modularity(graph, [c for c in partition.values() if c])
        if direct != result.q:
            print(f'  ОШИБКА Q разбиения: G({n},{r},{s}): '
                  f'{float(result.q):.9f} != {float(direct):.9f}')
            errors += 1
    print(f'6. итоговое разбиение против прямого счёта модулярности: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


# ──────────────────── 7. таблица результатов из статьи ──────────────────────

ARTICLE_VALUES = {(38, 6, 1): 0.003659, (50, 7, 1): 0.000849,
                  (84, 9, 1): 0.001379, (27, 5, 1): 0.007013,
                  (18, 4, 1): 0.015122, (39, 6, 1): 0.005788,
                  (52, 7, 1): 0.003389}


def check_article_table() -> int:
    """Значения Q совпадают с таблицей результатов статьи (6 знаков)."""
    errors = 0
    for (n, r, s), expected in ARTICLE_VALUES.items():
        got = float(JohnsonGraph(n, r, s).optimize().q)
        if round(got, 6) != expected:
            print(f'  ОШИБКА таблицы: G({n},{r},{s}): {got:.6f} != {expected:.6f}')
            errors += 1
    print(f'7. таблица результатов статьи: '
          f'{"совпало везде" if errors == 0 else f"{errors} расхождений"}')
    return errors


def run_all() -> int:
    print('Независимая проверка алгоритма')
    print('=' * 30)
    errors = (check_threshold_modularity() + check_optimal_threshold()
              + check_window_formulas() + check_placement()
              + check_joint_choice() + check_final_partition()
              + check_article_table())
    print('=' * 30)
    print('ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ' if errors == 0 else f'РАСХОЖДЕНИЙ: {errors}')
    return errors


if __name__ == '__main__':
    raise SystemExit(1 if run_all() else 0)
