"""
Алгоритм максимизации модулярности графов Джонсона G(n, r, s).

Реализация алгоритма из раздела 4 статьи:
    А. Хитриков, «Новые нижние оценки модулярности графов Джонсона
    при конечных n».

Алгоритм состоит из трёх этапов; этап 1 применим при всех s >= 1,
этапы 2 и 3 — только при s = 1:

  Этап 1 (оптимальный порог).  Среди пороговых разбиений
      P_m = {A_n, ..., A_{m+1}, B_m}
  (слой A_i — вершины с максимальным элементом i, блок B_m — все вершины,
  лежащие в [m]) находится порог m* с наибольшей модулярностью. Шаг 1.1:
  если n*s <= r^2, то ни один порог не даёт положительной модулярности,
  m* = n и q = 0. Шаг 1.2: порог увеличивается на единицу от
  m_1 = max{2r-s-1, floor((r^2-r-s)/s) + 1} до первого нарушения критерия
  (r-s)/r > R(m).

  Этап 2 (лестничные переносы, s = 1).  Вершина, верхние элементы которой
  образуют серию последовательных чисел, имеет одинаковое число соседей в
  каждом слое своей серии, поэтому её перенос в кластер нижнего слоя серии
  не меняет рёберный вклад, а налог на степени строго падает. Переносы
  организованы в непересекающиеся «окна» — отрезки слоёв {k, ..., k+l}.
  Задача распадается на два независимых уровня: объёмы переносов внутри
  окна (явные формулы) и расстановка окон на оси слоёв (правило чередования
  либо динамическое программирование).

  Этап 3 (совместный выбор порога и лестницы, s = 1).  Лестница строится
  над пороговым разбиением, поэтому максимизировать надо не q(m), а сумму
      Q(m) = q(m) + Lambda(m) / N^2,
  где Lambda(m) — наибольший суммарный вес непересекающихся окон над
  порогом m. Максимум Q достигается на m* или на m*-1, и из двух порогов
  выбирается лучший.

Ни на одном этапе граф не строится: все величины выражаются через
биномиальные коэффициенты, а модулярность считается в точной рациональной
арифметике. Поэтому G(84, 9, 1) (где вершин порядка 10^11) обрабатывается
так же быстро, как G(7, 3, 1).

Зависимостей нет: только стандартная библиотека Python (>= 3.8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import List, Optional, Tuple


def binom(a: int, b: int) -> int:
    """C(a, b) с естественным соглашением: 0, если b < 0, b > a или a < 0."""
    if b < 0 or a < 0 or b > a:
        return 0
    return math.comb(a, b)


@dataclass(frozen=True)
class Window:
    """
    Окно лестничных переносов.

    layer   — целевой слой k: кластер слоя A_k принимает вершины;
    depth   — глубина окна: 1 (пара слоёв {k, k+1}) или 2 (тройка {k, k+1, k+2});
    volumes — объёмы переносов (t_1,) или (t_1, t_2): t_d вершин переносится
              из слоя A_{k+d} в кластер слоя A_k;
    weight  — вес окна: P(k) для пары, T(k) для тройки. Прирост модулярности
              от окна равен weight / N^2.
    """
    layer: int
    depth: int
    volumes: Tuple[int, ...]
    weight: int

    @property
    def layers(self) -> Tuple[int, ...]:
        """Слои, занятые окном."""
        return tuple(range(self.layer, self.layer + self.depth + 1))

    def __str__(self) -> str:
        kind = 'пара  ' if self.depth == 1 else 'тройка'
        volumes = ', '.join(f't_{d + 1} = {t}' for d, t in enumerate(self.volumes))
        return (f'{kind} {{{self.layer}..{self.layer + self.depth}}}: '
                f'{volumes}, вес {self.weight}')


@dataclass(frozen=True)
class Result:
    """
    Результат работы алгоритма.

    n, r, s        — параметры графа;
    degenerate     — вырожденный случай n*s <= r^2 (оптимум — тривиальное
                     разбиение из одного кластера, q = 0);
    m_koshelev     — порог m = [c n], c = ((r-s)/r)^(1/s), из конструкции
                     М. Кошелева;
    q_koshelev     — модулярность q(m_koshelev) — отправная точка;
    m_star         — оптимальный порог m* в пороговом семействе (этап 1);
    q_star         — модулярность q(m*);
    threshold      — порог, на котором в итоге стоит лестница: m* или m*-1
                     (этап 3); при s != 1 равен m*;
    windows        — выбранные окна лестницы (этап 2);
    ladder_weight  — Lambda(threshold) = суммарный вес окон;
    q              — итоговая оценка Q = q(threshold) + Lambda/N^2,
                     точное рациональное число;
    stage3         — как решился выбор порога на этапе 3.
    """
    n: int
    r: int
    s: int
    degenerate: bool
    m_koshelev: int
    q_koshelev: Fraction
    m_star: int
    q_star: Fraction
    threshold: int
    windows: Tuple[Window, ...]
    ladder_weight: int
    q: Fraction
    stage3: str

    @property
    def ladder_gain(self) -> Fraction:
        """Прирост от лестницы над своим пороговым разбиением."""
        return self.q - JohnsonGraph(self.n, self.r, self.s).threshold_modularity(self.threshold)

    @property
    def total_gain(self) -> Fraction:
        """Прирост относительно порога [c n] — то, что улучшает алгоритм."""
        return self.q - self.q_koshelev

    def report(self) -> str:
        """Подробный отчёт в виде текста."""
        graph = JohnsonGraph(self.n, self.r, self.s)
        lines = [f'Граф Джонсона G({self.n}, {self.r}, {self.s})',
                 f'  вершин N          = {graph.vertex_count:,}'.replace(',', ' '),
                 f'  степень           = {graph.degree:,}'.replace(',', ' '),
                 f'  рёбер e(G)        = {graph.edge_count:,}'.replace(',', ' ')]
        if self.degenerate:
            lines += ['', f'Вырожденный случай: n*s = {self.n * self.s} <= r^2 = {self.r ** 2}.',
                      'Ни один порог не даёт положительной модулярности,',
                      f'оптимум — тривиальное разбиение P_{self.n}, q = 0.']
            return '\n'.join(lines)
        lines += ['',
                  f'Этап 0. Порог Кошелева  m = [c n] = {self.m_koshelev}, '
                  f'q = {float(self.q_koshelev):+.6f}',
                  f'Этап 1. Оптимальный порог m*     = {self.m_star}, '
                  f'q = {float(self.q_star):+.6f}']
        if self.s != 1:
            lines += ['', 'Этапы 2 и 3 определены только при s = 1 — лестницы нет.']
            return '\n'.join(lines)
        lines += [f'Этап 2. Окон лестницы над порогом {self.threshold}: {len(self.windows)}, '
                  f'суммарный вес Lambda = {self.ladder_weight}',
                  f'Этап 3. {self.stage3}',
                  '',
                  f'Итог:   Q = q({self.threshold}) + Lambda/N^2 = {float(self.q):+.6f}',
                  f'        прирост к порогу [c n]: {float(self.total_gain):+.6f}']
        if self.windows:
            lines += ['', 'Окна (слой-приёмник, объёмы переносов, вес):']
            lines += [f'  {window}' for window in self.windows]
        return '\n'.join(lines)


class JohnsonGraph:
    """
    Граф Джонсона G(n, r, s): вершины — все r-элементные подмножества
    множества [n] = {1, ..., n}, две вершины смежны, когда их пересечение
    содержит ровно s элементов.

    Граф регулярен, поэтому налог на степени кластера A равен (|A|/N)^2, и
    модулярность разбиения A = {A_1, ..., A_k} равна
        q = sum_i e(A_i)/e(G) - sum_i (|A_i|/N)^2,
    где N = C(n, r) — число вершин, e(G) — число рёбер.

    Объект графа не хранит ни вершин, ни рёбер: он только считает по
    формулам. Единственный метод, который действительно перечисляет вершины,
    — build_partition, и он нужен лишь для того, чтобы предъявить разбиение
    на малом графе.
    """

    def __init__(self, n: int, r: int, s: int = 1):
        if not (1 <= s < r < n):
            raise ValueError(f'нужно 1 <= s < r < n, получено n={n}, r={r}, s={s}')
        if n < 2 * r - s:
            raise ValueError(f'при n < 2r-s у графа G({n},{r},{s}) нет рёбер')
        self.n = n
        self.r = r
        self.s = s

    def __str__(self) -> str:
        return f'G({self.n}, {self.r}, {self.s})'

    # ───────────────────────────── базовые величины ──────────────────────────

    @property
    def vertex_count(self) -> int:
        """N = C(n, r)."""
        return binom(self.n, self.r)

    @property
    def degree(self) -> int:
        """Степень вершины: C(r, s) * C(n-r, r-s) (граф регулярен)."""
        return binom(self.r, self.s) * binom(self.n - self.r, self.r - self.s)

    @property
    def edge_count(self) -> int:
        """e(G) = N * deg / 2."""
        return self.vertex_count * self.degree // 2

    def layer_size(self, i: int) -> int:
        """|A_i| = C(i-1, r-1) — число вершин с максимальным элементом i."""
        return binom(i - 1, self.r - 1)

    def block_size(self, m: int) -> int:
        """|B_m| = C(m, r) — число вершин, целиком лежащих в [m]."""
        return binom(m, self.r)

    # ────────────────────── этап 1: оптимальный порог ────────────────────────

    def threshold_modularity(self, m: int) -> Fraction:
        """
        Точное значение q(m) = q(P_m) в рациональной арифметике.

        Используются формулы
            |A_i| = C(i-1, r-1),  2 e(A_i) = C(i-1, r-1) C(r-1, s-1) C(i-r, r-s),
            |B_m| = C(m, r),      2 e(B_m) = C(m, r)   C(r, s)     C(m-r, r-s),
            2 e(G) = C(n, r) C(r, s) C(n-r, r-s).
        При m = n разбиение тривиально (один кластер) и q(n) = 0.
        """
        n, r, s = self.n, self.r, self.s
        edges2 = binom(m, r) * binom(r, s) * binom(m - r, r - s)        # 2 e(B_m)
        sizes2 = binom(m, r) ** 2                                       # |B_m|^2
        for i in range(m + 1, n + 1):
            edges2 += binom(i - 1, r - 1) * binom(r - 1, s - 1) * binom(i - r, r - s)
            sizes2 += binom(i - 1, r - 1) ** 2
        edges2_graph = binom(n, r) * binom(r, s) * binom(n - r, r - s)  # 2 e(G)
        return Fraction(edges2, edges2_graph) - Fraction(sizes2, binom(n, r) ** 2)

    def koshelev_threshold(self) -> int:
        """
        Порог m = [c n], c = ((r-s)/r)^(1/s), из конструкции М. Кошелева.

        Условие m <= c n равносильно целочисленному r * m^s <= (r-s) * n^s,
        поэтому порог находится точно, без вещественной арифметики.
        """
        right = (self.r - self.s) * self.n ** self.s
        m = int(((self.r - self.s) / self.r) ** (1 / self.s) * self.n)     # приближение
        while self.r * (m + 1) ** self.s <= right:                         # уточняем вверх
            m += 1
        while m > 0 and self.r * m ** self.s > right:                      # и вниз
            m -= 1
        return m

    def threshold_step_is_useful(self, m: int) -> bool:
        """
        Критерий увеличения порога: q(m+1) > q(m) тогда и только тогда, когда
            (r-s)/r > R(m),   R(m) = C(m,r) C(n-r,r-s) / ( C(n,r) C(m-r+1,r-s) ).
        Сравнение выполняется в целых числах, «крест-накрест», без деления:
            (r-s) C(n,r) C(m-r+1,r-s) > r C(m,r) C(n-r,r-s).
        При m < 2r-s-1 слой A_{m+1} не связан с блоком рёбрами и увеличение
        порога заведомо вредно.
        """
        n, r, s = self.n, self.r, self.s
        if m < 2 * r - s - 1:
            return False
        left = (r - s) * binom(n, r) * binom(m - r + 1, r - s)
        right = r * binom(m, r) * binom(n - r, r - s)
        return left > right

    def is_degenerate(self) -> bool:
        """Шаг 1.1: при n*s <= r^2 всё пороговое семейство неположительно."""
        return self.n * self.s <= self.r * self.r

    def optimal_threshold(self) -> int:
        """
        Этап 1: оптимальный порог m* в семействе {P_m}.

        Шаг 1.1: вырожденный случай n*s <= r^2 — возвращается m* = n (q = 0).
        Шаг 1.2: порог увеличивается на единицу от точки
            m_1 = max{2r-s-1, floor((r^2-r-s)/s) + 1},
        правее которой функция R монотонно возрастает, до первого нарушения
        критерия threshold_step_is_useful. Стартовать с порога [c n] нельзя:
        он может лежать на убывающем участке R, где нарушение критерия ещё не
        означает, что порог не надо увеличивать.
        """
        if self.is_degenerate():
            return self.n
        n, r, s = self.n, self.r, self.s
        m = min(max(2 * r - s - 1, (r * r - r - s) // s + 1), n)
        while m <= n - 1 and self.threshold_step_is_useful(m):
            m += 1
        return m

    def sigma(self, m: int) -> Fraction:
        """
        sigma_m = N^2 (q(m+1) - q(m)) — приращение модулярности при увеличении
        порога на единицу, в «весовых» единицах (в тех же, что веса окон).
        """
        return self.vertex_count ** 2 * (self.threshold_modularity(m + 1)
                                         - self.threshold_modularity(m))

    # ───────────── этап 2, уровень 1: объёмы переносов внутри окна ───────────

    def window_deltas(self, k: int) -> Tuple[int, int, int, int]:
        """
        Величины окна с целевым слоем k:
            Delta_1 = |A_{k+1}| - |A_k| = C(k-1, r-2) = kappa_1,
            Delta_2 = |A_{k+2}| - |A_k| = C(k, r-2) + C(k-1, r-2),
            kappa_1, kappa_2 = C(k-1, r-3) — ёмкости ступеней глубины 1 и 2,
        то есть числа лестничных вершин, доступных для переноса.
        """
        a = binom(k - 1, self.r - 2)
        b = binom(k - 1, self.r - 3)
        return a, 2 * a + b, a, b

    def window_form(self, k: int, t1: int, t2: int = 0) -> int:
        """
        Вес окна по теореме о лестничных переносах:
            2 (t_1 Delta_1 + t_2 Delta_2) - (t_1 + t_2)^2 - t_1^2 - t_2^2.
        Прирост модулярности от окна равен этой величине, делённой на N^2.
        """
        d1, d2, _, _ = self.window_deltas(k)
        return 2 * t1 * d1 + 2 * t2 * d2 - (t1 + t2) ** 2 - t1 ** 2 - t2 ** 2

    def pair_window(self, k: int) -> Window:
        """
        Окно-пара {k, k+1}. Максимум 2 t (Delta_1 - t) достигается при
        t_1 = floor(Delta_1 / 2), ограничение по ёмкости не активно
        (kappa_1 = Delta_1), и вес равен P(k) = floor(Delta_1^2 / 2).
        """
        a = binom(k - 1, self.r - 2)
        return Window(layer=k, depth=1, volumes=(a // 2,), weight=a * a // 2)

    def triple_window(self, k: int) -> Window:
        """
        Окно-тройка {k, k+1, k+2}. По теореме об оптимуме внутри окна при
        k >= 2r-3 функция g(t_2) = max_{t_1} f(t_1, t_2) строго возрастает,
        поэтому оптимум достигается на полной ёмкости t_2 = kappa_2, а t_1 —
        ближайшее целое к (kappa_1 - kappa_2)/2; вес равен
            T(k) = floor((a^2 + b^2)/2) + 3 a b,
            a = C(k-1, r-2),  b = C(k-1, r-3).
        Условие k >= 2r-3 выполнено на всех рабочих слоях: при m >= r(r-1)
        имеем k >= m+1 >= r^2-r+1 >= 2r-3, а при r = 3 оно принимает вид
        k >= 3 и верно для любого слоя над блоком. Никакого перебора по t_2
        (как в более ранней версии алгоритма) не требуется.
        """
        a = binom(k - 1, self.r - 2)
        b = binom(k - 1, self.r - 3)
        t1 = (a - b + 1) // 2                      # ближайшее целое к (a-b)/2
        return Window(layer=k, depth=2, volumes=(t1, b),
                      weight=(a * a + b * b) // 2 + 3 * a * b)

    def omega(self, k: int) -> int:
        """
        omega(k) = floor((a^2+b^2)/2) + 3 a b, a = C(k-1,r-2), b = C(k-1,r-3).

        Формула та же, что у веса тройки T(k), но применяется как оценка
        сверху веса ЛЮБОГО окна с нижним слоем j <= k: числа a, b не убывают
        по k, вес пары равен floor(a^2/2) <= omega(j), вес тройки равен
        omega(j). Используется на этапе 3 как цена окна, теряемого при
        повышении порога.
        """
        a = binom(k - 1, self.r - 2)
        b = binom(k - 1, self.r - 3)
        return (a * a + b * b) // 2 + 3 * a * b

    # ──────────── этап 2, уровень 2: расстановка окон на оси слоёв ───────────

    def place_windows(self, m: int) -> List[Window]:
        """
        Расстановка попарно непересекающихся окон на слоях {m+1, ..., n}.

        По лемме об исключении глубоких окон достаточно окон глубины 1 (пар) и
        2 (троек): лемма применима при m >= r(r-1), а при r = 3 — при любом m.
        Оба используемых алгоритмом порога (m* и m*-1) не меньше r(r-1).

        При m >= 11r-23 ответ даёт правило чередования: при чётном L = n-m
        только пары, при нечётном — одна тройка внизу и далее пары; по теореме
        о правиле чередования это точный и единственный оптимум. Иначе
        применяется упрощённое динамическое программирование
            V(x) = max( V(x-2) + P(x-1),  V(x-3) + T(x-2) ),
            V(m) = V(m+1) = 0,
        где второе начальное условие разрешает единственный непокрытый слой
        m+1 (в оптимальной расстановке пропуск может быть только один и
        только самый нижний). УДП тоже даёт точный оптимум, просто за O(n-m)
        операций вместо O(1).
        """
        n_layers = self.n - m
        if n_layers < 2:                                   # окно занимает минимум 2 слоя
            return []

        if m >= 11 * self.r - 23:                          # явное правило чередования
            windows, k = [], m + 1
            if n_layers % 2 == 1:                          # L нечётно — внизу одна тройка
                windows.append(self.triple_window(k))
                k += 3
            while k + 1 <= self.n:                         # дальше только пары
                windows.append(self.pair_window(k))
                k += 2
            return windows

        best = {m: 0, m + 1: 0}                            # значения V
        choice: dict = {}                                  # что выбрали в точке x
        for x in range(m + 2, self.n + 1):
            value, take = best[x - 2] + self.pair_window(x - 1).weight, (x - 1, 1)
            if x >= m + 3:                                 # тройка помещается
                alternative = best[x - 3] + self.triple_window(x - 2).weight
                if alternative > value:
                    value, take = alternative, (x - 2, 2)
            best[x], choice[x] = value, take
        windows, x = [], self.n                            # обратный проход
        while x in choice:
            k, depth = choice[x]
            windows.append(self.pair_window(k) if depth == 1 else self.triple_window(k))
            x -= depth + 1
        return windows[::-1]

    def ladder_weight(self, m: int) -> Tuple[int, List[Window]]:
        """Lambda(m) — наибольший суммарный вес непересекающихся окон над
        порогом m — и сами окна. Только арифметика, граф не строится."""
        windows = self.place_windows(m)
        return sum(window.weight for window in windows), windows

    # ──────────────── этап 3: совместный выбор порога и лестницы ─────────────

    def optimize(self) -> Result:
        """
        Полный алгоритм раздела 4: этапы 1, 2 и 3.

        Возвращает Result с порогом, окнами и точным значением
            Q = q(threshold) + Lambda(threshold) / N^2.
        По теореме о совместном выборе порога и лестницы это точный максимум
        модулярности в классе «пороговое разбиение с порогом m >= r(r-1)
        (в частности, с любым m >= [c n]) плюс непересекающиеся лестничные
        окна».
        """
        m_koshelev = self.koshelev_threshold()
        q_koshelev = self.threshold_modularity(m_koshelev)
        m_star = self.optimal_threshold()
        q_star = self.threshold_modularity(m_star)

        if self.is_degenerate():
            return Result(self.n, self.r, self.s, True, m_koshelev, q_koshelev,
                          m_star, q_star, m_star, (), 0, Fraction(0),
                          f'вырожденный случай n*s <= r^2: оптимум q = 0')

        if self.s != 1 or self.r < 3:
            note = ('лестничные переносы определены только при s = 1'
                    if self.s != 1 else
                    'при r = 2 выигрыш лестничных переносов тождественно нулевой')
            return Result(self.n, self.r, self.s, False, m_koshelev, q_koshelev,
                          m_star, q_star, m_star, (), 0, q_star, note)

        n_sq = self.vertex_count ** 2
        weight, windows = self.ladder_weight(m_star)                   # этап 2
        m_used, note = m_star, ''

        # Теорема о совместном выборе требует r >= 3 и n > r^2; условие
        # m*-1 >= r(r-1) следует из свойств порогового семейства, но проверяется.
        if m_star - 1 >= self.r * (self.r - 1):
            sigma = n_sq * (q_star - self.threshold_modularity(m_star - 1))
            omega = self.omega(m_star)
            if sigma >= omega:
                # Быстрый тест: цена понижения порога не меньше, чем может дать
                # лишнее окно сверху, значит m* не хуже m*-1 и второй порог
                # считать не нужно.
                note = (f'быстрый тест пройден (sigma = {float(sigma):.6g} >= '
                        f'omega = {omega}), порог m* = {m_star}')
            else:
                weight_down, windows_down = self.ladder_weight(m_star - 1)
                q_down = self.threshold_modularity(m_star - 1)
                q_up = q_star + Fraction(weight, n_sq)                 # Q(m*)
                q_dn = q_down + Fraction(weight_down, n_sq)            # Q(m*-1)
                if q_dn > q_up:                      # при равенстве остаётся m*
                    m_used, weight, windows = m_star - 1, weight_down, windows_down
                    note = (f'порог понижен до m*-1 = {m_used}: '
                            f'Q(m*-1) = {float(q_dn):.6f} > Q(m*) = {float(q_up):.6f}')
                else:
                    note = (f'сравнение показало Q(m*) = {float(q_up):.6f} >= '
                            f'Q(m*-1) = {float(q_dn):.6f}, порог m* = {m_star}')
        else:
            note = f'сравнение с m*-1 не требуется, порог m* = {m_star}'

        q_total = self.threshold_modularity(m_used) + Fraction(weight, n_sq)
        return Result(self.n, self.r, self.s, False, m_koshelev, q_koshelev,
                      m_star, q_star, m_used, tuple(windows), weight, q_total, note)

    # ───────────────────── предъявление самого разбиения ─────────────────────

    def cluster_sizes(self, result: Result) -> List[int]:
        """
        Размеры кластеров итогового разбиения — без перечисления вершин.

        Кластеры: блок B_m и слои A_{m+1}, ..., A_n, в которых учтены переносы
        (слой-приёмник окна прирастает на sum t_d, слой-источник глубины d
        теряет t_d вершин).
        """
        if result.degenerate:
            return [self.vertex_count]
        m = result.threshold
        sizes = {i: self.layer_size(i) for i in range(m + 1, self.n + 1)}
        for window in result.windows:
            sizes[window.layer] += sum(window.volumes)
            for d, t in enumerate(window.volumes, start=1):
                sizes[window.layer + d] -= t
        return [self.block_size(m)] + [sizes[i] for i in sorted(sizes)]

    def build_partition(self, result: Optional[Result] = None) -> dict:
        """
        Явное построение итогового разбиения: {ключ кластера: список вершин}.

        Ключ блока — его порог m, ключ слоя — номер слоя. Это ЕДИНСТВЕННЫЙ
        метод класса, который перечисляет вершины; он нужен лишь для того,
        чтобы предъявить разбиение на малом графе (и для независимой проверки
        в Verification). Сама оценка модулярности в нём не нуждается.

        Лестничные вершины окна с целевым слоем k и глубиной d — это вершины
        вида {k, k+1, ..., k+d} + B, где B — любое (r-1-d)-подмножество
        множества [k-1]; какие именно t_d из них переносить, не важно.
        """
        if result is None:
            result = self.optimize()
        vertices = list(combinations(range(1, self.n + 1), self.r))
        if result.degenerate:
            return {self.n: vertices}

        m = result.threshold
        partition = {m: [v for v in vertices if v[-1] <= m]}
        for i in range(m + 1, self.n + 1):
            partition[i] = [v for v in vertices if v[-1] == i]

        for window in result.windows:
            k = window.layer
            for d, t in enumerate(window.volumes, start=1):
                if t == 0:
                    continue
                series = tuple(range(k, k + d + 1))
                moved = [tuple(sorted(rest + series))
                         for rest in combinations(range(1, k), self.r - 1 - d)][:t]
                moved_set = set(moved)
                if len(moved_set) < t:
                    raise RuntimeError(f'не хватает лестничных вершин для окна {window}')
                partition[k + d] = [v for v in partition[k + d] if v not in moved_set]
                partition[k].extend(moved)
        return partition
