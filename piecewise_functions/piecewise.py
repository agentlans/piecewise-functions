"""
piecewise.py
============

Data structures and algorithms for right-continuous, scalar, piecewise
constant and piecewise linear functions ``f: R -> R``.

Interval convention
--------------------
Both :class:`PiecewiseConstant` and :class:`PiecewiseLinear` share the same
convention for how a strictly increasing list of breakpoints
``T = [T[0], T[1], ..., T[n-1]]`` partitions the real line into ``n + 1``
half-open, right-continuous intervals::

    I_0 = (-inf, T[0])
    I_i = [T[i-1], T[i])      for 1 <= i < n
    I_n = [T[n-1], +inf)

so that every real number belongs to exactly one interval. A piecewise
constant function assigns a single value ``C[i]`` to each ``I_i``; a
piecewise linear function assigns an affine map ``x -> M[i] * x + B[i]``.

Supported operations
---------------------
* ``evaluate``       -- pointwise evaluation, scalar or batched.
* ``solve``           -- inverse lookup: smallest ``x`` with ``f(x) == y``.
* ``antiderivative``   -- exact antiderivative of a piecewise constant
                          function (returns a :class:`PiecewiseLinear`).
* ``compose``          -- functional composition (elementwise ``g`` for
                          constant functions, ``f(g(x))`` for linear ones).
* ``plot``             -- quick visual sanity check via matplotlib.

Example
-------
>>> f = PiecewiseConstant(breakpoints=[0.0, 1.0], constants=[1.0, 2.0, 3.0])
>>> f(0.5)
2.0
>>> F = f.antiderivative(a=0.0)
>>> F(1.0)
2.0
"""

from __future__ import annotations

import bisect
import heapq
import math
import numbers
from typing import Callable, List, Optional, Sequence, Union

__all__ = ["PiecewiseConstant", "PiecewiseLinear"]

#: Default absolute tolerance used when deciding whether two floating point
#: values are "equal" (e.g. when merging adjacent intervals that ended up
#: with numerically identical values after a composition).
DEFAULT_TOL = 1e-12

#: A single real number, as accepted by the scalar branch of ``evaluate``.
Real = Union[int, float]


def _is_scalar(x: object) -> bool:
    """Return True if ``x`` should be treated as a single real number."""
    return isinstance(x, numbers.Real)


class PiecewiseConstant:
    """A right-continuous, piecewise constant function ``f: R -> R``.

    The function is defined by ``n`` strictly increasing breakpoints
    ``T`` and ``n + 1`` constants ``C`` such that ``f(x) == C[i]`` for
    every ``x`` in interval ``I_i`` (see module docstring for the exact
    interval definitions).

    Attributes:
        T: Strictly increasing breakpoints (length ``n``).
        C: Constant values, one per interval (length ``n + 1``).
        n: Number of breakpoints (``len(T)``).
    """

    __slots__ = ("T", "C", "n")

    def __init__(self, breakpoints: Sequence[float], constants: Sequence[float]):
        """Construct a piecewise constant function.

        Args:
            breakpoints: Strictly increasing sequence of ``n`` breakpoints.
            constants: Sequence of ``n + 1`` constant values, one per
                interval induced by ``breakpoints``.

        Raises:
            ValueError: If the lengths are inconsistent, or if
                ``breakpoints`` is not strictly increasing.
        """
        if len(constants) != len(breakpoints) + 1:
            raise ValueError(
                f"With {len(breakpoints)} breakpoints, need "
                f"{len(breakpoints) + 1} constants, got {len(constants)}."
            )
        if any(b1 >= b2 for b1, b2 in zip(breakpoints, breakpoints[1:])):
            raise ValueError("Breakpoints must be strictly increasing.")

        self.T: List[float] = list(breakpoints)
        self.C: List[float] = list(constants)
        self.n: int = len(self.T)

    # -- convenience / dunder protocol ------------------------------------

    @property
    def breakpoints(self) -> List[float]:
        """Strictly increasing list of breakpoints (alias for ``T``)."""
        return self.T

    @property
    def constants(self) -> List[float]:
        """List of per-interval constants (alias for ``C``)."""
        return self.C

    def __len__(self) -> int:
        """Number of intervals (``n + 1``)."""
        return self.n + 1

    def __call__(
        self, x: Union[float, Sequence[float]], assume_sorted: bool = True
    ) -> Union[float, List[float]]:
        """Shorthand for :meth:`evaluate`."""
        return self.evaluate(x, assume_sorted=assume_sorted)

    def __repr__(self) -> str:
        return f"PiecewiseConstant(breakpoints={self.T!r}, constants={self.C!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PiecewiseConstant):
            return NotImplemented
        return self.T == other.T and self.C == other.C

    # -- core operations ----------------------------------------------------

    def evaluate(
        self, x: Union[float, Sequence[float]], assume_sorted: bool = True
    ) -> Union[float, List[float]]:
        """Evaluate ``f`` at ``x``.

        Args:
            x: Either a single real number, or a sequence of real numbers.
            assume_sorted: Only relevant when ``x`` is a sequence. If True
                (default), ``x`` is assumed to already be sorted in
                non-decreasing order, which allows evaluation in a single
                linear sweep (O(n + m)). If False, ``x`` may be in any
                order; results are still returned in the original order,
                at the cost of an internal O(m log m) sort.

        Returns:
            ``f(x)`` if ``x`` is scalar, otherwise a list of values
            ``[f(x_0), f(x_1), ...]`` in the same order as the input.
        """
        if _is_scalar(x):
            idx = bisect.bisect_right(self.T, x)
            return self.C[idx]

        T, C, n = self.T, self.C, self.n

        if not assume_sorted:
            # Evaluate in sorted order via a single sweep, then scatter
            # the results back into their original positions.
            order = sorted(range(len(x)), key=lambda i: x[i])
            res = [0.0] * len(x)
            idx = 0
            for i in order:
                val = x[i]
                while idx < n and val >= T[idx]:
                    idx += 1
                res[i] = C[idx]
            return res

        # x is already sorted non-decreasingly: a single forward sweep
        # suffices, since the interval index is monotonically
        # non-decreasing as x increases.
        res = []
        idx = 0
        for val in x:
            while idx < n and val >= T[idx]:
                idx += 1
            res.append(C[idx])
        return res

    def solve(self, y: float, tol: float = 0.0) -> float:
        """Return the smallest ``x`` (possibly ``-inf``/``+inf``) with ``f(x) == y``.

        Because ``f`` is piecewise constant, if any interval attains the
        value ``y`` then the *leftmost* such interval determines the
        answer: its left endpoint (or ``-inf`` for the first interval).

        Args:
            y: Target value.
            tol: Absolute tolerance for the equality test. ``0.0`` (the
                default) requires exact equality, matching the original
                semantics; pass a small positive value (e.g. ``1e-9``) to
                tolerate floating point noise.

        Returns:
            The smallest ``x`` with ``f(x) == y``, or ``+inf`` if no such
            ``x`` exists.
        """
        for i, c in enumerate(self.C):
            matches = c == y if tol == 0.0 else math.isclose(c, y, abs_tol=tol)
            if matches:
                return float("-inf") if i == 0 else self.T[i - 1]
        return float("inf")

    def antiderivative(self, a: float) -> "PiecewiseLinear":
        """Return ``F(x) = integral_a^x f(u) du`` as a :class:`PiecewiseLinear`.

        ``F`` is continuous (since it's an antiderivative) and piecewise
        linear with the same breakpoints as ``f``, slope ``C[i]`` on
        interval ``I_i``.

        Args:
            a: Lower limit of integration.

        Returns:
            The antiderivative as a new :class:`PiecewiseLinear` instance.
        """
        T, C, n = self.T, self.C, self.n

        if n == 0:
            # f is a single constant C[0] over the whole real line:
            # F(x) = C[0] * (x - a) = C[0] * x - C[0] * a.
            slope = C[0]
            intercept = -C[0] * a
            return PiecewiseLinear([], [slope], [intercept])

        # Locate the interval i0 containing a.
        if a < T[0]:
            i0 = 0
        elif a >= T[-1]:
            i0 = n
        else:
            i0 = bisect.bisect_right(T, a)  # number of breakpoints <= a

        # F_br[i] will hold F(T[i]) = integral_a^{T[i]} f(u) du.
        F_br = [0.0] * n

        # Sweep forward from a to accumulate F at breakpoints to the right.
        if i0 <= n - 1:
            F_br[i0] = C[i0] * (T[i0] - a)
            for i in range(i0 + 1, n):
                F_br[i] = F_br[i - 1] + C[i] * (T[i] - T[i - 1])

        # Sweep backward from a to accumulate F at breakpoints to the left.
        if i0 >= 1:
            F_br[i0 - 1] = C[i0] * (T[i0 - 1] - a)
            for i in range(i0 - 2, -1, -1):
                F_br[i] = F_br[i + 1] - C[i + 1] * (T[i + 1] - T[i])

        # Convert breakpoint values into (slope, intercept) pairs per
        # interval, using continuity of F: F(x) = C[i] * x + B[i].
        B = [0.0] * (n + 1)
        B[0] = F_br[0] - C[0] * T[0]
        for i in range(1, n):
            B[i] = F_br[i - 1] - C[i] * T[i - 1]
        B[n] = F_br[n - 1] - C[n] * T[n - 1]

        return PiecewiseLinear(breakpoints=T, slopes=C, intercepts=B)

    @staticmethod
    def compose(
        functions: Sequence["PiecewiseConstant"],
        g: Callable[[List[float]], float],
        tol: float = DEFAULT_TOL,
    ) -> "PiecewiseConstant":
        """Combine several piecewise constant functions with ``g``.

        Computes ``h(x) = g(f_0(x), f_1(x), ..., f_{m-1}(x))`` for a list
        of piecewise constant functions and an arbitrary combining
        function ``g`` (e.g. ``sum``, ``max``, or any custom callable that
        takes a list of ``m`` values and returns a single number).

        The result is built by sweeping all breakpoints of all input
        functions in increasing order (via a heap), in
        ``O(N log m)`` time where ``N`` is the total number of breakpoints
        across all inputs and ``m = len(functions)``.

        Args:
            functions: Non-empty sequence of :class:`PiecewiseConstant`
                instances to combine.
            g: Callable mapping a list of ``m`` current values to a single
                combined value.
            tol: Absolute tolerance used to merge adjacent intervals whose
                combined values end up numerically equal.

        Returns:
            A new :class:`PiecewiseConstant` representing ``h``.

        Raises:
            ValueError: If ``functions`` is empty.
        """
        m = len(functions)
        if m == 0:
            raise ValueError("At least one function required.")

        # Current value of each input function, updated as we sweep.
        curr = [f.C[0] for f in functions]

        # Min-heap of (breakpoint, function_index, breakpoint_index) used
        # to process all breakpoints, across all functions, in order.
        heap: List[tuple] = []
        for j, f in enumerate(functions):
            if f.n > 0:
                heapq.heappush(heap, (f.T[0], j, 0))

        raw_breaks: List[float] = []
        raw_vals: List[float] = [g(curr[:])]  # value on the first interval

        while heap:
            b, j, k = heapq.heappop(heap)
            curr[j] = functions[j].C[k + 1]

            # Schedule the next breakpoint of function j, if any remain.
            if k + 2 < len(functions[j].C):
                heapq.heappush(heap, (functions[j].T[k + 1], j, k + 1))

            # Only record a new interval once *all* functions sharing
            # this breakpoint have been processed.
            if not heap or heap[0][0] > b:
                raw_breaks.append(b)
                raw_vals.append(g(curr[:]))

        # Merge adjacent intervals whose values are numerically equal.
        clean_breaks: List[float] = []
        clean_vals: List[float] = [raw_vals[0]]
        for i, brk in enumerate(raw_breaks):
            if math.isclose(raw_vals[i + 1], clean_vals[-1], abs_tol=tol):
                continue
            clean_breaks.append(brk)
            clean_vals.append(raw_vals[i + 1])

        return PiecewiseConstant(clean_breaks, clean_vals)

    def plot(
        self,
        x_min: Optional[float] = None,
        x_max: Optional[float] = None,
        padding: float = 2.0,
    ) -> None:
        """Plot the function with matplotlib.

        Open/closed interval endpoints are drawn as hollow/filled circles
        respectively, and the two unbounded outer intervals are drawn
        dashed.

        Args:
            x_min: Left edge of the plotted range. Defaults to
                ``T[0] - padding`` (or ``-5`` if there are no breakpoints).
            x_max: Right edge of the plotted range. Defaults to
                ``T[-1] + padding`` (or ``5`` if there are no breakpoints).
            padding: Extra horizontal margin added around the breakpoints
                when ``x_min``/``x_max`` are not given.
        """
        import matplotlib.pyplot as plt  # local import: optional dependency

        T, C, n = self.T, self.C, self.n

        plt.figure(figsize=(10, 4))

        if n == 0:
            lo = -5.0 if x_min is None else x_min
            hi = 5.0 if x_max is None else x_max
            plt.hlines(C[0], lo, hi, colors="blue", linestyles="-", linewidth=2)
        else:
            lo = T[0] - padding if x_min is None else x_min
            hi = T[-1] + padding if x_max is None else x_max
            bounds = [lo] + T + [hi]
            for i in range(n + 1):
                left, right, val = bounds[i], bounds[i + 1], C[i]
                style = "--" if i in (0, n) else "-"
                plt.plot([left, right], [val, val], color="blue", linestyle=style, linewidth=2)
                if i > 0:
                    plt.plot(left, val, "o", color="blue", markersize=6)
                if i < n:
                    plt.plot(
                        right, val, "o", markerfacecolor="white",
                        markeredgecolor="blue", markersize=6,
                    )

        plt.axhline(0, color="black", linewidth=0.5, linestyle=":")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.title("Piecewise Constant Function")
        plt.show()


class PiecewiseLinear:
    """A right-continuous, piecewise linear function ``g: R -> R``.

    On interval ``I_i`` (using the same interval convention as
    :class:`PiecewiseConstant`) the function is
    ``g(x) = M[i] * x + B[i]``.

    Attributes:
        T: Strictly increasing breakpoints (length ``n``).
        M: Per-interval slopes (length ``n + 1``).
        B: Per-interval intercepts (length ``n + 1``).
        n: Number of breakpoints (``len(T)``).
    """

    __slots__ = ("T", "M", "B", "n")

    def __init__(
        self,
        breakpoints: Sequence[float],
        slopes: Sequence[float],
        intercepts: Sequence[float],
    ):
        """Construct a piecewise linear function.

        Args:
            breakpoints: Strictly increasing sequence of ``n`` breakpoints.
            slopes: Sequence of ``n + 1`` slopes, one per interval.
            intercepts: Sequence of ``n + 1`` intercepts, one per interval.

        Raises:
            ValueError: If the lengths are inconsistent, or if
                ``breakpoints`` is not strictly increasing.
        """
        if len(slopes) != len(breakpoints) + 1 or len(intercepts) != len(breakpoints) + 1:
            raise ValueError(
                f"With {len(breakpoints)} breakpoints, need "
                f"{len(breakpoints) + 1} slopes and intercepts, got "
                f"{len(slopes)} slopes and {len(intercepts)} intercepts."
            )
        if any(b1 >= b2 for b1, b2 in zip(breakpoints, breakpoints[1:])):
            raise ValueError("Breakpoints must be strictly increasing.")

        self.T: List[float] = list(breakpoints)
        self.M: List[float] = list(slopes)
        self.B: List[float] = list(intercepts)
        self.n: int = len(self.T)

    # -- convenience / dunder protocol ------------------------------------

    @property
    def breakpoints(self) -> List[float]:
        """Strictly increasing list of breakpoints (alias for ``T``)."""
        return self.T

    @property
    def slopes(self) -> List[float]:
        """List of per-interval slopes (alias for ``M``)."""
        return self.M

    @property
    def intercepts(self) -> List[float]:
        """List of per-interval intercepts (alias for ``B``)."""
        return self.B

    def __len__(self) -> int:
        """Number of intervals (``n + 1``)."""
        return self.n + 1

    def __call__(
        self, x: Union[float, Sequence[float]], assume_sorted: bool = True
    ) -> Union[float, List[float]]:
        """Shorthand for :meth:`evaluate`."""
        return self.evaluate(x, assume_sorted=assume_sorted)

    def __repr__(self) -> str:
        return (
            f"PiecewiseLinear(breakpoints={self.T!r}, slopes={self.M!r}, "
            f"intercepts={self.B!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PiecewiseLinear):
            return NotImplemented
        return self.T == other.T and self.M == other.M and self.B == other.B

    # -- core operations ----------------------------------------------------

    def evaluate(
        self, x: Union[float, Sequence[float]], assume_sorted: bool = True
    ) -> Union[float, List[float]]:
        """Evaluate ``g`` at ``x``.

        Args:
            x: Either a single real number, or a sequence of real numbers.
            assume_sorted: Only relevant when ``x`` is a sequence. If True
                (default), ``x`` is assumed sorted non-decreasingly,
                enabling a single O(n + m) sweep. If False, ``x`` may be
                in any order; results are returned in the original order.

        Returns:
            ``g(x)`` if ``x`` is scalar, otherwise a list of values in the
            same order as the input.
        """
        if _is_scalar(x):
            idx = bisect.bisect_right(self.T, x)
            return self.M[idx] * x + self.B[idx]

        T, M, B, n = self.T, self.M, self.B, self.n

        if not assume_sorted:
            order = sorted(range(len(x)), key=lambda i: x[i])
            res = [0.0] * len(x)
            idx = 0
            for i in order:
                val = x[i]
                while idx < n and val >= T[idx]:
                    idx += 1
                res[i] = M[idx] * val + B[idx]
            return res

        res = []
        idx = 0
        for val in x:
            while idx < n and val >= T[idx]:
                idx += 1
            res.append(M[idx] * val + B[idx])
        return res

    def solve(self, y: float) -> float:
        """Return the smallest ``x`` (possibly ``-inf``/``+inf``) with ``g(x) == y``.

        Each interval contributes at most one candidate solution (since
        ``g`` restricted to an interval is affine); the intervals are
        checked left to right and the first valid candidate is returned.

        Args:
            y: Target value.

        Returns:
            The smallest ``x`` with ``g(x) == y``, or ``+inf`` if no such
            ``x`` exists.
        """
        T, M, B, n = self.T, self.M, self.B, self.n

        # Interval I_0 = (-inf, T[0]).
        if M[0] == 0:
            if B[0] == y:
                return float("-inf")
        else:
            x0 = (y - B[0]) / M[0]
            if x0 < T[0]:
                return x0

        # Middle intervals I_i = [T[i-1], T[i]) for i = 1 .. n-1.
        for i in range(1, n):
            if M[i] == 0:
                if B[i] == y:
                    return T[i - 1]
            else:
                xi = (y - B[i]) / M[i]
                if T[i - 1] <= xi < T[i]:
                    return xi

        # Last interval I_n = [T[n-1], +inf).
        if M[n] == 0:
            if B[n] == y:
                return T[n - 1]
        else:
            xn = (y - B[n]) / M[n]
            if xn >= T[n - 1]:
                return xn

        return float("inf")

    @staticmethod
    def _find_interval(x: float, T: Sequence[float], n: int) -> int:
        """Return the index ``i`` of the interval ``I_i`` containing ``x``."""
        if n == 0:
            return 0
        if x < T[0]:
            return 0
        return bisect.bisect_right(T, x)

    def compose(self, g: "PiecewiseLinear", tol: float = DEFAULT_TOL) -> "PiecewiseLinear":
        """Return ``h(x) = self(g(x))``, i.e. ``f`` composed with ``g``.

        Since both ``self`` (``f``) and ``g`` are piecewise linear, ``h``
        is also piecewise linear. Its breakpoints are the union of:

        * every breakpoint of ``g`` (where ``g``'s formula changes), and
        * every ``x`` at which ``g(x)`` crosses a breakpoint of ``f``
          (where ``f``'s formula changes, from the perspective of ``g``'s
          output).

        Args:
            g: The inner function.
            tol: Absolute tolerance used both to deduplicate candidate
                breakpoints and to merge adjacent intervals of ``h`` that
                end up with numerically identical slope and intercept.

        Returns:
            A new :class:`PiecewiseLinear` representing ``h``.
        """
        T_f, M_f, B_f, n_f = self.T, self.M, self.B, self.n
        T_g, M_g, B_g, n_g = g.T, g.M, g.B, g.n

        # Phase 1: collect candidate breakpoints of h.
        X: List[float] = list(T_g)
        for i in range(n_g + 1):
            m, c = M_g[i], B_g[i]
            left = float("-inf") if i == 0 else T_g[i - 1]
            right = float("inf") if i == n_g else T_g[i]
            if m != 0:
                for t in T_f:
                    x0 = (t - c) / m
                    if left < x0 < right:
                        X.append(x0)

        # Phase 2: sort and deduplicate.
        X.sort()
        dedup: List[float] = []
        for val in X:
            if not dedup or not math.isclose(val, dedup[-1], abs_tol=tol):
                dedup.append(val)
        X = dedup

        # Base case: no candidate breakpoints means h is a single affine
        # function everywhere (g is globally constant, or f has no
        # breakpoints for g's output to cross).
        if not X:
            x_test = 0.0
            y_test = M_g[0] * x_test + B_g[0]
            i_f = self._find_interval(y_test, T_f, n_f)
            m_h = M_f[i_f] * M_g[0]
            c_h = M_f[i_f] * B_g[0] + B_f[i_f]
            return PiecewiseLinear([], [m_h], [c_h])

        # Phase 3: sweep the intervals between consecutive candidate
        # breakpoints, sampling a representative test point in each.
        N = len(X)
        M_h: List[float] = []
        B_h: List[float] = []
        for k in range(N + 1):
            if k == 0:
                x_test = X[0] - 1.0
            elif k == N:
                x_test = X[N - 1] + 1.0
            else:
                x_test = (X[k - 1] + X[k]) / 2.0

            i_g = self._find_interval(x_test, T_g, n_g)
            y = M_g[i_g] * x_test + B_g[i_g]
            i_f = self._find_interval(y, T_f, n_f)

            M_h.append(M_f[i_f] * M_g[i_g])
            B_h.append(M_f[i_f] * B_g[i_g] + B_f[i_f])

        # Phase 4: merge adjacent intervals with identical (slope, intercept).
        clean_T: List[float] = []
        clean_M: List[float] = [M_h[0]]
        clean_B: List[float] = [B_h[0]]
        for idx in range(N):
            if (
                math.isclose(M_h[idx + 1], clean_M[-1], abs_tol=tol)
                and math.isclose(B_h[idx + 1], clean_B[-1], abs_tol=tol)
            ):
                continue
            clean_T.append(X[idx])
            clean_M.append(M_h[idx + 1])
            clean_B.append(B_h[idx + 1])

        return PiecewiseLinear(clean_T, clean_M, clean_B)

    def plot(
        self,
        x_min: Optional[float] = None,
        x_max: Optional[float] = None,
        padding: float = 2.0,
        resolution: int = 100,
    ) -> None:
        """Plot the function with matplotlib.

        Open/closed interval endpoints are drawn as hollow/filled circles
        respectively, and the two unbounded outer intervals are drawn
        dashed.

        Args:
            x_min: Left edge of the plotted range. Defaults to
                ``T[0] - padding`` (or ``-5`` if there are no breakpoints).
            x_max: Right edge of the plotted range. Defaults to
                ``T[-1] + padding`` (or ``5`` if there are no breakpoints).
            padding: Extra horizontal margin added around the breakpoints
                when ``x_min``/``x_max`` are not given.
            resolution: Number of line segments used to draw each interval.
        """
        import matplotlib.pyplot as plt  # local import: optional dependency

        T, M, B, n = self.T, self.M, self.B, self.n

        plt.figure(figsize=(10, 4))

        if n == 0:
            lo = -5.0 if x_min is None else x_min
            hi = 5.0 if x_max is None else x_max
            xs = [lo + (hi - lo) * j / resolution for j in range(resolution + 1)]
            ys = [M[0] * xv + B[0] for xv in xs]
            plt.plot(xs, ys, color="crimson", linewidth=2)
        else:
            lo = T[0] - padding if x_min is None else x_min
            hi = T[-1] + padding if x_max is None else x_max
            bounds = [lo] + T + [hi]
            for i in range(n + 1):
                left, right = bounds[i], bounds[i + 1]
                xs = [left + (right - left) * j / resolution for j in range(resolution + 1)]
                ys = [M[i] * xv + B[i] for xv in xs]
                style = "--" if i in (0, n) else "-"
                plt.plot(xs, ys, color="crimson", linestyle=style, linewidth=2)
                if i > 0:
                    plt.plot(left, M[i] * left + B[i], "o", color="crimson", markersize=6)
                if i < n:
                    plt.plot(
                        right, M[i] * right + B[i], "o",
                        markerfacecolor="white", markeredgecolor="crimson", markersize=6,
                    )

        plt.axhline(0, color="black", linewidth=0.5, linestyle=":")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.title("Piecewise Linear Function")
        plt.show()
