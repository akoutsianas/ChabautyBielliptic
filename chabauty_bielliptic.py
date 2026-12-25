r"""
Rational points on bielliptic genus 2 curves

This module computes the set `X(\QQ)` of rational points on a genus `2` curve

.. MATH::

    X:\ y^2 = f(x) = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0, \qquad a_i \in \ZZ.

The curve `X` maps to the two elliptic curves

.. MATH::

    E_1:\ y^2 = x^3 + a_4 x^2 + a_2 a_6 x + a_0 a_6^2, \qquad
    E_2:\ y^2 = x^3 + a_2 x^2 + a_0 a_4 x + a_0^2 a_6

by `\phi_1(x, y) = (a_6 x^2, a_6 y)` and `\phi_2(x, y) = (a_0/x^2, a_0 y/x^3)`.

Two methods are available. Choose one with the argument ``method`` of
:class:`ChabautyBielliptic`:

- ``method="elliptic_curve_chabauty"`` gives an
  :class:`EllipticChabautyBielliptic` object (Flynn and Wetherell [FW1999]_).
  Every rational point of `X` gives a point with rational first coordinate on
  an auxiliary elliptic curve `W` over a number field `K`. When `W(K)` has
  rank `r` smaller than `[K:\QQ]`, these points are found with `p`-adic power
  series: with Strassmann's theorem when `r = 1`, and otherwise (or when
  Strassmann's theorem is not enough) with Lemma 4.1 of Bruin [Bru2003]_ at
  several primes and the Mordell--Weil sieve of Mourão [Mou2014]_, Theorem
  4.1. So `W(K)` may have rank `2` over a cubic field `K`.

- ``method="quadratic_chabauty"`` gives a
  :class:`QuadraticChabautyBielliptic` object (Bianchi and Padurariu
  [BP2024]_). When `E_1(\QQ)` and `E_2(\QQ)` have rank `1`, it computes the
  `p`-adic points of `X` where a quadratic Chabauty function takes its values
  in a finite set `\Omega`. Then the Mordell--Weil sieve [BS2010]_ rules out
  the `p`-adic points that are not rational, whenever it can.

With both methods, ``solve()`` first checks whether `E_1(\QQ)` or `E_2(\QQ)`
has rank `0`. In that case `X(\QQ)` is the preimage of finitely many torsion
points, and no `p`-adic computation is needed.

``solve()`` returns two lists. The first one contains rational points of `X`.
When the second list is empty, the first list is the whole set `X(\QQ)`.

This file is plain Python that imports from ``sage.all``. In Sage, use
``load("chabauty_bielliptic.py")`` or
``from chabauty_bielliptic import ChabautyBielliptic``.

EXAMPLES:

The curve of [FW1999]_, Example 3.1::

    sage: R.<x> = QQ[]
    sage: H = HyperellipticCurve(x^6 + x^2 + 1)
    sage: C = ChabautyBielliptic(H, method="elliptic_curve_chabauty")
    sage: C
    Elliptic curve Chabauty (Flynn-Wetherell) on Hyperelliptic Curve over Rational Field defined by y^2 = x^6 + x^2 + 1
    sage: points, unresolved = C.solve()    # long time
    sage: points                             # long time
    [(-1/2 : -9/8 : 1),
     (-1/2 : 9/8 : 1),
     (0 : -1 : 1),
     (0 : 1 : 1),
     (1/2 : -9/8 : 1),
     (1/2 : 9/8 : 1),
     (1 : -1 : 0),
     (1 : 1 : 0)]
    sage: unresolved                         # long time
    []

A curve where `E_1(\QQ)` has rank `0`, so that no Chabauty computation is
needed::

    sage: H = HyperellipticCurve(x^6 + 1)
    sage: C = ChabautyBielliptic(H, method="quadratic_chabauty")
    sage: C.ranks()
    (0, 0)
    sage: C.solve()
    ([(0 : -1 : 1), (0 : 1 : 1), (1 : -1 : 0), (1 : 1 : 0)], [])

REFERENCES:

.. [FW1999] E. V. Flynn and J. L. Wetherell, *Finding rational points on
   bielliptic genus 2 curves*, Manuscripta Math. 100 (1999), 519--533.

.. [BP2024] F. Bianchi and O. Padurariu, *Rational points on rank 2 genus 2
   bielliptic curves in the LMFDB*, LuCaNT: LMFDB, Computation, and Number
   Theory, Contemp. Math. 796 (2024), 215--242.

.. [Bia2020] F. Bianchi, *Quadratic Chabauty for (bi)elliptic curves and
   Kim's conjecture*, Algebra Number Theory 14 (2020), 2369--2416.

.. [BD2018] J. S. Balakrishnan and N. Dogra, *Quadratic Chabauty and rational
   points I: p-adic heights*, Duke Math. J. 167 (2018), 1981--2038.

.. [BS2010] N. Bruin and M. Stoll, *The Mordell--Weil sieve: proving
   non-existence of rational points on curves*, LMS J. Comput. Math. 13
   (2010), 272--306.

.. [Bru2003] N. Bruin, *Chabauty methods using elliptic curves*, J. Reine
   Angew. Math. 562 (2003), 27--49.

.. [Mou2014] M. Mourão, *Extending elliptic curve Chabauty to higher genus
   curves*, Manuscripta Math. 143 (2014), 355--377.

The quadratic Chabauty part follows the code of F. Bianchi,
https://github.com/bianchifrancesca/QC_bielliptic .
"""

import itertools
import math
import warnings
from array import array
from pathlib import Path

from sage.all import (QQ, ZZ, RR, GF, Qp, Qq, O, Infinity, Integer,
                      EllipticCurve, HyperellipticCurve, KodairaSymbol,
                      LaurentSeriesRing, NumberField, PolynomialRing,
                      PowerSeriesRing, algdep, ceil, floor, genus2reduction,
                      lcm, log, matrix, pari, prime_range, prod, vector)
from sage.rings.padics.padic_generic import pAdicGeneric


# ======================================================================
# Small helpers
# ======================================================================

def _unique(seq):
    r"""
    Return the elements of ``seq`` without repetitions, in their first order.

    Two elements count as equal when ``==`` says so. This is the right notion
    for `p`-adic numbers, whose hash values may differ even when they are
    equal up to the working precision.

    EXAMPLES::

        sage: _unique([3, 1, 3, 2, 1])
        [3, 1, 2]
    """
    out = []
    for a in seq:
        if not any(a == b for b in out):
            out.append(a)
    return out


def _same_point(P, Q):
    r"""
    Return ``True`` if the points ``P`` and ``Q`` of a curve `y^2 = f(x)` (over
    `\QQ` or `\QQ_p`) are equal, comparing their normalised coordinates.

    For `p`-adic points, equality is up to the precision of the coordinates.
    This does not use ``==`` of points, which is not reliable for `p`-adic
    coordinates: it can say that two points with the same coordinates are
    different.

    EXAMPLES::

        sage: R.<x> = QQ[]
        sage: HQp = HyperellipticCurve(x^6 + x^2 + 1).change_ring(Qp(5, 10))
        sage: P = HQp(1/2, 9/8)
        sage: Q = HQp.point([P[0] + O(5^3), P[1], 1], check=False)
        sage: _same_point(P, Q), _same_point(P, HQp(1/2, -9/8))
        (True, False)
    """
    if (P[2] == 0) != (Q[2] == 0):
        return False
    if P[2] == 0:
        return P[1] / P[0]**3 == Q[1] / Q[0]**3
    return P[0] / P[2] == Q[0] / Q[2] and P[1] / P[2]**3 == Q[1] / Q[2]**3


def _point_key(P):
    r"""
    Return a key for the point ``P`` of a curve `y^2 = f(x)` over `\QQ` or
    `\QQ_p`: points that are equal have the same key.

    For a rational point the key is given by its normalised coordinates. For a
    `p`-adic point it is its reduction modulo `p`, or ``None`` if the
    precision of ``P`` is too small to compute it.

    EXAMPLES::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 + x^2 + 1)
        sage: _point_key(H(1/2, 9/8)), _point_key(H(1, -1, 0))
        ((1/2, 9/8), ('infinity', -1))
        sage: HQp = H.change_ring(Qp(5, 10))
        sage: _point_key(HQp(1/2, 9/8)), _point_key(HQp(1/5, HQp.lift_x(1/5)[1]))
        ((3, 3), ('infinity', 1))
    """
    x, y, z = P[0], P[1], P[2]
    if not isinstance(x.parent(), pAdicGeneric):
        if z == 0:
            return ("infinity", y / x**3)
        return (x / z, y / z**3)
    try:
        if z == 0:
            return ("infinity", (y / x**3).residue())
        x, y = x / z, y / z**3
        if x.valuation() < 0:
            # P reduces to a point at infinity
            return ("infinity", (y / x**3).residue())
        return (x.residue(), y.residue())
    except (ValueError, ArithmeticError, TypeError, ZeroDivisionError):
        # not enough precision to reduce P
        return None


class _PointSet:
    r"""
    A set of points of a curve `y^2 = f(x)` over `\QQ` or `\QQ_p`, where two
    points are the same if :func:`_same_point` says so.

    A new point is compared only with the points that have the same
    :func:`_point_key`. Quadratic Chabauty can find thousands of `p`-adic
    points, and comparing every pair of them takes minutes.

    EXAMPLES::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 + x^2 + 1)
        sage: S = _PointSet()
        sage: S.add(H(0, 1))
        sage: H(0, 1) in S, H(0, -1) in S
        (True, False)
    """
    def __init__(self):
        self._buckets = {}
        self._points = []

    def __contains__(self, P):
        key = _point_key(P)
        if key is None:
            candidates = self._points
        else:
            candidates = self._buckets.get(key, []) + self._buckets.get(None, [])
        return any(_same_point(P, Q) for Q in candidates)

    def add(self, P):
        self._buckets.setdefault(_point_key(P), []).append(P)
        self._points.append(P)


def _unique_points(points):
    r"""
    Return the points without repetitions, in their first order.

    EXAMPLES::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 + x^2 + 1)
        sage: _unique_points([H(0, 1), H(1, 1, 0), H(0, 1)])
        [(0 : 1 : 1), (1 : 1 : 0)]
    """
    seen = _PointSet()
    out = []
    for P in points:
        if P not in seen:
            seen.add(P)
            out.append(P)
    return out


def _valuation(c, q):
    r"""
    Return the `q`-adic valuation of ``c``, a rational number or an element of
    `\QQ_q`.

    EXAMPLES::

        sage: _valuation(QQ(18), 3), _valuation(Qp(3, 10)(18), 3), _valuation(0, 3)
        (2, 2, +Infinity)
    """
    if isinstance(c.parent() if hasattr(c, "parent") else None, pAdicGeneric):
        return c.valuation()
    return QQ(c).valuation(q)


def _strassmann_bound(coefficients, tail_valuation):
    r"""
    Return the bound of Strassmann's theorem for a `p`-adic power series.

    Let `\theta(n) = \sum_k c_k n^k` with `c_k \in \ZZ_p` and `c_k \to 0`.
    Strassmann's theorem says that `\theta` has at most `\ell` zeros in
    `\ZZ_p`, counted with multiplicity, where `\ell` is the largest index with
    `v(c_\ell) = \min_k v(c_k)`.

    INPUT:

    - ``coefficients`` -- the `p`-adic numbers `c_0, \dots, c_M`, with their
      precision
    - ``tail_valuation`` -- a lower bound for `v(c_k)` for all `k > M`

    OUTPUT: the integer `\ell`, or ``None`` when the known precision does not
    determine it.

    EXAMPLES::

        sage: K = Qp(5, 10)
        sage: _strassmann_bound([K(5), K(1), K(25)], 3)
        1
        sage: _strassmann_bound([K(0), K(0), K(5), K(5)], 2)
        3
        sage: _strassmann_bound([K(25), K(25)], 2) is None
        True
        sage: _strassmann_bound([K(0).add_bigoh(3), K(0).add_bigoh(4)], 5) is None
        True
    """
    prec = min(c.precision_absolute() for c in coefficients)
    vals = [Infinity if c.is_zero() else c.valuation() for c in coefficients]
    vmin = min(vals)
    if vmin >= prec or vmin >= tail_valuation:
        return None
    return max(k for k, v in enumerate(vals) if v == vmin)


def _independent_points(E, points, tol=1e-8):
    r"""
    Return a maximal subset of ``points`` that is linearly independent in
    `E(K)/E(K)_{\mathrm{tors}}`.

    The test uses the determinant of the canonical height pairing matrix, so
    it is numerical. The points of small height are tried first.

    EXAMPLES::

        sage: E = EllipticCurve("389a1")
        sage: P, Q = E.gens()
        sage: _independent_points(E, [2*P, P, P + Q, E(0)]) == [P, P + Q]
        True
    """
    pts = [P for P in points if not P.is_zero() and P.has_infinite_order()]
    pts.sort(key=lambda P: P.height())
    basis = []
    for P in pts:
        M = E.height_pairing_matrix(basis + [P])
        scale = 1
        for i in range(M.nrows()):
            scale *= M[i, i]
        if M.determinant() > tol * scale:
            basis.append(P)
    return basis


def _hermite_power(n):
    r"""
    Return an upper bound for `\gamma_n^n`, where `\gamma_n` is the Hermite
    constant: every lattice of rank `n` with Gram determinant `D` has a
    nonzero vector `v` with `v \cdot v \le \gamma_n D^{1/n}`.

    The values are exact for `n \le 8`; for larger `n` this uses
    `\gamma_n \le 1 + n/4`.

    EXAMPLES::

        sage: [_hermite_power(n) for n in range(1, 5)]
        [1, 4/3, 2, 4]
    """
    exact = [1, 1, QQ(4) / 3, 2, 4, 8, QQ(64) / 3, 64, 256]
    return exact[n] if n < len(exact) else (1 + QQ(n) / 4)**n


def _saturation(E, points):
    r"""
    Return a basis of the saturation in `E(K)` of the subgroup generated by
    ``points`` (independent points of infinite order on the elliptic curve
    ``E``).

    Over `\QQ` this is Sage's ``E.saturation(points)`` (mwrank). Over a number
    field, Sage needs a lower bound `\lambda` for the canonical height of the
    points of infinite order, and it saturates at the primes up to the bound
    `\sqrt{\mathrm{Reg}/\lambda^n}` for the index, where `n` is the number of
    points. This function changes two things:

    - The bound `\lambda` is computed on a global minimal model (which may be
      semi-global), and the points are saturated there. Whether points are
      saturated does not depend on the model, but Sage's bound `\lambda` is
      much faster on a minimal model. On other models it can take more than
      ten minutes, or fail in Sage 10.10 (a numerical step gives ``nan``).
      If the minimal model fails, the model ``E`` itself is used.
    - The bound for the index is `\sqrt{\gamma_n^n \mathrm{Reg}/\lambda^n}`,
      with the Hermite constant `\gamma_n` (see :func:`_hermite_power`). The
      saturated lattice `\Lambda` has determinant `\mathrm{Reg}/m^2`, where
      `m` is the index, and its shortest vector has height at least
      `\lambda`, so `\lambda^n \le \gamma_n^n \mathrm{Reg}/m^2`. Sage leaves
      out `\gamma_n^n`, which is larger than `1` for `n \ge 2`.

    EXAMPLES:

    An auxiliary curve of `y^2 = 39x^6 - 180x^4 + 251x^2 - 94` (curve 107 of
    ``tests/bp_lmfdb_curves.json``), over `K = \QQ(\beta) = \QQ(\sqrt{3})`.
    Sage 10.10 fails on this model::

        sage: R.<u> = QQ[]
        sage: K.<beta> = NumberField(u^2 + 204*u + 7332)
        sage: E = EllipticCurve(K, [0, 13254*beta + 1528628, 0, 624599168*beta + 176136965376, 0])
        sage: P1 = E(-2209*beta - 48598, -1038230*beta - 152412164)
        sage: P2 = E(-8836*beta - 830584, -3322336*beta - 312299584)
        sage: E.saturation([P1, P2])
        Traceback (most recent call last):
        ...
        ValueError: No point with x-coordinate nan on Elliptic Curve defined by ...
        sage: gens = _saturation(E, [P1, P2])
        sage: len(gens), all(P.curve() is E for P in gens)
        (2, True)
    """
    K = E.base_ring()
    if K is QQ:
        return list(E.saturation(points)[0])
    models = []
    try:
        models.append(E.global_minimal_model(semi_global=True))
    except (ValueError, ArithmeticError, RuntimeError, NotImplementedError):
        pass
    models.append(E)
    error = None
    for M in models:
        try:
            to_M, from_M = E.isomorphism_to(M), M.isomorphism_to(E)
            pts = [to_M(P) for P in points]
            lam = M.height_function().min(0.5, 3)
            bound = lam**len(pts) / _hermite_power(len(pts))
            return [from_M(P) for P in M.saturation(pts, lower_ht_bound=bound)[0]]
        except (ValueError, ArithmeticError, RuntimeError) as err:
            error = err
    raise error


# ----------------------------------------------------------------------
# Elliptic curves over small prime fields (for the Mordell-Weil sieve)
# ----------------------------------------------------------------------
#
# The Mordell-Weil sieve needs thousands of additions on E(F_v) for many
# small primes v. Python integers are much faster for this than Sage's points.

def _ec_add_mod(P, Q, c, v):
    r"""
    Return `P + Q` on the elliptic curve `y^2 = x^3 + c_0 x^2 + c_1 x + c_2`
    over `\GF{v}`, where `v` is an odd prime.

    A point is a pair of integers in `[0, v)`, or ``None`` for the point at
    infinity.

    EXAMPLES::

        sage: E = EllipticCurve(GF(7), [0, 2, 0, 1, 1])
        sage: E(0, 1) + E(3, 0), E(0, 1) + E(0, 1)
        ((6 : 1 : 1), (0 : 6 : 1))
        sage: _ec_add_mod((0, 1), (3, 0), (2, 1, 1), 7), _ec_add_mod((0, 1), (0, 1), (2, 1, 1), 7)
        ((6, 1), (0, 6))
        sage: _ec_add_mod((0, 1), (0, 6), (2, 1, 1), 7) is None
        True
    """
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % v == 0:
            return None
        lam = (3 * x1 * x1 + 2 * c[0] * x1 + c[1]) * pow(2 * y1, -1, v) % v
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, v) % v
    x3 = (lam * lam - c[0] - x1 - x2) % v
    return (x3, (lam * (x1 - x3) - y1) % v)


def _reduce_point_mod(R, v):
    r"""
    Return the reduction modulo the prime `v` of the rational point ``R`` of an
    elliptic curve with integral coefficients: a pair of integers in `[0, v)`,
    or ``None`` for the point at infinity.

    EXAMPLES::

        sage: E = EllipticCurve([0, -2, 0, -7, 4])
        sage: P = 3 * E(0, 2); P
        (-14048/6561 : 29350/531441 : 1)
        sage: _reduce_point_mod(P, 101), E.change_ring(GF(101))(P)
        ((78, 26), (78 : 26 : 1))
        sage: _reduce_point_mod(P, 3) is None
        True
    """
    if R.is_zero():
        return None
    x, y = QQ(R[0] / R[2]), QQ(R[1] / R[2])
    if x.denominator() % v == 0:
        return None
    return (int(x.numerator() * x.denominator().inverse_mod(v) % v),
            int(y.numerator() * y.denominator().inverse_mod(v) % v))


# ----------------------------------------------------------------------
# Lattices in Z^r (for the Mordell-Weil sieve of elliptic curve Chabauty)
# ----------------------------------------------------------------------
#
# A lattice of rank r in Z^r is stored by the rows of its Hermite normal
# form: r tuples of Python integers, upper triangular with positive diagonal.
# A residue modulo the lattice is stored by its representative in the box
# 0 <= w_i < H_ii.

def _hnf(rows, r):
    r"""
    Return the Hermite normal form of the lattice spanned by ``rows`` in
    `\ZZ^r`, as a list of `r` tuples. The lattice must have rank `r`.

    EXAMPLES::

        sage: _hnf([(4, 2), (0, 6), (8, 10)], 2)
        [(4, 2), (0, 6)]
        sage: _hnf([(2, 1), (1, 1)], 2)
        [(1, 0), (0, 1)]
    """
    H = matrix(ZZ, len(rows), r, rows).hermite_form(include_zero_rows=False)
    if H.nrows() != r:
        raise ValueError("the lattice does not have rank %s" % r)
    return [tuple(int(c) for c in row) for row in H.rows()]


def _reduce_mod(v, H):
    r"""
    Return the representative of the vector ``v`` modulo the lattice with
    Hermite normal form ``H``: the vector `w \equiv v` with `0 \le w_i <
    H_{ii}`.

    EXAMPLES::

        sage: _reduce_mod((7, -1), [(4, 2), (0, 6)])
        (3, 3)
    """
    w = list(v)
    for i, row in enumerate(H):
        q = w[i] // row[i]
        if q:
            w = [a - q * b for a, b in zip(w, row)]
    return tuple(w)


def _decompose(v, H):
    r"""
    Return ``(k, n)`` with `v = k + \sum_j n_j H_j`, where `H_j` are the rows
    of the Hermite normal form ``H`` and `k` is the representative of `v`
    given by :func:`_reduce_mod`.

    EXAMPLES::

        sage: _decompose((7, -1), [(4, 2), (0, 6)])
        ((3, 3), (1, -1))
    """
    w = list(v)
    n = []
    for i, row in enumerate(H):
        q = w[i] // row[i]
        n.append(q)
        if q:
            w = [a - q * b for a, b in zip(w, row)]
    return tuple(w), tuple(n)


def _short_representative(v, H):
    r"""
    Return a short vector of the class `v + L`, where `L` is the lattice
    spanned by the rows ``H`` (of full rank).

    The vector of `L` closest to `v` is found by rounding the coordinates of
    `v` with respect to an LLL-reduced basis of `L` (Babai), and by trying
    the neighbours of the rounded point. When `L` has no short vectors, this
    gives the shortest vector of `v + L`.

    EXAMPLES::

        sage: _short_representative((7, -1), [(4, 2), (0, 6)])
        (-1, 1)
        sage: _short_representative((7,), [(12,)]), _short_representative((5,), [(12,)])
        ((-5,), (5,))
        sage: _short_representative((10**9 + 3, 2 - 10**9), [(10**9, 0), (0, 10**9)])
        (3, 2)
    """
    r = len(v)
    B = matrix(ZZ, [list(row) for row in H]).LLL()
    x = B.solve_left(vector(QQ, list(v)))
    centre = [c.round() for c in x]
    best = None
    for e in itertools.product((-1, 0, 1), repeat=r):
        y = vector(ZZ, [c + ei for c, ei in zip(centre, e)])
        a = tuple(int(c) for c in vector(ZZ, list(v)) - y * B)
        key = (sum(c * c for c in a), a)
        if best is None or key < best:
            best = key
    return best[1]


class _LatticeCongruence:
    r"""
    The congruence `M l \equiv t \pmod{\Omega}` for `l` in a lattice `L
    \subseteq \ZZ^r`.

    Here `M` is an `s \times r` integer matrix and `\Omega \subseteq \ZZ^s` is
    a lattice of rank `s`. For each `t` the solutions are empty or a coset of
    the lattice ``kernel`` `= \{l \in L : M l \in \Omega\}`, which has index
    ``index`` in `L`.

    INPUT:

    - ``L`` -- the Hermite normal form of `L` (see :func:`_hnf`)
    - ``M`` -- list of `s` rows of length `r`
    - ``Omega`` -- list of rows that span `\Omega`

    EXAMPLES:

    The vectors `l \in 2\ZZ^2` with `l_1 + 3 l_2 \equiv 4 \pmod 5`::

        sage: S = _LatticeCongruence([(2, 0), (0, 2)], [(1, 3)], [(5,)])
        sage: l = S.solve((4,))
        sage: (l[0] + 3*l[1] - 4) % 5, l[0] % 2, l[1] % 2
        (0, 0, 0)
        sage: S.kernel, S.index
        ([(2, 6), (0, 10)], 5)

    There is no `l \in 5\ZZ` with `l \equiv 1 \pmod{10}`::

        sage: _LatticeCongruence([(5,)], [(1,)], [(10,)]).solve((1,)) is None
        True
    """
    def __init__(self, L, M, Omega):
        r, s = len(L), len(M)
        images = [[sum(row[k] * b[k] for k in range(r)) for row in M] for b in L]
        R = matrix(ZZ, images + [list(w) for w in Omega])
        H, U = R.hermite_form(transformation=True)
        self._r, self._s = r, s
        self._H = [[int(H[i, j]) for j in range(s)] for i in range(s)]
        self._sol = [[int(sum(U[i, j] * L[j][k] for j in range(r))) for k in range(r)]
                     for i in range(s)]
        ker = [[sum(U[i, j] * L[j][k] for j in range(r)) for k in range(r)]
               for i in range(s, R.nrows())]
        self.kernel = _hnf(ker, r)
        self.index = prod(row[i] for i, row in enumerate(self.kernel)) \
            // prod(row[i] for i, row in enumerate(L))
        # the index of M L + Omega in Z^s
        self.cokernel_order = prod(self._H[i][i] for i in range(s))

    def solve(self, t):
        r"""
        Return a vector `l \in L` with `M l \equiv t \pmod{\Omega}`, or
        ``None`` if there is none.
        """
        H, xi = self._H, []
        for j in range(self._s):
            q, rem = divmod(t[j] - sum(xi[i] * H[i][j] for i in range(j)), H[j][j])
            if rem:
                return None
            xi.append(q)
        return tuple(sum(xi[i] * self._sol[i][k] for i in range(self._s))
                     for k in range(self._r))


class _TorsionGroup:
    r"""
    The torsion subgroup of an elliptic curve over a number field, with its
    points stored by their index in the list ``points``.

    EXAMPLES::

        sage: E = EllipticCurve([0, 0, 0, -1, 0])
        sage: T = _TorsionGroup(E.torsion_points())
        sage: len(T.points), T.exponent, T.points[T.zero]
        (4, 2, (0 : 1 : 0))
        sage: all(T.add[i][i] == T.zero for i in range(4))
        True
    """
    def __init__(self, points):
        self.points = list(points)
        self.index = {tuple(T): i for i, T in enumerate(self.points)}
        self.zero = self.index[tuple(self.points[0].curve()(0))]
        self.add = [[self.index[tuple(S + T)] for T in self.points] for S in self.points]
        self.neg = [self.index[tuple(-T)] for T in self.points]
        self.exponent = int(lcm([T.order() for T in self.points]))

    def mul(self, n, t):
        r"""
        Return the index of `n T`, where `T` has index ``t``.
        """
        res = self.zero
        for _ in range(int(n) % self.exponent):
            res = self.add[res][t]
        return res

    def combination(self, n, ts):
        r"""
        Return the index of `\sum_j n_j T_j`, where `T_j` has index ``ts[j]``.
        """
        res = self.zero
        for nj, t in zip(n, ts):
            res = self.add[res][self.mul(nj, t)]
        return res


def _point_log(A):
    r"""
    Return the orders of the generators of the group ``A`` of points of an
    elliptic curve over a finite field, and the discrete logarithm with
    respect to these generators.

    ``A`` is ``E.abelian_group()``. The logarithm uses PARI (through
    ``log`` of the points), which is much faster than ``A.discrete_log``
    when the order of ``A`` has a large prime factor. It gives the same
    coordinates, reduced modulo the orders.

    EXAMPLES::

        sage: E = EllipticCurve(GF(101), [0, 3, 0, 5, 0])
        sage: A = E.abelian_group()
        sage: inv, log = _point_log(A)
        sage: inv
        [96]
        sage: P = E.random_point()
        sage: log(P) == tuple(int(c) % e for c, e in zip(A.discrete_log(P), inv))
        True
        sage: E = EllipticCurve(GF(97), [0, 0, 0, -1, 0])
        sage: inv, log = _point_log(E.abelian_group())
        sage: g = [G.element() for G in E.abelian_group().gens()]
        sage: a = log(E.random_point()); a == log(a[0] * g[0] + a[1] * g[1])
        True
    """
    inv = [int(e) for e in A.generator_orders()]   # the orders of A.gens()
    g = [G.element() for G in A.gens()]
    if not g:
        return inv, lambda R: ()
    base = g[0] if len(g) == 1 else tuple(g)

    def log(R):
        a = R.log(base)
        if len(g) == 1:
            a = (a,)
        return tuple(int(c) % e for c, e in zip(a, inv))

    return inv, log


def _parallel_map(function, inputs, ncpu=1, stop=None):
    r"""
    Return ``[function(x) for x in inputs]``, computed by at most ``ncpu``
    processes.

    With ``ncpu > 1`` the work is shared by forked processes (Sage's
    ``p_iter_fork``), so ``function`` may be a closure, but its values must
    be picklable. Each process handles a few inputs, to keep the cost of
    forking small.

    If ``stop`` is given, ``stop(value)`` is called for each value as soon as
    it is computed. When it returns ``True``, the computation stops: the
    processes that are still running are killed, and the inputs that were
    not done get the value ``None``.

    EXAMPLES::

        sage: _parallel_map(lambda x: x^2, range(10), ncpu=2)
        [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
        sage: _parallel_map(lambda x: x^2, range(10), stop=lambda v: v > 10)
        [0, 1, 4, 9, 16, None, None, None, None, None]
    """
    inputs = list(inputs)
    if ncpu <= 1 or len(inputs) <= 1:
        results = []
        for x in inputs:
            results.append(function(x))
            if stop is not None and stop(results[-1]):
                break
        return results + [None] * (len(inputs) - len(results))
    from sage.parallel.use_fork import p_iter_fork
    nchunks = min(len(inputs), 4 * int(ncpu))
    chunks = [list(range(i, len(inputs), nchunks)) for i in range(nchunks)]
    results = [None] * len(inputs)
    done = [False] * len(inputs)
    computation = p_iter_fork(min(int(ncpu), nchunks))(
        lambda c: [function(inputs[i]) for i in chunks[c]],
        [((c,), {}) for c in range(nchunks)])
    for (args, _), values in computation:
        if not isinstance(values, list):
            raise RuntimeError("a parallel process failed: %s" % (values,))
        for i, value in zip(chunks[args[0]], values):
            results[i] = value
            done[i] = True
        if stop is not None and any([stop(value) for value in values]):
            computation.close()         # this kills the processes that still run
            return results
    if not all(done):
        raise RuntimeError("a parallel process returned no result")
    return results


# ----------------------------------------------------------------------
# Two bugs of Sage 10.10 in the p-adic computations
# ----------------------------------------------------------------------
#
# Quadratic Chabauty uses Sage's p-adic heights, sigma functions and Coleman
# integrals. They fail in two situations, so they are called through the two
# functions below.

def _forget_monsky_washnitzer_rings():
    r"""
    Remove the rings of the Monsky--Washnitzer computations from the cache of
    Sage, and return the number of rings removed.

    Sage 10.10 keeps these rings in the cache of ``UniqueRepresentation``, with
    the cubic `Q` as key. If `Q` has the same integer coefficients modulo `p^N`
    and modulo `p^M`, as it has for `y^2 = x^3 + 6048 x + 578880`, then a
    computation with another precision gets the ring of an earlier one and
    stops with ``TypeError: unsupported operand parent(s) for *: 'Ring of
    integers modulo ...' and 'SpecialCubicQuotientRing ...'``. Whether this
    happens depends on whether Python has already deleted the first ring. So
    running :meth:`QuadraticChabautyBielliptic.solve` again with a larger
    precision, as the error messages suggest, could fail.

    EXAMPLES:

    A ring is unique while it is alive, and the function removes it from the
    cache::

        sage: from sage.schemes.hyperelliptic_curves.monsky_washnitzer import SpecialCubicQuotientRing
        sage: B.<t> = PolynomialRing(Integers(11^6))
        sage: S = SpecialCubicQuotientRing(t^3 + 3*t + 5)
        sage: SpecialCubicQuotientRing(t^3 + 3*t + 5) is S
        True
        sage: _forget_monsky_washnitzer_rings() >= 1
        True
        sage: SpecialCubicQuotientRing(t^3 + 3*t + 5) is S
        False

    The cubic of `E_2` is `y^2 = x^3 + 6048 x + 578880` for the next curve.
    Both objects exist at the same time, so that the ring of the first one
    could still be in the cache; without this function, the second computation
    may fail::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 + 6*x^4 - 18*x^2 + 81)
        sage: C20 = QuadraticChabautyBielliptic(H, p=11, prec=20)
        sage: C20._setup_models_and_heights()
        sage: C17 = QuadraticChabautyBielliptic(H, p=11, prec=17)
        sage: C17._setup_models_and_heights()
        sage: (C20.hP2 - C17.hP2).valuation() >= 15
        True
    """
    try:
        from sage.schemes.hyperelliptic_curves import monsky_washnitzer as mw
        classes = (mw.SpecialCubicQuotientRing, mw.SpecialHyperellipticQuotientRing,
                   mw.MonskyWashnitzerDifferentialRing)
        cache = mw.SpecialCubicQuotientRing.__classcall__.cache
    except (ImportError, AttributeError):
        # the internals of Sage have changed; there is nothing to remove
        return 0
    # the keys are ((class, arguments...), keywords)
    keys = [key for key in list(cache)
            if isinstance(key, tuple) and key and isinstance(key[0], tuple)
            and key[0] and key[0][0] in classes]
    removed = 0
    for key in keys:
        try:
            del cache[key]
            removed += 1
        except KeyError:
            # the ring has been deleted by Python in the meantime
            pass
    return removed


def _retry_with_more_precision(function, prec, tries=6):
    r"""
    Return ``function(n)`` for the smallest integer `n \ge` ``prec`` for which
    Sage does not raise an ``OverflowError``.

    In Sage 10.10, ``padic_height``, ``padic_E2`` and ``padic_sigma`` stop with
    ``OverflowError: Python int too large to convert to C long`` for some
    precisions: those for which an internal modulus `p^N` is between `2^{63}`
    and `2^{64}`. This happens for `p = 19` with ``prec = 16``, for `p = 23`
    with ``prec`` `= 15, 16` and for `p = 29` with ``prec = 15``, but never for
    `p = 5, 7, 11, 13`. A larger precision is not a problem, since the result
    is correct modulo a higher power of `p`.

    EXAMPLES::

        sage: def f(n):
        ....:     if n < 17:
        ....:         raise OverflowError("Python int too large to convert to C long")
        ....:     return n
        sage: _retry_with_more_precision(f, 15)
        17
        sage: _retry_with_more_precision(f, 20)
        20
        sage: _retry_with_more_precision(f, 5)
        Traceback (most recent call last):
        ...
        OverflowError: Sage cannot do this p-adic computation with precision 5, ..., 10

    For `p = 23`, Sage 10.10 cannot compute the height with the precision `15`,
    but the precision is raised::

        sage: R.<x> = QQ[]
        sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=23, prec=15)
        sage: C._setup_models_and_heights()
        sage: C.hP1.precision_absolute() >= 15
        True
    """
    prec = ZZ(prec)
    for n in range(int(prec), int(prec) + tries):
        try:
            return function(ZZ(n))
        except OverflowError:
            pass
    raise OverflowError("Sage cannot do this p-adic computation with precision %s, ..., %s"
                        % (prec, prec + tries - 1))


# ----------------------------------------------------------------------
# 2-descent over number fields
# ----------------------------------------------------------------------
#
# In Sage 10.10 (with PARI 2.17), ``E.gens()``, ``E.rank()`` and
# ``E.simon_two_descent()`` stop with "an error occurred while running Simon's
# 2-descent program" for many curves over number fields with a rational
# 2-torsion point. The reason is one line of Denis Simon's script ``ell.gp``:
# ``ellchangepoint`` receives points written as ``[x, y, 1]``, which PARI 2.17
# refuses. The functions below read the script from the Sage installation,
# correct this line, and define the corrected function under a new name,
# ``bnfellrank_fixed``. (Sage reads ``ell.gp`` again at every call of its own
# wrapper, so the corrected function needs a name of its own.)

_SIMON_PATCHED = [False]


def _load_patched_simon():
    r"""
    Load Simon's 2-descent scripts into PARI and define ``bnfellrank_fixed``.

    EXAMPLES::

        sage: _load_patched_simon()
        sage: pari("type(bnfellrank_fixed)")
        "t_CLOSURE"
    """
    if _SIMON_PATCHED[0]:
        return
    from sage.env import SAGE_EXTCODE
    simon_dir = Path(SAGE_EXTCODE) / 'pari' / 'simon'
    for name in ("ellQ.gp", "ell.gp", "qfsolve.gp", "resultant3.gp"):
        pari.read(str(simon_dir / name))
    src = (simon_dir / 'ell.gp').read_text()
    start = src.index('{bnfellrank(bnf,ell,help=[],bigflag=1,flag3=1) =')
    end = src.index('\n}', start) + 2
    body = src[start:end].replace('{bnfellrank(', '{bnfellrank_fixed(', 1)
    old = 'rang[3] = ellchangepoint(rang[3],ellinverturst(urst));'
    new = ('rang[3] = ellchangepoint(apply(P->if(#P==3,if(P[3]==0,[0],'
           '[P[1]/P[3],P[2]/P[3]]),P),rang[3]),ellinverturst(urst));')
    if old not in body:
        raise RuntimeError("unexpected version of Simon's script ell.gp")
    pari(body.replace(old, new))
    _SIMON_PATCHED[0] = True


def _simon_two_descent_nf(E, lim1=2, lim3=4, limtriv=2, maxprob=20,
                          limbigprime=30, known_points=()):
    r"""
    Run Simon's 2-descent on an elliptic curve over a number field.

    This is Sage's ``simon_two_descent`` with the correction described above.

    OUTPUT: a triple ``(lower, selmer, points)``: a lower bound for the rank,
    an upper bound for the dimension of the 2-Selmer group (so the rank is at
    most ``selmer - E.two_torsion_rank()``) and a list of points of infinite
    order.

    EXAMPLES:

    The curve `E_1^a` of [FW1999]_, Example 3.1, where ``E.gens()`` fails in
    Sage 10.10::

        sage: R.<t> = QQ[]
        sage: K.<alpha> = NumberField(t^3 + t + 1)
        sage: E = EllipticCurve(K, [0, alpha, 0, alpha^2 + 1, 0])
        sage: lower, selmer, points = _simon_two_descent_nf(E)
        sage: lower, selmer - E.two_torsion_rank()
        (1, 1)
        sage: all(P.has_infinite_order() for P in points)
        True
    """
    from sage.misc.randstate import current_randstate
    from sage.structure.parent_gens import localvars
    _load_patched_simon()
    K_orig = E.base_ring()
    K = K_orig.absolute_field('a')
    y = K.gen()
    from_K, to_K = K.structure()
    EK = E.change_ring(to_K)
    known = [EK([to_K(c) for c in P.xy()]) for P in known_points]
    with localvars(K.polynomial().parent(), 'y'):
        K_pari = pari.bnfinit(K.polynomial(), 1)
    current_randstate().set_seed_pari()
    pari('DEBUGLEVEL_ell=0; LIM1=%s; LIM3=%s; LIMTRIV=%s; MAXPROB=%s; LIMBIGPRIME=%s;'
         % (lim1, lim3, limtriv, maxprob, limbigprime))
    lower, upper, pts = pari("bnfellrank_fixed")(K_pari, EK, known).sage(locals={'y': y})
    points = [E([from_K(c) for c in P]) for P in pts if len(P) == 2]
    return ZZ(lower), ZZ(upper), [P for P in points if P.has_infinite_order()]


# ======================================================================
# The base class
# ======================================================================

class MordellWeilError(RuntimeError):
    r"""
    The error raised when a Mordell-Weil group that a method needs cannot be
    computed, for example when Simon's 2-descent does not determine the rank
    of an auxiliary curve.

    The message explains the case and what can be done. The attributes
    ``curve`` (the elliptic curve), ``field`` (its field of definition) and
    ``bounds`` (the known lower and upper bound for the rank, or ``None``)
    describe it.

    EXAMPLES::

        sage: err = MordellWeilError("an example", curve=EllipticCurve([0, 1]), field=QQ, bounds=(0, 1))
        sage: err.bounds, isinstance(err, RuntimeError)
        ((0, 1), True)
    """
    def __init__(self, message, curve=None, field=None, bounds=None):
        RuntimeError.__init__(self, message)
        self.curve = curve
        self.field = field
        self.bounds = bounds


class ChabautyBielliptic:
    r"""
    Rational points on the bielliptic genus `2` curve
    `X: y^2 = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0`.

    ``ChabautyBielliptic(H, method=...)`` returns an object of the subclass
    that implements the chosen method:

    - ``method="elliptic_curve_chabauty"``: :class:`EllipticChabautyBielliptic`
    - ``method="quadratic_chabauty"``: :class:`QuadraticChabautyBielliptic`

    The other arguments are passed to the subclass; see its documentation.
    The subclasses can also be created directly.

    This class holds what both methods share: the elliptic curves `E_1`,
    `E_2` and the maps `\phi_1`, `\phi_2`, their Mordell--Weil groups over
    `\QQ`, a search for small points, and the case where `E_1(\QQ)` or
    `E_2(\QQ)` has rank `0`.

    INPUT:

    - ``H`` -- a hyperelliptic curve `y^2 = f(x)` over `\QQ`, with `f` of
      degree `6`, squarefree, even and with integer coefficients
    - ``method`` -- ``"elliptic_curve_chabauty"`` or ``"quadratic_chabauty"``
    - ``up_to_auto`` -- boolean (default: ``False``); if ``True``, ``solve()``
      returns the points up to the automorphisms `(x, y) \mapsto (\pm x, \pm y)`
    - ``verbose`` -- boolean (default: ``False``); if ``True``, print what the
      computation does

    EXAMPLES::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 - 2*x^4 - 7*x^2 + 4)
        sage: C = ChabautyBielliptic(H, method="quadratic_chabauty")
        sage: isinstance(C, QuadraticChabautyBielliptic)
        True
        sage: C.E1
        Elliptic Curve defined by y^2 = x^3 - 2*x^2 - 7*x + 4 over Rational Field
        sage: C.E2
        Elliptic Curve defined by y^2 = x^3 - 7*x^2 - 8*x + 16 over Rational Field
        sage: C.ranks()
        (1, 1)

    The input is checked::

        sage: ChabautyBielliptic(HyperellipticCurve(x^6 + x^3 + 1), method="quadratic_chabauty")
        Traceback (most recent call last):
        ...
        ValueError: f must be even: y^2 = a6*x^6 + a4*x^4 + a2*x^2 + a0
        sage: ChabautyBielliptic(H)
        Traceback (most recent call last):
        ...
        ValueError: choose a method: method="elliptic_curve_chabauty" or method="quadratic_chabauty"
    """

    # filled in at the end of the module
    _methods = {}

    def __new__(cls, H, *args, **kwds):
        if cls is ChabautyBielliptic:
            method = kwds.get("method")
            if method is None:
                raise ValueError('choose a method: method="elliptic_curve_chabauty" '
                                 'or method="quadratic_chabauty"')
            if method not in ChabautyBielliptic._methods:
                raise ValueError('unknown method %r; use "elliptic_curve_chabauty" '
                                 'or "quadratic_chabauty"' % (method,))
            cls = ChabautyBielliptic._methods[method]
        return object.__new__(cls)

    def __init__(self, H, method=None, up_to_auto=False, verbose=False):
        if method is not None and not isinstance(self, ChabautyBielliptic._methods.get(method, ())):
            raise ValueError("method %r does not match the class %s"
                             % (method, type(self).__name__))
        f, h = H.hyperelliptic_polynomials()
        if H.base_ring() is not QQ or h != 0:
            raise ValueError("H must be given by y^2 = f(x) over QQ")
        if f.degree() != 6:
            raise ValueError("f must have degree 6")
        if any(f[i] != 0 for i in (1, 3, 5)):
            raise ValueError("f must be even: y^2 = a6*x^6 + a4*x^4 + a2*x^2 + a0")
        if any(c not in ZZ for c in f.coefficients()):
            raise ValueError("the coefficients of f must be integers")
        if not f.is_squarefree():
            raise ValueError("f must be squarefree")
        self.H = H
        self.f = f
        self.a0, self.a2, self.a4, self.a6 = [ZZ(f[i]) for i in (0, 2, 4, 6)]
        a0, a2, a4, a6 = self.a0, self.a2, self.a4, self.a6
        self.E1 = EllipticCurve([0, a4, 0, a2 * a6, a0 * a6**2])
        self.E2 = EllipticCurve([0, a2, 0, a0 * a4, a0**2 * a6])
        self.up_to_auto = bool(up_to_auto)
        self.verbose = bool(verbose)
        self._cache = {}

    _name = "Chabauty"

    def __repr__(self):
        return "%s on %s" % (self._name, self.H)

    def _print(self, *args):
        if self.verbose:
            print(*args)

    # ------------------------------------------------------------------
    # The maps to E1 and E2
    # ------------------------------------------------------------------

    def phi1(self, P):
        r"""
        Return the image of the rational point ``P`` of `X` under
        `\phi_1(x, y) = (a_6 x^2, a_6 y)`.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = ChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), method="quadratic_chabauty")
            sage: C.phi1(C.H(1/2, 9/8)), C.phi1(C.H(1, 1, 0))
            ((1/4 : 9/8 : 1), (0 : 1 : 0))
        """
        if P[2] == 0:
            return self.E1(0)
        x, y = P[0] / P[2], P[1] / P[2]**3
        return self.E1(self.a6 * x**2, self.a6 * y)

    def phi2(self, P):
        r"""
        Return the image of the rational point ``P`` of `X` under
        `\phi_2(x, y) = (a_0/x^2, a_0 y/x^3)`.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = ChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), method="quadratic_chabauty")
            sage: C.phi2(C.H(1/2, 9/8)), C.phi2(C.H(1, 1, 0)), C.phi2(C.H(0, 1))
            ((4 : 9 : 1), (0 : 1 : 1), (0 : 1 : 0))
        """
        if P[2] == 0:
            return self.E2(0, self.a0 * P[1] / P[0]**3)
        x, y = P[0] / P[2], P[1] / P[2]**3
        if x == 0:
            return self.E2(0)
        return self.E2(self.a0 / x**2, self.a0 * y / x**3)

    def _points_with_u(self, i, u):
        r"""
        Return the rational points `P` of `X` whose image `\phi_i(P)` has first
        coordinate ``u`` (``u`` is a rational number or ``Infinity``).
        """
        H = self.H
        if i == 1:
            if u == Infinity:
                return list(H.points_at_infinity())
            s2 = QQ(u) / self.a6
        else:
            if u == Infinity:
                return list(H.lift_x(QQ(0), all=True))
            if u == 0:
                return list(H.points_at_infinity())
            s2 = self.a0 / QQ(u)
        if not s2.is_square():
            return []
        s = s2.sqrt()
        xs = [s, -s] if s != 0 else [s]
        return [P for x in xs for P in H.lift_x(x, all=True)]

    def _u(self, i, P):
        r"""
        Return the first coordinate of `\phi_i(P)`, or ``Infinity``.
        """
        R = self.phi1(P) if i == 1 else self.phi2(P)
        return Infinity if R.is_zero() else R[0]

    # ------------------------------------------------------------------
    # Mordell-Weil groups over Q
    # ------------------------------------------------------------------

    def _mordell_weil_over_Q(self, i):
        r"""
        Return a dictionary with the rank, a basis of the free part (saturated),
        generators of the torsion subgroup and all torsion points of `E_i(\QQ)`.
        """
        key = ("mw", i)
        if key not in self._cache:
            E = self.E1 if i == 1 else self.E2

            def failure(problem):
                return MordellWeilError(
                    "cannot compute the Mordell-Weil group of E%s(Q), where\n    E%s: %s.\n"
                    "%s. Both methods need this group: elliptic curve Chabauty uses "
                    "E%s(Q)/2E%s(Q), and quadratic Chabauty uses generators of E1(Q) "
                    "and E2(Q)." % (i, i, E, problem, i, i), curve=E, field=QQ)

            try:
                rank = E.rank()
            except RuntimeError:
                # analytic rank 0 or 1 is enough for a proof
                try:
                    rank = E.rank(only_use_mwrank=False)
                except RuntimeError as err:
                    raise failure("Neither mwrank nor the analytic rank determines the "
                                  "rank (%s)" % err) from err
            try:
                gens = list(E.gens()) if rank > 0 else []
            except RuntimeError as err:
                raise failure("mwrank cannot find generators (%s)" % err) from err
            if len(gens) != rank:
                raise failure("mwrank finds %s independent points, but the rank is %s"
                              % (len(gens), rank))
            T = E.torsion_subgroup()
            self._cache[key] = {"rank": ZZ(rank),
                                "gens": gens,
                                "torsion_gens": [E(g) for g in T.gens()],
                                "torsion": list(E.torsion_points())}
        return self._cache[key]

    def ranks(self):
        r"""
        Return the ranks of `E_1(\QQ)` and `E_2(\QQ)`.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = ChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), method="quadratic_chabauty")
            sage: C.ranks()
            (1, 1)
        """
        return (self._mordell_weil_over_Q(1)["rank"],
                self._mordell_weil_over_Q(2)["rank"])

    # ------------------------------------------------------------------
    # Points
    # ------------------------------------------------------------------

    def search_points(self, bound=1000):
        r"""
        Return the rational points of `X` with `x = a/b`, `|a|, |b| \le`
        ``bound``, and the rational points at infinity.

        This uses PARI's ``hyperellratpoints``.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = ChabautyBielliptic(HyperellipticCurve(x^6 - 2*x^4 - 2*x^2 + 1), method="quadratic_chabauty")
            sage: C.search_points()
            [(-2 : -5 : 1),
             (-2 : 5 : 1),
             (-1/2 : -5/8 : 1),
             (-1/2 : 5/8 : 1),
             (0 : -1 : 1),
             (0 : 1 : 1),
             (1/2 : -5/8 : 1),
             (1/2 : 5/8 : 1),
             (1 : -1 : 0),
             (1 : 1 : 0),
             (2 : -5 : 1),
             (2 : 5 : 1)]
        """
        key = ("search", bound)
        if key not in self._cache:
            pts = [self.H(QQ(P[0]), QQ(P[1]))
                   for P in pari(self.f).hyperellratpoints(bound)]
            pts += list(self.H.points_at_infinity())
            pts = _unique_points(pts)
            pts.sort()
            self._cache[key] = pts
        return list(self._cache[key])

    @staticmethod
    def _orbit(P):
        r"""
        Return the images of the point ``P`` under the automorphisms
        `(x, y) \mapsto (\pm x, \pm y)`.
        """
        X = P.codomain()
        K = X.base_ring()
        # the coordinates below satisfy the equation of X, so the check of the
        # point constructor (slow over Q_p) is not needed; the coordinates are
        # coerced into K, since check=False does not do it
        if P[2] == 0:
            pts = [P, X.point([K(P[0]), K(-P[1]), K(0)], check=False)]
        else:
            x, y = K(P[0] / P[2]), K(P[1] / P[2]**3)
            pts = [X.point([a, b, K(1)], check=False)
                   for a, b in ((x, y), (x, -y), (-x, y), (-x, -y))]
        return _unique_points(pts)

    def _finalize(self, points):
        r"""
        Return ``points`` without repetitions and sorted: complete orbits under
        the automorphisms or, if ``self.up_to_auto``, one point of each orbit
        (the smallest one, if the points can be compared).
        """
        points = _unique_points(points)
        if self.up_to_auto:
            seen = _PointSet()
            reps = []
            for P in points:
                if P in seen:
                    continue
                orbit = self._orbit(P)
                for Q in orbit:
                    seen.add(Q)
                try:
                    P = min(orbit)
                except TypeError:
                    pass
                reps.append(P)
            points = reps
        else:
            points = _unique_points([Q for P in points for Q in self._orbit(P)])
        try:
            points.sort()
        except TypeError:
            pass
        return points

    def _rank_zero_points(self):
        r"""
        If `E_1(\QQ)` or `E_2(\QQ)` has rank `0`, return ``(i, points)``, where
        ``points`` is `X(\QQ)`, the preimage of `E_i(\QQ)_{\mathrm{tors}}`.
        Otherwise return ``None``.
        """
        for i in (1, 2):
            data = self._mordell_weil_over_Q(i)
            if data["rank"] == 0:
                points = []
                for T in data["torsion"]:
                    u = Infinity if T.is_zero() else T[0]
                    points += self._points_with_u(i, u)
                return i, points
        return None

    def solve(self):
        r"""
        Compute the rational points of `X`.

        OUTPUT: a pair of lists. The first one contains rational points of `X`.
        If the second one is empty, the first one is the whole set `X(\QQ)`.
        What the second list contains depends on the method; see
        :meth:`EllipticChabautyBielliptic.solve` and
        :meth:`QuadraticChabautyBielliptic.solve`.

        If `E_1(\QQ)` or `E_2(\QQ)` has rank `0`, `X(\QQ)` is the preimage of its
        torsion subgroup, and the method is not used.

        EXAMPLES:

        Here `E_1: y^2 = x^3 + 1` has rank `0` and six torsion points, with first
        coordinates `0, -1, 2` and `\infty`. Only `u = 0` and `u = \infty` are
        of the form `a_6 x^2`::

            sage: R.<x> = QQ[]
            sage: C = ChabautyBielliptic(HyperellipticCurve(x^6 + 1), method="elliptic_curve_chabauty")
            sage: C.ranks()
            (0, 0)
            sage: C.solve()
            ([(0 : -1 : 1), (0 : 1 : 1), (1 : -1 : 0), (1 : 1 : 0)], [])
        """
        shortcut = self._rank_zero_points()
        if shortcut is not None:
            i, points = shortcut
            self._print("E%s(QQ) has rank 0: X(QQ) is the preimage of the torsion points" % i)
            return self._finalize(points), []
        return self._solve()

    def _solve(self):
        raise NotImplementedError("use a subclass")


# ======================================================================
# Elliptic curve Chabauty (Flynn--Wetherell)
# ======================================================================

class EllipticChabautyBielliptic(ChabautyBielliptic):
    r"""
    Elliptic curve Chabauty for bielliptic genus `2` curves, following
    Flynn and Wetherell [FW1999]_.

    Let `E: v^2 = G(u)` be the quotient `E_1` (or `E_2`), with `G` a monic
    cubic, and write `u = a_6 x^2` (or `u = a_0/x^2`). Let `R_1, \dots, R_m`
    represent `E(\QQ)/2E(\QQ)`. For a root `\beta` of `G` let
    `K = \QQ(\beta)` and `q(u) = G(u)/(u - \beta)`. If `P \in X(\QQ)` and
    `\phi(P) \equiv R_i` modulo `2E(\QQ)`, then `u = u(\phi(P))` is the first
    coordinate of a point of

    .. MATH::

        C_{i,\beta}:\ w^2 = c\, \delta_i\, u\, q(u), \qquad
        \delta_i = u(R_i) - \beta,

    over `K`, with `c = a_6` (or `a_0`) and the usual conventions for
    `R_i = \infty` (`\delta_i = 1`) and `u(R_i) = \beta` (`\delta_i =
    G'(\beta)`). See [FW1999]_, Lemmas 1.1 and 1.2. The code uses the monic
    model `W_{i,\beta}: Y^2 = X^3 + g_2 X^2 + g_1 g_3 X` with `X = g_3 u` and
    `g_3 = c\,\delta_i`.

    For each class `i` one root `\beta` is enough. The class is *resolved*
    when the points of `W_{i,\beta}(K)` with `u \in \QQ` are determined:

    - if `W_{i,\beta}(K)` has rank `0`, from its torsion points;
    - if it has rank `1` and `[K:\QQ] \in \{2, 3\}`, with the `p`-adic method of
      [FW1999]_, Section 2: the points `S + nQ` of each coset are given by power
      series in `n`, and Strassmann's theorem bounds the number of `n` with
      `u(S + nQ) \in \QQ`. The bound is compared with the solutions found by a
      search;
    - if it has rank `r < [K:\QQ]` (so also rank `2` over a cubic field), or
      if Strassmann's theorem is not enough, with Lemma 4.1 of [Bru2003]_ and
      a Mordell--Weil sieve. At a prime `p` that satisfies (2.13) of
      [FW1999]_, the points of a coset are `S + \sum_j n_j Q_j` with `n \in
      \ZZ^r`. Lemma 4.1 proves that a known solution is the only one in its
      coset, or that a coset has at most one `p`-adic solution `n^*`. The
      solutions `n^*` that are not known points are then ruled out with the
      sieve of [Mou2014]_, Theorem 4.1, which combines the `p`-adic
      information of several primes with the reduction of `W(K)` modulo
      auxiliary primes (see :meth:`_bruin_chabauty`).

    With ``use_both_quotients``, the classes that cannot come from a rational
    point are removed first, using the other quotient ([FW1999]_, (1.17)).

    INPUT:

    - ``H`` -- a hyperelliptic curve `y^2 = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0`
      over `\QQ`, with `a_i \in \ZZ`
    - ``quotient`` -- ``"E1"`` (default) or ``"E2"``: the elliptic curve whose
      classes are used
    - ``primes`` -- list of primes for the `p`-adic step, or ``None`` (default)
      to choose them automatically (Strassmann's theorem tries at most five
      primes; Lemma 4.1 collects at most three good primes among at most ten)
    - ``prec`` -- integer (default: ``12``); the `p`-adic precision of the
      power series
    - ``search_bound`` -- integer (default: ``20``); the points `T + kP` with
      `|k| \le` ``search_bound`` are searched for solutions. In rank `r \ge 2`
      the points `T + \sum_i k_i P_i` with `|k_i| \le` ``search_bound/2`` are
      searched. A solution outside this box (but with `|k_i|` at most ten
      times the box) is still found among the residues of the sieve
    - ``generators`` -- dictionary or ``None`` (default); generators of
      `W(K)` modulo torsion for auxiliary curves where Sage cannot find them.
      The keys are the pairs ``(class index, factor index)`` shown by
      :meth:`auxiliary_curves`, the values are lists of points of the curve.
      They are trusted to generate a subgroup of finite index; the code
      saturates them.
    - ``use_both_quotients`` -- boolean (default: ``True``)
    - ``ncpu`` -- integer (default: ``1``); the number of processes. With
      ``ncpu > 1`` the Mordell--Weil groups of the auxiliary curves are
      computed for all the classes at the same time, one process for each
      class (Simon's 2-descent is the slowest part of most classes; see
      :meth:`_mordell_weil_in_parallel`). After that, several primes `p` are
      analysed at the same time (one process for each prime, or one for
      each coset when a single prime is analysed), the auxiliary primes of
      the sieve are set up in parallel, and the sieve of each coset runs in
      its own process. The result does not depend on ``ncpu``
    - ``up_to_auto``, ``verbose`` -- see :class:`ChabautyBielliptic`

    EXAMPLES:

    [FW1999]_, Example 3.2. One root of `G` is rational and the other two are
    in `\QQ(\sqrt{5})`::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 - 2*x^4 - 2*x^2 + 1)
        sage: C = EllipticChabautyBielliptic(H)
        sage: [F["polynomial"] for F in C.factors()]
        [u + 1, u^2 - 3*u + 1]
        sage: points, unresolved = C.solve()   # long time
        sage: len(points), unresolved          # long time
        (12, [])

    [FW1999]_, Example 3.3, where all auxiliary curves are defined over `\QQ`::

        sage: H = HyperellipticCurve((x^2 + 1)*(x^2 - 3)*(x^2 + 7))
        sage: EllipticChabautyBielliptic(H).solve()   # long time
        ([(1 : -1 : 0), (1 : 1 : 0)], [])

    The curve where the method fails in [FW1999]_, Section 3. One class stays
    unresolved, because all its auxiliary curves have rank `1` over `\QQ`::

        sage: H = HyperellipticCurve((x^2 + 1)*(x^2 + 3)*(x^2 + 7))
        sage: points, unresolved = EllipticChabautyBielliptic(H).solve()   # long time
        sage: points                                                       # long time
        [(-1 : -8 : 1),
         (-1 : 8 : 1),
         (1 : -8 : 1),
         (1 : -1 : 0),
         (1 : 1 : 0),
         (1 : 8 : 1)]
        sage: len(unresolved)                                              # long time
        1

    Here one auxiliary curve has rank `2` over a cubic field. Lemma 4.1 of
    [Bru2003]_ and the Mordell--Weil sieve handle it; ``ncpu`` shares the
    work between two processes::

        sage: H = HyperellipticCurve(x^6 - 4*x^4 - 4*x^2 + 4)
        sage: EllipticChabautyBielliptic(H, ncpu=2).solve()   # long time
        ([(0 : -2 : 1), (0 : 2 : 1), (1 : -1 : 0), (1 : 1 : 0)], [])
    """

    _name = "Elliptic curve Chabauty (Flynn-Wetherell)"

    def __init__(self, H, quotient="E1", primes=None, prec=12, search_bound=20,
                 generators=None, use_both_quotients=True, ncpu=1,
                 up_to_auto=False, verbose=False, method=None):
        ChabautyBielliptic.__init__(self, H, method=method, up_to_auto=up_to_auto,
                                    verbose=verbose)
        if quotient not in ("E1", "E2"):
            raise ValueError('quotient must be "E1" or "E2"')
        self.quotient = quotient
        self._i = 1 if quotient == "E1" else 2
        # the coefficients (A6, A4, A2, A0) such that the chosen quotient is
        # v^2 = u^3 + A4 u^2 + A2 A6 u + A0 A6^2 and u = A6 * s^2
        if self._i == 1:
            self._A = (self.a6, self.a4, self.a2, self.a0)
        else:
            self._A = (self.a0, self.a2, self.a4, self.a6)
        self.primes = None if primes is None else [ZZ(q) for q in primes]
        self.prec = ZZ(prec)
        self.search_bound = ZZ(search_bound)
        self.generators = dict(generators) if generators else {}
        self.use_both_quotients = bool(use_both_quotients)
        self.ncpu = max(1, int(ncpu))

    # ------------------------------------------------------------------
    # Step 1: the cubic, its factors and the classes of E(Q)/2E(Q)
    # ------------------------------------------------------------------

    def _cubic(self, which="main"):
        r"""
        Return the monic cubic `G` of the chosen quotient (``which="main"``) or
        of the other one (``which="partner"``), as a polynomial in `u`.
        """
        A6, A4, A2, A0 = self._A
        if which != "main":
            A6, A4, A2, A0 = A0, A2, A4, A6
        u = PolynomialRing(QQ, 'u').gen()
        return u**3 + A4 * u**2 + A2 * A6 * u + A0 * A6**2

    def factors(self):
        r"""
        Return the irreducible factors of the cubic `G` of the chosen quotient.

        Each factor is a dictionary with the keys ``"polynomial"``, ``"degree"``,
        ``"field"`` (`\QQ` or the number field it defines) and ``"root"`` (a
        root `\beta` in that field).

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1))
            sage: F, = C.factors(); F["polynomial"], F["field"]
            (u^3 + u + 1, Number Field in beta with defining polynomial u^3 + u + 1)
        """
        if "factors" not in self._cache:
            out = []
            for h, _ in self._cubic("main").factor():
                if h.degree() == 1:
                    K, beta = QQ, -h[0]
                else:
                    K = NumberField(h, 'beta')
                    beta = K.gen()
                out.append({"polynomial": h, "degree": h.degree(), "field": K,
                            "root": beta})
            out.sort(key=lambda F: F["degree"])
            self._cache["factors"] = out
        return self._cache["factors"]

    @staticmethod
    def _descent_component(R, beta, G, K):
        r"""
        Return the component at `\beta` of the 2-descent map
        `R \mapsto u(R) - \beta \in K^*/K^{*2}`, with `u(\infty) - \beta = 1` and
        `u(R) - \beta = G'(\beta)` when `u(R) = \beta`.
        """
        if R.is_zero():
            return K(1)
        if R[0] == beta:
            return K(G.derivative()(beta))
        return K(R[0] - beta)

    def _two_coset_representatives(self, i):
        r"""
        Return representatives of `E_i(\QQ)/2E_i(\QQ)`.
        """
        data = self._mordell_weil_over_Q(i)
        basis = list(data["gens"]) + [T for T in data["torsion_gens"] if T.order() % 2 == 0]
        E = self.E1 if i == 1 else self.E2
        reps = []
        for eps in itertools.product((0, 1), repeat=len(basis)):
            R = E(0)
            for e, B in zip(eps, basis):
                if e:
                    R += B
            reps.append(R)
        return reps

    def classes(self):
        r"""
        Return the classes of `E(\QQ)/2E(\QQ)` for the chosen quotient `E`.

        Each class is a dictionary with the keys ``"representative"`` (a point
        of `E(\QQ)`), ``"components"`` (its image under the 2-descent map, one
        entry for each factor in :meth:`factors`), and ``"pruned"``. A class is
        pruned when, by [FW1999]_ (1.17), no rational point of `X` can map to it.

        EXAMPLES:

        [FW1999]_, Example 3.1: two classes, none of them pruned::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1))
            sage: [(c["representative"], c["pruned"]) for c in C.classes()]
            [((0 : 1 : 0), False), ((0 : 1 : 1), False)]
        """
        if "classes" in self._cache:
            return self._cache["classes"]
        i = self._i
        A6, A4, A2, A0 = self._A
        G, Gp = self._cubic("main"), self._cubic("partner")
        factors = self.factors()
        reps = self._two_coset_representatives(i)
        comps = [[self._descent_component(R, F["root"], G, F["field"]) for F in factors]
                 for R in reps]
        if self.use_both_quotients:
            preps = self._two_coset_representatives(3 - i)
            # the roots of the other cubic are gamma = A0*A6/beta
            pcomps = [[self._descent_component(Rp, A0 * A6 / F["root"], Gp, F["field"])
                       for F in factors] for Rp in preps]
        result = []
        for R, comp in zip(reps, comps):
            pruned = False
            if self.use_both_quotients:
                pruned = not any(all((-A0 * F["root"] * c * pc).is_square()
                                     for F, c, pc in zip(factors, comp, pcomp))
                                 for pcomp in pcomps)
            result.append({"representative": R, "components": comp, "pruned": pruned})
        self._cache["classes"] = result
        return result

    def _class_index(self, R):
        r"""
        Return the index in :meth:`classes` of the class of the point ``R`` of
        `E(\QQ)`.
        """
        G = self._cubic("main")
        factors = self.factors()
        comp = [self._descent_component(R, F["root"], G, F["field"]) for F in factors]
        for idx, C in enumerate(self.classes()):
            if all((c * d).is_square() for c, d in zip(comp, C["components"])):
                return idx
        raise RuntimeError("the point %s is in no class of E(QQ)/2E(QQ)" % (R,))

    # ------------------------------------------------------------------
    # Step 2: the auxiliary curves
    # ------------------------------------------------------------------

    def _auxiliary_curve(self, R, F):
        r"""
        Return the monic model `W` of `C_{i,\beta}` for the class of ``R`` and
        the factor ``F``, and the constant `g_3` with `u = X/g_3`.
        """
        K, beta = F["field"], F["root"]
        A6, A4, A2, A0 = self._A
        delta = self._descent_component(R, beta, self._cubic("main"), K)
        g3 = K(A6 * delta)
        g2 = g3 * (beta + A4)
        g1 = g3 * (beta**2 + A4 * beta + A2 * A6)
        return EllipticCurve(K, [0, g2, 0, g1 * g3, 0]), g3

    def auxiliary_curves(self):
        r"""
        Return the auxiliary elliptic curves `W_{i,\beta}` for all classes `i`
        and all factors of the cubic.

        Each entry is a dictionary with the keys ``"key"`` (the pair
        ``(class index, factor index)``, as used by the argument
        ``generators``), ``"representative"``, ``"pruned"``, ``"field"``,
        ``"curve"`` and ``"g3"``. A point `(X, Y)` of the curve gives
        `u = X/g_3`.

        EXAMPLES:

        [FW1999]_, Example 3.1: the curves `E_1^a` and `E_2^a` of (3.1)::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1))
            sage: for c in C.auxiliary_curves():
            ....:     print(c["key"], c["curve"].a_invariants(), c["g3"])
            (0, 0) (0, beta, 0, beta^2 + 1, 0) 1
            (1, 0) (0, -beta^2, 0, -beta, 0) -beta
        """
        out = []
        for ci, C in enumerate(self.classes()):
            for fi, F in enumerate(self.factors()):
                W, g3 = self._auxiliary_curve(C["representative"], F)
                out.append({"key": (ci, fi), "representative": C["representative"],
                            "pruned": C["pruned"], "field": F["field"],
                            "curve": W, "g3": g3})
        return out

    def _known_points_on(self, W, g3):
        r"""
        Return points of infinite order of `W` that come from the rational
        points of `X` found by :meth:`search_points`.
        """
        pts = []
        for P in self.search_points():
            u = self._u(self._i, P)
            if u == Infinity:
                continue
            pts += W.lift_x(g3 * u, all=True)
        return [P for P in pts if P.has_infinite_order()]

    # ------------------------------------------------------------------
    # Step 3: Mordell-Weil groups over number fields
    # ------------------------------------------------------------------

    def _mordell_weil(self, W, key, known_points=()):
        r"""
        Return a dictionary with the keys ``"certified"``, ``"rank"``,
        ``"gens"`` (a saturated basis modulo torsion), ``"torsion"`` and
        ``"info"`` for the auxiliary curve ``W``.

        When the group is not known, ``"certified"`` is ``False``, and the
        keys ``"lower"`` and ``"upper"`` give the bounds for the rank (or
        ``None``). If the points cannot be saturated (see
        :func:`_saturation`), the rank is ``"lower"`` and ``"upper"`` is
        ``None``.
        """
        K = W.base_ring()
        torsion = list(W.torsion_points())

        def saturate(gens):
            # a saturated basis, or None if Sage cannot saturate the points
            if not gens:
                return gens
            try:
                return _saturation(W, gens)
            except (ValueError, ArithmeticError, RuntimeError) as err:
                saturate.error = "%s: %s" % (type(err).__name__, str(err)[:100])
                return None

        def unsaturated(r):
            return {"certified": False, "lower": ZZ(r), "upper": None,
                    "info": "Sage could not saturate the %s independent points of W(K) that "
                            "were found (%s)" % (r, saturate.error)}

        if key in self.generators:
            gens = _independent_points(W, [W(P) for P in self.generators[key]])
            sat = saturate(gens)
            if sat is None:
                return unsaturated(len(gens))
            return {"certified": True, "rank": len(sat), "gens": sat,
                    "torsion": torsion, "info": "generators given by the user"}
        if K is QQ:
            try:
                rank = W.rank()
            except RuntimeError:
                return {"certified": False, "info": "mwrank could not determine the rank"}
            gens = list(W.gens()) if rank > 0 else []
            return {"certified": True, "rank": ZZ(rank), "gens": gens,
                    "torsion": torsion, "info": "mwrank"}
        upper = None
        gens = []
        for lim3 in (4, 7):
            _, selmer, pts = _simon_two_descent_nf(W, lim3=lim3, known_points=known_points)
            upper = selmer - W.two_torsion_rank()
            gens = _independent_points(W, list(pts) + list(known_points))
            if len(gens) == upper:
                sat = saturate(gens)
                if sat is None:
                    return unsaturated(len(gens))
                return {"certified": True, "rank": ZZ(upper), "gens": sat,
                        "torsion": torsion, "info": "2-descent"}
        return {"certified": False, "lower": len(gens), "upper": upper,
                "info": "2-descent gives %s <= rank <= %s" % (len(gens), upper)}

    # ------------------------------------------------------------------
    # Step 4: rank 1 over a field of degree 2 or 3
    # ------------------------------------------------------------------

    def _known_solutions(self, W, g3, P, torsion):
        r"""
        Return the triples ``(t, j, u)`` such that `R = T_t + jP` has
        `u(R) = X(R)/g_3 \in \QQ \cup \{\infty\}`, for `|j| \le` ``search_bound``.
        """
        B = self.search_bound
        mult = {0: W(0)}
        for j in range(1, B + 1):
            mult[j] = mult[j - 1] + P
            mult[-j] = -mult[j]
        sols = []
        for t, T in enumerate(torsion):
            for j in range(-B, B + 1):
                R = T + mult[j]
                if R.is_zero():
                    sols.append((t, j, Infinity))
                    continue
                u = R[0] / g3
                if u in QQ:
                    sols.append((t, j, QQ(u)))
        return sols

    def _local_model(self, W, g3, F, p):
        r"""
        Return the data of the auxiliary curve ``W`` at the prime ``p``, or
        ``None`` if ``p`` does not satisfy the conditions (2.13) of [FW1999]_.

        The conditions are: `p` is inert in `K = \QQ(\beta)`, so that `K_p =
        \QQ_{p^d}` with ring of integers `\ZZ_p[\beta]`, and the model `W':
        Y^2 = X^3 + a_2' X^2 + a_4' X` with `X = p^{2k} X'`, `Y = p^{3k} Y'`
        has good reduction at `p` for a suitable integer `k`.

        OUTPUT: a dictionary with the keys ``"K"``, ``"h"`` (the minimal
        polynomial of `\beta`), ``"d"`` (its degree), ``"p"``, ``"v"`` (the
        valuation at `p`), ``"Ws"`` (the model `W'`), ``"scale"`` (the map
        `W(K) \to W'(K)`), ``"c0"`` (the unit part of `u/X'`), ``"Fres"`` (the
        residue field `\GF{p^d}`), ``"Wt"`` (the reduction of `W'`) and
        ``"red"`` (the reduction map `W(K) \to \tilde W(\GF{p^d})`).

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1))
            sage: F = C.factors()[0]
            sage: W, g3 = C._auxiliary_curve(C.classes()[0]["representative"], F)
            sage: C._local_model(W, g3, F, 3) is None   # u^3 + u + 1 has a root mod 3
            True
            sage: loc = C._local_model(W, g3, F, 5)
            sage: loc["Wt"].base_ring().cardinality()
            125
        """
        K, h, d = F["field"], F["polynomial"], F["degree"]
        if d < 2 or not h.change_ring(GF(p)).is_irreducible():
            return None
        PI = K.ideal(p)

        def v(c):
            return K(c).valuation(PI)

        a2, a4 = W.a2(), W.a4()
        ks = [floor(QQ(v(a4)) / 4)]
        if a2 != 0:
            ks.append(floor(QQ(v(a2)) / 2))
        k0 = min(ks)
        pk = K(p)**k0
        a2s, a4s = a2 / pk**2, a4 / pk**4
        if v(16 * a4s**2 * (a2s**2 - 4 * a4s)) != 0:
            return None
        Ws = EllipticCurve(K, [0, a2s, 0, a4s, 0])

        def scale(R):
            return Ws(0) if R.is_zero() else Ws(R[0] / pk**2, R[1] / pk**3)

        A = pk**2 / g3                      # u = A * X'
        c0 = A / K(p)**v(A)                 # the unit part of A
        Fres = K.residue_field(PI)
        Wt = EllipticCurve(Fres, [Fres(c) for c in Ws.a_invariants()])

        def red(R):
            R = scale(R)
            if R.is_zero() or v(R[0]) < 0:
                return Wt(0)
            return Wt(Fres(R[0]), Fres(R[1]))

        return {"K": K, "h": h, "d": d, "p": ZZ(p), "v": v, "Ws": Ws,
                "scale": scale, "c0": c0, "Fres": Fres, "Wt": Wt, "red": red}

    def _chabauty_at_prime(self, W, g3, F, P, torsion, p, known):
        r"""
        Try to prove with the prime ``p`` that ``known`` contains all points of
        `W(K)` with `u \in \QQ \cup \{\infty\}`. Here `W(K)` has rank `1`, ``P``
        generates it modulo the torsion points ``torsion``, and `K` has degree
        `d \in \{2, 3\}`.

        OUTPUT: ``None`` if ``p`` does not satisfy the conditions (2.13) of
        [FW1999]_; otherwise a dictionary with the keys ``"success"``, ``"p"``
        and ``"cosets"`` (and ``"failure"`` when ``success`` is ``False``).

        The steps are:

        1. Scale `W` to a model `W'` with good reduction at `p`; `p` is inert in
           `K`, so `K_p = \QQ_{p^d}` and `\ZZ_{p^d} = \ZZ_p[\beta]`.
        2. Let `m` be the smallest positive integer with `m\tilde P \in
           -\tilde T_0` for a torsion point `T_0`, and `Q = T_0 + mP`. Then `Q`
           reduces to `\infty`, and every point of `W(K)` is `S + nQ` for a
           unique `S = T + kP` with `-m/2 < k \le m/2` and `n \in \ZZ`. Only
           `S = \infty` reduces to `\infty`.
        3. If `u(S + nQ) \in \QQ`, then `u(\tilde S)` lies in `\GF{p}`; the other
           cosets are dropped.
        4. Write `c_0 X'(S + nQ)` (or `c_0^{-1}/X'(nQ)` for `S = \infty`), with
           `c_0` the unit part of `u/X'`, as a power series in `n` with
           coefficients in `\ZZ_{p^d}`, split it into its components in the
           basis `1, \beta, \beta^2`, and apply Strassmann's theorem to the
           components `1, \dots, d-1` (and, for `d = 3`, to `\theta^{(1)} +
           c\theta^{(2)}` for `c = 1, \dots, p-1`).
        5. Compare the smallest bound with the number of known solutions.
           When `2S = 0` and `k = 0`, the series is even, so `n = 0` counts
           twice. A coset and its negative have the same number of solutions,
           so only one of them is computed.
        """
        # 1. a model with good reduction at p
        loc = self._local_model(W, g3, F, p)
        if loc is None:
            return None
        K, h, d = loc["K"], loc["h"], loc["d"]
        Ws, scale, c0 = loc["Ws"], loc["scale"], loc["c0"]
        Fres, Wt, red = loc["Fres"], loc["Wt"], loc["red"]
        a2s = Ws.a2()

        # 2. the period m and the point T0
        Pt = red(P)
        tors_t = [red(T) for T in torsion]
        order = 1 if Pt.is_zero() else Pt.order()
        jP = Wt(0)
        m = t0 = None
        for j in range(1, order + 1):
            jP += Pt
            if -jP in tors_t:
                m, t0 = j, tors_t.index(-jP)
                break
        T0 = torsion[t0]
        kmin, kmax = -((m - 1) // 2), m // 2
        index = torsion.index
        i_zero = next(t for t, T in enumerate(torsion) if T.is_zero())

        def partner(key):
            t, k = key
            if m % 2 == 0 and k == m // 2:
                return (index(T0 - torsion[t]), k)
            return (index(-torsion[t]), -k)

        # 3. the cosets whose reduction has u in GF(p)
        multt = {0: Wt(0)}
        for k in range(1, kmax + 1):
            multt[k] = multt[k - 1] + Pt
            multt[-k] = -multt[k]
        c0t = Fres(c0)
        relevant = {}
        for t in range(len(torsion)):
            for k in range(kmin, kmax + 1):
                St = tors_t[t] + multt[k]
                if St.is_zero():
                    relevant[(t, k)] = True
                else:
                    ut = c0t * St[0]
                    relevant[(t, k)] = (ut**p == ut)

        # the known solutions, sorted by coset
        known_n = {key: set() for key in relevant}
        for t, j, _ in known:
            k = (j - kmin) % m + kmin
            n = (j - k) // m
            key = (index(torsion[t] - n * T0), k)
            if not relevant[key]:
                raise RuntimeError("a known solution lies in a coset with "
                                   "irrational reduction: this is a bug")
            known_n[key].add(n)

        # 4. power series
        N = self.prec

        def tail(k):
            return k - QQ(k - 1) / (p - 1)

        M = 0
        while tail(M + 1) < N:
            M += 1
        Nw = N + ceil(QQ(M) / (p - 1)) + 5
        L = Qq(p**d, Nw, modulus=h, names='b')
        iota = K.hom([L.gen()], L)
        Kb = L.base_ring()
        WL = EllipticCurve(L, [iota(c) for c in Ws.a_invariants()])

        def toL(R):
            R = scale(R)
            return WL(0) if R.is_zero() else WL(iota(R[0]), iota(R[1]))

        PL = toL(P)
        tors_L = [toL(T) for T in torsion]
        QL = tors_L[t0] + m * PL
        zQ = -QL[0] / QL[1]
        if zQ.valuation() < 1:
            raise RuntimeError("Q does not reduce to infinity: this is a bug")
        FG = Ws.formal_group()
        nlog = M + 2
        while nlog - floor(RR(log(nlog) / log(p))) < Nw:
            nlog += 1
        lg = FG.log(prec=nlog)
        logQ = sum(iota(c) * zQ**j for j, c in enumerate(lg.list()))
        ex = lg.add_bigoh(M + 2).revert()
        Rn = PowerSeriesRing(L, 'n')
        n_ = Rn.gen()
        zn = sum(iota(ex[j]) * logQ**j * n_**j for j in range(1, M + 1)).add_bigoh(M + 1)
        Rz = PowerSeriesRing(L, 'z')
        wL = Rz([iota(c) for c in FG.w(prec=M + 6).list()]).add_bigoh(M + 6)
        w_over_z = wL.shift(-1)              # 1/X'
        V = ~(wL.shift(-3))                  # z^3/w
        a2L, c0L = iota(a2s), iota(c0)
        multL = {0: WL(0)}
        for k in range(1, kmax + 1):
            multL[k] = multL[k - 1] + PL
            multL[-k] = -multL[k]

        def components(c):
            prec = c.precision_absolute()
            lst = c.polynomial().list()
            return [(Kb(lst[j]) if j < len(lst) else Kb(0)).add_bigoh(prec) for j in range(d)]

        cosets = []
        done = set()
        for key in sorted(relevant):
            if not relevant[key] or key in done:
                continue
            done.add(key)
            done.add(partner(key))
            t, k = key
            if key == (i_zero, 0):
                theta = (~c0L) * w_over_z(zn)
            else:
                SL = tors_L[t] + multL[k]
                x0, y0 = SL[0], SL[1]
                U = (1 + y0 * wL) * ~(1 - x0 * w_over_z)
                theta = c0L * ((U**2 - V).shift(-2) - a2L - x0)(zn)
            comps = [components(theta[j]) for j in range(M + 1)]
            series = [[c[e] for c in comps] for e in range(1, d)]
            if d == 3:
                series += [[c[1] + cc * c[2] for c in comps] for cc in range(1, p)]
            bounds = [b for b in (_strassmann_bound(s, tail(M + 1)) for s in series)
                      if b is not None]
            bound = min(bounds) if bounds else None
            even = (partner(key) == key and k == 0)
            count = sum(2 if (even and n == 0) else 1 for n in known_n[key])
            record = {"coset": (torsion[t], k), "bound": bound,
                      "known": sorted(known_n[key])}
            cosets.append(record)
            if bound is not None and count > bound:
                raise RuntimeError("more known solutions than the Strassmann bound "
                                   "at p = %s: this is a bug" % p)
            if bound is None or count < bound:
                return {"success": False, "p": p, "cosets": cosets, "failure": record}
        return {"success": True, "p": p, "cosets": cosets}

    def _rank_one_chabauty(self, W, g3, F, P, torsion):
        r"""
        Find the points of `W(K)` with `u \in \QQ \cup \{\infty\}` when `W(K)`
        has rank `1`, generated by ``P`` modulo ``torsion``, and `[K:\QQ] \in
        \{2, 3\}`.

        OUTPUT: a triple ``(success, u_values, attempts)``.
        """
        known = self._known_solutions(W, g3, P, torsion)
        if self.primes is not None:
            candidates = self.primes
        else:
            candidates = prime_range(3, 1000)
        attempts = []
        for p in candidates:
            if self.primes is None and (len(attempts) >= 5 or p**F["degree"] > 10**6):
                break
            res = self._chabauty_at_prime(W, g3, F, P, torsion, p, known)
            if res is None:
                continue
            attempts.append(res)
            self._print("    p = %s: %s" % (p, "success" if res["success"] else
                                            "failure at coset %s" % (res["failure"],)))
            if res["success"]:
                return True, _unique([u for _, _, u in known]), attempts
        return False, None, attempts

    # ------------------------------------------------------------------
    # Step 5: any rank r < d, with Bruin's Lemma 4.1 and a Mordell-Weil sieve
    # ------------------------------------------------------------------

    def _known_points_by_coordinates(self, W, g3, gens, tor, bound):
        r"""
        Return the triples ``(t, a, u)`` such that `R = T_t + \sum_i a_i P_i`
        has `u(R) = X(R)/g_3 \in \QQ \cup \{\infty\}`, for `|a_i| \le` ``bound``.

        Here `P_i` are the points ``gens`` and `T_t` is the point of index
        ``t`` of the torsion group ``tor`` (a :class:`_TorsionGroup`).

        EXAMPLES:

        An auxiliary curve of rank `2` over a cubic field::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 - 4*x^4 - 4*x^2 + 4))
            sage: F = C.factors()[0]
            sage: W, g3 = C._auxiliary_curve(C.classes()[1]["representative"], F)
            sage: mw = C._mordell_weil(W, (1, 0), C._known_points_on(W, g3))
            sage: F["degree"], mw["rank"], len(mw["torsion"])
            (3, 2, 2)
            sage: tor = _TorsionGroup(mw["torsion"])
            sage: known = C._known_points_by_coordinates(W, g3, mw["gens"], tor, 3)
            sage: [(tor.points[t], a, u) for t, a, u in known]
            [((0 : 1 : 0), (0, 0), +Infinity), ((0 : 0 : 1), (0, 0), 0)]
        """
        mults = []
        for P in gens:
            m = {0: W(0)}
            for j in range(1, bound + 1):
                m[j] = m[j - 1] + P
                m[-j] = -m[j]
            mults.append(m)
        sols = []
        for a in itertools.product(range(-bound, bound + 1), repeat=len(gens)):
            R0 = W(0)
            for ai, m in zip(a, mults):
                R0 += m[ai]
            for t, T in enumerate(tor.points):
                R = T + R0
                if R.is_zero():
                    sols.append((t, a, Infinity))
                elif R[0] / g3 in QQ:
                    sols.append((t, a, QQ(R[0] / g3)))
        return sols

    def _cosets_at_prime(self, W, g3, F, gens, tor, p, known):
        r"""
        Analyse the cosets of the kernel of reduction modulo ``p`` in `W(K)`
        with Lemma 4.1 of [Bru2003]_.

        Here ``gens`` are `r` generators `P_1, \dots, P_r` of `W(K)` modulo
        torsion, with `1 \le r < d = [K:\QQ]`, ``tor`` is the torsion group (a
        :class:`_TorsionGroup`) and ``known`` is the list of known solutions
        ``(t, a, u)`` of :meth:`_known_points_by_coordinates`.

        OUTPUT: ``None`` if ``p`` does not satisfy the conditions (2.13) of
        [FW1999]_. Otherwise a dictionary with the keys:

        - ``"p"``, and ``"kappa"``: the zeros below are known modulo
          `p^\kappa`;
        - ``"lattice"``: the Hermite normal form of `\Lambda = \{a \in \ZZ^r :
          \sum_i a_i \tilde P_i \in \tilde T\}`, where `\tilde T` is the
          reduction of the torsion group;
        - ``"tau"``: the indices of the torsion points `\tau_j` such that `Q_j =
          \tau_j + \sum_i \Lambda_{ji} P_i` reduces to `0`. The points `Q_j`
          are a basis of the kernel of reduction `W_1(K)`;
        - ``"cosets"``: one record for each coset `S + W_1(K)` whose reduction
          has `u \in \GF{p} \cup \{\infty\}`, up to sign. Here `S = T_t + \sum_i
          k_i P_i` with `0 \le k_i < \Lambda_{ii}`, and every point of the coset
          is `S + \sum_j n_j Q_j` with `n \in \ZZ^r`. A record has the keys
          ``"coset"`` (the pair ``(t, k)``), ``"known"`` (the list of `n` of the
          known solutions), ``"status"``, ``"zero"`` and ``"reason"``;
        - ``"success"``: ``True`` if no coset has the status ``"failed"``.

        The status of a coset is:

        - ``"known"``: it contains no solution except the known one;
        - ``"empty"``: it contains no solution;
        - ``"unknown"``: it contains no known solution, and exactly one
          `n^* \in \ZZ_p^r` (or none) satisfies `u(S + \sum_j n^*_j Q_j) \in
          \QQ_p`; ``"zero"`` is `n^*` modulo `p^\kappa`. The Mordell-Weil sieve
          has to show that no `n \in \ZZ^r` is congruent to `n^*`;
        - ``"failed"``: none of the above could be proved.

        ALGORITHM:

        Let `\lambda_j = \log(Q_j) \in p\ZZ_{p^d}` (formal logarithm) and
        `\Phi_S(t) = u(S + \exp(t))`, a power series with coefficients in
        `\ZZ_{p^d}` after scaling (for `S = 0` we use `1/u`). Then `u(S +
        \sum_j n_j Q_j) = \Phi_S(\sum_j \lambda_j n_j)`. Write `\theta^{(i)}(n)`
        for the coefficient of `\beta^i` of this series. If `u(\tilde S) \in
        \GF{p}`, then `f_i = \theta^{(i)}/p` (`1 \le i < d`) satisfies `f \equiv
        b + A n \pmod p`, with `A_{ij}` the coefficient of `\beta^i` in
        `\Phi_S'(0)\lambda_j/p`, because the terms of degree `k \ge 2` have
        valuation at least `k - (k-1)/(p-1) \ge 2`. If `A` has rank `r` modulo
        `p`, the coset has at most one zero (Lemma 4.1, first case).

        If `2S = 0`, the series is even. If moreover `u(S) \in \QQ \cup
        \{\infty\}`, then `\theta^{(i)}/p^2 \equiv (\tilde \Phi_S''(0)/2) L(n)^2`
        with `L(n) = \sum_j (\lambda_j/p) n_j`, and the coset contains only `S`
        if `(\tilde\Phi_S''(0)/2) L(n)^2 \notin \GF{p}` for all `n \in
        \mathbb{P}^{r-1}(\GF{p})` (Lemma 4.1, second case). If `u(S) \notin
        \QQ`, the same expansion shows in many cases that there is no zero.

        If `2S \ne 0` but `2\tilde S = 0`, then `-1` maps the coset to itself,
        so a unique zero `R` satisfies `R = -R`. Then `R` is a `2`-torsion
        point; it is not in `W(K)`, because the torsion points with `u \in \QQ`
        are known. So such a coset with a unique zero and without known
        solutions is empty.

        For the other cosets without known solutions, `n^*` is computed by
        Newton's method. If `r < d - 1`, the remaining equations decide
        whether `n^*` is a zero.

        EXAMPLES:

        An auxiliary curve of rank `2` over a cubic field. At `p = 5` the two
        known solutions (`u = \infty` and `u = 0`) are alone in their cosets,
        and two cosets have one unknown `5`-adic zero::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 - 4*x^4 - 4*x^2 + 4))
            sage: F = C.factors()[0]
            sage: W, g3 = C._auxiliary_curve(C.classes()[1]["representative"], F)
            sage: mw = C._mordell_weil(W, (1, 0), C._known_points_on(W, g3))
            sage: F["degree"], mw["rank"], len(mw["torsion"])
            (3, 2, 2)
            sage: tor = _TorsionGroup(mw["torsion"])
            sage: known = C._known_points_by_coordinates(W, g3, mw["gens"], tor, 3)
            sage: res = C._cosets_at_prime(W, g3, F, mw["gens"], tor, 5, known)
            sage: sorted((rec["status"], rec["reason"]) for rec in res["cosets"])
            [('known', 'Lemma 4.1 (ii)'),
             ('known', 'Lemma 4.1 (ii)'),
             ('unknown', 'Lemma 4.1 (i): one zero, no known solution'),
             ('unknown', 'Lemma 4.1 (i): one zero, no known solution')]
            sage: res["success"], res["kappa"]
            (True, 11)
        """
        loc = self._local_model(W, g3, F, p)
        if loc is None:
            return None
        K, h, d = loc["K"], loc["h"], loc["d"]
        Ws, scale, c0 = loc["Ws"], loc["scale"], loc["c0"]
        Fres, Wt, red = loc["Fres"], loc["Wt"], loc["red"]
        r, nt = len(gens), len(tor.points)
        Fp = GF(p)

        # 1. the reduction of W(K): discrete logarithms and the lattice Lambda
        Pt = [red(P) for P in gens]
        Tt = [red(T) for T in tor.points]
        tor_t = {tuple(T): t for t, T in enumerate(Tt)}
        inv, dl = _point_log(Wt.abelian_group())
        dT = [dl(R) for R in Tt]
        dP = [dl(R) for R in Pt]
        Mred = [[v[i] for v in dP] for i in range(len(inv))]
        diag = [[e if i == j else 0 for j, _ in enumerate(inv)] for i, e in enumerate(inv)]
        Zr = [tuple(int(i == j) for j in range(r)) for i in range(r)]
        Lam = _LatticeCongruence(Zr, Mred, diag + [list(v) for v in dT]).kernel

        def comb(k, pts, zero):
            R = zero
            for ki, Pi in zip(k, pts):
                if ki:
                    R += ki * Pi
            return R

        tau = [tor_t[tuple(-comb(b, Pt, Wt(0)))] for b in Lam]

        def decompose(t, a):
            k, n = _decompose(a, Lam)
            return tor.add[t][tor.neg[tor.combination(n, tau)]], k, n

        def partner(S):
            t, k = decompose(tor.neg[S[0]], tuple(-c for c in S[1]))[:2]
            return (t, k)

        # 2. the cosets whose reduction has u in GF(p) or is 0
        c0t = Fres(c0)
        reductions = [Wt(0)]
        for x in range(p):
            reductions += Wt.lift_x(Fres(x) / c0t, all=True)
        solver = _LatticeCongruence(Zr, Mred, diag)
        relevant = set()
        for g in reductions:
            dg = dl(g)
            for t in range(nt):
                k = solver.solve(tuple(a - b for a, b in zip(dg, dT[t])))
                if k is not None:
                    relevant.add(decompose(t, k)[:2])
                    break
        known_n = {}
        for t, a, _ in known:
            t2, k, n = decompose(t, a)
            if (t2, k) not in relevant:
                raise RuntimeError("a known solution lies in a coset with "
                                   "irrational reduction: this is a bug")
            known_n.setdefault((t2, k), set()).add(n)
        todo = []
        for S in sorted(relevant):
            if partner(S) not in todo:
                todo.append(S)

        # 3. the power series Phi_S(t) = u(S + exp(t))
        N = self.prec

        def tail(k):
            return k - QQ(k - 1) / (p - 1)

        M = 0
        while tail(M + 1) < N:
            M += 1
        Nw = N + ceil(QQ(M) / (p - 1)) + 5
        L = Qq(p**d, Nw, modulus=h, names='b')
        iota = K.hom([L.gen()], L)
        Kb = L.base_ring()
        WL = EllipticCurve(L, [iota(c) for c in Ws.a_invariants()])

        def toL(R):
            R = scale(R)
            return WL(0) if R.is_zero() else WL(iota(R[0]), iota(R[1]))

        PL = [toL(P) for P in gens]
        TL = [toL(T) for T in tor.points]
        FG = Ws.formal_group()
        nlog = M + 2
        while nlog - floor(RR(log(nlog) / log(p))) < Nw:
            nlog += 1
        lgL = [iota(c) for c in FG.log(prec=nlog).list()]
        lam = []
        for j in range(r):
            QL = TL[tau[j]] + comb(Lam[j], PL, WL(0))
            z = -QL[0] / QL[1]
            if z.valuation() < 1:
                raise RuntimeError("Q does not reduce to infinity: this is a bug")
            lam.append(sum(c * z**i for i, c in enumerate(lgL)))
        result = {"p": ZZ(p), "lattice": Lam, "tau": tau, "kappa": N - 1,
                  "cosets": [], "success": False}
        if min(x.precision_absolute() for x in lam) < N + 1:
            result["reason"] = "the p-adic logarithms have too little precision"
            return result
        mu = [x / p for x in lam]
        ex = FG.log(prec=M + 2).revert()
        tt = PowerSeriesRing(L, 't').gen()
        ext = sum(iota(ex[j]) * tt**j for j in range(1, M + 1)).add_bigoh(M + 1)
        Rz = PowerSeriesRing(L, 'z')
        wL = Rz([iota(c) for c in FG.w(prec=M + 6).list()]).add_bigoh(M + 6)
        w_over_z = wL.shift(-1)              # 1/X'
        V = ~(wL.shift(-3))                  # z^3/w
        a2L, c0L = iota(Ws.a2()), iota(c0)
        bt = Fres(K.gen())

        def comps(c):
            prec = c.precision_absolute()
            lst = c.polynomial().list()
            return [(Kb(lst[j]) if j < len(lst) else Kb(0)).add_bigoh(prec) for j in range(d)]

        def residue(c):
            return sum(Fres(ZZ(x.residue())) * bt**i for i, x in enumerate(comps(c)))

        def in_Fp(z):
            return z**p == z

        def phi(S):
            t, k = S
            if t == tor.zero and not any(k):
                return (~c0L) * w_over_z(ext)
            SL = TL[t] + comb(k, PL, WL(0))
            x0, y0 = SL[0], SL[1]
            U = (1 + y0 * wL) * ~(1 - x0 * w_over_z)
            return c0L * ((U**2 - V).shift(-2) - a2L - x0)(ext)

        if r == 1:
            projective = [(1,)]
        else:
            projective = [(1, c) for c in range(p)] + [(0, 1)]

        def newton(Phi, Amat, rows):
            # the unique zero of the equations ``rows`` of f = theta/p
            P0, P1 = Phi.polynomial(), Phi.derivative().polynomial()
            Ar = Amat.matrix_from_rows(rows)
            b = vector(Fp, [Fp((comps(Phi[0])[i + 1] / p).residue()) for i in rows])
            n = [Kb(ZZ(c)) for c in -(Ar.inverse() * b)]
            for _ in range(ceil(log(RR(N), 2)) + 2):
                t0 = sum(nj * lj for nj, lj in zip(n, lam))
                val, der = comps(P0(t0)), P1(t0)
                Fv = [val[i + 1] / p for i in rows]
                J = [[comps(der * lam[j])[i + 1] / p for j in range(r)] for i in rows]
                if r == 1:
                    delta = [Fv[0] / J[0][0]]
                else:
                    det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
                    delta = [(J[1][1] * Fv[0] - J[0][1] * Fv[1]) / det,
                             (J[0][0] * Fv[1] - J[1][0] * Fv[0]) / det]
                n = [nj - dj for nj, dj in zip(n, delta)]
            return n, comps(P0(sum(nj * lj for nj, lj in zip(n, lam))))

        def analyse(S):
            kn = sorted(known_n.get(S, ()))
            rec = {"coset": S, "known": kn, "zero": None, "kappa": None}
            Phi = phi(S)
            c = [Phi[j] for j in range(3)]
            if any(x.valuation() < 1 for x in comps(c[0])[1:]):
                raise RuntimeError("a relevant coset has u(S) not in GF(p): this is a bug")
            if not any(S[1]) and tor.add[S[0]][S[0]] == tor.zero:
                # 2S = 0: the series is even
                q2 = residue(c[2])
                ls = [residue(m) for m in mu]
                if kn == [(0,) * r]:
                    if any(in_Fp(q2 * sum(a * l for a, l in zip(v, ls))**2) for v in projective):
                        rec.update(status="failed", reason="Lemma 4.1 (ii) does not apply")
                    else:
                        rec.update(status="known", reason="Lemma 4.1 (ii)")
                    return rec
                if kn:
                    rec.update(status="failed", reason="2S = 0 and the known solutions "
                               "come in pairs n, -n")
                    return rec
                vals = [x.valuation() for x in comps(c[0])[1:]]
                if min(vals) == 1:
                    rec.update(status="empty", reason="theta/p is a nonzero constant mod p")
                    return rec
                if min(vals) >= N:
                    rec.update(status="failed", reason="not enough p-adic precision")
                    return rec
                zeta = sum(Fres(ZZ((x / p**2).residue())) * bt**i
                           for i, x in enumerate(comps(c[0])) if i > 0)
                if any(in_Fp(zeta + q2 * sum(a * l for a, l in zip(v, ls))**2)
                       for v in itertools.product(range(p), repeat=r)):
                    rec.update(status="failed", reason="theta/p^2 may vanish mod p")
                else:
                    rec.update(status="empty", reason="theta/p^2 has no zero mod p")
                return rec
            Amat = matrix(Fp, [[Fp(comps(c[1] * mu[j])[i].residue()) for j in range(r)]
                               for i in range(1, d)])
            if Amat.rank() < r:
                rec.update(status="failed", reason="Lemma 4.1 (i) does not apply: "
                           "the linear terms have rank < %s mod p" % r)
                return rec
            if partner(S) == S:
                if kn:
                    rec.update(status="failed", reason="-1 maps the coset to itself, "
                               "so the known solutions come in pairs")
                else:
                    rec.update(status="empty", reason="Lemma 4.1 (i): the only possible "
                               "zero is a 2-torsion point that is not in W(K)")
                return rec
            if len(kn) > 1:
                rec.update(status="failed", reason="more than one known solution")
                return rec
            if kn:
                t0 = sum(ZZ(a) * l for a, l in zip(kn[0], lam))
                if any(x.valuation() < N - 1 for x in comps(Phi.polynomial()(t0))[1:]):
                    raise RuntimeError("a known solution is not a zero of the power "
                                       "series: this is a bug")
                rec.update(status="known", reason="Lemma 4.1 (i)")
                return rec
            rows = Amat.pivot_rows()
            n, val = newton(Phi, Amat, rows)
            if any(val[i + 1].valuation() < N - 1 for i in rows):
                rec.update(status="failed", reason="Newton's method did not converge")
                return rec
            if any(val[i + 1].valuation() < N - 2 for i in range(d - 1) if i not in rows):
                rec.update(status="empty", reason="Lemma 4.1 (i), and the remaining "
                           "equations do not vanish at the zero of the others")
                return rec
            kappa = min([N - 1] + [x.precision_absolute() for x in n])
            rec.update(status="unknown", reason="Lemma 4.1 (i): one zero, no known solution",
                       zero=tuple(int(ZZ(x.lift()) % p**kappa) for x in n), kappa=int(kappa))
            return rec

        result["cosets"] = _parallel_map(analyse, todo, self.ncpu)
        unknown = [rec for rec in result["cosets"] if rec["status"] == "unknown"]
        if unknown:
            result["kappa"] = min(rec["kappa"] for rec in unknown)
        result["success"] = all(rec["status"] != "failed" for rec in result["cosets"])
        return result

    def _padic_classes(self, res, tor, records, negatives=True):
        r"""
        Return the condition of the Mordell-Weil sieve given by the zeros of
        ``records`` (cosets with the status ``"unknown"`` in the analysis
        ``res`` of a prime `p`, see :meth:`_cosets_at_prime`).

        Let `\kappa` be ``res["kappa"]`` and `W_1` the kernel of reduction. A
        point `R = T_t + \sum_i a_i P_i` of such a coset with `u(R) \in \QQ` is
        congruent modulo `p^\kappa W_1` to `S + \sum_j n^*_j Q_j`, where `n^*`
        is the zero of the coset (or, with ``negatives``, to its negative).

        OUTPUT: a dictionary with the keys ``"M"`` (the identity matrix),
        ``"Omega"`` (the Hermite normal form of `\Omega = \{a \in \ZZ^r : (0, a)
        \in p^\kappa W_1\}`), ``"allowed"`` (a dictionary that maps each
        torsion index `t` to the list of residues modulo `\Omega` of the
        vectors `a` allowed by this condition) and ``"size"``.
        """
        Lam, tau, kappa = res["lattice"], res["tau"], res["kappa"]
        r, nt = len(Lam), len(tor.points)
        mu = int(res["p"])**kappa

        def times_lattice(y, scale=1):
            return [scale * sum(y[j] * Lam[j][k] for j in range(r)) for k in range(r)]

        # the torsion parts of p^kappa W_1 = {(mu*tau(y), mu*Lam^t y)}
        fibre = {}
        Y0 = [tuple(tor.exponent * int(i == j) for j in range(r)) for i in range(r)]
        for y in itertools.product(range(tor.exponent), repeat=r):
            D = tor.mul(mu, tor.combination(y, tau))
            if D == tor.zero:
                Y0.append(y)
            fibre.setdefault(D, y)
        Omega = _hnf([times_lattice(y, mu) for y in _hnf(Y0, r)], r)
        allowed = {t: set() for t in range(nt)}
        for rec in records:
            ts, ks = rec["coset"]
            n = [c % mu for c in rec["zero"]]
            tR = tor.add[ts][tor.combination(n, tau)]
            aR = [k + c for k, c in zip(ks, times_lattice(n))]
            points = [(tR, aR)]
            if negatives:
                points.append((tor.neg[tR], [-c for c in aR]))
            for tP, aP in points:
                for t in range(nt):
                    D = tor.add[t][tor.neg[tP]]
                    if D in fibre:
                        a = [c + e for c, e in zip(aP, times_lattice(fibre[D], mu))]
                        allowed[t].add(_reduce_mod(a, Omega))
        allowed = {t: sorted(v) for t, v in allowed.items()}
        return {"p": res["p"], "M": [[int(i == j) for j in range(r)] for i in range(r)],
                "Omega": Omega, "allowed": allowed,
                "size": max(len(v) for v in allowed.values())}

    def _sieve_prime(self, W, g3, F, gens, tor, ell):
        r"""
        Return the data of the auxiliary prime ``ell`` for the Mordell-Weil
        sieve, or ``None`` if ``ell`` cannot be used.

        The prime `\ell` must be odd and unramified in `K`. If it is inert,
        the model of :meth:`_local_model` is used, as in the conditions (2.13)
        of [FW1999]_. Otherwise `W` must have good reduction and `g_3` must be
        a unit at every prime `v` above `\ell`. A point `R = T_t + \sum_i a_i
        P_i` with `u(R) \in \QQ` reduces at every `v` to a point with the same
        value `\tilde u \in \GF{\ell}`, or to `0` at every `v` if `u(R)` is not
        `\ell`-integral ([Mou2014]_, Theorem 4.1). In discrete logarithms in
        `\prod_v \tilde W(k_v)` this reads `\log \tilde T_t + M a \in D
        \pmod{\Omega}`.

        OUTPUT: a dictionary with the keys ``"p"``, ``"M"``, ``"Omega"``,
        ``"torsion"`` (the discrete logarithms of the reduced torsion points),
        ``"points"`` (the tuples of reduced points allowed by the condition),
        ``"size"`` (their number), ``"dlog"`` (the discrete logarithm of a
        tuple of points), ``"dlogs"`` (the same for a list of tuples, faster)
        and ``"reduce"`` (the reduction map `W(K) \to \prod_v \tilde W(k_v)`).
        The key ``"allowed"`` is added by :meth:`_mordell_weil_sieve` when the
        prime is used.

        EXAMPLES:

        In `\QQ(\beta)`, `\beta^3 + \beta + 1 = 0`, the prime `7` is inert, `13`
        is the product of two primes and `47` splits completely::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1))
            sage: F = C.factors()[0]
            sage: W, g3 = C._auxiliary_curve(C.classes()[0]["representative"], F)
            sage: mw = C._mordell_weil(W, (0, 0))
            sage: tor = _TorsionGroup(mw["torsion"])
            sage: [len(F["field"].primes_above(q)) for q in (7, 13, 47)]
            [1, 2, 3]
            sage: cs = [C._sieve_prime(W, g3, F, mw["gens"], tor, q) for q in (7, 13, 47)]
            sage: [len(c["points"][0]) for c in cs]
            [1, 2, 3]

        The known solutions satisfy the conditions::

            sage: known = C._known_points_by_coordinates(W, g3, mw["gens"], tor, 3)
            sage: def ok(c, t, a):
            ....:     mods = [row[i] for i, row in enumerate(c["Omega"])]
            ....:     v = tuple((c["torsion"][t][i] + sum(c["M"][i][k] * a[k] for k in range(len(a)))) % m
            ....:               for i, m in enumerate(mods))
            ....:     return v in set(c["dlog"](P) for P in c["points"])
            sage: all(ok(c, t, a) for c in cs for t, a, u in known)
            True
            sage: all(c["dlogs"](c["points"]) == [c["dlog"](P) for P in c["points"]] for c in cs)
            True
        """
        K = F["field"]
        if ell == 2 or K.discriminant() % ell == 0:
            return None
        loc = self._local_model(W, g3, F, ell)
        components = []
        if loc is not None:
            # inert: the model of (2.13), with theta = c0 X' in place of u
            k, c0t = loc["Fres"], loc["Fres"](loc["c0"])
            components.append((loc["Wt"], loc["red"], lambda x, k=k, c=c0t: k(x) / c))
        else:
            primes = K.primes_above(ell)
            if len(primes) == 1:
                return None
            a_inv = W.a_invariants()
            for v in primes:
                if (any(K(c).valuation(v) < 0 for c in a_inv)
                        or W.discriminant().valuation(v) != 0 or K(g3).valuation(v) != 0):
                    return None
                k = K.residue_field(v)
                Wt = EllipticCurve(k, [k(c) for c in a_inv])

                def red(R, v=v, k=k, Wt=Wt):
                    if R.is_zero() or R[0].valuation(v) < 0:
                        return Wt(0)
                    return Wt(k(R[0]), k(R[1]))

                components.append((Wt, red, lambda x, k=k, g=k(g3): k(x) * g))
        groups = []
        for Wt, _, _ in components:
            A = Wt.abelian_group()
            groups.append((A, _point_log(A)))

        def dl(points):
            return sum((log(R) for (_, (_, log)), R in zip(groups, points)), ())

        def dlogs(tuples):
            # many discrete logarithms: a group is listed in a table when this
            # costs fewer additions than the logarithms (about 400 each)
            tables = []
            for A, (inv, _) in groups:
                if not inv or prod(inv) > min(300000, 400 * len(tuples)):
                    tables.append(None)
                    continue
                g = [G.element() for G in A.gens()]
                table, R2 = {}, g[0].curve()(0)
                for c2 in range(inv[1] if len(inv) > 1 else 1):
                    R = R2
                    for c1 in range(inv[0]):
                        table[tuple(R)] = (c1, c2)[:len(inv)]
                        R += g[0]
                    if len(inv) > 1:
                        R2 += g[1]
                tables.append(table)
            out = []
            for points in tuples:
                v = ()
                for table, (_, (_, log)), R in zip(tables, groups, points):
                    v += log(R) if table is None else table[tuple(R)]
                out.append(v)
            return out

        def reduce(R):
            return tuple(red(R) for _, red, _ in components)

        mods = [e for _, (inv, _) in groups for e in inv]
        logs = dlogs([reduce(P) for P in gens] + [reduce(T) for T in tor.points])
        dP, dT = logs[:len(gens)], logs[len(gens):]
        lists = [[Wt.lift_x(X(x), all=True) for x in range(ell)] for Wt, _, X in components]
        points = [tuple(Wt(0) for Wt, _, _ in components)]
        for x in range(ell):
            points += list(itertools.product(*[lst[x] for lst in lists]))
        return {"p": ZZ(ell), "M": [[v[i] for v in dP] for i in range(len(mods))],
                "Omega": [[e if i == j else 0 for j in range(len(mods))]
                          for i, e in enumerate(mods)],
                "torsion": dT, "points": points,
                "size": len(points), "dlog": dl, "dlogs": dlogs, "reduce": reduce}

    def _mordell_weil_sieve(self, W, g3, F, gens, tor, base, good, cache=None, stop=None):
        r"""
        Try to show that the cosets with the status ``"unknown"`` in the
        analysis ``base`` of a prime `p_0` contain no point with `u \in \QQ`.

        This is the Mordell-Weil sieve of [Mou2014]_, Theorem 4.1, with `L =
        W(K)` (so `N = 1`), combined with the `p`-adic information of the good
        primes ``good``. The auxiliary primes are the first `60` odd primes
        that :meth:`_sieve_prime` accepts (inert or not). With ``ncpu > 1``
        they are set up in parallel; a process sends back only the matrices,
        so the discrete logarithms of the allowed points of a chosen prime
        are computed again in one process. If that process uses other
        generators of the groups of points, the congruence of the prime is
        computed again; its kernel and the index of its image do not depend
        on the generators, so the choice of the primes stays valid (this is
        checked).

        For each unknown coset `S` and each torsion point `T_t`, the possible
        vectors `a` of `R = T_t + \sum_i a_i P_i` start as one residue class
        modulo the lattice `\Omega_0` of `p_0^\kappa W_1` (the zero of `S`). A
        prime `q` with condition `M a \in D_t \pmod{\Omega_q}` replaces the
        lattice `L` by `L' = \{l \in L : M l \in \Omega_q\}` and each residue
        `w` modulo `L` by the residues `w + l` modulo `L'` (`l \in L`) that
        satisfy the condition. The coset contains no solution when no
        residue is left. The primes are taken in the order that makes the
        expected number of residues smallest.

        The dictionary ``cache``, if given, keeps the auxiliary primes for
        the next call with the same good primes (for example with another
        base prime). The function ``stop``, if given, is called with the
        output after each round of primes; when it returns ``True`` the sieve
        stops (for example because the residues contain a solution, which no
        prime can rule out).

        OUTPUT: a dictionary with the keys ``"success"``, ``"primes"`` (the
        primes used, in order), ``"cosets"`` (for each unknown coset, the
        number of residues left, ``0`` if it is excluded) and
        ``"survivors"`` (for each coset with at most `20` residues left for
        each torsion index `t`, the triples ``(t, residues, L)``, where the
        residues are taken modulo the lattice with the rows ``L``).
        """
        r, nt = len(gens), len(tor.points)
        unknown = [rec for rec in base["cosets"] if rec["status"] == "unknown"]
        start = self._padic_classes(base, tor, [], negatives=False)["Omega"]
        conditions = []
        for res in good:
            if res is not base:
                recs = [rec for rec in res["cosets"] if rec["status"] == "unknown"]
                conditions.append(self._padic_classes(res, tor, recs))
        used = set(int(res["p"]) for res in good)
        parallel = self.ncpu > 1
        if cache is not None and cache.get("used") == used:
            pool = cache["pool"]
        else:
            pool = None

        def make(ell):
            c = self._sieve_prime(W, g3, F, gens, tor, ell)
            if c is None or not parallel:
                return c
            # a process cannot send back the functions of c
            return {key: c[key] for key in ("p", "M", "Omega", "torsion", "size")}

        # the first 60 primes that _sieve_prime accepts, set up in batches
        if pool is None:
            pool, pos = [], 0
            candidates = [ell for ell in prime_range(3, 2000) if ell not in used]
            while len(pool) < 60 and pos < len(candidates):
                size = 60 - len(pool)
                if parallel:
                    size = max(size + 8, 4 * self.ncpu)
                batch, pos = candidates[pos:pos + size], pos + size
                pool += [c for c in _parallel_map(make, batch, self.ncpu) if c is not None]
            pool = pool[:60]
            if cache is not None:
                cache.update(used=used, pool=pool)
        conditions += pool

        # The primes are added greedily; if residues are left, more primes
        # are added and the sieve is run again on the cosets that are left.
        chain, state = [], {"L": start, "expected": 1, "remaining": conditions}

        def extend(target):
            while state["remaining"] and state["expected"] > target and len(chain) < 60:
                options = []
                for c in state["remaining"]:
                    S = _LatticeCongruence(state["L"], c["M"], c["Omega"])
                    options.append((QQ(c["size"]) / S.cokernel_order, int(c["p"]), c, S))
                g, _, c, S = min(options, key=lambda o: (o[0], o[1]))
                chain.append((c, S, state["L"]))
                state["remaining"] = [o[2] for o in options if o[2] is not c]
                state["L"] = S.kernel
                state["expected"] *= g
            # discrete logarithms of the allowed points at the new primes
            new = [i for i, (c, _, _) in enumerate(chain) if "allowed" not in c]

            def logs_of(c):
                if "dlogs" in c:
                    return {"logs": c["dlogs"](c["points"])}
                d = self._sieve_prime(W, g3, F, gens, tor, c["p"])
                return {"M": d["M"], "Omega": d["Omega"], "torsion": d["torsion"],
                        "logs": d["dlogs"](d["points"])}

            for i, lg in zip(new, _parallel_map(logs_of, [chain[i][0] for i in new], self.ncpu)):
                c, S, L0 = chain[i]
                if "M" in lg:
                    # This process may have chosen other generators of the
                    # groups of points, so M can change. The lattice of the l
                    # with sum l_i P_i = 0 at every v, and the index of the
                    # image, do not depend on the generators.
                    if (lg["M"], lg["Omega"]) != (c["M"], c["Omega"]):
                        S2 = _LatticeCongruence(L0, lg["M"], lg["Omega"])
                        if S2.kernel != S.kernel or S2.cokernel_order != S.cokernel_order:
                            raise RuntimeError("the sieve condition at %s depends on the "
                                               "generators: this is a bug" % c["p"])
                        S = S2
                    c.update(M=lg["M"], Omega=lg["Omega"], torsion=lg["torsion"])
                    chain[i] = (c, S, L0)
                mods = [row[i] for i, row in enumerate(c["Omega"])]
                c["allowed"] = {t: sorted(set(tuple((x - y) % e for x, y, e
                                                    in zip(v, c["torsion"][t], mods))
                                              for v in lg["logs"])) for t in range(nt)}

        cap = 200000

        def sieve(rec):
            first = self._padic_classes(base, tor, [rec], negatives=False)["allowed"]
            left, survivors = 0, []
            for t in range(nt):
                residues, lattice = set(first[t]), start
                for c, S, _ in chain:
                    if not residues or len(residues) > cap:
                        break
                    M, targets = c["M"], c["allowed"][t]
                    new = set()
                    for w in residues:
                        Mw = [sum(row[k] * w[k] for k in range(r)) for row in M]
                        for tg in targets:
                            l = S.solve([x - y for x, y in zip(tg, Mw)])
                            if l is not None:
                                new.add(_reduce_mod([x + y for x, y in zip(w, l)], S.kernel))
                    residues, lattice = new, S.kernel
                left += len(residues)
                if 0 < len(residues) <= 20:
                    survivors.append((t, sorted(residues), lattice))
            return left, survivors

        left, survivors = {}, {}

        def output():
            return {"success": not any(left.values()),
                    "primes": [int(c["p"]) for c, _, _ in chain],
                    "cosets": [(rec["coset"], left[rec["coset"]]) for rec in unknown],
                    "survivors": [(rec["coset"], survivors[rec["coset"]]) for rec in unknown
                                  if left[rec["coset"]]]}

        for target in (1e-4, 1e-12, 1e-30):
            length = len(chain)
            extend(target)
            todo = [rec for rec in unknown if left.get(rec["coset"]) != 0]
            if left and len(chain) == length:
                break
            self._print("    sieve primes: %s" % [int(c["p"]) for c, _, _ in chain])
            for rec, (n, surv) in zip(todo, _parallel_map(sieve, todo, self.ncpu)):
                left[rec["coset"]], survivors[rec["coset"]] = n, surv
            if not any(left.values()) or (stop is not None and stop(output())):
                break
        return output()

    def _points_from_residues(self, W, g3, gens, tor, sieve, bound):
        r"""
        Return the solutions `(t, a, u)` among the residues that the
        Mordell-Weil sieve ``sieve`` (an output of :meth:`_mordell_weil_sieve`)
        leaves.

        A residue `w` modulo a lattice `L` stands for the points `R = T_t +
        \sum_i a_i P_i` with `a \equiv w \pmod{L}`. The lattice `L` has a huge
        index, so `w + L` contains at most one short vector `a`; it is found
        with :func:`_short_representative`. If `\max_i |a_i| \le` ``bound``
        and `u(R) \in \QQ \cup \{\infty\}`, then `R` is a solution that the
        search of small points did not find (it was outside the search box).
        """
        sols = []
        for _, survivors in sieve["survivors"]:
            for t, residues, lattice in survivors:
                for w in residues:
                    a = _short_representative(w, lattice)
                    if max(abs(c) for c in a) > bound:
                        continue
                    R = tor.points[t]
                    for c, P in zip(a, gens):
                        R += c * P
                    if R.is_zero():
                        sols.append((t, a, Infinity))
                    elif R[0] / g3 in QQ:
                        sols.append((t, a, QQ(R[0] / g3)))
        return sols

    def _bruin_chabauty(self, W, g3, F, gens, torsion):
        r"""
        Find the points of `W(K)` with `u \in \QQ \cup \{\infty\}` when `W(K)`
        has rank `r` with `1 \le r < d = [K:\QQ]`, generated by ``gens``
        modulo ``torsion``.

        The steps are:

        1. Search for solutions `T + \sum_i a_i P_i` with small `|a_i|`.
        2. For primes `p` that satisfy the conditions (2.13) of [FW1999]_,
           analyse the cosets of the kernel of reduction with Lemma 4.1 of
           [Bru2003]_ (see :meth:`_cosets_at_prime`). A prime is *good* if
           every coset is handled: each known solution is the only solution of
           its coset, and each other coset is empty or has one unknown
           `p`-adic zero.
        3. Collect up to three good primes; the base prime is the one with
           the fewest unknown zeros.
        4. Exclude the unknown zeros with the Mordell-Weil sieve (see
           :meth:`_mordell_weil_sieve`).
        5. If residues are left, look for a solution among them (see
           :meth:`_points_from_residues`). A solution outside the search box
           shows up in this way; it becomes a known solution, and the steps
           2-4 are done again. If there is no such solution, try the other
           good primes as base prime.

        OUTPUT: a triple ``(success, u_values, info)``; ``info`` is a
        dictionary with the keys ``"attempts"`` (the analyses of the primes),
        ``"base"`` (the base prime), ``"sieve"``, ``"found"`` (the solutions
        found among the residues of the sieve) and ``"reason"``.

        EXAMPLES:

        The auxiliary curve of rank `2` of :meth:`_cosets_at_prime`: the sieve
        rules out the two unknown `5`-adic zeros, so the only solutions are
        the known ones::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 - 4*x^4 - 4*x^2 + 4))
            sage: F = C.factors()[0]
            sage: W, g3 = C._auxiliary_curve(C.classes()[1]["representative"], F)
            sage: mw = C._mordell_weil(W, (1, 0), C._known_points_on(W, g3))
            sage: F["degree"], mw["rank"], len(mw["torsion"])
            (3, 2, 2)
            sage: ok, u_values, info = C._bruin_chabauty(W, g3, F, mw["gens"], mw["torsion"])  # long time
            sage: ok, u_values, info["base"]                     # long time
            (True, [+Infinity, 0], 5)
            sage: [n for S, n in info["sieve"]["cosets"]]        # long time
            [0, 0]

        With ``search_bound=1`` the search misses the solutions `\pm 2P` of an
        auxiliary curve of rank `1`. The sieve cannot rule out their coset,
        and its residues give the solution `2P`::

            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), search_bound=1)
            sage: F = C.factors()[0]
            sage: W, g3 = C._auxiliary_curve(C.classes()[0]["representative"], F)
            sage: mw = C._mordell_weil(W, (0, 0), C._known_points_on(W, g3))
            sage: ok, u_values, info = C._bruin_chabauty(W, g3, F, mw["gens"], mw["torsion"])  # long time
            sage: ok, u_values, info["found"]                    # long time
            (True, [+Infinity, 0, 1/4], [(0, (2,), 1/4)])
        """
        tor = _TorsionGroup(torsion)
        r, d = len(gens), F["degree"]
        bound = self.search_bound if r == 1 else max(2, self.search_bound // 2)
        known = self._known_points_by_coordinates(W, g3, gens, tor, bound)
        info = {"attempts": [], "base": None, "sieve": None, "reason": None, "found": []}
        if self.primes is not None:
            candidates = list(self.primes)
        else:
            candidates = [p for p in prime_range(3, 1000) if p**d <= 10**6]

        def at_prime(p):
            # one process for each prime, so its cosets are done in this process
            saved, self.ncpu = self.ncpu, 1
            try:
                return self._cosets_at_prime(W, g3, F, gens, tor, p, known)
            finally:
                self.ncpu = saved

        def good_primes():
            # With ncpu > 1, a batch of primes (that satisfy (2.13)) is done in
            # parallel. The batch has no more primes than can still be used,
            # and the results are read in order, so the same primes are used
            # as in a computation with one process.
            attempts, good, pos = [], [], 0

            def enough():
                return self.primes is None and (len(good) >= 3 or len(attempts) >= 10)

            while pos < len(candidates) and not enough():
                size = self.ncpu
                if self.primes is None:
                    size = min(size, 3 - len(good), 10 - len(attempts))
                batch = []
                while pos < len(candidates) and len(batch) < size:
                    p, pos = candidates[pos], pos + 1
                    if self.ncpu == 1 or self._local_model(W, g3, F, p) is not None:
                        batch.append(p)
                if len(batch) == 1:
                    results = [self._cosets_at_prime(W, g3, F, gens, tor, batch[0], known)]
                else:
                    results = _parallel_map(at_prime, batch, self.ncpu)
                for p, res in zip(batch, results):
                    if res is None or enough():
                        continue
                    attempts.append(res)
                    count = {}
                    for rec in res["cosets"]:
                        count[rec["status"]] = count.get(rec["status"], 0) + 1
                    self._print("    p = %s: %s" % (p, ", ".join("%s %s" % (v, k)
                                                              for k, v in sorted(count.items()))))
                    if res["success"]:
                        good.append(res)
            return attempts, good

        def unknown(res):
            return sum(rec["status"] == "unknown" for rec in res["cosets"])

        cache = {}                       # the auxiliary primes, kept for the retries
        check = 10 * max(bound, 2)       # the size of the solutions sought among residues
        for _ in range(5):
            u_values = _unique([u for _, _, u in known])
            info["attempts"], good = good_primes()
            if not good:
                info["reason"] = "Lemma 4.1 failed at every prime that was tried"
                return False, None, info
            order = sorted(good, key=lambda res: (unknown(res), res["p"]))
            info["base"] = order[0]["p"]
            if not unknown(order[0]):
                return True, u_values, info
            # Retry 1: a coset with residues left may contain a solution that
            # is outside the search box; the residues say where it must be.
            seen = set((t, a) for t, a, _ in known)

            def new_solutions(sv):
                return [sol for sol in self._points_from_residues(W, g3, gens, tor, sv, check)
                        if (sol[0], sol[1]) not in seen]

            sv = self._mordell_weil_sieve(W, g3, F, gens, tor, order[0], good, cache,
                                          stop=lambda sv: bool(new_solutions(sv)))
            info["sieve"] = sv
            if sv["success"]:
                return True, u_values, info
            new = new_solutions(sv)
            if not new:
                break
            for t, a, u in new:
                for sol in ((t, a, u), (tor.neg[t], tuple(-c for c in a), u)):
                    if (sol[0], sol[1]) not in seen:
                        known.append(sol)
                        seen.add((sol[0], sol[1]))
            info["found"] += new
            self._print("    the residues of the sieve contain the solutions %s outside the "
                        "search box; starting again" % [(t, a) for t, a, _ in new])
        else:
            info["reason"] = "the sieve kept finding new solutions"
            return False, None, info
        # Retry 2: another good prime as base. The sieve then starts from
        # other p-adic classes, so the auxiliary primes are chosen differently.
        for res in order[1:]:
            self._print("    trying p = %s as base prime" % res["p"])
            other = self._mordell_weil_sieve(W, g3, F, gens, tor, res, good, cache)
            if other["success"]:
                info["base"], info["sieve"] = res["p"], other
                return True, u_values, info
        info["reason"] = ("the Mordell-Weil sieve (base prime %s, primes %s) left %s; the "
                          "residues contain no solution with |a_i| <= %s, and the other good "
                          "primes %s as base did not help"
                          % (order[0]["p"], sv["primes"],
                             ", ".join("%s residues in the coset %s" % (n, S)
                                       for S, n in sv["cosets"] if n),
                             check, [int(res["p"]) for res in order[1:]]))
        return False, None, info

    # ------------------------------------------------------------------
    # Putting it together
    # ------------------------------------------------------------------

    def _mordell_weil_of(self, ci, fi):
        r"""
        Return the result of :meth:`_mordell_weil` for the auxiliary curve of
        the class number ``ci`` of :meth:`classes` and the factor number
        ``fi`` of :meth:`factors`, and keep it.

        Simon's 2-descent makes random choices. Here it gets a random seed of
        its own, made from the current random seed and the pair
        ``(ci, fi)``. So the result does not depend on the order of the
        computations, nor on the process where it is done.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1))
            sage: mw = C._mordell_weil_of(0, 0)
            sage: mw["certified"], mw["rank"], mw["info"]
            (True, 1, '2-descent')
            sage: C._mordell_weil_of(0, 0) is mw
            True
        """
        from sage.misc.randstate import current_randstate, seed
        key = ("mordell-weil", ci, fi)
        if key not in self._cache:
            W, g3 = self._auxiliary_curve(self.classes()[ci]["representative"],
                                          self.factors()[fi])
            with seed(current_randstate().seed() + 3 * ci + fi):
                current_randstate().set_seed_pari()
                self._cache[key] = self._mordell_weil(W, (ci, fi), self._known_points_on(W, g3))
        return self._cache[key]

    def _mordell_weil_of_class(self, ci):
        r"""
        Return the results of :meth:`_mordell_weil_of` for the class number
        ``ci``, as a dictionary ``{fi: result}``.

        The factors are taken in the order of :meth:`_solve`, which stops at
        a curve of rank `0`: its torsion points give the class. The factors
        come in order of degree, so a factor before the last one has degree
        `1`, and :meth:`_solve` goes on to the next factor unless the rank is
        `0`. So these are exactly the groups that :meth:`_solve` needs.
        """
        out = {}
        for fi in range(len(self.factors())):
            mw = out[fi] = self._mordell_weil_of(ci, fi)
            if mw["certified"] and mw["rank"] == 0:
                break
        return out

    def _mordell_weil_in_parallel(self):
        r"""
        Compute the Mordell--Weil groups that :meth:`_solve` needs, for all the
        classes that are not pruned, with ``ncpu`` processes: each class is
        done in its own process.

        Simon's 2-descent, which computes these groups, is the slowest part
        of most classes, and one 2-descent cannot be shared between
        processes. The rest of the work (Strassmann's theorem, Lemma 4.1 and
        the sieve) is then done class by class, and it uses all the
        processes. With ``ncpu = 1``, or with only one class, this does
        nothing: :meth:`_solve` computes each group when it needs it.

        A class whose curves all have an unknown group, or a rank that is
        not smaller than the degree, with at least one unknown group, makes
        :meth:`_solve` stop with a :class:`MordellWeilError`. When the groups
        of such a class and of all the classes before it are known, the other
        processes are stopped, because :meth:`_solve` does not need them.

        EXAMPLES:

        [FW1999]_, Example 3.2: four classes, and a cubic with two factors.
        For two classes, the curve of the factor `u + 1` has rank `0`, so the
        factor `u^2 - 3u + 1` is not needed. The results are the same as with
        one process::

            sage: R.<x> = QQ[]
            sage: H = HyperellipticCurve(x^6 - 2*x^4 - 2*x^2 + 1)
            sage: C = EllipticChabautyBielliptic(H, ncpu=2)
            sage: C._mordell_weil_in_parallel()             # long time
            sage: keys = sorted(k for k in C._cache if k[0] == "mordell-weil")   # long time
            sage: [(k[1], k[2], C._cache[k]["rank"]) for k in keys]               # long time
            [(0, 0, 0), (1, 0, 1), (1, 1, 1), (2, 0, 0), (3, 0, 1), (3, 1, 1)]
            sage: D = EllipticChabautyBielliptic(H)
            sage: all(D._mordell_weil_of(k[1], k[2])["rank"] == C._cache[k]["rank"]   # long time
            ....:     for k in keys)
            True
        """
        todo = [ci for ci, C in enumerate(self.classes())
                if not C["pruned"] and ("mordell-weil", ci, 0) not in self._cache]
        if self.ncpu <= 1 or len(todo) <= 1:
            return
        self.search_points()      # every class needs them: compute them only once
        degrees = [F["degree"] for F in self.factors()]

        def fails(res):
            # True if _solve will stop with a MordellWeilError at this class
            if any(mw["certified"] and mw["rank"] < degrees[fi] for fi, mw in res.items()):
                return False
            return any(not mw["certified"] and (mw.get("lower") is None or mw["lower"] < degrees[fi])
                       for fi, mw in res.items())

        failing = {}

        def stop(value):
            ci, res = value
            failing[ci] = fails(res)
            for cj in todo:                 # is the first class with an error known?
                if cj not in failing:
                    return False
                if failing[cj]:
                    return True
            return False

        self._print("computing the Mordell-Weil groups of %s classes in parallel" % len(todo))
        results = _parallel_map(lambda ci: (ci, self._mordell_weil_of_class(ci)), todo,
                                min(self.ncpu, len(todo)), stop=stop)
        for value in results:
            if value is not None:
                ci, res = value
                for fi, mw in res.items():
                    self._cache[("mordell-weil", ci, fi)] = mw

    def _solve(self):
        i = self._i
        factors = self.factors()
        self._mordell_weil_in_parallel()
        u_values = []
        unresolved = []
        status = []
        for ci, C in enumerate(self.classes()):
            R = C["representative"]
            if C["pruned"]:
                self._print("class %s of %s: pruned with the other quotient" % (R, self.quotient))
                status.append("pruned")
                continue
            reasons = []
            failures = []           # the curves whose Mordell-Weil group is unknown
            resolved = False
            for fi, F in enumerate(factors):
                W, g3 = self._auxiliary_curve(R, F)
                d = F["degree"]
                self._print("class %s, factor %s: %s" % (R, F["polynomial"], W))
                mw = self._mordell_weil_of(ci, fi)
                where = "factor %s (degree %s)" % (F["polynomial"], d)
                if not mw["certified"]:
                    if mw.get("lower") is not None and mw["lower"] >= d:
                        reasons.append("%s: the rank is at least %s, not smaller than the "
                                       "degree" % (where, mw["lower"]))
                    else:
                        reasons.append("%s: %s" % (where, mw["info"]))
                        failures.append(((ci, fi), W, mw))
                    continue
                r = mw["rank"]
                self._print("    rank %s" % r)
                if r == 0:
                    u_values += [Infinity] + [T[0] / g3 for T in mw["torsion"]
                                              if not T.is_zero() and T[0] / g3 in QQ]
                    resolved = True
                    break
                if r >= d:
                    reasons.append("%s: rank %s is not smaller than the degree" % (where, r))
                    continue
                if r == 1:
                    ok, us, attempts = self._rank_one_chabauty(W, g3, F, mw["gens"][0],
                                                               mw["torsion"])
                    if ok:
                        u_values += us
                        resolved = True
                        break
                    if not attempts:
                        reasons.append("%s: rank 1, but no suitable prime was found" % where)
                    for a in attempts:
                        fail = a["failure"]
                        reasons.append("%s: rank 1, at p = %s the coset %s + %s*P has "
                                       "Strassmann bound %s but the known solutions are n = %s"
                                       % (where, a["p"], fail["coset"][0], fail["coset"][1],
                                          fail["bound"], fail["known"]))
                    self._print("    Strassmann failed; trying Lemma 4.1 and the sieve")
                ok, us, info = self._bruin_chabauty(W, g3, F, mw["gens"], mw["torsion"])
                if ok:
                    u_values += us
                    resolved = True
                    break
                reasons.append("%s: rank %s, %s" % (where, r, info["reason"]))
            status.append("resolved" if resolved else "unresolved")
            if not resolved and failures:
                raise self._mordell_weil_error(R, failures)
            if not resolved:
                unresolved.append({"quotient": self.quotient, "class": R,
                                   "reasons": reasons})
        u_values = [QQ(u) if u != Infinity else u for u in u_values]
        points = [P for u in _unique(u_values) for P in self._points_with_u(i, u)]
        # consistency check with the small search
        for P in self.search_points():
            idx = self._class_index(self.phi1(P) if i == 1 else self.phi2(P))
            if status[idx] == "pruned" or (status[idx] == "resolved"
                                          and not any(_same_point(P, Q) for Q in points)):
                raise RuntimeError("the rational point %s was not found: this is a bug" % (P,))
        return self._finalize(points + self.search_points()), unresolved

    def _mordell_weil_error(self, R, failures):
        r"""
        Return the :class:`MordellWeilError` for the class of ``R``, whose
        auxiliary curves in ``failures`` (triples ``(key, W, mw)``) have a
        Mordell-Weil group that could not be computed.
        """
        q = self.quotient
        lines = ["cannot compute the Mordell-Weil group of an auxiliary curve, so the "
                 "class of %s in %s(Q)/2%s(Q) cannot be handled." % (R, q, q)]
        for key, W, mw in failures:
            if mw.get("upper") is not None:
                what = ("Simon's 2-descent only shows %s <= rank W(K) <= %s"
                        % (mw["lower"], mw["upper"]))
            else:
                what = mw["info"]
            lines += ["The class gives the curve (key %s)" % (key,), "    W: %s." % W,
                      "%s, but elliptic curve Chabauty needs generators of W(K)." % what]
        keys = ", ".join("%s: [...]" % (key,) for key, _, _ in failures)
        if any(mw.get("upper") is not None for _, _, mw in failures):
            lines.append("Either W(K) has points that the 2-descent did not find, or the upper "
                         "bound is too big (a nontrivial Tate-Shafarevich group can cause this).")
        lines += ["What you can do:",
                  " - give generators of W(K), if you know them, with generators={%s} "
                  "(see auxiliary_curves());" % keys,
                  ' - try quotient="%s";' % ("E2" if q == "E1" else "E1")]
        if self.ranks() == (1, 1):
            lines.append(' - use method="quadratic_chabauty": here rank E1(Q) = rank E2(Q) = 1.')
        key, W, mw = failures[0]
        bounds = (mw["lower"], mw["upper"]) if mw.get("upper") is not None else None
        return MordellWeilError("\n".join(lines), curve=W, field=W.base_ring(), bounds=bounds)

    def solve(self):
        r"""
        Compute the rational points of `X` with elliptic curve Chabauty.

        OUTPUT: a pair ``(points, unresolved)``. ``points`` is a list of rational
        points of `X`. ``unresolved`` lists the classes of `E(\QQ)/2E(\QQ)` that
        the method could not handle; each entry is a dictionary with the keys
        ``"quotient"``, ``"class"`` (a representative point) and ``"reasons"``
        (one explanation for each root `\beta` that was tried). If
        ``unresolved`` is empty, ``points`` is the whole set `X(\QQ)`.
        Otherwise ``points`` contains the rational points of the resolved
        classes and those found by :meth:`search_points`.

        If a class needs an auxiliary curve whose Mordell-Weil group cannot be
        computed, a :class:`MordellWeilError` is raised; its message explains
        the case and what can be done.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), up_to_auto=True)
            sage: C.solve()    # long time
            ([(-1/2 : -9/8 : 1), (0 : -1 : 1), (1 : -1 : 0)], [])

        Here Simon's 2-descent finds one point of infinite order on an auxiliary
        curve over a cubic field, but it only shows that the rank is `1` or
        `2`::

            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 - 2*x^4 + 3*x^2 + 1))
            sage: try:
            ....:     C.solve()
            ....: except MordellWeilError as err:
            ....:     print(err.bounds)
            ....:     print(str(err).splitlines()[0])
            (1, 2)
            cannot compute the Mordell-Weil group of an auxiliary curve, so the class of (0 : 1 : 0) in E1(Q)/2E1(Q) cannot be handled.

        The same with two processes: the Mordell--Weil groups of the two
        classes are computed at the same time. When the first class is known
        to give the error, the process of the other class is stopped, if it
        still runs (see :meth:`_mordell_weil_in_parallel`)::

            sage: C = EllipticChabautyBielliptic(HyperellipticCurve(x^6 - 2*x^4 + 3*x^2 + 1), ncpu=2)
            sage: try:
            ....:     C.solve()
            ....: except MordellWeilError as err:
            ....:     print(err.bounds)
            (1, 2)
        """
        return ChabautyBielliptic.solve(self)


# ======================================================================
# Quadratic Chabauty (Bianchi--Padurariu)
# ======================================================================

class QuadraticChabautyBielliptic(ChabautyBielliptic):
    r"""
    Quadratic Chabauty for bielliptic genus `2` curves whose Jacobian has
    rank `2`, following Bianchi and Padurariu [BP2024]_.

    It needs `\mathrm{rank}\, E_1(\QQ) = \mathrm{rank}\, E_2(\QQ) = 1`. Let `p`
    be a prime of good ordinary reduction for `E_1` and `E_2`. By [BP2024]_,
    Theorem 2.4, the locally analytic function

    .. MATH::

        \rho(z) = \lambda_p(\phi_1(z)) - \lambda_p(\phi_2(z)) - 2\log(x(z))
        - \alpha_1 \mathrm{Log}^2(\phi_1(z)) + \alpha_2 \mathrm{Log}^2(\phi_2(z))

    takes its values on `X(\QQ)` in an explicit finite set `\Omega`. The code
    computes `\rho` as a power series on each residue disc, and finds its
    `p`-adic zeros of `\rho - \omega`, `\omega \in \Omega`, with the precision
    analysis of [BP2024]_, Section 3.

    The heights are computed on minimal models of `E_1` and `E_2`. The set
    `\Omega` is shifted accordingly: for `\omega \in \Omega` of [BP2024]_, the
    code uses `\omega + \sum_q (v_q(\delta_2) - v_q(\delta_1))/6 \cdot \log q`,
    where `\delta_i` is the quotient of the discriminants of `E_i` and of its
    minimal model.

    INPUT:

    - ``H`` -- a hyperelliptic curve `y^2 = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0`
      over `\QQ`, with `a_i \in \ZZ`
    - ``p`` -- a prime `p \ge 5` of good ordinary reduction for `E_1` and `E_2`,
      a list of such primes, or ``None`` (default) for the three smallest such
      primes, as in [BP2024]_, Section 4.1. Quadratic Chabauty runs at the
      first prime, which is the attribute ``p``; :meth:`solve` uses the other
      primes only when the Mordell--Weil sieve leaves points (see
      :meth:`solve`)
    - ``prec`` -- integer (default: ``20``); the `p`-adic working precision, at
      least `4`. With a small precision, :meth:`solve` usually stops with an
      error, or leaves more points in the second list; a precision of about
      `10` or more is needed. The points of the first list are always rational
      points, because they are checked exactly.
    - ``Omega`` -- list or ``None`` (default); the set `\Omega` (for the
      minimal models). If ``None``, a finite set containing it is computed.
      If ``Omega`` is given, only one prime `p` is used.
    - ``potential_good_primes`` -- boolean (default: ``True``); if ``True`` and
      `X` has potential good reduction at `q`, use one value at `q`
      ([BP2024]_, Proposition 2.6). This value comes from a point of
      `X(\QQ_q)`; if no such point is found, the general set of
      [BP2024]_, Theorem 2.4 (c) is used.
    - ``omega_info`` -- boolean (default: ``False``); if ``True``, the output of
      :meth:`solve` is split according to the elements of `\Omega`
    - ``up_to_auto``, ``verbose`` -- see :class:`ChabautyBielliptic`
    - ``sieve`` -- boolean (default: ``True``); if ``True``, :meth:`solve` uses
      the Mordell--Weil sieve (see :meth:`mordell_weil_sieve`) to rule out the
      `p`-adic points that are not recognised as rational points, and then
      the other primes of ``p``. If ``False``, only the first prime is used
    - ``sieve_bound`` -- integer (default: ``2000``); the sieve uses the primes
      `v \le` ``sieve_bound`` of good reduction as auxiliary primes

    EXAMPLES:

    The curve with LMFDB label 322624.b.322624.1, from the table in [BP2024]_,
    Section 4.5. It has 8 rational points. [BP2024]_ prove this with
    quadratic Chabauty alone at `p = 3`. Sage's `p`-adic sigma function needs
    `p \ge 5`. At `p = 7`, quadratic Chabauty leaves 20 points of `X(\QQ_7)`
    that are not rational points, and the Mordell--Weil sieve rules them all
    out. So the 8 points are all the rational points::

        sage: R.<x> = QQ[]
        sage: H = HyperellipticCurve(x^6 - 2*x^4 - 7*x^2 + 4)
        sage: C = QuadraticChabautyBielliptic(H, prec=15)
        sage: C.p
        7
        sage: rational_points, other_points = C.solve()    # long time
        sage: rational_points                               # long time
        [(-9/4 : -439/64 : 1),
         (-9/4 : 439/64 : 1),
         (0 : -2 : 1),
         (0 : 2 : 1),
         (1 : -1 : 0),
         (1 : 1 : 0),
         (9/4 : -439/64 : 1),
         (9/4 : 439/64 : 1)]
        sage: other_points                                  # long time
        []
        sage: C = QuadraticChabautyBielliptic(H, prec=15, sieve=False)
        sage: len(C.solve()[1])                             # long time
        20

    [FW1999]_, Example 3.2, which is also solved by elliptic Chabauty (see
    :class:`EllipticChabautyBielliptic`), with the same 12 points::

        sage: H = HyperellipticCurve(x^6 - 2*x^4 - 2*x^2 + 1)
        sage: C = QuadraticChabautyBielliptic(H, prec=15)
        sage: rational_points, other_points = C.solve()
        sage: C.p, len(rational_points), len(other_points)
        (7, 12, 0)

    For `y^2 = 3x^6 + 4`, the curves `E_1: y^2 = x^3 + 36` and
    `E_2: y^2 = x^3 + 48` have `j`-invariant `0`. They are ordinary at `p`
    only if `p \equiv 1 \bmod 3`. For such `p`, Sage 10.10 compares points of
    `X(\GF{p})` wrongly (see :meth:`_residue_discs`). The points `(\pm 1, 0)`
    of `X(\GF{7})` have `y = 0`, where the old code lost residue discs::

        sage: H = HyperellipticCurve(3*x^6 + 4)
        sage: C = QuadraticChabautyBielliptic(H, p=7, prec=15)
        sage: C.solve()
        ([(-2 : -14 : 1), (-2 : 14 : 1), (0 : -2 : 1), (0 : 2 : 1), (2 : -14 : 1), (2 : 14 : 1)],
         [])

    A curve where `E_2` is not minimal at `3`. At `p = 11`, quadratic
    Chabauty leaves 644 points of `X(\QQ_{11})` up to the automorphisms. The
    sieve rules out all but three of them. These three are `11`-adically
    very close to rational points, so the sieve cannot rule them out (see
    :meth:`mordell_weil_sieve`)::

        sage: H = HyperellipticCurve(x^6 + 6*x^4 - 18*x^2 + 81)
        sage: C = QuadraticChabautyBielliptic(H, p=11, prec=15, up_to_auto=True)
        sage: rational_points, other_points = C.solve()    # long time
        sage: rational_points                               # long time
        [(-9/2 : -819/8 : 1), (-2 : -13 : 1), (0 : -9 : 1), (1 : -1 : 0)]
        sage: len(C.Omega), len(other_points)               # long time
        (126, 3)
        sage: [max((P[0] - a).valuation() for a in (2, 9/2, -9/2)) for P in other_points]   # long time
        [3, 3, 3]

    With the default ``p=None``, the primes are `11, 17, 23`. The sieve at
    `p = 17` leaves 9 points up to the automorphisms, but none of them has a
    common label with one of the three points left at `p = 11` (see
    :meth:`solve`). So these four orbits are all the rational points::

        sage: C = QuadraticChabautyBielliptic(H, prec=15, up_to_auto=True)
        sage: C.primes
        [11, 17, 23]
        sage: C.solve()                                     # long time
        ([(-9/2 : -819/8 : 1), (-2 : -13 : 1), (0 : -9 : 1), (1 : -1 : 0)], [])
        sage: C.primes_used                                 # long time
        [11, 17]

    A precision below `4` is refused. The set `\Omega` can be given by hand; if
    it is too small, a rational point is missing, and the code notices this::

        sage: QuadraticChabautyBielliptic(H, prec=3)
        Traceback (most recent call last):
        ...
        ValueError: prec must be at least 4 (use 10 or more in practice)
        sage: H = HyperellipticCurve(x^6 + x^2 + 1)
        sage: C = QuadraticChabautyBielliptic(H, p=5, prec=10, Omega=[0], sieve=False)
        sage: C.solve()
        Traceback (most recent call last):
        ...
        RuntimeError: the rational point (-1/2 : -9/8 : 1) was not found; the precision is probably too low, or the given Omega is too small
    """

    _name = "Quadratic Chabauty (Bianchi-Padurariu)"

    def __init__(self, H, p=None, prec=20, Omega=None, potential_good_primes=True,
                 omega_info=False, up_to_auto=False, verbose=False, sieve=True,
                 sieve_bound=2000, method=None):
        ChabautyBielliptic.__init__(self, H, method=method, up_to_auto=up_to_auto,
                                    verbose=verbose)
        self.prec = ZZ(prec)
        if self.prec < 4:
            raise ValueError("prec must be at least 4 (use 10 or more in practice)")
        self.potential_good_primes = bool(potential_good_primes)
        self.omega_info = bool(omega_info)
        self.sieve = bool(sieve)
        self.sieve_bound = ZZ(sieve_bound)
        self._Omega_input = None if Omega is None else list(Omega)
        if p is None:
            primes = self._choose_primes(1 if Omega is not None else self._number_of_primes)
        elif isinstance(p, (list, tuple)):
            primes = [ZZ(q) for q in p]
        else:
            primes = [ZZ(p)]
        if not primes or len(set(primes)) < len(primes):
            raise ValueError("the primes p must be distinct, and at least one is needed")
        if Omega is not None and len(primes) > 1:
            raise ValueError("Omega can be given only for one prime p")
        for q in primes:
            if not q.is_prime() or q < 5:
                raise ValueError("p must be a prime number >= 5")
            if not (self.E1.has_good_reduction(q) and self.E2.has_good_reduction(q)):
                raise ValueError("E1 and E2 must have good reduction at p = %s" % q)
            if not (self.E1.is_ordinary(q) and self.E2.is_ordinary(q)):
                raise ValueError("E1 and E2 must be ordinary at p = %s" % q)
        self.primes = primes
        self.primes_used = []
        self._siblings = {}
        p = primes[0]
        self.p = p
        self.Qp = Qp(p, self.prec)
        self.Fp = GF(p)
        self.Hp = H.change_ring(self.Fp)
        self.HQp = H.change_ring(self.Qp)

    # the number of primes p that solve() may use when p is not given; as in
    # [BP2024]_, Section 4.1
    _number_of_primes = 3

    def _choose_primes(self, n):
        r"""
        Return the ``n`` smallest primes `p \ge 5` of good ordinary reduction
        for `E_1` and `E_2`.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 - 2*x^4 - 7*x^2 + 4))
            sage: C.p, C.primes
            (7, [7, 11, 13])
            sage: C._choose_primes(5)
            [7, 11, 13, 17, 19]
        """
        primes = []
        for p in prime_range(5, 10**4):
            if all(E.has_good_reduction(p) and E.is_ordinary(p) for E in (self.E1, self.E2)):
                primes.append(p)
                if len(primes) == n:
                    break
        if not primes:
            raise ValueError("no suitable prime p < 10^4")
        return primes

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    def _adjusted_prec_log(self, n):
        r"""
        Return a `t`-adic precision for which the formal group logarithm of an
        elliptic curve is correct modulo `p^n` (see [BP2024]_, Section 3 and
        the proof of Proposition 3.11 of [BBCF+19]).
        """
        p = self.p
        if n <= p**p - p:
            M = n
            r = n
            while r % p != 0:
                r += 1
            if r - r.valuation(p) < n:
                M = r + 1
        else:
            M = n
            while M - RR(log(M) / log(p)).floor() < n:
                M += 1
        return M

    @staticmethod
    def _Dpol(pol, E):
        r"""
        Return the image of the polynomial ``pol`` in `x` (or in `x, y`) under
        the invariant derivation dual to `dx/(2y + a_1 x + a_3)` on ``E``, and
        ``pol`` itself as a polynomial in `x, y`.
        """
        R = PolynomialRing(pol.base_ring(), names=('x', 'y'))
        x, y = R.gens()
        pol = R(pol)
        f = x**3 + E.a2() * x**2 + E.a4() * x + E.a6()
        return (pol.derivative(x) * (2 * y + E.a1() * x + E.a3())
                + pol.derivative(y) * (f.derivative(x) - E.a1() * y), pol)

    def _phi1_Qp(self, Q):
        r"""
        Return `\phi_1(Q)` for a point ``Q`` of `X(\QQ_p)`.
        """
        if Q[2] == 0:
            return self.E1Qp(0)
        x, y = Q[0] / Q[2], Q[1] / Q[2]**3
        return self.E1Qp(self.a6 * x**2, self.a6 * y)

    def _phi2_Qp(self, Q):
        r"""
        Return `\phi_2(Q)` for a point ``Q`` of `X(\QQ_p)`.
        """
        if Q[2] == 0:
            return self.E2Qp(0, self.a0 * Q[1] / Q[0]**3)
        x, y = Q[0] / Q[2], Q[1] / Q[2]**3
        if x == 0:
            return self.E2Qp(0)
        return self.E2Qp(self.a0 / x**2, self.a0 * y / x**3)

    def _param_f1(self, x, y):
        return self.a6 * x**2, self.a6 * y

    def _param_f2(self, x, y):
        return self.a0 * x**(-2), self.a0 * y * x**(-3)

    def _lift_to_Qp(self, P):
        r"""
        Return a point of `X(\QQ_p)` that reduces to the affine point ``P`` of
        `X(\GF{p})`: with `x \in \{0, \dots, p-1\}` if `y(P) \neq 0`, and with
        `y = 0` otherwise.
        """
        p = self.p
        xP, yP = ZZ(P[0]), ZZ(P[1])
        if yP == 0:
            for r, _ in self.f.change_ring(self.Qp).roots():
                if r.valuation() >= 0 and (ZZ(r) - xP) % p == 0:
                    return self.HQp(r, 0)
        else:
            for Q in self.HQp.lift_x(self.Qp(xP), all=True):
                if (ZZ(Q[1]) - yP) % p == 0:
                    return Q
        raise RuntimeError("could not lift %s to a p-adic point" % (P,))

    def _local_coordinates_at_infinity(self, name='t'):
        r"""
        Return local coordinates `(x(t), y(t))` at a point at infinity of
        `X(\QQ_p)`, with `x(t) = 1/t`.
        """
        pol = self.HQp.hyperelliptic_polynomials()[0]
        K = LaurentSeriesRing(self.Qp, name, self.prec + 2)
        t = K.gen()
        x = t**(-1)
        y = (pol(x))**(QQ(1) / 2)
        return x + O(t**(self.prec + 2)), y + O(t**(self.prec + 2))

    # ------------------------------------------------------------------
    # The integral of x dx/2y on an elliptic curve
    # ------------------------------------------------------------------

    def _int_w1_b(self, E, P, m, fm=None, Dfm=None):
        r"""
        Return the integral of `x\, dx/(2y + a_1 x + a_3)` from a tangential base
        point at infinity to the point ``P`` of `E(\QQ_p)`, of infinite order,
        where `mP` reduces to infinity.

        This uses only the group law and the formal group, not Coleman
        integration.
        """
        p, prec = self.p, self.prec
        if fm is None:
            if m % 2 == 1:
                fm = E.division_polynomial(m)
            else:
                fm = E.division_polynomial(m, two_torsion_multiplicity=1)
        else:
            fm = PolynomialRing(fm.base_ring(), names=('x', 'y'))(fm)
        if Dfm is None:
            Dfm, fm = self._Dpol(fm, E)
        else:
            Dfm = PolynomialRing(fm.base_ring(), names=('x', 'y'))(Dfm)
        fmP = fm(P[0], P[1])
        DfmP = Dfm(P[0], P[1])
        mP = m * P
        tmP = -mP[0] / mP[1]
        if tmP.valuation() < 1:
            raise RuntimeError("mP does not reduce to infinity")
        Ef = E.formal_group()
        adj_prec = self._adjusted_prec_log(prec + m.valuation(p))
        xinf = Ef.x(prec=adj_prec)
        omegainf = Ef.differential(prec=adj_prec + 2)
        omega1 = xinf * omegainf
        t = omega1.parent().gens()[0]
        # E.a1()/2 is the constant of integration that makes the integral odd
        intmP = ((omega1.integral() + t**(-1)).power_series().truncate()(tmP)
                 - tmP**(-1) + E.a1() / 2)
        out = 1 / m * (intmP + 1 / m * DfmP / fmP) + O(p**prec)
        return Qp(p, out.precision_relative())(out)

    # ------------------------------------------------------------------
    # Local heights away from p
    # ------------------------------------------------------------------

    @staticmethod
    def has_potential_good_reduction(H, q):
        r"""
        Return ``True`` if the genus 2 curve ``H`` has potential good reduction
        at the prime ``q``.

        This uses the type of the stable reduction given by
        :func:`genus2reduction`: type (I) means potential good reduction.

        EXAMPLES:

        The curve `y^2 = x^6 + 5` has bad reduction at `2, 3` and `5`. Over
        `\QQ_5(5^{1/6})` the change of variables `x = 5^{1/6} x'`,
        `y = 5^{1/2} y'` gives `y'^2 = x'^6 + 1`, which has good reduction at
        `5`. At a prime of good reduction, such as `7`, the answer is
        ``True``::

            sage: R.<x> = QQ[]
            sage: H = HyperellipticCurve(x^6 + 5)
            sage: [QuadraticChabautyBielliptic.has_potential_good_reduction(H, q) for q in [2, 3, 5, 7]]
            [False, False, True, True]
        """
        f, h = H.hyperelliptic_polynomials()
        R = genus2reduction(h, f)
        try:
            return '(I)' in R.local_data[q]
        except KeyError:
            return True

    def _non_archimedean_local_height(self, P, v, weighted=False, is_minimal=None):
        r"""
        Return the local height of ``P`` at the place ``v``, with the `p`-adic
        logarithm instead of the real one; if ``v`` is ``None``, return the sum
        of the local heights at all places away from `p`.

        This is Sage's ``non_archimedean_local_height`` with the `p`-adic
        logarithm, as in [Bia2020]_. ``P`` is a point on an integral model of an
        elliptic curve over a number field.
        """
        if P.curve().integral_model() != P.curve():
            raise ValueError("P must be a point on an integral model")
        Kp = self.Qp
        if v is None:
            D = P.curve().discriminant()
            K = P.curve().base_ring()
            if K is QQ:
                factorD = D.factor()
                c = 1 if P[0] == 0 else P[0].denominator()
                # the last sum is for the bad primes dividing c where the
                # model is not minimal
                h = (Kp(c).log()
                     + sum(self._non_archimedean_local_height(P, q, weighted=True,
                                                              is_minimal=(e < 12))
                           for q, e in factorD if not q.divides(c))
                     + sum(self._non_archimedean_local_height(P, q, weighted=True)
                           - c.valuation(q) * Kp(q).log()
                           for q, e in factorD if e >= 12 and q.divides(c)))
            else:
                factorD = K.factor(D)
                c = K.ideal(1) if P[0] == 0 else K.ideal(P[0]).denominator()
                h = (Kp(c.norm()).log()
                     + sum(self._non_archimedean_local_height(P, w, weighted=True,
                                                              is_minimal=(e < 12))
                           for w, e in factorD if not w.divides(c))
                     + sum(self._non_archimedean_local_height(P, w, weighted=True)
                           - c.valuation(w) * Kp(w.norm()).log()
                           for w, e in factorD if e >= 12 and w.divides(c)))
                if not weighted:
                    h /= K.degree()
            return h

        if is_minimal:
            E = P.curve()
            offset = ZZ.zero()
            Pmin = P
        else:
            E = P.curve().local_minimal_model(v)
            Pmin = P.curve().isomorphism_to(E)(P)
            offset = (P.curve().discriminant() / E.discriminant()).valuation(v)
        a1, a2, a3, a4, a6 = E.a_invariants()
        b2, b4, b6, b8 = E.b_invariants()
        c4 = E.c4()
        x, y = Pmin.xy()
        D = E.discriminant()
        N = D.valuation(v)
        A = (3 * x**2 + 2 * a2 * x + a4 - a1 * y).valuation(v)
        B = (2 * y + a1 * x + a3).valuation(v)
        C = (3 * x**4 + b2 * x**3 + 3 * b4 * x**2 + 3 * b6 * x + b8).valuation(v)
        if A <= 0 or B <= 0:  # good reduction
            r = max(0, -x.valuation(v))
        elif c4.valuation(v) == 0:  # multiplicative reduction
            n = min(B, N / 2)
            r = -n * (N - n) / N
        elif C >= 3 * B:  # additive reduction of type IV or IV*
            r = -2 * B / 3
        else:  # additive reduction of type III, III* or I*_m
            r = -C / 4
        r -= offset / 6
        if not r:
            return Kp(0)
        if E.base_ring() is QQ:
            Nv = Integer(v)
        else:
            Nv = v.norm()
            if not weighted:
                r = r / (v.ramification_index() * v.residue_class_degree())
        return r * Kp(Nv).log()

    def _local_height_minimal(self, i, pt, q):
        r"""
        Return the rational number `r` such that `r \log q` is the local height
        at `q` of the point ``pt`` `= (X, Y)` of `E_i`, computed on the minimal
        model of `E_i`. The coordinates are rational numbers or elements of
        `\QQ_q`.
        """
        Em = self.E1m if i == 1 else self.E2m
        u, r, s, t = (self._iso1 if i == 1 else self._iso2).tuple()
        X, Y = pt
        x = (X - r) / u**2
        y = (Y - s * (X - r) - t) / u**3
        a1, a2, a3, a4, a6 = Em.a_invariants()
        b2, b4, b6, b8 = Em.b_invariants()
        N = Em.discriminant().valuation(q)
        A = _valuation(3 * x**2 + 2 * a2 * x + a4 - a1 * y, q)
        B = _valuation(2 * y + a1 * x + a3, q)
        C = _valuation(3 * x**4 + b2 * x**3 + 3 * b4 * x**2 + 3 * b6 * x + b8, q)
        if A <= 0 or B <= 0:
            rr = max(0, -_valuation(x, q))
        elif Em.c4().valuation(q) == 0:
            n = min(B, QQ(N) / 2)
            rr = -n * (N - n) / N
        elif C >= 3 * B:
            rr = -2 * QQ(B) / 3
        else:
            rr = -QQ(C) / 4
        return QQ(rr)

    @staticmethod
    def _local_heights_at_bad_primes(E, Enonmin):
        r"""
        Return the primes `q` at which the local heights on `q`-integral points
        of ``Enonmin`` can be nonzero, and the sets `W_q` of their values
        ([Bia2020]_, Lemma 6.4), computed on the minimal model ``E``.

        Every value is a rational multiple `r \log q` of `\log q`; the sets
        contain the rational numbers `r`, which do not depend on `p`.

        OUTPUT: a pair ``(L, W)``; ``W[i]`` is the set of the numbers `r` such
        that `r \log q`, `q =` ``L[i]``, is the local height at `q`, on the
        minimal model, of a point of ``Enonmin`` with `q`-integral coordinates.

        EXAMPLES:

        For `y^2 = x^6 + 6x^4 - 18x^2 + 81`, the model `E_2` is not minimal at
        `3`; this gives the value `2 \log 3` at `q = 3`::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + 6*x^4 - 18*x^2 + 81))
            sage: E1m, E2m = C.E1.minimal_model(), C.E2.minimal_model()
            sage: C._local_heights_at_bad_primes(E1m, C.E1)
            ([2, 3, 13], [[0, -1/2], [0, -1], [0, -1/2]])
            sage: C._local_heights_at_bad_primes(E2m, C.E2)
            ([2, 3, 13], [[0, -1/2], [0, -2/3, 2], [0, -1/2]])
        """
        bad_primes = E.base_ring()(E.discriminant()).support()
        delta = Enonmin.discriminant() / E.discriminant()
        W = []
        bad_primes_new = []
        for q in bad_primes:
            if E.tamagawa_number(q) == 1:
                continue
            bad_primes_new.append(q)
            logq = QQ(1)
            ks = E.kodaira_symbol(q)
            if E.has_additive_reduction(q):
                if ks == KodairaSymbol(3):  # III
                    W.append([-QQ(1) / 2 * logq])
                elif ks == KodairaSymbol(4):  # IV
                    W.append([-QQ(2) / 3 * logq])
                elif ks == KodairaSymbol(-1):  # I0*
                    W.append([-logq])
                elif ks == KodairaSymbol(-4):  # IV*
                    W.append([-QQ(4) / 3 * logq])
                elif ks == KodairaSymbol(-3):  # III*
                    W.append([-QQ(3) / 2 * logq])
                else:  # Im*
                    if E.tamagawa_number(q) == 2:
                        W.append([-logq])
                    else:
                        n = Integer(-5)
                        while ks != KodairaSymbol(n):
                            n = n - 1
                        m = -n - 4
                        W.append([-logq, -QQ(m + 4) / 4 * logq])
            else:  # multiplicative
                n = Integer(5)
                while ks != KodairaSymbol(n):
                    n = n + 1
                m = n - 4
                if E.tamagawa_number(q) == 2:
                    W.append([-QQ(m) / 4 * logq])
                else:
                    W.append([-QQ(j * (m - j)) / m * logq for j in range(1, m // 2 + 1)])

        for j in range(len(W)):
            q = bad_primes_new[j]
            if q == 2 and E.has_split_multiplicative_reduction(q):
                continue
            W[j] = [QQ(0)] + W[j]
            if delta.valuation(q) > 0:
                W[j] = _unique(W[j] + [QQ(2 * k)
                                       for k in range(1, ZZ(delta.valuation(q) / 12) + 1)])

        for q in [fq for fq, _ in delta.factor()]:
            if q not in bad_primes_new:
                if (q == 2 and E.Np(2) == 1) or (q == 3 and E.Np(3) == 1):
                    W.append([QQ(2 * k) for k in range(1, ZZ(delta.valuation(q) / 12) + 1)])
                else:
                    W.append([QQ(2 * k) for k in range(0, ZZ(delta.valuation(q) / 12) + 1)])
                bad_primes_new.append(q)
        return bad_primes_new, W

    # ------------------------------------------------------------------
    # The set Omega
    # ------------------------------------------------------------------

    def _local_point(self, q, search_limit=None):
        r"""
        Return a point of `X(\QQ_q)`: a pair ``(x, y)`` with `x \in \QQ`, or
        ``("infinity", Y)`` for the point `(1 : Y : 0)`. Return ``None`` if the
        search finds no point.

        A rational point of `X` is used first, since it lies in `X(\QQ_q)`
        for every `q`.
        """
        for P in self.search_points():
            if P[2] == 0:
                return ("infinity", P[1] / P[0]**3)
            if P[1] != 0:
                return (P[0], P[1])
        Kq = Qp(q, 40)
        if Kq(self.a6).is_square():
            return ("infinity", Kq(self.a6).sqrt())
        if search_limit is None:
            search_limit = max(q**2, 50)
        xs = []
        for a in range(search_limit + 1):
            xs += [QQ(a), QQ(-a)]
        for k in range(1, 5):
            for a in range(1, q):
                xs += [QQ(a) / q**k, QQ(-a) / q**k]
        for x in xs:
            fx = self.f(x)
            if fx != 0 and Kq(fx).is_square():
                return (x, Kq(fx).sqrt())
        return None

    def _w_q(self, zq, q):
        r"""
        Return the rational number `r` such that `w_q(z_q) = r \log q`, where
        `w_q(z_q)` is the value of [BP2024]_, Proposition 2.6, for the point
        ``zq`` of `X(\QQ_q)`, shifted to the minimal models.
        """
        d1 = QQ(self.delta1.valuation(q)) / 6
        d2 = QQ(self.delta2.valuation(q)) / 6
        v0, v6 = self.a0.valuation(q), self.a6.valuation(q)
        if zq[0] == "infinity":
            l2 = self._local_height_minimal(2, (0, self.a0 * zq[1]), q)
            return l2 + v6 - d1
        x, y = zq
        if x == 0:
            l1 = self._local_height_minimal(1, (0, self.a6 * y), q)
            return -l1 + d2 - v0
        l1 = self._local_height_minimal(1, (self.a6 * x**2, self.a6 * y), q)
        l2 = self._local_height_minimal(2, (self.a0 / x**2, self.a0 * y / x**3), q)
        return -l1 + l2 - 2 * QQ(x).valuation(q)

    def _compute_omega(self):
        r"""
        Compute a finite set containing `\Omega` ([BP2024]_, Theorem 2.4 (c) and
        Proposition 2.6), for the minimal models of `E_1` and `E_2`.

        For each prime `q \ne p` that matters, the set `\Omega_q` is the union of

        - `-W_q^{E_1} + W_q^{E_2} - \{n \log q\}`, `n` even, `-v_q(a_6) \le n \le
          v_q(a_0)`,
        - `-W_q^{E_1} + (v_q(\delta_2)/6 - v_q(a_0)) \log q`,
        - `W_q^{E_2} + (v_q(a_6) - v_q(\delta_1)/6) \log q`,

        where `W_q^{E_i}` are the local heights on the minimal model of the points
        with `q`-integral coordinates on `E_i`. The terms with `\delta_i` come
        from the change to minimal models.

        Every element of `\Omega_q` is `r_q \log q` with `r_q \in \QQ`, so every
        `\omega \in \Omega` is `\sum_q r_q \log q`. The tuple of the pairs
        `(q, r_q)` is the *label* of `\omega`; it does not depend on `p`. If
        `z \in X(\QQ)`, then `\rho(z) = \sum_q r_q \log q` for the same numbers
        `r_q` at every prime `p` ([BP2024]_, Section 4.2). So
        :meth:`solve` combines two primes only for points with a common label.
        The labels of ``self.Omega[i]`` are in ``self.Omega_labels[i]`` (a set,
        since two labels may give the same element of `\QQ_p`).

        EXAMPLES:

        For `y^2 = x^6 + x^2 + 1` only `q = 2` matters, with
        `r_2 \in \{0, -1/2\}`::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10)
            sage: C._setup_models_and_heights()
            sage: C._compute_omega()
            sage: C.Omega_labels
            [frozenset({((2, 0),)}), frozenset({((2, -1/2),)})]
            sage: C.Omega == [0, -C.Qp(2).log() / 2]
            True
        """
        Kp = self.Qp
        p, prec = self.p, self.prec
        bad1, W1 = self._local_heights_at_bad_primes(self.E1m, self.E1)
        bad2, W2 = self._local_heights_at_bad_primes(self.E2m, self.E2)
        bad3 = _unique(self.a0.prime_factors() + self.a6.prime_factors())
        primes = _unique(bad1 + bad2 + bad3)
        coefficients = []
        self.Omega_q = {}
        for q in primes:
            values = None
            if self.potential_good_primes and self.has_potential_good_reduction(self.H, q):
                zq = self._local_point(q)
                if zq is not None:
                    values = [self._w_q(zq, q)]
                    self._print("q = %s: potential good reduction, one value" % q)
            if values is None:
                WE1q = self._W_set(1, q, bad1, W1)
                WE2q = self._W_set(2, q, bad2, W2)
                d1 = QQ(self.delta1.valuation(q)) / 6
                d2 = QQ(self.delta2.valuation(q)) / 6
                v0, v6 = self.a0.valuation(q), self.a6.valuation(q)
                evens = [2 * j for j in range(ceil(QQ(-v6) / 2), floor(QQ(v0) / 2) + 1)]
                values = ([-w1 + d2 - v0 for w1 in WE1q]
                          + [-w1 + w2 - n for w1, w2, n in itertools.product(WE1q, WE2q, evens)]
                          + [w2 + v6 - d1 for w2 in WE2q])
                self._print("q = %s: %s values" % (q, len(_unique(values))))
            values = _unique([QQ(r) for r in values])
            coefficients.append(values)
            self.Omega_q[q] = _unique([r * Kp(q).log() + O(p**prec) for r in values])
        logs = [Kp(q).log() for q in primes]
        Omega, labels = [], []
        for rs in itertools.product(*coefficients):
            w = Kp(sum(r * lq for r, lq in zip(rs, logs))) + O(p**prec)
            label = tuple(sorted(zip(primes, rs)))
            for j, w0 in enumerate(Omega):
                if w == w0:
                    labels[j].add(label)
                    break
            else:
                Omega.append(w)
                labels.append({label})
        self.Omega = Omega
        self.Omega_labels = [frozenset(s) for s in labels]
        self._print("number of elements in Omega:", len(self.Omega))

    def _W_set(self, i, q, bad, W):
        r"""
        Return the set `W_q^{E_i}` of local heights (on the minimal model) of the
        points of `E_i` with `q`-integral coordinates, as the rational numbers
        `r` of the heights `r \log q` (see :meth:`_local_heights_at_bad_primes`).
        """
        if q in bad:
            return W[bad.index(q)]
        E = self.E1 if i == 1 else self.E2
        if (q == 2 and E.Np(2) == 1) or (q == 3 and E.Np(3) == 1):
            return []
        if (q == 2 and E.has_split_multiplicative_reduction(2)
                and E.kodaira_symbol(2) == KodairaSymbol(5)):
            return []
        return [0]

    # ------------------------------------------------------------------
    # Heights and the constants alpha_1, alpha_2
    # ------------------------------------------------------------------

    def _setup_models_and_heights(self):
        r"""
        Compute the minimal models of `E_1`, `E_2`, the isomorphisms to them,
        points of infinite order and their `p`-adic heights.
        """
        p, prec = self.p, self.prec
        _forget_monsky_washnitzer_rings()
        self.E1m = self.E1.minimal_model()
        self.E2m = self.E2.minimal_model()
        self._iso1 = self.E1.isomorphism_to(self.E1m)
        self._iso2 = self.E2.isomorphism_to(self.E2m)
        self.delta1 = self.E1.discriminant() / self.E1m.discriminant()
        self.delta2 = self.E2.discriminant() / self.E2m.discriminant()
        self.P1 = self._mordell_weil_over_Q(1)["gens"][0]
        self.P2 = self._mordell_weil_over_Q(2)["gens"][0]
        # heights on the minimal models (Sage's heights on non-minimal models
        # are not reliable)
        self.hP1 = _retry_with_more_precision(
            lambda n: self.E1m.padic_height(p, n)(self._iso1(self.P1)), prec)
        self.hP2 = _retry_with_more_precision(
            lambda n: self.E2m.padic_height(p, n)(self._iso2(self.P2)), prec)
        self.E1Fp = self.E1.change_ring(self.Fp)
        self.E2Fp = self.E2.change_ring(self.Fp)
        self.m1 = self.E1Fp.abelian_group().exponent()
        self.m2 = self.E2Fp.abelian_group().exponent()
        self.E1Qp = self.E1.change_ring(self.Qp)
        self.E2Qp = self.E2.change_ring(self.Qp)

    def _setup_alphas(self):
        r"""
        Compute the `p`-adic sigma functions, the constants `c_1`, `c_2`, the
        formal logarithms and `\alpha_i = h_p(P_i)/\mathrm{Log}^2(P_i)`.
        """
        p, prec = self.p, self.prec
        _forget_monsky_washnitzer_rings()
        sigmas, cs = [], []
        for E in (self.E1, self.E2):
            e2 = _retry_with_more_precision(
                lambda n: E.padic_E2(p, n, check_hypotheses=False), prec)
            try:
                sigma = _retry_with_more_precision(
                    lambda n: E.padic_sigma(p, n, E2=e2).truncate(), prec)
            except ValueError:
                e2 = _retry_with_more_precision(
                    lambda n: E.padic_E2(p, n, check_hypotheses=False), prec + 5)
                sigma = _retry_with_more_precision(
                    lambda n: E.padic_sigma(p, n, E2=e2).truncate(), prec)
            sigmas.append(sigma)
            cs.append((E.a1()**2 + 4 * E.a2() - e2) / 12)
        self.sigma1, self.sigma2 = sigmas
        self.c1, self.c2 = cs
        log_prec = self._adjusted_prec_log(prec + max(self.m1.valuation(p), self.m2.valuation(p)))
        self.Log1 = self.E1.formal_group().log(prec=log_prec).truncate()
        self.Log2 = self.E2.formal_group().log(prec=log_prec).truncate()
        logs = []
        for E, Efp, Log, P in ((self.E1, self.E1Fp, self.Log1, self.P1),
                               (self.E2, self.E2Fp, self.Log2, self.P2)):
            ordP = Efp(P).order()
            mP = ordP * P
            z = self.Qp(-(mP[0] / mP[1]))
            LogP = 1 / ordP * Log(z) + O(p**prec)
            logs.append(LogP)
        # Log(P_1), Log(P_2) modulo p^prec, for the Mordell-Weil sieve
        self.LogP1, self.LogP2 = logs
        logs = [Qp(p, prec - L.valuation())(L) for L in logs]
        self.alpha1 = self.hP1 / logs[0]**2
        self.alpha2 = self.hP2 / logs[1]**2

    # ------------------------------------------------------------------
    # Residue discs and the function rho
    # ------------------------------------------------------------------

    def _residue_discs(self):
        r"""
        Compute the residue discs of `X(\QQ_p)` up to the automorphisms
        `(x, y) \mapsto (\pm x, \pm y)`, and the division polynomials used for
        the heights.

        EXAMPLES:

        For `y^2 = x^6 - 2x^4 - 2x^2 + 1` and `p = 7` there are four discs up
        to the automorphisms. The points `(2, 2)` and `(3, 2)` modulo `7` are
        in different discs, although Sage 10.10 says that the point `(2, 2)`
        is equal to `(4, 2) = (-3, 2)`, because `2^3 = 1` in `\GF{7}`::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 - 2*x^4 - 2*x^2 + 1), p=7)
            sage: C._setup_models_and_heights()
            sage: C._residue_discs()
            sage: C.discs
            [(1 : 1 : 0), (0 : 1 : 1), (2 : 2 : 1), (3 : 2 : 1)]
        """
        # The points are compared with _PointSet, not with ==: in Sage 10.10,
        # == of points of a hyperelliptic curve over F_p says that (x : y : 1)
        # and (zeta*x : y : 1) are equal when zeta^3 = 1, so for p = 1 mod 3 it
        # would drop residue discs.
        discs = []
        seen = _PointSet()
        for P in self.Hp.points():
            if P in seen:
                continue
            discs.append(P)
            for Q in self._orbit(P):
                seen.add(Q)
        self.discs = discs
        for i, E, m in ((1, self.E1, self.m1), (2, self.E2, self.m2)):
            if m % 2 != 0:
                fm = E.division_polynomial(m)
            else:
                fm = E.division_polynomial(m, two_torsion_multiplicity=1)
            Dfm, fm = self._Dpol(fm, E)
            setattr(self, "fm%s" % i, fm)
            setattr(self, "Dfm%s" % i, Dfm)

    def _constants_at(self, i, fi):
        r"""
        Return `\mathrm{Log}(f_i)`, the integral of `x\,dx/2y` to `f_i`, and
        `\lambda_p(f_i)` for the point ``fi`` `= \phi_i(Q)` of `E_i(\QQ_p)`.
        """
        p = self.p
        E = self.E1 if i == 1 else self.E2
        EQp = self.E1Qp if i == 1 else self.E2Qp
        m = self.m1 if i == 1 else self.m2
        fm, Dfm = (self.fm1, self.Dfm1) if i == 1 else (self.fm2, self.Dfm2)
        Log = self.Log1 if i == 1 else self.Log2
        sigma = self.sigma1 if i == 1 else self.sigma2
        if fi[2] == 0:
            return 0, 0, 0
        if (m * fi).is_zero():
            # fi is a torsion point
            Hname = "_H%sQp" % i
            if not hasattr(self, Hname):
                setattr(self, Hname, HyperellipticCurve(EQp.hyperelliptic_polynomials()[0]))
            HE = getattr(self, Hname)
            int_w1 = (HE.coleman_integrals_on_basis(HE(fi[0], -fi[1]), HE(fi[0], fi[1]))[1]
                      * (QQ(1) / 2))
            if fi[1] != 0:
                falg_x = QQ(fi[0])
                try:
                    falg = E.lift_x(falg_x)
                except ValueError:
                    polE = E.defining_polynomial()
                    x1, y1, z1 = polE.parent().gens()
                    polval = polE(falg_x, y1, 1)
                    xv = PolynomialRing(QQ, "x").gen()
                    Lf = NumberField(polval[0, 0, 0] + xv**2 * polval[0, 2, 0],
                                     names=('falg_y',))
                    falg = E.change_ring(Lf).lift_x(falg_x)
                h = -self._non_archimedean_local_height(falg, None)
            else:
                # [BBM16, Lemma 4.1]
                h = QQ(1) / 2 * log(self.Qp(3 * fi[0]**2 + 2 * E.a2() * fi[0] + E.a4()))
            return 0, int_w1, h
        mf = m * fi
        Logf = 1 / m * Log(-self.Qp(mf[0] / mf[1]))
        int_w1 = self._int_w1_b(E, fi, m, fm=fm, Dfm=Dfm)
        h = -2 / m**2 * log(sigma(-mf[0] / mf[1]) / fm(fi[0], fi[1]))
        return Logf, int_w1, h

    def _rho_for_disc(self, P):
        r"""
        Return the quadratic Chabauty function `\rho` on the residue disc of the
        point ``P`` of `X(\GF{p})`, as a power series in `t`, where `p t` is a
        local coordinate.

        OUTPUT: a tuple ``(rho, Q, xx, yy, t)``, where ``Q`` is a point of
        `X(\QQ_p)` in the disc, ``(xx, yy)`` are local coordinates at ``Q``
        and ``t`` is the variable of ``rho``.
        """
        p = self.p
        _forget_monsky_washnitzer_rings()
        if P[2] != 0:
            Q = self._lift_to_Qp(P)
            xx, yy = self.HQp.local_coord(Q, prec=self.prec)
        else:
            Q = self.HQp.points_at_infinity()[0]
            xx, yy = self._local_coordinates_at_infinity()
        f1 = self._phi1_Qp(Q)
        f2 = self._phi2_Qp(Q)
        Logf1, int_w1_b_f1, hf1 = self._constants_at(1, f1)
        Logf2, int_w1_b_f2, hf2 = self._constants_at(2, f2)
        int_w1bar_b_f1 = int_w1_b_f1 + self.c1 * Logf1
        int_w1bar_b_f2 = int_w1_b_f2 + self.c2 * Logf2

        # expansions on E1
        x_in_disk_of_f1, y_in_disk_of_f1 = self._param_f1(xx, yy)
        t = x_in_disk_of_f1.parent().gens()[0]
        x_f1_new = x_in_disk_of_f1(p * t)
        y_f1_new = y_in_disk_of_f1(p * t)
        w0_1 = x_f1_new.derivative() / (2 * y_f1_new)
        w1_1 = x_f1_new * w0_1
        w0_1_int = w0_1.integral()
        log_near_f1 = Logf1 + w0_1_int
        w1_1_int = w1_1.integral()
        if f1[2] == 0:
            # the last term accounts for the non-normalised parameter; adding
            # t^(-1) before integrating removes the term -2*log(t) of h_nearf1
            double1 = (w0_1 * w1_1_int + t**(-1)).integral() + log(self.Qp(self.a6)) / 2
        else:
            double1 = (w0_1 * w1_1_int).integral()
        twice_double_int_near_f1 = self.c1 * w0_1_int**2 + 2 * double1
        h_nearf1 = hf1 + twice_double_int_near_f1 + 2 * int_w1bar_b_f1 * w0_1_int

        # expansions on E2
        x_in_disk_of_f2, y_in_disk_of_f2 = self._param_f2(xx, yy)
        if P[2] == 0 and f2[1] != y_in_disk_of_f2(Integer(0)):
            y_in_disk_of_f2 = -y_in_disk_of_f2
            if y_in_disk_of_f2(Integer(0)) - f2[1] != 0:
                raise RuntimeError("the disc at infinity does not map to f2")
        x_f2_new = x_in_disk_of_f2(p * t)
        y_f2_new = y_in_disk_of_f2(p * t)
        w0_2 = x_f2_new.derivative() / (2 * y_f2_new)
        w1_2 = x_f2_new * w0_2
        w0_2_int = w0_2.integral()
        log_near_f2 = Logf2 + w0_2_int
        w1_2_int = w1_2.integral()
        if f2[2] == 0:
            double2 = (w0_2 * w1_2_int + t**(-1)).integral() + log(self.Qp(self.a0)) / 2
        else:
            double2 = (w0_2 * w1_2_int).integral()
        twice_double_int_near_f2 = self.c2 * w0_2_int**2 + 2 * double2
        h_nearf2 = hf2 + twice_double_int_near_f2 + 2 * int_w1bar_b_f2 * w0_2_int

        # change to the minimal models
        h_nearf1 = h_nearf1 - log(self.Qp(self.delta1)) / 6
        h_nearf2 = h_nearf2 - log(self.Qp(self.delta2)) / 6

        if f1[2] != 0 and f2[2] != 0:
            rho = (h_nearf1 - h_nearf2 - 2 * log(xx(p * t) / xx[0]) - 2 * log(xx[0])
                   - self.alpha1 * log_near_f1**2 + self.alpha2 * log_near_f2**2)
        else:
            rho = (h_nearf1 - h_nearf2
                   - self.alpha1 * log_near_f1**2 + self.alpha2 * log_near_f2**2)
        try:
            rho = rho.power_series()
        except AttributeError:
            pass
        return rho, Q, xx, yy, t

    # ------------------------------------------------------------------
    # Zeros of rho - omega
    # ------------------------------------------------------------------

    def _find_points(self):
        r"""
        Find, on every residue disc and for every `\omega \in \Omega`, the zeros
        of `\rho - \omega` ([BP2024]_, Proposition 3.12 and Lemma 3.13).

        Sets ``self.points``: for each `\omega`, a list of points of `X(\QQ_p)`.
        """
        p = self.p
        points = [[] for _ in self.Omega]
        self.rho_list = []
        Rt = PolynomialRing(self.Qp, 't')
        tt = Rt.gen()
        epsilon = min([self.alpha1.valuation(), -2 * self.m1.valuation(p),
                       self.alpha2.valuation(), -2 * self.m2.valuation(p)])

        def bound_N(M):
            return (M - RR(log(M) / log(p)).floor() - RR(log(M - 1) / log(p)).floor()
                    + epsilon)

        for P in self.discs:
            rho, Q, xx, yy, t = self._rho_for_disc(P)
            self.rho_list.append(rho)
            for l, omega in enumerate(self.Omega):
                # M and N are computed again for each omega, so that a loss of
                # precision found for one omega is not used for the next one
                M = rho.prec()
                N = bound_N(M)
                rhoomega = rho - omega
                k = min(rhoomega[j].valuation(p) for j in range(M))
                rhoomega = (p**(-k) * rhoomega).truncate()
                if rhoomega.degree() < M - 1:
                    # the last coefficients are zero, maybe only modulo some
                    # power of p (Sage does not count such coefficients in the
                    # degree); rho - omega is not known beyond that power
                    dropped = rhoomega.list()[rhoomega.degree() + 1:M]
                    M = rhoomega.degree() + 1
                    N = min([bound_N(M)] + [c.precision_absolute() + k for c in dropped])
                poly = Rt(0)
                for j in range(M):
                    if rhoomega[j].valuation() >= N - k:
                        continue
                    poly += (rhoomega[j] + O(p**(N - k))) * tt**j
                if poly.degree() > 0:
                    NNk = min(poly[j].precision_absolute() for j in range(poly.degree()))
                    if NNk < N - k:
                        N = NNk + k
                val = poly.valuation()
                if val > 0:
                    if val > 1:
                        if val != 2:
                            raise RuntimeError("a root of multiplicity > 2")
                        if not (Q[0] == 0 or Q[1] == 0 or Q[2] == 0):
                            raise RuntimeError("a double root at a point that is not "
                                               "fixed by an automorphism")
                        points[l].append(Q)
                    else:
                        val_rho = N - k
                        val_der = poly.derivative()(O(p**(N - k))).valuation()
                        if not val_der < ceil(QQ(val_rho) / 2):
                            raise RuntimeError("Hensel's lemma does not apply; "
                                               "increase the precision")
                        t0 = O(p**(val_rho - val_der + 1))
                        points[l].append(self.HQp(xx(t0), yy(t0)))
                g = poly.shift(-val)
                if g.degree() <= 0 or N - k <= 0:
                    continue
                for r in pari(g).polrootspadic(p, N - k):
                    r = self.Qp(r.sage())
                    if r.valuation() < 0:
                        continue
                    val_rho = min(poly(r).valuation(), N - k)
                    val_der = poly.derivative()(r).valuation()
                    if not val_der < ceil(QQ(val_rho) / 2):
                        raise RuntimeError("Hensel's lemma does not apply; "
                                           "increase the precision")
                    t0 = p * r + O(p**(val_rho - val_der + 1))
                    points[l].append(self.HQp(xx(t0), yy(t0)))
        self.points = points

    # ------------------------------------------------------------------
    # Recognising rational points
    # ------------------------------------------------------------------

    def _recognise(self, P):
        r"""
        Return the rational point of `X` equal to the point ``P`` of `X(\QQ_p)`
        (up to the precision of ``P``), or ``None``.
        """
        if P[2] == 0:
            if not self.a6.is_square():
                return None
            Y = P[1] / P[0]**3
            for s in (self.a6.sqrt(), -self.a6.sqrt()):
                if Y == s:
                    return self.H(1, s, 0)
            return None
        x, y = P[0] / P[2], P[1] / P[2]**3
        candidates = []
        try:
            candidates.append(QQ(x))
        except (ArithmeticError, TypeError, ValueError):
            pass
        try:
            pol = PolynomialRing(QQ, 'x')(algdep(x, 1))
            candidates += [r for r, _ in pol.roots()]
        except (ArithmeticError, TypeError, ValueError):
            pass
        for xr in _unique(candidates):
            if x != xr:
                continue
            for R in self.H.lift_x(xr, all=True):
                if R[1] == y:
                    return R
        return None

    # ------------------------------------------------------------------
    # The Mordell-Weil sieve
    # ------------------------------------------------------------------

    # the sieve lifts the modulus by the prime powers up to this bound ...
    _sieve_max_prime_power = 64
    # ... while the number of candidates stays below this bound
    _sieve_max_candidates = 10**5

    def _abelian_log(self, i, R):
        r"""
        Return `\mathrm{Log}_i(R) = \mathrm{Log}(mR)/m` modulo `p^{\mathrm{prec}}`
        for the point ``R`` of `E_i(\QQ_p)`, where `m` is the exponent of
        `E_i(\GF{p})` and `\mathrm{Log}` is the formal logarithm of `E_i`.

        `\mathrm{Log}_i` is a homomorphism `E_i(\QQ_p) \to \QQ_p` whose kernel
        is the torsion subgroup. Return ``None`` if the precision of ``R`` is
        too small.

        The point ``R`` should have all its digits (see :meth:`_lift_to_curve`):
        the addition of Sage may return the point at infinity for a nonzero
        point of the kernel of reduction, when the digits are few.
        """
        p, prec = self.p, self.prec
        if R[2] == 0:
            return self.Qp(0, prec)
        m = self.m1 if i == 1 else self.m2
        Log = self.Log1 if i == 1 else self.Log2
        try:
            mR = m * R
            if mR[2] == 0:
                return self.Qp(0, prec)
            w = -mR[0] / mR[1]
            if w.valuation() < 1:
                return None
            # Log is correct modulo p^(prec + v_p(m)) on p Z_p
            return (Log(w) + O(p**(prec + m.valuation(p)))) / m
        except (ArithmeticError, TypeError, ValueError):
            return None

    def _padic_point_precision(self, z):
        r"""
        Return an integer `a` such that the point ``z`` of `X(\QQ_p)` is known
        modulo `p^a` in a local coordinate of its residue disc.
        """
        if z[2] == 0:
            return self.prec
        x, y = z[0] / z[2], z[1] / z[2]**3
        if x.valuation() < 0:
            x, y = 1 / x, y / x**3
        return min(self.prec, x.precision_absolute(), y.precision_absolute())

    def _lift_to_curve(self, z):
        r"""
        Return a point of `X(\QQ_p)` on the curve, known to the full precision
        ``self.prec``, that is equal to the point ``z`` modulo `p^a`, where `a`
        is the precision of ``z`` (see :meth:`_padic_point_precision`); return
        ``None`` if ``z`` is not known modulo `p`.

        The point ``z`` is the result of a `p`-adic computation, so it is on
        the curve only modulo `p^a`. When Sage adds two points of an elliptic
        curve over `\QQ_p`, it decides from their digits whether the points are
        equal or opposite. For example, if `m_i = 5` then `5R = 4R + R` for
        `R = \phi_i(z)`, and `4R` is very close to `-R`: the sum is a point of
        the kernel of reduction that is not zero, but with few digits Sage
        returns the point at infinity. Then the logarithm of `\phi_i(z)` is
        wrong already in the first digits. This happens when `p` divides `m_i`,
        and `R` is close to a torsion point. The lifted point has all the
        digits and agrees with ``z`` modulo `p^a`. This is enough for the
        logarithm, since it is a homomorphism that is zero on the points
        congruent to the point at infinity modulo `p^a`.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10)
            sage: x0, y0 = C.Qp(1/2), C.Qp(9/8)
            sage: z = C.HQp(x0.add_bigoh(4), y0.add_bigoh(4))
            sage: C._padic_point_precision(z)
            4
            sage: zl = C._lift_to_curve(z)
            sage: C._padic_point_precision(zl) == C.prec
            True
            sage: (zl[1]^2 - C.f(zl[0])).is_zero()
            True
            sage: min((zl[0] - x0).valuation(), (zl[1] - y0).valuation())
            4

        A point near infinity, with the coordinates `u = 1/x` and `v = y/x^3`,
        and a point that is the point at infinity modulo `5^3`::

            sage: u0 = C.Qp(5 + 5^2)
            sage: v0 = C.Qp['X'](C.f.list()[::-1])(u0).sqrt()
            sage: u, v = u0.add_bigoh(5), v0.add_bigoh(5)
            sage: z = C.HQp(1/u, v/u^3)
            sage: C._padic_point_precision(z)
            4
            sage: zl = C._lift_to_curve(z)
            sage: (zl[1]^2 - C.f(zl[0])).is_zero()
            True
            sage: min((1/zl[0] - u0).valuation(), (zl[1]/zl[0]^3 - v0).valuation()) >= 4
            True
            sage: u0 = C.Qp(5^3)
            sage: v0 = C.Qp['X'](C.f.list()[::-1])(u0).sqrt()
            sage: u, v = u0.add_bigoh(4), v0.add_bigoh(4)
            sage: z = C.HQp(1/u, v/u^3)
            sage: C._padic_point_precision(z)
            1
            sage: C._lift_to_curve(z)[2]
            0

        A point near a Weierstrass point of `X`, where `y` is the local
        coordinate::

            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(3*x^6 + 4), p=7, prec=10)
            sage: y0 = C.Qp(3*7^2)
            sage: x0 = [r for r, _ in (C.f.change_ring(C.Qp) - y0^2).roots() if ZZ(r) % 7 == 1][0]
            sage: z = C.HQp(x0.add_bigoh(4), y0.add_bigoh(4))
            sage: C._padic_point_precision(z)
            4
            sage: zl = C._lift_to_curve(z)
            sage: (zl[1]^2 - C.f(zl[0])).is_zero()
            True
            sage: min((zl[0] - x0).valuation(), (zl[1] - y0).valuation()) >= 4
            True
        """
        p, prec, Qp = self.p, self.prec, self.Qp
        a = self._padic_point_precision(z)
        if a >= prec or z[2] == 0:
            return z
        if a <= 0:
            return None
        f = self.f.change_ring(Qp)
        x, y = z[0] / z[2], z[1] / z[2]**3
        if x.valuation() < 0:
            # the chart at infinity: u = 1/x and v = y/x^3 satisfy v^2 = u^6 f(1/u)
            s, t = 1 / x, y / x**3
            h = Qp['X'](f.list()[::-1])
        else:
            s, t, h = x, y, f
        # the digits of s and t that are not known are set to zero
        s0 = Qp(ZZ(s.add_bigoh(a).lift()), prec)
        t1 = Qp(ZZ(t.add_bigoh(a).lift()), prec)
        if t.valuation() == 0:
            # t is a unit: keep s, and take the square root with the right sign
            t0 = h(s0).sqrt()
            if (ZZ(t0.lift()) - ZZ(t1.lift())) % p != 0:
                t0 = -t0
        else:
            # near a root of h modulo p, where t is the local coordinate: keep
            # t, and solve h(s0) = t0^2 by Newton's method (h'(s0) is a unit,
            # because h has no multiple roots modulo p)
            t0 = t1
            dh = h.derivative()
            for _ in range(2 + prec.nbits()):
                d = h(s0) - t0**2
                if d == 0:
                    break
                s0 = s0 - d / dh(s0)
        try:
            if x.valuation() < 0:
                if s0 == 0:
                    # z is the point at infinity modulo p^a
                    return self.HQp([1, t0, 0])
                return self.HQp(1 / s0, t0 / s0**3)
            return self.HQp(s0, t0)
        except (ArithmeticError, TypeError, ValueError):
            return None

    def _sieve_residues(self, z):
        r"""
        Return what the `p`-adic logarithms say about the point ``z`` of
        `X(\QQ_p)`, if ``z`` is rational.

        If `z` is rational, then `\phi_i(z) = n_i P_i + T_i` with `n_i \in \ZZ`
        and `T_i \in E_i(\QQ)_{\mathrm{tors}}`, so that
        `n_i = \mathrm{Log}_i(\phi_i(z)) / \mathrm{Log}_i(P_i)`.

        OUTPUT: ``None`` if one of these quotients is not in `\ZZ_p`, so that
        `z` is not rational. Otherwise a list ``[(c1, k1), (c2, k2)]`` with
        `n_i \equiv c_i \bmod p^{k_i}` (and `k_i = 0` if nothing is known).

        EXAMPLES:

        For the rational point `z = (1/2, 9/8)` of `y^2 = x^6 + x^2 + 1`,
        `\phi_1(z) = -2P_1` and `\phi_2(z) = 3P_2`. The residues are known
        modulo `5^9`::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10)
            sage: C._setup_models_and_heights(); C._setup_alphas()
            sage: z = C.H(1/2, 9/8)
            sage: C.phi1(z) == -2*C.P1, C.phi2(z) == 3*C.P2
            (True, True)
            sage: C._sieve_residues(C.HQp(1/2, 9/8))
            [(1953123, 9), (3, 9)]
            sage: 5^9 - 2
            1953123

        A point that is known with few digits gives correct residues, also
        if `p` divides the exponent of `E_i(\GF{p})`: here `E_2(\GF{5})` has `5`
        points. The point `z` is close to the rational point `(0, 1)`, and
        the second point is `z` modulo `5^4`. The residue `n_2 \equiv 250` is
        right modulo `5^4`, while a computation with the four digits only
        gives `n_2 \equiv 0`::

            sage: x0 = C.Qp(5^3)
            sage: y0 = C.f(x0).sqrt()
            sage: y0 = y0 if (y0 - 1).valuation() > 0 else -y0
            sage: C._sieve_residues(C.HQp(x0, y0))
            [(71876, 9), (5458375, 10)]
            sage: C._sieve_residues(C.HQp(x0.add_bigoh(4), y0.add_bigoh(4)))
            [(1, 3), (250, 4)]
            sage: 5458375 % 5^4
            250
        """
        p = self.p
        a = self._padic_point_precision(z)
        # the logarithms are computed for a point with all the digits
        zl = self._lift_to_curve(z)
        out = []
        for i, LogP in ((1, self.LogP1), (2, self.LogP2)):
            try:
                if zl is None:
                    R = None
                else:
                    R = self._phi1_Qp(zl) if i == 1 else self._phi2_Qp(zl)
            except (ArithmeticError, TypeError, ValueError):
                R = None
            L = None if R is None else self._abelian_log(i, R)
            if L is None:
                out.append((ZZ(0), ZZ(0)))
                continue
            n = L / LogP
            # z is known modulo p^a, so Log_i(phi_i(z)) is known modulo p^a,
            # and n is known modulo p^k
            k = ZZ(min(n.precision_absolute(), a - LogP.valuation(), self.prec))
            if n.precision_relative() > 0 and n.valuation() < min(0, k):
                return None
            if k <= 0:
                out.append((ZZ(0), ZZ(0)))
            else:
                out.append((ZZ(n.lift()) % p**k, k))
        return out

    def _sieve_setup(self):
        r"""
        Return the data of the Mordell--Weil sieve that depend neither on the
        points nor on `p`: `E_1` and `E_2` as `y^2 = x^3 + c_0 x^2 + c_1 x + c_2`,
        the generators `P_1`, `P_2`, the torsion points of `E_1(\QQ)` and
        `E_2(\QQ)`, and the records of the auxiliary primes `v \le`
        ``sieve_bound`` of good reduction for `X`, `E_1` and `E_2` (see
        :meth:`_sieve_record`).

        The instances for the other primes `p` (see :meth:`_at_prime`) share
        these data, so the conditions at a prime `v` are computed only once.
        """
        key = ("sieve", self.sieve_bound)
        if key in self._cache:
            return self._cache[key]
        a0, a2, a4, a6 = (int(a) for a in (self.a0, self.a2, self.a4, self.a6))
        data = {"a0": a0, "a2": a2, "a4": a4, "a6": a6,
                # E_1 and E_2 as y^2 = x^3 + c_0 x^2 + c_1 x + c_2
                "curves": ((a4, a2 * a6, a0 * a6**2), (a2, a0 * a4, a0**2 * a6)),
                "gens": tuple(self._mordell_weil_over_Q(i)["gens"][0] for i in (1, 2)),
                "torsion": tuple(self._mordell_weil_over_Q(i)["torsion"] for i in (1, 2)),
                # the primes of bad reduction of X, E_1 or E_2 divide this number
                "bad": ZZ(2 * self.a0 * self.a6 * self.f.discriminant()
                          * self.E1.discriminant() * self.E2.discriminant()),
                "records": {}, "extra": {}, "contexts": {}}
        self._cache[key] = data
        for v in prime_range(3, self.sieve_bound + 1):
            if data["bad"] % v != 0:
                data["records"][int(v)] = self._sieve_record(v)
        self._print("Mordell-Weil sieve: %s auxiliary primes v <= %s"
                    % (len(data["records"]), self.sieve_bound))
        return data

    def _sieve_record(self, v):
        r"""
        Return the record of the Mordell--Weil sieve at the prime ``v``: a
        dictionary with ``v``, the orders ``e`` `= (e_1, e_2)` of `P_1` and `P_2`
        in `E_i(\GF{v})`, and room for the conditions at `v` (see
        :meth:`_sieve_codes`), which are computed only when they are needed.
        """
        data = self._sieve_setup()
        e = []
        for c, P in zip(data["curves"], data["gens"]):
            Pv = _reduce_point_mod(P, v)
            if Pv is None:
                e.append(1)
            else:
                E = pari.ellinit([0, c[0], 0, c[1], c[2]], v)
                e.append(int(pari.ellorder(E, list(Pv))))
        return {"v": int(v), "e": tuple(e), "codes": None, "tables": None}

    def _sieve_base_record(self, v):
        r"""
        Return the record of the prime ``v`` (see :meth:`_sieve_record`), also
        if `v >` ``sieve_bound``, or ``None`` if `X`, `E_1` or `E_2` has bad
        reduction at `v`.
        """
        data = self._sieve_setup()
        v = int(v)
        if v in data["records"]:
            return data["records"][v]
        if data["bad"] % v == 0:
            return None
        if v not in data["extra"]:
            data["extra"][v] = self._sieve_record(v)
        return data["extra"][v]

    def _sieve_tables(self, rec):
        r"""
        Return, for `i = 1, 2`, a dictionary that maps the point `kP_i` of
        `E_i(\GF{v})` to `k`, for `0 \le k < e_i`.
        """
        v = rec["v"]
        data = self._sieve_setup()
        tables = []
        for c, P, e in zip(data["curves"], data["gens"], rec["e"]):
            c = tuple(ci % v for ci in c)
            Pv = _reduce_point_mod(P, v)
            table = {None: 0}
            Q, k = Pv, 1
            while Q is not None:
                table[Q] = k
                Q = _ec_add_mod(Q, Pv, c, v)
                k += 1
            if len(table) != e:
                raise RuntimeError("wrong order of a generator modulo %s" % v)
            tables.append(table)
        return tables

    def _sieve_X_points(self, v):
        r"""
        Return the points of `X(\GF{v})`: pairs ``(x, y)`` of integers, and
        ``("inf", Y)`` for the points `(1 : Y : 0)` at infinity.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5)
            sage: sorted(C._sieve_setup()["records"])[:5]
            [3, 5, 7, 11, 13]
            sage: [len(C._sieve_X_points(v)) for v in (3, 5, 7, 11, 13)]
            [6, 8, 8, 16, 20]
            sage: [len(C.H.change_ring(GF(v)).points()) for v in (3, 5, 7, 11, 13)]
            [6, 8, 8, 16, 20]
        """
        data = self._sieve_setup()
        a0, a2, a4, a6 = (data[k] % v for k in ("a0", "a2", "a4", "a6"))
        sqrt = [None] * v
        for s in range((v + 1) // 2):
            sqrt[s * s % v] = s
        pts = []
        for x in range(v):
            u = x * x % v
            s = sqrt[(((a6 * u + a4) * u + a2) * u + a0) % v]
            if s is not None:
                pts.append((x, s))
                if s:
                    pts.append((x, v - s))
        s = sqrt[a6]
        if s is not None:
            # a6 is not 0 modulo v
            pts += [("inf", s), ("inf", v - s)]
        return pts

    def _sieve_phis(self, pt, v):
        r"""
        Return `\phi_1(pt)` and `\phi_2(pt)` for a point ``pt`` of `X(\GF{v})`,
        written as in :meth:`_sieve_X_points`.
        """
        data = self._sieve_setup()
        a0, a6 = data["a0"], data["a6"]
        if pt[0] == "inf":
            return None, (0, a0 * pt[1] % v)
        x, y = pt
        f1 = (a6 * x * x % v, a6 * y % v)
        if x == 0:
            return f1, None
        ix = pow(x, -1, v)
        ix2 = ix * ix % v
        return f1, (a0 * ix2 % v, a0 * y * ix2 * ix % v)

    def _sieve_codes(self, rec, points=None):
        r"""
        Return the conditions of the Mordell--Weil sieve at the prime `v` of the
        record ``rec`` (see :meth:`_sieve_record`).

        These conditions are the tuples `(i, j, d_1, d_2)` for which some point
        `x` of `X(\GF{v})` (or of ``points``) satisfies
        `\phi_1(x) = d_1 P_1 + T_{1,i}` and `\phi_2(x) = d_2 P_2 + T_{2,j}`,
        with `0 \le d_k < e_k`. Here `T_{k,i}` is the `i`-th torsion point of
        `E_k(\QQ)`.

        OUTPUT: a sorted array of the integers `(t e_1 + d_1) e_2 + d_2`,
        `t = i n_2 + j`, where `n_2` is the number of torsion points of
        `E_2(\QQ)`. (Integers take much less memory than tuples.) The array for
        all the points of `X(\GF{v})` is kept in the record.

        EXAMPLES:

        For `y^2 = x^6 + x^2 + 1`, `E_1(\QQ)` and `E_2(\QQ)` have trivial
        torsion. At `v = 3`, `P_1` and `P_2` have orders `4` and `6`, and the six
        points of `X(\GF{3})` give five conditions `(d_1, d_2)`::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5)
            sage: rec = C._sieve_base_record(3)
            sage: rec["e"]
            (4, 6)
            sage: [divmod(c, 6) for c in C._sieve_codes(rec)]
            [(0, 1), (0, 5), (1, 0), (2, 3), (3, 0)]
        """
        if points is None and rec["codes"] is not None:
            return rec["codes"]
        v = rec["v"]
        data = self._sieve_setup()
        curves = [tuple(c % v for c in cs) for cs in data["curves"]]
        tables = rec["tables"]
        if tables is None:
            tables = self._sieve_tables(rec)
            if points is not None:
                # the conditions at a prime p of quadratic Chabauty are
                # computed for many points
                rec["tables"] = tables
        neg_torsion = []
        for torsion in data["torsion"]:
            lst = []
            for T in torsion:
                Tv = _reduce_point_mod(T, v)
                lst.append(None if Tv is None else (Tv[0], -Tv[1] % v))
            neg_torsion.append(lst)
        e1, e2 = rec["e"]
        n2 = len(neg_torsion[1])
        codes = set()
        for pt in (self._sieve_X_points(v) if points is None else points):
            f1, f2 = self._sieve_phis(pt, v)
            d1s = [(i, tables[0].get(_ec_add_mod(f1, T, curves[0], v)))
                   for i, T in enumerate(neg_torsion[0])]
            d2s = [(j, tables[1].get(_ec_add_mod(f2, T, curves[1], v)))
                   for j, T in enumerate(neg_torsion[1])]
            for i, d1 in d1s:
                if d1 is None:
                    continue
                for j, d2 in d2s:
                    if d2 is not None:
                        codes.add(((i * n2 + j) * e1 + d1) * e2 + d2)
        codes = array("q", sorted(codes))
        if points is None:
            rec["codes"] = codes
        return codes

    def _sieve_split(self, rec, primes):
        r"""
        Return the record ``rec`` of a prime `v` (see :meth:`_sieve_record`) as
        it is used with the primes ``primes`` of quadratic Chabauty.

        The new record contains the parts ``G`` `= (G_1, G_2)` of `e_1, e_2`
        whose prime factors are in ``primes``, the other parts ``eprime``
        `= (e_1/G_1, e_2/G_2)` with their factorisations, and room for the
        conditions at `v` sorted by `(d_1 \bmod G_1, d_2 \bmod G_2)` (see
        :meth:`_sieve_index`). With one prime `p`, `G_k` is the `p`-part of
        `e_k`.
        """
        G, eprime = [], []
        for ei in rec["e"]:
            g = 1
            for q in primes:
                while ei % (g * q) == 0:
                    g *= q
            G.append(g)
            eprime.append(ei // g)
        return {"v": rec["v"], "e": rec["e"], "base": rec, "G": tuple(G),
                "eprime": tuple(eprime),
                "eprime_factors": tuple({int(q): int(m) for q, m in ZZ(ei).factor()}
                                        for ei in eprime),
                "point": False, "index": None, "cache": {}}

    def _sieve_context(self, primes):
        r"""
        Return the data of the Mordell--Weil sieve for the primes ``primes`` of
        quadratic Chabauty: the records of the auxiliary primes `v` that are
        not in ``primes`` (see :meth:`_sieve_split`), and the primes `q` by which
        the sieve multiplies its modulus. These are the primes `q` not in
        ``primes`` for which some power `q^j \le 64` divides some `e_k/G_k`.
        """
        data = self._sieve_setup()
        primes = tuple(sorted(int(q) for q in primes))
        if primes not in data["contexts"]:
            records = [self._sieve_split(rec, primes)
                       for v, rec in sorted(data["records"].items()) if v not in primes]
            eprimes = [rec["eprime"] for rec in records]
            for q in primes:
                rec = self._sieve_base_record(q)
                if rec is not None:
                    eprimes.append(self._sieve_split(rec, primes)["eprime"])
            lifts = []
            for qj in range(2, self._sieve_max_prime_power + 1):
                qj = ZZ(qj)
                if not qj.is_prime_power() or any(qj % q == 0 for q in primes):
                    continue
                if any(e % qj == 0 for ep in eprimes for e in ep):
                    lifts.append(int(qj.prime_divisors()[0]))
            data["contexts"][primes] = {"primes": primes, "records": records, "lifts": lifts}
        return data["contexts"][primes]

    def _sieve_index(self, rec, points=None):
        r"""
        Return the conditions at the prime `v` of the record ``rec`` (see
        :meth:`_sieve_split`) for the points of `X(\GF{v})` (or of ``points``).

        OUTPUT: a dictionary. The value at the key `(r_1, r_2)` is an array of
        the integers of :meth:`_sieve_codes` for the tuples `(i, j, d_1, d_2)`
        with `d_k \equiv r_k \bmod G_k`.
        """
        codes = self._sieve_codes(rec["base"], points)
        G1, G2 = rec["G"]
        if G1 == G2 == 1:
            return {(0, 0): codes}
        e1, e2 = rec["e"]
        index = {}
        for c in codes:
            c1, d2 = divmod(c, e2)
            index.setdefault((c1 % e1 % G1, d2 % G2), []).append(c)
        return {key: array("q", lst) for key, lst in index.items()}

    def _sieve_projection(self, rec, residues, h):
        r"""
        Return the conditions at the prime `v` of the record ``rec`` (see
        :meth:`_sieve_split`) that matter for the residues ``residues``
        `= [(c_1, N_1), (c_2, N_2)]`, `n_k \equiv c_k \bmod N_k`, and the moduli
        ``h`` `= (h_1, h_2)`.

        OUTPUT: the set of the integers `(t h_1 + (d_1 \bmod h_1)) h_2 +
        (d_2 \bmod h_2)` for the conditions `(i, j, d_1, d_2)` at `v` (see
        :meth:`_sieve_codes`) with `d_k \equiv c_k \bmod \gcd(N_k, G_k)`.
        """
        if rec["index"] is None:
            rec["index"] = self._sieve_index(rec)
        index = rec["index"]
        e1, e2 = rec["e"]
        h1, h2 = h

        def project(arrays):
            S = set()
            for codes in arrays:
                for c in codes:
                    c, d2 = divmod(c, e2)
                    t, d1 = divmod(c, e1)
                    S.add((t * h1 + d1 % h1) * h2 + d2 % h2)
            return S

        G = rec["G"]
        if G == (1, 1):
            # these conditions do not depend on the residues
            if h not in rec["cache"]:
                rec["cache"][h] = project(index.values())
            return rec["cache"][h]
        g = [math.gcd(Gk, Nk) for Gk, (ck, Nk) in zip(G, residues)]
        cs = tuple(ck % gk for (ck, Nk), gk in zip(residues, g))
        if g[0] == G[0] and g[1] == G[1]:
            keys = [cs]
        else:
            keys = [key for key in index if key[0] % g[0] == cs[0] and key[1] % g[1] == cs[1]]
        return project(index[key] for key in keys if key in index)

    def _sieve_local(self, z):
        r"""
        Return what the Mordell--Weil sieve needs to know about the point ``z``
        of `X(\QQ_p)`: a dictionary with the prime ``p``, the ``residues``
        `[(c_1, N_1), (c_2, N_2)]`, where `n_k \equiv c_k \bmod N_k` and `N_k`
        is a power of `p` (see :meth:`_sieve_residues`), and the reduction
        ``zbar`` of ``z`` modulo `p`, written as in :meth:`_sieve_X_points`
        (``None`` if the precision of ``z`` is too small).

        Return ``None`` if the `p`-adic logarithms show that ``z`` is not
        rational.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10)
            sage: C._sieve_local(C.HQp(1/2, 9/8))
            {'p': 5, 'residues': [(1953123, 1953125), (3, 1953125)], 'zbar': (3, 3)}
        """
        if not hasattr(self, "LogP1"):
            self._setup_models_and_heights()
            self._setup_alphas()
        residues = self._sieve_residues(z)
        if residues is None:
            return None
        p = int(self.p)
        key = _point_key(z)
        if key is None:
            zbar = None
        elif key[0] == "infinity":
            zbar = ("inf", int(key[1]))
        else:
            zbar = (int(key[0]), int(key[1]))
        return {"p": p, "residues": [(int(c), p**int(k)) for c, k in residues], "zbar": zbar}

    def _sieve_combined(self, local_data, lift=True):
        r"""
        Return ``True`` if the Mordell--Weil sieve proves that no rational
        point of `X` is close to all the points that ``local_data`` describes.

        INPUT:

        - ``local_data`` -- a list of dictionaries, as returned by
          :meth:`_sieve_local`, for distinct primes `p`
        - ``lift`` -- boolean (default: ``True``); see :meth:`_sieve_point`

        This is the sieve of :meth:`mordell_weil_sieve` for several primes
        `p` at once ([BP2024]_, Sections 4.2 and 4.3). If a rational point is
        close to all these points, then its `n_k` satisfy all the congruences
        `n_k \equiv c_k \bmod N_k`; the Chinese remainder theorem turns them
        into one congruence modulo the product of the `N_k`. At each prime `p`,
        the reduction of the point modulo `p` gives a condition, as in step 2
        of :meth:`mordell_weil_sieve`.

        EXAMPLES:

        The rational point `(1/2, 9/8)` of `y^2 = x^6 + x^2 + 1` is never ruled
        out, with one prime or with two. But no rational point is `5`-adically
        close to `(1/2, 9/8)` and `7`-adically close to `(0, 1)`::

            sage: R.<x> = QQ[]
            sage: H = HyperellipticCurve(x^6 + x^2 + 1)
            sage: C5 = QuadraticChabautyBielliptic(H, p=5, prec=10)
            sage: C7 = C5._at_prime(7)
            sage: L5 = C5._sieve_local(C5.HQp(1/2, 9/8))
            sage: L7 = C7._sieve_local(C7.HQp(1/2, 9/8))
            sage: C5._sieve_combined([L5]), C5._sieve_combined([L5, L7])
            (False, False)
            sage: C5._sieve_combined([L5, C7._sieve_local(C7.HQp(0, 1))])
            True

        A point that is `7`-adically close to a rational point is usually not
        ruled out, with one prime or with two. Here `z \equiv (1/2, 9/8) \bmod
        7^3`; to rule it out, the sieve would need a prime `v` such that `7^4`
        divides the order of `P_1` or `P_2` modulo `v`, so `v > 2401`::

            sage: z = C7.HQp.lift_x(C7.Qp(1/2 + 7^3))
            sage: z = z if (z[1] - 9/8).valuation() > 0 else C7.HQp(z[0], -z[1])
            sage: C7._sieve_point(z), C5._sieve_combined([L5, C7._sieve_local(z)])
            (False, False)
        """
        data = self._sieve_setup()
        primes = tuple(sorted(L["p"] for L in local_data))
        ctx = self._sieve_context(primes)
        residues = []
        for k in (0, 1):
            c, N = 0, 1
            for L in local_data:
                ck, Nk = L["residues"][k]
                c, N = c + N * ((ck - c) * pow(N, -1, Nk) % Nk), N * Nk
            residues.append((c, N))
        # the conditions at the primes p, from the reductions of the points
        point_records = []
        for L in local_data:
            rec = self._sieve_base_record(L["p"])
            if rec is not None and L["zbar"] is not None:
                rec = self._sieve_split(rec, primes)
                rec["point"] = True
                rec["index"] = self._sieve_index(rec, [L["zbar"]])
                point_records.append(rec)
        records = ctx["records"]
        if not lift:
            records = [rec for rec in records if rec["index"] is not None]
        records = point_records + records
        n1, n2 = (len(T) for T in data["torsion"])
        # a candidate (t, b_1, b_2) stands for (T_{1,i}, T_{2,j}) and the
        # classes of n_1, n_2 modulo N_k B, with t = i n_2 + j, n_k = b_k mod B
        # and n_k = c_k mod N_k
        candidates = {(t, 0, 0) for t in range(n1 * n2)}
        # the moduli N_k: only the conditions with G != (1, 1) and those at
        # the primes p matter
        for rec in records:
            if rec["point"] or rec["G"] != (1, 1):
                S = self._sieve_projection(rec, residues, (1, 1))
                candidates = {c for c in candidates if c[0] in S}
                if not candidates:
                    return True
        if not lift:
            return False
        # the moduli N_k B, with B = q_1 q_2 ... q_s
        B, exponents = 1, {}
        for q in ctx["lifts"]:
            if len(candidates) * q**2 > self._sieve_max_candidates:
                break
            candidates = {(t, b1 + B * s1, b2 + B * s2) for (t, b1, b2) in candidates
                          for s1 in range(q) for s2 in range(q)}
            vq = exponents.get(q, 0)
            exponents[q] = vq + 1
            B *= q
            for rec in records:
                if all(f.get(q, 0) <= vq for f in rec["eprime_factors"]):
                    # the condition at v has not changed
                    continue
                h1, h2 = math.gcd(B, rec["eprime"][0]), math.gcd(B, rec["eprime"][1])
                S = self._sieve_projection(rec, residues, (h1, h2))
                candidates = {c for c in candidates
                              if (c[0] * h1 + c[1] % h1) * h2 + c[2] % h2 in S}
                if not candidates:
                    return True
        return False

    def _sieve_point(self, z, lift=True):
        r"""
        Return ``True`` if the Mordell--Weil sieve proves that the point ``z``
        of `X(\QQ_p)` is not rational.

        See :meth:`mordell_weil_sieve`. With ``lift=False``, only the modulus
        `p^k` is used, with the auxiliary primes whose conditions are already
        computed: this is a quick test.
        """
        L = self._sieve_local(z)
        if L is None:
            return True
        return self._sieve_combined([L], lift=lift)

    def mordell_weil_sieve(self, points):
        r"""
        Return the points of ``points`` that the Mordell--Weil sieve cannot
        rule out as rational points.

        INPUT:

        - ``points`` -- a list of points of `X(\QQ_p)`, for instance the second
          list returned by :meth:`solve` with ``sieve=False``

        OUTPUT: the points of ``points`` that may be rational. Every point
        that is not in this list is proved not to be rational.

        ALGORITHM:

        This is the Mordell--Weil sieve of [BS2010]_, used as in [BP2024]_,
        Section 4, with `E_1 \times E_2` in place of the Jacobian of `X`
        ([BP2024]_, Remark 4.2). Let `P_i` generate `E_i(\QQ)` modulo its
        torsion subgroup `T_i`. If a point `z` is rational, then
        `\phi_i(z) = n_i P_i + t_i` with `n_i \in \ZZ` and `t_i \in T_i`.

        1. The `p`-adic logarithm gives
           `n_i = \mathrm{Log}_i(\phi_i(z)) / \mathrm{Log}_i(P_i)`. If this is
           not in `\ZZ_p`, then `z` is not rational. Otherwise it gives
           `n_i` modulo `p^{k_i}`, where `k_i` depends on the precision of `z`.

        2. Let `v \ne p` be a prime `\le` ``sieve_bound`` of good reduction for
           `X`, `E_1` and `E_2`, and let `e_i` be the order of `P_i` in
           `E_i(\GF{v})`. The reduction of `z` lies in `X(\GF{v})`, so that
           `(n_1 P_1 + t_1, n_2 P_2 + t_2)` reduces to a point of
           `(\phi_1, \phi_2)(X(\GF{v}))`. This is a condition on `n_i` modulo
           `e_i` and on `t_1, t_2`. At `v = p`, the reduction of `z` itself is
           known, and gives a condition of the same kind.

        3. Let `L_i = p^{k_i} B`. The sieve looks for the classes of `n_i`
           modulo `L_i`, and for `t_1, t_2`, that satisfy all these conditions
           (at `v`, those on `n_i` modulo `\gcd(L_i, e_i)`). When no class is
           left, `z` is not rational. The sieve starts with `B = 1`, and
           takes for `B` the prime-to-`p` part of `\mathrm{lcm}(1, 2, \dots,
           m)` for `m = 2, 3, 4, \dots` (for instance `B = 2, 6, 12, 60, \dots`
           if `p \ge 7`). It skips the prime powers that divide no `e_i`, and
           stops at `m = 64`, or when there are more than `10^5` classes.

        A point that is `p`-adically very close to a rational point is
        usually not ruled out, because it satisfies the same conditions as
        this rational point for all but very few primes `v`. In that case
        another prime helps: :meth:`solve` uses the other primes of ``p``
        (see :meth:`solve`), and a rational point survives the sieve for
        every prime.

        EXAMPLES:

        Quadratic Chabauty at `p = 5` for `y^2 = x^6 + x^2 + 1` gives 16
        points of `X(\QQ_5)` that are not rational points. The sieve rules
        them all out, so the 8 points found are all the rational points::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10, sieve=False)
            sage: rational_points, other_points = C.solve()
            sage: len(rational_points), len(other_points)
            (8, 16)
            sage: C.mordell_weil_sieve(other_points)
            []

        The rational points are never ruled out::

            sage: len(C.mordell_weil_sieve([C.HQp(1/2, 9/8), C.HQp(0, -1)]))
            2
        """
        self._sieve_setup()
        ruled_out, kept = _PointSet(), _PointSet()
        survivors = []
        for z in points:
            if z in ruled_out:
                continue
            if z not in kept:
                if self._sieve_point(z):
                    for w in self._orbit(z):
                        ruled_out.add(w)
                    continue
                for w in self._orbit(z):
                    kept.add(w)
            survivors.append(z)
        self._print("Mordell-Weil sieve: %s of %s points are left"
                    % (len(survivors), len(points)))
        return survivors

    # ------------------------------------------------------------------
    # Putting it together
    # ------------------------------------------------------------------

    def _at_prime(self, q):
        r"""
        Return the instance of this class for the prime ``q``, with the same
        options as ``self``.

        The new instance shares with ``self`` the Mordell--Weil groups of `E_1`
        and `E_2`, so it uses the same generators `P_1` and `P_2`. It also
        shares the rational points found by the search and the data of the
        sieve.

        EXAMPLES::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10)
            sage: C7 = C._at_prime(7)
            sage: C7.p, C7.prec, C._at_prime(7) is C7, C._at_prime(5) is C
            (7, 10, True, True)
            sage: C7._mordell_weil_over_Q(1) is C._mordell_weil_over_Q(1)
            True
        """
        q = ZZ(q)
        if q == self.p:
            return self
        if q not in self._siblings:
            C = type(self)(self.H, p=q, prec=self.prec,
                           potential_good_primes=self.potential_good_primes,
                           verbose=self.verbose, sieve=self.sieve,
                           sieve_bound=self.sieve_bound)
            C._cache = self._cache
            self._siblings[q] = C
        return self._siblings[q]

    def _quadratic_chabauty(self):
        r"""
        Run quadratic Chabauty at the prime ``self.p``, and the Mordell--Weil
        sieve on its output (if ``self.sieve``).

        OUTPUT: a pair ``(rational, other)`` of lists, with one entry for each
        element of `\Omega`. ``rational[l]`` is the list of the rational points
        found for ``self.Omega[l]``, and ``other[l]`` is the list of the points
        of `X(\QQ_p)` for ``self.Omega[l]`` that are not recognised as
        rational points and that the sieve does not rule out. The points lie
        in the residue discs ``self.discs`` (one disc for each orbit of the
        automorphisms).
        """
        r1, r2 = self.ranks()
        if (r1, r2) != (1, 1):
            raise ValueError("quadratic Chabauty needs rank E1(QQ) = rank E2(QQ) = 1, "
                             "but the ranks are %s and %s" % (r1, r2))
        self._setup_models_and_heights()
        self._setup_alphas()
        self._residue_discs()
        if self._Omega_input is None:
            self._compute_omega()
        else:
            self.Omega = [self.Qp(w) for w in self._Omega_input]
            self.Omega_labels = None
        self._find_points()

        rational, other, rational_padic = [], [], []
        for pts in self.points:
            rat_l, oth_l = [], []
            for P in pts:
                R = self._recognise(P)
                if R is None:
                    oth_l.append(P)
                else:
                    rat_l.append(R)
                    rational_padic.append((P, R))
            rational.append(rat_l)
            other.append(oth_l)

        all_rational = [R for lst in rational for R in lst]
        if len(_unique_points(all_rational)) < len(all_rational):
            warnings.warn("two elements of Omega gave the same rational point; "
                          "the precision is probably too low")
        found = self._finalize(all_rational)
        for P in self.search_points():
            if not any(_same_point(Q, R) for Q in self._orbit(P) for R in found):
                raise RuntimeError("the rational point %s was not found; the precision "
                                   "is probably too low%s"
                                   % (P, "" if self._Omega_input is None
                                      else ", or the given Omega is too small"))

        if self.sieve:
            kept = _PointSet()
            for P in self.mordell_weil_sieve([P for lst in other for P in lst]):
                kept.add(P)
            other = [[P for P in lst if P in kept] for lst in other]
            # a test of the precision: the sieve can never rule out a rational point
            for P, R in rational_padic:
                if self._sieve_point(P, lift=False):
                    raise RuntimeError("the Mordell-Weil sieve rules out the rational point "
                                       "%s; the precision is probably too low" % (R,))
        return rational, other

    # the largest number of pairs of points that the sieve tests when it
    # combines a new prime with the primes used before
    _max_combinations = 10**5

    def _use_more_primes(self, rational, other):
        r"""
        Use the primes ``self.primes[1:]`` in turn, as long as points are left.

        INPUT: the output ``(rational, other)`` of :meth:`_quadratic_chabauty`
        at ``self.p``.

        OUTPUT: the same two lists, with the rational points found at the
        other primes added, and without the points of ``other`` that the sieve
        rules out with the help of the other primes. See :meth:`solve`.

        EXAMPLES:

        For `y^2 = -3x^6 + 5x^4 + 9x^2 - 7`, the sieve leaves one point at
        `p = 5` and one at `p = 11` (four with their images under the
        automorphisms). The four pairs have a common label, and the sieve
        with `5` and `11` together rules out three of them. The sieve at
        `p = 13` leaves no point, so the points `(\pm 1, \pm 2)` are all the
        rational points::

            sage: R.<x> = QQ[]
            sage: H = HyperellipticCurve(-3*x^6 + 5*x^4 + 9*x^2 - 7)
            sage: C = QuadraticChabautyBielliptic(H, p=[5, 11], prec=12, up_to_auto=True)
            sage: rational_points, other_points = C.solve()
            sage: rational_points, len(other_points), C.primes_used
            ([(-1 : -2 : 1)], 1, [5, 11])
            sage: C = QuadraticChabautyBielliptic(H, prec=12, up_to_auto=True)
            sage: C.solve(), C.primes_used
            (([(-1 : -2 : 1)], []), [5, 11, 13])
        """
        # A chain stands for a possible rational point P. It contains the
        # data of the sieve (see _sieve_local) of points that are close to P at
        # the primes used so far, the labels that rho(P) may have, and the
        # point z of X(Q_p), p = self.p, that is close to P.
        chains = []
        for l, lst in enumerate(other):
            for z in lst:
                L = self._sieve_local(z)
                if L is not None:
                    chains.append(([L], self.Omega_labels[l], z))
        known = _PointSet()
        for lst in rational:
            for R in lst:
                for S in self._orbit(R):
                    known.add(S)
        for q in self.primes[1:]:
            self._print("%s points of X(Q_%s) are left (up to the automorphisms); quadratic "
                        "Chabauty at p = %s" % (len(_unique_points([z for _, _, z in chains])),
                                                self.p, q))
            C = self._at_prime(q)
            try:
                rational_q, other_q = C._quadratic_chabauty()
            except (ArithmeticError, RuntimeError, ValueError) as err:
                warnings.warn("quadratic Chabauty at p = %s failed (%s); this prime is "
                              "not used" % (q, err))
                continue
            self.primes_used.append(q)
            # a rational point that was not recognised at self.p
            for l, lst in enumerate(rational_q):
                for R in lst:
                    if R in known:
                        continue
                    js = [j for j, labels in enumerate(self.Omega_labels)
                          if labels & C.Omega_labels[l]]
                    if not js:
                        raise RuntimeError("the rational point %s, found with p = %s, has "
                                           "no label of Omega for p = %s" % (R, q, self.p))
                    rational[js[0]].append(R)
                    for S in self._orbit(R):
                        known.add(S)
            # the points left at q, with their images under the automorphisms:
            # a rational point P is close to one of them
            left = []
            for l, lst in enumerate(other_q):
                for w in lst:
                    for w2 in self._orbit(w):
                        L = C._sieve_local(w2)
                        if L is not None:
                            left.append((L, C.Omega_labels[l]))
            # the pairs with a common label
            pairs = [(chain, L, chain[1] & labels) for chain in chains
                     for L, labels in left if chain[1] & labels]
            if len(pairs) > self._max_combinations:
                self._print("%s pairs of points: too many to combine p = %s with the "
                            "primes before" % (len(pairs), q))
                continue
            chains = [(chain[0] + [L], labels, chain[2]) for chain, L, labels in pairs
                      if not self._sieve_combined(chain[0] + [L])]
            self._print("p = %s: %s points are left (with their images under the "
                        "automorphisms); %s pairs have a common label, and the sieve with "
                        "the primes %s together leaves %s of them"
                        % (q, len(left), len(pairs), self.primes_used, len(chains)))
            if not chains:
                break
        keep = _PointSet()
        for _, _, z in chains:
            keep.add(z)
        other = [[z for z in lst if z in keep] for lst in other]
        return rational, other

    def _solve(self):
        self.primes_used = []
        rational, other = self._quadratic_chabauty()
        self.primes_used.append(self.p)
        if self.sieve and any(other) and len(self.primes) > 1:
            rational, other = self._use_more_primes(rational, other)
        if self.omega_info:
            return ([self._finalize(lst) for lst in rational],
                    [self._finalize(lst) for lst in other])
        return (self._finalize([R for lst in rational for R in lst]),
                self._finalize([P for lst in other for P in lst]))

    def solve(self):
        r"""
        Compute the rational points of `X` with quadratic Chabauty.

        OUTPUT: a pair ``(rational_points, other_points)``. ``rational_points``
        is a list of rational points of `X`. ``other_points`` is a list of
        points of `X(\QQ_p)`, for the first prime `p`, that are zeros of some
        `\rho - \omega`, that were not recognised as rational points and that
        the Mordell--Weil sieve could not rule out (with ``sieve=True``, the
        default). Their precision is in general smaller than ``prec``. If
        ``other_points`` is empty, ``rational_points`` is the whole set
        `X(\QQ)`.

        With ``omega_info=True``, both lists are split into one list for each
        element of `\Omega`.

        ALGORITHM:

        Quadratic Chabauty runs at the first prime `p`, and the sieve rules
        out most of the points that are not rational (see
        :meth:`mordell_weil_sieve`). If points are left and ``p`` has more
        primes (the default ``p=None`` gives three), the next prime `q` is
        used, as in [BP2024]_, Sections 4.2 and 4.3:

        1. Quadratic Chabauty and the sieve run at `q`. If they leave no
           point, the rational points found are all the rational points.

        2. Otherwise, a rational point `P` that was not found is close to a
           point `z` left at `p`, and also to a point `w` left at `q` (after
           an automorphism of `X`). Both are zeros of some `\rho - \omega`
           with the same label of `\omega` (see :meth:`_compute_omega`). For
           each pair `(z, w)` with a common label, the sieve uses both points
           together: the congruences for `n_1, n_2` modulo powers of `p` and
           of `q` (joined by the Chinese remainder theorem), and the reductions
           of `z` modulo `p` and of `w` modulo `q` (see
           :meth:`_sieve_combined`). A point `z` is left only if some pair
           with `z` is left.

        3. The pairs that are left are combined in the same way with the
           next prime, and so on.

        The attribute ``primes_used`` lists the primes that were used.

        If `E_1(\QQ)` or `E_2(\QQ)` has rank `0`, the output is computed from the
        torsion points, as in :meth:`ChabautyBielliptic.solve`, and
        ``omega_info`` is ignored.

        EXAMPLES:

        The same curve as in the example of
        :meth:`EllipticChabautyBielliptic.solve`, with the same answer. The
        sieve rules out the four other `5`-adic points (up to the
        automorphisms)::

            sage: R.<x> = QQ[]
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10, up_to_auto=True)
            sage: C.solve()                                     # long time
            ([(-1/2 : -9/8 : 1), (0 : -1 : 1), (1 : -1 : 0)], [])
            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(x^6 + x^2 + 1), p=5, prec=10, up_to_auto=True, sieve=False)
            sage: len(C.solve()[1])                             # long time
            4

        For `y^2 = 3x^6 + 4x^4 + 4x^2 + 52`, the sieve at `p = 11` leaves 44
        points up to the automorphisms, and the sieve at `p = 19` leaves none.
        So the rational points are `(\pm 2, \pm 18)`::

            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(3*x^6 + 4*x^4 + 4*x^2 + 52), prec=15)
            sage: C.primes
            [11, 19, 29]
            sage: C.solve()                                     # long time
            ([(-2 : -18 : 1), (-2 : 18 : 1), (2 : -18 : 1), (2 : 18 : 1)], [])
            sage: C.primes_used                                 # long time
            [11, 19]

        For `y^2 = 14x^6 + 10x^4 + 3x^2 - 2`, no prime is enough by itself. Up
        to the automorphisms, the sieve leaves 15 points at `p = 13`, 6 at
        `p = 29` and 7 at `p = 31`. With their images under the automorphisms,
        the 6 points at `p = 29` give 15 * 24 = 360 pairs; only 4 of them have
        a common label, and the sieve with `13` and `29` together rules out 3
        of them. No point left at `p = 31` has a common label with the last
        pair. So the rational points are `(\pm 1, \pm 5)`::

            sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(14*x^6 + 10*x^4 + 3*x^2 - 2), prec=15)
            sage: C.solve()                                     # long time
            ([(-1 : -5 : 1), (-1 : 5 : 1), (1 : -5 : 1), (1 : 5 : 1)], [])
            sage: C.primes_used                                 # long time
            [13, 29, 31]
        """
        return ChabautyBielliptic.solve(self)


ChabautyBielliptic._methods = {
    "elliptic_curve_chabauty": EllipticChabautyBielliptic,
    "quadratic_chabauty": QuadraticChabautyBielliptic,
}
