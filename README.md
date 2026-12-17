# ChabautyBielliptic

Sage code that computes the rational points on a genus 2 bielliptic curve

    X: y^2 = a6*x^6 + a4*x^4 + a2*x^2 + a0,    a0, a2, a4, a6 integers.

## chabauty_bielliptic.py

The class `ChabautyBielliptic` implements two methods. You choose one with the argument `method`:

- `method="elliptic_curve_chabauty"` gives an `EllipticChabautyBielliptic` object. It uses elliptic curve Chabauty, as in E. V. Flynn and J. L. Wetherell, *Finding rational points on bielliptic genus 2 curves*, Manuscripta Math. 100 (1999), 519–533.
- `method="quadratic_chabauty"` gives a `QuadraticChabautyBielliptic` object. It uses quadratic Chabauty, as in F. Bianchi and O. Padurariu, *Rational points on rank 2 genus 2 bielliptic curves in the LMFDB*, Contemp. Math. 796 (2024), 215–242. It needs rank E1(Q) = rank E2(Q) = 1.

You can also create the two subclasses directly.

`solve()` returns two lists. The first list contains rational points of X. If the second list is empty, the first list is the whole set X(Q).

Example (Flynn–Wetherell, Example 3.1):

    sage: from chabauty_bielliptic import ChabautyBielliptic
    sage: R.<x> = QQ[]
    sage: H = HyperellipticCurve(x^6 + x^2 + 1)
    sage: points, unresolved = ChabautyBielliptic(H, method="elliptic_curve_chabauty").solve()
    sage: points, unresolved
    ([(-1/2 : -9/8 : 1), (-1/2 : 9/8 : 1), (0 : -1 : 1), (0 : 1 : 1), (1/2 : -9/8 : 1), (1/2 : 9/8 : 1), (1 : -1 : 0), (1 : 1 : 0)], [])
    sage: rational_points, other_points = ChabautyBielliptic(H, method="quadratic_chabauty").solve()
    sage: rational_points == points, len(other_points)
    (True, 16)

Here elliptic Chabauty proves that X(Q) has exactly 8 points. Quadratic Chabauty finds the same 8 points and 16 other 5-adic points; another argument, such as the Mordell–Weil sieve, is needed to show that these are not rational.

What this version does not do yet:

- Elliptic Chabauty handles auxiliary curves of rank 0 over any number field, and of rank 1 over fields of degree 2 or 3. Rank 2 over cubic fields is not implemented: such classes are returned in the second list, as unresolved.
- Quadratic Chabauty needs a prime p ≥ 5 of good ordinary reduction for E1 and E2 (Sage's p-adic sigma function does not work for p = 2, 3). It does not include the Mordell–Weil sieve.

Notes for Sage 10.10:

- Simon's 2-descent over number fields (`E.gens()`) crashes. The module loads a corrected copy of the PARI/GP function at run time; Sage itself is not changed.
- For points on hyperelliptic curves over F_p or Q_p with p ≡ 1 mod 3, `==` can say that two different points are equal: for example (2 : 2 : 1) == (4 : 2 : 1) on y^2 = x^6 - 2x^4 - 2x^2 + 1 over F_7, because 2^3 = 1 in F_7. The module compares coordinates instead.

Tests: `sage -t --long chabauty_bielliptic.py`.

## quadratic_chabauty_bielliptic.py

We have written a Sage class that implements Quadratic Chabauty and Mordell-Weil sieve for genus 2 bielliptic curves. Our method is based on the work and implementation of F. Bianchi, J. Balakrishnan and K. Finnerty.
