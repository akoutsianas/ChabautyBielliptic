# ChabautyBielliptic

Sage code that computes the rational points on a genus 2 bielliptic curve

    X: y^2 = a6*x^6 + a4*x^4 + a2*x^2 + a0,    a0, a2, a4, a6 integers.

## chabauty_bielliptic.py

The class `ChabautyBielliptic` implements two methods. You choose one with the argument `method`:

- `method="elliptic_curve_chabauty"` gives an `EllipticChabautyBielliptic` object. It uses elliptic curve Chabauty, as in E. V. Flynn and J. L. Wetherell, *Finding rational points on bielliptic genus 2 curves*, Manuscripta Math. 100 (1999), 519–533. Each rational point of X gives a point with rational u on an auxiliary elliptic curve W over a number field K. When W(K) has rank 1, the points are found with Strassmann's theorem. When W(K) has rank r < [K:Q] (for example rank 2 over a cubic field), or when Strassmann's theorem is not enough, the module uses Lemma 4.1 of N. Bruin, *Chabauty methods using elliptic curves*, J. Reine Angew. Math. 562 (2003), 27–49, at several inert primes p, and then the Mordell–Weil sieve of M. Mourão, *Extending elliptic curve Chabauty to higher genus curves*, Manuscripta Math. 143 (2014), 355–377, Theorem 4.1. The option `ncpu` (default 1) is the number of processes: several primes p are analysed at the same time, the auxiliary primes of the sieve are set up in parallel, and each coset is sieved in its own process. The result does not depend on `ncpu`.
- `method="quadratic_chabauty"` gives a `QuadraticChabautyBielliptic` object. It uses quadratic Chabauty, as in F. Bianchi and O. Padurariu, *Rational points on rank 2 genus 2 bielliptic curves in the LMFDB*, Contemp. Math. 796 (2024), 215–242. It needs rank E1(Q) = rank E2(Q) = 1. Quadratic Chabauty finds the rational points together with some p-adic points that are not rational. The Mordell–Weil sieve (N. Bruin and M. Stoll, LMS J. Comput. Math. 13 (2010), 272–306) then rules out these extra points when it can. It works with E1 × E2 instead of the Jacobian, as in Remark 4.2 of Bianchi–Padurariu. The sieve is on by default; `sieve=False` turns it off, and `sieve_bound` (default 2000) is the bound for its auxiliary primes.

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
    (True, 0)

Here elliptic Chabauty proves that X(Q) has exactly 8 points. Quadratic Chabauty at p = 5 finds the same 8 points and 16 other 5-adic points, and the Mordell–Weil sieve rules out these 16 points. So quadratic Chabauty proves the same result. With `sieve=False`, the second list contains the 16 points.

Example with an auxiliary curve of rank 2 over a cubic field:

    sage: from chabauty_bielliptic import EllipticChabautyBielliptic
    sage: H = HyperellipticCurve(x^6 - 4*x^4 - 4*x^2 + 4)
    sage: EllipticChabautyBielliptic(H, ncpu=2).solve()
    ([(0 : -2 : 1), (0 : 2 : 1), (1 : -1 : 0), (1 : 1 : 0)], [])

One class of E1(Q)/2E1(Q) gives the curve W: Y^2 = X^3 + (−β^2 + 4β)X^2 − 4βX over K = Q(β), β^3 − 4β^2 − 4β + 4 = 0, with W(K) of rank 2. The search finds two points of W(K) with u in Q: u = ∞ and u = 0. At p = 5 Lemma 4.1 proves that each of them is the only solution in its coset modulo the kernel of reduction. Two other cosets have one 5-adic solution each, which is not a known point, and the sieve shows that it does not come from W(K). Quadratic Chabauty (here rank E1(Q) = rank E2(Q) = 1) finds the same 4 points.

How the sieve works, in short: a point of W(K) is T + a1·P1 + a2·P2, with a torsion point T and integers a1, a2. A 5-adic solution fixes (a1, a2) modulo a lattice of index about 5^25. Each auxiliary prime ℓ (inert or not) gives the condition that the point reduces modulo ℓ to a point with u in F_ℓ. This is a condition on (a1, a2) modulo another lattice. The sieve combines these conditions; when no (a1, a2) is left, the 5-adic solution is not a point of W(K).

What this version does not do yet:

- Elliptic Chabauty handles auxiliary curves of rank 0 over any number field, and of rank r < [K:Q] over fields of degree 2 or 3. The rank comes from Simon's 2-descent; when the 2-descent does not decide the rank, the class is returned as unresolved. Simon's 2-descent is random, so this can change from one run to the next: for example for y^2 = x^6 − 4x^4 − 3x^2 + 1.
- The Mordell–Weil sieve of elliptic Chabauty cannot rule out a coset that contains a point of W(K) with u in Q outside the search box (the box |a_i| ≤ `search_bound`/2 in rank 2). Such classes stay unresolved, with the number of residues that are left.
- Quadratic Chabauty needs a prime p ≥ 5 of good ordinary reduction for E1 and E2 (Sage's p-adic sigma function does not work for p = 2, 3).
- The Mordell–Weil sieve uses one prime p. It cannot always rule out a p-adic point that lies very close to a rational point, since such a point behaves like the rational point modulo almost every auxiliary prime. For example, for y^2 = x^6 + 6x^4 − 18x^2 + 81 at p = 11, 3 of the 644 extra 11-adic points (up to the automorphisms) remain, and the x-coordinate of each of them agrees with 2, 9/2 or −9/2 modulo 11^3. At p = 17, 9 points of the same kind remain. Two things help: a larger `sieve_bound` (with `sieve_bound=8000` no point remains at p = 11 and 2 points remain at p = 17; the computation takes 15 to 40 seconds), or another prime p. A rational point is never ruled out, whatever p and `sieve_bound` are. The sieve does not combine several primes p (Bianchi–Padurariu, Section 4.2).

Notes for Sage 10.10:

- Simon's 2-descent over number fields (`E.gens()`) crashes. The module loads a corrected copy of the PARI/GP function at run time; Sage itself is not changed.
- For points on hyperelliptic curves over F_p or Q_p with p ≡ 1 mod 3, `==` can say that two different points are equal: for example (2 : 2 : 1) == (4 : 2 : 1) on y^2 = x^6 - 2x^4 - 2x^2 + 1 over F_7, because 2^3 = 1 in F_7. The module compares coordinates instead.
- `padic_height`, `padic_E2` and `padic_sigma` stop with `OverflowError: Python int too large to convert to C long` when an internal modulus p^N is between 2^63 and 2^64: for example p = 23 with `prec=15` or `16`, p = 19 with `prec=16`, and p = 29 with `prec=15`. The module repeats the computation with one more digit of precision, up to five more times.
- The rings of the Monsky–Washnitzer computations (p-adic heights, Coleman integrals) are kept in a cache of Sage that does not see the precision. If you compute twice with the same curve and prime and two precisions, the second computation can stop with `TypeError: unsupported operand parent(s) for *`. The module removes these rings from the cache before each computation.
- When Sage adds two points of an elliptic curve over Q_p that have few digits, it can return the point at infinity for a point that is not zero. This happens when p divides the number of points of E modulo p: for example for E2 of y^2 = x^6 + x^2 + 1 at p = 5, which has 5 points modulo 5. Then the sieve would use a wrong residue. The module moves each p-adic point to a point on the curve with all the digits before it computes the logarithms.

Tests: `sage -t --long chabauty_bielliptic.py`.

## quadratic_chabauty_bielliptic.py

We have written a Sage class that implements Quadratic Chabauty for genus 2 bielliptic curves. Our method is based on the work and implementation of F. Bianchi, J. Balakrishnan and K. Finnerty. This class does not include the Mordell–Weil sieve; the sieve is in `chabauty_bielliptic.py`. It has the same workarounds as `chabauty_bielliptic.py` for two problems of Sage 10.10 in the p-adic computations: the `OverflowError` of the p-adic heights at some precisions, and the stale rings in the cache of the Monsky–Washnitzer computations (see the notes above). With `potential_good_primes=True` it still calls `magma_free`, which needs the internet.
