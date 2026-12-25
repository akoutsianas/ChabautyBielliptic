# ChabautyBielliptic

Sage code that computes the rational points on a genus 2 bielliptic curve

    X: y^2 = a6*x^6 + a4*x^4 + a2*x^2 + a0,    a0, a2, a4, a6 integers.

## chabauty_bielliptic.py

The class `ChabautyBielliptic` implements two methods. You choose one with the argument `method`:

- `method="elliptic_curve_chabauty"` gives an `EllipticChabautyBielliptic` object. It uses elliptic curve Chabauty, as in E. V. Flynn and J. L. Wetherell, *Finding rational points on bielliptic genus 2 curves*, Manuscripta Math. 100 (1999), 519–533. Each rational point of X gives a point with rational u on an auxiliary elliptic curve W over a number field K. When W(K) has rank 1, the points are found with Strassmann's theorem. When W(K) has rank r < [K:Q] (for example rank 2 over a cubic field), or when Strassmann's theorem is not enough, the module uses Lemma 4.1 of N. Bruin, *Chabauty methods using elliptic curves*, J. Reine Angew. Math. 562 (2003), 27–49, at several inert primes p, and then the Mordell–Weil sieve of M. Mourão, *Extending elliptic curve Chabauty to higher genus curves*, Manuscripta Math. 143 (2014), 355–377, Theorem 4.1. The option `ncpu` (default 1) is the number of processes. First the Mordell–Weil groups of the auxiliary curves are computed for all the classes of E(Q)/2E(Q) at the same time, one process for each class: Simon's 2-descent is the slowest part of most classes (for y^2 = x^6 − 4x^4 − 4x^2 + 4 it takes 10 of the 20 seconds), and one 2-descent cannot be shared between processes. Then the classes are done one after the other, and each of them uses all the processes: several primes p are analysed at the same time, the auxiliary primes of the sieve are set up in parallel, and each coset is sieved in its own process. So a class that needs the sieve still gets all the processes. The result does not depend on `ncpu`: each 2-descent gets its own random seed, made from Sage's random seed and the class.
- `method="quadratic_chabauty"` gives a `QuadraticChabautyBielliptic` object. It uses quadratic Chabauty, as in F. Bianchi and O. Padurariu, *Rational points on rank 2 genus 2 bielliptic curves in the LMFDB*, Contemp. Math. 796 (2024), 215–242. It needs rank E1(Q) = rank E2(Q) = 1. Quadratic Chabauty finds the rational points together with some p-adic points that are not rational. The Mordell–Weil sieve (N. Bruin and M. Stoll, LMS J. Comput. Math. 13 (2010), 272–306) then rules out these extra points when it can. It works with E1 × E2 instead of the Jacobian, as in Remark 4.2 of Bianchi–Padurariu. The sieve is on by default; `sieve=False` turns it off, and `sieve_bound` (default 2000) is the bound for its auxiliary primes. The argument `p` is a prime, a list of primes, or `None` (default) for the three smallest primes p ≥ 5 of good ordinary reduction for E1 and E2. Quadratic Chabauty runs at the first prime. If the sieve leaves points, `solve()` uses the next prime, and combines the primes as in Section 4.2 of Bianchi–Padurariu (see below).

You can also create the two subclasses directly.

`solve()` returns two lists. The first list contains rational points of X. If the second list is empty, the first list is the whole set X(Q).

Both methods need Mordell–Weil groups: elliptic Chabauty needs E_i(Q)/2E_i(Q) and generators of the auxiliary curves W(K), and quadratic Chabauty needs generators of E1(Q) and E2(Q). When such a group cannot be computed (for example when Simon's 2-descent only gives 1 ≤ rank W(K) ≤ 2), `solve()` stops with a `MordellWeilError`. Its message names the curve, gives the bounds for the rank, and says what you can do: give generators with the option `generators`, try `quotient="E2"`, or use quadratic Chabauty when rank E1(Q) = rank E2(Q) = 1.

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

Two retries make the sieve of elliptic Chabauty more robust:

- A point of W(K) with u in Q may lie outside the search box. Then the sieve cannot rule out its coset, and the classes (a1, a2) that are left contain it. For each class left, the module takes the shortest vector (a1, a2) of the class (with LLL) and checks if T + a1·P1 + a2·P2 has u in Q. If it does, the point is added to the known points and the computation starts again. For example, for y^2 = x^6 + x^2 + 1 with `search_bound=1`, the point 2P with u = 1/4 is outside the box |a| ≤ 1, and the sieve finds it.
- The sieve starts at one prime p (the base prime), the one with the fewest open cosets. If the sieve fails there, it starts again at each of the other primes of Lemma 4.1. In theory every base prime gives the same answer, but the sieve chooses its auxiliary primes step by step, starting from the base prime, and stops after a bounded number of classes, so another base prime can succeed.

Example with several primes in quadratic Chabauty:

    sage: from chabauty_bielliptic import QuadraticChabautyBielliptic
    sage: C = QuadraticChabautyBielliptic(HyperellipticCurve(14*x^6 + 10*x^4 + 3*x^2 - 2), prec=15)
    sage: C.solve()
    ([(-1 : -5 : 1), (-1 : 5 : 1), (1 : -5 : 1), (1 : 5 : 1)], [])
    sage: C.primes_used
    [13, 29, 31]

No prime is enough by itself here: up to the automorphisms, the sieve leaves 15 points at p = 13, 6 at p = 29 and 7 at p = 31. A rational point that was not found would be close to a point left at p = 13 and to a point left at p = 29. Every element ω of Ω is a sum of rational multiples r_q·log q over the bad primes q, and the numbers r_q (the label of ω) do not depend on p; a rational point has the same label at every prime. Only 4 of the 360 pairs of points have a common label. For each of them, the sieve joins the congruences for n1, n2 modulo powers of 13 and of 29 (Chinese remainder theorem), and uses the reduction of each point modulo its own prime; it rules out 3 of the 4 pairs. No point left at p = 31 has a common label with the last pair, so X(Q) has exactly the 4 points. This takes about a minute. For y^2 = 3x^6 + 4x^4 + 4x^2 + 52 the sieve leaves 44 points at p = 11 and none at p = 19, so two primes are enough.

What this version does not do yet:

- Elliptic Chabauty handles auxiliary curves of rank 0 over any number field, and of rank r < [K:Q] over fields of degree 2 or 3. The rank comes from Simon's 2-descent; when the 2-descent does not decide the rank, `solve()` stops with a `MordellWeilError` (see above). Simon's 2-descent is random, so this can change from one run to the next: for example for y^2 = x^6 − 4x^4 − 3x^2 + 1. (Sage starts each session with a new random seed; `set_random_seed(n)` before `solve()` makes the result reproducible.)
- In elliptic Chabauty, the auxiliary curve of a class is Y^2 = X^3 + g2·X^2 + g1·g3·X with g3 = A6·δ, where A6 is a6 (for E1) or a0 (for E2). When A6 has a square factor s^2, the model with g3 = (A6/s^2)·δ is isomorphic and smaller, and Simon's 2-descent can be much faster on it: for curve 130 of the test below, 53 seconds instead of more than ten minutes. The module does not use this smaller model yet.
- In elliptic Chabauty, a point of W(K) with u in Q that is very far outside the search box (|a_i| more than ten times the box) is not found among the classes left by the sieve, and its class stays unresolved.
- Quadratic Chabauty needs primes p ≥ 5 of good ordinary reduction for E1 and E2 (Sage's p-adic sigma function does not work for p = 2, 3).
- With one prime p, the sieve of quadratic Chabauty cannot always rule out a p-adic point that lies very close to a rational point, since such a point behaves like the rational point modulo almost every auxiliary prime. For example, for y^2 = x^6 + 6x^4 − 18x^2 + 81 at p = 11, 3 of the 644 extra 11-adic points (up to the automorphisms) remain, and the x-coordinate of each of them agrees with 2, 9/2 or −9/2 modulo 11^3. At p = 17, 9 points of the same kind remain. With the default `p=None`, `solve()` combines p = 11 and p = 17, and no point is left. When all the primes leave points, more primes (`p=[...]`) or a larger `sieve_bound` may help. A rational point is never ruled out, whatever the primes and `sieve_bound` are.
- Only curves over Q.

Notes for Sage 10.10:

- Simon's 2-descent over number fields (`E.gens()`) crashes. The module loads a corrected copy of the PARI/GP function at run time; Sage itself is not changed.
- For points on hyperelliptic curves over F_p or Q_p with p ≡ 1 mod 3, `==` can say that two different points are equal: for example (2 : 2 : 1) == (4 : 2 : 1) on y^2 = x^6 - 2x^4 - 2x^2 + 1 over F_7, because 2^3 = 1 in F_7. The module compares coordinates instead.
- `padic_height`, `padic_E2` and `padic_sigma` stop with `OverflowError: Python int too large to convert to C long` when an internal modulus p^N is between 2^63 and 2^64: for example p = 23 with `prec=15` or `16`, p = 19 with `prec=16`, and p = 29 with `prec=15`. The module repeats the computation with one more digit of precision, up to five more times.
- The rings of the Monsky–Washnitzer computations (p-adic heights, Coleman integrals) are kept in a cache of Sage that does not see the precision. If you compute twice with the same curve and prime and two precisions, the second computation can stop with `TypeError: unsupported operand parent(s) for *`. The module removes these rings from the cache before each computation.
- `E.saturation(points)` for an elliptic curve over a number field needs a lower bound λ for the canonical height of the points of infinite order. On a model that is not minimal, Sage's computation of λ can take more than ten minutes (for the auxiliary curves of y^2 = x^6 − 11x^4 + 35x^2 − 9 and y^2 = x^6 − 18x^4 + 89x^2 − 56 over cubic fields), or stop with `ValueError: No point with x-coordinate nan` (for an auxiliary curve of y^2 = 39x^6 − 180x^4 + 251x^2 − 94 over Q(√3)). Whether points are saturated does not depend on the model, so the module saturates the points on a global minimal model, where λ takes a few seconds, and moves them back. Sage also bounds the index by sqrt(Reg/λ^n) for n points; the correct bound is sqrt(γ_n^n·Reg/λ^n), with the Hermite constant γ_n (γ_2^2 = 4/3), so the module gives Sage this bound. If the saturation fails, the Mordell–Weil group counts as unknown (see `MordellWeilError` above); points that are not known to be saturated are never used.
- When Sage adds two points of an elliptic curve over Q_p that have few digits, it can return the point at infinity for a point that is not zero. This happens when p divides the number of points of E modulo p: for example for E2 of y^2 = x^6 + x^2 + 1 at p = 5, which has 5 points modulo 5. Then the sieve would use a wrong residue. The module moves each p-adic point to a point on the curve with all the digits before it computes the logarithms.

Tests: `sage -t --long chabauty_bielliptic.py`.

### Test on the curves of Bianchi–Padurariu

Bianchi and Padurariu determine X(Q) for 354 curves y^2 = a6x^6 + a4x^4 + a2x^2 + a0: the rank 2 bielliptic genus 2 curves of the LMFDB with rank E1(Q) = rank E2(Q) = 1 (two of the 354 curves are not in the LMFDB). The file `tests/bp_lmfdb_curves.json` contains their models and their rational points, taken from their code (https://github.com/bianchifrancesca/QC_bielliptic, folder LMFDB). The script `tests/test_bp_lmfdb.py` picks curves at random and runs both methods on each of them. Each curve and method runs in its own process, with a limit of 10 minutes. Elliptic Chabauty uses the quotient E1, and then E2 if E1 is not enough. The script compares the results with the lists of Bianchi–Padurariu. A point that is not in their list, or a list that the module calls complete but that is not their list, is reported as WRONG; this would be a bug, and the exit status is then 1.

    sage --python tests/test_bp_lmfdb.py --number 20 --seed 1 --jobs 2
    sage --python tests/test_bp_lmfdb.py --curves 1,14,32,48,60,68,107,130,136,194

Results for the first 10 of the 20 random curves of seed 1. The machine was busy with other work, so the times are longer than usual.

| curve | equation | #X(Q) | quadratic Chabauty | elliptic Chabauty |
|---|---|---|---|---|
| 1 | y^2 = x^6 − 11x^4 + 35x^2 − 9 | 14 | complete, p = 5 (17 s) | complete (105 s) |
| 14 | y^2 = x^6 + 8x^4 + 12x^2 + 4 | 8 | complete, p = 5 (20 s) | complete (14 s) |
| 32 | y^2 = 3x^6 + 20x^4 + 31x^2 + 10 | 8 | complete, p = 7 (24 s) | open (21 s) |
| 48 | y^2 = x^6 − 18x^4 + 89x^2 − 56 | 10 | complete, p = 5 (20 s) | complete (44 s) |
| 60 | y^2 = 4x^6 + 16x^4 + 19x^2 + 7 | 6 | complete, p = 11 (16 s) | complete (12 s) |
| 68 | y^2 = −3x^6 + 30x^4 − 91x^2 + 80 | 8 | complete, p = 7 (20 s) | complete (34 s) |
| 107 | y^2 = 39x^6 − 180x^4 + 251x^2 − 94 | 8 | complete, p = 5 and 7 (68 s) | open (126 s) |
| 130 | y^2 = x^6 + 10x^4 + 29x^2 + 16 | 4 | complete, p = 5 (16 s) | timeout |
| 136 | y^2 = x^6 + 16x^4 − 16x^2 + 4 | 8 | complete, p = 13 (19 s) | no MW group (500 s) |
| 194 | y^2 = x^6 − 8x^2 − 4 | 2 | complete, p = 5 (16 s) | complete (19 s) |

No result disagrees with Bianchi–Padurariu.

- Quadratic Chabauty proves X(Q) for all 10 curves. One prime is enough for 9 of them; curve 107 needs p = 5 and p = 7.
- Elliptic Chabauty proves X(Q) for 6 curves: 1, 14, 48, 60, 68 and 194.
- Curves 32 and 107: with both quotients, one class stays open, because all its auxiliary curves have rank at least the degree of their field. This is the known limit of the method. For example, for curve 32 and E1 the open class is the class of (3 : −24 : 1); its auxiliary curves have rank 2 over Q and rank 2 over the quadratic field Q(β), β^2 + 15β + 18 = 0.
- Curve 136: with both quotients, the 2-descent does not decide the rank of an auxiliary curve (1 ≤ rank ≤ 3 with E1, 0 ≤ rank ≤ 3 with E2), so `solve()` stops with a `MordellWeilError`.
- Curve 130: with E1, `solve()` stops after 7 seconds with a `MordellWeilError` (0 ≤ rank ≤ 1). With E2, Simon's 2-descent on the first auxiliary curve, Y^2 = X^3 + 16(β + 29)X^2 + 256(β^2 + 29β + 160)X over a cubic field, does not finish in 10 minutes. Here a0 = 16 = 4^2, and X = 16X' gives the smaller model Y'^2 = X'^3 + (β + 29)X'^2 + (β^2 + 29β + 160)X'. On it, the same 2-descent takes 53 seconds and proves that the rank is 1. The module does not use such smaller models yet (see the list above).

The test found two problems in Sage's saturation of points over number fields, which are now worked around (see the notes for Sage 10.10 above). Before that, elliptic Chabauty stopped with an error on curve 107 and took more than 10 minutes on curves 1 and 48.

## quadratic_chabauty_bielliptic.py

We have written a Sage class that implements Quadratic Chabauty for genus 2 bielliptic curves. Our method is based on the work and implementation of F. Bianchi, J. Balakrishnan and K. Finnerty. This class does not include the Mordell–Weil sieve; the sieve is in `chabauty_bielliptic.py`. It has the same workarounds as `chabauty_bielliptic.py` for two problems of Sage 10.10 in the p-adic computations: the `OverflowError` of the p-adic heights at some precisions, and the stale rings in the cache of the Monsky–Washnitzer computations (see the notes above). With `potential_good_primes=True` it still calls `magma_free`, which needs the internet.
