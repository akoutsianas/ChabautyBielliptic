r"""
Test ``chabauty_bielliptic.py`` on the curves of Bianchi and Padurariu.

[BP2024] determine the rational points of 354 curves
`y^2 = a_6 x^6 + a_4 x^4 + a_2 x^2 + a_0`: the rank 2 bielliptic genus 2
curves of the LMFDB for which both elliptic curves `E_1` and `E_2` have rank
`1` (two of the 354 curves are not in the LMFDB). The file
``bp_lmfdb_curves.json`` comes from their code [BPcode]. For each curve it
gives the polynomial, the three primes that [BP2024] use, and the rational
points, in weighted coordinates `(x : y : z)` with weights `(1, 3, 1)`.
[BP2024] prove that these are all the rational points.

This script picks some of the curves at random, and runs quadratic Chabauty
(``qc``) and elliptic curve Chabauty (``fw``) on each of them. Each case (one
curve and one method) runs in its own process, with a time limit. Elliptic
curve Chabauty uses the quotient `E_1`, and then `E_2` if `E_1` does not give
the whole set `X(\QQ)`. A case gets one of these results:

- ``complete``: the method proves that its points are all the rational
  points, and they are the points of [BP2024];
- ``open``: the method leaves some `p`-adic points (``qc``) or some classes
  (``fw``) that it cannot rule out; all the points that it found are points
  of [BP2024];
- ``no MW group``: elliptic curve Chabauty needs a Mordell-Weil group that
  cannot be computed (``MordellWeilError``), with both quotients;
- ``timeout``: the time limit was reached;
- ``WRONG``: a point that is not a point of [BP2024], or a complete list that
  is not the list of [BP2024]. This is a bug;
- ``ERROR``: an unexpected error. This is a bug.

The exit status is ``1`` if a case is ``WRONG`` or ``ERROR``, and ``0``
otherwise.

USAGE::

    sage --python tests/test_bp_lmfdb.py [--number 20] [--seed 1]
        [--methods qc,fw] [--timeout 600] [--jobs 1] [--ncpu 1]
        [--curves 3,17,...] [--output results.jsonl]

``--jobs`` cases run at the same time; ``--ncpu`` is the option ``ncpu`` of
elliptic curve Chabauty. ``--curves`` gives the curves (their indices in
``bp_lmfdb_curves.json``) instead of a random choice.

REFERENCES:

- [BP2024] F. Bianchi and O. Padurariu, Rational points on rank 2 genus 2
  bielliptic curves in the LMFDB, Contemp. Math. 796 (2024), 215-242.
- [BPcode] F. Bianchi and O. Padurariu, SageMath code,
  https://github.com/bianchifrancesca/QC_bielliptic (folder LMFDB).
"""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(HERE, "bp_lmfdb_curves.json")
BAD = ("WRONG", "ERROR")


def load_curves():
    with open(DATA) as f:
        return json.load(f)["curves"]


# ----------------------------------------------------------------------
# One case, in its own process
# ----------------------------------------------------------------------

def normalize(P):
    r"""
    Return the point ``P = (x : y : z)`` (weighted coordinates, weights
    ``(1, 3, 1)``) as a pair of strings: ``(x/z, y/z^3)``, or ``("oo", y/x^3)``
    at infinity.
    """
    from sage.all import QQ
    x, y, z = [QQ(c) for c in P]
    if z == 0:
        return ("oo", str(y / x**3))
    return (str(x / z), str(y / z**3))


def run_case(index, method, ncpu):
    r"""
    Run ``method`` (``"qc"`` or ``"fw"``) on the curve number ``index``, and
    return the result as a dictionary.
    """
    import warnings
    warnings.simplefilter("ignore")
    sys.path.insert(0, REPO)
    from sage.all import QQ, PolynomialRing, HyperellipticCurve
    from chabauty_bielliptic import (QuadraticChabautyBielliptic,
                                     EllipticChabautyBielliptic, MordellWeilError)
    curve = load_curves()[index]
    expected = set(normalize(P) for P in curve["points"])
    x = PolynomialRing(QQ, 'x').gen()
    a6, a4, a2, a0 = curve["coefficients"]
    H = HyperellipticCurve(a6 * x**6 + a4 * x**4 + a2 * x**2 + a0)
    attempts = []                # pairs (points or None, complete, text)
    if method == "qc":
        C = QuadraticChabautyBielliptic(H)
        points, other = C.solve()
        text = "primes used %s" % [int(p) for p in C.primes_used]
        if other:
            text += ", %s p-adic points left" % len(other)
        attempts.append((points, not other, text))
    elif method == "fw":
        for quotient in ("E1", "E2"):
            C = EllipticChabautyBielliptic(H, quotient=quotient, ncpu=ncpu)
            try:
                points, unresolved = C.solve()
            except MordellWeilError as err:
                bounds = err.bounds
                attempts.append((None, False, "%s: no MW group (%s)" % (
                    quotient, "%s <= rank <= %s" % bounds if bounds else str(err).splitlines()[0])))
                continue
            if unresolved:
                attempts.append((points, False, "%s: %s of %s classes open"
                                 % (quotient, len(unresolved), len(C.classes()))))
            else:
                attempts.append((points, True, "%s: complete" % quotient))
                break
    else:
        raise ValueError("unknown method %r" % method)
    wrong = []
    for points, complete, text in attempts:
        if points is None:
            continue
        found = set(normalize(P) for P in points)
        if found - expected:
            wrong.append("%s; points not in [BP2024]: %s" % (text, sorted(found - expected)))
        if complete and found != expected:
            wrong.append("%s; points of [BP2024] missing: %s" % (text, sorted(expected - found)))
    if wrong:
        status = "WRONG"
    elif any(complete for _, complete, _ in attempts):
        status = "complete"
    elif any(points is not None for points, _, _ in attempts):
        status = "open"
    else:
        status = "no MW group"
    return {"index": index, "polynomial": curve["polynomial"], "method": method,
            "known": len(expected), "status": status,
            "detail": "; ".join(wrong or [text for _, _, text in attempts])}


# ----------------------------------------------------------------------
# The driver
# ----------------------------------------------------------------------

def run_in_process(curve, method, args):
    r"""
    Run one case in a new process (a new process group, so that a timeout
    also stops the processes that the case started), and return its result.
    """
    cmd = [sys.executable, os.path.abspath(__file__), "--case", str(curve["index"]),
           "--method", method, "--ncpu", str(args.ncpu)]
    base = {"index": curve["index"], "polynomial": curve["polynomial"], "method": method,
            "known": len(curve["points"])}
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return dict(base, status="timeout", detail="more than %s s" % args.timeout,
                    time=time.time() - t0)
    for line in reversed(out.splitlines()):
        if line.startswith("RESULT "):
            return dict(json.loads(line[len("RESULT "):]), time=time.time() - t0)
    tail = [line for line in out.splitlines() if line.strip()][-3:]
    return dict(base, status="ERROR", detail=" | ".join(tail), time=time.time() - t0)


def main():
    parser = argparse.ArgumentParser(
        description="Test chabauty_bielliptic.py on the curves of Bianchi and Padurariu.")
    parser.add_argument("--number", type=int, default=20, help="number of random curves")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random choice")
    parser.add_argument("--methods", default="qc,fw", help="qc, fw or qc,fw")
    parser.add_argument("--timeout", type=float, default=600, help="seconds for each case")
    parser.add_argument("--jobs", type=int, default=1, help="cases at the same time")
    parser.add_argument("--ncpu", type=int, default=1, help="ncpu of elliptic curve Chabauty")
    parser.add_argument("--curves", default=None, help="indices of curves, e.g. 3,17")
    parser.add_argument("--output", default=None, help="file for the results (JSON lines)")
    parser.add_argument("--case", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--method", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.case is not None:
        try:
            result = run_case(args.case, args.method, args.ncpu)
        except Exception as err:
            import traceback
            traceback.print_exc()
            result = {"index": args.case, "method": args.method, "status": "ERROR",
                      "detail": "%s: %s" % (type(err).__name__, str(err)[:500])}
        print("RESULT " + json.dumps(result), flush=True)
        return 0

    curves = load_curves()
    if args.curves:
        chosen = [int(i) for i in args.curves.split(",")]
    else:
        chosen = sorted(random.Random(args.seed).sample(range(len(curves)), args.number))
    methods = args.methods.split(",")
    print("%s curves of %s (indices in bp_lmfdb_curves.json): %s"
          % (len(chosen), len(curves), chosen), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_in_process, curves[i], m, args)
                   for i in chosen for m in methods]
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            print("[%d/%d] curve %d, %s: %s (%.0f s) %s"
                  % (len(results), len(futures), res["index"], res["method"], res["status"],
                     res["time"], res["detail"]), flush=True)
            if args.output:
                with open(args.output, "a") as f:
                    f.write(json.dumps(res) + "\n")

    table = {(r["index"], r["method"]): r for r in results}
    print("\n%5s  %-34s %6s  %s" % ("index", "curve", "points",
                                     "  ".join("%-24s" % m for m in methods)))
    for i in chosen:
        cells = ["%-24s" % ("%s (%.0f s)" % (table[i, m]["status"], table[i, m]["time"]))
                 for m in methods]
        print("%5d  %-34s %6d  %s" % (i, "y^2 = " + curves[i]["polynomial"],
                                      len(curves[i]["points"]), "  ".join(cells)))
    print()
    for m in methods:
        counts = {}
        for r in results:
            if r["method"] == m:
                counts[r["status"]] = counts.get(r["status"], 0) + 1
        print("%s: %s" % (m, ", ".join("%s %s" % (n, s) for s, n in sorted(counts.items()))))
    bad = [r for r in results if r["status"] in BAD]
    for r in bad:
        print("%s: curve %d, %s: %s" % (r["status"], r["index"], r["method"], r["detail"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
