#!/usr/bin/env python3
"""Exact sign certificates for the Weyl derivative bounds.

All computations use integers, fractions and rational functions.  The
moment polynomials are derived at runtime.  The section and equation
numbers refer to the accompanying paper.  Requires Python 3.8 or newer.
"""

from fractions import Fraction as Q
from functools import lru_cache, reduce
from math import comb, factorial, gcd, prod

if not __debug__:
    raise SystemExit("Run without -O.")


def rising(x, m):
    return prod((x + i for i in range(m)), start=Q(1))


def coeffs(v):
    # q_j(A) applied to (c-zeta)^(-3). Key (l,b) means
    # (c^2-1)^l c^b / (c-zeta)^(3+2l+b).
    p, old = {(0, 0): Q(1)}, {}
    for j in range(7):
        yield p
        out = {}

        def inc(l, b, x):
            out[l, b] = out.get((l, b), 0) + x

        for (l, b), w in p.items():
            a = 3 + 2 * l + b
            inc(l + 1, b, w * a * (a + 1))
            inc(l, b + 1, w * a * (2 * v + 2 - 2 * a))
            inc(l, b, w * ((a - 2) * (a - 2 * v - 1) - (2 * v - 2 - 2 * j * (j + 2))))
        for (l, b), w in old.items():
            inc(l, b, w * j * (v + j + 1))
        old, p = p, {e: x / ((j + 2) * (v - j - 1)) for e, x in out.items() if x}


def summand(v, j, f):
    # Coefficients in the falling/rising factorial basis of q(k).
    weights = {}
    for (l, b), w in f.items():
        M = 5 + 2 * l + b
        for h in range(M // 2 + 1):
            r = 2 + l + b - h
            z = (
                w
                * (-1) ** (l + h)
                * 2 ** (M - 2 * h)
                / (factorial(h) * factorial(M - 2 * h))
            )
            for u in range(r + 1):
                key = l + u, r - u
                weights[key] = weights.get(key, 0) + z * (-1) ** u * comb(r, u)
    scale = Q(16 * (2 * v + 3) * rising(v - 2, 4), rising(2 * v, 4) * (v - 1))
    for k in range(1, 3 * j + 7):
        den = rising(k + 2 - v, j + 2)
        val = 0
        for (a, b), z in weights.items():
            if k <= a or not z:
                continue
            val += (
                z
                * rising(k - a, a)
                * rising(Q(2 * k + 1, 2), 2 + b)
                * den
                / (v - 1 - k - b)
            )
        yield scale * val * (v - 1 - k) / (2 * k + 1)


def differences(values):
    while values:
        yield values[0]
        values = [b - a for a, b in zip(values, values[1:])]


def interpolate(X, Y):
    # Divided differences, then convert to increasing monomials.
    a = list(Y)
    for r in range(1, len(a)):
        for i in reversed(range(r, len(a))):
            a[i] = Q(a[i] - a[i - 1], X[i] - X[i - r])
    b = [a[-1]]
    for i in reversed(range(len(a) - 1)):
        b = [x - X[i] * y for x, y in zip([a[i]] + b, b + [0])]
    return b


def vden(v, j):
    return (
        (2 * v - 1)
        * rising(2 * v, 4)
        * rising(v - j, j)
        * (v - 1)
        * rising(v - j - 3, j + 2)
    )


def spectral_den(v, N, j):
    return prod((v - i) ** 2 - N**2 for i in range(1, j + 3))


def derive():
    """Interpolate the cleared moments (21) after checking (20)."""
    tables = [[] for _ in range(7)]
    samples = list(range(40, 81))
    for v in samples:
        for j, f in enumerate(coeffs(v)):
            val = list(summand(v, j, f))
            diff = list(differences(val))
            assert not any(diff[j + 2 :])
            H0 = (
                Q(v - 1, 2 * v - 1)
                * Q(rising(v + 2, j), rising(v - 2 - j, j))
                * (1 + Q(v + 2 + j, v - 3 - j))
            )
            row = []
            for N in range(1, j + 4):
                x, w = H0, Q(1)
                for k in range(1, N):
                    w *= Q(k * k - N * N, (k + 1 - v) * (k + v))
                    x += w * val[k - 1] / rising(k + 2 - v, j + 2)
                row.append(x * vden(v, j) * spectral_den(v, N, j))
            tables[j].append(interpolate([i * i for i in range(1, j + 4)], row))
    res = []
    for j, table in enumerate(tables):
        block = [interpolate(samples, col) for col in zip(*table)]
        for i, r in enumerate(block):
            assert not any(r[4 * j + 13 - 2 * i :])
            while r and not r[-1]:
                r.pop()
        res.append(block)
    return res


def evaluate(p, x):
    a = 0
    for b in reversed(p):
        a = a * x + b
    return a


def moments(n, N, K):
    v = n * Q(1, 2)
    return [
        evaluate([evaluate(p, v) for p in block], N * N)
        / (vden(v, j) * spectral_den(v, N, j))
        for j, block in enumerate(TABLE[: K + 1])
    ]


# Rational functions in one variable. Integer polynomials, low term first.
def trim(f):
    while f and not f[-1]:
        f.pop()
    return tuple(f)


def plus(f, g):
    if len(f) < len(g):
        f, g = g, f
    h = list(f)
    for i, a in enumerate(g):
        h[i] += a
    return trim(h)


def times(f, g):
    if not f or not g:
        return ()
    h = [0] * (len(f) + len(g) - 1)
    for i, a in enumerate(f):
        for j, b in enumerate(g):
            h[i + j] += a * b
    return tuple(h)


def primitive(f):
    if not f:
        return ()
    d = reduce(gcd, f, 0)
    if f[-1] < 0:
        d = -d
    return tuple(x // d for x in f)


def pgcd(f, g):
    a, b = primitive(f), primitive(g)
    if a == b:
        return a
    # Trial cancellation by balanced base expansion. An exact division
    # on both sides is the certificate. No maximality is required.
    if min(len(a), len(b)) >= 5:
        bits = max(abs(x).bit_length() for x in a + b) + 12
        base = 1 << bits
        t = gcd(evaluate(a, base), evaluate(b, base))
        coeff = []
        while t:
            x = t % base
            if x >= base // 2:
                x -= base
            coeff.append(x)
            t = (t - x) // base
        z = primitive(tuple(coeff))
        if len(z) == 1:
            return (1,)
        if z:
            try:
                exact(a, z)
                exact(b, z)
            except AssertionError:
                pass
            else:
                return z
    while b:
        if len(b) == 1:
            return (1,)
        while len(a) >= len(b):
            c, d = a[-1], b[-1]
            t = gcd(c, d)
            a = plus(
                tuple(x * (d // t) for x in a),
                (0,) * (len(a) - len(b)) + tuple(-x * (c // t) for x in b),
            )
        a, b = b, primitive(a)
    return a


def exact(f, g):
    if g == (1,):
        return f
    q = [0] * (len(f) - len(g) + 1)
    r = list(f)
    for j in reversed(range(len(q))):
        a, b = divmod(r[j + len(g) - 1], g[-1])
        assert b == 0
        q[j] = a
        for i, x in enumerate(g):
            r[i + j] -= a * x
    assert not any(r)
    return tuple(q)


def rat(x):
    if isinstance(x, R):
        return x
    return R((x.numerator,) if x else (), (x.denominator,))


class R:
    """Rational function in one indeterminate, stored as two integer polynomials."""

    def __init__(self, p, q=(1,)):
        assert q and q[-1]
        if not p:
            self.p, self.q = (), (1,)
            return
        if len(p) > 1 and len(q) > 1:
            g = pgcd(p, q)
            p, q = exact(p, g), exact(q, g)
        d = reduce(gcd, p + q, 0) * (1 if q[-1] > 0 else -1)
        self.p = tuple(x // d for x in p)
        self.q = tuple(x // d for x in q)

    def __neg__(self):
        return R(tuple(-x for x in self.p), self.q)

    def __add__(self, b):
        b = rat(b)
        if self.q == b.q:
            return R(plus(self.p, b.p), self.q)
        return R(plus(times(self.p, b.q), times(b.p, self.q)), times(self.q, b.q))

    __radd__ = __add__

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return (-self) + b

    def __mul__(self, b):
        b = rat(b)
        return R(times(self.p, b.p), times(self.q, b.q))

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = rat(b)
        return R(times(self.p, b.q), times(self.q, b.p))

    def __rtruediv__(self, b):
        return rat(b) / self

    def __pow__(self, e):
        assert e >= 0
        return prod([self] * e, start=rat(1))

    def __bool__(self):
        return bool(self.p)


X = R((0, 1))


def projected_column(n, k, s, j):
    """Unit leading coefficient in the radial basis before lowering k."""
    x = [Q(0)] * j + [Q(1)]
    if s:

        def up(i):
            return (i + k) * (n - 2 * i - 2) * Q(1, 2)

        y = up(j)
        for i in reversed(range(j)):
            a = (i + 1) * (n + 2 * k + 2 * i) * Q(1, 2)
            y = a * y / up(i + 1) if s == 2 else 0
            x[i] = (y + a * x[i + 1]) / up(i)
    return x


def projection_factor(n, k, s, j):
    """Unsquared factor in (15), after dividing out the angular constant."""
    d = k + s + 2 * j
    if s == 0:
        return Q(1)
    if s == 1:
        return d / ((j + k) * (n - 2 * j - 2))
    assert s == 2
    kappa = k * (k + n - 2)
    return (d * d - kappa / (n - 1)) / (
        (j + k) * (j + k + 1) * (n - 2 * j - 2) * (n - 2 * j - 4)
    )


def projection_controls():
    """Substitute (13) into the uncompressed projection equations over Q(n)."""
    n = X
    v = n / 2

    def apply(k, f, shift):
        # Direct tridiagonal action of A_k + shift from (12).
        out = [0] * (len(f) + 1)
        for i, c in enumerate(f):
            if i:
                out[i - 1] -= c * i * (v + k + i - 1)
            out[i] += c * (k * (v - 1) - 2 * i * (i + k) + shift)
            out[i + 1] += c * (i + k) * (v - i - 1)
        return out

    for s in (1, 2):
        for k in range(2, 9 - s):
            for j in range(1 + (8 - k - s) // 2):
                d = k + s + 2 * j
                profile = projected_column(n, k, s, j)
                assert not (profile[j] - 1)
                lhs = apply(k, profile, 0)
                if s == 2:
                    lhs = apply(k, lhs, n - 2)
                factor = projection_factor(n, k, s, j)
                # Right hand side after canceling -M or kappa*B.
                # The polynomial is X^j (1+X)^s / 2^s times the source.
                source = d if s == 1 else d * d - k * (k + n - 2) / (n - 1)
                rhs = [0] * j + [source * Q(comb(s, i), 2**s) for i in range(s + 1)]
                assert len(lhs) == len(rhs)
                assert all(not (factor * a - b) for a, b in zip(lhs, rhs))
    print("PASS vector and scalar projection equations over Q(n)")


def matrix(n, ms, D, k, s):
    """Form (14) using the full operator before truncating in degree."""

    def abc(j):
        return (
            -j * (n + 2 * j + 2) * Q(1, 2),
            n - 2 - 2 * j * (j + 2),
            (j + 2) * (n - 2 * j - 2) * Q(1, 2),
        )

    @lru_cache(None)
    def pair(i, j):
        if i < 0 or j < 0:
            return 0
        if not i:
            return ms[j]
        a, b, c = abc(i - 1)
        u, v, w = abc(j)
        return (
            u * pair(i - 1, j - 1)
            + (v - b) * pair(i - 1, j)
            + w * pair(i - 1, j + 1)
            - a * pair(i - 2, j)
        ) / c

    def column(j):
        x = projected_column(n, k, s, j)
        for r in reversed(range(2, k)):
            for i in reversed(range(j + 1)):
                x[i] = -(x[i] + ((i + 1) * x[i + 1] if i < j else 0)) / (i + r)
        return x

    def image(x):
        for shift in [0, 2 - n][:s] + [r * (r + n - 1) for r in range(2, k)]:
            y = [0] * (len(x) + 1)
            for i, c in enumerate(x):
                a, b, d = abc(i)
                if i:
                    y[i - 1] += a * c
                y[i] += (b - shift) * c
                y[i + 1] += d * c
            x = y
        return x

    C = [column(j) for j in range(1 + (D - k - s) // 2)]
    I = [image(x) for x in C]
    A = [
        [
            (k + s + i + j)
            * sum(x * y * pair(h, l) for h, x in enumerate(u) for l, y in enumerate(v))
            for j, v in enumerate(I)
        ]
        for i, u in enumerate(C)
    ]
    assert all(not (A[i][j] - A[j][i]) for i in range(len(A)) for j in range(i))
    return A


def pivots(A):
    a = [r[:] for r in A]
    for i, row in enumerate(a):
        yield row[i]
        for j in range(i + 1, len(a)):
            w = a[j][i] / row[i]
            for h in range(i + 1, len(a)):
                a[j][h] -= w * row[h]


def weight(n, m, j):
    a, b = Q(1, 2), (n + 3) * Q(1, 2)
    norm = (
        rising(a, j)
        * rising(b, j)
        * factorial(j)
        / (rising(a + b, 2 * j) * rising(a + b + j - 1, j))
    )
    return (
        norm * comb(m, j) ** 2 * (rising(b + j, m - j) / rising(a + b + 2 * j, m - j)) ** 2
    )


def residual(n, D, P):
    m = D // 2 - 1
    return sum(weight(n, m, j) * P[2 + 2 * j, 0, m - j] for j in range(m + 1))


def other_types(n, D, P):
    # Three test harmonics suffice. Divide all pairings by E(sin^(D+2)).
    m = D // 2
    H = n + D - 1
    e = Q(2 * (D - 2), D)
    t = P[2, 0, m - 1]
    v = P[3, 1, m - 2] * projection_factor(n, 3, 1, m - 2) ** 2
    z = P[2, 2, m - 2] * projection_factor(n, 2, 2, m - 2) ** 2
    vnorm = 4 * (n - 1) * (n + 1) / n
    yield (4 * t * (n + 2) + e**2 * v * (n + 4)) / vnorm
    scale = 2 * (D - 2) * (n + D) / ((D * D - 2) * n - D * D)
    rows = [
        (t * n * (n - 3) * (n + 2) / (3 * (n - 2) * (n - 1) * (n + 1)), -m * (n + 1) / H),
        (v * e**2 * (n + 4) / (8 * (n + 1)), m * (n - 1) / H),
        (
            z * scale**2 * (n + 2) / (2 * (n - 2) * (n + 1) ** 2),
            m * (n**3 - 3 * n * n + n - 1) / H,
        ),
    ]
    a, b, c = [sum(x * y**j for x, y in rows) for j in range(3)]
    yield a
    yield a * c - b * b


# Intervals indexed by h=n-2N. Each start N is inclusive. A minus
# indicates the exceptional endpoint, where the axial sign is positive.
SMALL = {
    17: [(18, -8), (19, 8), (42, -6), (59, 6)],
    18: [(9, 8), (18, -6), (20, 6)],
    19: [(6, 8), (11, -6), (12, 6)],
    20: [(4, 8), (9, 6)],
    21: [(3, 8), (7, 6)],
    22: [(3, 8), (5, -6), (6, 6)],
    23: [(3, 8), (4, -6), (5, 6)],
    24: [(3, 8), (4, 6)],
}
CUTS = [
    (474, None),
    (84, 111),
    (49, 56),
    (35, 39),
    (28, 30),
    (23, 25),
    (20, 21),
    (18, 19),
    (16, 16),
    (14, 15),
    (12, 13),
    (11, 12),
    (10, 11),
    (9, 10),
    (8, 9),
    (7, 8),
    (7, 7),
    (6, 6),
    (5, 5),
    (4, 5),
    (4, 4),
    (3, 4),
]


def intervals(d):
    if d < 25:
        r = SMALL[d]
    else:
        a, b = CUTS[d - 25]
        r = [(3, 6)] if a > 3 else []
        if b != a:
            r.append((a, -4))
        if b is not None:
            r.append((b, 4))
    for i, (lo, code) in enumerate(r):
        yield lo, (r[i + 1][0] - 1 if i + 1 < len(r) else None), code


def translate(p, a):
    out = ()
    for c in reversed(p):
        out = plus(times(out, (a, 1)), (c,) if c else ())
    return out


def positive(p, lo, hi):
    assert p and evaluate(p, lo) > 0, (lo, hi, len(p))
    if hi is not None:
        assert evaluate(p, hi) > 0
    if lo == hi:
        return
    a = translate(p, lo)
    if min(a) >= 0:
        return
    if hi is None:
        mid = 2 * lo
    else:
        # (1+t)^d p((lo+hi*t)/(1+t)).
        m = len(a) - 1
        if all(
            sum(a[i] * (hi - lo) ** i * comb(m - i, j - i) for i in range(j + 1)) >= 0
            for j in range(m + 1)
        ):
            return
        mid = (lo + hi) // 2
    positive(p, lo, mid)
    positive(p, mid + 1, hi)


def sign(f, lo, hi, want):
    b = 1 if evaluate(f.q, lo) > 0 else -1
    positive(tuple(b * c for c in f.q), lo, hi)
    positive(tuple(b * want * c for c in f.p), lo, hi)


def strip():
    """Check the signed thresholds for every order at fixed offsets 17 to 46."""
    count = pieces = 0
    for d in range(17, 47):
        n = 2 * X + d
        entries = list(intervals(d))
        pieces += len(entries)
        assert entries[0][0] == {17: 18, 18: 9, 19: 6, 20: 4}.get(d, 3)
        assert entries[-1][1] is None
        assert all(u[1] + 1 == v[0] for u, v in zip(entries, entries[1:]))
        D = max(abs(r[2]) for r in entries)
        ms = moments(n, X, D - 2)
        P = {
            (k, s, j): p
            for s in range(3)
            for k in range(2, D + 1 - s)
            for j, p in enumerate(pivots(matrix(n, ms, D, k, s)))
        }
        S = {}
        for lo, hi, code in entries:
            D = abs(code)
            assert D in (4, 6, 8) and 2 * D < d and (hi is None or lo <= hi)
            for (k, s, j), p in P.items():
                if k + s + 2 * j <= D:
                    sign(p, lo, hi, -1 if (k, s, j) == (2, 0, D // 2 - 1) else 1)
                    count += 1
            if D not in S:
                S[D] = residual(n, D, P)
            sign(S[D], lo, hi, -1 if code > 0 else 1)
            if code < 0:
                for p in other_types(n, D, P):
                    sign(p, lo, hi, 1)
    assert pieces == 81 and count == 1245
    print("PASS infinite order strips, pivot signs", count)


def tail():
    # N=3+X, n=2N+47+Y. Clear by L=(v-1)*vden(v,2)*spectral_den(v,N,2).
    # Interpolate in Y over Q[X], below an a priori total degree bound.
    samples = []
    for y in range(49):
        N = X + 3
        n = 2 * N + 47 + y
        v = n * Q(1, 2)
        ms = moments(n, N, 2)
        L = (v - 1) * vden(v, 2) * spectral_den(v, N, 2)
        (a, b), (_, c) = matrix(n, ms, 4, 2, 0)
        e = matrix(n, ms, 4, 4, 0)[0][0]
        f = ((b * b - a * c) * (n + 3) * (n + 6) - 2 * a * e) * L**2
        assert len(f.q) == 1 and len(f.p) <= 49
        samples.append([Q(t, f.q[0]) for t in f.p] + [0] * (49 - len(f.p)))
    rows = [list(differences(col)) for col in zip(*samples)]
    assert rows[0][0] > 0
    assert all(
        x >= 0 and (i + j <= 48 or not x)
        for i, row in enumerate(rows)
        for j, x in enumerate(row)
    )
    print("PASS bivariate tail N>=3, n>=2N+47")


def angular_controls():
    # Integrate the five test fields of Section 5 directly over latitude.
    n = X
    p, q = n - 1, n - 2
    K, B = 2 * p, (p - 2) * (p + 1) / q
    M = 2 * (n + 2)
    kap, be = 2 * n, q * (n + 1) / p

    @lru_cache(None)
    def mon(i, j=0):
        # E[(sin^2)^i (cos^2)^j]
        return rising(p / 2, i) * rising(Q(1, 2), j) / rising(n / 2, i + j)

    def avg(i, f):
        # f is quadratic or lower in x=cos^2.
        a, b, c = f(0), f(1), f(-1)
        return (
            a * mon(i) + (b - c) * Q(1, 2) * mon(i, 1) + ((b + c) * Q(1, 2) - a) * mon(i, 2)
        )

    def g(x):
        return ((n * x - 1) / 2 - 1 / q) / B

    def h(x):
        return (n * x - 1) / K

    def E(x):
        return 4 * x - 2 + kap * (1 - x) / p

    assert not (avg(1, lambda x: 2 + 2 * n * x) - 4 * (n - 1) * (n + 1) / (n * (n + 2)))
    assert not (2 * M * mon(2, 1) - 4 * (n - 1) * (n + 1) / (n * (n + 4)))
    assert not (
        avg(0, lambda x: p / q + K * x / 2 + K * B * g(x) ** 2)
        - 3 * (n - 2) * (n - 1) * (n + 1) / (n * (n - 3) * (n + 2))
    )
    assert not (2 * M * avg(1, lambda x: x + K * h(x) ** 2) - 8 * (n + 1) / (n + 4))
    assert not (kap * be * mon(2) - 2 * (n - 2) * (n + 1) ** 2 / (n + 2))

    for D in (4, 6, 8):
        m = D // 2
        H = n + D - 1
        e = Q(2 * (D - 2), D)
        c = mon(m + 1)
        assert not (-2 * avg(m + 1, lambda x: 2 * x - 1 + M * x / D) - e * c)
        assert not (
            avg(m, lambda x: x + K * x / 2 + 1 / q + K * B * g(x) / 2) + m * (n + 1) * c / H
        )
        assert not (avg(m + 1, lambda x: 4 * x - 2 + 2 * M * x / D) + e * c)
        v3 = avg(
            m,
            lambda x: (
                (x + 1 / q) * (4 * x - 2)
                + K * x * (1 - 2 * n * (1 - x) / K)
                + K * B * h(x)
                - 2 * M * (1 - x) * (x + K * h(x) / 2) / D
            ),
        )
        assert not (v3 + e * m * (n - 1) * c / H)

        def scalar(C, b, a):
            return (
                C
                - 2 * be * b / D
                + 2 * be * kap / D * (D * a / 2 - b / p) / (D * D - kap / p)
            )

        s1 = scalar(avg(m + 1, E), -2 * mon(m + 1, 1), mon(m + 1, 1) - mon(m + 2) / p)
        s2 = scalar(
            avg(m, lambda x: (x + 1 / q) * E(x) + K * x + K * B / 2),
            2 * mon(m + 1, 1) + K * c / 2,
            n * mon(m + 2) / p,
        )
        assert not (s1 - 2 * (D - 2) * (n + D) * c / ((D * D - 2) * n - D * D))
        assert not (s2 - s1 * m * (n**3 - 3 * n * n + n - 1) / H)
    print("PASS axial harmonics over Q(n)")


def ambient_control(n, N):
    # Independent of the summation/interpolation. Work directly in rho,
    # using (7)-(8) and tridiagonal powers with no intermediate projection.
    v = Q(n, 2)

    def apply(f):
        y = [Q(0)] * (len(f) + 1)
        for j, b in enumerate(f):
            if j:
                y[j - 1] -= b * j * (v + j + 1)
            y[j] += b * (n - 2 - 2 * j * (j + 2))
            y[j + 1] += b * (j + 2) * (v - j - 1)
        return y

    def mul(f, g):
        y = [Q(0)] * N
        for i, u in enumerate(f):
            for j, w in enumerate(g[: N - i]):
                y[i + j] += u * w
        return y

    psi = [[Q(1)], [Q(1), Q(1)]]
    for j in range(1, N - 1):
        row = apply(psi[j])
        for i, x in enumerate(psi[j]):
            row[i] += 2 * j * j * x
        for i, x in enumerate(psi[j - 1]):
            row[i] += Q(j * (j - 1) * (2 * j + n - 2), 4) * x
        psi.append([x / (n - 2 * j - 2) for x in row])
    f = [
        rising(v - N, j)
        * rising(v, j)
        * Q((-1) ** j, 2**j * factorial(j) * rising(1 - N, j))
        for j in range(N)
    ]
    weight = mul(
        mul(f, [(Q(N - v, 2) - j) * x for j, x in enumerate(f)]),
        [Q(comb(n - 2, j), 2**j) for j in range(N)],
    )
    norm = (
        2 ** (N - 1)
        * factorial(N - 1) ** 2
        / ((N - v) * Q(N, 2) * rising(v - N + 1, N - 1) * rising(v + 1, N - 1))
    )
    # Move one psi' across by symmetry, using both extensions of 1.
    # To pair against X^j, evaluate the entire product on 1 first.
    pow_rows = [[Q(1)]]
    for _ in range(N):
        pow_rows.append(apply(pow_rows[-1]))
    pol = [[Q(1)], [0, Q(1, n - 2)]]
    for r in range(1, N - 1):
        y = [0] + pol[r]
        for l, x in enumerate(pol[r]):
            y[l] += 2 * r * r * x
        for l, x in enumerate(pol[r - 1]):
            y[l] += Q(r * (r - 1) * (2 * r + n - 2), 4) * x
        pol.append([Q(x, n - 2 * r - 2) for x in y])
    for r in range(N):
        assert psi[r] == [
            sum(x * pow_rows[k][l] for k, x in enumerate(pol[r]) if k >= l)
            for l in range(r + 1)
        ]
    target = moments(n, N, 6)
    for j in range(7):
        mu = [Q(rising(v + 2, j + i), rising(v - 2 - j - i, j + i)) for i in range(N + 1)]

        def avg(row):
            return sum(x * y for x, y in zip(row, mu))

        averaged = list(map(avg, pow_rows))
        sq = [Q(0)] * (N - 1)
        for r in range(1, N):
            for s in range(1, N + 1 - r):
                sq[r + s - 2] += sum(
                    x * y * averaged[k + l]
                    for k, x in enumerate(pol[r])
                    for l, y in enumerate(pol[s])
                ) / (factorial(r - 1) * factorial(s - 1))
        rhs = mul(sq, [1, 1, Q(1, 4)])
        H = [averaged[1] / (2 * (n - 1))] + [rhs[r - 1] / r for r in range(1, N)]
        assert norm * mul(H, weight)[-1] == target[j]


def controls():
    projection_controls()
    angular_controls()
    for n, N in ((27, 3), (52, 3), (34, 6), (41, 11), (53, 18)):
        ambient_control(n, N)
    # Negative control. Projecting A onto the first coordinate before
    # taking powers replaces it by n-2 and changes the order-six pairing.
    n = Q(27)
    v = n / 2
    x = n - 2
    collapsed = (
        8 * x * x * (x + 2) / ((n - 2) ** 2 * (n - 4))
        + (n + 2) * x * x / (n - 2)
        + 3 * (n * n - 4) * (n * n - 16) * x / (64 * (n - 1))
    )
    assert collapsed != moments(n, 3, 0)[0] * Q(3, 2) * rising(v - 2, 2) * rising(v + 1, 2)
    n = Q(52)
    ms = moments(n, 3, 2)
    P = {
        (k, s, j): p
        for s in range(3)
        for k in range(2, 5 - s)
        for j, p in enumerate(pivots(matrix(n, ms, 4, k, s)))
    }
    block = matrix(n, ms, 4, 2, 0)
    assert block[0] == [Q(13810, 6237), Q(1099909, 259875)]
    assert P[4, 0, 0] == Q(3142672, 197505)
    assert weight(n, 1, 0) == Q(55, 56) ** 2
    assert weight(n, 1, 1) / weight(n, 1, 0) == Q(2, 55 * 58)
    assert residual(n, 4, P) / weight(n, 1, 0) == Q(46996323439, 281277980156250)
    assert P[2, 0, 1] == -Q(250823416051, 25570725468750)
    assert residual(n, 4, P) == Q(46996323439, 291599254800000)
    witness = list(other_types(n, 4, P))
    assert witness == [
        Q(3252037530411332, 11519611823671875),
        Q(46742149961985546536, 333616186707697265625),
        Q(4638506894983211378253032357725184, 943210082502071738375701904296875),
    ]
    assert all(x > 0 for x in witness)
    print("PASS direct ambient controls and (3,52) obstruction")


if __name__ == "__main__":
    TABLE = derive()
    print("PASS moment polynomials 0..6")
    controls()
    tail()
    strip()
