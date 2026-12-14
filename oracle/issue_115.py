"""Recompute the nontrivial constants in tests/issue_115_oracle.rs (stdlib only)."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from math import nextafter
from sys import float_info

getcontext().prec = 90
pi = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825")
f = 1 / D("298.257223563")
b = 6378137 * (1 - f)
e = (f * (2 - f)).sqrt()


def q(lat):
    # Direct evaluation, retaining the exact binary64 latitude.
    x = D(lat) * pi / 180
    s = term = x
    for i in range(2, 100, 2):
        term *= -x * x / (i * (i + 1))
        s += term
    z = e * s
    return s / (1 - z*z) + ((1 + z) / (1 - z)).ln() / (2 * e)


for lo, hi in [(89.9999995, 90), (89.9999996, 89.9999998),
               (nextafter(90, 0), 90), (-30, 45)]:
    print(lo, hi, "m²/degree", float(b*b * pi / 360 * (q(hi) - q(lo))))


def stats(values, weights):
    total = sum(map(F, weights))
    dot = sum(F(x)*F(w) for x, w in zip(values, weights))
    mean = dot / total
    var = sum(F(w)*(F(x)-mean)**2 for x, w in zip(values, weights)) / total
    std = (D(var.numerator) / D(var.denominator)).sqrt()
    try:
        print("sum", float(dot), end=" ")
    except OverflowError:
        print("sum overflow", end=" ")
    print("mean", float(mean), "std", float(std))


m = float_info.max
tiny = 2.0**-1074
for values, weights in [
    ([1e308, 1e308], [1, 1]),
    ([-1e200, 1e200], [1, 1]),
    ([-1e16, 1, 1e16], [1, 1, 1]),
    ([-m, m], [1, 3]),
    ([-m, m], [2**-149, (2**24-1)*2**104]),
    ([-m, 3*tiny, m], [1, 1, 1]),
    ([-m, 1, m], [2, 3, 2]),
    ([tiny, 3*tiny], [2**-149]*2),
    ([2**53, 2**53+2], [1, 3]),
    ([-1e308, -1e308, 1e308, 1e308], [1]*4),
]:
    stats(values, weights)

for pts in [[(2**54, 2**54), (0, 0), (1, 0)],
            [(10**12, 10**12), (10**12+1, 10**12), (10**12, 10**12+1)]]:
    print("area", sum(F(x*v-y*u, 2) for (x, y), (u, v) in zip(pts, pts[1:]+pts[:1])))
