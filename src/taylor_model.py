
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

from src.interval import Interval
from src.polynomial import QuadPoly, _poly_unary1, _poly_unary2
import src.settings as settings

Array = jnp.ndarray

# =========================
# Quadratic TM (poly + remainder)
# =========================
@dataclass
class QuadTM:
    """
    Shapes:
      P.c:[B,D], P.L:[B,D,V], P.Lt:[B,D,V];  R:[B,D]
    """
    P: QuadPoly
    R: Interval

    def __post_init__(self):
        if self.R.out_shape != self.P.out_shape:
            self.R = self.R.with_shape(self.P.out_shape)

    # ---- Basic ----
    @property
    def B(self): return self.P.B
    @property
    def D(self): return self.P.D
    @property
    def V(self): return self.P.V
    @property
    def logical_shape(self) -> tuple[int, ...]:
        return self.P.logical_shape

    def clone(self) -> "QuadTM":
        return QuadTM(self.P.clone(), self.R.clone())
    # ---- Constructors ----
    @staticmethod
    def zeros(B: int, D: int, V: int, dtype=jnp.float32) -> "QuadTM":
        return QuadTM(QuadPoly.zeros(B, D, V, dtype), Interval.zero(B, D, dtype))

    @staticmethod
    def const(B: int, D: int, V: int, c: float, dtype=jnp.float32) -> "QuadTM":
        return QuadTM(QuadPoly.const(B, D, V, c, dtype), Interval.zero(B, D, dtype))

    @staticmethod
    def var(B: int, D: int, V: int, idx: int, dtype=jnp.float32) -> "QuadTM":
        return QuadTM(QuadPoly.var(B, D, V, idx, dtype), Interval.zero(B, D, dtype))

    @staticmethod
    def from_poly(P: QuadPoly) -> "QuadTM":
        return QuadTM(P, Interval.zeros_like(P.c))

    # ======================
    # Helpers & coercions
    # ======================
    @staticmethod
    def to_tm_like(x, ref: QuadTM) -> QuadTM:
        """Coerce numeric or QuadPoly to QuadTM (shape Bx?xV) matching ref's batch & V."""
        if isinstance(x, QuadTM):
            return x
        if isinstance(x, QuadPoly):
            return QuadTM.from_poly(x)
        B = ref.P.c.shape[0]; V = ref.P.L.shape[2]
        c = jnp.asarray(x, ref.P.c.dtype)
        out_shape = None
        if c.ndim == 0:
            c = jnp.broadcast_to(c, (B, 1))
        elif c.ndim == 1:
            c = jnp.broadcast_to(c[None, :], (B, c.shape[0]))
        else:
            out_shape = c.shape
            c = jnp.broadcast_to(c.reshape((1, -1)), (B, c.size))
        L = jnp.zeros((B, c.shape[1], V), ref.P.L.dtype)
        Lt = jnp.zeros((B, c.shape[1], V), ref.P.L.dtype)
        return QuadTM.from_poly(QuadPoly(c, L, Lt, out_shape))

    def reshape(self, new_shape: tuple[int, ...]) -> "QuadTM":
        return QuadTM(self.P.reshape(new_shape), self.R.reshape(new_shape))

    def squeeze(self, axes: tuple[int, ...] | None = None) -> "QuadTM":
        return QuadTM(self.P.squeeze(axes), self.R.squeeze(axes))

    def broadcast_in_dim(self, shape: tuple[int, ...], broadcast_dimensions: tuple[int, ...]) -> "QuadTM":
        return QuadTM(
            self.P.broadcast_in_dim(shape, broadcast_dimensions),
            self.R.broadcast_in_dim(shape, broadcast_dimensions),
        )

    @staticmethod
    def slice(
        x: QuadTM,
        start: int | tuple[int, ...],
        limit: int | tuple[int, ...],
        strides: tuple[int, ...] | None = None,
    ) -> QuadTM:
        return QuadTM(QuadPoly.slice(x.P, start, limit, strides), x.R.slice(start, limit, strides))

    @staticmethod
    def concat(xs: list[QuadTM], axis: int = 0) -> QuadTM:
        P = QuadPoly.concat([x.P for x in xs], axis=axis)
        R = Interval.concat([x.R for x in xs], axis=axis)
        return QuadTM(P, R)

    def cumsum(self, axis: int | None = None) -> "QuadTM":
        """
        Prefix sum along the TM output/state dimension.
        Currently only supports 1D input semantics, i.e. axis=None or axis=1.
        """
        if axis not in (None, 1):
            raise NotImplementedError("QuadTM.cumsum currently only supports axis=None for 1D inputs")
        return QuadTM(self.P.cumsum(axis=axis), self.R.cumsum(axis=axis))

    def reduce_sum(self, axes: tuple[int, ...]) -> "QuadTM":
        return QuadTM(self.P.reduce_sum(axes), self.R.reduce_sum(axes))


    def append_zero_var(self, n: int) -> "QuadTM":
        return QuadTM(self.P.append_zero_var(n), self.R.append_zero_var(n))

    # ---- Algebra ----
    def add(self, other: "QuadTM") -> "QuadTM":
        return QuadTM(self.P.add(other.P),
                      Interval(self.R.lo + other.R.lo, self.R.hi + other.R.hi))

    def sub(self, other: "QuadTM") -> "QuadTM":
        return QuadTM(self.P.sub(other.P),
                      Interval(self.R.lo - other.R.hi, self.R.hi - other.R.lo))

    def scale(self, k: Array|float) -> "QuadTM":
        return QuadTM(self.P.scale(k), self.R.scale(k))

    # ---- Interval evaluation over a box ----
    def _eval_interval_affine(self, box_lo: Array, box_hi: Array) -> Interval:
        """
        Evaluate TM(z) = P(z) + R with P affine (Lt == 0).
        """
        I_poly = self.P._eval_interval_affine(box_lo, box_hi)
        return I_poly.add(self.R)

    def _eval_interval_naive(self, box_lo: Array, box_hi: Array) -> Interval:
        """
        Evaluate TM(z) = P(z) + R using naive interval eval for P.
        """
        Iv = self.P._eval_interval_naive(box_lo, box_hi)
        return Interval(Iv.lo + self.R.lo, Iv.hi + self.R.hi)

    def _eval_interval_horner(self, box_lo: Array, box_hi: Array) -> Interval:
        Iv = self.P._eval_interval_horner(box_lo, box_hi)
        return Interval(Iv.lo + self.R.lo, Iv.hi + self.R.hi)

    def _eval_interval_monimal(self, box_lo: Array, box_hi: Array) -> Interval:
        Iv = self.P._eval_interval_monimal(box_lo, box_hi)
        return Interval(Iv.lo + self.R.lo, Iv.hi + self.R.hi)

    def _eval_interval_quadbox(self, box_lo: Array, box_hi: Array) -> Interval:
        Iv = self.P._eval_interval_quadbox(box_lo, box_hi)
        return Interval(Iv.lo + self.R.lo, Iv.hi + self.R.hi)

    def eval_interval(self, box_lo: Array, box_hi: Array) -> Interval:
        if settings.CONFIG["TRUNCATE_TO_AFFINE"]:
            return self._eval_interval_affine(box_lo, box_hi)
        return self._eval_interval_horner(box_lo, box_hi)
        return self._eval_interval_quadbox(box_lo, box_hi)

    def truncate_to_affine(
        self,
        box_lo: Array,
        box_hi: Array,
    ) -> "QuadTM":
        """Enclose the dropped time products independently of the retained variables."""
        affine, dropped = self.P._truncate_to_affine(box_lo, box_hi)
        return QuadTM(affine.with_shape(self.P.out_shape), self.R.add(dropped))

    def _mul_ctrunc1(
        self,
        other: "QuadTM",
        box_lo: Array,
        box_hi: Array,
    ) -> "QuadTM":
        """
        TM×TM product with affine truncation on the polynomial part.
        Assumption: both TM.P are affine (Lt == 0); the result polynomial is affine.

        If A = (P1 + I1), B = (P2 + I2), then
        poly_out = affine part of (P1 P2)
        R_out    = I1*I2 + rng(P2)*I1 + rng(P1)*I2 + trunc_overflow(P1,P2)

        All interval ranges use the existing Horner-form evaluation.
        """
        P1, R1 = self.P, self.R
        P2, R2 = other.P, other.R

        # 1) Polynomial product (truncate to affine) + overflow of dropped quadratic
        P_out, I_trunc = P1._mul_ctrunc1(P2, box_lo, box_hi)

        # 2) Ranges of polynomial parts (no TM remainder)
        RP1 = P1._eval_interval_affine(box_lo, box_hi)  # rng(P1)
        RP2 = P2._eval_interval_affine(box_lo, box_hi)  # rng(P2)

        # 3) Mixed remainder terms
        I1xI2 = R1.mul(R2)
        P2xI1 = RP2.mul(R1)
        P1xI2 = RP1.mul(R2)

        R_out = Interval(
            I1xI2.lo + P2xI1.lo + P1xI2.lo + I_trunc.lo,
            I1xI2.hi + P2xI1.hi + P1xI2.hi + I_trunc.hi,
        )

        return QuadTM(P_out, R_out)

    def _mul_ctrunc2(self, other: "QuadTM",
                    box_lo: Array, box_hi: Array) -> "QuadTM":
        """
        Multiply two QuadTMs under the restricted quadratic basis:
            P(t,x) = c + L·z + t·(Lt·z),  z = [t, x1, ..., xD].
        We KEEP only monomials in {1, z_v, t·z_v} (including t^2 via v=0),
        and bound everything else into the interval remainder.

        Kept polynomial:
            kept_poly = self.P._mul_trunc2(other.P)

        New remainder:
            R_new = rng(P1)*R2 + rng(P2)*R1 + R1*R2 + overflow_poly,
        where overflow_poly collects all terms from P1*P2 that are NOT
        representable in {1, z_v, t·z_v}.
        """
        # 1) Polynomial-level: truncated product (project onto {1, z, t·z})
        kept_poly, poly_over = self.P.mul_ctrunc(other.P, box_lo, box_hi)

        # 2) Interval images of each polynomial (for mixed terms)
        I_left  = self.P.eval_interval(box_lo, box_hi)
        I_right = other.P.eval_interval(box_lo, box_hi)

        # 3) Mixed & remainder interactions (disjoint from poly_over)
        Rmix = (
            I_left.mul(other.R)
                .add(I_right.mul(self.R))
                .add(self.R.mul(other.R))
                .add(poly_over)
        )

        # 4) Assemble
        return QuadTM(kept_poly, Rmix)

    def mul(self, other: "QuadTM", box_lo: Array, box_hi: Array) -> "QuadTM":
        if settings.CONFIG["TRUNCATE_TO_AFFINE"]:
            return self._mul_ctrunc1(other, box_lo, box_hi)
        return self._mul_ctrunc2(other, box_lo, box_hi)

    def recip(self, box_lo: Array, box_hi: Array) -> "QuadTM":
        # Same projection and signed overflow as other unaries. Lagrange
        # coefficients are +1/ξ³ at order one and -1/ξ⁴ at order two.
        return tm_unary_lagrange(
            self, jnp.reciprocal, lambda x: -1 / x**2, lambda x: 2 / x**3,
            box_lo, box_hi, Interval.recip,
            lambda x: x.pow(-3).scale(2), lambda x: x.pow(-4).scale(-6),
        )

    def div(self, other: "QuadTM", box_lo: Array, box_hi: Array) -> "QuadTM":
        inv = other.recip(box_lo, box_hi)
        # Avoid 0 * infinity in the mixed remainder products.
        valid = jnp.isfinite(inv.R.lo) & jnp.isfinite(inv.R.hi)
        safe = QuadTM(inv.P, inv.R.where(valid, Interval.zeros_like(inv.P.c)))
        quotient = self.mul(safe, box_lo, box_hi)
        return QuadTM(quotient.P, quotient.R._unbounded_where(~valid))

    def integrate_time(self, h: float, box_lo: Array, box_hi: Array) -> "QuadTM":
        """Enclose the integral from zero to each time in the step box [0, h]."""
        kept, overflow = self.P.integrate_time_ctrunc(box_lo, box_hi)
        # A one-sided remainder must also include its zero integral at t = 0.
        times = Interval(box_lo[:, :1], box_hi[:, :1])
        return QuadTM(kept, overflow.add(self.R.mul(times)))

    def evaluate_time(self, h: float) -> "QuadTM":
        return QuadTM(self.P.evaluate_time(h), self.R)

    def is_zero(self) -> Array:
        """Check if TM is identically zero over all batches and dimensions."""
        return self.P.is_zero() & self.R.is_zero()

    def compose_affine(self, other: QuadTM, h: float) -> "QuadTM":
        """ other = A z + b + R_other
        self = c + L·z + t*(Lt·z) + R
        self.compose_affine(other) =
            c + L·(Az + b + R_other) + t*(Lt·(Az + b + R_other)) + R
        = c + L·(Az + b) + t*(Lt·(Az + b)) + (L + t*Lt)·R_other + R
        = P.compose_affine(other) + R_total
        R_total = R + (L + t*Lt)·R_other.
        """

        poly = self.P.compose_affine(other.P)
        # R_total = R + (L + t*Lt)·R_other
        R_total = self.R.add(other.R.affine(self.P.L[:, :, 1:]))
        time_term = other.R.affine(self.P.Lt[:, :, 1:])
        if settings.CONFIG["BOUND_TIME_STEP"]:
            time_term = time_term.scale(h)
        else:
            time_term = time_term.mul(Interval.unit_t(self.B, self.D, h, self.P.c.dtype))
        return QuadTM(poly, R_total.add(time_term))

    def log(self, prefix: str = "QuadTM", dim=None):
        jax.debug.print(f"------ {prefix} ------")
        self.P.log(dim=dim)
        self.R.log(dim=dim)
        return


def tm_unary_lagrange(
    A: QuadTM,
    f: Callable[[Array], Array],
    df: Callable[[Array], Array],
    fpp: Callable[[Array], Array],
    box_lo: Array,
    box_hi: Array,
    iv_f: Callable[[Interval], Interval],
    iv_fpp: Callable[[Interval], Interval],
    iv_fppp: Callable[[Interval], Interval],
) -> QuadTM:
    if settings.CONFIG["TRUNCATE_TO_AFFINE"]:
        return _tm_unary_lagrange1(A, f, df, fpp, box_lo, box_hi, iv_f, iv_fpp, iv_fppp)
    else:
        return _tm_unary_lagrange2(A, f, df, fpp, box_lo, box_hi, iv_f, iv_fpp, iv_fppp)

def _constant_image(P, image):
    # Avoid taking the midpoint of [-inf, inf] on invalid lanes.
    finite = jnp.isfinite(image.lo) & jnp.isfinite(image.hi)
    mid = jnp.where(finite, 0.5 * image.lo + 0.5 * image.hi, 0.)
    poly = QuadPoly(mid, jnp.zeros_like(P.L), jnp.zeros_like(P.Lt), P.out_shape)
    return QuadTM(poly, image.sub(mid)._unbounded_where(~finite))


def _lagrange_data(P, T, derivative):
    # The intermediate point can lie outside c + T when 0 is not in T.
    segment = Interval(P.c + jnp.minimum(T.lo, 0), P.c + jnp.maximum(T.hi, 0))
    H = derivative(segment)
    valid = jnp.isfinite(H.lo) & jnp.isfinite(H.hi)
    # Mask before evaluating point derivatives or multiplying by infinite
    # bounds, so inactive branches cannot contaminate reverse-mode gradients.
    safe = QuadPoly(jnp.where(valid, P.c, 1.), P.L, P.Lt, P.out_shape)
    return safe, H.where(valid, Interval.zeros_like(P.c)), valid


def _unary_result(P, R, valid, domain, iv_f):
    # At a singular derivative (e.g. sqrt at zero) use the function image
    # on the actual input range. Invalid images stay unbounded.
    if iv_f is None:
        return QuadTM(P, R._unbounded_where(~valid))
    fallback = _constant_image(P, iv_f(domain))
    poly = QuadPoly(jnp.where(valid, P.c, fallback.P.c),
                    jnp.where(valid[..., None], P.L, 0.),
                    jnp.where(valid[..., None], P.Lt, 0.), P.out_shape)
    return QuadTM(poly, R.where(valid, fallback.R))


def _tm_unary_lagrange1(
    A: QuadTM,
    f: Callable[[Array], Array],
    df: Callable[[Array], Array],
    fpp: Callable[[Array], Array],
    box_lo: Array,
    box_hi: Array,
    iv_f: Callable[[Interval], Interval],
    iv_fpp: Callable[[Interval], Interval],
    iv_fppp: Callable[[Interval], Interval],
) -> QuadTM:
    def general(A):
        return _tm_unary_lagrange1_general(A, f, df, box_lo, box_hi, iv_fpp, iv_f)

    return jax.lax.cond(A.P.is_const_poly(),
                        lambda A: _constant_image(A.P, iv_f(A.R.add(A.P.c))),
                        general, A)


def _tm_unary_lagrange1_general(
    A: QuadTM,
    f: Callable[[Array], Array],
    df: Callable[[Array], Array],
    box_lo: Array,
    box_hi: Array,
    iv_fpp: Callable[[Interval], Interval],
    iv_f=None,
) -> QuadTM:
    # An affine output cannot retain t*(Lt·z). Propagate it with R.
    P, dropped = A.P._truncate_to_affine(box_lo, box_hi)
    P = P.with_shape(A.P.out_shape)
    Q = dropped.add(A.R)
    T = QuadPoly._lin_form_interval(P.L, box_lo, box_hi).add(Q)
    P, H, valid = _lagrange_data(P, T, iv_fpp)
    kept = _poly_unary1(P, f, df)
    R = Q.scale(df(P.c)).add(T.square().mul(H).scale(0.5))
    return _unary_result(kept, R, valid, T.add(A.P.c), iv_f)


def _tm_unary_lagrange2(
    A: QuadTM,
    f: Callable[[Array], Array],
    df: Callable[[Array], Array],
    fpp: Callable[[Array], Array],
    box_lo: Array,
    box_hi: Array,
    iv_f: Callable[[Interval], Interval],
    iv_fpp: Callable[[Interval], Interval],
    iv_fppp: Callable[[Interval], Interval],
) -> QuadTM:
    def general(A):
        return _tm_unary_lagrange2_general(A, f, df, fpp, box_lo, box_hi, iv_fpp, iv_fppp, iv_f)

    return jax.lax.cond(A.P.is_const_poly(),
                        lambda A: _constant_image(A.P, iv_f(A.R.add(A.P.c))),
                        general, A)


def _tm_unary_lagrange2_general(
    A: QuadTM,
    f: Callable[[Array], Array],
    df: Callable[[Array], Array],
    fpp: Callable[[Array], Array],
    box_lo: Array,
    box_hi: Array,
    iv_fpp: Callable[[Interval], Interval],
    iv_fppp: Callable[[Interval], Interval],
    iv_f=None,
) -> QuadTM:
    """Keep f(c) + f'(c)(P-c) and the representable part of f''(c)(L·z)²/2."""
    P, R = A.P, A.R
    t = Interval(box_lo[:, :1], box_hi[:, :1])
    at = t.scale(P.L[..., 0])
    B = QuadPoly._lin_form_interval(P.L[..., 1:], box_lo[:, 1:], box_hi[:, 1:])
    U = QuadPoly._lin_form_interval(P.Lt, box_lo, box_hi)
    Q = t.mul(U).add(R)
    T = t.mul(U.add(P.L[..., 0])).add(B).add(R)

    # T = at + B + Q. The basis keeps (at)² + 2atB, leaving
    # (B + Q)² + 2atQ. The cross term can have either sign.
    discarded = B.add(Q).square().add(at.mul(Q).scale(2))
    P, H3, valid = _lagrange_data(P, T, iv_fppp)
    kept = _poly_unary2(P, f, df, fpp)
    R2 = discarded.scale(0.5 * fpp(P.c))
    R3 = T.pow(3).mul(H3).scale(1.0 / 6.0)
    out = R.scale(df(P.c)).add(R2).add(R3)
    return _unary_result(kept, out, valid, T.add(A.P.c), iv_f)


# ---------- PyTree registrations ----------
def _quadtm_flatten(tm: QuadTM):
    return ((tm.P, tm.R), None)
def _quadtm_unflatten(aux, children):
    P, R = children
    return QuadTM(P, R)

jax.tree_util.register_pytree_node(QuadTM, _quadtm_flatten, _quadtm_unflatten)
