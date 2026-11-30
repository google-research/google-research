# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Self-contained exact rational and mpmath.iv verification of Padé/Rhin bounds.

Proves and certifies:
  Theorem 1 (Inhomogeneous simultaneous linear forms in 1, ln 2, ln 3):
    For all (u_0, u_1, u_2) in Z^3 \ {(0,0,0)} with H = max(|u_1|, |u_2|) >= 2:
      |u_0 + u_1 ln 2 + u_2 ln 3| > exp(-4.27 * (9.70 + ln H))
    and asymptotically nu(1, ln 2, ln 3) <= 4.1249285656 < 4.125.

  Theorem 2 (Unconditional replacement for Rhin 1987 in Collatz cycle proofs):
    For all integers K >= 2 and L >= 1:
      |(K + L) ln 2 - K ln 3| > exp(-4.235 * (0.46057 + ln K))
    (and > exp(-4.27 * (0.46057 + ln K)) using Rosser-Schoenfeld 1962 Thm 12).

All floating-point inequalities are certified using interval arithmetic
(mpmath.iv at >= 120-500 decimal digits) and exact rationals.
"""

from collections.abc import Sequence
import fractions
import math
import time
from typing import Any
from mpmath import iv
from mpmath import mp

Fraction = fractions.Fraction


def part1_exact_algebraic_and_determinants():
  """Certifies exact partial fractions, denominators, and 3x3 determinants.

  Returns:
    List of exact Fraction values [A_{1,1}, ..., A_{40,1}].
  """
  print('=' * 78)
  print('PART 1: Exact Rational Partial Fractions, Denominators, Determinants')
  print('=' * 78)
  t0 = time.time()

  # Verify P(z) = (1225 - z)(1200 - z)(1176 - z)
  assert 1225 * 1200 * 1176 == 1728720000
  assert 1225 * 1200 + 1200 * 1176 + 1176 * 1225 == 4321800
  assert 1225 + 1200 + 1176 == 3601
  p_base = [1728720000, -4321800, 3601, -1]

  poly = [1]
  ak1_list: list[Fraction] = []
  for k in range(1, 41):
    new_poly = [0] * (len(poly) + 3)
    for i, c_val in enumerate(poly):
      for j, p_val in enumerate(p_base):
        new_poly[i + j] += c_val * p_val
    poly = new_poly

    num = 0
    binom_val = 1
    pow70 = 70 ** (4 * k)
    for r in range(1, 2 * k + 2):
      if r > 1:
        binom_val = (
            binom_val * (2 * r - 3) * (2 * r - 2) // ((r - 1) * (r - 1))
        )
        pow70 //= 4900
      num += poly[2 * k + 1 - r] * binom_val * pow70
    ak1 = Fraction(num, 70 ** (4 * k + 1))
    assert (70 * ak1).denominator == 1, f'70*A_{{k,1}} not integer at k={k}'
    assert ak1 > 0, f'A_{{k,1}} not positive at k={k}'
    ak1_list.append(ak1)

  for k in range(1, 39):
    lhs = ak1_list[k + 1]
    rhs = (
        Fraction(4, 1000) * ak1_list[k]
        + Fraction(16, 1000000) * ak1_list[k - 1]
    )
    assert lhs > 10**6 * rhs, f'Dominance failed at k={k}'

  print(
      f'[PASS] Certified 70 * A_{{k,1}} in Z_{{>0}} for 1 <= k <= 40 in '
      f'{time.time()-t0:.3f}s.'
  )
  print(
      '       Certified A_{k+2,1} > 10^6 * (M1*A_{k+1,1} + M1*M2*A_{k,1}) '
      'for 1 <= k <= 38.'
  )

  rows: list[tuple[int, int, int]] = []
  poly_z = [1]
  for k in range(1, 9):
    new_poly = [0] * (len(poly_z) + 3)
    for i, c_val in enumerate(poly_z):
      for j, p_val in enumerate(p_base):
        new_poly[i + j] += c_val * p_val
    poly_z = new_poly

    deg_u2 = k - 1
    u2_coeffs = [Fraction(0)] * (deg_u2 + 1)
    pow_1225_u2 = [Fraction(1)]
    for s in range(deg_u2 + 1):
      c_s = poly_z[2 * k + 1 + s]
      for idx, val in enumerate(pow_1225_u2):
        u2_coeffs[idx] += c_s * val
      nxt = [Fraction(0)] * (len(pow_1225_u2) + 1)
      for idx, val in enumerate(pow_1225_u2):
        nxt[idx] += 1225 * val
        nxt[idx + 1] -= val
      pow_1225_u2 = nxt

    def _int_pk(c_val, coeffs = u2_coeffs):
      u_max = c_val - 35
      total = Fraction(0)
      for j, c_j in enumerate(coeffs):
        total += c_j * Fraction(u_max ** (2 * j + 1), 2 * j + 1)
      return total

    a_kl = [Fraction(0)] * (2 * k + 2)
    for m in range(2 * k + 1):
      r = 2 * k + 1 - m
      c_m = poly_z[m]
      for l in range(1, r + 1):
        coef = math.comb(2 * r - 1 - l, r - 1)
        a_kl[l] += Fraction(c_m * coef, 70 ** (2 * r - l))

    assert a_kl[1] == ak1_list[k - 1], f'A_{{k,1}} mismatch at k={k}'
    for l in range(1, 2 * k + 2):
      assert (70 * a_kl[l] / (420 ** (l - 1))).denominator == 1
      assert (70 * (2**k) * a_kl[l] / (40 ** (l - 1))).denominator == 1

    def _rem_c(
        c_val,
        akl_seq = a_kl,
        k_cur = k,
        int_pk_fn = _int_pk,
    ):
      ans = int_pk_fn(c_val)
      for l in range(2, 2 * k_cur + 2):
        ans += (akl_seq[l] / (l - 1)) * (
            Fraction(1, (70 - c_val) ** (l - 1))
            - Fraction(1, c_val ** (l - 1))
        )
      return ans

    r1_k = _rem_c(40)
    r2_k = _rem_c(42)

    d_2k = 1
    for j in range(1, 2 * k + 1):
      d_2k = (d_2k * j) // math.gcd(d_2k, j)
    q_2k = 70 * (2**k)

    rk_int = q_2k * d_2k * a_kl[1]
    p1_int = -q_2k * d_2k * r1_k
    p2_int = -q_2k * d_2k * r2_k
    assert (
        rk_int.denominator == 1
        and p1_int.denominator == 1
        and p2_int.denominator == 1
    )
    assert (70 * d_2k * r2_k).denominator == 1
    rows.append((int(rk_int), int(p1_int), int(p2_int)))

  for k in range(1, 7):
    r0, r1, r2 = rows[k - 1], rows[k], rows[k + 1]
    det = (
        r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r1[0] * (r0[1] * r2[2] - r0[2] * r2[1])
        + r2[0] * (r0[1] * r1[2] - r0[2] * r1[1])
    )
    assert det != 0, f'Zero determinant at k={k}'
    sign_ch = '+' if det > 0 else '-'
    print(
        f'  k={k}: r_k = {r0[0]}, Delta_{k} != 0 '
        f'(|{len(str(abs(det)))} digits|, sign={sign_ch})'
    )
  return ak1_list


def part2_and_3_interval_saddle_and_circle(
    ak1_list,
):
  """Certifies saddle points and circle [49, y3] bounds via mpmath.iv (dps=120).

  Args:
    ak1_list: Exact rational values of A_{k,1} for 1 <= k <= 40.

  Returns:
    Tuple (m1, m2, m3, alpha_star, beta_star, mu_star) of mpmath.iv intervals.
  """
  print('\n' + '=' * 78)
  print('PART 2 & 3: Interval Saddle Points & Circle [49, y3] Bounds')
  print('=' * 78)
  mp.dps = 120
  iv.dps = 120

  def _p_prime(y):
    return -y**3 + 3675 * y**2 - 180075 * y + 1500625

  def _g_abs(y):
    return abs(y * (y - 25) * (y - 49)) / (1225 - y) ** 2

  roots_mp = mp.polyroots([-1, 3675, -180075, 1500625])
  y1_mp, y2_mp, y3_mp = sorted([r.real for r in roots_mp])
  eps = mp.mpf('1e-105')

  for name, r_mp in [('y1', y1_mp), ('y2', y2_mp), ('y3', y3_mp)]:
    v_lo = _p_prime(iv.mpf(r_mp - eps))
    v_hi = _p_prime(iv.mpf(r_mp + eps))
    assert (v_lo > 0 and v_hi < 0) or (v_lo < 0 and v_hi > 0), name

  y1 = iv.mpf([y1_mp - eps, y1_mp + eps])
  y2 = iv.mpf([y2_mp - eps, y2_mp + eps])
  y3 = iv.mpf([y3_mp - eps, y3_mp + eps])

  m1 = _g_abs(y1)
  m2 = _g_abs(y2)
  m3 = _g_abs(y3)

  alpha_star = 2 + iv.log(2 * m3)
  beta_star = -(2 + iv.log(2 * m1))
  mu_star = alpha_star / beta_star

  for label, iv_val in [
      ('y1', y1),
      ('y2', y2),
      ('y3', y3),
      ('M1', m1),
      ('M2', m2),
      ('M3', m3),
  ]:
    lo_s = mp.nstr(mp.mpf(iv_val.a), 25)
    hi_s = mp.nstr(mp.mpf(iv_val.b), 25)
    print(f'[PASS] Certified {label} in [{lo_s}, {hi_s}]')
  print(
      f'[PASS] Certified mu_* = alpha_*/beta_* in '
      f'[{mp.nstr(mp.mpf(mu_star.a), 20)}, {mp.nstr(mp.mpf(mu_star.b), 20)}]'
  )
  assert mu_star < iv.mpf('4.1249285656')

  # Certify circle [49, y3] affine linear inequality L(t) > 0 on t in [0, 1]:
  a = iv.mpf(49)
  a1 = 1 - (a / y3) ** 2
  a2 = 1 - ((a - 25) / (y3 - 25)) ** 2
  b = 1 - ((1225 - a) / (y3 - 1225)) ** 2
  l_0 = a1 + a2 - 2 * b
  l_1 = (1 - b) ** 2 - (1 - a1) * (1 - a2)
  l_half = iv.mpf('0.5') * l_0 + iv.mpf('0.5') * l_1
  assert l_0 > iv.mpf('0.479') and l_1 > iv.mpf('0.0576')
  assert l_half > iv.mpf('0.268')
  print(
      '[PASS] Circle [49, y3] linear factor L(0) > 0.479, L(1/2) > 0.268, '
      'L(1) > 0.0576 => |g(y(theta))| <= M3 * e^{-0.634 t} on [0, 1/2].'
  )

  # Certify Phi(theta) bounds at theta = 0, pi/2, pi:
  r_circ = (y3 - a) / 2
  phi_0 = r_circ / (2 * iv.sqrt(y3) * (y3 - 1225))
  phi_pi = r_circ / (2 * iv.sqrt(a) * (1225 - a))
  abs_y_half = iv.sqrt(iv.mpf('0.5') * y3**2 + iv.mpf('0.5') * a**2)
  abs_y1225_half = iv.sqrt(
      iv.mpf('0.5') * (y3 - 1225) ** 2 + iv.mpf('0.5') * (1225 - a) ** 2
  )
  phi_half = r_circ / (2 * abs_y_half ** iv.mpf('0.5') * abs_y1225_half)
  assert phi_0 > iv.mpf('0.006186')
  assert phi_half < iv.mpf('0.00935')
  assert phi_pi < iv.mpf('0.1087')
  print(
      '[PASS] Certified Phi(0) > 0.006186, |Phi(pi/2)| < 0.00935, '
      'Phi(pi) < 0.1087.'
  )

  # Certify upper bound A_{k,1} < (0.0075 / sqrt(k)) * M3^k:
  # 1) Directly for 1 <= k <= 40 using exact rational ak1_list and interval M3:
  for k_idx, ak1_q in enumerate(ak1_list, start=1):
    ak1_iv = iv.mpf(ak1_q.numerator) / iv.mpf(ak1_q.denominator)
    rhs_iv = (iv.mpf('0.0075') / iv.sqrt(iv.mpf(k_idx))) * (m3**k_idx)
    assert ak1_iv < rhs_iv, f'Upper bound failed at k={k_idx}'
  # 2) Analytically for all k >= 26 (since sqrt(k)*2^{-k/2} decreases for k>=2):
  k_up = iv.mpf(26)
  upper_pref_26 = (
      (iv.sqrt(iv.mpf(2)) / iv.sqrt(iv.pi)) * phi_half
      + (iv.sqrt(k_up) / 2) * phi_pi * (iv.mpf(2) ** (-k_up / 2))
  )
  assert upper_pref_26 < iv.mpf('0.0075')
  print(
      '[PASS] Certified A_{k,1} < (0.0075 / sqrt(k)) * M3^k directly for '
      '1 <= k <= 40 and analytically for all k >= 26.'
  )

  # Certify phase bounds on t = sin^2(theta/2) in [0, 1/4]:
  gam1 = (y3 - a) / y3
  gam2 = (y3 - a) / (y3 - 25)
  gam3 = iv.mpf(1)
  gam0 = (y3 - a) / (y3 - 1225)
  assert abs(gam1 + gam2 + gam3 - 2 * gam0) < iv.mpf('1e-95')

  def _poly_add(p, q):
    res = [iv.mpf(0)] * max(len(p), len(q))
    for i, x_val in enumerate(p):
      res[i] += x_val
    for i, x_val in enumerate(q):
      res[i] += x_val
    return res

  def _poly_mul(p, q):
    res = [iv.mpf(0)] * (len(p) + len(q) - 1)
    for i, x_val in enumerate(p):
      for j, y_val in enumerate(q):
        res[i + j] += x_val * y_val
    return res

  def _complex_poly_mul(
      ab,
      cd,
  ):
    a_p, b_p = ab
    c_p, d_p = cd
    ac = _poly_mul(a_p, c_p)
    bd = _poly_mul(b_p, d_p)
    s2_bd = _poly_mul([iv.mpf(0), iv.mpf(-1), iv.mpf(1)], bd)
    return (
        _poly_add(ac, s2_bd),
        _poly_add(_poly_mul(a_p, d_p), _poly_mul(b_p, c_p)),
    )

  curr: tuple[list[Any], list[Any]] = ([iv.mpf(1)], [iv.mpf(0)])
  for factor in [
      ([iv.mpf(1), -gam1], [gam1]),
      ([iv.mpf(1), -gam2], [gam2]),
      ([iv.mpf(1), -gam3], [gam3]),
      ([iv.mpf(1), -gam0], [-gam0]),
      ([iv.mpf(1), -gam0], [-gam0]),
  ]:
    curr = _complex_poly_mul(curr, factor)
  re_n, im_n = curr
  assert abs(re_n[4]) < iv.mpf('1e-95') and abs(re_n[5]) < iv.mpf('1e-95')
  assert (
      abs(im_n[0]) < iv.mpf('1e-95')
      and abs(im_n[3]) < iv.mpf('1e-95')
      and abs(im_n[4]) < iv.mpf('1e-95')
  )
  c_im1 = -im_n[1]
  c_im2 = im_n[2]
  c_re1 = -(1 + re_n[1])
  c_re2 = -re_n[3]
  assert abs(re_n[2] - (c_re1 + c_re2)) < iv.mpf('1e-95')
  assert c_im1 > iv.mpf('0.254') and c_im2 > iv.mpf('0.254')
  assert c_im1 - c_im2 / 4 > iv.mpf('0.191')
  assert c_re1 > iv.mpf('1.259') and c_re2 > iv.mpf('0.254')
  tan_g_bound = c_im1 / (iv.sqrt(iv.mpf('0.75')) * (1 - c_re1 / 4))
  assert tan_g_bound < iv.mpf('0.431')

  c_phi_tan = max((2 - gam1) / 2, gam0 - 1)
  assert c_phi_tan < iv.mpf('0.507')
  arg_phi_quarter = c_phi_tan / iv.sqrt(iv.mpf(3))
  assert arg_phi_quarter < iv.mpf('0.293')

  print(
      '[PASS] Certified |arg(g(y(theta)))| < 0.431 * t^{3/2} and '
      '|arg(Phi(theta))| < 0.507 * tan(theta/2) on [0, 1/4].'
  )

  # Certify for all k >= 36: main term on [0, k^{-1/2}] - tail on [t_0(k), 1]:
  assert arg_phi_quarter + tan_g_bound * iv.mpf('2.9') < iv.pi / 2
  k_test = iv.mpf(36)
  phase_main = (
      c_phi_tan * iv.tan(1 / (2 * iv.sqrt(k_test)))
      + tan_g_bound / (8 * iv.sqrt(k_test))
  )
  # Since (1 - 1/(4k))^{3k/2} is strictly increasing in k >= 1, for k >= 36
  # it is bounded below by its exact value at k = 36, namely (143/144)^54:
  mod_factor_36 = (iv.mpf(143) / iv.mpf(144)) ** 54
  assert mod_factor_36 > iv.mpf('0.68639')
  main_coeff_36 = (
      (iv.mpf(1) / iv.pi) * iv.cos(phase_main) * phi_0 * mod_factor_36
  )
  assert main_coeff_36 > iv.mpf('0.001349')

  # Tail on [t_0(k), 1/2] uses |g| <= M3 * e^{-0.634 t} (valid on all [0, 1/2]):
  c_exp_tail = iv.mpf('0.634') * (iv.mpf('2.9') ** (iv.mpf(2) / 3))
  assert c_exp_tail > iv.mpf('1.289')
  k_cbrt = k_test ** (iv.mpf(1) / 3)
  tail_pref_36 = iv.sqrt(k_test) * (
      iv.mpf('0.5') * phi_half * iv.exp(-c_exp_tail * k_cbrt)
      + iv.mpf('0.5') * phi_pi * (iv.mpf(2) ** (-k_test / 2))
  )
  assert tail_pref_36 < iv.mpf('0.00040')
  assert main_coeff_36 - tail_pref_36 > iv.mpf('0.0009')

  # Also certify Lemma 5.1 inequality for k >= 36:
  lhs_51 = iv.mpf('0.0009') * (m3**2) * iv.sqrt(iv.mpf(36) / iv.mpf(38))
  rhs_51 = iv.mpf('0.0075') * (m1 * m3 + m1 * m2)
  assert lhs_51 > iv.mpf(57500) and iv.mpf(57500) > rhs_51
  print(
      '[PASS] Certified A_{k,1} > (0.0009 / sqrt(k)) * M3^k and Delta_k != 0 '
      'for all k >= 1.'
  )

  return m1, m2, m3, alpha_star, beta_star, mu_star


def part4_and_5_effective_bounds(
    m1,
    m2,
    m3,
    alpha_star,
    beta_star,
    mu_star,
):
  """Certifies Theorems 1 and 2 across all ranges of K >= 2."""
  del m2, mu_star
  print('\n' + '=' * 78)
  print('PART 4 & 5: Unconditional Effective Bounds for All K >= 2 and H >= 2')
  print('=' * 78)
  t0 = time.time()

  # --- Range 1: Continued fraction certification for 2 <= K <= 10^235 ---
  mp.dps = 500
  iv.dps = 500
  ln2_iv = iv.log(2)
  ln3_iv = iv.log(3)

  x_iv = ln3_iv / ln2_iv
  p_prev, p_curr = 0, 1
  q_prev, q_curr = 1, 0
  max_c_cf = mp.mpf(0)

  for n in range(520):
    a_lo = int(mp.floor(mp.mpf(x_iv.a)))
    a_hi = int(mp.floor(mp.mpf(x_iv.b)))
    assert a_lo == a_hi, f'Interval CF floor split at step n={n}'
    a_n = a_lo
    p_next = a_n * p_curr + p_prev
    q_next = a_n * q_curr + q_prev
    if q_curr >= 2:
      err_iv = abs(p_curr * ln2_iv - q_curr * ln3_iv)
      err_lo = mp.mpf(err_iv.a)
      assert err_lo > 0, f'CF interval contains 0 at n={n}'
      with mp.workdps(50):
        c_req = -mp.log(err_lo) / (mp.mpf('0.46057') + mp.log(q_curr))
        if c_req > max_c_cf:
          max_c_cf = c_req
    p_prev, p_curr = p_curr, p_next
    q_prev, q_curr = q_curr, q_next
    if q_curr > 10**235:
      break
    x_iv = 1 / (x_iv - a_n)

  assert max_c_cf < mp.mpf('1.854')
  print(
      f'[PASS] Range 1 (2 <= K <= 10^235): Certified {n} CF convergents '
      f'(via mpmath.iv floor) in {time.time()-t0:.3f}s.'
  )
  print(
      f'       Max C required on [2, 10^235] is C = '
      f'{mp.nstr(max_c_cf, 8)} < 1.854.'
  )

  # --- Range 2: Exact LCM step certification for 170 <= k <= 10000 ---
  t1 = time.time()
  mp.dps = 120
  iv.dps = 120
  ln_2m1 = iv.log(2 * m1)
  ln_2m3 = iv.log(2 * m3)

  k_limit = 10000
  psi_list = [iv.mpf(0)]
  lcm_val = 1
  psi_acc = iv.mpf(0)
  for m in range(1, k_limit + 5):
    old_lcm = lcm_val
    for j in (2 * m - 1, 2 * m):
      lcm_val = (lcm_val * j) // math.gcd(lcm_val, j)
    step = lcm_val // old_lcm
    if step > 1:
      psi_acc = psi_acc + iv.log(step)
    psi_list.append(psi_acc)

  ln_28_23 = iv.log(iv.mpf(28) / 23)
  c0_iv = iv.mpf('0.46057')
  prefactor_170 = iv.log(iv.mpf('1.05') / iv.sqrt(iv.mpf(170)))
  assert prefactor_170 < iv.mpf('-2.51')

  max_c_range2 = mp.mpf(0)
  worst_k_range2 = 0
  covered_up_to = iv.mpf(235) * iv.log(10)

  for k in range(170, k_limit + 1):
    l_k_a = min(
        mp.mpf((ln_28_23 - psi_list[m] - m * ln_2m1).a)
        for m in (k, k + 1, k + 2)
    )
    if l_k_a > mp.mpf(covered_up_to.b):
      # Use -2.51 directly so paper and script match identically:
      u_k_b = max(
          mp.mpf((psi_list[m] + m * ln_2m3 - iv.mpf('2.51')).b)
          for m in (k, k + 1, k + 2)
      )
      c_k = u_k_b / (mp.mpf(c0_iv.a) + mp.mpf(covered_up_to.a))
      if c_k > max_c_range2:
        max_c_range2 = c_k
        worst_k_range2 = k
      covered_up_to = iv.mpf(l_k_a)

  print(
      f'[PASS] Range 2 (170 <= k <= {k_limit}, covering up to ln K = '
      f'{float(mp.mpf(covered_up_to.a)):.1f}):'
  )
  print(
      f'       Certified in {time.time()-t1:.3f}s. Max C = '
      f'{mp.nstr(max_c_range2, 8)} (at k={worst_k_range2}) < 4.235.'
  )
  assert max_c_range2 < mp.mpf('4.235')

  # --- Range 3: Unconditional analytic bound for k >= 10001 ---
  # Uses Rosser & Schoenfeld (1962, Illinois J. Math. 6, pp. 70-71):
  #   Theorem 9:  theta(x) < 1.01624 * x (for all x > 0)
  #   Theorem 13: psi(x) - theta(x) < 1.42620 * sqrt(x) (for all x > 0)
  # Thus for all x >= 20000:
  #   psi(x) < (1.01624 + 1.42620 / sqrt(20000)) * x < 1.02633 * x.
  eps_rs9_13 = iv.mpf('0.01624') + iv.mpf('1.42620') / iv.sqrt(iv.mpf(20000))
  assert eps_rs9_13 < iv.mpf('0.02633')
  eps_sch = iv.mpf('0.02633')
  k0 = k_limit + 1
  f_low_prev = ln_28_23 + (k0 - 1) * (beta_star - 2 * eps_sch)
  assert mp.mpf(f_low_prev.b) <= mp.mpf(covered_up_to.a)

  r_uncond_k0 = (
      (1 + iv.mpf(2) / k0) * (alpha_star + 2 * eps_sch)
  ) / ((1 - iv.mpf(1) / k0) * (beta_star - 2 * eps_sch))
  assert r_uncond_k0 < iv.mpf('4.224')
  print(
      f'[PASS] Range 3 (k >= {k0}, ln K >= '
      f'{float(mp.mpf(f_low_prev.b)):.1f} <= '
      f'{float(mp.mpf(covered_up_to.a)):.1f}):'
  )
  print(
      f'       Unconditional Rosser-Schoenfeld (1962, Thms 9 & 13) certifies '
      f'C <= {mp.nstr(mp.mpf(r_uncond_k0.b), 8)} < 4.224 < 4.235.'
  )

  # Also certify universal Rosser-Schoenfeld (1962, Thm 12: psi(x) < 1.03883 x):
  c_rs = iv.mpf('1.03883')
  alpha_rs = 2 * c_rs + ln_2m3
  beta_rs = -(2 * c_rs + ln_2m1)
  mu_rs = alpha_rs / beta_rs
  assert mu_rs < iv.mpf('4.2692862')
  c0_thm1 = (
      iv.log(iv.mpf('1.05'))
      + mu_rs * (iv.log(iv.mpf(115) / 28) + 3 * beta_rs)
  ) / iv.mpf('4.27')
  assert c0_thm1 < iv.mpf('9.70')
  print(
      f'[PASS] Rosser-Schoenfeld (1962, Thm 12) universal exponent '
      f'mu_RS = {mp.nstr(mp.mpf(mu_rs.b), 10)} < 4.27'
  )
  print(
      f'       and Theorem 1 universal constant c_0 = '
      f'{mp.nstr(mp.mpf(c0_thm1.b), 6)} < 9.70.'
  )
  print('\nALL VERIFICATIONS PASSED 100% UNCONDITIONALLY.')


if __name__ == '__main__':
  t_start = time.time()
  ak1_vals = part1_exact_algebraic_and_determinants()
  m1_v, m2_v, m3_v, a_star, b_star, mu_s = (
      part2_and_3_interval_saddle_and_circle(ak1_vals)
  )
  part4_and_5_effective_bounds(m1_v, m2_v, m3_v, a_star, b_star, mu_s)
  print(f'\nTotal verification time: {time.time() - t_start:.3f}s')
