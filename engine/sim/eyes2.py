"""Eye model, visual stimuli and the L1/L2 temporal-contrast encoder for the eyes-only escape test (part 2).

Pure numpy / scipy / pandas. job_part2.py imports it on the Colab runtime; the stimulus and encoder functions are also
tested locally on a synthetic lattice (test_eyes2_local.py, light).

EYE MODEL -- OUR APPROXIMATION, not a measured eye map:
 1. Cells: MaleCNS types L1 and L2 that carry assignedOlHex1/2 (optic-lobe column coordinates); side by the part 1 rule
    (somaSide, else rootSide). A column = a distinct (side, hex1, hex2) among those cells.
 2. Lattice: axial hex coordinates -> plane with unit column spacing: x = h1 + s*h2/2, y = h2*sqrt(3)/2, with s = -1 if
    the two hex axes are 120 deg apart (6 nearest neighbours at offsets +-(1,0), +-(0,1), +-(1,1)) and s = +1 if they are
    60 deg apart (+-(1,-1) instead of +-(1,1)). Decided from the wiring (convention_test): synapses between hex-annotated
    cells in columns at offset +-(1,1) versus +-(1,-1); a true neighbour offset carries far more synapses.
 3. Orientation of each eye from T4 wiring (the idea is from DOOM-x-Fly flybrain/vision/geometry.py, which has no licence:
    reimplemented here). Literature claims [C]: T4 dendrites point against the cell's preferred direction, with Mi9
    inputs at the distal tip and Mi4/C3 inputs at the base, so centroid(Mi9 inputs) - centroid(Mi4 + C3 inputs) points
    to the side from which preferred-direction motion comes; T4a prefers front-to-back, T4b back-to-front, T4c upward and
    T4d downward motion (Maisak et al. 2013). Hence front = unit(mean d(T4a) - mean d(T4b)) and
    up = unit(mean d(T4d) - mean d(T4c)), made orthogonal to front. T5 (Tm9 vs Tm1 + Tm2 + Tm4) is a cross-check only.
 4. Angles: a = P99(xy . front) - xy . front (columns behind the eye's front edge), e = xy . up - mean(xy . up);
    azimuth = side_sign * (-overlap/2 + spacing * a), elevation = spacing * e, with spacing 5 deg, overlap 10 deg and
    side_sign -1 for the left eye (negative azimuth) and +1 for the right eye. (az, el) are then used as spherical
    angles: direction = (cos el sin az, sin el, cos el cos az).

STIMULI: luminance per column in [0, 1] at 1 ms steps (bin k = [k, k+1) ms, sampled at its midpoint), bright background
1.0, dark objects 0.0, seen through a Gaussian acceptance of FWHM 5 deg (coverage of the dark object = the fraction of
that Gaussian that falls inside it; planar approximation around the column direction).

ENCODER (BEXAI DoomFly's L1 = ON / L2 = OFF idea, reimplemented; their repo has no licence): per column, the luminance L is
low-passed with tau 20 ms (Lf[k] = Lf[k-1] + alpha (L[k] - Lf[k-1]), alpha = 1 - exp(-1 ms / tau), Lf[-1] = L[0], so a
static first frame gives no onset transient); dLf/dt = (Lf[k] - Lf[k-1]) / 1 ms in 1/s;
L1 rate = min(cap, g * max(0, dLf/dt)), L2 rate = min(cap, g * max(0, -dLf/dt)), cap 150 Hz; rates below the floor
(0.5 Hz) are set to 0 (cuts the exponential tail, so a static image gives exactly zero input). Each simulator chunk
(1.8 ms) gets the exact time-average of the piecewise-constant 1 ms rates it overlaps.
"""
import math

import numpy as np

SQ3 = math.sqrt(3.0)
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


# ------------------------------------------------------------------------------------------------ lattice and eye model
def lattice_xy(h1, h2, conv):
    """Axial hex (h1, h2) -> plane (unit spacing). conv '120': x = h1 - h2/2; conv '60': x = h1 + h2/2; y = h2 sqrt3/2."""
    h1 = np.asarray(h1, np.float64)
    h2 = np.asarray(h2, np.float64)
    s = -0.5 if conv == '120' else 0.5
    return np.stack([h1 + s * h2, h2 * SQ3 / 2.0], -1)


def offset_table(H1, H2, side, pre, post, w, rng=3):
    """|synapses| between hex-annotated cells of the same side, tallied by column offset (post - pre), per side.
    H1/H2/side: per-neuron arrays (-1 = no hex / no side). Returns {side: {'d1,d2': [synapses, connections]}}."""
    has = (H1 >= 0) & (side >= 0)
    m = has[pre] & has[post]
    m &= side[pre] == side[post]
    p, q, ww = pre[m], post[m], w[m]
    d1 = H1[q] - H1[p]
    d2 = H2[q] - H2[p]
    sd = side[p]
    out = {}
    for s in (0, 1):
        o = {}
        for a in range(-rng, rng + 1):
            for b in range(-rng, rng + 1):
                k = (sd == s) & (d1 == a) & (d2 == b)
                o[f'{a},{b}'] = [int(ww[k].sum()), int(k.sum())]
        out['LR'[s]] = o
    return out


def convention_from_table(tab, thr=1.5):
    """Nearest-neighbour third axis from the offset table: +-(1,1) (axes 120 deg apart) or +-(1,-1) (60 deg)."""
    res = {}
    tot_pp, tot_pm = 0, 0
    for s, o in tab.items():
        pp = o['1,1'][0] + o['-1,-1'][0]
        pm = o['1,-1'][0] + o['-1,1'][0]
        ax = o['1,0'][0] + o['-1,0'][0] + o['0,1'][0] + o['0,-1'][0]
        res[s] = dict(w_pp=pp, w_pm=pm, w_axes_mean_pair=round(ax / 2.0, 1), ratio_pp_over_pm=round(pp / max(pm, 1), 3))
        tot_pp += pp
        tot_pm += pm
    r = tot_pp / max(tot_pm, 1)
    if r >= thr:
        conv, how = '120', f'+-(1,1) carries {r:.2f}x the synapses of +-(1,-1): axes 120 deg apart'
    elif r <= 1.0 / thr:
        conv, how = '60', f'+-(1,-1) carries {1 / max(r, 1e-9):.2f}x the synapses of +-(1,1): axes 60 deg apart'
    else:
        conv, how = None, f'ambiguous (ratio {r:.2f})'
    return conv, how, res, round(r, 4)


def aspect_ratio(xy):
    p = xy - xy.mean(0)
    sv = np.linalg.svd(p, compute_uv=False)
    return float(sv[0] / max(sv[1], 1e-9))


def centroid_offsets(pre, post, w, pre_xy, pre_is_tip, pre_is_base, cells):
    """Per post cell in `cells`: weighted centroid(tip inputs) - weighted centroid(base inputs). Returns [k, 2] for the
    cells that have both kinds of input."""
    cells = np.asarray(cells, np.int64)
    if len(cells) == 0:
        return np.zeros((0, 2))
    pos = np.full(int(max(cells.max(), post.max())) + 1, -1, np.int64)
    pos[cells] = np.arange(len(cells))
    k = pos[post] if len(post) else np.zeros(0, np.int64)
    ok = k >= 0
    out = {}
    for name, sel in (('tip', pre_is_tip), ('base', pre_is_base)):
        m = ok & sel
        ww = w[m].astype(np.float64)
        sx = np.bincount(k[m], weights=ww * pre_xy[m, 0], minlength=len(cells))
        sy = np.bincount(k[m], weights=ww * pre_xy[m, 1], minlength=len(cells))
        sw = np.bincount(k[m], weights=ww, minlength=len(cells))
        out[name] = (sx, sy, sw)
    tx, ty, tw = out['tip']
    bx, by, bw = out['base']
    both = (tw > 0) & (bw > 0)
    d = np.stack([tx[both] / tw[both] - bx[both] / bw[both], ty[both] / tw[both] - by[both] / bw[both]], 1)
    return d


def unit(v):
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def frame_from_subtypes(dmean, fam='T4'):
    """front = unit(d_a - d_b), up = unit(d_d - d_c) orthogonalised to front. dmean: {'T4a': [x, y], ...}."""
    if any(dmean.get(fam + s) is None for s in 'abcd'):
        return None
    da, db, dc, dd = (np.asarray(dmean[fam + s]) for s in 'abcd')
    f_raw = (da - db) / 2.0
    u_raw = (dd - dc) / 2.0
    front = unit(f_raw)
    up = unit(u_raw - np.dot(u_raw, front) * front)
    cos_fu = float(np.dot(unit(f_raw), unit(u_raw)))
    return dict(front=front.tolist(), up=up.tolist(), f_raw=f_raw.tolist(), u_raw=u_raw.tolist(),
                f_raw_len=float(np.linalg.norm(f_raw)), u_raw_len=float(np.linalg.norm(u_raw)),
                cos_front_up_raw=round(cos_fu, 4), angle_front_up_raw_deg=round(math.degrees(math.acos(max(-1, min(1, cos_fu)))), 2))


def angles(xy, front, up, side_sign, spacing=5.0, overlap=10.0, front_pct=99.0):
    pf = np.dot(xy, np.asarray(front))
    pu = np.dot(xy, np.asarray(up))
    a = np.percentile(pf, front_pct) - pf
    e = pu - pu.mean()
    az = side_sign * (-overlap / 2.0 + spacing * a)
    el = spacing * e
    return az, el


def directions(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], -1)


def ang_dist_deg(az1, el1, az0, el0):
    """Great-circle distance (deg) between (az1, el1) arrays and the point (az0, el0)."""
    a1, e1, a0, e0 = np.radians(az1), np.radians(el1), math.radians(az0), math.radians(el0)
    c = np.sin(e1) * math.sin(e0) + np.cos(e1) * math.cos(e0) * np.cos(a1 - a0)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _stats(x):
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), mean=round(float(x.mean()), 4), median=round(float(np.median(x)), 4),
                p10=round(float(np.percentile(x, 10)), 4), p90=round(float(np.percentile(x, 90)), 4),
                min=round(float(x.min()), 4), max=round(float(x.max()), 4))


def build_eye(ty, side_code, H1, H2, pre, post, w, cfg, log=print):
    """The eye model (module docstring). ty: MaleCNS type per neuron (str array [n]); side_code: 0 = L, 1 = R, -1 other;
    H1/H2: hex coordinates (-1 = none); pre/post/w: edges with w = |synapse count|. Returns (summary, arrays)."""
    ty = np.asarray(ty).astype(str)
    side_code = np.asarray(side_code, np.int64)
    H1 = np.asarray(H1, np.int64)
    H2 = np.asarray(H2, np.int64)
    pre = np.asarray(pre, np.int64)
    post = np.asarray(post, np.int64)
    w = np.abs(np.asarray(w, np.int64))
    S = dict(approximation=('OUR APPROXIMATION of the eye: a planar hex lattice from the MaleCNS column coordinates, '
                            'oriented by T4 wiring, with uniform 5 deg spacing; not a measured eye map'))
    has = (H1 >= 0) & (H2 >= 0) & (side_code >= 0)
    S['hex_cells_by_type'] = {t: [int(((ty == t) & has & (side_code == 0)).sum()), int(((ty == t) & has & (side_code == 1)).sum())]
                              for t in sorted(set(ty[has]))}
    # 1. lattice convention from the wiring
    tab = offset_table(H1, H2, side_code, pre, post, w)
    conv, how, per_side, ratio = convention_from_table(tab, cfg['convention_ratio_threshold'])
    lt = np.isin(ty, ['L1', 'L2'])
    cell_idx = np.flatnonzero(lt & has)
    keys = np.stack([side_code[cell_idx], H1[cell_idx], H2[cell_idx]], 1)
    ukeys, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    col_side, col_h = ukeys[:, 0].astype(np.int64), ukeys[:, 1:].astype(np.int64)
    asp = {c: [round(aspect_ratio(lattice_xy(col_h[col_side == s, 0], col_h[col_side == s, 1], c)), 3) for s in (0, 1)]
           for c in ('120', '60')}
    flag = None
    if conv is None:
        conv = min(('120', '60'), key=lambda c: sum(asp[c]))
        flag = f'convention ambiguous from wiring; fallback to the more compact column cloud ({conv})'
    S['lattice'] = dict(convention=conv, decided_by=how, ratio_pp_over_pm=ratio, per_side=per_side,
                        aspect_ratio_by_convention_LR=asp, offset_table=tab, flag=flag,
                        formula=f"x = h1 {'-' if conv == '120' else '+'} h2/2, y = h2 * sqrt(3)/2 (unit = one column spacing)")
    log('lattice', conv, how, 'aspect', asp)
    # 2. orientation per eye from T4 (T5 cross-check)
    xy_all = np.full((len(ty), 2), np.nan)
    xy_all[has] = lattice_xy(H1[has], H2[has], conv)
    fams = {'T4': (['Mi9'], ['Mi4', 'C3']), 'T5': (['Tm9'], ['Tm1', 'Tm2', 'Tm4'])}
    is_post = np.isin(ty, [f + s for f in fams for s in 'abcd'])
    is_tb = has & np.isin(ty, ['Mi9', 'Mi4', 'C3', 'Tm9', 'Tm1', 'Tm2', 'Tm4'])
    m = is_post[post] & is_tb[pre] & (side_code[pre] == side_code[post])
    ep, eq, ew = pre[m], post[m], w[m]
    exy = xy_all[ep]
    ety = ty[ep]
    frames, ev = {}, {}
    for s in (0, 1):
        evs = {}
        for fam, (tip, base) in fams.items():
            dmean = {}
            for sub in 'abcd':
                cells = np.flatnonzero((ty == fam + sub) & (side_code == s))
                d = centroid_offsets(ep, eq, ew, exy, np.isin(ety, tip), np.isin(ety, base), cells)
                dmean[fam + sub] = d.mean(0).tolist() if len(d) >= cfg['frame_min_cells'] else None
                evs[fam + sub] = dict(n_cells=int(len(cells)), n_with_both=int(len(d)),
                                      mean=None if len(d) == 0 else [round(v, 4) for v in d.mean(0)],
                                      sd=None if len(d) < 2 else [round(v, 4) for v in d.std(0, ddof=1)])
            evs[fam + '_frame'] = frame_from_subtypes(dmean, fam)
        f4, f5 = evs['T4_frame'], evs['T5_frame']
        use, fl = None, None
        if f4 is not None and abs(f4['cos_front_up_raw']) <= cfg['frame_max_abs_cos']:
            use = ('T4', np.array(f4['front']), np.array(f4['up']))
        elif f5 is not None and abs(f5['cos_front_up_raw']) <= cfg['frame_max_abs_cos']:
            use, fl = ('T5', np.array(f5['front']), np.array(f5['up'])), 'T4 evidence missing or inconsistent: T5 frame used'
        else:
            xy = lattice_xy(col_h[col_side == s, 0], col_h[col_side == s, 1], conv)
            _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
            up = vt[0] if vt[0][1] >= 0 else -vt[0]
            front = np.array([up[1], -up[0]])
            use, fl = ('PCA', front, up), 'NO wiring frame: PCA fallback (front/back sign arbitrary)'
        if f4 is not None and f5 is not None:
            evs['T5_vs_T4_cos'] = dict(front=round(float(np.dot(f5['front'], f4['front'])), 4),
                                       up=round(float(np.dot(f5['up'], f4['up'])), 4))
        frames[s] = use
        evs['frame_used'] = dict(source=use[0], front=[round(v, 5) for v in use[1]], up=[round(v, 5) for v in use[2]], flag=fl)
        ev['LR'[s]] = evs
        log('frame', 'LR'[s], evs['frame_used'], 'T5 vs T4', evs.get('T5_vs_T4_cos'))
    S['orientation'] = ev
    # 3. angles
    col_xy = lattice_xy(col_h[:, 0], col_h[:, 1], conv)
    col_az = np.zeros(len(col_side))
    col_el = np.zeros(len(col_side))
    for s in (0, 1):
        mm = col_side == s
        az, el = angles(col_xy[mm], frames[s][1], frames[s][2], -1.0 if s == 0 else 1.0, cfg['spacing_deg'],
                        cfg['overlap_deg'], cfg['front_percentile'])
        col_az[mm], col_el[mm] = az, el
    S['angles'] = dict(formula=('a = P99(xy.front) - xy.front; e = xy.up - mean(xy.up); azimuth = side_sign * (-overlap/2 + '
                                'spacing * a); elevation = spacing * e; side_sign = -1 (left eye), +1 (right eye)'),
                       spacing_deg=cfg['spacing_deg'], overlap_deg=cfg['overlap_deg'], front_percentile=cfg['front_percentile'],
                       per_side={'LR'[s]: dict(n_columns=int((col_side == s).sum()), az=_stats(col_az[col_side == s]),
                                               el=_stats(col_el[col_side == s])) for s in (0, 1)})
    # 4. cells, partners (mirror), hex columns of every hex cell, R1-R6 columns
    cdict = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(ukeys.tolist())}
    partner = np.array([cdict.get((1 - int(s), int(a), int(b)), -1) for s, a, b in ukeys.tolist()], np.int64)
    pm = partner >= 0
    S['mirror'] = dict(rule='left column (h1, h2) <-> right column (h1, h2)', columns_with_partner=[
        int((pm & (col_side == 0)).sum()), int((pm & (col_side == 1)).sum())],
        abs_az_sum_deg=_stats(np.abs(col_az[pm] + col_az[partner[pm]])),
        abs_el_diff_deg=_stats(np.abs(col_el[pm] - col_el[partner[pm]])),
        note='az_L(h) = -az_R(h) and el_L(h) = el_R(h) if the two eyes use mirror-consistent coordinates')
    hex_col = np.full(len(ty), -1, np.int64)
    hi = np.flatnonzero(has)
    hex_col[hi] = [cdict.get((int(side_code[i]), int(H1[i]), int(H2[i])), -1) for i in hi]
    no_hex = {t: [int(((ty == t) & ~has & (side_code == s)).sum()) for s in (0, 1)] for t in ('L1', 'L2')}
    S['cells'] = dict(L1_L2_with_hex={t: [int(((ty[cell_idx] == t) & (side_code[cell_idx] == s)).sum()) for s in (0, 1)]
                                      for t in ('L1', 'L2')},
                      L1_L2_without_hex_not_driven=no_hex,
                      columns_LR=[int((col_side == 0).sum()), int((col_side == 1).sum())])
    is_r = (ty == cfg['photoreceptor_type']) & (side_code >= 0)
    mr = is_r[pre] & has[post] & (side_code[pre] == side_code[post])
    rp, rq, rw = pre[mr], post[mr], w[mr]
    r_idx = np.flatnonzero(is_r)
    r_col = np.full(len(r_idx), -1, np.int64)
    if len(rp):
        order = np.lexsort((-rw, rp))
        rp2, rq2 = rp[order], rq[order]
        first = np.r_[True, rp2[1:] != rp2[:-1]]
        best = dict(zip(rp2[first].tolist(), rq2[first].tolist()))
        r_col = np.array([hex_col[best[i]] if i in best else -1 for i in r_idx.tolist()], np.int64)
    rl = {}
    for t in ('L1', 'L2'):
        tt = ty[rq] == t
        rl[t] = dict(synapses_LR=[int(rw[tt & (side_code[rq] == s)].sum()) for s in (0, 1)],
                     cells_with_input_LR=[int(len(np.unique(rq[tt & (side_code[rq] == s)]))) for s in (0, 1)])
    S['photoreceptors'] = dict(type=cfg['photoreceptor_type'],
                               n_LR=[int((is_r & (side_code == s)).sum()) for s in (0, 1)],
                               with_column_LR=[int(((r_col >= 0) & (side_code[r_idx] == s)).sum()) for s in (0, 1)],
                               to_L1_L2=rl, column_rule='hex column of the hex-annotated postsynaptic cell with the most synapses (same side)')
    A = dict(col_side=col_side, col_h=col_h, col_xy=col_xy, col_az=col_az, col_el=col_el, col_partner=partner,
             cell_idx=cell_idx, cell_col=inv.astype(np.int64), cell_is_l1=(ty[cell_idx] == 'L1'),
             cell_side=side_code[cell_idx], hex_col=hex_col, r_idx=r_idx, r_col=r_col)
    return S, A


# ------------------------------------------------------------------------------------------------ stimuli
def t_ms(T=1500):
    return np.arange(T, dtype=np.float64) + 0.5


def loom_rho_deg(t, a_ms=40.0, tc_ms=1000.0, cap_deg=180.0):
    """Angular RADIUS (deg) of the looming disc: theta = 2 atan(a / (tc - t)), capped at cap_deg; theta = cap from tc on."""
    t = np.asarray(t, np.float64)
    th = np.where(t < tc_ms, 2.0 * np.degrees(np.arctan(a_ms / np.maximum(tc_ms - t, 1e-9))), cap_deg)
    return np.minimum(th, cap_deg) / 2.0


def disc_coverage(d_deg, rho_deg, fwhm_deg=5.0):
    """Fraction of a 2D Gaussian acceptance (FWHM) centred at distance d from a disc's centre that lies inside the disc of
    radius rho (planar approximation): the non-central chi-square CDF chndtr((rho/s)^2, 2, (d/s)^2)."""
    from scipy.special import chndtr
    s = fwhm_deg * FWHM_TO_SIGMA
    d = np.asarray(d_deg, np.float64)
    r = np.broadcast_to(np.asarray(rho_deg, np.float64), np.broadcast(d, rho_deg).shape)
    d = np.broadcast_to(d, r.shape)
    out = np.empty(r.shape)
    inside = (r - d) > 7.0 * s
    outside = (d - r) > 7.0 * s
    tiny = r <= 1e-9
    out[inside] = 1.0
    out[outside | tiny] = 0.0
    mid = ~(inside | outside | tiny)
    if mid.any():
        out[mid] = chndtr((r[mid] / s) ** 2, 2.0, (d[mid] / s) ** 2)
    return np.clip(out, 0.0, 1.0)


def lum_loom(col_az, col_el, az0, el0=0.0, T=1500, a_ms=40.0, tc_ms=1000.0, cap_deg=180.0, fwhm_deg=5.0):
    t = t_ms(T)
    rho = loom_rho_deg(t, a_ms, tc_ms, cap_deg)                  # [T]
    d = ang_dist_deg(col_az, col_el, az0, el0)                    # [C]
    return 1.0 - disc_coverage(d[None, :], rho[:, None], fwhm_deg)


def lum_recede(col_az, col_el, az0, el0=0.0, T=1500, **kw):
    """Time-reversed loom over the trial: L_rec[k] = L_loom[T - 1 - k] (a 180 deg disc from t = 0, shrinking from 500 ms)."""
    return lum_loom(col_az, col_el, az0, el0, T=T, **kw)[::-1].copy()


def lum_dim_matched(lum_ref, col_side):
    """Every column of an eye gets that eye's mean luminance of the reference stimulus at each ms (same total darkening
    time course per eye, no edges, no motion)."""
    out = np.empty_like(lum_ref)
    for s in np.unique(col_side):
        m = col_side == s
        out[:, m] = lum_ref[:, m].mean(1, keepdims=True)
    return out


def lum_translate(col_az, col_el, az_start=-90.0, az_end=90.0, t_move_ms=1000.0, el0=0.0, diam_deg=20.0, T=1500,
                  fwhm_deg=5.0):
    """A dark disc (diameter diam_deg) whose centre moves along the equator from az_start to az_end during [0, t_move),
    then stays at az_end (static)."""
    t = t_ms(T)
    out = np.empty((T, len(col_az)))
    for k in range(T):
        f = min(t[k], t_move_ms) / t_move_ms
        az0 = az_start + (az_end - az_start) * f
        d = ang_dist_deg(col_az, col_el, az0, el0)
        out[k] = 1.0 - disc_coverage(d, diam_deg / 2.0, fwhm_deg)
    return out


def lum_bar(col_az, az0, width_deg=15.0, jitter_deg=2.0, jitter_hz=10.0, t_jitter_ms=1000.0, T=1500, fwhm_deg=5.0):
    """A dark vertical bar (all elevations) of width_deg centred at az0 + jitter * sin(2 pi f t) during [0, t_jitter),
    then static at az0. Coverage = Gaussian (FWHM) blur across azimuth."""
    from scipy.special import ndtr
    s = fwhm_deg * FWHM_TO_SIGMA
    t = t_ms(T)
    c = az0 + np.where(t < t_jitter_ms, jitter_deg * np.sin(2.0 * np.pi * jitter_hz * t / 1000.0), 0.0)
    az = np.asarray(col_az, np.float64)[None, :]
    cov = ndtr((c[:, None] + width_deg / 2.0 - az) / s) - ndtr((c[:, None] - width_deg / 2.0 - az) / s)
    return 1.0 - np.clip(cov, 0.0, 1.0)


def lum_flicker(n_cols, period_ms=500.0, t_on_ms=1000.0, T=1500):
    """Full-field square wave: bright for the first half period, dark for the second, during [0, t_on); bright after."""
    t = t_ms(T)
    dark = (t < t_on_ms) & (np.mod(t, period_ms) >= period_ms / 2.0)
    return np.repeat(np.where(dark, 0.0, 1.0)[:, None], n_cols, 1)


def lum_blank(n_cols, T=1500):
    return np.ones((T, n_cols))


# ------------------------------------------------------------------------------------------------ encoder
def lowpass(lum, tau_ms=20.0):
    a = 1.0 - math.exp(-1.0 / tau_ms)
    out = np.empty_like(lum)
    prev = lum[0].copy()
    for k in range(lum.shape[0]):
        prev = prev + a * (lum[k] - prev)
        out[k] = prev
    return out


def encode(lum, g, tau_ms=20.0, cap_hz=150.0, floor_hz=0.5):
    """lum [T, C] (1 ms bins) -> (on, off) rates [T, C] in Hz (L1 = ON = brightening, L2 = OFF = darkening)."""
    lf = lowpass(lum, tau_ms)
    prev = np.vstack([lum[:1], lf[:-1]])
    dl = (lf - prev) / 1e-3
    on = np.minimum(cap_hz, g * np.maximum(0.0, dl))
    off = np.minimum(cap_hz, g * np.maximum(0.0, -dl))
    on[on < floor_hz] = 0.0
    off[off < floor_hz] = 0.0
    return on, off


def chunk_matrix(T_ms, cms, nch):
    """[nch, T_ms] weights: chunk j's rate = sum_k W[j, k] * rate_1ms[k] (exact time-average over [j*cms, (j+1)*cms))."""
    W = np.zeros((nch, T_ms))
    for j in range(nch):
        t0, t1 = j * cms, (j + 1) * cms
        for k in range(int(math.floor(t0)), min(int(math.ceil(t1)), T_ms)):
            ov = min(t1, k + 1) - max(t0, k)
            if ov > 0:
                W[j, k] = ov / cms
    return W


def mirror_columns(arr, col_partner):
    """arr [T, C]; column c takes the time course of its partner column (same hex coordinates on the other eye), 0 if none."""
    out = np.zeros_like(arr)
    ok = col_partner >= 0
    out[:, ok] = arr[:, col_partner[ok]]
    return out


def cell_rates(on_c, off_c, cell_col, cell_is_l1):
    """Per-chunk column rates -> per-cell rates [nch, M] (L1 cells take ON, L2 cells take OFF)."""
    return np.where(cell_is_l1[None, :], on_c[:, cell_col], off_c[:, cell_col]).astype(np.float32)
