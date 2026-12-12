"""Prefill HC fusion: _hc_mix_pf + _hc_finish as one launch, from tri_kernels.py's own code so each part keeps its
arithmetic. Programs (g, b < NB) are _hc_mix_pf's (one block b = s*NC + c for the group's RB rows); the last of a
group's NB mix programs to arrive (an acq_rel counter, reset after) runs _hc_finish's Sinkhorn/comb part and then its
collapse + RMSNorm for the group's rows. The finish reads the complete XO/PART of the group, so it is deliberately
after the mixes (the decode fusion's collapse can run beside because it reads the input, not the mix's output)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "tfp/tri/src"))
import triton
import triton.language as tl


@triton.jit
def _ss_tree(ss):
    """tl.sum(ss) as _hc_mix_pf's 2-warp layout reduces it: each thread's pair, then the
    16-lane row's DPP row_shr 8 / 4 / 2 / 1 tree, the two rows (permlanex16), the two warps."""
    a = tl.sum(tl.reshape(ss, (64, 2)), axis=1)
    a = tl.reshape(a, (4, 2, 8))
    a = tl.sum(a, axis=1)
    a = tl.reshape(a, (4, 2, 4))
    a = tl.sum(a, axis=1)
    a = tl.reshape(a, (4, 2, 2))
    a = tl.sum(a, axis=1)
    a = tl.reshape(a, (4, 2))
    a = tl.sum(a, axis=1)
    a = tl.reshape(a, (2, 2))
    a = tl.sum(a, axis=1)
    return tl.sum(a, axis=0)


@triton.jit
def _mix_block(X, XO, G, RS, POST, COMB, FN, PART, r0, b, rows,
               WIDE: tl.constexpr, D: tl.constexpr, NB: tl.constexpr, SUB: tl.constexpr, MB: tl.constexpr,
               WORLD: tl.constexpr, POSTED: tl.constexpr, RB: tl.constexpr):
    NC: tl.constexpr = NB // 4
    KB: tl.constexpr = WIDE // NB
    s = b // NC
    c = b % NC
    k = tl.arange(0, SUB)
    m = tl.arange(0, MB)
    cs = ()
    accs = ()
    sss = ()
    for i in tl.static_range(RB):
        r = tl.minimum(r0 + i, rows - 1)
        if POSTED:
            cs = cs + (tl.load(COMB + r * 16 + 0 * 4 + s), tl.load(COMB + r * 16 + 1 * 4 + s),
                       tl.load(COMB + r * 16 + 2 * 4 + s), tl.load(COMB + r * 16 + 3 * 4 + s),
                       tl.load(POST + r * 4 + s))
        accs = accs + (tl.zeros((MB,), dtype=tl.float32), tl.zeros((MB,), dtype=tl.float32),
                       tl.zeros((MB,), dtype=tl.float32))
        sss = sss + (tl.zeros((SUB,), dtype=tl.float32),)
    for t in tl.static_range(KB // SUB):
        d = c * KB + t * SUB + k
        wk = b * KB + t * SUB + k
        w0 = tl.load(FN + (0 * MB + m)[:, None] * WIDE + wk[None, :])
        w1 = tl.load(FN + (1 * MB + m)[:, None] * WIDE + wk[None, :])
        w2 = tl.load(FN + (2 * MB + m)[:, None] * WIDE + wk[None, :])
        naccs = ()
        nsss = ()
        for i in tl.static_range(RB):
            r = tl.minimum(r0 + i, rows - 1)
            if POSTED:
                ya = tl.load(G + r * D + d)
                for q in tl.static_range(1, WORLD):
                    ya = ya + tl.load(G + q * RS + r * D + d)
                y = ya.to(tl.bfloat16).to(tl.float32)
                x0 = tl.load(X + r * WIDE + d).to(tl.float32)
                x1 = tl.load(X + r * WIDE + D + d).to(tl.float32)
                x2 = tl.load(X + r * WIDE + 2 * D + d).to(tl.float32)
                x3 = tl.load(X + r * WIDE + 3 * D + d).to(tl.float32)
                v = tl.fma(cs[5 * i + 4], y, tl.fma(cs[5 * i + 3], x3, tl.fma(cs[5 * i + 2], x2,
                                                                               tl.fma(cs[5 * i + 0], x0,
                                                                                      cs[5 * i + 1] * x1))))
                xb = v.to(tl.bfloat16)
                tl.store(XO + r * WIDE + s * D + d, xb, mask=(k < SUB) & (r0 + i < rows))
                x = xb.to(tl.float32)
            else:
                x = tl.load(X + r * WIDE + s * D + d).to(tl.float32)
            naccs = naccs + (accs[3 * i + 0] + tl.sum(w0 * x[None, :], axis=1),
                             accs[3 * i + 1] + tl.sum(w1 * x[None, :], axis=1),
                             accs[3 * i + 2] + tl.sum(w2 * x[None, :], axis=1))
            nsss = nsss + (tl.fma(x, x, sss[i]),)
        accs = naccs
        sss = nsss
    for i in tl.static_range(RB):
        ok = r0 + i < rows
        base = PART + ((r0 + i) * NB + b) * 32
        tl.store(base + 0 * MB + m, accs[3 * i + 0], mask=(m < MB) & ok)
        tl.store(base + 1 * MB + m, accs[3 * i + 1], mask=(m < MB) & ok)
        tl.store(base + 2 * MB + m, accs[3 * i + 2], mask=(m < MB) & ok)
        tl.store(base + 24, _ss_tree(sss[i]), mask=ok)


@triton.jit
def _sink_row(PART, BASE, SCALE, PRE_OUT, POST, COMB, eps, hc_eps, r, D: tl.constexpr, NB: tl.constexpr,
              ITERS: tl.constexpr):
    """_hc_finish's pre/post/comb part for row r."""
    m = tl.arange(0, 32)
    mix = tl.zeros((32,), dtype=tl.float32)
    ss = 0.0
    for b in range(NB):
        mix += tl.load(PART + (r * NB + b) * 32 + m)
        ss += tl.load(PART + (r * NB + b) * 32 + 24)
    mix = mix * (1.0 / tl.sqrt(ss / (4 * D) + eps))
    s0 = tl.load(SCALE + 0)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    base = tl.load(BASE + m, mask=m < 24, other=0.0)
    sv = tl.arange(0, 4)
    pre_l = tl.sum(tl.where(m[None, :] == sv[:, None], (mix * s0 + base)[None, :], 0.0), axis=1)
    post_l = tl.sum(tl.where(m[None, :] == (sv[:, None] + 4), (mix * s1 + base)[None, :], 0.0), axis=1)
    pre = 1.0 / (1.0 + tl.exp(-pre_l)) + hc_eps
    post = 2.0 * (1.0 / (1.0 + tl.exp(-post_l)))
    ii = tl.arange(0, 4)[:, None]
    jj = tl.arange(0, 4)[None, :]
    flat = 8 + ii * 4 + jj
    cl = tl.sum(tl.where(m[None, None, :] == flat[:, :, None], (mix * s2 + base)[None, None, :], 0.0), axis=2)
    cmax = tl.max(cl, axis=1)
    ce = tl.exp(cl - cmax[:, None])
    comb = ce / tl.sum(ce, axis=1)[:, None] + hc_eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
    for _ in range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + hc_eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
    tl.store(PRE_OUT + r * 4 + sv, pre)
    tl.store(POST + r * 4 + sv, post)
    tl.store(COMB + r * 16 + ii * 4 + jj, comb)


@triton.jit
def _fin_row(X, PRE_IN, NW, OUT, eps, r, D: tl.constexpr, BLOCK: tl.constexpr):
    """_hc_finish's collapse + RMSNorm part for row r."""
    p0 = tl.load(PRE_IN + r * 4 + 0)
    p1 = tl.load(PRE_IN + r * 4 + 1)
    p2 = tl.load(PRE_IN + r * 4 + 2)
    p3 = tl.load(PRE_IN + r * 4 + 3)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c0 in range(0, D, BLOCK):
        d = c0 + tl.arange(0, BLOCK)
        x0 = tl.load(X + r * (4 * D) + d).to(tl.float32)
        x1 = tl.load(X + r * (4 * D) + D + d).to(tl.float32)
        x2 = tl.load(X + r * (4 * D) + 2 * D + d).to(tl.float32)
        x3 = tl.load(X + r * (4 * D) + 3 * D + d).to(tl.float32)
        c = (((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3).to(tl.bfloat16).to(tl.float32)
        acc += c * c
    rinv = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / D + eps)
    for c0 in range(0, D, BLOCK):
        d = c0 + tl.arange(0, BLOCK)
        x0 = tl.load(X + r * (4 * D) + d).to(tl.float32)
        x1 = tl.load(X + r * (4 * D) + D + d).to(tl.float32)
        x2 = tl.load(X + r * (4 * D) + 2 * D + d).to(tl.float32)
        x3 = tl.load(X + r * (4 * D) + 3 * D + d).to(tl.float32)
        c = (((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3).to(tl.bfloat16).to(tl.float32)
        w = tl.load(NW + d).to(tl.float32)
        tl.store(OUT + r * D + d, (w * (c * rinv)).to(tl.bfloat16))


@triton.jit
def _hc_pre_pf_fused(X, XO, G, RS, POST, COMB, FN, PART, CNT, BASE, SCALE, PRE_IN, NW, OUT, PRE_OUT, rows, eps, hc_eps,
                     WIDE: tl.constexpr, D: tl.constexpr, NB: tl.constexpr, SUB: tl.constexpr, MB: tl.constexpr,
                     WORLD: tl.constexpr, POSTED: tl.constexpr, RB: tl.constexpr, ITERS: tl.constexpr,
                     BLOCK: tl.constexpr):
    g = tl.program_id(0)
    b = tl.program_id(1)
    r0 = g * RB
    _mix_block(X, XO, G, RS, POST, COMB, FN, PART, r0, b, rows, WIDE, D, NB, SUB, MB, WORLD, POSTED, RB)
    tl.debug_barrier()
    old = tl.atomic_add(CNT + g, 1, sem="acq_rel")
    if old == NB - 1:
        for i in tl.static_range(RB):
            if r0 + i < rows:
                _sink_row(PART, BASE, SCALE, PRE_OUT, POST, COMB, eps, hc_eps, r0 + i, D, NB, ITERS)
                if POSTED:
                    _fin_row(XO, PRE_IN, NW, OUT, eps, r0 + i, D, BLOCK)
                else:
                    _fin_row(X, PRE_IN, NW, OUT, eps, r0 + i, D, BLOCK)
        tl.atomic_xchg(CNT + g, 0, sem="relaxed")
