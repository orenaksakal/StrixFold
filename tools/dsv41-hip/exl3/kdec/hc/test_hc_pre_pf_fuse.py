"""Prefill HC fusion bit test: _hc_pre_pf_fused against the chain _hc_mix_pf + _hc_finish, on the checkpoint's own
HC weights (attn/ffn), synthetic streams and posted inputs, bit for bit. Covers posted (the served prompt path) and
unposted, WORLD 2/1, rows 8/64/1024. Run on a free GPU: python3 test_hc_pre_pf_fuse.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "tfp/tri/src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tri"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import triton
import tri_kernels as K
import hc_pre_pf_fuse as F

dev = "cuda"
D, NB, HC = 5120, 40, 4
WIDE = HC * D
eps, hc_eps, iters = 1e-20, 1e-6, 20
RB = 8

def site(l, kind):
    g = torch.Generator().manual_seed(1000 * l + (0 if kind == "attn" else 1))
    return {"fn": (torch.randn(24, WIDE, generator=g) * 0.02).cuda(),
            "base": (torch.randn(32, generator=g) * 0.1).cuda(),
            "scale": torch.rand(3, generator=g).cuda(),
            "nw": (torch.randn(D, generator=g) * 0.1).to(torch.bfloat16).cuda()}


def bufs(R, seed, posted):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(R, HC, D, generator=g) * 0.5).to(torch.bfloat16).cuda()
    pre_in = (torch.rand(R, HC, generator=g) * 0.8 + 0.1).cuda()
    gath = torch.randn(2, R, D, generator=g).cuda() if posted else torch.empty(1, device=dev)
    post = torch.rand(R, 4, generator=g).cuda()
    comb = torch.rand(R, 16, generator=g).cuda()
    return x, gath, post, comb, pre_in


def outs(R):
    return (torch.full((R, HC, D), 7, dtype=torch.bfloat16, device=dev),
            torch.zeros(R * NB * 32, device=dev),
            torch.full((R, D), 7, dtype=torch.bfloat16, device=dev),
            torch.full((R, 4), 7.0, device=dev))


def chain(s, x, g, post, comb, pre_in, xo, part, out, pre_out, R, posted):
    K._hc_mix_pf[(triton.cdiv(R, RB) * NB,)](x, xo, g, R * D if posted else 0, post, comb, s["fn"], part, R,
                                              WIDE=WIDE, D=D, NB=NB, SUB=128, MB=8, WORLD=2 if posted else 1,
                                              POSTED=posted, RB=RB, num_warps=2)
    K._hc_finish[(R,)](xo if posted else x, part, s["base"], s["scale"], pre_in, s["nw"], out, pre_out, post, comb,
                       eps, hc_eps, D=D, NB=NB, ITERS=iters, BLOCK=1024, num_warps=8)


def fused(s, x, g, post, comb, pre_in, xo, part, out, pre_out, cnt, R, posted):
    F._hc_pre_pf_fused[(triton.cdiv(R, RB), NB, 1)](x, xo, g, R * D if posted else 0, post, comb, s["fn"], part, cnt,
                                                     s["base"], s["scale"], pre_in, s["nw"], out, pre_out, R, eps, hc_eps,
                                                     WIDE=WIDE, D=D, NB=NB, SUB=128, MB=8, WORLD=2 if posted else 1,
                                                     POSTED=posted, RB=RB, ITERS=iters, BLOCK=1024, num_warps=8)


def diff(u, v):
    if u.dtype == torch.bfloat16:
        u, v = u.view(torch.int16), v.view(torch.int16)
    elif u.dtype == torch.float32:
        u, v = u.view(torch.int32), v.view(torch.int32)
    return int((u != v).sum())


res = {"bits": [], "ok": True}
sites = {"L20.attn": site(20, "attn"), "L39.ffn": site(39, "ffn")}
for name, s in sites.items():
    for R in (8, 64, 1024):
        for posted in (True, False):
            for seed in range(2):
                x, g, post0, comb0, pre_in = bufs(R, 1000 * R + seed, posted)
                a = outs(R)
                b = outs(R)
                post_a, comb_a = post0.clone(), comb0.clone()
                post_b, comb_b = post0.clone(), comb0.clone()
                cnt = torch.zeros(triton.cdiv(R, RB), dtype=torch.int32, device=dev)
                chain(s, x, g, post_a, comb_a, pre_in, *a, R, posted)
                fused(s, x, g, post_b, comb_b, pre_in, *b, cnt, R, posted)
                torch.cuda.synchronize()
                pa = a[1].view(R, NB, 32)
                pb = b[1].view(R, NB, 32)
                diffs = {
                    "xo": diff(a[0], b[0]),
                    "part_mix": diff(pa[:, :, :24].contiguous(), pb[:, :, :24].contiguous()),
                    "part_ss": diff(pa[:, :, 24].contiguous(), pb[:, :, 24].contiguous()),
                    "out": diff(a[2], b[2]),
                    "pre_out": diff(a[3], b[3]),
                    "post": diff(post_a, post_b),
                    "comb": diff(comb_a, comb_b),
                }
                ok = all(d == 0 for d in diffs.values()) and int(cnt.sum()) == 0
                res["ok"] &= ok
                rec = {"site": name, "rows": R, "posted": posted, "seed": seed, "diffs": diffs,
                       "cnt_left": int(cnt.sum()), "ok": ok}
                res["bits"].append(rec)
                print(json.dumps(rec), flush=True)

print(json.dumps({"bits_ok": res["ok"]}))
