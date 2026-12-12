//! tf-dsv41-lanes MODEL_DIR CACHE_DIR RANK WORLD MASTER_IP PORT KIT_DIR --requests FILE [--parallel N] [--pool P]
//!   [--drafts 0|1] [--arena-gib G] [--engram DIR --token-map FILE] [--rdma DEVICES --rdma-kernels FATBIN]: the lane
//! gate of the Zig port. TensorFold 1.0's lane core (core/lanes: its round loop, depth rule, window planning, copies,
//! acceptance) serves the requests through the port's Backend (lanes.zig) on every rank: rank 0 runs the core and
//! admits up to N requests at a time (the host's SuffixLookup proposer on each, min_match 4), rank 1 follows (WORLD 4:
//! the four nodes of the 2D split, ranks 1-3 following; --rdma: its decode-size exchanges over the RDMA rings, as the
//! layer gate's, their kernels from --rdma-kernels or the embedded image). Each reply's token_sha (sha256 of its comma-joined ids,
//! the served server's) against the served reply's: the drafted, concurrent reply must be the served one. One JSON
//! line a request, then the summary. FILE: zrec_lanereq.py's requests (prompt ids, max_tokens, sampling, expect_sha).
//! KIT_DIR: a gate dir's aot/, cubins/, RoPE tables (rows: the context) and engram.json.
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const lanes = @import("lanes");

const usage = "usage: tf-dsv41-lanes MODEL_DIR CACHE_DIR RANK WORLD MASTER_IP PORT KIT_DIR --requests FILE [--parallel N] [--pool P] [--context C] [--drafts 0|1] [--arena-gib G] [--engram DIR --token-map FILE] [--rdma DEVICES --rdma-kernels FATBIN] [--fix-k K] [--round-rows R] [--round-ms MS,...] [--draft-ms MS] [--streams S] [--modalities text|text_image] [--image-tokens N] [--hip-kit DIR] [--aio 0|1] [--side 0|1] [--attn-side 0|1] [--logits-sha 0|1] [--logits-dump DIR] [--merge-test N]\n";

const Request = struct {
    name: []const u8 = "",
    prompt: []const u32,
    max_tokens: u32,
    seed: ?u64 = null,
    temperature: f64 = 0,
    top_k: u32 = 20,
    top_p: f64 = 0.95,
    expect_sha: ?[]const u8 = null,
    images: []const ImageRows = &.{}, // a vision request: its spans' rows ready (zrec_v3req.py from a recording)
};

/// An image span of a request's prompt and its rows: bf16 [tokens, hidden] from row `row` of `rows_file`.
const ImageRows = struct { at: u32, tokens: u32, rows_file: []const u8, row: u32 = 0 };

const Job = struct {
    req: *const Request,
    index: usize,
    proposer: lanes.SuffixLookup,
    stream: lanes.Stream,
    began: std.Io.Timestamp,
    done: bool = false,
};

/// Rank 1's exit without libc exit(): the dlopened GPU runtime's fini list faults once the device is torn down.
fn rank1Exit(code: u8) noreturn {
    std.c._exit(code);
}

/// Whether the run dir TF_TFP_RUN names (the launcher's) holds the stop marker; unset, as a rank run by hand: no.
fn stoppedHere(io: std.Io) bool {
    const dir = std.c.getenv("TF_TFP_RUN") orelse return false;
    return dsv41.stop_marker.present(io, std.mem.span(dir));
}

/// --merge-test N: two deterministic N-token prompts (A, B) through separate fills (the served one-sequence path) and
/// then one merged fill (TF_DS_PROMPT_BATCH), both ranks, and a byte comparison of each sequence's last-row logits.

fn bf16Of(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

/// --hc-test: the aux hcMixPf gate. Two identical-input launches with different stale part contents, then a 16-row
/// launch whose first 8 rows are the same inputs; compare the outputs' bits.

/// --merge-bench N: two N-token prompts filled separately (the served one-sequence path) and once merged, with the
/// deterministic Triton HC mix; compares the logits and reports the fill times.

/// --attn-test: the aux sparse_attn determinism gate. Two identical 64- and 128-row launches (non-ring, no picks),
/// compared bit for bit.
fn attnTest(m: *dsv41.model.Model, w: anytype, a: std.mem.Allocator, rank: u32) !u8 {
    const e = &m.eng;
    const h = 32;
    const hd = 512;
    const window = 128;
    const rows: usize = 128;
    const q = try a.alloc(u16, rows * h * hd);
    defer a.free(q);
    const ws = try a.alloc(u16, (rows + window) * hd);
    defer a.free(ws);
    const pos = try a.alloc(i64, rows);
    defer a.free(pos);
    for (0..rows * h * hd) |i| q[i] = bf16Of(@as(f32, @floatFromInt((i * 7) % 37)) * 0.01 - 0.2);
    for (0..(rows + window) * hd) |i| ws[i] = bf16Of(@as(f32, @floatFromInt((i * 11) % 41)) * 0.008 - 0.15);
    for (0..rows) |i| pos[i] = @intCast(i);
    const sink = try a.alloc(f32, h);
    defer a.free(sink);
    @memset(sink, 0);
    const dev = struct {
        fn take(md: *dsv41.model.Model, bytes: usize) !u64 {
            return md.arena.take(bytes);
        }
    };
    const dq = try dev.take(m, rows * h * hd * 2);
    const dw = try dev.take(m, (rows + window) * hd * 2);
    const dp = try dev.take(m, rows * 8);
    const dsink = try dev.take(m, h * 4);
    const dwlo = try dev.take(m, 8);
    const o1 = try dev.take(m, rows * h * hd * 2);
    const o2 = try dev.take(m, rows * h * hd * 2);
    try dsv41.prompt.upload(e, dq, q.ptr, rows * h * hd * 2);
    try dsv41.prompt.upload(e, dw, ws.ptr, (rows + window) * hd * 2);
    try dsv41.prompt.upload(e, dp, pos.ptr, rows * 8);
    try dsv41.prompt.upload(e, dsink, sink.ptr, h * 4);
    var wlo: [1]i64 = .{0};
    try dsv41.prompt.upload(e, dwlo, &wlo, 8);
    const r64 = try a.alloc(u16, 64 * h * hd);
    defer a.free(r64);
    const r128 = try a.alloc(u16, rows * h * hd);
    defer a.free(r128);
    var exact64 = true;
    var exact128 = true;
    for ([_]usize{ 64, 128 }) |n| {
        const args = dsv41.tri_attn.Attn{
            .q = dq, .out = o1, .rows = n, .h = h, .hd = hd, .sink = dsink, .wsrc = dw, .wsrc_rows = n + window,
            .wlo = dwlo, .ring = false, .comp = .none, .idx = dp, .n_idx = 0, .pos = dp, .scale = 0.044194173,
            .window = window, .one_split = true, .parts = .{ .pm = 0, .pl = 0, .po = 0 },
        };
        _ = try dsv41.tri_attn.sparseAttn(e.t, args);
        try e.s.synchronize();
        var args2 = args;
        args2.out = o2;
        _ = try dsv41.tri_attn.sparseAttn(e.t, args2);
        try e.s.synchronize();
        if (n == 64) {
            try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(r64), o1);
            const s2 = try a.alloc(u16, 64 * h * hd);
            defer a.free(s2);
            try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(s2), o2);
            exact64 = std.mem.eql(u8, std.mem.sliceAsBytes(r64), std.mem.sliceAsBytes(s2));
        } else {
            try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(r128), o1);
            const s2 = try a.alloc(u16, rows * h * hd);
            defer a.free(s2);
            try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(s2), o2);
            exact128 = std.mem.eql(u8, std.mem.sliceAsBytes(r128), std.mem.sliceAsBytes(s2));
        }
    }
    // compressed picks (the prompt path's actual selection)
    const ncomp: usize = 256;
    const kk: usize = 64;
    const codes = try a.alloc(u8, ncomp * hd / 2);
    defer a.free(codes);
    const scales = try a.alloc(u8, ncomp * hd / 32);
    defer a.free(scales);
    const idx = try a.alloc(i64, rows * kk);
    defer a.free(idx);
    for (0..codes.len) |i| codes[i] = @intCast((i * 13) % 251);
    @memset(scales, 127);
    for (0..rows * kk) |i| idx[i] = @intCast((i * 7) % ncomp);
    const dcodes = try dev.take(m, codes.len);
    const dscales = try dev.take(m, scales.len);
    const didx = try dev.take(m, rows * kk * 8);
    try dsv41.prompt.upload(e, dcodes, codes.ptr, codes.len);
    try dsv41.prompt.upload(e, dscales, scales.ptr, scales.len);
    try dsv41.prompt.upload(e, didx, idx.ptr, rows * kk * 8);
    var exactc64 = true;
    var exactc128 = true;
    for ([_]usize{ 64, 128 }) |n| {
        var args = dsv41.tri_attn.Attn{
            .q = dq, .out = o1, .rows = n, .h = h, .hd = hd, .sink = dsink, .wsrc = dw, .wsrc_rows = n + window,
            .wlo = dwlo, .ring = false, .comp = .{ .fp4 = .{ .codes = dcodes, .scales = dscales } }, .idx = didx, .n_idx = kk,
            .pos = dp, .scale = 0.044194173, .window = window, .one_split = true,
            .parts = .{ .pm = 0, .pl = 0, .po = 0 },
        };
        _ = try dsv41.tri_attn.sparseAttn(e.t, args);
        try e.s.synchronize();
        args.out = o2;
        _ = try dsv41.tri_attn.sparseAttn(e.t, args);
        try e.s.synchronize();
        const c1 = try a.alloc(u16, n * h * hd);
        defer a.free(c1);
        const c2 = try a.alloc(u16, n * h * hd);
        defer a.free(c2);
        try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(c1), o1);
        try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(c2), o2);
        if (n == 64) exactc64 = std.mem.eql(u8, std.mem.sliceAsBytes(c1), std.mem.sliceAsBytes(c2)) else exactc128 = std.mem.eql(u8, std.mem.sliceAsBytes(c1), std.mem.sliceAsBytes(c2));
    }
    try w.print("{{\"rank\": {d}, \"attn_test\": {{\"rows64_exact\": {}, \"rows128_exact\": {}, \"comp64_exact\": {}, \"comp128_exact\": {}}}}}\n", .{ rank, exact64, exact128, exactc64, exactc128 });
    try w.flush();
    return if (exact64 and exact128 and exactc64 and exactc128) 0 else 1;
}

fn mergeBench(m: *dsv41.model.Model, len: usize, w: anytype, a: std.mem.Allocator, rank: u32) !u8 {
    const e = &m.eng;
    if (len == 0 or len > e.c.window or 2 * len > m.ch.cap) return error.BadMergeBench;
    // aux audit: none = every aux kernel falls back to Triton; hc/attn/index/gate/rope/route = that one aux only;
    // all = the served set; the default keeps only hc_mix on Triton (the known nondeterministic one)
    if (std.c.getenv("TF_DS_BENCH_WPF")) |v| dsv41.tri_attn.force_wpf = !std.mem.eql(u8, std.mem.span(v), "0");
    if (std.c.getenv("TF_DS_BENCH_PDL")) |v| m.eng.t.pdl = !std.mem.eql(u8, std.mem.span(v), "0");
    const saved_aux = m.aux;
    const aux_env = std.c.getenv("TF_DS_BENCH_AUX") orelse "no_attn";
    const aux_sel = std.mem.span(aux_env);
    m.aux = saved_aux;
    if (std.mem.eql(u8, aux_sel, "none")) {
        m.aux = .{}; // (may lack Triton variants in the served kit)
    } else if (std.mem.eql(u8, aux_sel, "no_hc")) {
        m.aux.hc_mix = null;
    } else if (std.mem.eql(u8, aux_sel, "no_attn")) {
        m.aux.attn = null;
    } else if (std.mem.eql(u8, aux_sel, "no_index")) {
        m.aux.index = null;
    } else if (std.mem.eql(u8, aux_sel, "no_gate")) {
        m.aux.gate = null;
        m.aux.gate32 = null;
    } else if (std.mem.eql(u8, aux_sel, "no_rope")) {
        m.aux.rope = null;
    } else if (std.mem.eql(u8, aux_sel, "no_route")) {
        m.aux.route_parts = null;
    }
    dsv41.prompt.zero_part = true;
    dsv41.prompt.skip_engram = std.c.getenv("TF_DS_MERGE_NO_ENGRAM") != null;
    dsv41.prompt.bench_sync = if (std.c.getenv("TF_DS_BENCH_SYNC")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0 else 0;
    const ids_a = try a.alloc(i32, len);
    defer a.free(ids_a);
    const ids_b = try a.alloc(i32, len);
    defer a.free(ids_b);
    for (0..len) |i| {
        ids_a[i] = @intCast(100 + (i * 37) % 5000);
        ids_b[i] = @intCast(200 + (i * 53) % 5000);
    }
    const base_b = (len + 1) / 2 * 2;
    const count: usize = @as(usize, e.world) * e.w.head.n;
    const ref_a = try a.alloc(f32, count);
    defer a.free(ref_a);
    const ref_b = try a.alloc(f32, count);
    defer a.free(ref_b);
    const got_a = try a.alloc(f32, count);
    defer a.free(got_a);
    const got_b = try a.alloc(f32, count);
    defer a.free(got_b);

    // A and B separately (the served path), then merged once, each synchronized
    const r_pick = try a.alloc(i32, e.slots());
    defer a.free(r_pick);
    const m_pick = try a.alloc(i32, e.slots());
    defer a.free(m_pick);
    const r_wts = try a.alloc(f32, e.slots());
    defer a.free(r_wts);
    const m_wts = try a.alloc(f32, e.slots());
    defer a.free(m_wts);
    var sr_a = dsv41.prompt.StageRoute{ .layer = 0, .row = len - 1, .pick = r_pick, .wts = r_wts };
    var sr_m = dsv41.prompt.StageRoute{ .layer = 0, .row = len - 1, .pick = m_pick, .wts = m_wts };
    const ref_x = try a.alloc(u16, e.c.hidden);
    defer a.free(ref_x);
    const mer_x = try a.alloc(u16, e.c.hidden);
    defer a.free(mer_x);
    const ref_mo = try a.alloc(f32, e.c.hidden);
    defer a.free(ref_mo);
    const mer_mo = try a.alloc(f32, e.c.hidden);
    defer a.free(mer_mo);
    var f_a = dsv41.prompt.StageFfn{ .layer = 0, .row = len - 1, .x = ref_x, .moe = ref_mo };
    var f_m = dsv41.prompt.StageFfn{ .layer = 0, .row = len - 1, .x = mer_x, .moe = mer_mo };
    const steps: usize = @as(usize, e.c.layers) + 8;
    const hc = e.c.hc;
    const hcd = hc * e.c.hidden;
    const th_a = try a.alloc(u16, steps * hcd);
    defer a.free(th_a);
    const th_m = try a.alloc(u16, steps * hcd);
    defer a.free(th_m);
    const tpr_a = try a.alloc(f32, steps * hc);
    defer a.free(tpr_a);
    const tpr_m = try a.alloc(f32, steps * hc);
    defer a.free(tpr_m);
    var tr_a = dsv41.prompt.Trace{ .row = len - 1, .buf = th_a, .pre = tpr_a };
    var tr_m = dsv41.prompt.Trace{ .row = len - 1, .buf = th_m, .pre = tpr_m };
    const sp_a = try a.alloc(f32, hc);
    defer a.free(sp_a);
    const spa_a = try a.alloc(f32, hc);
    defer a.free(spa_a);
    const sq_a = try a.alloc(f32, hc);
    defer a.free(sq_a);
    const sc_a = try a.alloc(f32, hc * hc);
    defer a.free(sc_a);
    const srp_a = try a.alloc(f32, 1280);
    defer a.free(srp_a);
    const sp_m = try a.alloc(f32, hc);
    defer a.free(sp_m);
    const spa_m = try a.alloc(f32, hc);
    defer a.free(spa_m);
    const sq_m = try a.alloc(f32, hc);
    defer a.free(sq_m);
    const sc_m = try a.alloc(f32, hc * hc);
    defer a.free(sc_m);
    const srp_m = try a.alloc(f32, 1280);
    defer a.free(srp_m);
    var ss_a = dsv41.prompt.StageState{ .layer = 0, .row = len - 1, .pre = sp_a, .prea = spa_a, .post = sq_a, .comb = sc_a, .part = srp_a, .pre19 = &.{}, .post19 = &.{} };
    var ss_m = dsv41.prompt.StageState{ .layer = 0, .row = len - 1, .pre = sp_m, .prea = spa_m, .post = sq_m, .comb = sc_m, .part = srp_m, .pre19 = &.{}, .post19 = &.{} };
    const ref_ao = try a.alloc(f32, e.c.hidden);
    defer a.free(ref_ao);
    const mer_ao = try a.alloc(f32, e.c.hidden);
    defer a.free(mer_ao);
    const ref_ga = try a.alloc(f32, @as(usize, e.world) * e.c.hidden);
    defer a.free(ref_ga);
    const mer_ga = try a.alloc(f32, @as(usize, e.world) * e.c.hidden);
    defer a.free(mer_ga);
    var st_a = dsv41.prompt.StageAttn{ .layer = 0, .row = len - 1, .out = ref_ao };
    var st_m = dsv41.prompt.StageAttn{ .layer = 0, .row = len - 1, .out = mer_ao };
    const ref_xa = try a.alloc(u16, e.c.hidden);
    defer a.free(ref_xa);
    const mer_xa = try a.alloc(u16, e.c.hidden);
    defer a.free(mer_xa);
    var sx_a = dsv41.prompt.StageX{ .layer = 0, .row = len - 1, .out = ref_xa };
    var sx_m = dsv41.prompt.StageX{ .layer = 0, .row = len - 1, .out = mer_xa };
    const nbp = dsv41.tri_basic.hc_blocks * 32;
    const ref_hi = try a.alloc(u16, hcd);
    defer a.free(ref_hi);
    const mer_hi = try a.alloc(u16, hcd);
    defer a.free(mer_hi);
    const ref_pi = try a.alloc(f32, hc);
    defer a.free(ref_pi);
    const mer_pi = try a.alloc(f32, hc);
    defer a.free(mer_pi);
    const ref_parti = try a.alloc(f32, nbp);
    defer a.free(ref_parti);
    const mer_parti = try a.alloc(f32, nbp);
    defer a.free(mer_parti);
    const ref_xo = try a.alloc(u16, e.c.hidden);
    defer a.free(ref_xo);
    const mer_xo = try a.alloc(u16, e.c.hidden);
    defer a.free(mer_xo);
    const ref_pao = try a.alloc(f32, hc);
    defer a.free(ref_pao);
    const mer_pao = try a.alloc(f32, hc);
    defer a.free(mer_pao);
    const ref_po = try a.alloc(f32, hc);
    defer a.free(ref_po);
    const mer_po = try a.alloc(f32, hc);
    defer a.free(mer_po);
    const ref_co = try a.alloc(f32, hc * hc);
    defer a.free(ref_co);
    const mer_co = try a.alloc(f32, hc * hc);
    defer a.free(mer_co);
    var sn_a = dsv41.prompt.HcSnap{ .layer = 0, .row = len - 1, .h = ref_hi, .pre = ref_pi, .part = ref_parti, .x = ref_xo, .prea = ref_pao, .post = ref_po, .comb = ref_co };
    var sn_m = dsv41.prompt.HcSnap{ .layer = 0, .row = len - 1, .h = mer_hi, .pre = mer_pi, .part = mer_parti, .x = mer_xo, .prea = mer_pao, .post = mer_po, .comb = mer_co };
    const ref_eh = try a.alloc(u16, hcd);
    defer a.free(ref_eh);
    const mer_eh = try a.alloc(u16, hcd);
    defer a.free(mer_eh);
    const ref_ep = try a.alloc(f32, hc);
    defer a.free(ref_ep);
    const mer_ep = try a.alloc(f32, hc);
    defer a.free(mer_ep);
    const ref_id = try a.alloc(i64, 1);
    defer a.free(ref_id);
    const mer_id = try a.alloc(i64, 1);
    defer a.free(mer_id);
    var en_a = dsv41.prompt.EmbSnap{ .row = len - 1, .h = ref_eh, .pre = ref_ep, .id = ref_id };
    var en_m = dsv41.prompt.EmbSnap{ .row = len - 1, .h = mer_eh, .pre = mer_ep, .id = mer_id };
    const ref_hp = try a.alloc(u16, hcd);
    defer a.free(ref_hp);
    const mer_hp = try a.alloc(u16, hcd);
    defer a.free(mer_hp);
    const ref_pp = try a.alloc(f32, hc);
    defer a.free(ref_pp);
    const mer_pp = try a.alloc(f32, hc);
    defer a.free(mer_pp);
    var spr_a = dsv41.prompt.StagePre{ .layer = 0, .row = len - 1, .h = ref_hp, .pre = ref_pp };
    var spr_m = dsv41.prompt.StagePre{ .layer = 0, .row = len - 1, .h = mer_hp, .pre = mer_pp };
    var g_a = dsv41.prompt.StageGather{ .layer = 0, .row = len - 1, .out = ref_ga };
    var g_m = dsv41.prompt.StageGather{ .layer = 0, .row = len - 1, .out = mer_ga };
    dsv41.prompt.prompt_batch = false;
    try zeroPart(m, 2 * len);
    dsv41.prompt.stage_route = &sr_a;
    dsv41.prompt.stage_ffn = &f_a;
    dsv41.prompt.stage_attn = &st_a;
    dsv41.prompt.stage_gather = &g_a;
    dsv41.prompt.stage_x = &sx_a;
    dsv41.prompt.stage_pre = &spr_a;
    dsv41.prompt.hc_snap = &sn_a;
    dsv41.prompt.emb_snap = &en_a;
    dsv41.prompt.trace = &tr_a;
    dsv41.prompt.stage_state = &ss_a;
    try m.fillBegin(0, 0);
    _ = try m.fillChunk(ids_a, 0, len, 0, false);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_a), m.promptLogits());
    dsv41.prompt.stage_route = null;
    dsv41.prompt.stage_ffn = null;
    dsv41.prompt.stage_attn = null;
    dsv41.prompt.stage_gather = null;
    dsv41.prompt.stage_x = null;
    dsv41.prompt.stage_pre = null;
    dsv41.prompt.hc_snap = null;
    dsv41.prompt.emb_snap = null;
    dsv41.prompt.trace = null;
    dsv41.prompt.stage_state = null;
    try zeroPart(m, 2 * len);
    const compact_a = try a.alloc(f32, count);
    defer a.free(compact_a);
    dsv41.prompt.prompt_batch = true;
    dsv41.prompt.force_compact = true;
    try m.fillBegin(0, 0);
    _ = try m.fillChunk(ids_a, 0, len, 0, false);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(compact_a), m.promptLogits());
    dsv41.prompt.force_compact = false;
    dsv41.prompt.prompt_batch = false;
    const compact_exact = std.mem.eql(u8, std.mem.sliceAsBytes(ref_a), std.mem.sliceAsBytes(compact_a));
    const pick_exact = std.mem.eql(u8, std.mem.sliceAsBytes(r_pick), std.mem.sliceAsBytes(m_pick));
    var wts_max: f32 = 0;
    for (r_wts, m_wts) |x, y| wts_max = @max(wts_max, @abs(x - y));
    var x_max: f32 = 0;
    for (ref_x, mer_x) |x, y| x_max = @max(x_max, @abs(bf16f(x) - bf16f(y)));
    var mo_max: f32 = 0;
    for (ref_mo, mer_mo) |x, y| mo_max = @max(mo_max, @abs(x - y));
    var ao_max: f32 = 0;
    for (ref_ao, mer_ao) |x, y| ao_max = @max(ao_max, @abs(x - y));
    var ga_max: f32 = 0;
    for (ref_ga, mer_ga) |x, y| ga_max = @max(ga_max, @abs(x - y));
    var xa_max: f32 = 0;
    for (ref_xa, mer_xa) |x, y| xa_max = @max(xa_max, @abs(bf16f(x) - bf16f(y)));
    var pc_h: f32 = 0;
    for (ref_hp, mer_hp) |x, y| pc_h = @max(pc_h, @abs(bf16f(x) - bf16f(y)));
    var pc_p: f32 = 0;
    for (ref_pp, mer_pp) |x, y| pc_p = @max(pc_p, @abs(x - y));
    var sn_ih: f32 = 0;
    for (ref_hi, mer_hi) |x, y| sn_ih = @max(sn_ih, @abs(bf16f(x) - bf16f(y)));
    var sn_ip: f32 = 0;
    for (ref_pi, mer_pi) |x, y| sn_ip = @max(sn_ip, @abs(x - y));
    var sn_ipart: f32 = 0;
    for (ref_parti, mer_parti) |x, y| sn_ipart = @max(sn_ipart, @abs(x - y));
    var sn_ox: f32 = 0;
    for (ref_xo, mer_xo) |x, y| sn_ox = @max(sn_ox, @abs(bf16f(x) - bf16f(y)));
    var sn_oprea: f32 = 0;
    for (ref_pao, mer_pao) |x, y| sn_oprea = @max(sn_oprea, @abs(x - y));
    var sn_opost: f32 = 0;
    for (ref_po, mer_po) |x, y| sn_opost = @max(sn_opost, @abs(x - y));
    var sn_ocomb: f32 = 0;
    for (ref_co, mer_co) |x, y| sn_ocomb = @max(sn_ocomb, @abs(x - y));
    var eh_e: f32 = 0;
    for (ref_eh, mer_eh) |x, y| eh_e = @max(eh_e, @abs(bf16f(x) - bf16f(y)));
    var ep_e: f32 = 0;
    for (ref_ep, mer_ep) |x, y| ep_e = @max(ep_e, @abs(x - y));
    var rd_h: f32 = 0;
    for (ref_eh, ref_hi) |x, y| rd_h = @max(rd_h, @abs(bf16f(x) - bf16f(y)));
    var rd_p: f32 = 0;
    for (ref_ep, ref_pi) |x, y| rd_p = @max(rd_p, @abs(x - y));
    var md_h: f32 = 0;
    for (mer_eh, mer_hi) |x, y| md_h = @max(md_h, @abs(bf16f(x) - bf16f(y)));
    var md_p: f32 = 0;
    for (mer_ep, mer_pi) |x, y| md_p = @max(md_p, @abs(x - y));
    try m.fillBegin(1, base_b);
    _ = try m.fillChunk(ids_b, 0, len, 0, false);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_b), m.promptLogits());
    dsv41.prompt.prompt_batch = true;
    try zeroPart(m, 2 * len);
    dsv41.prompt.stage_route = &sr_m;
    dsv41.prompt.stage_ffn = &f_m;
    dsv41.prompt.stage_attn = &st_m;
    dsv41.prompt.stage_gather = &g_m;
    dsv41.prompt.stage_x = &sx_m;
    dsv41.prompt.stage_pre = &spr_m;
    dsv41.prompt.hc_snap = &sn_m;
    dsv41.prompt.emb_snap = &en_m;
    dsv41.prompt.trace = &tr_m;
    dsv41.prompt.stage_state = &ss_m;
    try m.fillMerged(ids_a, ids_b, 0, 0, 1, base_b);
    try m.stream.synchronize();
    dsv41.prompt.stage_route = null;
    dsv41.prompt.stage_ffn = null;
    dsv41.prompt.stage_attn = null;
    dsv41.prompt.stage_gather = null;
    dsv41.prompt.stage_x = null;
    dsv41.prompt.stage_pre = null;
    dsv41.prompt.hc_snap = null;
    dsv41.prompt.emb_snap = null;
    dsv41.prompt.trace = null;
    dsv41.prompt.stage_state = null;
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(got_a), m.ch.head_b);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(got_b), m.ch.head_g);
    const exact = std.mem.eql(u8, std.mem.sliceAsBytes(ref_a), std.mem.sliceAsBytes(got_a)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(ref_b), std.mem.sliceAsBytes(got_b));

    var sep_ms: f64 = 0;
    var mer_ms: f64 = 0;
    const rounds = 3;
    for (0..rounds) |_| {
        dsv41.prompt.prompt_batch = false;
        try zeroPart(m, 2 * len);
        const t0 = std.Io.Timestamp.now(m.io, .awake);
        try m.fillBegin(0, 0);
        _ = try m.fillChunk(ids_a, 0, len, 0, false);
        try m.fillBegin(1, base_b);
        _ = try m.fillChunk(ids_b, 0, len, 0, false);
        try m.stream.synchronize();
        const t1 = std.Io.Timestamp.now(m.io, .awake);
        dsv41.prompt.prompt_batch = true;
        const t2 = std.Io.Timestamp.now(m.io, .awake);
        try zeroPart(m, 2 * len);
        try m.fillMerged(ids_a, ids_b, 0, 0, 1, base_b);
        try m.stream.synchronize();
        const t3 = std.Io.Timestamp.now(m.io, .awake);
        sep_ms += @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
        mer_ms += @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1e6;
    }
    sep_ms /= @as(f64, @floatFromInt(rounds));
    mer_ms /= @as(f64, @floatFromInt(rounds));
    var emb_h: f32 = 0;
    var emb_p: f32 = 0;
    var l0h: f32 = 0;
    var l0p: f32 = 0;
    for (0..hcd) |i| emb_h = @max(emb_h, @abs(bf16f(th_a[i]) - bf16f(th_m[i])));
    for (0..hcd) |i| l0h = @max(l0h, @abs(bf16f(th_a[hcd + i]) - bf16f(th_m[hcd + i])));
    for (0..hc) |i| emb_p = @max(emb_p, @abs(tpr_a[i] - tpr_m[i]));
    for (0..hc) |i| l0p = @max(l0p, @abs(tpr_a[hc + i] - tpr_m[hc + i]));
    var st_pre: f32 = 0;
    var st_prea: f32 = 0;
    var st_post: f32 = 0;
    var st_comb: f32 = 0;
    var st_part: f32 = 0;
    for (0..hc) |i| {
        st_pre = @max(st_pre, @abs(sp_a[i] - sp_m[i]));
        st_prea = @max(st_prea, @abs(spa_a[i] - spa_m[i]));
        st_post = @max(st_post, @abs(sq_a[i] - sq_m[i]));
    }
    for (0..hc * hc) |i| st_comb = @max(st_comb, @abs(sc_a[i] - sc_m[i]));
    for (0..1280) |i| st_part = @max(st_part, @abs(srp_a[i] - srp_m[i]));
    try w.print("{{\"rank\": {d}, \"merge_bench\": {{\"len\": {d}, \"separate_ms\": {d:.3}, \"merged_ms\": {d:.3}, \"speedup\": {d:.3}, \"exact\": {}, \"sync\": {}, \"compact_exact\": {}, \"pick_exact\": {}, \"wts_max\": {d:.6}, \"x_max\": {d:.6}, \"mo_max\": {d:.6}, \"ao_max\": {d:.6}, \"ga_max\": {d:.6}, \"xa_max\": {d:.6}, \"pc_h\": {d:.6}, \"pc_pre\": {d:.6}}}}}\n", .{ rank, len, sep_ms, mer_ms, sep_ms / mer_ms, exact, dsv41.prompt.bench_sync, compact_exact, pick_exact, wts_max, x_max, mo_max, ao_max, ga_max, xa_max, pc_h, pc_p });
    try w.print("{{\"rank\": {d}, \"emb_row\": {{\"ref_id\": {d}, \"mer_id\": {d}, \"ref_pre\": [{d:.3},{d:.3},{d:.3},{d:.3}], \"mer_pre\": [{d:.3},{d:.3},{d:.3},{d:.3}], \"ref_h0\": {d:.6}, \"mer_h0\": {d:.6}}}}}\n", .{ rank, ref_id[0], mer_id[0], ref_ep[0], ref_ep[1], ref_ep[2], ref_ep[3], mer_ep[0], mer_ep[1], mer_ep[2], mer_ep[3], bf16f(ref_eh[0]), bf16f(mer_eh[0]) });
    try w.print("{{\"rank\": {d}, \"emb_snap\": {{\"ref_mer_h\": {d:.6}, \"ref_mer_pre\": {d:.6}, \"ref_drift_h\": {d:.6}, \"ref_drift_pre\": {d:.6}, \"mer_drift_h\": {d:.6}, \"mer_drift_pre\": {d:.6}}}}}\n", .{ rank, eh_e, ep_e, rd_h, rd_p, md_h, md_p });
    try w.print("{{\"rank\": {d}, \"hc_snap\": {{\"in_h\": {d:.6}, \"in_pre\": {d:.6}, \"in_part\": {d:.6}, \"out_x\": {d:.6}, \"out_prea\": {d:.6}, \"out_post\": {d:.6}, \"out_comb\": {d:.6}}}}}\n", .{ rank, sn_ih, sn_ip, sn_ipart, sn_ox, sn_oprea, sn_opost, sn_ocomb });
    try w.print("{{\"rank\": {d}, \"merge_state\": {{\"emb_h\": {d:.6}, \"emb_pre\": {d:.6}, \"l0_h\": {d:.6}, \"l0_pre\": {d:.6}, \"st_pre\": {d:.6}, \"st_prea\": {d:.6}, \"st_post\": {d:.6}, \"st_comb\": {d:.6}, \"st_part\": {d:.6}}}}}\n", .{ rank, emb_h, emb_p, l0h, l0p, st_pre, st_prea, st_post, st_comb, st_part });
    try w.flush();
    return if (exact) 0 else 1;
}


/// --hcpre-test: the non-posted hcPre gate at M=16. Three calls, identical h/pre: part zero, part one, part zero;
/// compare x/pre_a/post/comb bits (same-part determinism and part-staleness).

/// --merge-iso N: one fixed prompt pair, one layer-0 attnMixes per side, raw A-row id/h/pre/part and
/// x/pre_a/post/comb copied around the call; no other fills or stage globals.
fn mergeIso(m: *dsv41.model.Model, len: usize, w: anytype, a: std.mem.Allocator, rank: u32) !u8 {
    const e = &m.eng;
    const c = e.c;
    const d = c.hidden;
    const hc = c.hc;
    const nb = dsv41.tri_basic.hc_blocks * 32;
    const hcd = hc * d;
    const n = len;
    if (n == 0 or n > c.window or 2 * n > m.ch.cap) return error.BadMergeIso;
    const ids_a = try a.alloc(i32, n);
    defer a.free(ids_a);
    const ids_b = try a.alloc(i32, n);
    defer a.free(ids_b);
    for (0..n) |i| {
        ids_a[i] = @intCast(100 + (i * 37) % 5000);
        ids_b[i] = @intCast(200 + (i * 53) % 5000);
    }
    for (0..n) |i| {
        m.ids64[i] = ids_a[i];
        m.ids64[n + i] = ids_b[i];
    }
    const base_b = (n + 1) / 2 * 2;
    const ref_id = try a.alloc(i64, 1);
    defer a.free(ref_id);
    const mer_id = try a.alloc(i64, 1);
    defer a.free(mer_id);
    const ref_h = try a.alloc(u16, hcd);
    defer a.free(ref_h);
    const mer_h = try a.alloc(u16, hcd);
    defer a.free(mer_h);
    const ref_p = try a.alloc(f32, hc);
    defer a.free(ref_p);
    const mer_p = try a.alloc(f32, hc);
    defer a.free(mer_p);
    const ref_pt = try a.alloc(f32, nb);
    defer a.free(ref_pt);
    const mer_pt = try a.alloc(f32, nb);
    defer a.free(mer_pt);
    const ref_x = try a.alloc(u16, d);
    defer a.free(ref_x);
    const mer_x = try a.alloc(u16, d);
    defer a.free(mer_x);
    const ref_q = try a.alloc(f32, hc);
    defer a.free(ref_q);
    const mer_q = try a.alloc(f32, hc);
    defer a.free(mer_q);
    const ref_s = try a.alloc(f32, hc);
    defer a.free(ref_s);
    const mer_s = try a.alloc(f32, hc);
    defer a.free(mer_s);
    const ref_o = try a.alloc(f32, hc * hc);
    defer a.free(ref_o);
    const mer_o = try a.alloc(f32, hc * hc);
    defer a.free(mer_o);
    const ref_ao = try a.alloc(f32, d);
    defer a.free(ref_ao);
    const mer_ao = try a.alloc(f32, d);
    defer a.free(mer_ao);
    const ref_ga = try a.alloc(f32, @as(usize, e.world) * d);
    defer a.free(ref_ga);
    const mer_ga = try a.alloc(f32, @as(usize, e.world) * d);
    defer a.free(mer_ga);
    const ref_fx = try a.alloc(u16, d);
    defer a.free(ref_fx);
    const mer_fx = try a.alloc(u16, d);
    defer a.free(mer_fx);
    const ref_fq = try a.alloc(f32, hc);
    defer a.free(ref_fq);
    const mer_fq = try a.alloc(f32, hc);
    defer a.free(mer_fq);
    const ref_fs = try a.alloc(f32, hc);
    defer a.free(ref_fs);
    const mer_fs = try a.alloc(f32, hc);
    defer a.free(mer_fs);
    const ref_fo = try a.alloc(f32, hc * hc);
    defer a.free(ref_fo);
    const mer_fo = try a.alloc(f32, hc * hc);
    defer a.free(mer_fo);
    const ref_fh = try a.alloc(u16, hcd);
    defer a.free(ref_fh);
    const mer_fh = try a.alloc(u16, hcd);
    defer a.free(mer_fh);
    const ref_mo = try a.alloc(f32, d);
    defer a.free(ref_mo);
    const mer_mo = try a.alloc(f32, d);
    defer a.free(mer_mo);
    const ref_pk = try a.alloc(i32, e.slots());
    defer a.free(ref_pk);
    const mer_pk = try a.alloc(i32, e.slots());
    defer a.free(mer_pk);
    const ref_wt = try a.alloc(f32, e.slots());
    defer a.free(ref_wt);
    const mer_wt = try a.alloc(f32, e.slots());
    defer a.free(mer_wt);
    const ref_mg = try a.alloc(f32, @as(usize, e.world) * d);
    defer a.free(ref_mg);
    const mer_mg = try a.alloc(f32, @as(usize, e.world) * d);
    defer a.free(mer_mg);
    const ref_l1h = try a.alloc(u16, hcd);
    defer a.free(ref_l1h);
    const mer_l1h = try a.alloc(u16, hcd);
    defer a.free(mer_l1h);
    const ref_l1p = try a.alloc(f32, hc);
    defer a.free(ref_l1p);
    const mer_l1p = try a.alloc(f32, hc);
    defer a.free(mer_l1p);
    const ref_l1x = try a.alloc(u16, d);
    defer a.free(ref_l1x);
    const mer_l1x = try a.alloc(u16, d);
    defer a.free(mer_l1x);
    const ref_l1q = try a.alloc(f32, hc);
    defer a.free(ref_l1q);
    const mer_l1q = try a.alloc(f32, hc);
    defer a.free(mer_l1q);
    const ref_l1s = try a.alloc(f32, hc);
    defer a.free(ref_l1s);
    const mer_l1s = try a.alloc(f32, hc);
    defer a.free(mer_l1s);
    const ref_l1o = try a.alloc(f32, hc * hc);
    defer a.free(ref_l1o);
    const mer_l1o = try a.alloc(f32, hc * hc);
    defer a.free(mer_l1o);
    const ref_l1pt = try a.alloc(f32, nb);
    defer a.free(ref_l1pt);
    const mer_l1pt = try a.alloc(f32, nb);
    defer a.free(mer_l1pt);
    // reference A: begin (flag off path) then one attnMixes at layer 0
    dsv41.prompt.prompt_batch = false;
    dsv41.prompt.zero_part = true;
    try m.fillBegin(0, 0);
    try dsv41.prompt.begin(e, &m.ch, m.ids64[0..n], 0, m.host_pos);
    dsv41.prompt.prompt_batch = false;
    try zeroPart(m, 2 * n);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_id), m.ch.ids + (n - 1) * 8);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_h), m.ch.h + (n - 1) * hcd * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_p), m.ch.pre + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_pt), m.ch.part + (n - 1) * nb * 4);
    try dsv41.prompt.attnMixes(e, &m.ch, 0);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_x), m.ch.x + (n - 1) * d * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_q), m.ch.pre_a + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_s), m.ch.post + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_o), m.ch.comb + (n - 1) * hc * hc * 4);
    var sh_ref: dsv41.prompt.Shared = .{};
    try dsv41.prompt.attention(e, &m.ch, &m.view, &sh_ref, 0, m.ring_view[0], 0, false);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_ao), m.ch.attnOut(e) + (n - 1) * d * 4);
    try dsv41.prompt.gather(e, &m.ch, m.ch.attnOut(e), m.ch.ga, .at(.prompt_attn, 0));
    try m.stream.synchronize();
    for (0..e.world) |q| try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_ga[q * d ..][0..d]), m.ch.ga + (q * n + n - 1) * d * 4);
    try dsv41.prompt.ffnMixes(e, &m.ch, 0);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_fx), m.ch.x + (n - 1) * d * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_fq), m.ch.pre_f + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_fs), m.ch.post + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_fo), m.ch.comb + (n - 1) * hc * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_fh), m.ch.h + (n - 1) * hcd * 2);
    const sl = e.slots();
    try dsv41.prompt.moe(e, &m.ch, 0);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_mo), m.ch.moeOut(e) + (n - 1) * d * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_pk), m.ch.pick + (n - 1) * sl * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_wt), m.ch.wts + (n - 1) * sl * 4);
    try dsv41.prompt.gather(e, &m.ch, m.ch.moeOut(e), m.ch.gm, .at(.prompt_moe, 0));
    try m.stream.synchronize();
    for (0..e.world) |q| try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_mg[q * d ..][0..d]), m.ch.gm + (q * n + n - 1) * d * 4);
    dsv41.prompt.endLayer(&m.ch);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1h), m.ch.h + (n - 1) * hcd * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1p), m.ch.pre + (n - 1) * hc * 4);
    try dsv41.prompt.attnMixes(e, &m.ch, 1);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1x), m.ch.x + (n - 1) * d * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1q), m.ch.pre_a + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1s), m.ch.post + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1o), m.ch.comb + (n - 1) * hc * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_l1pt), m.ch.part + (n - 1) * nb * 4);
    // merged A/B: same A row, one attnMixes at layer 0
    dsv41.prompt.prompt_batch = true;
    try m.fillBegin(0, 0);
    try dsv41.prompt.beginMerged(e, &m.ch, m.ids64[0..n], m.ids64[n .. 2 * n], m.host_pos, 0, 0, 1, base_b);
    try zeroPart(m, 2 * n);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_id), m.ch.ids + (n - 1) * 8);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_h), m.ch.h + (n - 1) * hcd * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_p), m.ch.pre + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_pt), m.ch.part + (n - 1) * nb * 4);
    try dsv41.prompt.attnMixes(e, &m.ch, 0);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_x), m.ch.x + (n - 1) * d * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_q), m.ch.pre_a + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_s), m.ch.post + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_o), m.ch.comb + (n - 1) * hc * hc * 4);
    var sh_m: dsv41.prompt.Shared = .{};
    var v = m.ch;
    v.n = n;
    v.start = 0;
    v.ga = m.ch.hc_g;
    try dsv41.prompt.attention(e, &v, &m.view, &sh_m, 0, m.ring_view[0], 0, false);
    try m.stream.synchronize();
    const rk: usize = @intCast(e.comm.rank);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_ao), m.ch.hc_g + (rk * n + n - 1) * d * 4);
    try dsv41.prompt.gather(e, &v, v.attnOut(e), m.ch.hc_g, .at(.prompt_attn, 0));
    try m.stream.synchronize();
    for (0..e.world) |q| try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_ga[q * d ..][0..d]), m.ch.hc_g + (q * n + n - 1) * d * 4);
    for (0..e.world) |q| try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.ch.ga + (q * 2 * n) * d * 4, m.ch.hc_g + q * n * d * 4, n * d * 4);
    try m.stream.synchronize();
    // B's attention/gather, as fillMerged's second segment
    {
        const lay0 = e.w.layers[0];
        const hl0 = e.heads();
        const ih0 = c.index_heads;
        const id0 = c.index_head_dim;
        var vb = m.ch;
        vb.n = n;
        vb.start = 0;
        vb.ga = m.ch.hc_g;
        vb.x += n * d * 2;
        vb.qa += n * lay0.wq_a.n * 2;
        vb.y += n * c.head_dim * 2;
        vb.qr += n * lay0.wq_a.n * 2;
        vb.q += n * hl0 * c.head_dim * 2;
        vb.o += n * hl0 * c.head_dim * 2;
        vb.u += n * lay0.groups * lay0.wo_a[0].n * 2;
        if (vb.pa != 0) vb.pa += n * d * 4;
        vb.pos += n * 8;
        vb.neg += n * 8;
        vb.vis += n * 8;
        vb.cidx += n * c.index_topk * 8;
        vb.cidxp += n * (c.index_topk + 16) * 8;
        vb.wl += n * ih0 * 4;
        vb.iw += n * ih0 * 2;
        vb.iq += n * ih0 * id0 * 2;
        vb.iq4 += n * ih0 * id0 * 2;
        vb.kvc += n * c.head_dim * 4;
        vb.scc += n * c.head_dim * 4;
        vb.lat += n * c.head_dim * 2;
        vb.lat2 += n * c.head_dim * 2;
        vb.ik += n * id0 * 2;
        var sh_b: dsv41.prompt.Shared = .{};
        var cs_b = try m.caches.view(e, 1, base_b);
        try dsv41.prompt.attention(e, &vb, &cs_b, &sh_b, 0, m.rings[0] + e.ringBytes(), 0, false);
        try dsv41.prompt.gather(e, &vb, vb.attnOut(e), m.ch.hc_g, .at(.prompt_attn, 0));
        try m.stream.synchronize();
        for (0..e.world) |q| try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.ch.ga + (q * 2 * n + n) * d * 4, m.ch.hc_g + q * n * d * 4, n * d * 4);
        try m.stream.synchronize();
    }
    try dsv41.prompt.ffnMixes(e, &m.ch, 0);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_fx), m.ch.x + (n - 1) * d * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_fq), m.ch.pre_f + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_fs), m.ch.post + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_fo), m.ch.comb + (n - 1) * hc * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_fh), m.ch.h + (n - 1) * hcd * 2);
    var vm = m.ch;
    vm.n = n;
    vm.start = 0;
    vm.gm = m.ch.hc_g;
    try dsv41.prompt.moe(e, &vm, 0);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_mo), m.ch.hc_g + (rk * n + n - 1) * d * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_pk), m.ch.pick + (n - 1) * sl * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_wt), m.ch.wts + (n - 1) * sl * 4);
    try dsv41.prompt.gather(e, &vm, vm.moeOut(e), m.ch.hc_g, .at(.prompt_moe, 0));
    try m.stream.synchronize();
    for (0..e.world) |q| try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_mg[q * d ..][0..d]), m.ch.hc_g + (q * n + n - 1) * d * 4);
    for (0..e.world) |q| try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.ch.gm + (q * 2 * n) * d * 4, m.ch.hc_g + q * n * d * 4, n * d * 4);
    try m.stream.synchronize();
    // B's MoE, as fillMerged's second segment
    {
        var vmb = m.ch;
        vmb.n = n;
        vmb.start = 0;
        vmb.gm = m.ch.hc_g;
        vmb.x += n * d * 2;
        vmb.xf += n * d * 4;
        vmb.pick += n * sl * 4;
        vmb.wts += n * sl * 4;
        vmb.logits += n * c.experts * 4;
        try dsv41.prompt.moe(e, &vmb, 0);
        try m.stream.synchronize();
        try dsv41.prompt.gather(e, &vmb, vmb.moeOut(e), m.ch.hc_g, .at(.prompt_moe, 0));
        try m.stream.synchronize();
        for (0..e.world) |q| try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.ch.gm + (q * 2 * n + n) * d * 4, m.ch.hc_g + q * n * d * 4, n * d * 4);
        try m.stream.synchronize();
    }
    dsv41.prompt.endLayer(&m.ch);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1h), m.ch.h + (n - 1) * hcd * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1p), m.ch.pre + (n - 1) * hc * 4);
    try dsv41.prompt.attnMixes(e, &m.ch, 1);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1x), m.ch.x + (n - 1) * d * 2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1q), m.ch.pre_a + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1s), m.ch.post + (n - 1) * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1o), m.ch.comb + (n - 1) * hc * hc * 4);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(mer_l1pt), m.ch.part + (n - 1) * nb * 4);
    var in_h: f32 = 0;
    for (ref_h, mer_h) |x, y| in_h = @max(in_h, @abs(bf16f(x) - bf16f(y)));
    var in_p: f32 = 0;
    for (ref_p, mer_p) |x, y| in_p = @max(in_p, @abs(x - y));
    var in_pt: f32 = 0;
    for (ref_pt, mer_pt) |x, y| in_pt = @max(in_pt, @abs(x - y));
    var out_x: f32 = 0;
    for (ref_x, mer_x) |x, y| out_x = @max(out_x, @abs(bf16f(x) - bf16f(y)));
    var out_q: f32 = 0;
    for (ref_q, mer_q) |x, y| out_q = @max(out_q, @abs(x - y));
    var out_s: f32 = 0;
    for (ref_s, mer_s) |x, y| out_s = @max(out_s, @abs(x - y));
    var out_o: f32 = 0;
    for (ref_o, mer_o) |x, y| out_o = @max(out_o, @abs(x - y));
    var attn_p: f32 = 0;
    for (ref_ao, mer_ao) |x, y| attn_p = @max(attn_p, @abs(x - y));
    var attn_g: f32 = 0;
    for (ref_ga, mer_ga) |x, y| attn_g = @max(attn_g, @abs(x - y));
    var ffn_x: f32 = 0;
    for (ref_fx, mer_fx) |x, y| ffn_x = @max(ffn_x, @abs(bf16f(x) - bf16f(y)));
    var ffn_q: f32 = 0;
    for (ref_fq, mer_fq) |x, y| ffn_q = @max(ffn_q, @abs(x - y));
    var ffn_s: f32 = 0;
    for (ref_fs, mer_fs) |x, y| ffn_s = @max(ffn_s, @abs(x - y));
    var ffn_o: f32 = 0;
    for (ref_fo, mer_fo) |x, y| ffn_o = @max(ffn_o, @abs(x - y));
    var ffn_h: f32 = 0;
    for (ref_fh, mer_fh) |x, y| ffn_h = @max(ffn_h, @abs(bf16f(x) - bf16f(y)));
    var moe_o: f32 = 0;
    for (ref_mo, mer_mo) |x, y| moe_o = @max(moe_o, @abs(x - y));
    var moe_p: f32 = 0;
    for (ref_pk, mer_pk) |x, y| moe_p = @max(moe_p, @as(f32, @floatFromInt(@abs(x - y))));
    var moe_w: f32 = 0;
    for (ref_wt, mer_wt) |x, y| moe_w = @max(moe_w, @abs(x - y));
    var moe_g: f32 = 0;
    for (ref_mg, mer_mg) |x, y| moe_g = @max(moe_g, @abs(x - y));
    var l1_h: f32 = 0;
    for (ref_l1h, mer_l1h) |x, y| l1_h = @max(l1_h, @abs(bf16f(x) - bf16f(y)));
    var l1_p: f32 = 0;
    for (ref_l1p, mer_l1p) |x, y| l1_p = @max(l1_p, @abs(x - y));
    var l1_x: f32 = 0;
    for (ref_l1x, mer_l1x) |x, y| l1_x = @max(l1_x, @abs(bf16f(x) - bf16f(y)));
    var l1_q: f32 = 0;
    for (ref_l1q, mer_l1q) |x, y| l1_q = @max(l1_q, @abs(x - y));
    var l1_s: f32 = 0;
    for (ref_l1s, mer_l1s) |x, y| l1_s = @max(l1_s, @abs(x - y));
    var l1_o: f32 = 0;
    for (ref_l1o, mer_l1o) |x, y| l1_o = @max(l1_o, @abs(x - y));
    var l1_pt: f32 = 0;
    for (ref_l1pt, mer_l1pt) |x, y| l1_pt = @max(l1_pt, @abs(x - y));
    const exact = ref_id[0] == mer_id[0] and in_h == 0 and in_p == 0 and in_pt == 0 and out_x == 0 and out_q == 0 and out_s == 0 and out_o == 0 and attn_p == 0 and attn_g == 0 and ffn_x == 0 and ffn_q == 0 and ffn_s == 0 and ffn_o == 0 and ffn_h == 0 and moe_o == 0 and moe_p == 0 and moe_w == 0 and moe_g == 0 and l1_h == 0 and l1_p == 0 and l1_x == 0 and l1_q == 0 and l1_s == 0 and l1_o == 0 and l1_pt == 0;
    try w.print("{{\"rank\": {d}, \"merge_iso\": {{\"len\": {d}, \"ref_id\": {d}, \"mer_id\": {d}, \"in_h\": {d:.9}, \"in_pre\": {d:.9}, \"in_part\": {d:.9}, \"out_x\": {d:.9}, \"out_prea\": {d:.9}, \"out_post\": {d:.9}, \"out_comb\": {d:.9}, \"attn_part\": {d:.9}, \"attn_gather\": {d:.9}, \"ffn_x\": {d:.9}, \"ffn_pre\": {d:.9}, \"ffn_post\": {d:.9}, \"ffn_comb\": {d:.9}, \"ffn_h\": {d:.9}, \"moe_out\": {d:.9}, \"moe_pick\": {d:.9}, \"moe_wts\": {d:.9}, \"moe_gather\": {d:.9}, \"l1_in_h\": {d:.9}, \"l1_in_pre\": {d:.9}, \"l1_x\": {d:.9}, \"l1_prea\": {d:.9}, \"l1_post\": {d:.9}, \"l1_comb\": {d:.9}, \"l1_part\": {d:.9}, \"exact\": {}}}}}\n", .{ rank, len, ref_id[0], mer_id[0], in_h, in_p, in_pt, out_x, out_q, out_s, out_o, attn_p, attn_g, ffn_x, ffn_q, ffn_s, ffn_o, ffn_h, moe_o, moe_p, moe_w, moe_g, l1_h, l1_p, l1_x, l1_q, l1_s, l1_o, l1_pt, exact });
    try w.flush();
    return if (exact) 0 else 1;
}

fn hcpreTest(m: *dsv41.model.Model, w: anytype, a: std.mem.Allocator, rank: u32) !u8 {
    const e = &m.eng;
    const c = e.c;
    const d = c.hidden;
    const hc = c.hc;
    const nb = dsv41.tri_basic.hc_blocks;
    const rows: usize = 16;
    const lay = e.w.layers[0];
    const hrow = hc * d;
    const ha = try a.alloc(u16, rows * hrow);
    defer a.free(ha);
    const pa = try a.alloc(f32, rows * hc);
    defer a.free(pa);
    for (0..rows * hrow) |i| ha[i] = bf16Of(@as(f32, @floatFromInt((i * 13) % 101)) * 0.02 - 1.0);
    for (0..rows * hc) |i| pa[i] = @as(f32, @floatFromInt((i * 11) % 17)) * 0.03 - 0.2;
    const dev = struct {
        fn take(md: *dsv41.model.Model, bytes: usize) !u64 {
            return md.arena.take(bytes);
        }
    };
    const dh = try dev.take(m, rows * hrow * 2);
    const dp = try dev.take(m, rows * hc * 4);
    try dsv41.prompt.upload(e, dh, ha.ptr, rows * hrow * 2);
    try dsv41.prompt.upload(e, dp, pa.ptr, rows * hc * 4);
    const p0 = try a.alloc(f32, rows * nb * 32);
    defer a.free(p0);
    const p1 = try a.alloc(f32, rows * nb * 32);
    defer a.free(p1);
    @memset(p0, 0);
    @memset(p1, 1.0);
    const dp0 = try dev.take(m, rows * nb * 32 * 4);
    const dp1 = try dev.take(m, rows * nb * 32 * 4);
    try dsv41.prompt.upload(e, dp0, p0.ptr, rows * nb * 32 * 4);
    try dsv41.prompt.upload(e, dp1, p1.ptr, rows * nb * 32 * 4);
    const outs = try a.alloc(u64, 3);
    defer a.free(outs);
    const qs = try a.alloc(u64, 3);
    defer a.free(qs);
    const ss = try a.alloc(u64, 3);
    defer a.free(ss);
    const cs = try a.alloc(u64, 3);
    defer a.free(cs);
    for (0..3) |i| {
        outs[i] = try dev.take(m, rows * d * 2);
        qs[i] = try dev.take(m, rows * hc * 4);
        ss[i] = try dev.take(m, rows * hc * 4);
        cs[i] = try dev.take(m, rows * hc * hc * 4);
    }
    const parts = [_]u64{ dp0, dp1, dp0 };
    for (0..3) |i| {
        try dsv41.tri_basic.hcPre(e.t, dh, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], dp, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, outs[i], qs[i], ss[i], cs[i], parts[i], rows, d);
        try e.s.synchronize();
    }
    const hx = try a.alloc(u16, rows * d);
    defer a.free(hx);
    const hq = try a.alloc(f32, rows * hc);
    defer a.free(hq);
    const hs = try a.alloc(f32, rows * hc);
    defer a.free(hs);
    const hc2 = try a.alloc(f32, rows * hc * hc);
    defer a.free(hc2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(hx), outs[0]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(hq), qs[0]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(hs), ss[0]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(hc2), cs[0]);
    const ax = try a.alloc(u16, rows * d);
    defer a.free(ax);
    const aq = try a.alloc(f32, rows * hc);
    defer a.free(aq);
    const as = try a.alloc(f32, rows * hc);
    defer a.free(as);
    const ac = try a.alloc(f32, rows * hc * hc);
    defer a.free(ac);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ax), outs[1]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(aq), qs[1]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(as), ss[1]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ac), cs[1]);
    const bx = try a.alloc(u16, rows * d);
    defer a.free(bx);
    const bq = try a.alloc(f32, rows * hc);
    defer a.free(bq);
    const bs = try a.alloc(f32, rows * hc);
    defer a.free(bs);
    const bc = try a.alloc(f32, rows * hc * hc);
    defer a.free(bc);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(bx), outs[2]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(bq), qs[2]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(bs), ss[2]);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(bc), cs[2]);
    const eq = struct {
        fn f(x: anytype, y: anytype) bool {
            return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
        }
    }.f;
    const same = eq(hx, bx) and eq(hq, bq) and eq(hs, bs) and eq(hc2, bc);
    const part_same = eq(hx, ax) and eq(hq, aq) and eq(hs, as) and eq(hc2, ac);
    var pd: f32 = 0;
    for (hq, aq) |x, y| pd = @max(pd, @abs(x - y));
    try w.print("{{\"rank\": {d}, \"hcpre_test\": {{\"same_part\": {}, \"part_same\": {}, \"prea_part_diff\": {d:.9}}}}}\n", .{ rank, same, part_same, pd });
    try w.flush();
    return if (same and part_same) 0 else 1;
}

fn hcTest(m: *dsv41.model.Model, w: anytype, a: std.mem.Allocator, rank: u32) !u8 {
    const e = &m.eng;
    if (std.c.getenv("TF_DS_HC_TRITON") != null) m.aux.hc_mix = null; // force the Triton _hc_mix_pf
    const c = e.c;
    const d = c.hidden;
    const hc = c.hc;
    const world = e.world;
    const nb = dsv41.tri_basic.hc_blocks;
    const rows = 8;
    const big = 16;
    const lay = e.w.layers[0];
    const hrow = hc * d;
    const ha = try a.alloc(u16, rows * hrow);
    defer a.free(ha);
    const pa = try a.alloc(f32, rows * hc);
    defer a.free(pa);
    const ga = try a.alloc(f32, @as(usize, world) * rows * d);
    defer a.free(ga);
    const hb = try a.alloc(u16, big * hrow);
    defer a.free(hb);
    const pb = try a.alloc(f32, big * hc);
    defer a.free(pb);
    const gb = try a.alloc(f32, @as(usize, world) * big * d);
    defer a.free(gb);
    for (0..rows * hrow) |i| ha[i] = bf16Of(@as(f32, @floatFromInt((i * 13) % 101)) * 0.02 - 1.0);
    for (0..rows * hc) |i| pa[i] = @as(f32, @floatFromInt((i * 11) % 17)) * 0.03 - 0.2;
    for (0..@as(usize, world) * rows * d) |i| ga[i] = @as(f32, @floatFromInt((i * 7) % 43)) * 0.05 - 0.8;
    @memcpy(hb[0 .. rows * hrow], ha);
    @memcpy(pb[0 .. rows * hc], pa);
    @memcpy(gb[0 .. @as(usize, world) * rows * d], ga);
    for (rows * hrow..big * hrow) |i| hb[i] = bf16Of(@as(f32, @floatFromInt((i * 17) % 89)) * 0.02 - 0.9);
    for (rows * hc..big * hc) |i| pb[i] = @as(f32, @floatFromInt((i * 5) % 13)) * 0.04 - 0.1;
    for (@as(usize, world) * rows * d..@as(usize, world) * big * d) |i| gb[i] = @as(f32, @floatFromInt((i * 3) % 31)) * 0.06 - 0.7;

    const dev = struct {
        fn take(md: *dsv41.model.Model, bytes: usize) !u64 {
            return md.arena.take(bytes);
        }
    };
    const hA = try dev.take(m, rows * hrow * 2);
    const pA = try dev.take(m, rows * hc * 4);
    const gA = try dev.take(m, @as(usize, world) * rows * d * 4);
    const oA = try dev.take(m, rows * d * 2);
    const qA = try dev.take(m, rows * hc * 4);
    const sA = try dev.take(m, rows * hc * 4);
    const cA = try dev.take(m, rows * hc * hc * 4);
    const sA2 = try dev.take(m, rows * hc * 4);
    const cA2 = try dev.take(m, rows * hc * hc * 4);
    const sA3 = try dev.take(m, rows * hc * 4);
    const cA3 = try dev.take(m, rows * hc * hc * 4);
    const rA = try dev.take(m, rows * nb * 32 * 4);
    const xA = try dev.take(m, rows * hrow * 2);
    const hB = try dev.take(m, big * hrow * 2);
    const pB = try dev.take(m, big * hc * 4);
    const gB = try dev.take(m, @as(usize, world) * big * d * 4);
    const oB = try dev.take(m, big * d * 2);
    const qB = try dev.take(m, big * hc * 4);
    const sB = try dev.take(m, big * hc * 4);
    const cB = try dev.take(m, big * hc * hc * 4);
    const rB = try dev.take(m, big * nb * 32 * 4);
    const xB = try dev.take(m, big * hrow * 2);
    try dsv41.prompt.upload(e, hA, ha.ptr, rows * hrow * 2);
    try dsv41.prompt.upload(e, pA, pa.ptr, rows * hc * 4);
    try dsv41.prompt.upload(e, gA, ga.ptr, @as(usize, world) * rows * d * 4);
    try dsv41.prompt.upload(e, hB, hb.ptr, big * hrow * 2);
    try dsv41.prompt.upload(e, pB, pb.ptr, big * hc * 4);
    try dsv41.prompt.upload(e, gB, gb.ptr, @as(usize, world) * big * d * 4);
    const part0 = try a.alloc(f32, rows * nb * 32);
    defer a.free(part0);
    const part1 = try a.alloc(f32, rows * nb * 32);
    defer a.free(part1);
    @memset(part0, 0);
    @memset(part1, 1.0);
    const post0 = try a.alloc(f32, rows * hc);
    defer a.free(post0);
    const comb0 = try a.alloc(f32, rows * hc * hc);
    defer a.free(comb0);
    for (0..rows * hc) |i| post0[i] = @as(f32, @floatFromInt((i * 3) % 11)) * 0.02 - 0.1;
    for (0..rows * hc * hc) |i| comb0[i] = @as(f32, @floatFromInt((i * 5) % 13)) * 0.01 + 0.05;
    try dsv41.prompt.upload(e, sA, post0.ptr, rows * hc * 4);
    try dsv41.prompt.upload(e, cA, comb0.ptr, rows * hc * hc * 4);
    try dsv41.prompt.upload(e, sA2, post0.ptr, rows * hc * 4);
    try dsv41.prompt.upload(e, cA2, comb0.ptr, rows * hc * hc * 4);
    try dsv41.prompt.upload(e, sB, post0.ptr, rows * hc * 4);
    try dsv41.prompt.upload(e, cB, comb0.ptr, rows * hc * hc * 4);
    try dsv41.prompt.upload(e, rA, part0.ptr, rows * nb * 32 * 4);
    _ = try dsv41.tri_hc.hcPrePf(e.t, hA, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], pA, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, oA, qA, sA, cA, rA, .{ .gathered = gA, .world = world, .h_out = xA }, rows, d);
    try e.s.synchronize();
    const r_o = try a.alloc(u16, rows * d);
    defer a.free(r_o);
    const r_q = try a.alloc(f32, rows * hc);
    defer a.free(r_q);
    const r_s = try a.alloc(f32, rows * hc);
    defer a.free(r_s);
    const r_c = try a.alloc(f32, rows * hc * hc);
    defer a.free(r_c);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(r_o), oA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(r_q), qA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(r_s), sA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(r_c), cA);
    // second launch, identical inputs, different stale part
    const rA2 = try dev.take(m, rows * nb * 32 * 4);
    try dsv41.prompt.upload(e, rA2, part1.ptr, rows * nb * 32 * 4);
    _ = try dsv41.tri_hc.hcPrePf(e.t, hA, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], pA, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, oA, qA, sA2, cA2, rA2, .{ .gathered = gA, .world = world, .h_out = xA }, rows, d);
    try e.s.synchronize();
    const t_o = try a.alloc(u16, rows * d);
    defer a.free(t_o);
    const t_q = try a.alloc(f32, rows * hc);
    defer a.free(t_q);
    const t_s = try a.alloc(f32, rows * hc);
    defer a.free(t_s);
    const t_c = try a.alloc(f32, rows * hc * hc);
    defer a.free(t_c);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(t_o), oA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(t_q), qA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(t_s), sA2);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(t_c), cA2);
    const same = std.mem.eql(u8, std.mem.sliceAsBytes(r_o), std.mem.sliceAsBytes(t_o)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_q), std.mem.sliceAsBytes(t_q)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_s), std.mem.sliceAsBytes(t_s)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_c), std.mem.sliceAsBytes(t_c));
    // third launch, same inputs and the same initial part as the first
    const rA3 = try dev.take(m, rows * nb * 32 * 4);
    try dsv41.prompt.upload(e, rA3, part0.ptr, rows * nb * 32 * 4);
    try dsv41.prompt.upload(e, sA3, post0.ptr, rows * hc * 4);
    try dsv41.prompt.upload(e, cA3, comb0.ptr, rows * hc * hc * 4);
    _ = try dsv41.tri_hc.hcPrePf(e.t, hA, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], pA, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, oA, qA, sA3, cA3, rA3, .{ .gathered = gA, .world = world, .h_out = xA }, rows, d);
    try e.s.synchronize();
    const v_o = try a.alloc(u16, rows * d);
    defer a.free(v_o);
    const v_q = try a.alloc(f32, rows * hc);
    defer a.free(v_q);
    const v_s = try a.alloc(f32, rows * hc);
    defer a.free(v_s);
    const v_c = try a.alloc(f32, rows * hc * hc);
    defer a.free(v_c);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(v_o), oA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(v_q), qA);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(v_s), sA3);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(v_c), cA3);
    const same_part = std.mem.eql(u8, std.mem.sliceAsBytes(r_o), std.mem.sliceAsBytes(v_o)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_q), std.mem.sliceAsBytes(v_q)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_s), std.mem.sliceAsBytes(v_s)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_c), std.mem.sliceAsBytes(v_c));
    // 16-row launch, first 8 rows' inputs identical
    try dsv41.prompt.upload(e, rB, part0.ptr, rows * nb * 32 * 4);
    _ = try dsv41.tri_hc.hcPrePf(e.t, hB, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], pB, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, oB, qB, sB, cB, rB, .{ .gathered = gB, .world = world, .h_out = xB }, big, d);
    try e.s.synchronize();
    const u_o = try a.alloc(u16, big * d);
    defer a.free(u_o);
    const u_q = try a.alloc(f32, big * hc);
    defer a.free(u_q);
    const u_s = try a.alloc(f32, big * hc);
    defer a.free(u_s);
    const u_c = try a.alloc(f32, big * hc * hc);
    defer a.free(u_c);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(u_o), oB);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(u_q), qB);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(u_s), sB);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(u_c), cB);
    const rows_ok = std.mem.eql(u8, std.mem.sliceAsBytes(r_o[0 .. rows * d]), std.mem.sliceAsBytes(u_o[0 .. rows * d])) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_q), std.mem.sliceAsBytes(u_q[0 .. rows * hc])) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_s), std.mem.sliceAsBytes(u_s[0 .. rows * hc])) and
        std.mem.eql(u8, std.mem.sliceAsBytes(r_c), std.mem.sliceAsBytes(u_c[0 .. rows * hc * hc]));
    var pd: f32 = 0;
    for (r_s, t_s) |x, y| pd = @max(pd, @abs(x - y));
    var bd: f32 = 0;
    for (r_s, u_s[0 .. rows * hc]) |x, y| bd = @max(bd, @abs(x - y));
    try w.print("{{\"rank\": {d}, \"hc_test\": {{\"same_exact\": {}, \"rows_exact\": {}, \"post_same_diff\": {d:.9}, \"post_rows_diff\": {d:.9}, \"same_part\": {}}}}}\n", .{ rank, same, rows_ok, pd, bd, same_part });
    try w.flush();
    return if (same and rows_ok) 0 else 1;
}

fn zeroPart(m: *dsv41.model.Model, rows: usize) !void {
    const stride: usize = dsv41.tri_basic.hc_blocks * 32 * 4;
    try dsv41.prompt.fill(&m.eng, m.ch.part, 0, rows * stride);
}

fn bf16f(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn mergeTest(m: *dsv41.model.Model, len: usize, w: anytype, a: std.mem.Allocator, rank: u32) !u8 {
    const e = &m.eng;
    dsv41.prompt.skip_engram = std.c.getenv("TF_DS_MERGE_NO_ENGRAM") != null;
    dsv41.prompt.zero_part = true;
    m.aux.hc_mix = null; // the aux hc_mix_pf is not deterministic at these rows; use the Triton one
    if (len == 0 or len > e.c.window or 2 * len > m.ch.cap) return error.BadMergeTest;
    const ids_a = try a.alloc(i32, len);
    defer a.free(ids_a);
    const ids_b = try a.alloc(i32, len);
    defer a.free(ids_b);
    for (0..len) |i| {
        ids_a[i] = @intCast(100 + (i * 37) % 5000);
        ids_b[i] = @intCast(200 + (i * 53) % 5000);
    }
    const count: usize = @as(usize, e.world) * e.w.head.n;
    const ref_a = try a.alloc(f32, count);
    defer a.free(ref_a);
    const ref_b = try a.alloc(f32, count);
    defer a.free(ref_b);
    const got_a = try a.alloc(f32, count);
    defer a.free(got_a);
    const got_b = try a.alloc(f32, count);
    defer a.free(got_b);
    const ref_on = try a.alloc(f32, count);
    defer a.free(ref_on);
    const base_b = (len + 1) / 2 * 2; // even: ratio 2's view
    const cl = e.c.candidate_source;
    const comp_n = len * (e.c.head_dim / 2);
    const comp_s = len * (e.c.head_dim / 16);
    const idx_n = len * (e.c.index_head_dim / 2);
    const idx_s = len * (e.c.index_head_dim / 32);
    const ref_cc = try a.alloc(u8, comp_n);
    defer a.free(ref_cc);
    const ref_cs = try a.alloc(u8, comp_s);
    defer a.free(ref_cs);
    const ref_ic = try a.alloc(u8, idx_n);
    defer a.free(ref_ic);
    const ref_is = try a.alloc(u8, idx_s);
    defer a.free(ref_is);
    const mer_cc = try a.alloc(u8, comp_n);
    defer a.free(mer_cc);
    const mer_cs = try a.alloc(u8, comp_s);
    defer a.free(mer_cs);
    const mer_ic = try a.alloc(u8, idx_n);
    defer a.free(mer_ic);
    const mer_is = try a.alloc(u8, idx_s);
    defer a.free(mer_is);
    const stride: usize = e.c.hc * e.c.hidden;
    const tr_a = try a.alloc(u16, (@as(usize, e.c.layers) + 2) * stride);
    defer a.free(tr_a);
    const tr_m = try a.alloc(u16, (@as(usize, e.c.layers) + 2) * stride);
    defer a.free(tr_m);
    const tr_steps: usize = @as(usize, e.c.layers) + 2;
    const hc_t = e.c.hc;
    const tr_pa = try a.alloc(f32, tr_steps * hc_t);
    defer a.free(tr_pa);
    const tr_qa = try a.alloc(f32, tr_steps * hc_t);
    defer a.free(tr_qa);
    const tr_ca = try a.alloc(f32, tr_steps * hc_t * hc_t);
    defer a.free(tr_ca);
    const tr_pm = try a.alloc(f32, tr_steps * hc_t);
    defer a.free(tr_pm);
    const tr_qm = try a.alloc(f32, tr_steps * hc_t);
    defer a.free(tr_qm);
    const tr_cm = try a.alloc(f32, tr_steps * hc_t * hc_t);
    defer a.free(tr_cm);
    var t_a = dsv41.prompt.Trace{ .row = len - 1, .buf = tr_a, .pre = tr_pa, .post = tr_qa, .comb = tr_ca };
    var t_m = dsv41.prompt.Trace{ .row = len - 1, .buf = tr_m, .pre = tr_pm, .post = tr_qm, .comb = tr_cm };
    const ref_ao = try a.alloc(f32, e.c.hidden);
    defer a.free(ref_ao);
    const mer_ao = try a.alloc(f32, e.c.hidden);
    defer a.free(mer_ao);
    var st_a = dsv41.prompt.StageAttn{ .layer = cl, .row = len - 1, .out = ref_ao };
    var st_m = dsv41.prompt.StageAttn{ .layer = cl, .row = len - 1, .out = mer_ao };
    const ref_ga = try a.alloc(f32, @as(usize, e.world) * e.c.hidden);
    defer a.free(ref_ga);
    const mer_ga = try a.alloc(f32, @as(usize, e.world) * e.c.hidden);
    defer a.free(mer_ga);
    var g_a = dsv41.prompt.StageGather{ .layer = cl, .row = len - 1, .out = ref_ga };
    var g_m = dsv41.prompt.StageGather{ .layer = cl, .row = len - 1, .out = mer_ga };
    const ref_x = try a.alloc(u16, e.c.hidden);
    defer a.free(ref_x);
    const mer_x = try a.alloc(u16, e.c.hidden);
    defer a.free(mer_x);
    const ref_mo = try a.alloc(f32, e.c.hidden);
    defer a.free(ref_mo);
    const mer_mo = try a.alloc(f32, e.c.hidden);
    defer a.free(mer_mo);
    var f_a = dsv41.prompt.StageFfn{ .layer = 0, .row = len - 1, .x = ref_x, .moe = ref_mo };
    var f_m = dsv41.prompt.StageFfn{ .layer = 0, .row = len - 1, .x = mer_x, .moe = mer_mo };
    const ref_m19 = try a.alloc(f32, e.c.hidden);
    defer a.free(ref_m19);
    const mer_m19 = try a.alloc(f32, e.c.hidden);
    defer a.free(mer_m19);
    const ref_h20 = try a.alloc(u16, e.c.hidden);
    defer a.free(ref_h20);
    const mer_h20 = try a.alloc(u16, e.c.hidden);
    defer a.free(mer_h20);
    const ref_hp = try a.alloc(u16, e.c.hidden);
    defer a.free(ref_hp);
    const mer_hp = try a.alloc(u16, e.c.hidden);
    defer a.free(mer_hp);
    var s19_a = dsv41.prompt.Stage19{ .layer = cl - 1, .row = len - 1, .moe19 = ref_m19, .h20 = ref_h20, .hpost = ref_hp };
    var s19_m = dsv41.prompt.Stage19{ .layer = cl - 1, .row = len - 1, .moe19 = mer_m19, .h20 = mer_h20, .hpost = mer_hp };
    const hc = e.c.hc;
    const r_pre = try a.alloc(f32, hc);
    defer a.free(r_pre);
    const r_prea = try a.alloc(f32, hc);
    defer a.free(r_prea);
    const r_post = try a.alloc(f32, hc);
    defer a.free(r_post);
    const r_comb = try a.alloc(f32, hc * hc);
    defer a.free(r_comb);
    const r_pre19 = try a.alloc(f32, hc);
    defer a.free(r_pre19);
    const m_pre = try a.alloc(f32, hc);
    defer a.free(m_pre);
    const m_prea = try a.alloc(f32, hc);
    defer a.free(m_prea);
    const m_post = try a.alloc(f32, hc);
    defer a.free(m_post);
    const m_comb = try a.alloc(f32, hc * hc);
    defer a.free(m_comb);
    const m_pre19 = try a.alloc(f32, hc);
    defer a.free(m_pre19);
    const r_part = try a.alloc(f32, 1280);
    defer a.free(r_part);
    const m_part = try a.alloc(f32, 1280);
    defer a.free(m_part);
    const r_post19 = try a.alloc(f32, hc);
    defer a.free(r_post19);
    const m_post19 = try a.alloc(f32, hc);
    defer a.free(m_post19);
    const r_gm = try a.alloc(f32, @as(usize, e.world) * e.c.hidden);
    defer a.free(r_gm);
    const m_gm = try a.alloc(f32, @as(usize, e.world) * e.c.hidden);
    defer a.free(m_gm);
    var sg_a = dsv41.prompt.StageGm{ .layer = cl - 1, .row = len - 1, .out = r_gm };
    var sg_m = dsv41.prompt.StageGm{ .layer = cl - 1, .row = len - 1, .out = m_gm };
    var ss_a = dsv41.prompt.StageState{ .layer = cl, .row = len - 1, .pre = r_pre, .prea = r_prea, .post = r_post, .comb = r_comb, .part = r_part, .pre19 = r_pre19, .post19 = r_post19 };
    var ss_m = dsv41.prompt.StageState{ .layer = cl, .row = len - 1, .pre = m_pre, .prea = m_prea, .post = m_post, .comb = m_comb, .part = m_part, .pre19 = m_pre19, .post19 = m_post19 };
    const tr_b = try a.alloc(u16, (@as(usize, e.c.layers) + 2) * stride);
    defer a.free(tr_b);
    var t_b = dsv41.prompt.Trace{ .row = len - 1, .buf = tr_b };
    // a reference fill must not reuse the previous prompt's Engram ahead rows
    if (m.ahead) |th| th.join();
    m.ahead = null;
    if (m.eh) |*eh| eh.ahead_ready = .{ false, false };
    dsv41.prompt.prompt_batch = false;
    try zeroPart(m, 2 * len);
    dsv41.prompt.trace = &t_a;
    dsv41.prompt.stage_attn = &st_a;
    dsv41.prompt.stage_gather = &g_a;
    dsv41.prompt.stage_ffn = &f_a;
    dsv41.prompt.stage19 = &s19_a;
    dsv41.prompt.stage_state = &ss_a;
    dsv41.prompt.stage_gm = &sg_a;
    try m.fillBegin(0, 0);
    _ = try m.fillChunk(ids_a, 0, len, 0, false);
    try m.stream.synchronize();
    dsv41.prompt.trace = null;
    dsv41.prompt.stage_attn = null;
    dsv41.prompt.stage_gather = null;
    dsv41.prompt.stage_ffn = null;
    dsv41.prompt.stage19 = null;
    dsv41.prompt.stage_state = null;
    dsv41.prompt.stage_gm = null;
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_a), m.promptLogits());
    try gpu.copyD2H(m.ctx.d, ref_cc, m.caches.comp_codes[cl]);
    try gpu.copyD2H(m.ctx.d, ref_cs, m.caches.comp_scales[cl]);
    try gpu.copyD2H(m.ctx.d, ref_ic, m.caches.idx_codes[cl]);
    try gpu.copyD2H(m.ctx.d, ref_is, m.caches.idx_scales[cl]);
    // A alone with the flag on: the based ring at this row count, no second sequence
    if (m.ahead) |th| th.join();
    m.ahead = null;
    if (m.eh) |*eh| eh.ahead_ready = .{ false, false };
    dsv41.prompt.prompt_batch = true;
    try zeroPart(m, 2 * len);
    try m.fillBegin(0, 0);
    _ = try m.fillChunk(ids_a, 0, len, 0, false);
    try m.stream.synchronize();
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_on), m.promptLogits());
    if (m.ahead) |th| th.join();
    m.ahead = null;
    if (m.eh) |*eh| eh.ahead_ready = .{ false, false };
    try zeroPart(m, 2 * len);
    dsv41.prompt.trace = &t_b;
    try m.fillBegin(1, base_b);
    _ = try m.fillChunk(ids_b, 0, len, 0, false);
    try m.stream.synchronize();
    dsv41.prompt.trace = null;
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ref_b), m.promptLogits());
    dsv41.prompt.prompt_batch = true;
    try zeroPart(m, 2 * len);
    dsv41.prompt.trace = &t_m;
    dsv41.prompt.stage_attn = &st_m;
    dsv41.prompt.stage_gather = &g_m;
    dsv41.prompt.stage_ffn = &f_m;
    dsv41.prompt.stage19 = &s19_m;
    dsv41.prompt.stage_state = &ss_m;
    dsv41.prompt.stage_gm = &sg_m;
    try m.fillMerged(ids_a, ids_b, 0, 0, 1, base_b);
    try m.stream.synchronize();
    dsv41.prompt.trace = null;
    dsv41.prompt.stage_attn = null;
    dsv41.prompt.stage_gather = null;
    dsv41.prompt.stage_ffn = null;
    dsv41.prompt.stage19 = null;
    dsv41.prompt.stage_state = null;
    dsv41.prompt.stage_gm = null;
    var ao_max: f32 = 0;
    for (ref_ao, mer_ao) |x, y| ao_max = @max(ao_max, @abs(x - y));
    var ga_max: f32 = 0;
    for (ref_ga, mer_ga) |x, y| ga_max = @max(ga_max, @abs(x - y));
    var x_max: f32 = 0;
    for (ref_x, mer_x) |x, y| x_max = @max(x_max, @abs(bf16f(x) - bf16f(y)));
    var mo_max: f32 = 0;
    for (ref_mo, mer_mo) |x, y| mo_max = @max(mo_max, @abs(x - y));
    var m19_max: f32 = 0;
    for (ref_m19, mer_m19) |x, y| m19_max = @max(m19_max, @abs(x - y));
    var h20_max: f32 = 0;
    for (ref_h20, mer_h20) |x, y| h20_max = @max(h20_max, @abs(bf16f(x) - bf16f(y)));
    var hp_max: f32 = 0;
    for (ref_hp, mer_hp) |x, y| hp_max = @max(hp_max, @abs(bf16f(x) - bf16f(y)));
    var pre_max: f32 = 0;
    for (r_pre, m_pre) |x, y| pre_max = @max(pre_max, @abs(x - y));
    var prea_max: f32 = 0;
    for (r_prea, m_prea) |x, y| prea_max = @max(prea_max, @abs(x - y));
    var post_max: f32 = 0;
    for (r_post, m_post) |x, y| post_max = @max(post_max, @abs(x - y));
    var comb_max: f32 = 0;
    for (r_comb, m_comb) |x, y| comb_max = @max(comb_max, @abs(x - y));
    var pre19_max: f32 = 0;
    for (r_pre19, m_pre19) |x, y| pre19_max = @max(pre19_max, @abs(x - y));
    var part_max: f32 = 0;
    for (r_part, m_part) |x, y| part_max = @max(part_max, @abs(x - y));
    var post19_max: f32 = 0;
    for (r_post19, m_post19) |x, y| post19_max = @max(post19_max, @abs(x - y));
    var gm_max: f32 = 0;
    for (r_gm, m_gm) |x, y| gm_max = @max(gm_max, @abs(x - y));
    var state_first: usize = 9999;
    var state_max: f32 = 0;
    const st_steps = @min(t_a.s_at, t_m.s_at);
    for (1..st_steps) |st| {
        var d: f32 = 0;
        for (0..hc_t) |j| {
            d = @max(d, @abs(t_a.pre[st * hc_t + j] - t_m.pre[st * hc_t + j]));
            d = @max(d, @abs(t_a.post[st * hc_t + j] - t_m.post[st * hc_t + j]));
        }
        for (0..hc_t * hc_t) |j| d = @max(d, @abs(t_a.comb[st * hc_t * hc_t + j] - t_m.comb[st * hc_t * hc_t + j]));
        if (d > 0 and state_first == 9999) {
            state_first = st;
            state_max = d;
        }
    }
    const ids_got = try a.alloc(i64, 2 * len);
    defer a.free(ids_got);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(ids_got), m.ch.ids);
    var ids_ok = true;
    for (0..len) |i| {
        if (ids_got[i] != ids_a[i] or ids_got[len + i] != ids_b[i]) ids_ok = false;
    }
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(got_a), m.ch.head_b);
    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(got_b), m.ch.head_g);
    try gpu.copyD2H(m.ctx.d, mer_cc, m.caches.comp_codes[cl]);
    try gpu.copyD2H(m.ctx.d, mer_cs, m.caches.comp_scales[cl]);
    try gpu.copyD2H(m.ctx.d, mer_ic, m.caches.idx_codes[cl]);
    try gpu.copyD2H(m.ctx.d, mer_is, m.caches.idx_scales[cl]);
    var cc_diff: usize = 0;
    var cs_diff: usize = 0;
    var ic_diff: usize = 0;
    var is_diff: usize = 0;
    for (ref_cc, mer_cc) |x, y| if (x != y) {
        cc_diff += 1;
    };
    for (ref_cs, mer_cs) |x, y| if (x != y) {
        cs_diff += 1;
    };
    for (ref_ic, mer_ic) |x, y| if (x != y) {
        ic_diff += 1;
    };
    for (ref_is, mer_is) |x, y| if (x != y) {
        is_diff += 1;
    };
    const a_ok = std.mem.eql(u8, std.mem.sliceAsBytes(ref_a), std.mem.sliceAsBytes(got_a));
    const b_ok = std.mem.eql(u8, std.mem.sliceAsBytes(ref_b), std.mem.sliceAsBytes(got_b));
    var amax: usize = 0;
    var bmax: usize = 0;
    var armax: usize = 0;
    var brmax: usize = 0;
    var adiff: f32 = 0;
    var bdiff: f32 = 0;
    var ondiff: f32 = 0;
    var on_max: usize = 0;
    for (ref_on, 0..) |v, i| {
        if (v > ref_on[on_max]) on_max = i;
        ondiff = @max(ondiff, @abs(v - ref_a[i]));
    }
    for (got_a, 0..) |v, i| {
        if (v > got_a[amax]) amax = i;
        if (ref_a[i] > ref_a[armax]) armax = i;
        adiff = @max(adiff, @abs(v - ref_a[i]));
    }
    for (got_b, 0..) |v, i| {
        if (v > got_b[bmax]) bmax = i;
        if (ref_b[i] > ref_b[brmax]) brmax = i;
        bdiff = @max(bdiff, @abs(v - ref_b[i]));
    }
    var emb_b: f32 = 0;
    for (0..stride) |j| emb_b = @max(emb_b, @abs(bf16f(tr_m[j]) - bf16f(tr_b[j])));
    var first: ?usize = null;
    var fmax: f32 = 0;
    const steps = @min(t_a.at / stride, t_m.at / stride);
    for (0..steps) |l| {
        var d: f32 = 0;
        for (0..stride) |j| {
            const x = bf16f(tr_a[l * stride + j]);
            const y = bf16f(tr_m[l * stride + j]);
            d = @max(d, @abs(x - y));
        }
        if (d > 0 and first == null) {
            first = l;
            fmax = d;
        }
    }
    try w.print("{{\"rank\": {d}, \"merge_test\": {{\"len\": {d}, \"a_exact\": {}, \"b_exact\": {}, \"a_maxdiff\": {d:.6}, \"b_maxdiff\": {d:.6}, \"on_exact\": {}, \"on_maxdiff\": {d:.6}, \"trace_first\": {}, \"trace_maxdiff\": {d:.6}, \"pre_max\": {d:.6}, \"prea_max\": {d:.6}, \"post_max\": {d:.6}, \"comb_max\": {d:.6}, \"pre19_max\": {d:.6}, \"part_max\": {d:.6}, \"post19_max\": {d:.6}, \"state_first\": {d}, \"state_max\": {d:.6}, \"gm_max\": {d:.6}}}}}\n", .{ rank, len, a_ok, b_ok, adiff, bdiff, std.mem.eql(u8, std.mem.sliceAsBytes(ref_on), std.mem.sliceAsBytes(ref_a)), ondiff, first orelse 9999, fmax, pre_max, prea_max, post_max, comb_max, pre19_max, part_max, post19_max, state_first, state_max, gm_max });
    try w.flush();
    return if (a_ok and b_ok) 0 else 1;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 8) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    var o: dsv41.model.Options = .{
        .model_dir = args[1],
        .cache_dir = args[2],
        .rank = try std.fmt.parseInt(u32, args[3], 10),
        .world = try std.fmt.parseInt(u32, args[4], 10),
        .master = try dsv41.link.parseIp(args[5]),
        .port = try std.fmt.parseInt(u16, args[6], 10),
        .kit_dir = args[7],
        .open_coll = if (gpu.backend == .hip) dsv41.tcp_coll.open else null,
        .attn_side = gpu.backend == .hip, // --attn-side 0: off (rank 0: TF_DS_ATTN_SIDE)
    };
    var requests_file: ?[]const u8 = null;
    var parallel: ?usize = null; // default: every stream of the pool
    var arena_gib: ?usize = null;
    var profile = false;
    // TF_DS_CLOCK_MARKS=1 with --profile: a GPU clock at every round phase mark (in the graphs too; it splits their
    // PDL chains, so the stretch totals run long), else only around the stretches
    const clock_marks: u8 = if (std.c.getenv("TF_DS_CLOCK_MARKS")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0 else 0;
    var phases = false; // --profile 2: also the rounds' GPU time by phase (eager rounds)
    var serial = false; // --serial 1: every stream without drafts (one row a round)
    var fix_k: ?usize = null; // --fix-k K: every drafted stream verifies K drafts a round (a cost measurement)
    var merge_test: ?usize = null; // --merge-test N: two N-token prompts, separate vs merged, then exit
    var hc_test = false; // --hc-test 1: the aux hcMixPf same-input/row-count gate
    var merge_bench: ?usize = null; // --merge-bench N: separate vs merged N-token prompts, timed
    var attn_test = false; // --attn-test 1: the aux sparse_attn determinism gate
    var hcpre_test = false; // --hcpre-test 1: the non-posted hcPre determinism/stale-part gate
    var merge_iso: ?usize = null; // --merge-iso N: the isolated layer-0 A row snapshot
    var ai: usize = 8;
    while (ai + 1 < args.len) : (ai += 2) {
        const key = args[ai];
        const val = args[ai + 1];
        if (std.mem.eql(u8, key, "--requests")) {
            requests_file = val;
        } else if (std.mem.eql(u8, key, "--parallel")) {
            parallel = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--round-rows")) {
            o.round_rows = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--round-ms")) {
            o.round_ms = try dsv41.lanes.parseMs(a, val);
        } else if (std.mem.eql(u8, key, "--draft-ms")) {
            o.draft_ms = try dsv41.scheduler_costs.parseDraft(val);
        } else if (std.mem.eql(u8, key, "--streams")) {
            o.streams = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--pool")) {
            o.pool = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--context")) {
            o.context = try std.fmt.parseInt(usize, val, 10); // one stream's most positions (0: the pool)
        } else if (std.mem.eql(u8, key, "--drafts")) {
            o.drafts = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--arena-gib")) {
            arena_gib = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--aio")) {
            o.engram_aio = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--prefetch")) {
            o.prefetch = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--side")) {
            o.side = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--attn-side")) {
            o.attn_side = gpu.backend == .hip and !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--graphs")) {
            o.graphs = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--serial")) {
            serial = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--fix-k")) {
            fix_k = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--merge-test")) {
            merge_test = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--hc-test")) {
            hc_test = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--merge-bench")) {
            merge_bench = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--attn-test")) {
            attn_test = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--hcpre-test")) {
            hcpre_test = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--merge-iso")) {
            merge_iso = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "--rdma")) {
            o.rdma_devices = val;
        } else if (std.mem.eql(u8, key, "--profile")) {
            profile = !std.mem.eql(u8, val, "0");
            phases = std.mem.eql(u8, val, "2");
        } else if (std.mem.eql(u8, key, "--engram")) {
            o.engram_dir = val;
        } else if (std.mem.eql(u8, key, "--token-map")) {
            o.token_map = val;
        } else if (std.mem.eql(u8, key, "--rdma-kernels")) {
            o.rdma_kernels = val;
        } else if (std.mem.eql(u8, key, "--vision-bias")) {
            o.vision_bias = val;
        } else if (std.mem.eql(u8, key, "--modalities")) {
            o.modalities = std.meta.stringToEnum(dsv41.model.Modalities, val) orelse return error.BadArgument;
        } else if (std.mem.eql(u8, key, "--image-tokens")) {
            o.image_rows = try dsv41.model.imageRowsFrom(val, gpu.backend == .hip);
        } else if (std.mem.eql(u8, key, "--hip-kit")) {
            o.hip_kit = val;
        } else if (std.mem.eql(u8, key, "--logits-sha")) {
            dsv41.lanes.logits_sha = !std.mem.eql(u8, val, "0");
        } else if (std.mem.eql(u8, key, "--logits-dump")) {
            dsv41.lanes.logits_dump = val;
        } else return error.BadArgument;
    }
    const par = parallel orelse o.streams;
    if (par == 0 or par > o.streams or o.streams > dsv41.model.max_streams) return error.BadArgument;
    o.arena_bytes = (arena_gib orelse 0) << 30; // (0: the arena grows as the buffers ask)
    o.phase_timer = phases; // (in the pair handshake: a timed chunk runs its halves apart)
    o.disk = dsv41.disk.wanted(o.world); // sf-disk (TF_DS_PROMPT_DISK_*; both ranks alike: the handshake checks it)

    var out_buf: [1 << 14]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    const w = &out.interface;

    // rank 1 leaves through rank1Exit after its teardown (this defer runs last): a stop is 0, a lost peer 1
    var rank1_code: u8 = 1;
    var rank1_leaving = false; // only its two normal ways out; an error exit is unchanged
    defer if (o.rank != 0 and rank1_leaving) rank1Exit(rank1_code);

    var driver = try gpu.Driver.open();
    defer driver.close();
    var ctx = try gpu.Context.init(&driver, 0);
    defer ctx.deinit();
    const t0 = std.Io.Timestamp.now(io, .awake);
    const m = try dsv41.model.Model.open(gpa, io, &ctx, o);
    defer m.close();
    // the settings a run's evidence depends on: replay_floor (TF_DS_REPLAY_FLOOR, in the peers' handshake), side and
    // engram_aio (rank-local: --side, --aio; engram_aio only with the Engram tables)
    try w.print("{{\"rank\": {d}, \"loaded_s\": {d:.1}, \"pool\": {d}, \"context\": {d}, \"drafts\": {}, \"arena_used\": {d}, \"arena_reserved\": {d}, \"replay_floor\": {}, \"side\": {}, \"engram_aio\": {}}}\n", .{ o.rank, seconds(t0, io), o.pool, m.context_cap, m.drafting(), m.arena.used, m.arena.reserved, dsv41.prompt.replay_floor, o.side, m.aio != null });
    try w.flush();

    if (merge_iso) |len| {
        const code = mergeIso(m, len, w, a, o.rank) catch |err| {
            try w.print("{{\"rank\": {d}, \"merge_iso_error\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            std.c._exit(1);
        };
        std.c._exit(code);
    }

    if (hcpre_test) {
        const code = hcpreTest(m, w, a, o.rank) catch |err| {
            try w.print("{{\"rank\": {d}, \"hcpre_test_error\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            std.c._exit(1);
        };
        std.c._exit(code);
    }

    if (attn_test) {
        const code = attnTest(m, w, a, o.rank) catch |err| {
            try w.print("{{\"rank\": {d}, \"attn_test_error\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            std.c._exit(1);
        };
        std.c._exit(code);
    }

    if (merge_bench) |len| {
        const code = mergeBench(m, len, w, a, o.rank) catch |err| {
            try w.print("{{\"rank\": {d}, \"merge_bench_error\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            std.c._exit(1);
        };
        std.c._exit(code);
    }

    if (hc_test) {
        const code = hcTest(m, w, a, o.rank) catch |err| {
            try w.print("{{\"rank\": {d}, \"hc_test_error\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            std.c._exit(1);
        };
        std.c._exit(code);
    }

    if (merge_test) |len| {
        const code = mergeTest(m, len, w, a, o.rank) catch |err| {
            try w.print("{{\"rank\": {d}, \"merge_test_error\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            if (o.rank != 0) {
                rank1_code = 1;
                rank1_leaving = true;
                return 1;
            }
            return 1;
        };
        if (o.rank != 0) std.c._exit(code); // (defers' GPU teardown can fault; the result is out)
        std.c._exit(code);
    }

    if (o.rank != 0) {
        if (profile) {
            m.prof = true;
            if (m.eh) |*eh| eh.io = io;
            if (phases) try m.usePhaseTimer();
            try m.useClock(clock_marks);
        }
        defer if (profile) {
            const fp = dsv41.lanes.follow_prof;
            const r: f64 = @floatFromInt(@max(fp.rounds, 1));
            w.print("{{\"rank\": {d}, \"follow_profile\": {{\"rounds\": {d}, \"enqueue_ms\": {d:.2}, \"forward_ms\": {d:.2}", .{ o.rank, fp.rounds, @as(f64, @floatFromInt(fp.enqueue)) / r / 1e6, @as(f64, @floatFromInt(fp.forward)) / r / 1e6 }) catch {};
            if (m.eh) |eh| if (eh.p_calls > 0) {
                const pc: f64 = @floatFromInt(eh.p_calls);
                w.print(", \"prefill_engram_ms\": {{\"calls\": {d}, \"rows\": {d:.2}, \"upload\": {d:.2}, \"mm\": {d:.2}, \"exchange\": {d:.2}, \"gate\": {d:.2}}}", .{ eh.p_calls, @as(f64, @floatFromInt(eh.p_rows)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_upload)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_mm)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_x)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_gate)) / pc / 1e6 }) catch {};
            };
            if (m.eh) |eh| w.print(", \"engram_read_ms\": {d:.3}, \"engram_hash_ms\": {d:.3}", .{ @as(f64, @floatFromInt(eh.t_read)) / r / 1e6, @as(f64, @floatFromInt(eh.t_hash)) / r / 1e6 }) catch {};
            w.print("}}}}\n", .{}) catch {};
            printClock(w, o.rank, m) catch {};
            if (m.ptimer) |tm| {
                w.print("{{\"rank\": {d}, \"prefill_phases_ms\": {{", .{o.rank}) catch {};
                for (dsv41.round.PhaseTimer.phases, 0..) |name, i| w.print("{s}\"{s}\": {d:.3}", .{ if (i == 0) "" else ", ", name, if (tm.rounds == 0) 0 else tm.ms[i] / @as(f64, @floatFromInt(tm.rounds)) }) catch {};
                w.print("}}, \"chunks\": {d}}}\n", .{tm.rounds}) catch {};
            }
            w.flush() catch {};
        };
        dsv41.lanes.follow(gpa, m) catch |err| {
            try w.print("{{\"rank\": {d}, \"follow\": \"{s}\"}}\n", .{ o.rank, @errorName(err) });
            try w.flush();
            // a faulted device frees nothing in order (teardown can wait on the peer): exit now, so rank 0 stops too
            if (err == error.GpuContextFailed or err == error.DeviceFault or m.contextFailed()) {
                std.debug.print("dsv41: rank {d} stops: its device failed ({s})\n", .{ o.rank, @errorName(err) });
                rank1Exit(1);
            }
            rank1_code = if (stoppedHere(io)) 0 else 1; // a PeerDown with the marker is the stop it asked for
            rank1_leaving = true;
            return 1;
        };
        try w.print("{{\"rank\": {d}, \"followed\": true}}\n", .{o.rank});
        try w.flush();
        rank1_code = 0;
        rank1_leaving = true;
        return 0;
    }

    // rank 0: the requests, the backend and the lane core
    const text = try std.Io.Dir.cwd().readFileAlloc(io, requests_file orelse return error.NoRequests, a, .limited(1 << 30));
    const Requests = struct { requests: []Request };
    const reqs = (try std.json.parseFromSliceLeaky(Requests, a, text, .{ .ignore_unknown_fields = true })).requests;
    var ln = dsv41.lanes.Lanes.init(gpa, m);
    defer ln.deinit();
    try ln.attachDisk();
    ln.fix_k = fix_k;
    if (profile) {
        ln.prof = .{};
        m.prof = true;
        if (m.eh) |*eh| eh.io = io;
        if (phases) try m.usePhaseTimer();
        try m.useClock(clock_marks);
    }
    var step_ns: u64 = 0;
    const rows: u32 = @intCast(m.eng.round_rows);
    var cfg = try lanes.Config.init(gpa, ln.facts(), rows, rows - 1);
    defer cfg.deinit(gpa);
    if (std.c.getenv("TF_DS_DRAFT_BYPASS_AT")) |v| try cfg.setDraftBypassAt(try std.fmt.parseInt(u32, std.mem.span(v), 10));
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(gpa, &cfg, ln.backend(), clock.clock());
    defer core.deinit();

    const eos = [_]u32{@intCast(m.cfg.eos)};
    const jobs = try a.alloc(Job, reqs.len);
    var admitted: usize = 0;
    var finished: usize = 0;
    var all_equal = true;
    var tokens_out: usize = 0;
    const started = std.Io.Timestamp.now(io, .awake);
    while (finished < reqs.len) {
        // admit while a lane is free (the host's admission: one prompt pass at a time, before the rounds)
        while (admitted < reqs.len and core.activeCount() < par) {
            const r = &reqs[admitted];
            const j = &jobs[admitted];
            j.* = .{ .req = r, .index = admitted, .proposer = try lanes.SuffixLookup.init(gpa, .{ .min_match = 4 }), .stream = undefined, .began = std.Io.Timestamp.now(io, .awake) };
            j.stream = try lanes.Stream.init(gpa, .{
                .id = r.name,
                .prompt = r.prompt,
                .images = try imageRows(a, io, r.images, m.cfg.hidden),
                .max_new = r.max_tokens,
                .eos = &eos,
                .sampling = if (r.temperature > 0) .{ .seed = r.seed orelse 0, .temperature = r.temperature, .top_k = r.top_k, .top_p = r.top_p } else null,
                .drafts = !serial,
                .proposer = j.proposer.proposer(),
            });
            admitted += 1;
            core.addStream(&j.stream) catch |err| {
                try w.print("{{\"rank\": 0, \"request\": {d}, \"name\": \"{s}\", \"error\": \"{s}\"}}\n", .{ j.index, r.name, @errorName(err) });
                try w.flush();
                return 1;
            };
            try w.print("{{\"rank\": 0, \"request\": {d}, \"name\": \"{s}\", \"prompt_tokens\": {d}, \"prefill_s\": {d:.2}}}\n", .{ j.index, r.name, r.prompt.len, seconds(j.began, io) });
            try w.flush();
        }
        const s0 = m.now();
        if (core.live.items.len > 0) core.step() catch |err| {
            try w.print("{{\"rank\": 0, \"step\": {d}, \"error\": \"{s}\"}}\n", .{ core.steps, @errorName(err) });
            try w.flush();
            return 1;
        };
        step_ns += m.now() - s0;
        // the finished streams' replies
        for (jobs[0..admitted]) |*j| {
            if (j.done or !j.stream.finished) continue;
            j.done = true;
            finished += 1;
            const reply = j.stream.emitted();
            tokens_out += reply.len;
            const sha = try tokenSha(a, reply);
            const equal = if (j.req.expect_sha) |e| std.mem.eql(u8, e, sha) else true;
            if (!equal) all_equal = false;
            try w.print("{{\"rank\": 0, \"request\": {d}, \"name\": \"{s}\", \"tokens\": {d}, \"reason\": \"{s}\", \"token_sha\": \"{s}\", \"expect_sha\": \"{s}\", \"equal\": {}, \"rounds\": {d}, \"drafted\": {d}, \"accepted\": {d}, \"min_rows\": {d}, \"seconds\": {d:.2}, \"reply\": [", .{ j.index, j.req.name, reply.len, j.stream.reason.name(), sha, j.req.expect_sha orelse "", equal, j.stream.rounds, j.stream.drafted, j.stream.accepted, j.stream.min_rows, seconds(j.began, io) });
            for (reply, 0..) |t, k| try w.print("{s}{d}", .{ if (k == 0) "" else ", ", t });
            try w.print("]}}\n", .{});
            try w.flush();
            j.stream.deinit(gpa);
            j.proposer.deinit();
        }
    }
    const total_s = seconds(started, io);
    if (ln.prof) |p| {
        const ms = struct {
            fn f(ns: u64, n: u64) f64 {
                return if (n == 0) 0 else @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(n)) / 1e6;
            }
        }.f;
        try w.print("{{\"rank\": 0, \"profile\": {{\"rounds\": {d}, \"rows_a_round\": {d:.2}, \"step_ms\": {d:.2}, \"send_ms\": {d:.3}, \"enqueue_ms\": {d:.2}, \"forward_ms\": {d:.2}, \"absorb_ms\": {d:.2}, \"logits_ms\": {d:.2}, \"sample_ms\": {d:.2}, \"passes\": {d}, \"streams_a_pass\": {d:.2}, \"pass_ms\": {d:.2}, \"prefills\": {d}, \"prefill_ms\": {d:.1}}}}}\n", .{ p.rounds, ms(p.rows * 1000000, p.rounds), ms(step_ns, core.steps), ms(p.send, p.rounds), ms(p.enqueue, p.rounds), ms(p.forward, p.rounds), ms(p.absorb, p.rounds), ms(p.logits, p.rounds), ms(p.sample, p.rounds), p.passes, ms(p.pass_streams * 1000000, p.passes), ms(p.pass, p.passes), p.prefills, ms(p.prefill, p.prefills) });
        try w.flush();
        try printClock(w, 0, m);
        if (m.eh) |eh| if (eh.p_calls > 0) {
            const pc: f64 = @floatFromInt(eh.p_calls);
            try w.print("{{\"rank\": 0, \"prefill_engram_ms\": {{\"calls\": {d}, \"rows\": {d:.2}, \"upload\": {d:.2}, \"mm\": {d:.2}, \"exchange\": {d:.2}, \"gate\": {d:.2}}}}}\n", .{ eh.p_calls, @as(f64, @floatFromInt(eh.p_rows)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_upload)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_mm)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_x)) / pc / 1e6, @as(f64, @floatFromInt(eh.p_gate)) / pc / 1e6 });
        };
        if (m.ptimer) |tm| {
            try w.print("{{\"rank\": 0, \"prefill_phases_ms\": {{", .{});
            for (dsv41.round.PhaseTimer.phases, 0..) |name, i| try w.print("{s}\"{s}\": {d:.3}", .{ if (i == 0) "" else ", ", name, if (tm.rounds == 0) 0 else tm.ms[i] / @as(f64, @floatFromInt(tm.rounds)) });
            try w.print("}}, \"chunks\": {d}}}\n", .{tm.rounds});
        }
        if (m.timer) |tm| {
            try w.print("{{\"rank\": 0, \"phases_ms\": {{", .{});
            for (dsv41.round.PhaseTimer.phases, 0..) |name, i| try w.print("{s}\"{s}\": {d:.3}", .{ if (i == 0) "" else ", ", name, if (tm.rounds == 0) 0 else tm.ms[i] / @as(f64, @floatFromInt(tm.rounds)) });
            try w.print("}}}}\n", .{});
            try w.flush();
        }
        if (m.eh) |eh| {
            try w.print("{{\"rank\": 0, \"engram\": {{\"calls_a_round\": {d:.2}, \"hash_ms\": {d:.3}, \"read_ms\": {d:.3}, \"decode_ms\": {d:.3}, \"upload_ms\": {d:.3}}}}}\n", .{ ms(eh.calls * 1000000, p.rounds), ms(eh.t_hash, p.rounds), ms(eh.t_read, p.rounds), ms(eh.t_decode, p.rounds), ms(eh.t_upload, p.rounds) });
            try w.flush();
        }
    }
    try w.print("{{\"rank\": 0, \"requests\": {d}, \"tokens\": {d}, \"steps\": {d}, \"shared_rounds\": {d}, \"drafted\": {d}, \"accepted\": {d}, \"seconds\": {d:.2}, \"all_equal\": {}}}\n", .{ reqs.len, tokens_out, core.steps, core.shared_rounds, core.drafted, core.accepted, total_s, all_equal });
    try w.flush();
    return if (all_equal) 0 else 1;
}

fn seconds(t: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(t.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

/// A request's image spans with their rows read (the files kept for the run).
fn imageRows(a: std.mem.Allocator, io: std.Io, imgs: []const ImageRows, hidden: usize) ![]const lanes.stream.Image {
    const out = try a.alloc(lanes.stream.Image, imgs.len);
    for (imgs, out) |img, *o| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, img.rows_file, a, .limited(1 << 32));
        const row = hidden * 2;
        if ((@as(usize, img.row) + img.tokens) * row > bytes.len) return error.ShortImageRows;
        o.* = .{ .at = img.at, .tokens = img.tokens, .bytes = bytes[img.row * row ..][0 .. img.tokens * row], .rows = true };
    }
    return out;
}

/// The served server's token_sha: sha256 of the reply's ids joined by commas, its first 12 hex digits.
fn tokenSha(a: std.mem.Allocator, ids: []const u32) ![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    var buf: [16]u8 = undefined;
    for (ids, 0..) |t, k| {
        if (k > 0) try text.append(a, ',');
        try text.appendSlice(a, try std.fmt.bufPrint(&buf, "{d}", .{t}));
    }
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text.items, &h, .{});
    const hex = try std.fmt.allocPrint(a, "{x}", .{&h});
    return hex[0..12];
}

/// A profile's round GPU clock gaps (us a round): start to the first stretch, then each stretch and the wait after it.
fn printClock(w: *std.Io.Writer, rank: u32, m: *const dsv41.model.Model) !void {
    if (m.clk_rounds == 0) return;
    const r: f64 = @floatFromInt(m.clk_rounds);
    try w.print("{{\"rank\": {d}, \"round_clock_us\": {{\"rounds\": {d}", .{ rank, m.clk_rounds });
    const names = dsv41.round.PhaseTimer.phases;
    for (0..256) |i| {
        if (m.clk_cnt[i] == 0) continue;
        const name = if (i < names.len) names[i] else switch (i) {
            dsv41.round.Round.clock_wait => "wait",
            dsv41.round.Round.clock_tail => "tail",
            else => "other",
        };
        if (i >= 64 and i < 128) {
            try w.print(", \"L{d}\": [{d:.1}, {d:.1}]", .{ i - 64, @as(f64, @floatFromInt(m.clk_ph[i])) / r / 1e3, @as(f64, @floatFromInt(m.clk_cnt[i])) / r });
            continue;
        }
        try w.print(", \"{s}\": [{d:.1}, {d:.1}]", .{ name, @as(f64, @floatFromInt(m.clk_ph[i])) / r / 1e3, @as(f64, @floatFromInt(m.clk_cnt[i])) / r });
    }
    try w.print("}}}}\n", .{});
    try w.print("{{\"rank\": {d}, \"round_launches\": {{", .{rank});
    var first = true;
    for (m.rd.launches, 0..) |n, i| {
        if (n == 0 or i >= names.len) continue;
        try w.print("{s}\"{s}\": {d:.1}", .{ if (first) "" else ", ", names[i], @as(f64, @floatFromInt(n)) / r });
        first = false;
    }
    try w.print("}}}}\n", .{});
    try w.flush();
}
