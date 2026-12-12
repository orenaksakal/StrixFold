//! A prompt chunk's forward on one TP rank, the served build's Model._forward_k (model.py) step by step on the served
//! build's kernels: the streams of the chunk's tokens (embed_init), then a layer at a time the attention mixes (hc_pre, or
//! hc_pre_pf with the previous layer's gathered MoE partials posted first), attention (attention_k), the gather of its
//! partials, the FFN mixes with that post fused in (hc_pre_pf), the MoE and its gather, whose post goes into the next
//! layer's mixes (switch "hc_pf2"); before an Engram layer's mixes, its Engram (engram_apply). Compressed layers
//! (ratio 1, 2): a kv source's compressor and index keys into the caches (kv_source_update), the indexer's top-k
//! (prompt_keys: scored keys and the selection; from the candidate source on: fp32 scores and topk_indices), and the
//! sparse attention over the window (a later chunk's first keys from the ring) and the selected latents. Decode-sized
//! rows (1..128) take the grouped EXL3 linears. With replay (bounded replay prefill) the decoder's first layer cuts the
//! chunk to its rows at or past replay (replayCut); DSpark taps (tap) and the head on the last row (head) end it.
//! Not yet: ring mode (verify windows), a pool that leaves blocks out, a chunk starting inside a compressor group;
//! those return error.NotPortedYet.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_experts = @import("exl3_experts.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const ops = @import("ops.zig");
const blas = @import("blas.zig");
const coll = @import("coll.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");
const engram_cache = @import("engram_cache.zig");
const exact = @import("exact.zig");
const tri_index = @import("tri_index.zig");
const exl3_linear = @import("exl3_linear.zig");
const dense = @import("dense.zig");
const prompt2d = @import("prompt2d.zig");
const rdma = @import("rdma.zig");

/// The four-node 2D split (prompt2d.zig) and the verbs RDMA ring (rdma.zig) exist in CUDA builds only
/// (gpu.features): on HIP their types are empty and two2d() is null at compile time, so none of their code is built.
pub const Two = if (gpu.features.world4) prompt2d.Two else opaque {};
pub const Ring = if (gpu.features.verbs_rdma) rdma.Ring else opaque {};

/// The engine's 2D node, null at compile time in a build without the split (its branches are then not compiled).
pub inline fn two2d(e: *const Engine) ?*const Two {
    if (!gpu.features.world4) return null;
    return e.two;
}

/// The indexer's [rows, n_comp] keys a row block holds at most (model.py: rb * n_comp <= 2^26 / 4 past 16 rows).
const key_elems: usize = 1 << 24;
/// A row block's rows at most where the layers before the candidate source prune (prunes: n_comp > 32,768, so rb =
/// 2^26 / (4 n_comp) < 512).
const pruned_rows: usize = 512;

/// model.py's RING_EXTRA: window ring slots beyond the window (a verify window never clobbers a key it reads).
pub const ring_extra = 16;
/// model.py's RAW: per-position compressor inputs kept (a ratio-2 group's earlier row for the next chunk).
pub const raw_rows = 64;

/// Device memory carved in 256-byte aligned pieces from blocks allocated as it grows, all freed together: the first
/// block init's size, then blocks of `block` bytes; a piece of `own` bytes or more takes a block of its own (the
/// pool's caches), so a pool of any size costs what its pieces take plus at most one block. `used`: the pieces'
/// bytes; `reserved`: the blocks'.
pub const Arena = struct {
    d: *const gpu.Driver,
    blocks: [max_blocks]gpu.DeviceBuffer = undefined,
    n: usize = 0,
    cur: ?usize = null, // the block small pieces come from
    at: usize = 0, // its next free byte
    used: usize = 0,
    reserved: usize = 0,

    const max_blocks = 1024;
    const block: usize = 256 << 20;
    const own: usize = 64 << 20;

    pub fn init(d: *const gpu.Driver, bytes: usize) !Arena {
        var a: Arena = .{ .d = d };
        if (bytes > 0) {
            a.cur = try a.grow(bytes);
            a.at = 0;
        }
        return a;
    }

    fn grow(a: *Arena, bytes: usize) !usize {
        if (a.n == max_blocks) return error.ArenaFull;
        a.blocks[a.n] = try gpu.DeviceBuffer.alloc(a.d, bytes);
        a.reserved += bytes;
        a.n += 1;
        return a.n - 1;
    }

    pub fn deinit(a: *Arena) void {
        for (a.blocks[0..a.n]) |*b| b.free();
        a.n = 0;
    }

    pub fn take(a: *Arena, bytes: usize) !u64 {
        if (bytes >= own) {
            const i = try a.grow(std.mem.alignForward(usize, bytes, 256));
            a.used += bytes;
            return a.blocks[i].ptr;
        }
        var at = std.mem.alignForward(usize, a.at, 256);
        if (a.cur == null or at + bytes > a.blocks[a.cur.?].len) {
            a.cur = try a.grow(block);
            at = 0;
        }
        a.at = at + bytes;
        a.used += bytes;
        return a.blocks[a.cur.?].ptr + at;
    }
};

/// A RoPE kind's tables on the device: cos, sin fp32 [rows, rope_dim / 2] (ops.RopeTables' rows).
pub const Rope = struct { cos: u64, sin: u64 };

/// What a chunk's steps run on: one rank's weights, kernels, stream and gather.
pub const Engine = struct {
    d: *const gpu.Driver,
    s: gpu.Stream,
    t: tri.Tri,
    blas: *const blas.Blas,
    comm: *const coll.Coll, // the TP collectives: NCCL on CUDA, the host-staged transport on HIP (coll.zig)
    pf: *const exl3_prefill.Kernels,
    lin: *const exl3_linear.Kernels,
    ex: *const exl3_experts.Kernels,
    ops: *const ops.Ops,
    exact: *const exact.Exact,
    c: *const Config,
    w: *const weights.Weights,
    world: usize,
    plain: Rope,
    compressed: Rope,
    round_rows: usize = 16, // a concurrent round's rows at most (TF_DS_ROUND_ROWS; round.max_rows at most)
    two: ?*const Two = null, // a node of the four-node 2D split (prompt2d.zig, CUDA only); `world` stays TP2's
    ring: ?*Ring = null, // TP2 on CUDA: the decode-size all-gathers over the RDMA ring (the served lane's), else NCCL
    staging: ?*gpu.Staging = null, // host bytes to the device (upload); required on HIP, where pageable copies are not staged
    dk: ?*const dense.Kernels = null, // dense.hip's GEMV and swiglu (weights with a dense projection need them)
    coll_bf16: bool = false, // opt-in TF_DS_COLL_DTYPE=bf16: transfer hidden attn/MoE gathers in bf16 (head stays fp32)
    // engramHalves' rows exchange (engramPeerLoad), by Engram layer: the peer rank's projection of this rank's column
    // half (colHalf of its linear: its strips' words and svh, and its suh); null: the fp32 projections exchange
    engram_peer: [2]?weights.Linear = .{ null, null },

    /// A decode-size all-gather of `count` fp32 a rank into `dst`, rank after rank, at `site`: the RDMA ring when the
    /// engine has one and the slice fits a slot (whole float4s), else the Coll. The same bytes either way.
    pub fn gatherF32(e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !void {
        if (gpu.features.verbs_rdma) if (e.ring) |r| if (count % 4 == 0 and count * 4 <= r.s.max_bytes) return r.gather(e.s, src, @intCast(count / 4), dst);
        return e.comm.allGather(site, src, dst, count, .f32, e.s);
    }

    /// Where this rank's part of an all-gather of `bytes` a rank into `recv` is written: on HIP the rank's own block of
    /// `recv` (send = recv + rank * bytes, an in-place gather: tcp_host and tcp_proxy skip the copy of the own block),
    /// else `buf` (CUDA's NCCL and RDMA ring, and the four-node split, keep their send buffers).
    pub fn sendOf(e: *const Engine, buf: u64, recv: u64, bytes: usize) u64 {
        if (gpu.backend != .hip or two2d(e) != null) return buf;
        return recv + @as(u64, e.comm.rank) * bytes;
    }

    pub fn heads(e: *const Engine) usize {
        if (two2d(e)) |t| return t.heads;
        return e.c.heads / e.world;
    }

    pub fn slots(e: *const Engine) usize {
        return e.c.top_k + 1;
    }

    /// A sequence's window ring for one layer: bf16 [window + RING_EXTRA, head_dim].
    pub fn ringBytes(e: *const Engine) usize {
        return (e.c.window + ring_extra) * e.c.head_dim * 2;
    }
};

/// A prompt chunk's buffers for up to `cap` rows (model.py _forward_k's and its steps' torch.empty's).
/// An image span of the prompt: positions [at, at + len), its rows from row `row` of the image rows buffer.
pub const Span = struct {
    at: usize,
    len: usize,
    row: usize,

    /// The image rows buffer's row for the span's position `pos`.
    pub fn rowOf(sp: Span, pos: usize) usize {
        return sp.row + (pos - sp.at);
    }
};

/// The rows [r0, r1) of the chunk (relative to its start) a span covers, if any.
pub fn overlap(sp: Span, start: usize, n: usize) ?[2]usize {
    const lo = @max(sp.at, start);
    const hi = @min(sp.at + sp.len, start + n);
    return if (lo < hi) .{ lo - start, hi - start } else null;
}

/// The per-row mapping a batched prompt pass needs: the row's sequence, its first position, the row's position and the
/// cache set it resumes. The one-sequence path fills every row with seq 0, start ch.start, cache 0.
pub const Row = struct { seq: i32, start: i64, pos: i64, cache: i32, slot: i32, base: i64 };

pub const RowMap = struct {
    seq: []i32,
    start: []i64,
    pos: []i64,
    cache: []i32,
    slot: []i32,
    base: []i64,
    n: usize = 0,
    cap: usize = 0,

    pub fn init(gpa: std.mem.Allocator, cap: usize) !RowMap {
        const seq = try gpa.alloc(i32, cap);
        errdefer gpa.free(seq);
        const start = try gpa.alloc(i64, cap);
        errdefer gpa.free(start);
        const pos = try gpa.alloc(i64, cap);
        errdefer gpa.free(pos);
        const cache = try gpa.alloc(i32, cap);
        errdefer gpa.free(cache);
        const slot = try gpa.alloc(i32, cap);
        errdefer gpa.free(slot);
        const base = try gpa.alloc(i64, cap);
        return .{ .seq = seq, .start = start, .pos = pos, .cache = cache, .slot = slot, .base = base, .cap = cap };
    }

    pub fn deinit(self: *RowMap, gpa: std.mem.Allocator) void {
        gpa.free(self.seq);
        gpa.free(self.start);
        gpa.free(self.pos);
        gpa.free(self.cache);
        gpa.free(self.slot);
        gpa.free(self.base);
        self.* = .{ .seq = &.{}, .start = &.{}, .pos = &.{}, .cache = &.{}, .slot = &.{}, .base = &.{} };
    }

    pub fn reset(self: *RowMap) void {
        self.n = 0;
    }

    /// One sequence in pool slot 0 from extent 0: every row starts at `start`, its position is `start + i`, cache 0.
    pub fn single(self: *RowMap, start: usize, rows: usize) !void {
        try self.singleAt(start, 0, 0, rows);
    }

    /// One sequence in pool `slot` from extent `base` (its cache view is set 0).
    pub fn singleAt(self: *RowMap, start: usize, slot: i32, base: i64, rows: usize) !void {
        self.reset();
        try self.append(0, start, 0, slot, base, rows);
    }

    /// `rows` rows of `seq` from position `start`, their cache view `cache`, their stream's pool slot and extent base.
    pub fn append(self: *RowMap, seq: i32, start: usize, cache: i32, slot: i32, base: i64, rows: usize) !void {
        if (self.n + rows > self.cap) return error.RowMapTooLong;
        for (0..rows) |i| {
            self.seq[self.n + i] = seq;
            self.start[self.n + i] = @intCast(start);
            self.pos[self.n + i] = @intCast(start + i);
            self.cache[self.n + i] = cache;
            self.slot[self.n + i] = slot;
            self.base[self.n + i] = base;
        }
        self.n += rows;
    }

    pub fn at(self: *const RowMap, i: usize) Row {
        std.debug.assert(i < self.n);
        return .{ .seq = self.seq[i], .start = self.start[i], .pos = self.pos[i], .cache = self.cache[i], .slot = self.slot[i], .base = self.base[i] };
    }

    /// Drop the first `first` rows (a replay cut's trimmed chunk), the rest keeping their positions.
    pub fn trim(self: *RowMap, first: usize) void {
        if (first >= self.n) {
            self.n = 0;
            return;
        }
        const m = self.n - first;
        std.mem.copyForwards(i32, self.seq[0..m], self.seq[first..][0..m]);
        std.mem.copyForwards(i64, self.start[0..m], self.start[first..][0..m]);
        std.mem.copyForwards(i64, self.pos[0..m], self.pos[first..][0..m]);
        std.mem.copyForwards(i32, self.cache[0..m], self.cache[first..][0..m]);
        std.mem.copyForwards(i32, self.slot[0..m], self.slot[first..][0..m]);
        std.mem.copyForwards(i64, self.base[0..m], self.base[first..][0..m]);
        self.n = m;
    }

    /// The sequence segment starting at row `row`: its rows run while `seq` and `base` stay the same (one sequence's
    /// rows in a batched chunk).
    pub const Seg = struct { row: usize, n: usize, seq: i32, slot: i32, base: i64, pos: i64 };
    pub fn segAt(self: *const RowMap, row: usize) Seg {
        std.debug.assert(row < self.n);
        var n: usize = 1;
        while (row + n < self.n and self.seq[row + n] == self.seq[row] and self.base[row + n] == self.base[row]) n += 1;
        return .{ .row = row, .n = n, .seq = self.seq[row], .slot = self.slot[row], .base = self.base[row], .pos = self.pos[row] };
    }
};

/// The attention's per-row bases (round.setGlue's vectors) for rows [at, at + wb.len): wbase = slot * ring rows,
/// cbase = the stream's extent base (ratio 1) or base / 2 (ratio 2), rslot = wbase + pos % ring rows.
pub fn rowBases(rows: *const RowMap, at: usize, ring_rows: usize, wbase: []i64, cb1: []i64, cb2: []i64, rslot: []i64) void {
    const rs: i64 = @intCast(ring_rows);
    std.debug.assert(at + wbase.len <= rows.n and cb1.len >= wbase.len and cb2.len >= wbase.len and rslot.len >= wbase.len);
    for (wbase, 0..) |*w, i| {
        const r = at + i;
        const slot: i64 = rows.slot[r];
        const pos: i64 = rows.pos[r];
        w.* = slot * rs;
        cb1[i] = rows.base[r];
        cb2[i] = @divFloor(rows.base[r], 2);
        rslot[i] = slot * rs + @mod(pos, rs);
    }
}

test "RowMap: one sequence and two appended sequences" {
    var rows = try RowMap.init(std.testing.allocator, 8);
    defer rows.deinit(std.testing.allocator);
    try rows.single(4, 3);
    try std.testing.expectEqual(@as(usize, 3), rows.n);
    try std.testing.expectEqual(Row{ .seq = 0, .start = 4, .pos = 4, .cache = 0, .slot = 0, .base = 0 }, rows.at(0));
    try std.testing.expectEqual(@as(i64, 6), rows.at(2).pos);
    try rows.append(1, 10, 2, 1, 4096, 2);
    try rows.append(2, 20, 3, 2, 8192, 2);
    try std.testing.expectEqual(@as(usize, 7), rows.n);
    try std.testing.expectEqual(Row{ .seq = 1, .start = 10, .pos = 10, .cache = 2, .slot = 1, .base = 4096 }, rows.at(3));
    try std.testing.expectEqual(Row{ .seq = 2, .start = 20, .pos = 21, .cache = 3, .slot = 2, .base = 8192 }, rows.at(6));
    try std.testing.expectError(error.RowMapTooLong, rows.append(3, 30, 0, 0, 0, 2));
}

/// The compact window sources of a batched chunk's segments: every row of a segment reads a wsrc region starting at
/// `base[row]`, holding positions [lo, start + n). The segments share the chunk start (lockstep chunks). Returns the
/// wsrc rows used (wsrc holds four streams).
pub fn wsrcBases(rows: *const RowMap, start: usize, lo: usize, base: []i64) !usize {
    if (base.len < rows.n or lo > start) return error.BadRows;
    var off: usize = 0;
    var i: usize = 0;
    while (i < rows.n) {
        const s = rows.segAt(i);
        if (s.pos != @as(i64, @intCast(start))) return error.SegmentsNotLockstep;
        for (0..s.n) |j| base[i + j] = @intCast(off);
        off += (start - lo) + s.n;
        i += s.n;
    }
    return off;
}

test "wsrcBases: two lockstep segments pack their windows in order" {
    var rows = try RowMap.init(std.testing.allocator, 4);
    defer rows.deinit(std.testing.allocator);
    try rows.singleAt(10, 0, 0, 2);
    try rows.append(1, 10, 1, 1, 4096, 2);
    var b: [4]i64 = undefined;
    const total = try wsrcBases(&rows, 10, 5, &b);
    try std.testing.expectEqual(@as(usize, 14), total);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 7, 7 }, &b);
}

test "rowBases: two sequences' slots, extents and ring positions" {
    var rows = try RowMap.init(std.testing.allocator, 4);
    defer rows.deinit(std.testing.allocator);
    try rows.singleAt(4, 0, 0, 2);
    try rows.append(1, 10, 1, 2, 4096, 2);
    var wb: [4]i64 = undefined;
    var c1: [4]i64 = undefined;
    var c2: [4]i64 = undefined;
    var rs: [4]i64 = undefined;
    rowBases(&rows, 0, 128, &wb, &c1, &c2, &rs);
    try std.testing.expectEqual(@as(i64, 0), wb[0]);
    try std.testing.expectEqual(@as(i64, 0), c1[0]);
    try std.testing.expectEqual(@as(i64, 4), rs[0]);
    try std.testing.expectEqual(@as(i64, 256), wb[2]);
    try std.testing.expectEqual(@as(i64, 4096), c1[2]);
    try std.testing.expectEqual(@as(i64, 2048), c2[2]);
    try std.testing.expectEqual(@as(i64, 256 + 10), rs[2]);
    try std.testing.expectEqual(@as(i64, 256 + 11), rs[3]);
    const s0 = rows.segAt(0);
    try std.testing.expectEqual(RowMap.Seg{ .row = 0, .n = 2, .seq = 0, .slot = 0, .base = 0, .pos = 4 }, s0);
    const s1 = rows.segAt(2);
    try std.testing.expectEqual(RowMap.Seg{ .row = 2, .n = 2, .seq = 1, .slot = 2, .base = 4096, .pos = 10 }, s1);
}

/// TF_DS_PROMPT_BATCH=1: a prompt pass may carry rows from more than one sequence (default off: one sequence).
pub var prompt_batch = false;

/// A test-only switch (the merge gate): skip the Engram layers in both the reference and merged fills, to tell an
/// Engram window bug from a row-count-dependent shared kernel.
pub var skip_engram = false;
/// A test-only switch (the merge gate): zero the HC part scratch before every mix/finish, so stale slots cannot
/// affect the result.
pub var zero_part = false;
/// The merge bench's synchronization level: 1 after a layer, 2 after attention, 3 after MoE, 4 after Engram,
/// 5 after the FFN mixes (0: none, the realistic run).
pub var bench_sync: u8 = 0;
/// A test-only switch: force the compact-window attention even for a chunk of <= RING_EXTRA rows (the ring path's
/// comparison at a prompt boundary).
pub var force_compact = false;

/// Read TF_DS_PROMPT_BATCH (0/1) into prompt_batch (the served env -i passes SERVE_ENV's value).
pub fn envBatch() bool {
    if (std.c.getenv("TF_DS_PROMPT_BATCH")) |v| prompt_batch = !std.mem.eql(u8, std.mem.span(v), "0");
    return prompt_batch;
}

pub const Chunk = struct {
    cap: usize,
    spans: []const Span = &.{}, // the prompt's image spans (absolute positions)
    img_rows: u64 = 0, // bf16 [span tokens, D]: their rows
    pick_vl: u64 = 0, // int32 [cap, slots]: the routing of span rows with the image bias, before it joins pick
    wts_vl: u64 = 0, // fp32 [cap, slots]
    n: usize = 0,
    start: usize = 0,
    rows: RowMap,
    owns_rows: bool = true,
    ids: u64, // int64 [cap]
    pos: u64, // int64 [n]: start .. start + n (pos0; a replay cut uploads pos[first:] there)
    pos0: u64, // int64 [cap]: the chunk's positions (begin() writes them, a replay cut its rows')
    h: u64, // bf16 [cap, hc, D]: the streams
    h_alt: u64, // their second buffer (hc_pre_pf writes the posted streams there)
    x: u64, // bf16 [cap, D]: a block's input rows
    part: u64, // fp32 [cap * HC_BLOCKS * 32]
    pre: u64, // fp32 [cap, hc]: the layer's input pre (the previous layer's FFN pre_out)
    pre_a: u64, // fp32 [cap, hc]
    pre_f: u64, // fp32 [cap, hc]
    post: u64, // fp32 [cap, hc]
    comb: u64, // fp32 [cap, hc, hc]
    // attention
    qa: u64, // bf16 [cap, q_lora]
    y: u64, // bf16 [cap, head_dim]
    qr: u64, // bf16 [cap, q_lora]
    q: u64, // bf16 [cap, heads, head_dim]
    wsrc: u64, // bf16 [window - 1 + cap, head_dim]
    wlo: u64, // int64 [1]
    wbase: u64 = 0, // int64 [cap]: a batched row's ring base, slot * ring rows (TF_DS_PROMPT_BATCH)
    wsbase: u64 = 0, // int64 [cap]: its compact window source's first row in wsrc (the gather path)
    cb1: u64 = 0, // int64 [cap]: its compressed base, ratio 1 (the extent base)
    cb2: u64 = 0, // int64 [cap]: its compressed base, ratio 2 (base / 2)
    o: u64, // bf16 [cap, heads, head_dim]
    u: u64, // bf16 [cap, groups * o_lora]
    pa: u64, // fp32 [cap, D]: the attention partial
    ga: u64, // fp32 [world, cap, D]: its gather
    neg: u64, // int64 [cap], -1: no ring slot (model.py _neg)
    ring_idx: u64, // int64 [ring]
    rslot: u64 = 0, // int64 [RING_EXTRA]: ring mode's slots, pos % R
    rslotv: u64 = 0, // int64 [cap]: a batched row's ring slot, slot * ring rows + pos % ring rows
    pm_: u64 = 0, // fp32 [16, heads, 8]: the split attention's partials (ring mode's rows)
    pl_: u64 = 0,
    po_: u64 = 0, // fp32 [16, heads, 8, head_dim]
    invalid: u64, // uint32 [1]
    // compressed layers
    kvc: u64 = 0, // fp32 [cap, head_dim]: the compressor's kv projection
    scc: u64 = 0, // fp32 [cap, head_dim]: its gate scores
    lat: u64 = 0, // bf16 [cap, head_dim]: the compressed latents
    lat2: u64 = 0, // bf16 [cap, head_dim]: their RoPE'd copy (the cache's)
    ik: u64 = 0, // bf16 [cap, index_head_dim]: the index keys
    groups: u64 = 0, // int64 [cap]: the new latents' groups
    gpos: u64 = 0, // int64 [cap]: their positions (group * ratio)
    raw_idx: u64 = 0, // int64 [RAW]
    iq: u64 = 0, // bf16 [cap, index_heads * index_head_dim]
    iq4: u64 = 0, // bf16 [cap, index_heads * index_head_dim]: fp4_qd's bytes
    wl: u64 = 0, // fp32 [cap, index_heads]
    iw: u64 = 0, // bf16 [cap, index_heads]: the heads' weights
    vis: u64 = 0, // int64 [cap]: compressed entries a row sees
    vis_blk: u64 = 0, // int64 [cap]: an indexer row block's vis when its view of vis is not 16-byte aligned
    keys: u64 = 0, // int64 [rows of a block, n_comp]: at most key_elems
    score: u64 = 0, // fp32 [rows of a block, n_comp]: the candidate pool's layers' index scores
    tmax: u64 = 0, // int64 [rows of a block, cdiv(n_comp, 64)]
    cidx: u64 = 0, // int64 [cap, index_topk]: the selected latents
    max_comp: usize = 0,
    // the candidate pool past candidate_blocks blocks (model.py _candidates, apply_candidates): the chunk's block mask
    // (u8 [cap, pool_ms]), a row block's block maxima (fp32) and their top blocks (int64 [rows, candidate_blocks]), a
    // row's every_vis (no mask); the layers before the candidate source's pruned selection (tpos, cand: up to
    // pruned_rows rows)
    pool: u64 = 0,
    pool_ms: usize = 0,
    bmax: u64 = 0,
    pidx: u64 = 0,
    every: u64 = 0,
    pbufs: tri_index.PrunedBufs = .{ .tpos = 0, .cand = 0, .every = 0 },
    // MoE
    xf: u64, // fp32 [cap, D]
    gate_f: u64, // fp32 [experts, D]
    logits: u64, // fp32 [cap, experts]
    pick: u64, // int32 [cap, slots]
    wts: u64, // fp32 [cap, slots]
    // a block whose shared expert runs alone (weights.Layer.shared; zero when none does): the routed slots' picks and
    // weights (int32 / fp32 [cap, slots - 1]), its gate and up (fp32 [cap, I]) and their activation (bf16 [cap, I])
    pick_r: u64 = 0,
    wts_r: u64 = 0,
    sh_g: u64 = 0,
    sh_u: u64 = 0,
    sh_h: u64 = 0,
    sh_y: u64 = 0, // an edited shared down's rows before their edit (fp32 [cap, D]; zero when no block is edited)
    pm: u64, // fp32 [cap, D]: the MoE partial
    gm: u64, // fp32 [world, cap, D]: its gather (the pending post)
    hc_g: u64, // fp32 [world, RING_EXTRA, D]: a based segment's compact gathered post (TF_DS_PROMPT_BATCH)
    g_bf16: u64 = 0, // bf16 [world, cap, D]: opt-in TF_DS_COLL_DTYPE=bf16 wire staging for prompt_attn / prompt_moe
    xs: exl3_experts.Scratch,
    // Model._moe_scratch's decode scratch: windows under 64 rows (a prompt's small chunk, every decode round), one for
    // every layer of the same slots and experts, its epoch carried from call to call
    xsd: exl3_experts.DecodeScratch,
    gl: u64, // fp32 [16, D / 256, experts]: rowmm_gate's chunk sums (chunks of up to 16 rows)
    cidxp: u64 = 0, // int64 [cap, index_topk + 16]: the selection padded with -1 to whole 16-column tiles
    // Engram (zero when no layer has it)
    eb: u64 = 0, // bf16 [cap, cols * engram_head_dim]: the rows read
    ek: u64 = 0, // fp32 [cap, hc * D + D]: their projection, this rank's columns
    ekg: u64 = 0, // fp32 [world, cap, hc * D + D]: its gather
    kv: u64 = 0, // bf16 [cap, hc * D + D]: the ranks' sum
    ws: exl3_prefill.Workspace,
    blas_ws: u64, // cuBLAS workspace
    // the grouped EXL3 linears of decode-sized rows (1..128): rotated rows, split-K partials, each layer's counters
    gxh: u64 = 0, // fp16 [128, the largest group's sum of K]
    gz: u64 = 0, // fp32 [the largest group's split-K partials at 128 rows]
    counters: [640]Counter = undefined,
    n_counters: usize = 0,
    ktop: u64 = 0, // int64 [cap, index_topk]: torch's top-k values for _topk_finish
    // the DSpark taps and the head
    taps: u64 = 0, // bf16 [taps, cap, D]: each tap layer's mean of the streams (Model.forward's taps)
    head_x: u64 = 0, // bf16 [1, D]: collapse_norm of the last row
    head_l: u64 = 0, // fp32 [1, this rank's vocabulary columns]: its logits
    head_g: u64 = 0, // fp32 [world, 1, columns]: their gather (the prompt's logits, rank after rank)
    head_b: u64 = 0, // fp32 [world, 1, columns]: a merged pass's first sequence's logits
    pending: bool = false, // gm holds a MoE gather whose post is not in h yet
    // the last moe()'s router input (what tri_norm.route read): fp32 chunk sums [n, route_kc, E] (rowmm_gate, a
    // decode-sized chunk), else fp32 logits [n, E] (route_kc 0: hipBLAS / cuBLAS, or rowmm2's fallback)
    route_in: u64 = 0,
    route_kc: usize = 0,

    /// Every buffer for `cap` rows from `a`, the compressed layers' for chunks ending by position `tokens`; the scratch
    /// the served build zeros (or fills with -1) is set the same.
    /// Where the layer writes its attention partial [n, D] and the MoE's (fp32), an Engram layer its projection [n, cols]
    /// and the head its columns: pa, pm, ek, head_l, or on HIP their gathers' own blocks (Engine.sendOf). The gathers
    /// send from the same place.
    pub fn attnOut(ch: *const Chunk, e: *const Engine) u64 {
        return e.sendOf(ch.pa, ch.ga, ch.n * e.c.hidden * 4);
    }
    pub fn moeOut(ch: *const Chunk, e: *const Engine) u64 {
        return e.sendOf(ch.pm, ch.gm, ch.n * e.c.hidden * 4);
    }
    pub fn engramOut(ch: *const Chunk, e: *const Engine, cols: usize) u64 {
        return e.sendOf(ch.ek, ch.ekg, ch.n * cols * 4);
    }
    pub fn headOut(ch: *const Chunk, e: *const Engine) u64 {
        return e.sendOf(ch.head_l, ch.head_g, e.w.head.n * 4);
    }

    pub fn init(e: *const Engine, a: *Arena, gpa: std.mem.Allocator, cap: usize, tokens: usize) !Chunk {
        return initSharing(e, a, gpa, cap, tokens, null);
    }

    /// init; with `scratch` (the other half of a split chunk, the same rows) every step-local compute buffer is shared
    /// (the halves run sequentially on one stream), keeping only cross-layer and in-flight gather buffers distinct.
    pub fn initSharing(e: *const Engine, a: *Arena, gpa: std.mem.Allocator, cap: usize, tokens: usize, scratch: ?*const Chunk) !Chunk {
        if (scratch) |o| if (o.cap != cap) return error.ScratchCapDiffers;
        const c = e.c;
        const d = c.hidden;
        const hc = c.hc;
        const l0 = e.w.layers[0];
        const hl = e.heads();
        const hd = c.head_dim;
        const groups = l0.groups;
        const o_lora = l0.wo_a[0].n;
        const ex = l0.experts;
        const sl = e.slots();
        // On HIP TP2, Engine.sendOf writes directly into the gather's own rank block, so pa/pm/head_l are unused.
        const in_place_hip = gpu.backend == .hip and two2d(e) == null;
        var ch: Chunk = undefined;
        ch.spans = &.{};
        ch.img_rows = 0;
        ch.cap = cap;
        ch.n = 0;
        ch.start = 0;
        ch.pending = false;
        ch.rows = try RowMap.init(gpa, cap);
        errdefer ch.rows.deinit(gpa);
        ch.owns_rows = true;
        // Cross-layer persistent state (distinct between split halves)
        ch.ids = try a.take(cap * 8);
        ch.pos0 = try a.take(cap * 8);
        ch.pos = ch.pos0;
        ch.h = try a.take(cap * hc * d * 2);
        ch.h_alt = try a.take(cap * hc * d * 2);
        ch.pre = try a.take(cap * hc * 4);
        ch.pre_a = try a.take(cap * hc * 4);
        ch.pre_f = try a.take(cap * hc * 4);
        ch.post = try a.take(cap * hc * 4);
        ch.comb = try a.take(cap * hc * hc * 4);
        ch.pa = if (in_place_hip) 0 else try a.take(cap * d * 4);
        ch.ga = try a.take(e.world * cap * d * 4);
        ch.pm = if (in_place_hip) 0 else try a.take(cap * d * 4);
        ch.gm = try a.take(e.world * cap * d * 4);
        ch.g_bf16 = if (e.coll_bf16 and two2d(e) == null) try a.take(e.world * cap * d * 2) else 0;
        // a based segment's compact post scratch: the bf16 collective staging (idle by the mixes) when it is large enough
        ch.hc_g = if (ch.g_bf16 != 0 and ch.cap >= 2 * ring_extra) ch.g_bf16 else 0;
        // Step-local compute scratch (never live across split halves on the single stream)
        ch.x = if (scratch) |o| o.x else try a.take(cap * d * 2);
        ch.part = if (scratch) |o| o.part else try a.take(cap * tri_basic.hc_blocks * 32 * 4);
        ch.qa = if (scratch) |o| o.qa else try a.take(cap * l0.wq_a.n * 2);
        ch.y = if (scratch) |o| o.y else try a.take(cap * hd * 2);
        ch.qr = if (scratch) |o| o.qr else try a.take(cap * l0.wq_a.n * 2);
        ch.q = if (scratch) |o| o.q else try a.take(cap * hl * hd * 2);
        // wsrc holds one compact window a stream (window - 1 + its rows); a batched chunk at most four streams
        ch.wsrc = if (scratch) |o| o.wsrc else try a.take((4 * (c.window - 1) + cap) * hd * 2);
        ch.wlo = if (scratch) |o| o.wlo else try a.take(8);
        ch.wbase = if (scratch) |o| o.wbase else try a.take(cap * 8);
        ch.wsbase = if (scratch) |o| o.wsbase else try a.take(cap * 8);
        ch.cb1 = if (scratch) |o| o.cb1 else try a.take(cap * 8);
        ch.cb2 = if (scratch) |o| o.cb2 else try a.take(cap * 8);
        ch.o = if (scratch) |o| o.o else try a.take(cap * hl * hd * 2);
        ch.u = if (scratch) |o| o.u else try a.take(cap * groups * o_lora * 2);
        ch.neg = if (scratch) |o| o.neg else try a.take(cap * 8);
        ch.ring_idx = if (scratch) |o| o.ring_idx else try a.take((c.window + ring_extra) * 8);
        ch.rslot = if (scratch) |o| o.rslot else try a.take(ring_extra * 8);
        ch.rslotv = if (scratch) |o| o.rslotv else try a.take(cap * 8);
        ch.pm_ = if (scratch) |o| o.pm_ else try a.take(ring_extra * hl * tri_attn.attn_splits * 4);
        ch.pl_ = if (scratch) |o| o.pl_ else try a.take(ring_extra * hl * tri_attn.attn_splits * 4);
        ch.po_ = if (scratch) |o| o.po_ else try a.take(ring_extra * hl * tri_attn.attn_splits * hd * 4);
        ch.invalid = if (scratch) |o| o.invalid else try a.take(4);
        ch.xf = if (scratch) |o| o.xf else try a.take(cap * d * 4);
        ch.gate_f = if (scratch) |o| o.gate_f else try a.take(c.experts * d * 4);
        ch.logits = if (scratch) |o| o.logits else try a.take(cap * c.experts * 4);
        ch.pick = if (scratch) |o| o.pick else try a.take(cap * sl * 4);
        ch.wts = if (scratch) |o| o.wts else try a.take(cap * sl * 4);
        if (scratch) |o| {
            ch.pick_r = o.pick_r;
            ch.wts_r = o.wts_r;
            ch.sh_g = o.sh_g;
            ch.sh_u = o.sh_u;
            ch.sh_h = o.sh_h;
            ch.sh_y = o.sh_y;
        } else {
            ch.pick_r = 0;
            ch.wts_r = 0;
            ch.sh_g = 0;
            ch.sh_u = 0;
            ch.sh_h = 0;
            ch.sh_y = 0;
            for (e.w.layers) |lay| {
                const sh = lay.shared orelse continue;
                ch.pick_r = try a.take(cap * (sl - 1) * 4);
                ch.wts_r = try a.take(cap * (sl - 1) * 4);
                ch.sh_g = try a.take(cap * sh.w1.n * 4);
                ch.sh_u = try a.take(cap * sh.w3.n * 4);
                ch.sh_h = try a.take(cap * sh.w1.n * 2);
                break;
            }
            for (e.w.layers) |lay| if (lay.shared) |sh| if (sh.edit != null) {
                ch.sh_y = try a.take(cap * d * 4);
                break;
            };
        }
        ch.pick_vl = if (scratch) |o| o.pick_vl else try a.take(cap * sl * 4);
        ch.wts_vl = if (scratch) |o| o.wts_vl else try a.take(cap * sl * 4);
        // compressed layers: the smallest ratio sets the most compressed entries a row can see
        var min_ratio: usize = 0;
        for (e.w.layers) |lay| {
            if (lay.ratio != 0 and (min_ratio == 0 or lay.ratio < min_ratio)) min_ratio = lay.ratio;
        }
        if (min_ratio != 0) {
            const ih = c.index_heads * c.index_head_dim;
            ch.max_comp = tokens / min_ratio;
            ch.kvc = if (scratch) |o| o.kvc else try a.take(cap * c.head_dim * 4);
            ch.scc = if (scratch) |o| o.scc else try a.take(cap * c.head_dim * 4);
            ch.lat = if (scratch) |o| o.lat else try a.take(cap * c.head_dim * 2);
            ch.lat2 = if (scratch) |o| o.lat2 else try a.take(cap * c.head_dim * 2);
            ch.ik = if (scratch) |o| o.ik else try a.take(cap * c.index_head_dim * 2);
            ch.groups = if (scratch) |o| o.groups else try a.take(cap * 8);
            ch.gpos = if (scratch) |o| o.gpos else try a.take(cap * 8);
            ch.raw_idx = if (scratch) |o| o.raw_idx else try a.take(raw_rows * 8);
            ch.iq = if (scratch) |o| o.iq else try a.take(cap * ih * 2);
            ch.iq4 = if (scratch) |o| o.iq4 else try a.take(cap * ih * 2);
            ch.wl = if (scratch) |o| o.wl else try a.take(cap * c.index_heads * 4);
            ch.iw = if (scratch) |o| o.iw else try a.take(cap * c.index_heads * 2);
            ch.vis = if (scratch) |o| o.vis else try a.take(cap * 8);
            ch.vis_blk = if (scratch) |o| o.vis_blk else try a.take(cap * 8);
            // the indexer's row blocks keep rows * n_comp under 2^24 (model.py rb), so their keys under key_elems
            const ke: usize = @min(cap * ch.max_comp, key_elems); // (typed: @min with a comptime bound narrows)
            // (one stream: a half's indexer reads its keys and scores before the next half's indexer writes them)
            ch.keys = if (scratch) |o| o.keys else try a.take(ke * 8);
            ch.score = if (scratch) |o| o.score else try a.take(ke * 4);
            ch.tmax = if (scratch) |o| o.tmax else try a.take((ke / tri_index.tile + cap) * 8);
            // cidx can be reused across layers with idx_wq_b == null, so each split half keeps its own cidx and pool.
            ch.cidx = try a.take(cap * c.index_topk * 8);
            ch.ktop = if (scratch) |o| o.ktop else try a.take(cap * c.index_topk * 8);
            ch.cidxp = if (scratch) |o| o.cidxp else try a.take(cap * (c.index_topk + 16) * 8);
            // the pool: only past candidate_blocks blocks, so a row block holds at most key_elems / 2048 rows there
            const cb = c.candidate_block;
            ch.pool_ms = (ch.max_comp + cb - 1) / cb;
            if (ch.pool_ms > c.candidate_blocks) {
                ch.pool = try a.take(cap * ch.pool_ms);
                ch.bmax = if (scratch) |o| o.bmax else try a.take(@max(16 * ch.pool_ms, key_elems / cb + cap) * 4);
                ch.pidx = if (scratch) |o| o.pidx else try a.take(cap * c.candidate_blocks * 8);
            }
            if (scratch) |o| {
                ch.every = o.every;
            } else {
                ch.every = try a.take(cap * 8);
                const ev = try std.heap.page_allocator.alloc(i64, cap);
                defer std.heap.page_allocator.free(ev);
                @memset(ev, tri_index.every_vis);
                try upload(e, ch.every, ev.ptr, cap * 8);
                try e.s.synchronize(); // (the host copy is freed next)
            }
            if (tri_index.prunes(ch.max_comp, c.index_topk)) {
                ch.pbufs = if (scratch) |o| .{ .tpos = o.pbufs.tpos, .cand = o.pbufs.cand, .every = ch.every } else .{ .tpos = try a.take(pruned_rows * c.index_topk * 8), .cand = try a.take(pruned_rows * c.index_topk * tri_index.tile * 8), .every = ch.every };
            }
        }
        for (e.w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            const en = if (two2d(e)) |t| t.engramWidth() else ew.n; // the summed projection's width (2D: both pairs')
            const ek_n = if (engramHalves(e)) ew.n / 2 else ew.n; // engramHalves only stores this rank's column half in ek
            ch.eb = if (scratch) |o| o.eb else try a.take(cap * ew.k * 2);
            ch.ek = try a.take(cap * ek_n * 4);
            ch.ekg = try a.take(e.world * cap * en * 4);
            // the HC compact prefers the Engram gather (idle during the mixes): never the collective staging buffer
            if (ch.ekg != 0) ch.hc_g = ch.ekg;
            ch.kv = if (scratch) |o| o.kv else try a.take(cap * en * 2);
            break;
        }
        if (ch.hc_g == 0) ch.hc_g = try a.take(e.world * ring_extra * d * 4);
        const sz = exl3_experts.Scratch.sizes(cap, sl, ex.dims, ex.width, ex.count);
        if (scratch) |o| {
            ch.xs = o.xs;
            ch.xsd = o.xsd;
            ch.hc_g = o.hc_g;
            ch.gl = o.gl;
            ch.ws = o.ws;
            ch.blas_ws = o.blas_ws;
            ch.counters = o.counters;
            ch.n_counters = o.n_counters;
            ch.head_x = o.head_x;
            ch.head_l = o.head_l;
            ch.head_g = o.head_g;
            ch.head_b = o.head_b;
            ch.taps = o.taps;
            ch.gxh = o.gxh;
            ch.gz = o.gz;
            return ch;
        }
        var xs: exl3_experts.Scratch = undefined;
        xs.rows = cap;
        xs.slots = sl;
        inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d", "order", "jobs", "meta" }, 0..) |f, j| {
            @field(xs, f) = try a.take(sz[j]);
        }
        ch.xs = xs;
        ch.xsd = try decodeScratch(e, a, ex, sl);
        ch.gl = try a.take(16 * (d / 256) * c.experts * 4);
        // prefill.Workspace: the largest prompt GEMM's rotated input and (only when unpack fallback is reachable) W_q and H
        var max_xk: usize = 0;
        var max_kn: usize = 0;
        var need_unpack = false;
        for (e.w.layers) |lay| {
            var ls: [16]?weights.Linear = @splat(null);
            ls[0] = lay.wq_a;
            ls[1] = lay.wkv;
            ls[2] = lay.wq_b;
            ls[3] = lay.wo_b;
            for (lay.wo_a[0..lay.groups], 0..) |wo, g| ls[4 + g] = wo;
            ls[8] = lay.comp_wkv;
            ls[9] = lay.comp_wgate;
            ls[10] = lay.idx_wq_b;
            ls[11] = lay.idx_wk;
            ls[12] = lay.engram_wkv;
            if (lay.shared) |sh| {
                ls[13] = sh.w1;
                ls[14] = sh.w3;
                ls[15] = sh.w2; // an edited block's EXL3 down (a dense one is skipped below)
            }
            for (ls) |ol| {
                const l = ol orelse continue;
                if (l.dense != 0) continue; // (hipBLAS reads it as it is)
                max_xk = @max(max_xk, l.k);
                if (e.pf.gemm[l.k2][0] == null or e.pf.gemm[l.k2][1] == null) {
                    need_unpack = true;
                    max_kn = @max(max_kn, @as(usize, l.k) * l.n);
                }
            }
        }
        ch.ws = .{
            .xh = try a.take(cap * max_xk * 2),
            .w = if (need_unpack) try a.take(max_kn * 2) else 0,
            .h = if (need_unpack) try a.take(128 * 128 * 2) else 0,
        };
        ch.blas_ws = try a.take(blas.Blas.workspace_bytes); // (Model opens BLAS on the first)
        // grouped linears: every layer's counters (int32 [8 N / 128], zeros, left zero by each launch), the largest
        // group's rotated rows and partials at 128 rows
        var max_gk: usize = 0;
        var max_gz: usize = 0;
        ch.n_counters = 0;
        for (e.w.layers) |lay| try layerLinears(e, &ch, a, lay, &max_gk, &max_gz);
        {
            // the head: one row through its own group
            const l = e.w.head;
            try addLinear(e, &ch, a, l, &max_gk, &max_gz);
            ch.head_x = try a.take(d * 2);
            ch.head_l = if (in_place_hip) 0 else try a.take(l.n * 4);
            const hn = if (two2d(e)) |t| t.hw[0] + t.hw[1] else l.n; // a rank's vocabulary half (2D: both pairs' parts)
            ch.head_g = try a.take(e.world * hn * 4);
            ch.head_b = try a.take(e.world * hn * 4);
        }
        if (e.w.dspark) |ds| {
            // the drafter (draft.zig): its stages' linears as a layer's, main_proj, and the stages' wkv as one group
            // (Drafter.stage_kv)
            var kv_k: usize = 0;
            var kv: [8]weights.Linear = undefined;
            if (ds.blocks.len > kv.len) return error.TooManyStages;
            for (ds.blocks, 0..) |lay, j| {
                try layerLinears(e, &ch, a, lay, &max_gk, &max_gz);
                kv[j] = lay.wkv;
                kv_k += lay.wkv.k;
            }
            max_gk = @max(max_gk, kv_k);
            max_gz = @max(max_gz, exl3_linear.zFloats(kv[0..ds.blocks.len], 128));
            try addLinear(e, &ch, a, ds.main_proj, &max_gk, &max_gz);
        }
        ch.taps = try a.take(@max(c.dspark_taps.slice().len, 1) * cap * d * 2);
        ch.gxh = try a.take(128 * max_gk * 2);
        ch.gz = try a.take(@max(max_gz, 1) * 4);
        // the scratch as experts.py makes it: zeros, the member lists -1
        for ([_]u64{ xs.xg, xs.xu, xs.xd, xs.z, xs.no_y, xs.ids, xs.count, xs.counts }, [_]usize{ sz[0], sz[1], sz[2], sz[3], sz[4], sz[5], sz[6], sz[7] }) |p, n| try fill(e, p, 0, n);
        try fill32(e, xs.members, 0xffffffff, sz[8] / 4);
        try fill(e, ch.neg, 0xff, cap * 8);
        if (ch.ws.h != 0) {
            var had: [128 * 128]u16 = undefined;
            exl3_prefill.hadamard(&had);
            try upload(e, ch.ws.h, &had, had.len * 2);
        }
        return ch;
    }

    pub fn deinit(ch: *Chunk, gpa: std.mem.Allocator) void {
        if (ch.owns_rows) ch.rows.deinit(gpa);
    }
};

/// A layer's linears in the chunk's grouped-linear sizes (its attention input group, its wo_a group, each alone at 128
/// rows) and each one's split-K counters (Chunk.init).
fn layerLinears(e: *const Engine, ch: *Chunk, a: *Arena, lay: weights.Layer, max_gk: *usize, max_gz: *usize) !void {
    const in_group = [_]weights.Linear{ lay.wq_a, lay.wkv };
    max_gk.* = @max(max_gk.*, lay.wq_a.k + lay.wkv.k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&in_group, 128));
    var wo_k: usize = 0;
    for (lay.wo_a[0..lay.groups]) |wo| wo_k += wo.k;
    max_gk.* = @max(max_gk.*, wo_k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(lay.wo_a[0..lay.groups], 128));
    var ls: [16]?weights.Linear = @splat(null);
    ls[0] = lay.wq_a;
    ls[1] = lay.wkv;
    ls[2] = lay.wq_b;
    ls[3] = lay.wo_b;
    for (lay.wo_a[0..lay.groups], 0..) |wo, g| ls[4 + g] = wo;
    ls[8] = lay.comp_wkv;
    ls[9] = lay.comp_wgate;
    ls[10] = lay.idx_wq_b;
    ls[11] = lay.idx_wk;
    ls[12] = lay.engram_wkv;
    if (lay.shared) |sh| {
        // the shared expert alone: gate and up as one group
        const g = [_]weights.Linear{ sh.w1, sh.w3 };
        max_gk.* = @max(max_gk.*, sh.w1.k + sh.w3.k);
        max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&g, 128));
        ls[13] = sh.w1;
        ls[14] = sh.w3;
        ls[15] = sh.w2; // an edited block's EXL3 down (addLinear skips a dense one)
    }
    for (ls) |ol| {
        const l = ol orelse continue;
        try addLinear(e, ch, a, l, max_gk, max_gz);
    }
}

/// One linear alone at 128 rows in the chunk's grouped-linear sizes, and its split-K counters (int32 [8 N / 128], zeros,
/// left zero by each launch).
fn addLinear(e: *const Engine, ch: *Chunk, a: *Arena, l: weights.Linear, max_gk: *usize, max_gz: *usize) !void {
    if (l.dense != 0) return; // dense.zig's: no rotated rows, no split-K counters
    max_gk.* = @max(max_gk.*, l.k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&[_]weights.Linear{l}, 128));
    if (ch.n_counters == ch.counters.len) return error.TooManyLinears;
    const bytes = 8 * (l.n / 128) * 4;
    const ptr = try a.take(bytes);
    try fill(e, ptr, 0, bytes);
    ch.counters[ch.n_counters] = .{ .words = l.words, .ptr = ptr };
    ch.n_counters += 1;
}

/// Model._moe_scratch's decode scratch: experts.py Scratch(rows=max(n, 64), prompt=False), zeros but its member lists'
/// -1 (made at the first window under 64 rows and never replaced).
pub fn decodeScratch(e: *const Engine, a: *Arena, ex: weights.Experts, slots: usize) !exl3_experts.DecodeScratch {
    const rows = exl3_experts.exact_rows;
    const sz = if (two2d(e) != null) try exl3_experts2d.decodeSizes(rows, slots, ex) else try exl3_experts.DecodeScratch.sizes(rows, slots, ex.dims, ex.width, ex.count); // 2D: this node's widths
    var sc: exl3_experts.DecodeScratch = undefined;
    sc.rows = rows;
    sc.slots = slots;
    inline for (.{ "xg", "xu", "xd", "z", "y", "cnt_gu", "cnt_d", "epoch", "ready", "ready_cnt", "ids", "count", "members" }, 0..) |f, j| {
        const ptr = try a.take(sz[j]);
        @field(sc, f) = ptr;
        if (j == 12) try fill32(e, ptr, 0xffffffff, sz[j] / 4) else try fill(e, ptr, 0, sz[j]);
    }
    sc.fused_ctl = if (gpu.backend == .hip and two2d(e) == null) blk: {
        const ptr = try a.take(16);
        try fill(e, ptr, 0, 16);
        break :blk ptr;
    } else 0;
    return sc;
}

/// Host bytes to the device in the stream's order (the stream is non-blocking: the legacy stream's synchronous copies
/// would not wait for its kernels). Pageable host memory is staged before the call returns: by CUDA itself, or on HIP
/// through the engine's pinned ring (gpu.Staging), so callers pass stack arrays.
pub fn upload(e: *const Engine, dst: u64, src: *const anyopaque, bytes: usize) !void {
    const b = @as([*]const u8, @ptrCast(src))[0..bytes];
    if (e.staging) |st| return st.upload(e.s, dst, b);
    if (gpu.backend != .cuda) return error.NoStaging;
    try gpu.uploadPinned(e.d, e.s, dst, b);
}

/// cuMemsetD8 in the stream's order.
pub fn fill(e: *const Engine, dst: u64, value: u8, bytes: usize) !void {
    try gpu.fill8Async(e.d, e.s.handle, dst, value, bytes);
}

/// cuMemsetD32 in the stream's order.
fn fill32(e: *const Engine, dst: u64, value: u32, words: usize) !void {
    try gpu.fill32Async(e.d, e.s.handle, dst, value, words);
}

/// A layer's split-K counters (Exl3Linear.counters) by its trellis words.
pub const Counter = struct { words: u64, ptr: u64 };

pub fn counterOf(ch: *const Chunk, l: weights.Linear) !u64 {
    for (ch.counters[0..ch.n_counters]) |c| if (c.words == l.words) return c.ptr;
    return error.NoCounters;
}

/// Exl3Group(ls) on m (1..128) rows (linear.py): one rot_many launch rotating every layer's input rows xs[i] (bf16,
/// row stride ldxs[i]) into the group's buffer, then a glinear launch for each (bits, warps) set, outputs into outs[i]
/// (row stride ldos[i], dtype types[i]); programmatic dependent launches, split-K partials dropped from L2 (the served
/// TF_EXL3_PDL and TF_EXL3_L2_DISCARD).
pub fn grouped(e: *const Engine, ch: *const Chunk, m: usize, ls: []const weights.Linear, xs: []const u64, ldxs: []const usize, outs: []const u64, ldos: []const usize, types: []const exl3_linear.DType) !void {
    return groupedZ(e, ch, ch.gz, m, ls, xs, ldxs, outs, ldos, types);
}

/// grouped with the split-K partials in `gz` (a second stream's own: round.zig's attention side stream).
pub fn groupedZ(e: *const Engine, ch: *const Chunk, gz: u64, m: usize, ls: []const weights.Linear, xs: []const u64, ldxs: []const usize, outs: []const u64, ldos: []const usize, types: []const exl3_linear.DType) !void {
    if (m == 0 or m > 128 or ls.len > 8) return error.NotADecodeWindow;
    var calls: [8]exl3_linear.Call = undefined;
    var off: usize = 0;
    for (ls, 0..) |l, i| {
        calls[i] = .{ .layer = l, .x = xs[i], .ldx = @intCast(ldxs[i]), .x_dtype = .bf16, .xh = ch.gxh + off * 2, .y = outs[i], .ldy = @intCast(ldos[i]), .y_dtype = types[i], .counters = try counterOf(ch, l) };
        off += m * l.k;
    }
    try exl3_linear.rotMany(e.lin, e.s, calls[0..ls.len], m, true);
    try exl3_linear.glinear(e.lin, e.s, calls[0..ls.len], m, gz, true, true);
}

/// Exl3Group.rotated on m rows already rotated into each call's xh (a kernel that folds the rotation in wrote them):
/// the glinear launches alone, each call's counters and folds as given.
pub fn groupedRotated(e: *const Engine, ch: *const Chunk, m: usize, calls: []exl3_linear.Call) !void {
    if (m == 0 or m > 128 or calls.len > exl3_linear.gmax) return error.NotADecodeWindow;
    for (calls) |*c| c.counters = try counterOf(ch, c.layer);
    try exl3_linear.glinear(e.lin, e.s, calls, m, ch.gz, true, true);
}

/// The pool's compressed-attention caches (model.py PoolCache: comp, index_k, comp_raw), by kv-source layer: the
/// compressed latents as packed FP4 (codes [rows, head_dim / 2], E8M0 scales [rows, head_dim / 16]), the index keys
/// (codes [rows, index_head_dim / 2], scales [rows, index_head_dim / 32], 127 when unwritten) over `cap` positions of
/// streams' extents (rows = cap / ratio + 2), and, at ratio 2, each slot's positional store of the compressor's raw kv
/// and scores (fp32 [RAW, head_dim] each, `slots` of them). One stream's caches (SeqCache) are a view.
pub const Caches = struct {
    comp_codes: [64]u64 = @splat(0),
    comp_scales: [64]u64 = @splat(0),
    idx_codes: [64]u64 = @splat(0),
    idx_scales: [64]u64 = @splat(0),
    raw_kv: [64]u64 = @splat(0),
    raw_score: [64]u64 = @splat(0),
    cap: usize = 0, // positions
    slots: usize = 1, // the positional stores' slots

    pub fn init(e: *const Engine, a: *Arena, cap: usize, slots: usize) !Caches {
        const c = e.c;
        var cs: Caches = .{ .cap = cap, .slots = slots };
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const rows = cap / r + 2;
            cs.comp_codes[i] = try a.take(rows * c.head_dim / 2);
            cs.comp_scales[i] = try a.take(rows * c.head_dim / 16);
            if (lay.idx_wk != null) {
                cs.idx_codes[i] = try a.take(rows * c.index_head_dim / 2);
                cs.idx_scales[i] = try a.take(rows * c.index_head_dim / 32);
            }
            if (r > 1) {
                cs.raw_kv[i] = try a.take(slots * raw_rows * c.head_dim * 4);
                cs.raw_score[i] = try a.take(slots * raw_rows * c.head_dim * 4);
            }
        }
        try cs.clear(e);
        return cs;
    }

    /// A new pool's caches, as PoolCache makes them: zeros, the index keys' E8M0 scales 127 (1.0).
    pub fn clear(cs: *const Caches, e: *const Engine) !void {
        const c = e.c;
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const rows = cs.cap / r + 2;
            try fill(e, cs.comp_codes[i], 0, rows * c.head_dim / 2);
            try fill(e, cs.comp_scales[i], 0, rows * c.head_dim / 16);
            if (lay.idx_wk != null) {
                try fill(e, cs.idx_codes[i], 0, rows * c.index_head_dim / 2);
                try fill(e, cs.idx_scales[i], 127, rows * c.index_head_dim / 32);
            }
            if (r > 1) {
                try fill(e, cs.raw_kv[i], 0, cs.slots * raw_rows * c.head_dim * 4);
                try fill(e, cs.raw_score[i], 0, cs.slots * raw_rows * c.head_dim * 4);
            }
        }
    }

    /// The stream in pool slot `slot` with its extent from position `base` (MultiDecoder: pool_view): its compressed
    /// rows from base / ratio, its slot's positional stores (one slot's view: its prompt chunks read positions from 0).
    pub fn view(cs: *const Caches, e: *const Engine, slot: usize, base: usize) !Caches {
        const c = e.c;
        if (slot >= cs.slots or base >= cs.cap) return error.BadView;
        var v = cs.*;
        v.slots = 1;
        v.cap = cs.cap - base;
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (base % r != 0) return error.BadView;
            const g = base / r;
            v.comp_codes[i] += g * c.head_dim / 2;
            v.comp_scales[i] += g * c.head_dim / 16;
            if (lay.idx_wk != null) {
                v.idx_codes[i] += g * c.index_head_dim / 2;
                v.idx_scales[i] += g * c.index_head_dim / 32;
            }
            if (r > 1) {
                v.raw_kv[i] += slot * raw_rows * c.head_dim * 4;
                v.raw_score[i] += slot * raw_rows * c.head_dim * 4;
            }
        }
        return v;
    }
};

/// The per-row cache sets a batched prompt pass selects with RowMap.cache: one Caches (a pool view) per sequence.
pub const CacheSet = struct {
    sets: []Caches,

    pub fn init(gpa: std.mem.Allocator, n: usize) !CacheSet {
        return .{ .sets = try gpa.alloc(Caches, n) };
    }

    pub fn deinit(self: *CacheSet, gpa: std.mem.Allocator) void {
        gpa.free(self.sets);
        self.* = .{ .sets = &.{} };
    }

    pub fn at(self: *const CacheSet, cache: i32) *const Caches {
        std.debug.assert(cache >= 0 and @as(usize, @intCast(cache)) < self.sets.len);
        return &self.sets[@intCast(cache)];
    }
};

test "CacheSet: RowMap.cache selects the row's cache set" {
    var cs = try CacheSet.init(std.testing.allocator, 2);
    defer cs.deinit(std.testing.allocator);
    cs.sets[0].cap = 1;
    cs.sets[1].cap = 2;
    try std.testing.expectEqual(@as(usize, 1), cs.at(0).cap);
    try std.testing.expectEqual(@as(usize, 2), cs.at(1).cap);
}

/// What one forward carries from layer to layer (model.py _forward_k's `shared`): the latest kv-source layer, and the
/// latest indexer's selection (in the chunk's cidx, kk a row).
pub const Shared = struct { kv_layer: ?usize = null, kk: ?usize = null, pool: bool = false };

/// The chunk's rows: token ids at positions start .., their streams h [n, hc, D] (every stream the token's embedding
/// row) and pre [n, hc] = (1, 0, 0, 0): embed_init, the bytes of forward()'s embedding rows expanded over the streams.
pub fn begin(e: *const Engine, ch: *Chunk, ids: []const i64, start: usize, host_pos: []i64) !void {
    return beginAt(e, ch, ids, start, host_pos, 0, 0);
}

/// begin() for a pass in pool `slot` from extent `base` (TF_DS_PROMPT_BATCH: the rows' cache bases).
pub fn beginAt(e: *const Engine, ch: *Chunk, ids: []const i64, start: usize, host_pos: []i64, slot: usize, base: usize) !void {
    const n = ids.len;
    if (n > ch.cap or host_pos.len < n) return error.ChunkTooLong;
    ch.n = n;
    ch.start = start;
    ch.pending = false;
    if (envBatch()) {
        try ch.rows.singleAt(ch.start, @intCast(slot), @intCast(base), n);
        try uploadRowBases(e, ch);
    }
    for (host_pos[0..n], 0..) |*p, i| p.* = @intCast(start + i);
    try upload(e, ch.ids, ids.ptr, n * 8);
    ch.pos = ch.pos0;
    try upload(e, ch.pos, host_pos.ptr, n * 8);
    try tri_basic.embedInit(e.t, e.w.embed, ch.ids, ch.h, ch.pre, n, e.c.hidden, e.c.hc);
    try embSnap(e, ch);
}

/// beginAt for two equal-length sequences in one chunk (TF_DS_PROMPT_BATCH): their rows [0,n) and [n,2n), each with
/// its stream's slot and extent base, positions 0..n-1 twice. The caller heads each sequence's last row.
pub fn beginMerged(e: *const Engine, ch: *Chunk, a: []const i64, b: []const i64, host_pos: []i64, slot_a: usize, base_a: usize, slot_b: usize, base_b: usize) !void {
    const n = a.len;
    if (n == 0 or b.len != n or host_pos.len < 2 * n or 2 * n > ch.cap) return error.ChunkTooLong;
    if (!envBatch()) return error.NeedsPromptBatch;
    ch.n = 2 * n;
    ch.start = 0;
    ch.pending = false;
    ch.rows.reset();
    try ch.rows.append(0, 0, 0, @intCast(slot_a), @intCast(base_a), n);
    try ch.rows.append(1, 0, 1, @intCast(slot_b), @intCast(base_b), n);
    try uploadRowBases(e, ch);
    for (0..n) |i| {
        host_pos[i] = @intCast(i);
        host_pos[n + i] = @intCast(i);
    }
    try upload(e, ch.ids, a.ptr, n * 8);
    try upload(e, ch.ids + n * 8, b.ptr, n * 8);
    ch.pos = ch.pos0;
    try upload(e, ch.pos, host_pos.ptr, 2 * n * 8);
    try tri_basic.embedInit(e.t, e.w.embed, ch.ids, ch.h, ch.pre, 2 * n, e.c.hidden, e.c.hc);
    try embSnap(e, ch);
}

/// The rows' attention bases (rowBases) into ch.wbase / cb1 / cb2 / rslot, 256 rows an upload.
fn uploadRowBases(e: *const Engine, ch: *const Chunk) !void {    const rows = &ch.rows;
    const rs = e.c.window + ring_extra;
    var wb: [256]i64 = undefined;
    var c1: [256]i64 = undefined;
    var c2: [256]i64 = undefined;
    var rsl: [256]i64 = undefined;
    var i: usize = 0;
    while (i < rows.n) : (i += wb.len) {
        const m = @min(wb.len, rows.n - i);
        rowBases(rows, i, rs, wb[0..m], c1[0..m], c2[0..m], rsl[0..m]);
        try upload(e, ch.wbase + i * 8, &wb, m * 8);
        try upload(e, ch.cb1 + i * 8, &c1, m * 8);
        try upload(e, ch.cb2 + i * 8, &c2, m * 8);
        try upload(e, ch.rslotv + i * 8, &rsl, m * 8);
    }
}

/// merge_image_embeddings on the chunk: each span row's embedding (in every one of the hc streams) replaced by its
/// image row (the delimiters' learned rows and the aligner's), before the first layer.
pub fn embedSpans(e: *const Engine, ch: *Chunk) !void {
    const c = e.c;
    const row = c.hidden * 2;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, ch.n) orelse continue;
        const src = ch.img_rows + sp.rowOf(ch.start + o[0]) * row;
        for (0..c.hc) |s| try e.ops.copyRows(e.s, src, row, ch.h + (o[0] * c.hc + s) * row, c.hc * row, row, o[1] - o[0]);
    }
}

/// The streams' second buffer becomes the streams (hc_pre_pf wrote the posted ones there) and the old one the spare.
/// A based segment's gathered post [world, n, D] compacted from src's [world, cap, D] rows r0..r0+n.
fn hcCompact(e: *const Engine, ch: *const Chunk, src: u64, r0: usize, n: usize) !u64 {
    // the compact post is g_bf16 (world * cap * D * 2 bytes): a segment of up to cap/2 rows fits
    if (n > ch.cap / 2) return error.HcTooLong;
    const d = e.c.hidden;
    for (0..e.world) |q| {
        try gpu.copyD2DAsync(e.d, e.s.handle, ch.hc_g + q * n * d * 4, src + (q * ch.n + r0) * d * 4, n * d * 4);
    }
    return ch.hc_g;
}

fn swapStreams(ch: *Chunk, src: u64) void {
    std.debug.assert(src == ch.h_alt);
    ch.h_alt = ch.h;
    ch.h = src;
}

/// Layer `li`'s attention mixes: x = RMSNorm of the streams mixed by pre, pre_a / post / comb from their own mixes;
/// with a pending MoE gather, hc_pre_pf posts it into the streams first.
pub fn attnMixes(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const partrow = tri_basic.hc_blocks * 32 * 4;
    if (zero_part) try fill(e, ch.part, 0, ch.n * partrow);
    if (batchChunk(ch)) {
        // each sequence segment's mixes and its post, M = the segment's rows (the single-sequence path's M)
        const d = c.hidden;
        const hrow = c.hc * d * 2;
        const prow = c.hc * 4;
        const combrow = c.hc * c.hc * 4;
        var r0: usize = 0;
        while (r0 < ch.n) {
            const s = ch.rows.segAt(r0);
            if (r0 == 0) {
                try stagePre(e, ch, li);
                try hcSnapBefore(e, ch, li);
            }
            if (ch.pending) {
                const g = try hcCompact(e, ch, ch.gm, r0, s.n);
                _ = try tri_hc.hcPrePf(e.t, ch.h + r0 * hrow, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre + r0 * prow, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x + r0 * d * 2, ch.pre_a + r0 * prow, ch.post + r0 * prow, ch.comb + r0 * combrow, ch.part + r0 * partrow, .{ .gathered = g, .world = e.world, .h_out = ch.h_alt + r0 * hrow }, s.n, d);
            } else {
                try tri_basic.hcPre(e.t, ch.h + r0 * hrow, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre + r0 * prow, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x + r0 * d * 2, ch.pre_a + r0 * prow, ch.post + r0 * prow, ch.comb + r0 * combrow, ch.part + r0 * partrow, s.n, d);
            }
            if (r0 == 0) try hcSnapAfter(e, ch, li);
            r0 += s.n;
        }
        if (ch.pending) {
            std.mem.swap(u64, &ch.h, &ch.h_alt);
            ch.pending = false;
        }
        return;
    }
    try stagePre(e, ch, li);
    try hcSnapBefore(e, ch, li);
    if (ch.pending) {
        const src = try tri_hc.hcPrePf(e.t, ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_a, ch.post, ch.comb, ch.part, .{ .gathered = ch.gm, .world = e.world, .h_out = ch.h_alt }, ch.n, c.hidden);
        swapStreams(ch, src);
        ch.pending = false;
    } else {
        try tri_basic.hcPre(e.t, ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_a, ch.post, ch.comb, ch.part, ch.n, c.hidden);
    }
    try hcSnapAfter(e, ch, li);
}

/// mm(layer, x, out_dtype) of m rows: the prompt GEMM beyond 128 rows, the layer's own group (GROUPED) up to 128.
fn mmRows(e: *const Engine, ch: *const Chunk, m: usize, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize) !void {
    if (l.dense != 0) {
        // a dense projection (fp32 out: wo_b, the shared expert's down): hipBLAS for every prompt chunk
        if (out_type != .fp32) return error.UnsupportedDType;
        return dense.gemm(e.blas, l, x, ldx, out, os, m, false);
    }
    if (m > 128) return exl3_prefill.matmul(e.pf, e.t, ch.ws, l, x, .bf16, ldx, out, out_type, os, m);
    const dt: exl3_linear.DType = switch (out_type) {
        .bf16 => .bf16,
        .fp32 => .f32,
    };
    try grouped(e, ch, m, &.{l}, &.{x}, &.{ldx}, &.{out}, &.{os}, &.{dt});
}

/// mm of the chunk's rows.
pub fn mm(e: *const Engine, ch: *const Chunk, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize) !void {
    try mmRows(e, ch, ch.n, l, x, ldx, out, out_type, os);
}

/// TF_DS_REPLAY_FLOOR=1 (model.zig sets it on every rank): a small chunk whose window reaches below the floor reads it
/// by the gather path (off: ring mode, as the served lane reads, the slot's previous request's keys below the floor).
pub var replay_floor = false;

/// TF_DS_PROMPT_BATCH: this chunk carries a map of rows (their own positions and cache bases), not `start + i` of one
/// sequence. One sequence with the flag on takes the same kernels as a merge of one.
pub fn batchChunk(ch: *const Chunk) bool {
    return prompt_batch and ch.rows.n == ch.n;
}

/// A batched chunk the based ring can carry: at most RING_EXTRA rows. A longer chunk's later rows would overwrite the
/// window keys its earlier rows still read (the ring is window + RING_EXTRA rows), so it takes the gather path instead.
pub fn basedChunk(ch: *const Chunk) bool {
    return batchChunk(ch) and ch.n <= ring_extra;
}

/// attention_k: the partial pa [n, D] fp32 of this rank's heads; the chunk's keys go into the layer's window ring
/// (bf16 [window + RING_EXTRA, head_dim]). A compressed layer also attends to its kv source's latents the indexer picks
/// (a kv source first compresses the chunk into them). `floor`: no window key before this position.
pub fn attention(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, ring: u64, floor: usize, kv_done: bool) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const start = ch.start;
    const hd = c.head_dim;
    const rd = c.rope_dim;
    const hl = e.heads();
    // _cs: the layer's RoPE kind (compressed layers rotate by the compressed table) for every rotation it makes
    const rope = if (lay.ratio != 0) e.compressed else e.plain;
    const ring_rows = c.window + ring_extra;
    // a batched chunk (TF_DS_PROMPT_BATCH): its rows' keys go into their own streams' ring slots, and the attention
    // reads them by each row's ring base, as a round reads concurrent streams. WLO masks a ring's keys below the
    // replay floor exactly as the gather path's window starts there. Longer chunks take the gather path (basedChunk).
    const rows_based = batchChunk(ch);
    const based = basedChunk(ch) and !force_compact;
    // ring mode (a chunk of RING_EXTRA rows or fewer): the rows' keys into the ring first, the attention reads the ring.
    // With replay_floor, not when the window reaches below `floor` (the replay's cut: below it the ring holds the slot's
    // previous request's keys): such a chunk reads by the gather path from the floor, as one large chunk's rows would
    const below = floor > start -| (c.window - 1);
    const ring_mode = !based and !force_compact and n <= ring_extra and !(replay_floor and below);
    const one_split = !based and !ring_mode and n <= tri.decode_rows;
    // attn_in: wq_a and wkv of x, one prompt GEMM each, or one group up to 128 rows
    if (n > 128) {
        try mm(e, ch, lay.wq_a, ch.x, c.hidden, ch.qa, .bf16, lay.wq_a.n);
        try mm(e, ch, lay.wkv, ch.x, c.hidden, ch.y, .bf16, hd);
    } else {
        try grouped(e, ch, n, &.{ lay.wq_a, lay.wkv }, &.{ ch.x, ch.x }, &.{ c.hidden, c.hidden }, &.{ ch.qa, ch.y }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
    }
    try tri_basic.rmsnorm(e.t, ch.qa, lay.wq_a.n, lay.q_norm, ch.qr, lay.wq_a.n, c.eps, n, lay.wq_a.n);
    try mm(e, ch, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, .bf16, hl * hd);
    try tri_norm.ropeHeads(e.t, ch.q, rope.cos, rope.sin, ch.pos, rd, false, n, hl, hd);
    // the window keys: the ring's last window - 1 positions before start, then this chunk's rows. A batched chunk the
    // ring cannot carry packs one compact window a segment in wsrc, each row reading its own region (wsbase).
    const lo = @max(floor, start -| (c.window - 1));
    const seg_wsrc = rows_based and !based;
    var wsrc_rows: usize = if (based or ring_mode) ring_rows else start - lo + n;
    if (based) {
        // each row's key into its stream's ring slot (slot * ring rows + pos % ring rows), rotated at its own position;
        // the attention reads the ring by wbase below
        try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.rslotv, c.eps, true, rd, ch.wsrc, n, hd);
    } else if (ring_mode) {
        // kv_norm_rope into ring rows pos % R (and its rows out), the attention's window keys the ring, WLO zero
        var slots: [ring_extra]i64 = undefined;
        for (0..n) |j| slots[j] = @intCast((start + j) % ring_rows);
        try upload(e, ch.rslot, &slots, n * 8);
        try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.rslot, c.eps, true, rd, ch.wsrc, n, hd);
    } else {
        if (seg_wsrc) {
            var wsb: [4096]i64 = undefined;
            if (n > wsb.len) return error.ChunkTooLong;
            wsrc_rows = wsrcBases(&ch.rows, start, lo, wsb[0..n]) catch return notPorted(@src());
            if (wsrc_rows > 4 * (c.window - 1) + ch.cap) return error.ChunkTooLong;
            try upload(e, ch.wsbase, &wsb, n * 8);
        }
        if (start > lo) {
            // wsrc[:start - lo] = ring[arange(lo, start) % R]
            var ridx: [256]i64 = undefined;
            if (start - lo > ridx.len) return error.WindowTooLong;
            for (0..start - lo) |j| ridx[j] = @intCast((lo + j) % ring_rows);
            try upload(e, ch.ring_idx, &ridx, (start - lo) * 8);
            try fill(e, ch.invalid, 0, 4);
        }
        if (seg_wsrc) {
            var r0: usize = 0;
            var off: usize = 0;
            while (r0 < n) {
                const s = ch.rows.segAt(r0);
                const ring_s = ring + @as(usize, @intCast(s.slot)) * e.ringBytes();
                if (start > lo) try e.ops.gatherRows(e.s, ring_s, ring_rows, ch.ring_idx, ch.wsrc + off * hd * 2, hd * 2, start - lo, ch.invalid);
                // slots -1: the keys go to wsrc only; the ring is written after the attention
                try tri_norm.kvNormRope(e.t, ch.y + r0 * hd * 2, lay.kv_norm, rope.cos, rope.sin, ch.pos + r0 * 8, ring_s, ring_rows, ch.neg + r0 * 8, c.eps, true, rd, ch.wsrc + (off + start - lo) * hd * 2, s.n, hd);
                off += (start - lo) + s.n;
                r0 += s.n;
            }
        } else {
            if (start > lo) try e.ops.gatherRows(e.s, ring, ring_rows, ch.ring_idx, ch.wsrc, hd * 2, start - lo, ch.invalid);
            // slots -1: the keys go to wsrc only; the ring is written after the attention
            try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.neg, c.eps, true, rd, ch.wsrc + (start - lo) * hd * 2, n, hd);
        }
    }
    var lo64: i64 = if (ring_mode) 0 else @intCast(lo);
    try upload(e, ch.wlo, &lo64, 8);
    var comp: tri_attn.Comp = .none;
    var n_idx: usize = 0;
    var padded = false;
    if (lay.ratio != 0) {
        const r: usize = lay.ratio;
        if (lay.comp_wkv != null and !kv_done) try kvSourceUpdate(e, ch, cs, sh, li);
        const src = sh.kv_layer orelse return error.NoKvSource;
        var n_comp_end = (start + n) / r;
        // vis = (pos + 1) // ratio: the compressed entries row i may see (host-made: the same integers); a batched
        // chunk's rows have their own positions, and its scan covers its longest row's extent
        var vis_host: [4096]i64 = undefined;
        if (n > vis_host.len) return error.ChunkTooLong;
        if (rows_based) {
            n_comp_end = 0;
            for (0..n) |i| {
                const v: usize = @intCast(@divFloor(ch.rows.pos[i] + 1, @as(i64, @intCast(r))));
                vis_host[i] = @intCast(v);
                n_comp_end = @max(n_comp_end, v);
            }
        } else for (0..n) |i| vis_host[i] = @intCast((start + i + 1) / r);
        try upload(e, ch.vis, &vis_host, n * 8);
        // a batched chunk reads the pool itself: the indexer offsets each segment's key plane by its compressed base
        if (lay.idx_wq_b) |wqb| try indexer(e, ch, cs, sh, li, wqb, src, n_comp_end, rope, rows_based);
        const kk = sh.kk orelse return error.NoIndexerSelection;
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
        n_idx = kk;
        if (kk % 16 != 0 and (n > tri.decode_rows or one_split)) {
            // sparse_attn: a prompt chunk's pick list padded with -1 to whole 16-column tiles (F.pad), read from there
            const kp = (kk + 15) / 16 * 16;
            try fill(e, ch.cidxp, 0xff, n * kp * 8);
            try e.ops.copyRows(e.s, ch.cidx, kk * 8, ch.cidxp, kp * 8, kk * 8, n);
            padded = true;
        }
    }
    try tri_attn.sparseAttn(e.t, .{
        .q = ch.q,
        .out = ch.o,
        .rows = n,
        .h = hl,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = if (based or ring_mode) ring else ch.wsrc,
        .wsrc_rows = wsrc_rows,
        .wlo = ch.wlo,
        .ring = based or ring_mode,
        .wbase = if (rows_based) (if (based) ch.wbase else ch.wsbase) else null,
        .cbase = if (rows_based and lay.ratio != 0) (if (lay.ratio == 1) ch.cb1 else ch.cb2) else null,
        .parts = .{ .pm = ch.pm_, .pl = ch.pl_, .po = ch.po_ },
        .comp = comp,
        .idx = if (n_idx > 0) (if (padded) ch.cidxp else ch.cidx) else 0,
        .n_idx = n_idx,
        .pos = ch.pos,
        .scale = scale(hd),
        .window = c.window,
        .one_split = one_split,
    });
    try tri_norm.ropeHeads(e.t, ch.o, rope.cos, rope.sin, ch.pos, rd, true, n, hl, hd);
    // ring[slot * R + pos % R] = the rows' keys (ring mode and a batched ring wrote them before the attention)
    if (seg_wsrc) {
        var r0: usize = 0;
        var off: usize = 0;
        while (r0 < n) {
            const s = ch.rows.segAt(r0);
            const keep = @min(s.n, ring_rows);
            if (keep > 0) {
                var idx: [256]i64 = undefined;
                const slot: usize = @intCast(s.slot);
                const ring_s = ring + slot * e.ringBytes();
                for (0..keep) |j| idx[j] = @intCast((start + s.n - keep + j) % ring_rows);
                try upload(e, ch.ring_idx, &idx, keep * 8);
                try e.ops.scatterRows(e.s, ch.wsrc + (off + start - lo + s.n - keep) * hd * 2, hd * 2, ch.ring_idx, ring_s, hd * 2, hd * 2, keep);
            }
            off += (start - lo) + s.n;
            r0 += s.n;
        }
    } else {
        const keep: usize = if (based or ring_mode) 0 else @min(n, ring_rows);
        if (keep > 0) {
            var idx: [256]i64 = undefined;
            for (0..keep) |j| idx[j] = @intCast((start + n - keep + j) % ring_rows);
            try upload(e, ch.ring_idx, &idx, keep * 8);
            try e.ops.scatterRows(e.s, ch.wsrc + (start - lo + n - keep) * hd * 2, hd * 2, ch.ring_idx, ring, hd * 2, hd * 2, keep);
        }
    }
    // wo_a: each group's column block of o read in place, written into its column block of u; then wo_b to fp32
    const groups = lay.groups;
    const gk = hl * hd / groups;
    const uw = groups * lay.wo_a[0].n;
    var col: usize = 0;
    if (n > 128) {
        for (lay.wo_a[0..groups], 0..) |wo, g| {
            try mm(e, ch, wo, ch.o + g * gk * 2, hl * hd, ch.u + col * 2, .bf16, uw);
            col += wo.n;
        }
    } else {
        // one group: the column blocks of o read in place, written into u's column blocks
        var xs: [4]u64 = undefined;
        var outs: [4]u64 = undefined;
        for (lay.wo_a[0..groups], 0..) |wo, g| {
            xs[g] = ch.o + g * gk * 2;
            outs[g] = ch.u + col * 2;
            col += wo.n;
        }
        const lds = [_]usize{ hl * hd, hl * hd, hl * hd, hl * hd };
        const oss = [_]usize{ uw, uw, uw, uw };
        const dts = [_]exl3_linear.DType{ .bf16, .bf16, .bf16, .bf16 };
        try grouped(e, ch, n, lay.wo_a[0..groups], xs[0..groups], lds[0..groups], outs[0..groups], oss[0..groups], dts[0..groups]);
    }
    if (two2d(e)) |t| return t.woB(e, ch, lay); // 2D: the column partner's groups first, then this pair's columns
    try mm(e, ch, lay.wo_b, ch.u, uw, ch.attnOut(e), .fp32, c.hidden);
    // an edited wo_b (edit.zig): this rank's partial rows edited in place, before the gather sums them
    if (lay.wo_b_edit) |ed| try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, ch.attnOut(e), c.hidden, ch.attnOut(e), c.hidden, c.hidden, ch.n, false);
}

/// kv_source_update of a kv-source layer on the chunk (no earlier pending row: a chunk starting on a group boundary):
/// _compress's new latents (ratio 1: RMSNorm of the bf16 projection; ratio 2: of the pairs' softmax-weighted kv), its
/// positional store's last RAW rows, then the index keys (RMSNorm of idx_wk's projection, RoPE) and the RoPE'd latents
/// into the caches as FP4 (fp4_store).
fn kvSourceUpdate(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const start = ch.start;
    const hd = c.head_dim;
    const rd = c.rope_dim;
    const r: usize = lay.ratio;
    const cwkv = lay.comp_wkv.?;
    const based = batchChunk(ch);
    if (!based and start % r != 0) return notPorted(@src()); // the group's earlier rows from the positional store
    // the chunk's rows per sequence (one segment unless TF_DS_PROMPT_BATCH merged passes)
    if (r == 1) {
        try mm(e, ch, cwkv, ch.x, c.hidden, ch.lat2, .bf16, hd);
    } else {
        if (r != 2) return notPorted(@src());
        try mm(e, ch, cwkv, ch.x, c.hidden, ch.kvc, .fp32, hd);
        try mm(e, ch, lay.comp_wgate.?, ch.x, c.hidden, ch.scc, .fp32, hd);
    }
    sh.kv_layer = li;
    const rot = e.compressed;
    var s0: usize = 0;
    while (s0 < n) {
        var s1 = n;
        if (based) {
            s1 = s0 + 1;
            while (s1 < n and ch.rows.seq[s1] == ch.rows.seq[s0] and ch.rows.base[s1] == ch.rows.base[s0]) s1 += 1;
        }
        const seg_n = s1 - s0;
        const seg_start: usize = if (based) @intCast(ch.rows.pos[s0]) else start + s0;
        const seg_base: usize = if (based) @intCast(ch.rows.base[s0]) else 0;
        const seg_slot: usize = if (based) @intCast(ch.rows.slot[s0]) else 0;
        if (seg_start % r != 0) return notPorted(@src()); // the group's earlier rows from the positional store
        const full = seg_n / r;
        if (r == 1) {
            try e.exact.rmsNorm(e.s, ch.lat2 + s0 * hd * 2, hd, lay.comp_norm, ch.lat + s0 * hd * 2, hd, seg_n, hd, c.eps);
        } else {
            // rk[pw] = kv[-keep:], rs[pw] = score[-keep:]: pw = the segment's positions start + seg_n - keep .. % RAW
            const keep: usize = @min(seg_n, raw_rows);
            var idx: [raw_rows]i64 = undefined;
            for (0..keep) |j| idx[j] = @intCast(seg_slot * raw_rows + (seg_start + seg_n - keep + j) % raw_rows);
            try upload(e, ch.raw_idx, &idx, keep * 8);
            try e.ops.scatterRows(e.s, ch.kvc + (s0 + seg_n - keep) * hd * 4, hd * 4, ch.raw_idx, cs.raw_kv[li], hd * 4, hd * 4, keep);
            try e.ops.scatterRows(e.s, ch.scc + (s0 + seg_n - keep) * hd * 4, hd * 4, ch.raw_idx, cs.raw_score[li], hd * 4, hd * 4, keep);
            if (full > 0) {
                try e.exact.compress2(e.s, ch.kvc + s0 * hd * 4, ch.scc + s0 * hd * 4, ch.lat2 + s0 * hd * 2, full, hd);
                try e.exact.rmsNorm(e.s, ch.lat2 + s0 * hd * 2, hd, lay.comp_norm, ch.lat + s0 * hd * 2, hd, full, hd, c.eps);
            }
        }
        if (full > 0) {
            // groups first // r .. and their positions group * r (the rotations _rot reads); a batched row's group is
            // its stream's pool row (extent base + relative group), its rotation its own position
            var g_host: [4096]i64 = undefined;
            var p_host: [4096]i64 = undefined;
            if (full > g_host.len) return error.ChunkTooLong;
            for (0..full) |j| {
                g_host[j] = @intCast(seg_base / r + seg_start / r + j);
                p_host[j] = @intCast((seg_start / r + j) * r);
            }
            try upload(e, ch.groups, &g_host, full * 8);
            try upload(e, ch.gpos, &p_host, full * 8);
            if (lay.idx_wk) |iwk| {
                const id = c.index_head_dim;
                try mmRows(e, ch, full, iwk, ch.lat + s0 * hd * 2, hd, ch.lat2 + s0 * hd * 2, .bf16, id);
                try e.exact.rmsNorm(e.s, ch.lat2 + s0 * hd * 2, id, lay.idx_k_norm, ch.ik + s0 * id * 2, id, full, id, c.eps);
                try e.exact.rope(e.s, ch.ik + s0 * id * 2, id, id - rd, rot.cos, rot.sin, ch.gpos, full, rd / 2, false);
                // switch "comp": the packed cache's rows in one launch (fp4_store: store_rows' bytes)
                try tri_attn.fp4Store(e.t, ch.ik + s0 * id * 2, id, cs.idx_codes[li], cs.idx_scales[li], ch.groups, full, id, 32, false);
            }
            try e.ops.copyRows(e.s, ch.lat + s0 * hd * 2, hd * 2, ch.lat2 + s0 * hd * 2, hd * 2, hd * 2, full);
            try e.exact.rope(e.s, ch.lat2 + s0 * hd * 2, hd, hd - rd, rot.cos, rot.sin, ch.gpos, full, rd / 2, false);
            try tri_attn.fp4Store(e.t, ch.lat2 + s0 * hd * 2, hd, cs.comp_codes[li], cs.comp_scales[li], ch.groups, full, hd, 16, true);
        }
        s0 = s1;
    }
}

/// vis[r0..][0..m] at a 16-byte-aligned address, as the kit's indexer variants take VIS: the view, else a copy.
fn visBlock(e: *const Engine, ch: *const Chunk, r0: usize, m: usize) !u64 {
    const view = ch.vis + r0 * 8;
    if (view % 16 == 0) return view;
    try e.ops.copyRows(e.s, view, m * 8, ch.vis_blk, m * 8, m * 8, 1);
    return ch.vis_blk;
}

/// The indexer of a layer with index queries (switch "prompt_keys", layers before the candidate source): the
/// queries (idx_wq_b of q's latent, RoPE, fp4_qd's bytes), the heads' weights (x.float() @ idx_proj.t() through cuBLAS,
/// or aux.gate_logits from the fp16 weight; to bf16, times idx_dim ** -0.5 * idx_heads ** -0.5), each row's int64 keys
/// of the kv source's index keys and the top-k selection into cidx.
fn indexer(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, wqb: weights.Linear, src: usize, n_comp_end: usize, rope: Rope, pool: bool) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const ih = c.index_heads;
    const id = c.index_head_dim;
    if (n_comp_end == 0) { // cidx [n, 0]: no compressed entry yet (a one-token prompt), the attention reads none
        sh.kk = 0;
        return;
    }
    if (n_comp_end > ch.max_comp) return error.ChunkTooLong;
    // a batched chunk projects each segment with the segment's row count (M=seg rows), so its indexer weights are bit-
    // identical to a single-sequence fill of that segment
    const based = batchChunk(ch);
    if (based) {
        var r0: usize = 0;
        while (r0 < n) {
            const seg = ch.rows.segAt(r0);
            const iq = ch.iq + r0 * ih * id * 2;
            try mmRows(e, ch, seg.n, wqb, ch.qr + r0 * lay.wq_a.n * 2, lay.wq_a.n, iq, .bf16, ih * id);
            try tri_norm.ropeHeads(e.t, iq, rope.cos, rope.sin, ch.pos + r0 * 8, c.rope_dim, false, seg.n, ih, id);
            // switch "idx": fp4_qd's bytes in one launch
            try tri_attn.fp4QdP2(e.t, iq, ch.iq4 + r0 * ih * id * 2, seg.n * ih * id);
            if (seg.n <= tri.decode_rows) {
                // a decode-sized segment: the row-invariant matmul of the fp16 projection (rowmm2)
                try tri_norm.rowmm2(e.t, ch.x + r0 * c.hidden * 2, c.hidden, lay.idx_proj_h, ch.wl + r0 * ih * 4, seg.n, c.hidden, ih);
            } else if (!try tri_norm.gateLogits(e.t, ch.x + r0 * c.hidden * 2, lay.idx_proj_h, ch.wl + r0 * ih * 4, seg.n, c.hidden, ih)) {
                try e.ops.toF32(e.s, ch.x + r0 * c.hidden * 2, ch.xf + r0 * c.hidden * 4, seg.n * c.hidden);
                try e.blas.xwT(ch.xf + r0 * c.hidden * 4, lay.idx_proj, ch.wl + r0 * ih * 4, seg.n, c.hidden, ih);
            }
            try e.exact.bf16Scale(e.s, ch.wl + r0 * ih * 4, ch.iw + r0 * ih * 2, seg.n * ih, exact.indexScale(id, ih));
            r0 += seg.n;
        }
    } else {
        try mm(e, ch, wqb, ch.qr, lay.wq_a.n, ch.iq, .bf16, ih * id);
        try tri_norm.ropeHeads(e.t, ch.iq, rope.cos, rope.sin, ch.pos, c.rope_dim, false, n, ih, id);
        try tri_attn.fp4QdP2(e.t, ch.iq, ch.iq4, n * ih * id);
        if (n <= tri.decode_rows) {
            try tri_norm.rowmm2(e.t, ch.x, c.hidden, lay.idx_proj_h, ch.wl, n, c.hidden, ih);
        } else if (!try tri_norm.gateLogits(e.t, ch.x, lay.idx_proj_h, ch.wl, n, c.hidden, ih)) {
            try e.ops.toF32(e.s, ch.x, ch.xf, n * c.hidden);
            try e.blas.xwT(ch.xf, lay.idx_proj, ch.wl, n, c.hidden, ih);
        }
        try e.exact.bf16Scale(e.s, ch.wl, ch.iw, n * ih, exact.indexScale(id, ih));
    }
    const kk = @min(c.index_topk, n_comp_end);
    // rows in blocks so the [rows, n_comp] keys stay bounded at long contexts
    const rb_cap = @max(16, @min(n, (@as(usize, 1) << 26) / (4 * @max(n_comp_end, 1))));
    if (rb_cap * n_comp_end > key_elems) return error.ChunkTooLong;
    const keyed = li != c.candidate_source and !(c.candidate_source < li) and kk & (kk - 1) == 0;
    // a batched chunk reads the pool's caches (not a view): each sequence segment's keys start at its stream's
    // compressed base, and its rows select into the same uniform cidx stride. Equal-length segments only (the merged
    // chunks of two prompts run in lockstep); a shorter segment would need its own kk.
    const k0: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
    const torch_topk: tri_index.TopK = .{ .top = ch.ktop, .ctx = @ptrCast(@constCast(e)), .run = torchTopk };
    if (keyed and tri_index.prunes(n_comp_end, kk) and (rb_cap > pruned_rows or ch.pbufs.cand == 0)) return error.ChunkTooLong;
    // the candidate source and the layers after it: fp32 scores, the pool (_candidates at the source, apply_candidates
    // after it), topk_indices and -1 past vis. While every block of the scores fits in the pool (cand_blocks of them)
    // the pool keeps each block with a finite score (the newest pinned: it holds the row's last visible key) and
    // apply_candidates rewrites only scores already -inf: no launch changes a byte. Past it the source's block maxima
    // (the newest block pinned to +inf) pick the pool's cand_blocks blocks (topk_indices: ties to the lower block), the
    // picked blocks with a finite maximum make the chunk's mask, and the later layers' scores outside it become -inf.
    const cb = c.candidate_block;
    const nbk = (n_comp_end + cb - 1) / cb;
    const pooled = !keyed and nbk > c.candidate_blocks;
    if (pooled and (ch.pool == 0 or nbk > ch.pool_ms)) return error.ChunkTooLong;
    const pk = @min(c.candidate_blocks, nbk);
    var seg_row: usize = 0;
    while (seg_row < n) {
        const seg = if (based) ch.rows.segAt(seg_row) else RowMap.Seg{ .row = 0, .n = n, .seq = 0, .slot = 0, .base = 0, .pos = @intCast(ch.start) };
        const seg_n = seg.n;
        const seg_end = (@as(usize, @intCast(seg.pos)) + seg_n) / lay.ratio;
        if (based and seg_end != n_comp_end) return notPorted(@src()); // equal-length segments keep one cidx stride
        const at: usize = if (pool) @intCast(@divTrunc(seg.base, @as(i64, @intCast(lay.ratio)))) else 0;
        const k = indexKeyAt(k0, at, c.index_head_dim);
        const rb = @min(rb_cap, seg_n);
        var r0 = seg.row;
        while (r0 < seg.row + seg_n) : (r0 += rb) {
            // the block's rows: iq[r0:r1] and wts[r0:r1] as views (their offsets the served pointers'), vis[r0:r1] at a
            // 16-byte-aligned address (visBlock), its selection into cidx[r0:r1]
            const m = @min(seg.row + seg_n, r0 + rb) - r0;
            const q = ch.iq4 + r0 * ih * id * 2;
            const wb = ch.iw + r0 * ih * 2;
            const vr = try visBlock(e, ch, r0, m);
            const out = ch.cidx + r0 * kk * 8;
            if (keyed) {
                try tri_index.indexScore(e.t, q, k, wb, vr, n_comp_end, ch.keys, null, true, ch.tmax, false, m, ih, id);
                try tri_index.topkSelectPruned(e.t, ch.keys, n_comp_end, ch.tmax, kk, vr, out, ch.pbufs, torch_topk, m, n_comp_end);
            } else {
                try tri_index.indexScore(e.t, q, k, wb, vr, n_comp_end, ch.score, null, false, null, false, m, ih, id);
                const mrows = ch.pool + r0 * ch.pool_ms;
                if (pooled and li == c.candidate_source) {
                    try e.ops.blockMax(e.s, ch.score, n_comp_end, n_comp_end, cb, vr, ch.bmax, nbk, m);
                    try e.ops.topkIndices(e.s, ch.bmax, nbk, m, nbk, pk, ch.every, ch.pidx);
                    try e.ops.poolPick(e.s, ch.bmax, nbk, nbk, ch.pidx, pk, mrows, ch.pool_ms, 0, m);
                } else if (pooled and c.candidate_source < li) {
                    if (!sh.pool) return error.NoCandidatePool;
                    try e.ops.applyPool(e.s, ch.score, n_comp_end, n_comp_end, cb, mrows, ch.pool_ms, m);
                }
                try e.ops.topkIndices(e.s, ch.score, n_comp_end, m, n_comp_end, kk, vr, out);
            }
        }
        seg_row += seg_n;
    }
    if (pooled and li == c.candidate_source) sh.pool = true;
    sh.kk = kk;
}

/// A segment's key plane: the pool's FP4 codes and E8M0 scales from row `at` on (the segment's compressed base).
fn indexKeyAt(k: tri_index.IndexK, at: usize, id: usize) tri_index.IndexK {
    return switch (k) {
        .fp4 => |f| .{ .fp4 = .{ .codes = f.codes + at * (id / 2), .scales = f.scales + at * (id / 32) } },
        .bf16 => |a| .{ .bf16 = a + at * id * 2 },
    };
}

test "indexKeyAt: a segment's key plane offset" {
    const k: tri_index.IndexK = .{ .fp4 = .{ .codes = 0x1000, .scales = 0x2000 } };
    const o = indexKeyAt(k, 3, 128);
    try std.testing.expectEqual(@as(u64, 0x1000 + 3 * 64), o.fp4.codes);
    try std.testing.expectEqual(@as(u64, 0x2000 + 3 * 4), o.fp4.scales);
}

/// topk_select's torch step, keys.topk(k).values: the top-k set of the unique int64 keys (ops.topkI64).
pub fn torchTopk(ctx: ?*anyopaque, _: tri.Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void {
    const e: *const Engine = @ptrCast(@alignCast(ctx.?));
    try e.ops.topkI64(e.s, keys, ks, rows, n, k, top);
}

/// hd ** -0.5 as Triton passes the Python float: rounded to fp32.
pub fn scale(hd: usize) f32 {
    return @floatCast(std.math.pow(f64, @floatFromInt(hd), -0.5));
}

/// Comm.gather: [world, n, D] fp32 of every rank's partial, in rank order (`site`: .prompt_attn or .prompt_moe).
pub fn gather(e: *const Engine, ch: *const Chunk, src: u64, dst: u64, site: coll.Site) !void {
    if (two2d(e)) |t| return t.quarters(e, src, dst, ch.n, t.ow, 4); // 2D: the same [2, n, D] from the four quarters
    const count = ch.n * e.c.hidden;
    if (e.coll_bf16 and ch.g_bf16 != 0) {
        const send = ch.g_bf16 + @as(u64, e.comm.rank) * count * 2;
        try e.ops.toBf16(e.s, src, send, count);
        try e.comm.allGather(site, send, ch.g_bf16, count, .bf16, e.s);
        try e.ops.toF32(e.s, ch.g_bf16, dst, e.world * count);
        return;
    }
    try e.comm.allGather(site, src, dst, count, .f32, e.s);
}

/// Layer `li`'s FFN mixes: hc_pre_pf with the gathered attention partials posted into the streams first; x the MoE's
/// input rows, pre_f / post / comb the FFN's.
pub fn ffnMixes(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const partrow = tri_basic.hc_blocks * 32 * 4;
    if (zero_part) try fill(e, ch.part, 0, ch.n * partrow);
    if (batchChunk(ch)) {
        const d = c.hidden;
        const hrow = c.hc * d * 2;
        const prow = c.hc * 4;
        const combrow = c.hc * c.hc * 4;
        var r0: usize = 0;
        while (r0 < ch.n) {
            const s = ch.rows.segAt(r0);
            const g = try hcCompact(e, ch, ch.ga, r0, s.n);
            _ = try tri_hc.hcPrePf(e.t, ch.h + r0 * hrow, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], ch.pre_a + r0 * prow, lay.ffn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x + r0 * d * 2, ch.pre_f + r0 * prow, ch.post + r0 * prow, ch.comb + r0 * combrow, ch.part + r0 * partrow, .{ .gathered = g, .world = e.world, .h_out = ch.h_alt + r0 * hrow }, s.n, d);
            r0 += s.n;
        }
        std.mem.swap(u64, &ch.h, &ch.h_alt);
        return;
    }
    const src = try tri_hc.hcPrePf(e.t, ch.h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], ch.pre_a, lay.ffn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_f, ch.post, ch.comb, ch.part, .{ .gathered = ch.ga, .world = e.world, .h_out = ch.h_alt }, ch.n, c.hidden);
    swapStreams(ch, src);
}

/// Model.moe of a prompt chunk: the gate's logits in fp32 (x.float() @ gate_w.float().t(), one cuBLAS GEMM as torch
/// issues it, or aux.gate_logits from the fp16 weight as stored), the routing (the shared expert in every row's last
/// slot) and the routed experts: the partial pm [n, D].
pub fn moe(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const d = c.hidden;
    const sl = e.slots();
    // the shared expert's id, in every row's last slot: the table's last entry, or past it when it runs alone
    const shared_id = lay.experts.count - @intFromBool(lay.shared == null);
    var kc: usize = 0;
    if (n <= tri.decode_rows) {
        // a decode-sized chunk: the row-invariant gate (rowmm_gate's chunk sums) and its routing
        kc = try tri_norm.rowmmGate(e.t, ch.x, d, lay.gate_w, ch.gl, n, d, c.experts);
        try tri_norm.route(e.t, ch.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, shared_id, ch.pick, ch.wts, n, c.experts, sl);
    } else {
        if (!try tri_norm.gateLogits(e.t, ch.x, lay.gate_w, ch.logits, n, d, c.experts)) {
            try e.ops.toF32(e.s, ch.x, ch.xf, n * d);
            try e.ops.f16ToF32(e.s, lay.gate_w, ch.gate_f, c.experts * d);
            try e.blas.xwT(ch.xf, ch.gate_f, ch.logits, n, d, c.experts);
        }
        try tri_norm.route(e.t, ch.logits, 0, lay.gate_b, c.top_k, c.routed_scaling, shared_id, ch.pick, ch.wts, n, c.experts, sl);
    }
    ch.route_in = if (n <= tri.decode_rows) ch.gl else ch.logits;
    ch.route_kc = kc;
    try routeSpans(e, ch, lay, shared_id, sl, kc);
    if (two2d(e)) |t| {
        if (lay.shared != null) return error.NotPortedYet; // (a dense shared expert on the 2D split)
        return t.experts(e, ch, lay); // 2D: gate / up here, the intermediate's exchange, down here
    }
    var pick = ch.pick;
    var wts = ch.wts;
    var xsd = ch.xsd;
    var xs = ch.xs;
    if (lay.shared != null) {
        // the routed slots alone through the table; the shared expert (the last slot, weight 1) after them below
        try compactSlots(e, ch.pick, ch.wts, ch.pick_r, ch.wts_r, sl, n);
        pick = ch.pick_r;
        wts = ch.wts_r;
        xsd.slots = sl - 1;
        xs.slots = sl - 1;
    }
    // routed(): a chunk of fewer than EXACT_ROWS rows takes the decode window's fused path and scratch
    if (n < exl3_experts.exact_rows) {
        try exl3_experts.decode(e.ex, e.s, lay.experts, xsd, ch.x, d, pick, wts, ch.moeOut(e), n, c.swiglu_limit);
    } else {
        try exl3_experts.prompt(e.ex, e.s, lay.experts, xs, ch.x, d, pick, wts, ch.moeOut(e), n, c.swiglu_limit);
        if (pfHistOn()) try pfHist(e, ch, li, lay.experts.count);
    }
    if (lay.shared) |sh| try sharedExpert(e, ch, sh, ch.x, n, .{ .g = ch.sh_g, .u = ch.sh_u, .h = ch.sh_h, .y = ch.sh_y }, ch.moeOut(e), false);
}

/// TF_DS_PF_HIST=1 (debug: synchronizes after every prompt MoE, so never in a timed run): each prompt chunk's routed
/// rows per expert (the prompt experts' count, meta's offsets) on stderr, one JSON line a layer and chunk.
fn pfHistOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_DS_PF_HIST")) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
    return S.v.?;
}

fn pfHist(e: *const Engine, ch: *const Chunk, li: usize, ne: usize) !void {
    if (ne > 1024) return;
    try e.s.synchronize();
    var meta: [1025]i32 = undefined;
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(meta[0 .. ne + 1]), ch.xs.meta);
    var buf: [12288]u8 = undefined;
    var at = (try std.fmt.bufPrint(&buf, "{{\"pf_hist\": {d}, \"start\": {d}, \"rows\": {d}, \"counts\": [", .{ li, ch.start, ch.n })).len;
    for (0..ne) |i| at += (try std.fmt.bufPrint(buf[at..], "{s}{d}", .{ if (i == 0) "" else ",", meta[i + 1] - meta[i] })).len;
    at += (try std.fmt.bufPrint(buf[at..], "]}}\n", .{})).len;
    std.debug.print("{s}", .{buf[0..at]});
}

/// The routed slots of every row (its first slots - 1: the shared expert is the last) into rows of their own.
pub fn compactSlots(e: *const Engine, pick: u64, wts: u64, pick_r: u64, wts_r: u64, slots: usize, rows: usize) !void {
    try e.ops.copyRows(e.s, pick, slots * 4, pick_r, (slots - 1) * 4, (slots - 1) * 4, rows);
    try e.ops.copyRows(e.s, wts, slots * 4, wts_r, (slots - 1) * 4, (slots - 1) * 4, rows);
}

/// A shared expert's scratch: gate and up (fp32 [rows, I]) and their activation (bf16 [rows, I]).
pub const SharedBufs = struct { g: u64, u: u64, h: u64, y: u64 = 0 }; // y: an edited down's rows, fp32 [rows, D]

/// A block's shared expert run alone (weights.Layer.shared: its down dense, or EXL3 and edited) on n rows of x (bf16
/// [n, D]), added to out (fp32 [n, D], the routed slots' sum: the served sum adds the shared slot, weight 1, last):
/// gate and up through the EXL3 group (1..128 rows) or the prompt GEMM, the activation in fp32 then bf16 (swiglu), a
/// dense down by the row-invariant GEMV in a window, else hipBLAS; an EXL3 down as gate / up, then its edit (edit.zig).
pub fn sharedExpert(e: *const Engine, ch: *const Chunk, sh: weights.SharedFfn, x: u64, n: usize, b: SharedBufs, out: u64, window: bool) !void {
    const d = e.c.hidden;
    const iw: usize = sh.w1.n;
    const dk = e.dk orelse return error.NoDenseKernels;
    if (n <= 128) {
        try grouped(e, ch, n, &.{ sh.w1, sh.w3 }, &.{ x, x }, &.{ d, d }, &.{ b.g, b.u }, &.{ iw, iw }, &.{ .f32, .f32 });
    } else {
        try mm(e, ch, sh.w1, x, d, b.g, .fp32, iw);
        try mm(e, ch, sh.w3, x, d, b.u, .fp32, iw);
    }
    try dense.swiglu(dk, e.s, b.g, b.u, iw, b.h, iw, n, iw, e.c.swiglu_limit);
    if (sh.w2.dense == 0) {
        const ed = sh.edit orelse return error.SharedDownNotEdited;
        if (b.y == 0) return error.NoEditBuffer;
        if (n <= 128) {
            try grouped(e, ch, n, &.{sh.w2}, &.{b.h}, &.{iw}, &.{b.y}, &.{d}, &.{.f32});
        } else try mm(e, ch, sh.w2, b.h, iw, b.y, .fp32, d);
        return dense.edit(dk, e.s, ed, b.y, d, out, d, d, n, true);
    }
    if (window) return dense.gemv(dk, e.s, sh.w2, b.h, iw, out, d, n, true);
    try dense.gemm(e.blas, sh.w2, b.h, iw, out, d, n, true);
}

/// The VL routing (Gate.forward's bias = where(image_mask, bias_vl, bias)) as the served build runs it (recording v0's
/// launches): every row routed with the text bias, then each span's rows of the gate's output (the logits, or a
/// decode-sized chunk's chunk sums [n, kc, NE]) routed again with the image bias in a launch of their own, their picks and
/// weights put over the text ones. Row by row the routing is independent, so the text rows keep theirs.
fn routeSpans(e: *const Engine, ch: *Chunk, lay: weights.Layer, shared_id: usize, sl: usize, kc: usize) !void {
    if (ch.spans.len == 0) return;
    if (lay.gate_b_vl == 0) return error.NoImageRoutingBias;
    const c = e.c;
    const n = ch.n;
    const src = if (n <= tri.decode_rows) ch.gl else ch.logits;
    const row = @max(kc, 1) * c.experts * 4;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, n) orelse continue;
        const rows = o[1] - o[0];
        try tri_norm.route(e.t, src + o[0] * row, kc, lay.gate_b_vl, c.top_k, c.routed_scaling, shared_id, ch.pick_vl, ch.wts_vl, rows, c.experts, sl);
        const dd = e.d;
        try gpu.copyD2DAsync(dd, e.s.handle, ch.pick + o[0] * sl * 4, ch.pick_vl, rows * sl * 4);
        try gpu.copyD2DAsync(dd, e.s.handle, ch.wts + o[0] * sl * 4, ch.wts_vl, rows * sl * 4);
    }
}

/// Engram on the host: the hasher (the compressed token map, the multipliers), this rank's hash columns [lo, hi) of
/// each Engram layer's, its tables and readers, and host buffers for a chunk's rows (model.py's Engram).
pub const EngramHost = struct {
    hasher: engram.Hasher,
    tables: *const engram_io.Tables,
    pool: *engram_io.Pool,
    lo: usize,
    hi: usize,
    hashes: []i64, // [cap][layers][cols]
    flat: []i64, // [cap * (hi - lo)]
    w: []u8, // FP8 rows
    s: []u8, // their E8M0 scales
    rows: []u16, // bf16 [cap, (hi - lo) * head_dim]
    aio: ?*engram_aio.Aio = null, // a round's reads by Linux AIO on the tables' O_DIRECT descriptors (else the pool)
    paio: ?*engram_aio.Aio = null, // a prompt chunk's reads the same way, on a ring of its own (else the pool)
    rcache: ?*engram_cache.RowCache = null, // a prompt chunk's rows kept dense (else every read goes to the tables)
    // the rounds' Engram host time (ns, summed; a profile reads it): hashing, the table reads, the decode, the upload
    io: ?std.Io = null,
    t_hash: u64 = 0,
    t_read: u64 = 0,
    t_decode: u64 = 0,
    t_upload: u64 = 0,
    calls: u64 = 0,
    // a prompt chunk's rows read ahead on a thread (engramReadAhead): Engram layer j's rows of the chunk at
    // [ahead_start, ahead_start + ahead_n), ready when ahead_ready[j]
    ahead_w: [2][]u8 = .{ &.{}, &.{} },
    ahead_s: [2][]u8 = .{ &.{}, &.{} },
    ahead_rows: [2][]u16 = .{ &.{}, &.{} },
    ahead_flat: [2][]i64 = .{ &.{}, &.{} },
    ahead_ready: [2]bool = .{ false, false },
    ahead_start: usize = 0,
    ahead_n: usize = 0,
    ahead_err: ?anyerror = null,
    // a profile's prompt Engram split (ns summed, the stream synchronized at each cut): the rows ready on the host,
    // their upload, the projection, the quarters' exchange, the sum and gate
    p_rows: u64 = 0,
    p_upload: u64 = 0,
    p_mm: u64 = 0,
    p_x: u64 = 0,
    p_gate: u64 = 0,
    p_calls: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, c: *const Config, hasher: engram.Hasher, tables: *const engram_io.Tables, pool: *engram_io.Pool, rank: usize, world: usize, cap: usize) !EngramHost {
        const cols = hasher.cols();
        const lo = rank * cols / world;
        const hi = (rank + 1) * cols / world;
        const k = hi - lo;
        const t = tables.layers.get(@intCast(c.engram_layers.slice()[0])) orelse return error.MissingEngramTable;
        var aw: [2][]u8 = .{ &.{}, &.{} };
        var as: [2][]u8 = .{ &.{}, &.{} };
        var ar: [2][]u16 = .{ &.{}, &.{} };
        var af: [2][]i64 = .{ &.{}, &.{} };
        for (0..@min(2, c.engram_layers.slice().len)) |j| {
            const tj = tables.layers.get(@intCast(c.engram_layers.slice()[j])) orelse return error.MissingEngramTable;
            aw[j] = try gpa.alloc(u8, cap * k * tj.row_w);
            as[j] = try gpa.alloc(u8, cap * k * tj.row_s);
            ar[j] = try gpa.alloc(u16, cap * k * tj.row_w);
            af[j] = try gpa.alloc(i64, cap * k);
        }
        return .{
            .ahead_w = aw,
            .ahead_s = as,
            .ahead_rows = ar,
            .ahead_flat = af,
            .hasher = hasher,
            .tables = tables,
            .pool = pool,
            .lo = lo,
            .hi = hi,
            .hashes = try gpa.alloc(i64, cap * hasher.layers * cols),
            .flat = try gpa.alloc(i64, cap * k),
            .w = try gpa.alloc(u8, cap * k * t.row_w),
            .s = try gpa.alloc(u8, cap * k * t.row_s),
            .rows = try gpa.alloc(u16, cap * k * t.row_w),
        };
    }
};

/// A prompt chunk's Engram layer j rows ahead of its layer, on a thread of the caller's while the GPU runs the layers
/// before it: the n-grams hashed (j 0: every layer's at once), the rows read and decoded into ahead_rows[j], exactly
/// as engramApply would at the layer. Errors land in ahead_err.
pub fn engramReadAhead(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize) void {
    engramAhead1(eh, c, seq, start, n, j) catch |err| {
        eh.ahead_err = err;
    };
}

/// The next chunk's rows of both Engram layers (fillChunk starts it once this chunk's last Engram layer is applied).
pub fn engramReadAheadAll(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize) void {
    for (0..@min(2, c.engram_layers.slice().len)) |j| {
        engramAhead1(eh, c, seq, start, n, j) catch |err| {
            eh.ahead_err = err;
            return;
        };
    }
}

fn engramAhead1(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize) !void {
    const li = c.engram_layers.slice()[j];
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    if (j == 0) eh.hasher.hashes(seq, start, n, eh.hashes[0 .. n * eh.hasher.layers * cols]);
    for (0..n) |r| {
        for (0..k) |q| eh.ahead_flat[j][r * k + q] = eh.hashes[(r * eh.hasher.layers + j) * cols + eh.lo + q];
    }
    const m = n * k;
    // by AIO on the prompt's ring when it is open (the main thread reads by it only after joining this one)
    if (eh.paio) |aio| {
        try aioGather(aio, t, eh.ahead_flat[j][0..m], eh.ahead_w[j][0 .. m * t.row_w], eh.ahead_s[j][0 .. m * t.row_s]);
        engram.decodeRows(eh.ahead_w[j][0 .. m * t.row_w], eh.ahead_s[j][0 .. m * t.row_s], eh.ahead_rows[j][0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
    } else if (eh.rcache) |rc| {
        try rc.gather(eh.pool, j, t, eh.ahead_flat[j][0..m], eh.ahead_w[j][0 .. m * t.row_w], eh.ahead_s[j][0 .. m * t.row_s]);
        engram.decodeRows(eh.ahead_w[j][0 .. m * t.row_w], eh.ahead_s[j][0 .. m * t.row_s], eh.ahead_rows[j][0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
    } else {
        try eh.pool.gatherDecode(t, eh.ahead_flat[j][0..m], eh.ahead_w[j][0 .. m * t.row_w], eh.ahead_s[j][0 .. m * t.row_s], eh.ahead_rows[j][0 .. m * t.row_w]);
    }
    eh.ahead_ready[j] = true;
}

/// Layer li's Engram on the chunk (engram_apply, no image span), as _forward_k runs it before the attention mixes: a
/// pending MoE post into the streams first (hc_post), then the rows of each position's n-grams (hashed on the host from
/// `seq`, the whole sequence's ids so far; read from the tables; decoded to bf16 as Engram._decode does), their
/// projection summed over the ranks in rank order, rounded to bf16, and the gate into the streams.
pub fn engramApply(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, seq: []const i32) !void {
    const ew = e.w.layers[li].engram_wkv orelse return;
    const n = ch.n;
    const prof = eh.io != null;
    var tq = try engramRows(e, ch, eh, li, seq, false, true);
    const ek = ch.engramOut(e, ew.n); // where engramRows wrote the projection (TP2 on HIP: in place)
    // 2D chunks past the rings: the pair's sum then the pairs' bf16 halves (Two.engramSum), the same bits
    const psum = if (two2d(e)) |two| two.rings == null or n >= 64 else false;
    if (psum) {
        try two2d(e).?.engramSum(e, ek, ch.ekg, ch.kv, n);
    } else {
        if (two2d(e)) |two| try two.quarters(e, ek, ch.ekg, n, two.ew, 4) else try e.comm.allGather(.at(.prompt_engram, li), ek, ch.ekg, n * ew.n, .f32, e.s);
    }
    if (prof) eh.p_x += lap(e, eh, &tq);
    try engramGate(e, ch, eh, li, if (psum) .summed else .whole, &tq);
}

/// engramApply up to its gather: the pending MoE post, the rows (read ahead when fillChunk's thread has them: a
/// half-chunk takes its rows out of the whole chunk's), their upload and this rank's projection into
/// ch.engramOut (ch.ek, or on HIP its gather's own block). Returns
/// the profile's clock (0 without a profile).
/// One sequence's rows in a merged Engram read: `n` rows starting at chunk row `row`, hashed from `seq` at `start`.
pub const EngramWindow = struct { row: usize, n: usize, seq: []const i32, start: usize };

/// engram_apply over a merged chunk's windows: each window's n-grams are hashed from its own sequence, then the chunk's
/// rows are read, projected and gated as one block.
pub fn engramApplyMerged(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, windows: []const EngramWindow) !void {
    const ew = e.w.layers[li].engram_wkv orelse return;
    const n = ch.n;
    const prof = eh.io != null;
    eh.ahead_ready = .{ false, false };
    var tq = try engramRowsWindows(e, ch, eh, li, windows, false, true);
    const ek = ch.engramOut(e, ew.n);
    const psum = if (two2d(e)) |two| two.rings == null or n >= 64 else false;
    if (psum) {
        try two2d(e).?.engramSum(e, ek, ch.ekg, ch.kv, n);
    } else {
        if (two2d(e)) |two| try two.quarters(e, ek, ch.ekg, n, two.ew, 4) else try e.comm.allGather(.at(.prompt_engram, li), ek, ch.ekg, n * ew.n, .f32, e.s);
    }
    if (prof) eh.p_x += lap(e, eh, &tq);
    try engramGate(e, ch, eh, li, if (psum) .summed else .whole, &tq);
}

/// engramRows for a merged chunk: the windows' hashes fill the chunk's rows in order, then one table read/decode and
/// projection over all of them.
fn engramRowsWindows(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, windows: []const EngramWindow, halves: bool, post: bool) !u64 {
    const lay = e.w.layers[li];
    const ew = lay.engram_wkv orelse return error.NotAnEngramLayer;
    const c = e.c;
    const n = ch.n;
    if (post) try engramPost(e, ch);
    const li32: u16 = @intCast(li);
    const l = std.mem.indexOfScalar(u16, c.engram_layers.slice(), li32) orelse return error.NotAnEngramLayer;
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const m = n * k;
    const prof = eh.io != null;
    var tq = if (prof) pstamp(e, eh) else 0;
    try engramHashWindows(eh, l, windows);
    if (eh.paio) |aio| {
        try aioGather(aio, t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s]);
        engram.decodeRows(eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], eh.rows[0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
    } else if (eh.rcache) |rc| {
        try rc.gather(eh.pool, l, t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s]);
        engram.decodeRows(eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], eh.rows[0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
    } else {
        try eh.pool.gatherDecode(t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], eh.rows[0 .. m * t.row_w]);
    }
    if (m * t.row_w != n * ew.k) return error.EngramShape;
    if (prof) eh.p_rows += lap(e, eh, &tq);
    const rows_x = halves and engramPeer(e, li) != null;
    const own_rows = if (rows_x) engramRowsAt(e, ch, ew.k, e.comm.rank) else ch.eb;
    try upload(e, own_rows, eh.rows.ptr, m * t.row_w * 2);
    if (prof) eh.p_upload += lap(e, eh, &tq);
    if (rows_x) {
        try mm(e, ch, colHalf(ew, e.comm.rank), own_rows, ew.k, ch.ek, .fp32, ew.n / 2);
    } else if (halves) {
        const r: usize = e.comm.rank;
        const h = ew.n / 2;
        try mm(e, ch, colHalf(ew, r), ch.eb, ew.k, ch.ek, .fp32, h);
        try mm(e, ch, colHalf(ew, 1 - r), ch.eb, ew.k, ch.ekg + r * n * h * 4, .fp32, h);
    } else {
        const ek = ch.engramOut(e, ew.n);
        try mm(e, ch, ew, ch.eb, ew.k, ek, .fp32, ew.n);
    }
    if (prof) eh.p_mm += lap(e, eh, &tq);
    return tq;
}

/// The windows' rows into eh.flat: window w's `n` rows hash `seq` at `start` and land at chunks rows `row..row+n`.
fn engramHashWindows(eh: *EngramHost, l: usize, windows: []const EngramWindow) !void {
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    for (windows) |w| {
        eh.hasher.hashes(w.seq, w.start, w.n, eh.hashes[0 .. w.n * eh.hasher.layers * cols]);
        for (0..w.n) |r| {
            for (0..k) |q| eh.flat[(w.row + r) * k + q] = eh.hashes[(r * eh.hasher.layers + l) * cols + eh.lo + q];
        }
    }
}

pub fn engramRows(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, seq: []const i32, halves: bool, post: bool) !u64 {
    const lay = e.w.layers[li];
    const ew = lay.engram_wkv orelse return error.NotAnEngramLayer;
    const c = e.c;
    const n = ch.n;
    if (post) try engramPost(e, ch);
    const li32: u16 = @intCast(li);
    const l = std.mem.indexOfScalar(u16, c.engram_layers.slice(), li32) orelse return error.NotAnEngramLayer;
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const m = n * k;
    const prof = eh.io != null;
    var tq = if (prof) pstamp(e, eh) else 0;
    // the rows read ahead (fillChunk's thread) when they cover this chunk's, else read here
    var rows: []u16 = eh.rows;
    if (l < 2 and eh.ahead_ready[l] and eh.ahead_start <= ch.start and ch.start + n <= eh.ahead_start + eh.ahead_n) {
        rows = eh.ahead_rows[l][(ch.start - eh.ahead_start) * k * t.row_w ..];
        if (ch.start + n == eh.ahead_start + eh.ahead_n) eh.ahead_ready[l] = false;
    } else {
        eh.hasher.hashes(seq, ch.start, n, eh.hashes[0 .. n * eh.hasher.layers * cols]);
        for (0..n) |r| {
            for (0..k) |j| eh.flat[r * k + j] = eh.hashes[(r * eh.hasher.layers + l) * cols + eh.lo + j];
        }
        if (eh.paio) |aio| {
            try aioGather(aio, t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s]);
            engram.decodeRows(eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], eh.rows[0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
        } else if (eh.rcache) |rc| {
            try rc.gather(eh.pool, l, t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s]);
            engram.decodeRows(eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], eh.rows[0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
        } else {
            try eh.pool.gatherDecode(t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], eh.rows[0 .. m * t.row_w]);
        }
    }
    if (m * t.row_w != n * ew.k) return error.EngramShape;
    if (prof) eh.p_rows += lap(e, eh, &tq);
    const rows_x = halves and engramPeer(e, li) != null; // the rows exchange (engramPeerLoad)
    const own_rows = if (rows_x) engramRowsAt(e, ch, ew.k, e.comm.rank) else ch.eb;
    try upload(e, own_rows, rows.ptr, m * t.row_w * 2);
    if (prof) eh.p_upload += lap(e, eh, &tq);
    if (rows_x) {
        // rows exchange: this rank's column half into ek; the peer's projection of it after the rows gather (engramSum)
        try mm(e, ch, colHalf(ew, e.comm.rank), own_rows, ew.k, ch.ek, .fp32, ew.n / 2);
    } else if (halves) {
        // engramHalves: this rank's column half into ek, the other rank's straight into this rank's block of the
        // phase-0 gather (the columns are independent: the same bits as the one GEMM)
        const r: usize = e.comm.rank;
        const h = ew.n / 2;
        try mm(e, ch, colHalf(ew, r), ch.eb, ew.k, ch.ek, .fp32, h);
        try mm(e, ch, colHalf(ew, 1 - r), ch.eb, ew.k, ch.ekg + r * n * h * 4, .fp32, h);
    } else {
        const ek = ch.engramOut(e, ew.n);
        try mm(e, ch, ew, ch.eb, ew.k, ek, .fp32, ew.n);
    }
    if (prof) eh.p_mm += lap(e, eh, &tq);
    return tq;
}

/// What engramGate finds after the exchange: 2D's sum already in ch.kv; TP2's whole gather in ch.ekg (the ranks'
/// projections, summed here); engramHalves' gathered bf16 column halves of the sum (side by side here).
pub const EngramGathered = enum { summed, whole, halves };

/// The pending MoE post into the streams (hc_post), as engramRows does first: fillSplit's early Engram rows (the
/// layer before) leave it to the Engram layer itself, right before its gate.
pub fn engramPost(e: *const Engine, ch: *Chunk) !void {
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, e.c.hidden);
        ch.pending = false;
    }
}

/// engramApply after its gather: the ranks' projections summed in rank order and rounded to bf16 (`gathered`: where
/// that sum is), then the gate into the streams (image span rows keep theirs).
pub fn engramGate(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, gathered: EngramGathered, tq: *u64) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    if (gathered != .summed) {
        if (e.world != 2) return notPorted(@src()); // Comm.sum of more ranks: acc += g[r]
        // 2D (model.py esum): this node's columns of its rank's projection; the quarters give both ranks' whole ones
        const en = if (two2d(e)) |two| two.engramWidth() else (lay.engram_wkv orelse return error.NotAnEngramLayer).n;
        if (gathered == .halves) {
            const hb = (en / 2) * 2;
            for (0..2) |q| try e.ops.copyRows(e.s, halvesSums(ch, en) + q * n * hb, hb, ch.kv + q * hb, en * 2, hb, n);
        } else try e.ops.add2Bf16(e.s, ch.ekg, ch.ekg + n * en * 4, ch.kv, n * en);
    }
    try tri_basic.engramGate(e.t, ch.h, ch.kv, lay.engram_qk, ch.h_alt, c.eps, n, c.hidden);
    swapStreams(ch, ch.h_alt);
    // image spans take no Engram contribution: their rows keep the streams they came with (engram_mask)
    const rowb = c.hc * c.hidden * 2;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, n) orelse continue;
        try e.ops.copyRows(e.s, ch.h_alt + o[0] * rowb, rowb, ch.h + o[0] * rowb, rowb, rowb, o[1] - o[0]);
    }
    if (eh.io != null) {
        eh.p_gate += lap(e, eh, tq);
        eh.p_calls += 1;
    }
}

/// fillSplit's Engram exchange on TP2 HIP: each rank sums one column half of the two ranks' projections (rank r the
/// columns [r en / 2, (r + 1) en / 2)), so a half's two gathers carry 3/4 of the bytes of the whole fp32 one: phase 0
/// n x en / 2 fp32 a rank (each rank's projection of the other's half), phase 1 n x en / 2 bf16 (each rank's half of the
/// sum). The same IEEE add of the two ranks' fp32 values in rank order and the same rounding as engramGate's add2Bf16
/// of the whole gather, so the same bits. The whole exchange's buffers: ek holds this rank's own half, ekg's first
/// n x en fp32 the phase-0 gather, the bf16 phase-1 gather after it. engramApply (fillWhole, the layer gate) keeps the
/// whole exchange.
pub fn engramHalves(e: *const Engine) bool {
    return gpu.backend == .hip and two2d(e) == null and e.world == 2;
}

pub const EngramXchg = struct { send: u64, recv: u64, count: usize, dtype: coll.DType };

/// engramHalves' gather `phase` of Engram layer li's chunk: this rank's block (in place) and the whole. Phase 0 is the
/// rows (n x K bf16 a rank) when the engine has the peer's projection (engramPeerLoad), else the projections.
pub fn engramXchg(e: *const Engine, ch: *const Chunk, li: usize, phase: u1) EngramXchg {
    const ew = e.w.layers[li].engram_wkv.?;
    const en: usize = ew.n;
    const per = ch.n * (en / 2);
    const r: u64 = e.comm.rank;
    if (phase == 0 and engramPeer(e, li) != null)
        return .{ .send = engramRowsAt(e, ch, ew.k, r), .recv = ch.ekg, .count = ch.n * ew.k, .dtype = .bf16 };
    return switch (phase) {
        0 => .{ .send = ch.ekg + r * per * 4, .recv = ch.ekg, .count = per, .dtype = .f32 },
        1 => .{ .send = halvesSums(ch, en) + r * per * 2, .recv = halvesSums(ch, en), .count = per, .dtype = .bf16 },
    };
}

/// engramHalves, after phase 0's gather ended: this rank's column half of the ranks' sum (rank 0's value + rank 1's),
/// rounded to bf16, into its block of phase 1's gather. Rows exchange: the peer's value is its projection of the peer's
/// rows, computed here with its words (the same kernel on the same bytes as the peer's own).
pub fn engramSum(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const ew = e.w.layers[li].engram_wkv.?;
    const en: usize = ew.n;
    const r: u64 = e.comm.rank;
    const per = ch.n * (en / 2);
    var other = ch.ekg + (1 - r) * per * 4;
    if (engramPeer(e, li)) |pl| {
        other = engramRowsAt(e, ch, ew.k, e.world);
        try mm(e, ch, pl, engramRowsAt(e, ch, ew.k, 1 - r), pl.k, other, .fp32, en / 2);
    }
    const out = halvesSums(ch, en) + r * per * 2;
    if (r == 0) try e.ops.add2Bf16(e.s, ch.ek, other, out, per) else try e.ops.add2Bf16(e.s, other, ch.ek, out, per);
}

/// Where engramHalves' phase-1 gather lands: in ekg past phase 0's (world * n * en / 2 fp32).
fn halvesSums(ch: *const Chunk, en: usize) u64 {
    return ch.ekg + ch.n * en * 4;
}

/// Rows exchange: rank q's rows (n x K bf16) in phase 0's space of ekg, rank after rank as the gather lays them; q =
/// world: where the peer's projection of this rank's columns goes, after them (n x en / 2 fp32; engramPeerLoad checks
/// both fit in phase 0's world * n * en / 2 fp32).
fn engramRowsAt(e: *const Engine, ch: *const Chunk, k: usize, q: usize) u64 {
    const rows = ch.n * k * 2;
    return ch.ekg + if (q < e.world) q * rows else std.mem.alignForward(usize, e.world * rows, 256);
}

/// Engram layer li's peer projection when the rows exchange runs for it (engramPeerLoad), else null.
fn engramPeer(e: *const Engine, li: usize) ?weights.Linear {
    const j = std.mem.indexOfScalar(u16, e.c.engram_layers.slice(), @intCast(li)) orelse return null;
    return if (j < e.engram_peer.len) e.engram_peer[j] else null;
}

/// engramHalves' rows exchange (model.zig, TF_DS_ENGRAM_ROWS): each rank keeps the peer's projection of its own column
/// half, gathered once here: the peer's strips of these columns, their svh and the peer's suh (and k, n, k2, plan_n), so
/// a half's phase 0 moves its n x K bf16 rows instead of n x en / 2 fp32 projections. Both ranks reach the same choice:
/// a layer whose linears differ in K or K2, has a dense copy or whose rows and projection do not fit phase 0's space
/// keeps the projections exchange.
pub fn engramPeerLoad(e: *Engine, a: *Arena) !void {
    const r: usize = e.comm.rank;
    const ne = @min(2, e.c.engram_layers.slice().len);
    for (e.c.engram_layers.slice()[0..ne], 0..) |li16, j| {
        const li: usize = li16;
        const ew = e.w.layers[li].engram_wkv orelse continue;
        const mine = colHalf(ew, 1 - r); // the peer's columns, as the peer projects this rank's rows with them
        const st = exl3_linear.strides(ew);
        const wb = std.mem.alignForward(usize, (mine.n / 128) * @as(usize, @intCast(st[1])) * 4, 256);
        const vb = std.mem.alignForward(usize, @as(usize, mine.n) * 2, 256);
        const ub = std.mem.alignForward(usize, @as(usize, ew.k) * 2, 256);
        // the headers first: k, n, k2, plan_n, dense, the block's bytes
        const Hdr = extern struct { k: u32, n: u32, k2: u32, plan_n: u32, dense: u32, bytes: u32, pad: [58]u32 = @splat(0) };
        const hb = @sizeOf(Hdr);
        const bytes = hb + wb + vb + ub;
        const hdr: Hdr = .{ .k = ew.k, .n = mine.n, .k2 = ew.k2, .plan_n = mine.plan_n, .dense = @intFromBool(ew.dense != 0), .bytes = @intCast(bytes) };
        const hbuf = try a.take(2 * hb);
        try upload(e, hbuf + r * hb, &hdr, hb);
        try e.comm.allGather(.at(.prompt_engram, li), hbuf + r * hb, hbuf, hb / 4, .u32, e.s);
        try e.s.synchronize();
        var hs: [2]Hdr = undefined;
        try gpu.copyD2H(e.d, std.mem.asBytes(&hs), hbuf);
        const ph = hs[1 - r];
        if (ph.k != hdr.k or ph.k2 != hdr.k2 or ph.n != hdr.n or ph.bytes != hdr.bytes or ph.dense != 0 or hdr.dense != 0) continue;
        // a row's rows (world x K bf16) and peer projection (en / 2 fp32) within phase 0's en fp32, the alignment's 256
        // bytes spare
        if (2 * @as(usize, ew.k) * 2 + @as(usize, ew.n) / 2 * 4 + 256 > @as(usize, ew.n) * 4) continue;
        const buf = try a.take(2 * bytes);
        const own = buf + r * bytes;
        try gpu.copyD2DAsync(e.d, e.s.handle, own, hbuf + r * hb, hb);
        try gpu.copyD2DAsync(e.d, e.s.handle, own + hb, mine.words, (mine.n / 128) * @as(usize, @intCast(st[1])) * 4);
        try gpu.copyD2DAsync(e.d, e.s.handle, own + hb + wb, mine.svh, @as(usize, mine.n) * 2);
        try gpu.copyD2DAsync(e.d, e.s.handle, own + hb + wb + vb, ew.suh, @as(usize, ew.k) * 2);
        try e.comm.allGather(.at(.prompt_engram, li), own, buf, bytes / 4, .u32, e.s);
        try e.s.synchronize();
        const peer = buf + (1 - r) * bytes;
        e.engram_peer[j] = .{ .words = peer + hb, .svh = peer + hb + wb, .suh = peer + hb + wb + vb, .k = ph.k, .n = ph.n, .k2 = ph.k2, .plan_n = ph.plan_n };
    }
}

/// Column half `half` of a linear (N a multiple of 256): its 128-column strips' words and its svh, with the whole
/// linear's decode plan (plan_n), so each column is computed exactly as by the whole.
fn colHalf(l: weights.Linear, half: usize) weights.Linear {
    const s = exl3_linear.strides(l);
    const hn = l.n / 2;
    var p = l;
    p.words = l.words + half * (hn / 128) * @as(u64, @intCast(s[1])) * 4;
    p.svh = l.svh + half * hn * 2;
    p.n = hn;
    p.plan_n = if (l.plan_n != 0) l.plan_n else l.n;
    return p;
}

/// A profile's clock after the stream drains (prompt Engram split).
fn pstamp(e: *const Engine, eh: *const EngramHost) u64 {
    e.s.synchronize() catch {};
    return @intCast(std.Io.Timestamp.now(eh.io.?, .awake).nanoseconds);
}

fn lap(e: *const Engine, eh: *const EngramHost, t: *u64) u64 {
    const now = pstamp(e, eh);
    defer t.* = now;
    return now - t.*;
}

/// A chunk's rows `ids` of table `t` by AIO (the pool's bytes, at ~0.07 s for 24,576 rows where the pool's preads take
/// ~0.5 s on one GB10): batches of a quarter of the ring's slots (two reads a row), all submitted (a submit reaps while the
/// ring is full), then waited for in order.
fn aioGather(aio: *engram_aio.Aio, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
    const per = @max(aio.slots / 4, 1);
    var batch: [64]u64 = undefined;
    var nb: usize = 0;
    var at: usize = 0;
    errdefer for (batch[0..nb]) |id| aio.wait(id) catch {};
    while (at < ids.len) : (at += per) {
        const n = @min(per, ids.len - at);
        if (nb == batch.len) return error.TooManyRows;
        batch[nb] = try aio.start(t, ids[at..][0..n], out_w[at * t.row_w ..][0 .. n * t.row_w], out_s[at * t.row_s ..][0 .. n * t.row_s]);
        nb += 1;
    }
    for (batch[0..nb], 0..) |id, i| {
        aio.wait(id) catch |err| {
            for (batch[i + 1 .. nb]) |rest| aio.wait(rest) catch {};
            nb = 0;
            return err;
        };
    }
    nb = 0;
}

/// The decoder's bounded replay at its first layer (_forward_k's `replay`, CED's prefill): the layer's attention mixes
/// (the pending MoE post fused in) and its kv-source update over every row of the chunk, then the chunk cut to its rows
/// at positions >= replay, the streams and their pre copied down (h[first:], pre[first:]). The decoder layers then run
/// on those rows with no window key before replay and this layer's update done. False: an encoder-only chunk (no
/// row at or past replay), which ends here.
pub fn replayCut(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, replay: usize, host_pos: []i64) !bool {
    try attnMixes(e, ch, li);
    if (e.w.layers[li].comp_wkv == null) return error.NoKvSource;
    try kvSourceUpdate(e, ch, cs, sh, li);
    const first = @max(ch.start, replay) - ch.start;
    if (first >= ch.n) return false;
    if (first == 0) return true;
    // host_pos must be the slice begin() wrote for this chunk: its rows' positions from ch.start on
    if (host_pos.len < ch.n or host_pos[0] != @as(i64, @intCast(ch.start))) return error.ReplayPositionsMismatch;
    const c = e.c;
    const n = ch.n - first;
    const row_h = c.hc * c.hidden * 2;
    try e.ops.copyRows(e.s, ch.h + first * row_h, row_h, ch.h_alt, row_h, row_h, n);
    std.mem.swap(u64, &ch.h, &ch.h_alt);
    const row_p = c.hc * 4;
    try e.ops.copyRows(e.s, ch.pre + first * row_p, row_p, ch.pre_f, row_p, row_p, n);
    std.mem.swap(u64, &ch.pre, &ch.pre_f);
    ch.start += first;
    ch.n = n;
    if (prompt_batch) {
        // the trimmed rows' base vectors (a batched chunk reads them at its rows' indices)
        ch.rows.trim(first);
        try uploadRowBases(e, ch);
    }
    // pos[first:] uploaded to the aligned pos0: a view first * 8 bytes in is 8 bytes off 16 when first is odd
    try upload(e, ch.pos0, host_pos[first..].ptr, n * 8);
    ch.pos = ch.pos0;
    return true;
}

/// DSpark tap j (_forward_k at a tap layer): a pending MoE gather posted into the streams first (hc_post, not fused),
/// then h.to(fp32).mean(1).to(bf16) into tap j's rows.
pub fn tap(e: *const Engine, ch: *Chunk, j: usize) !void {
    const c = e.c;
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, c.hidden);
        ch.pending = false;
    }
    try e.exact.hcMean4(e.s, ch.h, ch.taps + j * ch.cap * c.hidden * 2, c.hidden, ch.n, c.hidden);
}

/// Tap j's rows (bf16 [n, D]).
pub fn tapRows(e: *const Engine, ch: *const Chunk, j: usize) u64 {
    return ch.taps + j * ch.cap * e.c.hidden * 2;
}

/// Rows [r0, r0 + rows) of the chunk through the head (teacher-forced: each row's next-token logits), as a round's
/// head runs them (rows <= 16): collapse_norm into ch.x, this rank's columns into out_l, gathered into out_g
/// ([world, rows, columns]). A pending MoE gather is posted first, as head does. For TF_DS_WINDOW_LOGITS (model.zig).
pub fn windowLogits(e: *const Engine, ch: *Chunk, r0: usize, rows: usize, out_l: u64, out_g: u64) !void {
    const c = e.c;
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, c.hidden);
        ch.pending = false;
    }
    const hl = e.w.head;
    try tri_basic.collapseNorm(e.t, ch.h + r0 * c.hc * c.hidden * 2, ch.pre + r0 * c.hc * 4, e.w.norm, ch.x, c.eps, rows, c.hidden);
    try mmRows(e, ch, rows, hl, ch.x, c.hidden, out_l, .fp32, hl.n);
    try e.comm.allGather(.at(.prompt_head, e.w.layers.len + 1), out_l, out_g, rows * hl.n, .f32, e.s);
}

/// The head on the chunk's last row (_forward_k without all_logits): the pending MoE post, collapse_norm of the row with
/// its pre, the head's columns (one row through the head's own group, fp32) and their gather: head_g holds the
/// prompt's logits, the ranks' columns in rank order.
pub fn head(e: *const Engine, ch: *Chunk) !void {
    return headAt(e, ch, ch.n - 1);
}

/// The head of one row (a merged pass heads each sequence's last row).
pub fn headAt(e: *const Engine, ch: *Chunk, row: usize) !void {
    const c = e.c;
    const n = ch.n;
    if (row >= n) return error.BadChunk;
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, n, c.hidden);
        ch.pending = false;
    }
    const last_h = ch.h + row * c.hc * c.hidden * 2;
    const last_pre = ch.pre + row * c.hc * 4;
    try tri_basic.collapseNorm(e.t, last_h, last_pre, e.w.norm, ch.head_x, c.eps, 1, c.hidden);
    const hl = e.w.head;
    try mmRows(e, ch, 1, hl, ch.head_x, c.hidden, ch.headOut(e), .fp32, hl.n);
    if (two2d(e)) |t| return t.quarters(e, ch.head_l, ch.head_g, 1, t.hw, 4); // 2D: the vocabulary quarters, TP2's layout
    try e.comm.allGather(.at(.prompt_head, e.w.layers.len), ch.headOut(e), ch.head_g, hl.n, .f32, e.s);
}

/// A layer's end: the MoE's gather is pending (the next layer's attention mixes post it) and the FFN's pre_out is the
/// next layer's pre (_forward_k's `pre, pre_f = pre_f, pre`).
pub fn endLayer(ch: *Chunk) void {
    ch.pending = true;
    std.mem.swap(u64, &ch.pre, &ch.pre_f);
}

/// A test-only layer trace (the merge gate): after every layer, one row's streams (bf16 [hc, D]) are copied to host.
pub const Trace = struct { row: usize, buf: []u16, at: usize = 0, pre: []f32 = &.{}, post: []f32 = &.{}, comb: []f32 = &.{}, s_at: usize = 0 };
/// A test-only one-layer attention output trace (the merge gate): row `row` of layer `layer`'s fp32 partial.
pub const StageAttn = struct { layer: usize, row: usize, out: []f32 };
pub var stage_attn: ?*StageAttn = null;
pub const StageGm = struct { layer: usize, row: usize, out: []f32 };
pub var stage_gm: ?*StageGm = null;
pub fn stageGm(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_gm orelse return;
    if (li != s.layer) return;
    const d = e.c.hidden;
    if (s.out.len < e.world * d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    for (0..e.world) |q| try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.out[q * d ..][0..d]), ch.gm + (q * ch.n + s.row) * d * 4);
    try e.s.synchronize();
}

pub const EmbSnap = struct { row: usize, h: []u16, pre: []f32, id: []i64 };
pub var emb_snap: ?*EmbSnap = null;
pub fn embSnap(e: *const Engine, ch: *const Chunk) !void {
    const s = emb_snap orelse return;
    const hc = e.c.hc;
    const d = e.c.hidden;
    if (s.h.len < hc * d or s.pre.len < hc or s.id.len < 1) return error.TraceFull;
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.h[0 .. hc * d]), ch.h + s.row * hc * d * 2);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.pre[0..hc]), ch.pre + s.row * hc * 4);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.id[0..1]), ch.ids + s.row * 8);
    try e.s.synchronize();
}

pub const HcSnap = struct {
    layer: usize,
    row: usize,
    h: []u16,
    pre: []f32,
    part: []f32,
    x: []u16,
    prea: []f32,
    post: []f32,
    comb: []f32,
};
pub var hc_snap: ?*HcSnap = null;
pub fn hcSnapBefore(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = hc_snap orelse return;
    if (li != s.layer) return;
    const hc = e.c.hc;
    const d = e.c.hidden;
    const nb = tri_basic.hc_blocks * 32;
    if (s.h.len < hc * d or s.pre.len < hc or s.part.len < nb) return error.TraceFull;
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.h[0 .. hc * d]), ch.h + s.row * hc * d * 2);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.pre[0..hc]), ch.pre + s.row * hc * 4);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.part[0..nb]), ch.part + s.row * nb * 4);
    try e.s.synchronize();
}
pub fn hcSnapAfter(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = hc_snap orelse return;
    if (li != s.layer) return;
    const hc = e.c.hc;
    const d = e.c.hidden;
    if (s.x.len < d or s.prea.len < hc or s.post.len < hc or s.comb.len < hc * hc) return error.TraceFull;
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.x[0..d]), ch.x + s.row * d * 2);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.prea[0..hc]), ch.pre_a + s.row * hc * 4);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.post[0..hc]), ch.post + s.row * hc * 4);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.comb[0..hc * hc]), ch.comb + s.row * hc * hc * 4);
    try e.s.synchronize();
}

pub const StagePre = struct { layer: usize, row: usize, h: []u16, pre: []f32 };
pub var stage_pre: ?*StagePre = null;
pub fn stagePre(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_pre orelse return;
    if (li != s.layer) return;
    const hc = e.c.hc;
    const d = e.c.hidden;
    if (s.h.len < hc * d or s.pre.len < hc) return error.TraceFull;
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.h[0 .. hc * d]), ch.h + s.row * hc * d * 2);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.pre[0..hc]), ch.pre + s.row * hc * 4);
    try e.s.synchronize();
}

pub const StageX = struct { layer: usize, row: usize, out: []u16 };
pub var stage_x: ?*StageX = null;
pub fn stageX(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_x orelse return;
    if (li != s.layer) return;
    const d = e.c.hidden;
    if (s.out.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.out[0..d]), ch.x + s.row * d * 2);
    try e.s.synchronize();
}

pub const StageRoute = struct { layer: usize, row: usize, pick: []i32, wts: []f32 };
pub var stage_route: ?*StageRoute = null;
pub fn stageRoute(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_route orelse return;
    if (li != s.layer) return;
    const sl = e.slots();
    if (s.pick.len < sl or s.wts.len < sl) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.pick[0..sl]), ch.pick + s.row * sl * 4);
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.wts[0..sl]), ch.wts + s.row * sl * 4);
    try e.s.synchronize();
}

pub const StageState = struct { layer: usize, row: usize, pre: []f32, prea: []f32, post: []f32, comb: []f32, part: []f32, pre19: []f32, post19: []f32, post19_done: bool = false, state_done: bool = false };
pub var stage_state: ?*StageState = null;
pub fn stageState(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_state orelse return;
    const hc = e.c.hc;
    if (li == s.layer) {
        if (s.state_done) return;
        s.state_done = true;
        if (s.pre.len < hc or s.prea.len < hc or s.post.len < hc or s.comb.len < hc * hc) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
        try e.s.synchronize();
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.pre[0..hc]), ch.pre + s.row * hc * 4);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.prea[0..hc]), ch.pre_a + s.row * hc * 4);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.post[0..hc]), ch.post + s.row * hc * 4);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.comb[0..hc * hc]), ch.comb + s.row * hc * hc * 4);
        if (s.part.len >= tri_basic.hc_blocks * 32) try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.part[0 .. tri_basic.hc_blocks * 32]), ch.part + s.row * tri_basic.hc_blocks * 32 * 4);
        try e.s.synchronize();
    } else if (s.layer > 0 and li == s.layer - 1) {
        if (s.pre19.len < hc) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
        try e.s.synchronize();
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.pre19[0..hc]), ch.pre_f + s.row * hc * 4);
        if (!s.post19_done and s.post19.len >= hc) {
            try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.post19[0..hc]), ch.post + s.row * hc * 4);
            s.post19_done = true;
        }
        try e.s.synchronize();
    }
}

pub const Stage19 = struct { layer: usize, row: usize, moe19: []f32, h20: []u16, hpost: []u16 };
pub var stage19: ?*Stage19 = null;
pub fn stageMoe19(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage19 orelse return;
    if (li != s.layer) return;
    const d = e.c.hidden;
    if (s.moe19.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.moe19[0..d]), ch.moeOut(e) + s.row * d * 4);
    try e.s.synchronize();
}
pub fn stageH20(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage19 orelse return;
    if (li != s.layer + 1) return;
    const d = e.c.hidden;
    if (s.h20.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.h20[0..d]), ch.h + s.row * e.c.hc * d * 2);
    try e.s.synchronize();
}
pub fn stageHpost(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage19 orelse return;
    if (li != s.layer + 1) return;
    const d = e.c.hidden;
    if (s.hpost.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.hpost[0..d]), ch.h + s.row * e.c.hc * d * 2); // ffnMixes swapped
    try e.s.synchronize();
}

pub const StageFfn = struct { layer: usize, row: usize, x: []u16, moe: []f32 };
pub var stage_ffn: ?*StageFfn = null;
pub fn stageFfnX(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_ffn orelse return;
    if (s.layer != li) return;
    const d = e.c.hidden;
    if (s.x.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.x[0..d]), ch.x + s.row * d * 2);
    try e.s.synchronize();
}
pub fn stageFfnMoe(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_ffn orelse return;
    if (s.layer != li) return;
    const d = e.c.hidden;
    if (s.moe.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.moe[0..d]), ch.moeOut(e) + s.row * d * 4);
    try e.s.synchronize();
}

pub const StageGather = struct { layer: usize, row: usize, out: []f32 };
pub var stage_gather: ?*StageGather = null;
pub fn stageGather(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_gather orelse return;
    if (s.layer != li) return;
    const d = e.c.hidden;
    if (s.out.len < e.world * d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    for (0..e.world) |q| try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.out[q * d ..][0..d]), ch.ga + (q * ch.n + s.row) * d * 4);
    try e.s.synchronize();
}

pub fn stageAttn(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const s = stage_attn orelse return;
    if (s.layer != li) return;
    const d = e.c.hidden;
    if (s.out.len < d) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize();
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(s.out[0..d]), ch.attnOut(e) + s.row * d * 4);
    try e.s.synchronize();
}
pub var trace: ?*Trace = null;
pub fn traceStep(e: *const Engine, ch: *const Chunk) !void {
    const t = trace orelse return;
    const stride = e.c.hc * e.c.hidden;
    if (t.at + stride > t.buf.len) {
        std.debug.print("TraceFull {s}\n", .{@src().fn_name});
        return error.TraceFull;
    }
    try e.s.synchronize(); // the copy below is on the blocking stream: order it after the kernels
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(t.buf[t.at..][0..stride]), ch.h + t.row * stride * 2);
    const hc = e.c.hc;
    const step = t.s_at;
    if (t.pre.len >= (step + 1) * hc and t.post.len >= (step + 1) * hc and t.comb.len >= (step + 1) * hc * hc) {
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(t.pre[step * hc ..][0..hc]), ch.pre + t.row * hc * 4);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(t.post[step * hc ..][0..hc]), ch.post + t.row * hc * 4);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(t.comb[step * hc * hc ..][0 .. hc * hc]), ch.comb + t.row * hc * hc * 4);
        t.s_at += 1;
    }
    try e.s.synchronize();
    t.at += stride;
}

test "hd ** -0.5 as the served build passes it" {
    try std.testing.expectEqual(@as(u32, 0x3d3504f3), @as(u32, @bitCast(scale(512))));
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}
