//! Pure request-body parser and fail-closed validator for MongrelKV requests
//! (`mongrel_kv_page`, `mongrel_kv_pos_offset`, `mongrel_kv_system_prompt_sha256`,
//! `mongrel_kv_base_fingerprint`, inline opt-in, and system-prompt provenance binding).
//! GPU-free so every validation rule runs hermetically in `zig build test-mongrelkv`.

const std = @import("std");
const security = @import("security.zig");
const page_mod = @import("page.zig");

pub const LaunchConfig = struct {
    arena: std.heap.ArenaAllocator,
    allowed_dirs: []const []const u8 = &.{},
    hmac_key: ?[]u8 = null,
    expected_system_prompt_sha256: ?[]const u8 = null,
    expected_base_fingerprint: ?[]const u8 = null,
    allow_inline_pages: bool = false,
    max_inline_bytes: usize = security.MAX_PAGE_BYTES,
    /// Opt-in immutable path cache (`false` by default). When `false`, disk pages use the
    /// TOCTOU-safe stat-verified hydrated-first fast path (`O_NOFOLLOW` + `(dev, ino, size, mtime, ctime)`)
    /// falling back to fresh disk read + SHA-256/CRC32 on stat change or hydrated miss.
    /// Enable ONLY for content-addressed or strictly immutable page stores, and call
    /// `RequestCache.invalidateImmutableCache()` on rotation.
    immutable_page_cache: bool = false,
    /// Opt-in escape hatch (`false` by default) that bypasses the stat-verified path-metadata
    /// fast path and forces a full confined disk re-read + SHA-256/CRC32 re-hash on every hit.
    /// Also enabled via `NANO_MONGREL_KV_STRICT_DISK_REVERIFY` / `MONGRELKV_STRICT_DISK_REVERIFY`.
    strict_disk_reverify: bool = false,
    /// Optional pre-loaded `mindfall_base_fingerprint.json` so request validation never re-reads it per turn.
    cached_base_fingerprint: ?security.CachedBaseFingerprint = null,

    pub fn deinit(self: *LaunchConfig) void {
        if (self.hmac_key) |k| std.crypto.secureZero(u8, k);
        self.arena.deinit();
    }
};

fn envFlagTruthy(name: [*:0]const u8) bool {
    const ptr = std.c.getenv(name) orelse return false;
    const raw = std.mem.trim(u8, std.mem.span(ptr), " \t\r\n");
    return std.ascii.eqlIgnoreCase(raw, "1") or
        std.ascii.eqlIgnoreCase(raw, "true") or
        std.ascii.eqlIgnoreCase(raw, "yes") or
        std.ascii.eqlIgnoreCase(raw, "on");
}

pub fn effectiveStrictDiskReverify(launch_cfg: ?*const LaunchConfig) bool {
    if (launch_cfg) |lc| {
        if (lc.strict_disk_reverify) return true;
    }
    return envFlagTruthy("NANO_MONGREL_KV_STRICT_DISK_REVERIFY") or
        envFlagTruthy("MONGRELKV_STRICT_DISK_REVERIFY");
}

/// Optional callback passed by the GPU hydration layer so `admitDirectWithProbe` can verify
/// whether a stat-matched page is already resident in the hydrated cache BEFORE reading the
/// page blob from disk.
pub const HydratedResidencyProbe = struct {
    ctx: *const anyopaque,
    is_resident_fn: *const fn (
        ctx: *const anyopaque,
        summary: *const VerifiedPageSummary,
        pos_offset: u32,
        delta_pos: i64,
        isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8,
        policy_digest: [32]u8,
    ) bool,
};

const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *SpinLock) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.state.store(0, .release);
    }
};

pub const VerifiedPageSummary = struct {
    page_sha256: [64]u8,
    page_crc32: u32,
    has_manifest: bool = false,
    captured_token_origin: u32 = 0,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    meta: page_mod.PageMetadata,

    pub fn deinit(self: *VerifiedPageSummary) void {
        self.meta.deinit();
    }

    pub fn clone(self: *const VerifiedPageSummary, allocator: std.mem.Allocator) error{OutOfMemory}!VerifiedPageSummary {
        return .{
            .page_sha256 = self.page_sha256,
            .page_crc32 = self.page_crc32,
            .has_manifest = self.has_manifest,
            .captured_token_origin = self.captured_token_origin,
            .system_prompt_sha256 = self.system_prompt_sha256,
            .vo_basis_sha256 = self.vo_basis_sha256,
            .is_oscar_rv_folded = self.is_oscar_rv_folded,
            .meta = try self.meta.clone(allocator),
        };
    }

    pub fn estimatedBytes(self: *const VerifiedPageSummary) usize {
        return @sizeOf(VerifiedPageSummary) + self.meta.estimatedBytes();
    }
};

/// Bounded LRU cache for MongrelKV request admission (Issue 6):
/// 1. `base_fingerprint` cache: reads `mindfall_base_fingerprint.json` once per `model_dir`.
/// 2. TOCTOU-safe digest cache (always on): keyed by fresh disk/inline `(page_sha256, page_crc32,
///    manifest_sha256, raw_sha256, policy_digest)` so warm requests skip manifest JSON parsing,
///    HMAC-SHA256 re-verification, and wire metadata re-parsing while still detecting in-place edits.
/// 3. Opt-in immutable path cache (`LaunchConfig.immutable_page_cache == true`, default `false`):
///    keyed by `(tenant_id, page_path, policy_digest, generation)` to skip disk I/O on immutable stores.
pub const RequestCache = struct {
    pub const default_max_digest_entries: usize = 512;
    pub const default_max_digest_bytes: usize = 64 * 1024 * 1024;
    pub const default_max_immutable_entries: usize = 256;
    pub const default_max_immutable_bytes: usize = 64 * 1024 * 1024;
    pub const default_max_path_meta_entries: usize = 1024;
    pub const default_max_path_meta_bytes: usize = 16 * 1024 * 1024;

    pub const Config = struct {
        max_digest_entries: usize = default_max_digest_entries,
        max_digest_bytes: usize = default_max_digest_bytes,
        max_immutable_entries: usize = default_max_immutable_entries,
        max_immutable_bytes: usize = default_max_immutable_bytes,
        max_path_meta_entries: usize = default_max_path_meta_entries,
        max_path_meta_bytes: usize = default_max_path_meta_bytes,
    };

    pub const Stats = struct {
        base_fp_disk_reads: u64 = 0,
        base_fp_cache_hits: u64 = 0,
        digest_cache_hits: u64 = 0,
        digest_cache_misses: u64 = 0,
        immutable_cache_hits: u64 = 0,
        immutable_cache_misses: u64 = 0,
        stat_path_hits: u64 = 0,
        stat_path_misses: u64 = 0,
        stat_path_stale_evictions: u64 = 0,
        disk_bundle_reads: u64 = 0,
        path_meta_entries: usize = 0,
        metadata_parses: u64 = 0,
    };

    const BaseFpEntry = struct {
        dir: []u8,
        fp: security.CachedBaseFingerprint,
    };

    const DigestKey = struct {
        page_sha256: [64]u8,
        page_crc32: u32,
        has_manifest: bool,
        manifest_sha256: [64]u8,
        has_raw: bool,
        raw_sha256: [64]u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,

        fn eql(a: DigestKey, b: DigestKey) bool {
            return a.page_crc32 == b.page_crc32 and
                a.has_manifest == b.has_manifest and
                a.has_raw == b.has_raw and
                a.strict_bolt_geometry == b.strict_bolt_geometry and
                std.mem.eql(u8, &a.page_sha256, &b.page_sha256) and
                std.mem.eql(u8, &a.manifest_sha256, &b.manifest_sha256) and
                std.mem.eql(u8, &a.raw_sha256, &b.raw_sha256) and
                std.mem.eql(u8, &a.policy_digest, &b.policy_digest);
        }
    };

    const DigestEntry = struct {
        key: DigestKey,
        summary: VerifiedPageSummary,
        bytes_used: usize,
    };

    const ImmutableEntry = struct {
        tenant_id: []u8,
        page_path: []u8,
        policy_digest: [32]u8,
        generation: u64,
        strict_bolt_geometry: bool,
        summary: VerifiedPageSummary,
        bytes_used: usize,
    };

    /// Lightweight stat-verified path-metadata entry (stores ONLY file stat identities +
    /// verified summary metadata; NEVER retains raw page blobs).
    const PathMetaEntry = struct {
        tenant_id: []u8,
        page_path: []u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,
        bundle_id: security.BundleStatIdentity,
        summary: VerifiedPageSummary,
        bytes_used: usize,
    };

    const PathMetaLookup = union(enum) {
        hit: VerifiedPageSummary,
        stale_evicted,
        miss,
    };

    allocator: std.mem.Allocator,
    cfg: Config,
    mu: SpinLock = .{},
    base_fps: std.ArrayList(BaseFpEntry) = .empty,
    digest_lru: std.ArrayList(DigestEntry) = .empty,
    digest_bytes: usize = 0,
    immutable_lru: std.ArrayList(ImmutableEntry) = .empty,
    immutable_bytes: usize = 0,
    immutable_generation: u64 = 1,
    path_meta_lru: std.ArrayList(PathMetaEntry) = .empty,
    path_meta_bytes: usize = 0,
    stats: Stats = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: Config) RequestCache {
        return .{ .allocator = allocator, .cfg = cfg };
    }

    pub fn deinit(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.base_fps.items) |e| self.allocator.free(e.dir);
        self.base_fps.deinit(self.allocator);
        for (self.digest_lru.items) |*e| e.summary.deinit();
        self.digest_lru.deinit(self.allocator);
        for (self.immutable_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.immutable_lru.deinit(self.allocator);
        for (self.path_meta_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.deinit(self.allocator);
        self.digest_bytes = 0;
        self.immutable_bytes = 0;
        self.path_meta_bytes = 0;
    }

    pub fn snapshotStats(self: *RequestCache) Stats {
        self.mu.lock();
        defer self.mu.unlock();
        var s = self.stats;
        s.path_meta_entries = self.path_meta_lru.items.len;
        return s;
    }

    pub fn invalidatePathMetaCache(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.clearRetainingCapacity();
        self.path_meta_bytes = 0;
    }

    pub fn invalidatePathMetaForTenant(self: *RequestCache, tenant_id: []const u8) void {
        self.mu.lock();
        defer self.mu.unlock();
        var i: usize = 0;
        while (i < self.path_meta_lru.items.len) {
            if (std.mem.eql(u8, self.path_meta_lru.items[i].tenant_id, tenant_id)) {
                var old = self.path_meta_lru.orderedRemove(i);
                self.path_meta_bytes -|= old.bytes_used;
                self.allocator.free(old.tenant_id);
                self.allocator.free(old.page_path);
                old.summary.deinit();
            } else {
                i += 1;
            }
        }
    }

    pub fn invalidatePathMetaForPath(self: *RequestCache, page_path: []const u8) void {
        self.mu.lock();
        defer self.mu.unlock();
        var i: usize = 0;
        while (i < self.path_meta_lru.items.len) {
            if (std.mem.eql(u8, self.path_meta_lru.items[i].page_path, page_path)) {
                var old = self.path_meta_lru.orderedRemove(i);
                self.path_meta_bytes -|= old.bytes_used;
                self.allocator.free(old.tenant_id);
                self.allocator.free(old.page_path);
                old.summary.deinit();
            } else {
                i += 1;
            }
        }
    }

    pub fn invalidateImmutableCache(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.immutable_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.immutable_lru.clearRetainingCapacity();
        self.immutable_bytes = 0;
        self.immutable_generation +%= 1;
        for (self.path_meta_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.clearRetainingCapacity();
        self.path_meta_bytes = 0;
    }

    pub fn invalidateAll(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.base_fps.items) |e| self.allocator.free(e.dir);
        self.base_fps.clearRetainingCapacity();
        for (self.digest_lru.items) |*e| e.summary.deinit();
        self.digest_lru.clearRetainingCapacity();
        self.digest_bytes = 0;
        for (self.immutable_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.immutable_lru.clearRetainingCapacity();
        self.immutable_bytes = 0;
        self.immutable_generation +%= 1;
        for (self.path_meta_lru.items) |*e| {
            self.allocator.free(e.tenant_id);
            self.allocator.free(e.page_path);
            e.summary.deinit();
        }
        self.path_meta_lru.clearRetainingCapacity();
        self.path_meta_bytes = 0;
    }

    fn lookupPathMetaStatVerified(
        self: *RequestCache,
        out_alloc: std.mem.Allocator,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,
        current_bundle_id: security.BundleStatIdentity,
    ) error{OutOfMemory}!PathMetaLookup {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items, 0..) |*e, idx| {
            if (e.strict_bolt_geometry == strict_bolt_geometry and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                if (e.bundle_id.eql(current_bundle_id)) {
                    const cloned = try e.summary.clone(out_alloc);
                    if (idx + 1 < self.path_meta_lru.items.len) {
                        const hit = self.path_meta_lru.orderedRemove(idx);
                        self.path_meta_lru.appendAssumeCapacity(hit);
                    }
                    return .{ .hit = cloned };
                }
                // Stat mismatch (including same-size overwrite + restored mtime where ctime changes):
                // evict stale entry fail-closed immediately.
                var stale = self.path_meta_lru.orderedRemove(idx);
                self.path_meta_bytes -|= stale.bytes_used;
                self.allocator.free(stale.tenant_id);
                self.allocator.free(stale.page_path);
                stale.summary.deinit();
                self.stats.stat_path_stale_evictions += 1;
                return .stale_evicted;
            }
        }
        self.stats.stat_path_misses += 1;
        return .miss;
    }

    fn evictPathMeta(
        self: *RequestCache,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,
    ) void {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.path_meta_lru.items, 0..) |*e, idx| {
            if (e.strict_bolt_geometry == strict_bolt_geometry and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                var old = self.path_meta_lru.orderedRemove(idx);
                self.path_meta_bytes -|= old.bytes_used;
                self.allocator.free(old.tenant_id);
                self.allocator.free(old.page_path);
                old.summary.deinit();
                return;
            }
        }
    }

    fn putPathMeta(
        self: *RequestCache,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,
        bundle_id: security.BundleStatIdentity,
        summary: *const VerifiedPageSummary,
    ) void {
        if (self.cfg.max_path_meta_entries == 0 or self.cfg.max_path_meta_bytes == 0) return;
        const entry_bytes = @sizeOf(PathMetaEntry) + tenant_id.len + page_path.len + summary.estimatedBytes();
        if (entry_bytes > self.cfg.max_path_meta_bytes) return;

        self.mu.lock();
        defer self.mu.unlock();

        for (self.path_meta_lru.items, 0..) |*e, idx| {
            if (e.strict_bolt_geometry == strict_bolt_geometry and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                var old = self.path_meta_lru.orderedRemove(idx);
                self.path_meta_bytes -|= old.bytes_used;
                self.allocator.free(old.tenant_id);
                self.allocator.free(old.page_path);
                old.summary.deinit();
                break;
            }
        }

        const tcopy = self.allocator.dupe(u8, tenant_id) catch return;
        const pcopy = self.allocator.dupe(u8, page_path) catch {
            self.allocator.free(tcopy);
            return;
        };
        const cloned = summary.clone(self.allocator) catch {
            self.allocator.free(tcopy);
            self.allocator.free(pcopy);
            return;
        };

        while (self.path_meta_lru.items.len >= self.cfg.max_path_meta_entries or
            (self.path_meta_bytes + entry_bytes > self.cfg.max_path_meta_bytes and self.path_meta_lru.items.len > 0))
        {
            var old = self.path_meta_lru.orderedRemove(0);
            self.path_meta_bytes -|= old.bytes_used;
            self.allocator.free(old.tenant_id);
            self.allocator.free(old.page_path);
            old.summary.deinit();
        }
        self.path_meta_lru.append(self.allocator, .{
            .tenant_id = tcopy,
            .page_path = pcopy,
            .policy_digest = policy_digest,
            .strict_bolt_geometry = strict_bolt_geometry,
            .bundle_id = bundle_id,
            .summary = cloned,
            .bytes_used = entry_bytes,
        }) catch {
            var c = cloned;
            c.deinit();
            self.allocator.free(tcopy);
            self.allocator.free(pcopy);
            return;
        };
        self.path_meta_bytes += entry_bytes;
    }

    fn recordStatPathHit(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.stats.stat_path_hits += 1;
    }

    fn recordStatPathMiss(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.stats.stat_path_misses += 1;
    }

    fn recordDiskBundleRead(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.stats.disk_bundle_reads += 1;
    }

    pub fn getOrLoadBaseFingerprint(
        self: *RequestCache,
        scratch_alloc: std.mem.Allocator,
        model_dir: []const u8,
    ) security.SecurityError!security.CachedBaseFingerprint {
        self.mu.lock();
        for (self.base_fps.items) |e| {
            if (std.mem.eql(u8, e.dir, model_dir)) {
                self.stats.base_fp_cache_hits += 1;
                const fp = e.fp;
                self.mu.unlock();
                return fp;
            }
        }
        self.mu.unlock();

        // Disk read outside lock.
        const loaded = try security.readBaseFingerprintCached(scratch_alloc, model_dir);

        self.mu.lock();
        defer self.mu.unlock();
        self.stats.base_fp_disk_reads += 1;
        for (self.base_fps.items) |e| {
            if (std.mem.eql(u8, e.dir, model_dir)) return e.fp;
        }
        if (self.base_fps.items.len >= 64) {
            const oldest = self.base_fps.orderedRemove(0);
            self.allocator.free(oldest.dir);
        }
        const dir_copy = self.allocator.dupe(u8, model_dir) catch return error.OutOfMemory;
        errdefer self.allocator.free(dir_copy);
        self.base_fps.append(self.allocator, .{ .dir = dir_copy, .fp = loaded }) catch return error.OutOfMemory;
        return loaded;
    }

    fn lookupDigest(
        self: *RequestCache,
        out_alloc: std.mem.Allocator,
        key: DigestKey,
    ) error{OutOfMemory}!?VerifiedPageSummary {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.digest_lru.items, 0..) |*e, idx| {
            if (e.key.eql(key)) {
                const cloned = try e.summary.clone(out_alloc);
                if (idx + 1 < self.digest_lru.items.len) {
                    const hit = self.digest_lru.orderedRemove(idx);
                    self.digest_lru.appendAssumeCapacity(hit);
                }
                self.stats.digest_cache_hits += 1;
                return cloned;
            }
        }
        self.stats.digest_cache_misses += 1;
        return null;
    }

    fn putDigest(self: *RequestCache, key: DigestKey, summary: *const VerifiedPageSummary) void {
        if (self.cfg.max_digest_entries == 0 or self.cfg.max_digest_bytes == 0) return;
        const entry_bytes = @sizeOf(DigestEntry) + summary.estimatedBytes();
        if (entry_bytes > self.cfg.max_digest_bytes) return;

        self.mu.lock();
        defer self.mu.unlock();

        for (self.digest_lru.items, 0..) |*e, idx| {
            if (e.key.eql(key)) {
                const existing = self.digest_lru.orderedRemove(idx);
                self.digest_lru.appendAssumeCapacity(existing);
                return;
            }
        }

        const cloned = summary.clone(self.allocator) catch return;
        while (self.digest_lru.items.len >= self.cfg.max_digest_entries or
            (self.digest_bytes + entry_bytes > self.cfg.max_digest_bytes and self.digest_lru.items.len > 0))
        {
            var old = self.digest_lru.orderedRemove(0);
            self.digest_bytes -|= old.bytes_used;
            old.summary.deinit();
        }
        self.digest_lru.append(self.allocator, .{
            .key = key,
            .summary = cloned,
            .bytes_used = entry_bytes,
        }) catch {
            var c = cloned;
            c.deinit();
            return;
        };
        self.digest_bytes += entry_bytes;
    }

    fn lookupImmutable(
        self: *RequestCache,
        out_alloc: std.mem.Allocator,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,
    ) error{OutOfMemory}!?VerifiedPageSummary {
        self.mu.lock();
        defer self.mu.unlock();
        const gen = self.immutable_generation;
        for (self.immutable_lru.items, 0..) |*e, idx| {
            if (e.generation == gen and
                e.strict_bolt_geometry == strict_bolt_geometry and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                const cloned = try e.summary.clone(out_alloc);
                if (idx + 1 < self.immutable_lru.items.len) {
                    const hit = self.immutable_lru.orderedRemove(idx);
                    self.immutable_lru.appendAssumeCapacity(hit);
                }
                self.stats.immutable_cache_hits += 1;
                return cloned;
            }
        }
        self.stats.immutable_cache_misses += 1;
        return null;
    }

    fn putImmutable(
        self: *RequestCache,
        tenant_id: []const u8,
        page_path: []const u8,
        policy_digest: [32]u8,
        strict_bolt_geometry: bool,
        summary: *const VerifiedPageSummary,
    ) void {
        if (self.cfg.max_immutable_entries == 0 or self.cfg.max_immutable_bytes == 0) return;
        const entry_bytes = @sizeOf(ImmutableEntry) + tenant_id.len + page_path.len + summary.estimatedBytes();
        if (entry_bytes > self.cfg.max_immutable_bytes) return;

        self.mu.lock();
        defer self.mu.unlock();
        const gen = self.immutable_generation;

        for (self.immutable_lru.items, 0..) |*e, idx| {
            if (e.generation == gen and
                e.strict_bolt_geometry == strict_bolt_geometry and
                std.mem.eql(u8, &e.policy_digest, &policy_digest) and
                std.mem.eql(u8, e.tenant_id, tenant_id) and
                std.mem.eql(u8, e.page_path, page_path))
            {
                const existing = self.immutable_lru.orderedRemove(idx);
                self.immutable_lru.appendAssumeCapacity(existing);
                return;
            }
        }

        const tcopy = self.allocator.dupe(u8, tenant_id) catch return;
        const pcopy = self.allocator.dupe(u8, page_path) catch {
            self.allocator.free(tcopy);
            return;
        };
        const cloned = summary.clone(self.allocator) catch {
            self.allocator.free(tcopy);
            self.allocator.free(pcopy);
            return;
        };

        while (self.immutable_lru.items.len >= self.cfg.max_immutable_entries or
            (self.immutable_bytes + entry_bytes > self.cfg.max_immutable_bytes and self.immutable_lru.items.len > 0))
        {
            var old = self.immutable_lru.orderedRemove(0);
            self.immutable_bytes -|= old.bytes_used;
            self.allocator.free(old.tenant_id);
            self.allocator.free(old.page_path);
            old.summary.deinit();
        }
        self.immutable_lru.append(self.allocator, .{
            .tenant_id = tcopy,
            .page_path = pcopy,
            .policy_digest = policy_digest,
            .generation = gen,
            .strict_bolt_geometry = strict_bolt_geometry,
            .summary = cloned,
            .bytes_used = entry_bytes,
        }) catch {
            var c = cloned;
            c.deinit();
            self.allocator.free(tcopy);
            self.allocator.free(pcopy);
            return;
        };
        self.immutable_bytes += entry_bytes;
    }

    fn noteMetadataParse(self: *RequestCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.stats.metadata_parses += 1;
    }
};

/// Result of zero-dequant request admission (`admitDirect`): carries verified provenance,
/// compact `PageMetadata`, normative isolation salt, and optional raw page bytes (`null`
/// on opt-in immutable path cache hits so warm GPU-cache/rewind hits perform zero disk I/O).
pub const AdmittedRequest = struct {
    allocator: std.mem.Allocator,
    page_path: ?[]u8 = null,
    page_bytes: ?[]u8 = null,
    page_sha256: [64]u8,
    page_crc32: u32,
    has_manifest: bool = false,
    captured_token_origin: u32 = 0,
    system_prompt_sha256: ?[64]u8 = null,
    vo_basis_sha256: ?[64]u8 = null,
    is_oscar_rv_folded: ?bool = null,
    meta: page_mod.PageMetadata,
    validated: page_mod.ValidatedMeta = .{},
    pos_offset: u32 = 0,
    delta_pos: i64 = 0,
    policy_digest: [32]u8 = @splat(0),
    isolation_salt: [security.MONGRELKV_SALT_PREFIX.len + 64]u8 = @splat(0),
    cache_variant: u64 = 1,
    immutable_cache_hit: bool = false,
    digest_cache_hit: bool = false,
    stat_path_hit: bool = false,

    pub fn deinit(self: *AdmittedRequest) void {
        const a = self.allocator;
        if (self.page_path) |p| a.free(p);
        if (self.page_bytes) |b| a.free(b);
        self.meta.deinit();
        a.destroy(self);
    }

    pub fn hydratedEnd(self: *const AdmittedRequest) ?u32 {
        return std.math.add(u32, self.pos_offset, self.meta.n_tokens) catch null;
    }
};

pub const Rejection = struct {
    status: []const u8 = "400 Bad Request",
    code: u32 = 400,
    msg: []const u8,
};

/// Ownership-tracked staged page + scheduler-pinned integrity digests carried from HTTP validation to the scheduler slot.
pub const PreparedRequest = struct {
    allocator: std.mem.Allocator,
    staged: page_mod.StagedHydration,
    pinned_sha256: [64]u8,
    pinned_crc32: u32,

    pub fn deinit(self: *PreparedRequest) void {
        const a = self.allocator;
        self.staged.deinit();
        a.destroy(self);
    }
};

/// Fast zero-allocation probe returning true iff the request JSON carries any `mongrel_kv_*` field.
pub fn hasAnyField(root: std.json.ObjectMap) bool {
    return root.get("mongrel_kv_page") != null or
        root.get("mongrel_kv_page_b64") != null or
        root.get("mongrel_kv_pos_offset") != null or
        root.get("mongrel_kv_system_prompt_sha256") != null or
        root.get("mongrel_kv_base_fingerprint") != null or
        root.get("mongrel_kv_expected_crc32") != null or
        root.get("mongrel_kv_expected_sha256") != null or
        root.get("mongrel_kv_tenant_id") != null or
        root.get("mongrel_kv_manifest_json") != null;
}

/// Extract the effective system prompt text from OpenAI `messages`, Anthropic `system`, or Responses `instructions`.
/// Fails closed with `error.MalformedSystemPrompt` on any non-text or malformed system prompt content block.
pub fn extractEffectiveSystemPrompt(allocator: std.mem.Allocator, root: std.json.ObjectMap) error{ MalformedSystemPrompt, OutOfMemory }![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    if (root.get("system")) |sv| {
        try appendTextValue(allocator, &out, sv);
    } else if (root.get("instructions")) |iv| {
        try appendTextValue(allocator, &out, iv);
    } else if (root.get("messages")) |mv| {
        if (mv != .array) return error.MalformedSystemPrompt;
        for (mv.array.items) |item| {
            if (item != .object) continue;
            const role = item.object.get("role") orelse continue;
            if (role != .string) continue;
            if (!std.mem.eql(u8, role.string, "system") and !std.mem.eql(u8, role.string, "developer")) continue;
            const cv = item.object.get("content") orelse continue;
            if (cv == .null) continue;
            if (out.items.len > 0) try out.append(allocator, '\n');
            try appendTextValue(allocator, &out, cv);
        }
    }
    return out.toOwnedSlice(allocator);
}

fn appendTextValue(allocator: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) error{ MalformedSystemPrompt, OutOfMemory }!void {
    switch (v) {
        .null => {},
        .string => |s| try out.appendSlice(allocator, s),
        .array => |arr| {
            var n: usize = 0;
            for (arr.items) |part| {
                if (part != .object) return error.MalformedSystemPrompt;
                const pt = part.object.get("type") orelse return error.MalformedSystemPrompt;
                const tv = part.object.get("text") orelse return error.MalformedSystemPrompt;
                if (pt != .string or !std.mem.eql(u8, pt.string, "text") or tv != .string) {
                    return error.MalformedSystemPrompt;
                }
                if (n > 0) try out.append(allocator, '\n');
                try out.appendSlice(allocator, tv.string);
                n += 1;
            }
        },
        else => return error.MalformedSystemPrompt,
    }
}

fn parseJsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        .number_string => |s| std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 10) catch null,
        else => null,
    };
}

/// Fail-closed validation and Phase-1 CPU staging of a request body.
/// Returns `null` with `out_prepared.* == null` when the request carries no MongrelKV fields (zero overhead when disabled).
pub fn prepareForRequest(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    has_media: bool,
    is_completions: bool,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    return prepareForRequestCached(null, allocator, root, launch_cfg, geo, model_dir, has_media, is_completions, out_prepared);
}

/// Cache-aware request-body validation and Phase-1 CPU staging.
pub fn prepareForRequestCached(
    cache: ?*RequestCache,
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    has_media: bool,
    is_completions: bool,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;

    const req_page = root.get("mongrel_kv_page");
    const req_b64 = root.get("mongrel_kv_page_b64");
    const req_offset = root.get("mongrel_kv_pos_offset");
    const req_sys_sha = root.get("mongrel_kv_system_prompt_sha256");
    const req_base_fp = root.get("mongrel_kv_base_fingerprint");
    const req_crc = root.get("mongrel_kv_expected_crc32");
    const req_sha = root.get("mongrel_kv_expected_sha256");
    const req_tenant = root.get("mongrel_kv_tenant_id");
    const req_manifest = root.get("mongrel_kv_manifest_json");

    const has_any = req_page != null or req_b64 != null or req_offset != null or
        req_sys_sha != null or req_base_fp != null or req_crc != null or
        req_sha != null or req_tenant != null or req_manifest != null;
    if (!has_any) return null;

    if (req_page != null and req_b64 != null) {
        return .{ .msg = "Specify at most one of 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req_page != null and req_manifest != null) {
        return .{ .msg = "'mongrel_kv_manifest_json' is only supported with inline 'mongrel_kv_page_b64', not disk 'mongrel_kv_page'" };
    }
    if (req_page == null and req_b64 == null) {
        return .{ .msg = "MongrelKV option fields require 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }

    const pos_offset: u32 = if (req_offset) |ov|
        parseJsonU32(ov) orelse return .{ .msg = "'mongrel_kv_pos_offset' must be a non-negative 32-bit integer" }
    else
        0;

    if (has_media) {
        return .{ .msg = "MongrelKV hydration is not supported with multimodal inputs" };
    }

    if (validateThinkingControlsDisabled(root)) |rej| return rej;

    const tenant_id: []const u8 = if (req_tenant) |tv| switch (tv) {
        .string => |s| blk: {
            if (std.mem.indexOfScalar(u8, s, 0) != null) {
                return .{ .msg = "'mongrel_kv_tenant_id' must not contain NUL bytes" };
            }
            break :blk s;
        },
        else => return .{ .msg = "'mongrel_kv_tenant_id' must be a string" },
    } else "";

    const page_path: ?[]const u8 = if (req_page) |pv| switch (pv) {
        .string => |s| if (s.len > 0) s else return .{ .msg = "'mongrel_kv_page' must be a non-empty string" },
        else => return .{ .msg = "'mongrel_kv_page' must be a non-empty string" },
    } else null;

    const page_b64: ?[]const u8 = if (req_b64) |bv| switch (bv) {
        .string => |s| if (s.len > 0) s else return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" },
        else => return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" },
    } else null;

    const manifest_json: ?[]const u8 = if (req_manifest) |mv| switch (mv) {
        .string => |s| s,
        else => return .{ .msg = "'mongrel_kv_manifest_json' must be a JSON string" },
    } else null;

    const exp_sys_str: ?[]const u8 = if (req_sys_sha) |sv| switch (sv) {
        .string => |s| s,
        else => return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a 64-hex string" },
    } else null;

    const exp_base_str: ?[]const u8 = if (req_base_fp) |bv| switch (bv) {
        .string => |s| s,
        else => return .{ .msg = "'mongrel_kv_base_fingerprint' must be a 64-hex string" },
    } else null;

    const exp_crc: ?u32 = if (req_crc) |cv| switch (cv) {
        .integer, .number_string => parseJsonU32(cv) orelse return .{ .msg = "'mongrel_kv_expected_crc32' out of u32 range" },
        .string => |s| std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 16) catch
            return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or 8-hex string" },
        else => return .{ .msg = "'mongrel_kv_expected_crc32' must be a u32 integer or hex string" },
    } else null;

    const exp_sha_str: ?[]const u8 = if (req_sha) |sv| switch (sv) {
        .string => |s| s,
        else => return .{ .msg = "'mongrel_kv_expected_sha256' must be a 64-hex string" },
    } else null;

    const raw_completions_surface = is_completions or
        (root.get("messages") == null and root.get("system") == null and root.get("instructions") == null);

    var eff_sys_owned: ?[]u8 = null;
    defer if (eff_sys_owned) |buf| allocator.free(buf);
    if (!raw_completions_surface) {
        eff_sys_owned = extractEffectiveSystemPrompt(allocator, root) catch
            return .{ .msg = "Failed to extract effective system prompt for MongrelKV verification" };
    }

    const direct: DirectRequest = .{
        .page_path = page_path,
        .page_b64 = page_b64,
        .manifest_json = manifest_json,
        .pos_offset = pos_offset,
        .tenant_id = tenant_id,
        .expected_system_prompt_sha256 = exp_sys_str,
        .expected_base_fingerprint = exp_base_str,
        .expected_crc32 = exp_crc,
        .expected_sha256 = exp_sha_str,
        .effective_system_prompt = eff_sys_owned,
        .enable_thinking = false,
        .has_media = false,
    };
    return prepareDirectCached(cache, allocator, direct, launch_cfg, geo, model_dir, out_prepared);
}

pub fn securityErrorMessage(err: security.SecurityError) []const u8 {
    return switch (err) {
        error.DiskLoadingDisabled => "MongrelKV disk page loading is disabled; start server with --enable-mongrel-kv-dir",
        error.InlineLoadingDisabled => "Inline MongrelKV pages are disabled; start server with --enable-mongrel-kv-inline",
        error.InvalidPath, error.PathEscapesAllowlist => "MongrelKV page path rejected by confined path security policy",
        error.FileReadFailed => "MongrelKV page file could not be read",
        error.SizeLimitExceeded => "MongrelKV page or manifest exceeds the 256 MiB / 4 MiB ceiling",
        error.InvalidManifestJson => "MongrelKV companion manifest JSON is malformed",
        error.InvalidHmacKey => "MongrelKV manifest HMAC key is invalid or empty",
        error.ManifestHmacMismatch => "MongrelKV manifest HMAC-SHA256 verification failed",
        error.UnsignedClientManifest => "Client-supplied 'mongrel_kv_manifest_json' requires --mongrel-kv-hmac-key-file to verify HMAC-SHA256",
        error.EnableThinkingForbidden => "MongrelKV manifest enable_thinking must be false or omitted",
        error.InvalidBaseFingerprint => "MongrelKV base_fingerprint schema or boolean field is invalid",
        error.MissingRawSidecar => "MongrelKV manifest declares content_hash/checksum but .raw sidecar is missing",
        error.ContentHashMismatch => "MongrelKV .raw sidecar SHA-256 does not match manifest content_hash",
        error.CombinedChecksumMismatch => "MongrelKV combined .raw+page checksum does not match manifest checksum",
        error.Crc32Mismatch => "MongrelKV page CRC32 checksum mismatch",
        error.PageSha256Mismatch => "MongrelKV page SHA-256 digest mismatch",
        error.MissingManifestProvenance => "MongrelKV provenance policy requires a verified companion manifest",
        error.SystemPromptSha256Mismatch => "MongrelKV manifest system_prompt_sha256 does not match expected digest",
        error.BaseFingerprintMismatch => "MongrelKV manifest vo_basis_sha256 does not match expected base fingerprint",
        error.OscarFoldedMismatch => "MongrelKV manifest is_oscar_rv_folded does not match model policy",
        error.HybridFingerprintMismatch => "MongrelKV model/tokenizer/adapter/prefix fingerprint mismatch",
        error.InvalidHexDigest => "MongrelKV digest must be a valid 64-character hex SHA-256 string",
        error.InvalidBase64 => "MongrelKV inline payload is not valid base64",
        error.OutOfMemory => "Out of memory verifying MongrelKV page",
    };
}

pub fn hydrateErrorMessage(err: page_mod.HydrateError) []const u8 {
    return switch (err) {
        error.UnknownMagic => "MongrelKV page has unknown binary magic (expected MKKV, MHSP, or CHSP)",
        error.DecodeFailed => "MongrelKV binary page failed fail-closed wire decoding",
        error.NonFiniteValue => "MongrelKV page contains non-finite (NaN or Inf) tensor values",
        error.UnsupportedArchitecture => "MongrelKV page format is unsupported by the loaded model architecture",
        error.UnsupportedPosOffset => "Requested mongrel_kv_pos_offset is unsupported for this page scope or format",
        error.UnsupportedRopeRebase => "RoPE position rebasing is unsupported for local SWA, post-RoPE K-norm, or YaRN layers",
        error.GeometryMismatch => "MongrelKV page dimensions or layer geometry do not match the loaded model",
        error.HybridFingerprintMismatch => "MongrelKV hybrid envelope model/tokenizer/adapter/prefix fingerprint mismatch",
        error.ContextOverflow => "MongrelKV page plus pos_offset exceeds the model context window",
        error.ToctouMismatch => "MongrelKV staged page failed integrity re-verification",
        error.OutOfMemory => "Out of memory decoding MongrelKV page",
    };
}

/// Escape a standard (non-MongrelKV) prefix-cache salt per `spec/SECURITY.md` §5 so
/// client-supplied salts can never collide with the `"mongrelkv:"` isolation namespace.
pub fn escapeStandardCacheSalt(allocator: std.mem.Allocator, raw_salt: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, raw_salt, security.MONGRELKV_SALT_PREFIX)) {
        return std.fmt.allocPrint(allocator, "standard:{s}", .{raw_salt});
    }
    return allocator.dupe(u8, raw_salt);
}

/// Typed programmatic MongrelKV request used by NanoAttention's JSONL session, CLI (`nano run`/`nano chat`),
/// Zig library API (`Model.replyWithMongrelKv`), and C ABI (`nano_hydrate_mongrel_kv_page`).
pub const DirectRequest = struct {
    page_path: ?[]const u8 = null,
    page_b64: ?[]const u8 = null,
    manifest_json: ?[]const u8 = null,
    pos_offset: u32 = 0,
    tenant_id: []const u8 = "",
    expected_system_prompt_sha256: ?[]const u8 = null,
    expected_base_fingerprint: ?[]const u8 = null,
    expected_crc32: ?u32 = null,
    expected_sha256: ?[]const u8 = null,
    /// Effective system prompt text for `system_prompt_sha256` binding.
    /// `null` indicates a raw/completions surface with no system-prompt boundary (fails closed if manifest binds `system_prompt_sha256`).
    effective_system_prompt: ?[]const u8 = null,
    enable_thinking: bool = false,
    has_media: bool = false,

    pub fn hasAnyField(self: DirectRequest) bool {
        return self.page_path != null or
            self.page_b64 != null or
            self.manifest_json != null or
            self.pos_offset != 0 or
            self.tenant_id.len > 0 or
            self.expected_system_prompt_sha256 != null or
            self.expected_base_fingerprint != null or
            self.expected_crc32 != null or
            self.expected_sha256 != null;
    }
};

fn verifySummaryAgainstRequestPolicy(
    summary: *const VerifiedPageSummary,
    policy: security.Policy,
    effective_system_prompt: ?[]const u8,
) ?Rejection {
    if (policy.expected_crc32) |exp_crc| {
        if (summary.page_crc32 != exp_crc) return .{ .msg = securityErrorMessage(error.Crc32Mismatch) };
    }
    if (policy.expected_sha256_hex) |exp_sha| {
        const norm = security.normalizeHex64(exp_sha) catch return .{ .msg = securityErrorMessage(error.InvalidHexDigest) };
        const same = security.ctEqHex32(&summary.page_sha256, &norm) catch false;
        if (!same) return .{ .msg = securityErrorMessage(error.PageSha256Mismatch) };
    }
    if (policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256 != null) {
        if (!summary.has_manifest or summary.system_prompt_sha256 == null) {
            return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
        }
        if (policy.expected_system_prompt_sha256) |exp_sys| {
            const norm = security.normalizeHex64(exp_sys) catch return .{ .msg = securityErrorMessage(error.InvalidHexDigest) };
            const same = security.ctEqHex32(&summary.system_prompt_sha256.?, &norm) catch false;
            if (!same) return .{ .msg = securityErrorMessage(error.SystemPromptSha256Mismatch) };
        }
    }
    if (policy.require_base_fingerprint or policy.expected_base_fingerprint != null) {
        if (!summary.has_manifest or summary.vo_basis_sha256 == null) {
            return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
        }
        if (policy.expected_base_fingerprint) |exp_vo| {
            const norm = security.normalizeHex64(exp_vo) catch return .{ .msg = securityErrorMessage(error.InvalidHexDigest) };
            const same = security.ctEqHex32(&summary.vo_basis_sha256.?, &norm) catch false;
            if (!same) return .{ .msg = securityErrorMessage(error.BaseFingerprintMismatch) };
        }
    }
    if (policy.expected_is_oscar_rv_folded) |exp_f| {
        if (!summary.has_manifest or summary.is_oscar_rv_folded == null) {
            return .{ .msg = securityErrorMessage(error.MissingManifestProvenance) };
        }
        if (summary.is_oscar_rv_folded.? != exp_f) {
            return .{ .msg = securityErrorMessage(error.OscarFoldedMismatch) };
        }
    }
    if (summary.system_prompt_sha256) |manifest_sys| {
        const eff_sys = effective_system_prompt orelse
            return .{ .msg = "MongrelKV page requires system_prompt_sha256 binding, which is unsupported on raw prompts without a system prompt" };
        const eff_sha = security.computeSha256Hex(eff_sys);
        const match = security.ctEqHex32(&manifest_sys, &eff_sha) catch false;
        if (!match) {
            return .{ .msg = "Effective request system prompt SHA-256 does not match MongrelKV manifest system_prompt_sha256" };
        }
    }
    return null;
}

/// Zero-dequant fail-closed admission for typed callers (Issue 6):
/// - Caches `mindfall_base_fingerprint.json` once per `model_dir` (via `RequestCache` or `LaunchConfig.cached_base_fingerprint`).
/// - Uses TOCTOU-safe digest cache by default (re-hashes fresh disk bytes, skips manifest JSON/HMAC/metadata re-parse on hit).
/// - Uses opt-in immutable path cache ONLY when `launch_cfg.immutable_page_cache == true` (default `false`),
///   skipping disk I/O completely on warm GPU/rewind hits.
/// - Runs zero-dequant `validatePageMetadata` against `geo` and all per-request security constraints on EVERY hit.
pub fn admitDirect(
    cache: ?*RequestCache,
    allocator: std.mem.Allocator,
    req: DirectRequest,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    out_admitted: *?*AdmittedRequest,
) ?Rejection {
    return admitDirectWithProbe(cache, allocator, req, launch_cfg, geo, model_dir, null, out_admitted);
}

/// Zero-dequant fail-closed admission with optional hydrated-cache residency probe.
/// Under default `immutable_page_cache == false` and `!effectiveStrictDiskReverify`:
/// - Confines & stats the bundle via `O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`.
/// - When `probe` is supplied and `(dev, ino, size, mtime, ctime)` matches `RequestCache.path_meta_lru`,
///   verifies caller digest pins / provenance in constant time and probes hydrated residency BEFORE
///   reading the page blob from disk (zero disk read + zero SHA-256 re-hash on warm hydrated hit).
/// - On stat mismatch (including same-size overwrite + mtime restore where ctime changes) or hydrated
///   cache miss, evicts stale metadata fail-closed and falls back to full disk read with pre/post `fstat`.
pub fn admitDirectWithProbe(
    cache: ?*RequestCache,
    allocator: std.mem.Allocator,
    req: DirectRequest,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    probe: ?HydratedResidencyProbe,
    out_admitted: *?*AdmittedRequest,
) ?Rejection {
    out_admitted.* = null;
    if (!req.hasAnyField()) return null;

    if (req.page_path != null and req.page_b64 != null) {
        return .{ .msg = "Specify at most one of 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req.page_path != null and req.manifest_json != null) {
        return .{ .msg = "'mongrel_kv_manifest_json' is only supported with inline 'mongrel_kv_page_b64', not disk 'mongrel_kv_page'" };
    }
    if (req.page_path == null and req.page_b64 == null) {
        return .{ .msg = "MongrelKV option fields require 'mongrel_kv_page' or 'mongrel_kv_page_b64'" };
    }
    if (req.enable_thinking) {
        return .{ .msg = "'enable_thinking' must be false when hydrating a MongrelKV page" };
    }
    if (req.has_media) {
        return .{ .msg = "MongrelKV hydration is not supported with multimodal inputs" };
    }
    if (std.mem.indexOfScalar(u8, req.tenant_id, 0) != null) {
        return .{ .msg = "'mongrel_kv_tenant_id' must not contain NUL bytes" };
    }

    const base_policy: security.Policy = if (launch_cfg) |lc| .{
        .allowed_dirs = lc.allowed_dirs,
        .allow_inline_pages = lc.allow_inline_pages,
        .max_inline_bytes = lc.max_inline_bytes,
        .hmac_key = lc.hmac_key,
    } else .{};
    const policy_digest = security.computePolicyDigest(base_policy);

    var req_policy: security.Policy = base_policy;
    if (launch_cfg) |lc| {
        req_policy.expected_system_prompt_sha256 = lc.expected_system_prompt_sha256;
        req_policy.expected_base_fingerprint = lc.expected_base_fingerprint;
    }

    var req_sys_norm: ?[64]u8 = null;
    if (req.expected_system_prompt_sha256) |s| {
        req_sys_norm = security.normalizeHex64(s) catch
            return .{ .msg = "'mongrel_kv_system_prompt_sha256' must be a valid 64-hex SHA-256 digest" };
        if (req_policy.expected_system_prompt_sha256) |srv| {
            const same = security.ctEqHex32(srv, &req_sys_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_system_prompt_sha256' conflicts with server policy" };
        } else {
            req_policy.expected_system_prompt_sha256 = &req_sys_norm.?;
        }
    }

    var req_base_norm: ?[64]u8 = null;
    if (req.expected_base_fingerprint) |b| {
        req_base_norm = security.normalizeHex64(b) catch
            return .{ .msg = "'mongrel_kv_base_fingerprint' must be a valid 64-hex SHA-256 digest" };
        if (req_policy.expected_base_fingerprint) |srv| {
            const same = security.ctEqHex32(srv, &req_base_norm.?) catch false;
            if (!same) return .{ .msg = "Request 'mongrel_kv_base_fingerprint' conflicts with server policy" };
        } else {
            req_policy.expected_base_fingerprint = &req_base_norm.?;
        }
    }

    // Load `mindfall_base_fingerprint.json` once via LaunchConfig cache or RequestCache.
    var local_vo_buf: ?[64]u8 = null;
    const cached_fp: ?security.CachedBaseFingerprint = blk: {
        if (launch_cfg) |lc| {
            if (lc.cached_base_fingerprint) |fp| break :blk fp;
        }
        if (model_dir) |mdir| {
            if (mdir.len > 0) {
                if (cache) |c| {
                    break :blk c.getOrLoadBaseFingerprint(allocator, mdir) catch
                        return .{ .msg = "Invalid mindfall_base_fingerprint.json in model directory" };
                } else {
                    break :blk security.readBaseFingerprintCached(allocator, mdir) catch
                        return .{ .msg = "Invalid mindfall_base_fingerprint.json in model directory" };
                }
            }
        }
        break :blk null;
    };
    if (cached_fp) |fp| {
        if (fp.present) {
            if (fp.vo_basis_sha256) |vo| {
                local_vo_buf = vo;
                if (req_policy.expected_base_fingerprint) |exp| {
                    const same = security.ctEqHex32(exp, &local_vo_buf.?) catch false;
                    if (!same) return .{ .msg = "Expected base_fingerprint disagrees with model mindfall_base_fingerprint.json" };
                } else {
                    req_policy.expected_base_fingerprint = &local_vo_buf.?;
                }
            }
            if (fp.is_oscar_rv_folded) |folded| {
                req_policy.expected_is_oscar_rv_folded = folded;
            }
        }
    }

    if (req.expected_crc32) |crc| {
        req_policy.expected_crc32 = crc;
    }

    var req_sha_norm: ?[64]u8 = null;
    if (req.expected_sha256) |s| {
        req_sha_norm = security.normalizeHex64(s) catch
            return .{ .msg = "'mongrel_kv_expected_sha256' must be a valid 64-hex SHA-256 digest" };
        req_policy.expected_sha256_hex = &req_sha_norm.?;
    }

    if (req.effective_system_prompt == null and req_policy.expected_system_prompt_sha256 != null) {
        return .{ .msg = "MongrelKV system_prompt_sha256 binding is unsupported on raw prompts without a system prompt" };
    }

    const strict_bolt_geometry = false;
    const use_immutable_cache = (cache != null) and (launch_cfg != null and launch_cfg.?.immutable_page_cache);
    const strict_disk_reverify = effectiveStrictDiskReverify(launch_cfg);

    var summary: VerifiedPageSummary = undefined;
    var summary_owned = false;
    defer if (summary_owned) summary.deinit();

    var page_bytes: ?[]u8 = null;
    defer if (page_bytes) |pb| allocator.free(pb);

    var page_path_copy: ?[]u8 = null;
    defer if (page_path_copy) |pp| allocator.free(pp);

    var immutable_hit = false;
    var digest_hit = false;
    var stat_hit = false;

    if (req.page_path) |p| {
        if (p.len == 0) return .{ .msg = "'mongrel_kv_page' must be a non-empty string" };
        if (base_policy.allowed_dirs.len == 0) {
            return .{ .msg = securityErrorMessage(error.DiskLoadingDisabled) };
        }
        security.validatePathSyntax(p) catch |err| return .{ .msg = securityErrorMessage(err) };
        page_path_copy = allocator.dupe(u8, p) catch return .{ .msg = "Out of memory copying MongrelKV page path" };

        if (use_immutable_cache) {
            if (cache.?.lookupImmutable(allocator, req.tenant_id, p, policy_digest, strict_bolt_geometry) catch
                return .{ .msg = "Out of memory looking up MongrelKV immutable cache" }) |hit|
            {
                summary = hit;
                summary_owned = true;
                immutable_hit = true;
            }
        } else if (!strict_disk_reverify and cache != null and probe != null) {
            // Stat-verified hydrated-first fast path under default `immutable_page_cache = false`:
            // confine & stat via O_NOFOLLOW / AT_SYMLINK_NOFOLLOW BEFORE reading any blob bytes.
            const current_bundle_id = security.statConfinedBundle(allocator, p, base_policy) catch |err| {
                return .{ .msg = securityErrorMessage(err) };
            };
            const lookup = cache.?.lookupPathMetaStatVerified(
                allocator,
                req.tenant_id,
                p,
                policy_digest,
                strict_bolt_geometry,
                current_bundle_id,
            ) catch return .{ .msg = "Out of memory looking up MongrelKV path metadata cache" };
            switch (lookup) {
                .hit => |hit_sum| {
                    var cand = hit_sum;
                    var cand_owned = true;
                    defer if (cand_owned) cand.deinit();

                    // Fail closed immediately on caller digest-pin / provenance mismatch without reading disk.
                    if (verifySummaryAgainstRequestPolicy(&cand, req_policy, req.effective_system_prompt)) |rej| {
                        return rej;
                    }
                    _ = page_mod.validatePageMetadata(allocator, &cand.meta, geo, .{
                        .pos_offset = req.pos_offset,
                        .tenant_id = req.tenant_id,
                    }, cand.captured_token_origin) catch |err| {
                        return .{ .msg = hydrateErrorMessage(err) };
                    };
                    const cand_delta: i64 = @as(i64, req.pos_offset) - @as(i64, cand.captured_token_origin);
                    const cand_sha_slice = [_][]const u8{&cand.page_sha256};
                    const cand_salt = security.computePrefixCacheIsolationSalt(
                        req.tenant_id,
                        &cand_sha_slice,
                        if (cand.system_prompt_sha256) |*s| s else null,
                        if (cand.vo_basis_sha256) |*b| b else null,
                        req.pos_offset,
                    );
                    if (probe.?.is_resident_fn(
                        probe.?.ctx,
                        &cand,
                        req.pos_offset,
                        cand_delta,
                        cand_salt,
                        policy_digest,
                    )) {
                        summary = cand;
                        cand_owned = false;
                        summary_owned = true;
                        stat_hit = true;
                        cache.?.recordStatPathHit();
                    } else {
                        // Hydrated cache miss: evict unbacked path-metadata entry and fall back to disk.
                        cache.?.evictPathMeta(req.tenant_id, p, policy_digest, strict_bolt_geometry);
                        cache.?.recordStatPathMiss();
                    }
                },
                .stale_evicted, .miss => {},
            }
        }

        if (!immutable_hit and !stat_hit) {
            var raw_bundle = security.readConfinedBundleRaw(allocator, p, base_policy) catch |err| {
                return .{ .msg = securityErrorMessage(err) };
            };
            defer raw_bundle.deinit(allocator);
            if (cache) |c| c.recordDiskBundleRead();

            const dkey: RequestCache.DigestKey = .{
                .page_sha256 = raw_bundle.page_sha256,
                .page_crc32 = raw_bundle.page_crc32,
                .has_manifest = raw_bundle.manifest_sha256 != null,
                .manifest_sha256 = raw_bundle.manifest_sha256 orelse @splat(0),
                .has_raw = raw_bundle.raw_sha256 != null,
                .raw_sha256 = raw_bundle.raw_sha256 orelse @splat(0),
                .policy_digest = policy_digest,
                .strict_bolt_geometry = strict_bolt_geometry,
            };

            if (cache) |c| {
                if (c.lookupDigest(allocator, dkey) catch return .{ .msg = "Out of memory looking up MongrelKV digest cache" }) |hit| {
                    summary = hit;
                    summary_owned = true;
                    digest_hit = true;
                }
            }

            if (!digest_hit) {
                var verified = security.verifyPageAndManifestPrehashed(
                    allocator,
                    raw_bundle.page_bytes,
                    raw_bundle.page_sha256,
                    raw_bundle.page_crc32,
                    raw_bundle.manifest_json,
                    raw_bundle.raw_bytes,
                    base_policy,
                ) catch |err| {
                    return .{ .msg = securityErrorMessage(err) };
                };
                // Ownership of `raw_bundle.page_bytes` transferred into `verified`.
                raw_bundle.page_bytes = &.{};
                defer verified.deinit(allocator);

                if (cache) |c| c.noteMetadataParse();
                const meta = page_mod.parsePageMetadata(allocator, verified.bytes, strict_bolt_geometry) catch |err| {
                    return .{ .msg = hydrateErrorMessage(err) };
                };

                summary = .{
                    .page_sha256 = verified.sha256_hex,
                    .page_crc32 = verified.crc32,
                    .has_manifest = verified.has_manifest,
                    .captured_token_origin = verified.captured_token_origin,
                    .system_prompt_sha256 = verified.system_prompt_sha256,
                    .vo_basis_sha256 = verified.vo_basis_sha256,
                    .is_oscar_rv_folded = verified.is_oscar_rv_folded,
                    .meta = meta,
                };
                summary_owned = true;
                page_bytes = verified.bytes;
                verified.bytes = &.{};

                if (cache) |c| {
                    c.putDigest(dkey, &summary);
                }
            } else {
                page_bytes = raw_bundle.page_bytes;
                raw_bundle.page_bytes = &.{};
            }

            if (use_immutable_cache) {
                cache.?.putImmutable(req.tenant_id, p, policy_digest, strict_bolt_geometry, &summary);
            } else if (!strict_disk_reverify and cache != null) {
                if (raw_bundle.stable_bundle_id) |stable_id| {
                    cache.?.putPathMeta(req.tenant_id, p, policy_digest, strict_bolt_geometry, stable_id, &summary);
                }
            }
        }
    } else {
        const b64 = req.page_b64.?;
        if (b64.len == 0) return .{ .msg = "'mongrel_kv_page_b64' must be a non-empty base64 string" };
        if (!base_policy.allow_inline_pages) {
            return .{ .msg = securityErrorMessage(error.InlineLoadingDisabled) };
        }
        if (req.manifest_json) |mjson| {
            if (mjson.len > base_policy.max_manifest_bytes or mjson.len > security.MAX_MANIFEST_BYTES) {
                return .{ .msg = securityErrorMessage(error.SizeLimitExceeded) };
            }
            if (base_policy.hmac_key == null) {
                return .{ .msg = securityErrorMessage(error.UnsignedClientManifest) };
            }
        }
        const trimmed = std.mem.trim(u8, b64, " \t\r\n");
        const decoder = std.base64.standard.Decoder;
        const dec_len = decoder.calcSizeForSlice(trimmed) catch
            return .{ .msg = securityErrorMessage(error.InvalidBase64) };
        if (dec_len == 0 or dec_len > base_policy.max_inline_bytes or dec_len > base_policy.max_page_bytes or dec_len > security.MAX_PAGE_BYTES) {
            return .{ .msg = securityErrorMessage(error.SizeLimitExceeded) };
        }
        const dec_buf = allocator.alloc(u8, dec_len) catch return .{ .msg = "Out of memory decoding inline MongrelKV page" };
        decoder.decode(dec_buf, trimmed) catch {
            allocator.free(dec_buf);
            return .{ .msg = securityErrorMessage(error.InvalidBase64) };
        };
        const digests = security.computeSha256AndCrc32(dec_buf);
        const manifest_sha: ?[64]u8 = if (req.manifest_json) |m| security.computeSha256Hex(m) else null;

        const dkey: RequestCache.DigestKey = .{
            .page_sha256 = digests.sha256,
            .page_crc32 = digests.crc32,
            .has_manifest = manifest_sha != null,
            .manifest_sha256 = manifest_sha orelse @splat(0),
            .has_raw = false,
            .raw_sha256 = @splat(0),
            .policy_digest = policy_digest,
            .strict_bolt_geometry = strict_bolt_geometry,
        };

        if (cache) |c| {
            if (c.lookupDigest(allocator, dkey) catch {
                allocator.free(dec_buf);
                return .{ .msg = "Out of memory looking up MongrelKV digest cache" };
            }) |hit| {
                summary = hit;
                summary_owned = true;
                digest_hit = true;
                page_bytes = dec_buf;
            }
        }

        if (!digest_hit) {
            var verified = security.verifyPageAndManifestPrehashed(
                allocator,
                dec_buf,
                digests.sha256,
                digests.crc32,
                req.manifest_json,
                null,
                base_policy,
            ) catch |err| {
                allocator.free(dec_buf);
                return .{ .msg = securityErrorMessage(err) };
            };
            defer verified.deinit(allocator);

            if (cache) |c| c.noteMetadataParse();
            var meta = page_mod.parsePageMetadata(allocator, verified.bytes, strict_bolt_geometry) catch |err| {
                return .{ .msg = hydrateErrorMessage(err) };
            };
            errdefer meta.deinit();

            summary = .{
                .page_sha256 = verified.sha256_hex,
                .page_crc32 = verified.crc32,
                .has_manifest = verified.has_manifest,
                .captured_token_origin = verified.captured_token_origin,
                .system_prompt_sha256 = verified.system_prompt_sha256,
                .vo_basis_sha256 = verified.vo_basis_sha256,
                .is_oscar_rv_folded = verified.is_oscar_rv_folded,
                .meta = meta,
            };
            summary_owned = true;
            page_bytes = verified.bytes;
            verified.bytes = &.{};

            if (cache) |c| {
                c.putDigest(dkey, &summary);
            }
        }
    }

    // Enforce all per-request provenance/digest/system-prompt checks on EVERY call (cache hit or miss).
    if (verifySummaryAgainstRequestPolicy(&summary, req_policy, req.effective_system_prompt)) |rej| {
        return rej;
    }

    // Zero-dequant geometry, RoPE, context, and MHSP token-history validation.
    const validated = page_mod.validatePageMetadata(allocator, &summary.meta, geo, .{
        .pos_offset = req.pos_offset,
        .tenant_id = req.tenant_id,
    }, summary.captured_token_origin) catch |err| {
        return .{ .msg = hydrateErrorMessage(err) };
    };

    const sha_slice = [_][]const u8{&summary.page_sha256};
    const salt = security.computePrefixCacheIsolationSalt(
        req.tenant_id,
        &sha_slice,
        if (summary.system_prompt_sha256) |*s| s else null,
        if (summary.vo_basis_sha256) |*b| b else null,
        req.pos_offset,
    );

    const admitted = allocator.create(AdmittedRequest) catch return .{ .msg = "Out of memory admitting MongrelKV request" };
    admitted.* = .{
        .allocator = allocator,
        .page_path = page_path_copy,
        .page_bytes = page_bytes,
        .page_sha256 = summary.page_sha256,
        .page_crc32 = summary.page_crc32,
        .has_manifest = summary.has_manifest,
        .captured_token_origin = summary.captured_token_origin,
        .system_prompt_sha256 = summary.system_prompt_sha256,
        .vo_basis_sha256 = summary.vo_basis_sha256,
        .is_oscar_rv_folded = summary.is_oscar_rv_folded,
        .meta = summary.meta,
        .validated = validated,
        .pos_offset = req.pos_offset,
        .delta_pos = @as(i64, req.pos_offset) - @as(i64, summary.captured_token_origin),
        .policy_digest = policy_digest,
        .isolation_salt = salt,
        .cache_variant = security.variantFromIsolationSalt(&salt),
        .immutable_cache_hit = immutable_hit,
        .digest_cache_hit = digest_hit,
        .stat_path_hit = stat_hit,
    };
    // Transfer ownership of `page_path_copy`, `page_bytes`, and `summary.meta`.
    page_path_copy = null;
    page_bytes = null;
    summary_owned = false;

    out_admitted.* = admitted;
    return null;
}

/// Phase-1 CPU staging of a previously admitted request (supports full page or pure-GQA partial slice).
/// Only invoked on a cold GPU-cache miss; if `admitted.page_bytes == null` (opt-in immutable hit),
/// re-reads confined bytes from disk and verifies exact `page_sha256`/`page_crc32` fail-closed.
pub fn stageAdmitted(
    allocator: std.mem.Allocator,
    admitted: *const AdmittedRequest,
    req: DirectRequest,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    source_token_start: u32,
    load_token_count: ?u32,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;

    var lazy_bytes: ?[]u8 = null;
    defer if (lazy_bytes) |lb| allocator.free(lb);

    const wire_bytes: []u8 = if (admitted.page_bytes) |pb| pb else blk: {
        const p = admitted.page_path orelse return .{ .msg = "MongrelKV admitted request missing page source" };
        const allowed_dirs: []const []const u8 = if (launch_cfg) |lc| lc.allowed_dirs else &.{};
        const read_res = security.readFileConfined(allocator, allowed_dirs, p, security.MAX_PAGE_BYTES) catch |err| {
            return .{ .msg = securityErrorMessage(err) };
        };
        lazy_bytes = read_res.bytes;
        const fresh = security.computeSha256AndCrc32(read_res.bytes);
        const sha_ok = security.ctEqHex32(&fresh.sha256, &admitted.page_sha256) catch false;
        if (!sha_ok or fresh.crc32 != admitted.page_crc32) {
            return .{ .msg = hydrateErrorMessage(error.ToctouMismatch) };
        }
        break :blk read_res.bytes;
    };

    const verified_view: security.VerifiedPage = .{
        .bytes = wire_bytes,
        .crc32 = admitted.page_crc32,
        .sha256_hex = admitted.page_sha256,
        .has_manifest = admitted.has_manifest,
        .captured_token_origin = admitted.captured_token_origin,
        .system_prompt_sha256 = admitted.system_prompt_sha256,
        .vo_basis_sha256 = admitted.vo_basis_sha256,
        .is_oscar_rv_folded = admitted.is_oscar_rv_folded,
    };

    var staged = page_mod.stageVerifiedPage(allocator, &verified_view, geo, .{
        .pos_offset = admitted.pos_offset,
        .tenant_id = req.tenant_id,
        .source_token_start = source_token_start,
        .load_token_count = load_token_count,
    }) catch |err| {
        return .{ .msg = hydrateErrorMessage(err) };
    };

    const prep = allocator.create(PreparedRequest) catch {
        staged.deinit();
        return .{ .msg = "Out of memory staging MongrelKV page" };
    };
    prep.* = .{
        .allocator = allocator,
        .staged = staged,
        .pinned_sha256 = admitted.page_sha256,
        .pinned_crc32 = admitted.page_crc32,
    };
    out_prepared.* = prep;
    return null;
}

/// Cache-aware single-source-of-truth fail-closed validation and Phase-1 CPU staging for typed callers.
pub fn prepareDirectCached(
    cache: ?*RequestCache,
    allocator: std.mem.Allocator,
    req: DirectRequest,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    out_prepared.* = null;
    var admitted: ?*AdmittedRequest = null;
    if (admitDirect(cache, allocator, req, launch_cfg, geo, model_dir, &admitted)) |rej| return rej;
    const adm = admitted orelse return null;
    defer adm.deinit();
    return stageAdmitted(allocator, adm, req, launch_cfg, geo, 0, null, out_prepared);
}

/// Single-source-of-truth fail-closed validation and Phase-1 CPU staging for typed callers.
pub fn prepareDirect(
    allocator: std.mem.Allocator,
    req: DirectRequest,
    launch_cfg: ?*const LaunchConfig,
    geo: *const page_mod.ModelGeometry,
    model_dir: ?[]const u8,
    out_prepared: *?*PreparedRequest,
) ?Rejection {
    return prepareDirectCached(null, allocator, req, launch_cfg, geo, model_dir, out_prepared);
}

fn validateDisabledBudgetField(v: std.json.Value, msg_active: []const u8, msg_type: []const u8) ?Rejection {
    switch (v) {
        .null => return null,
        else => if (parseJsonI64(v)) |n| {
            if (n != 0) return .{ .msg = msg_active };
            return null;
        } else return .{ .msg = msg_type },
    }
}

fn validateDisabledBoolField(v: std.json.Value, msg: []const u8) ?Rejection {
    switch (v) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = msg } else return null,
        else => return .{ .msg = msg },
    }
}

fn validateReasoningObjectDisabled(rv: std.json.Value) ?Rejection {
    switch (rv) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = "'reasoning' cannot be enabled when hydrating a MongrelKV page" } else return null,
        .object => |ro| {
            if (ro.count() == 0) {
                return .{ .msg = "Empty 'reasoning' object is forbidden when hydrating a MongrelKV page" };
            }
            if (ro.get("enabled")) |en| {
                if (validateDisabledBoolField(en, "'reasoning.enabled' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (ro.get("effort")) |re| {
                if (isActiveReasoningEffort(re)) return .{ .msg = "'reasoning.effort' must be disabled when hydrating a MongrelKV page" };
            }
            inline for (.{ "budget_tokens", "max_tokens" }) |bk| {
                if (ro.get(bk)) |bv| {
                    if (validateDisabledBudgetField(bv, "'reasoning' token budget must be 0 when hydrating a MongrelKV page", "'reasoning' token budget must be an integer when hydrating a MongrelKV page")) |r| return r;
                }
            }
            return null;
        },
        else => return .{ .msg = "'reasoning' must be an object when hydrating a MongrelKV page" },
    }
}

fn validateOutputConfigDisabled(oc: std.json.Value) ?Rejection {
    switch (oc) {
        .null => return null,
        .object => |oo| {
            if (oo.get("effort")) |ef| {
                if (isActiveReasoningEffort(ef)) return .{ .msg = "'output_config.effort' must be disabled when hydrating a MongrelKV page" };
            }
            return null;
        },
        else => return .{ .msg = "'output_config' must be an object when hydrating a MongrelKV page" },
    }
}

fn validateThinkingObjectDisabled(tv: std.json.Value) ?Rejection {
    switch (tv) {
        .null => return null,
        .bool => |b| if (b) return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" } else return null,
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (std.ascii.eqlIgnoreCase(trimmed, "disabled") or std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off")) {
                return null;
            }
            return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
        },
        .object => |to| {
            const tt_opt = to.get("type");
            const en_opt = to.get("enabled");
            if (tt_opt == null and en_opt == null) {
                return .{ .msg = "'thinking' object must explicitly disable thinking when hydrating a MongrelKV page" };
            }
            if (tt_opt) |tt| {
                if (tt != .string) return .{ .msg = "Thinking mode type must be disabled when hydrating a MongrelKV page" };
                if (!std.ascii.eqlIgnoreCase(tt.string, "disabled") and !std.ascii.eqlIgnoreCase(tt.string, "none") and !std.ascii.eqlIgnoreCase(tt.string, "off")) {
                    return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" };
                }
            }
            if (en_opt) |en| {
                if (validateDisabledBoolField(en, "'thinking.enabled' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (to.get("enable")) |en| {
                if (validateDisabledBoolField(en, "'thinking.enable' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (to.get("budget_tokens")) |bt| {
                if (validateDisabledBudgetField(bt, "'thinking.budget_tokens' must be 0 when hydrating a MongrelKV page", "'thinking.budget_tokens' must be an integer when hydrating a MongrelKV page")) |r| return r;
            }
            return null;
        },
        else => return .{ .msg = "Thinking mode cannot be enabled when hydrating a MongrelKV page" },
    }
}

fn validateThinkingControlsDisabled(root: std.json.ObjectMap) ?Rejection {
    if (root.get("enable_thinking")) |et| {
        if (validateDisabledBoolField(et, "'enable_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
    }
    if (root.get("preserve_thinking")) |pt| {
        if (validateDisabledBoolField(pt, "'preserve_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
    }
    if (root.get("chat_template_kwargs")) |ctk| switch (ctk) {
        .null => {},
        .object => |co| {
            if (co.get("enable_thinking")) |et| {
                if (validateDisabledBoolField(et, "'chat_template_kwargs.enable_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (co.get("preserve_thinking")) |pt| {
                if (validateDisabledBoolField(pt, "'chat_template_kwargs.preserve_thinking' must be boolean false when hydrating a MongrelKV page")) |r| return r;
            }
            if (co.get("thinking")) |tv| {
                if (validateThinkingObjectDisabled(tv)) |r| return r;
            }
            if (co.get("reasoning")) |rv| {
                if (validateReasoningObjectDisabled(rv)) |r| return r;
            }
            if (co.get("output_config")) |oc| {
                if (validateOutputConfigDisabled(oc)) |r| return r;
            }
            inline for (.{ "reasoning_effort", "effort" }) |ek| {
                if (co.get(ek)) |re| {
                    if (isActiveReasoningEffort(re)) return .{ .msg = "'chat_template_kwargs' effort control must be disabled when hydrating a MongrelKV page" };
                }
            }
            inline for (.{ "thinking_budget", "thinking_budget_tokens", "reasoning_budget", "reasoning_budget_tokens", "max_thinking_tokens", "budget_tokens" }) |bk| {
                if (co.get(bk)) |bv| {
                    if (validateDisabledBudgetField(bv, "Thinking/reasoning budget in 'chat_template_kwargs' must be 0 when hydrating a MongrelKV page", "Thinking/reasoning budget in 'chat_template_kwargs' must be an integer when hydrating a MongrelKV page")) |r| return r;
                }
            }
        },
        else => return .{ .msg = "'chat_template_kwargs' must be an object when hydrating a MongrelKV page" },
    };
    if (root.get("thinking")) |tv| {
        if (validateThinkingObjectDisabled(tv)) |r| return r;
    }
    if (root.get("reasoning")) |rv| {
        if (validateReasoningObjectDisabled(rv)) |r| return r;
    }
    if (root.get("output_config")) |oc| {
        if (validateOutputConfigDisabled(oc)) |r| return r;
    }
    inline for (.{ "reasoning_effort", "effort" }) |ek| {
        if (root.get(ek)) |re| {
            if (isActiveReasoningEffort(re)) return .{ .msg = "Reasoning effort must be disabled when hydrating a MongrelKV page" };
        }
    }
    inline for (.{ "reasoning_budget_tokens", "reasoning_budget", "thinking_budget", "thinking_budget_tokens", "max_thinking_tokens", "budget_tokens" }) |bk| {
        if (root.get(bk)) |bv| {
            if (validateDisabledBudgetField(bv, "Thinking/reasoning token budget must be 0 when hydrating a MongrelKV page", "Thinking/reasoning token budget must be an integer when hydrating a MongrelKV page")) |r| return r;
        }
    }
    return null;
}

fn isActiveReasoningEffort(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .string => |s| blk: {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) break :blk false;
            if (std.ascii.eqlIgnoreCase(trimmed, "none") or std.ascii.eqlIgnoreCase(trimmed, "off")) break :blk false;
            break :blk true;
        },
        else => true,
    };
}

fn parseJsonI64(v: std.json.Value) ?i64 {
    return switch (v) {
        .integer => |i| i,
        .number_string => |s| std.fmt.parseInt(i64, s, 10) catch null,
        else => null,
    };
}
