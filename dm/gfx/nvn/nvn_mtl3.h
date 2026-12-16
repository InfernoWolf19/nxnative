// Metal 3 compatibility proxy layer for the NVN backend (iOS 16-25 and DM_FORCE_METAL3=1).
// Included by nvn_mtl.m right before nvn_rec.h.
#ifndef DM_NVN_MTL3_H
#define DM_NVN_MTL3_H

static int g_mtl3;
static id g_mtl3_res_global, g_mtl3_snap_res_global;   // aliases of g_res / g_snap_res for encoders

static int g_mtl3_has_mesh_v = -1;
static inline int mtl3_has_mesh(void) {
    if (__builtin_expect(g_mtl3_has_mesh_v >= 0, 1)) return g_mtl3_has_mesh_v;
    g_mtl3_has_mesh_v = g_dev && ([g_dev supportsFamily:MTLGPUFamilyApple8] || [g_dev supportsFamily:MTLGPUFamilyMac2]);
    return g_mtl3_has_mesh_v;
}

// ---------- GPU resource registries (MTLBuffer gpuAddress -> MTLBuffer+offset, MTLResourceID -> MTLTexture / MTLSamplerState) ----------
typedef struct { uint64_t base, end; __unsafe_unretained id<MTLBuffer> buf; } mtl3_buf_ent;
static mtl3_buf_ent *g_mtl3_bufs;
static size_t g_mtl3_nbuf, g_mtl3_cbuf;
static pthread_rwlock_t g_mtl3_bmu = PTHREAD_RWLOCK_INITIALIZER;
static _Atomic uint64_t g_mtl3_bgen = 1;
typedef struct {
    uint64_t gen;
    struct { uint64_t base, end; __unsafe_unretained id<MTLBuffer> buf; } e[16];
    int next;
} mtl3_buf_tls;
static _Thread_local mtl3_buf_tls g_mtl3_btls;

static size_t mtl3_buf_lower_bound(uint64_t base) {
    size_t lo = 0, hi = g_mtl3_nbuf;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (g_mtl3_bufs[mid].base < base) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void mtl3_buf_reg(id<MTLBuffer> b) {
    if (!g_mtl3 || !b) return;
    uint64_t base = b.gpuAddress, len = b.length;
    if (!base || !len) return;
    uint64_t end = base + len;
    pthread_rwlock_wrlock(&g_mtl3_bmu);
    size_t idx = mtl3_buf_lower_bound(base);
    if (idx < g_mtl3_nbuf && g_mtl3_bufs[idx].base == base && g_mtl3_bufs[idx].buf == b && g_mtl3_bufs[idx].end == end) {
        pthread_rwlock_unlock(&g_mtl3_bmu);
        return;
    }
    // Drop any stale overlapping entry (e.g. an address reused by Metal after buffer deallocation)
    int changed = 0;
    for (size_t i = idx > 0 ? idx - 1 : 0; i < g_mtl3_nbuf;) {
        if (g_mtl3_bufs[i].end > base && g_mtl3_bufs[i].base < end) {
            memmove(&g_mtl3_bufs[i], &g_mtl3_bufs[i + 1], (g_mtl3_nbuf - i - 1) * sizeof *g_mtl3_bufs);
            g_mtl3_nbuf--;
            changed = 1;
        } else if (g_mtl3_bufs[i].base >= end) {
            break;
        } else {
            i++;
        }
    }
    if (changed) atomic_fetch_add_explicit(&g_mtl3_bgen, 1, memory_order_release);
    if (g_mtl3_nbuf == g_mtl3_cbuf) {
        g_mtl3_cbuf = g_mtl3_cbuf ? g_mtl3_cbuf * 2 : 256;
        g_mtl3_bufs = realloc_or_die(g_mtl3_bufs, g_mtl3_cbuf * sizeof *g_mtl3_bufs, "mtl3 buffer registry");
    }
    idx = mtl3_buf_lower_bound(base);
    if (idx < g_mtl3_nbuf) memmove(&g_mtl3_bufs[idx + 1], &g_mtl3_bufs[idx], (g_mtl3_nbuf - idx) * sizeof *g_mtl3_bufs);
    g_mtl3_bufs[idx] = (mtl3_buf_ent){base, end, b};
    g_mtl3_nbuf++;
    pthread_rwlock_unlock(&g_mtl3_bmu);
}

static void mtl3_buf_unreg(id<MTLBuffer> b) {
    if (!g_mtl3 || !b) return;
    uint64_t base = b.gpuAddress;
    if (!base) return;
    pthread_rwlock_wrlock(&g_mtl3_bmu);
    size_t idx = mtl3_buf_lower_bound(base);
    if (idx < g_mtl3_nbuf && g_mtl3_bufs[idx].base == base && g_mtl3_bufs[idx].buf == b) {
        memmove(&g_mtl3_bufs[idx], &g_mtl3_bufs[idx + 1], (g_mtl3_nbuf - idx - 1) * sizeof *g_mtl3_bufs);
        g_mtl3_nbuf--;
        atomic_fetch_add_explicit(&g_mtl3_bgen, 1, memory_order_release);
    }
    pthread_rwlock_unlock(&g_mtl3_bmu);
}

static int mtl3_buf_lookup(uint64_t gpu, __unsafe_unretained id<MTLBuffer> *out_buf, NSUInteger *out_off) {
    if (!gpu) { *out_buf = nil; *out_off = 0; return 1; }
    uint64_t gen = atomic_load_explicit(&g_mtl3_bgen, memory_order_acquire);
    if (__builtin_expect(g_mtl3_btls.gen == gen, 1)) {
        if (__builtin_expect(gpu >= g_mtl3_btls.e[0].base && gpu < g_mtl3_btls.e[0].end, 1)) {
            *out_buf = g_mtl3_btls.e[0].buf;
            *out_off = (NSUInteger)(gpu - g_mtl3_btls.e[0].base);
            return 1;
        }
        for (int i = 1; i < 16; i++) {
            if (gpu >= g_mtl3_btls.e[i].base && gpu < g_mtl3_btls.e[i].end) {
                __auto_type hit = g_mtl3_btls.e[i];
                g_mtl3_btls.e[i] = g_mtl3_btls.e[0];
                g_mtl3_btls.e[0] = hit;
                *out_buf = hit.buf;
                *out_off = (NSUInteger)(gpu - hit.base);
                return 1;
            }
        }
    } else {
        memset(&g_mtl3_btls, 0, sizeof g_mtl3_btls);
        g_mtl3_btls.gen = gen;
    }
    pthread_rwlock_rdlock(&g_mtl3_bmu);
    size_t lo = 0, hi = g_mtl3_nbuf;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (g_mtl3_bufs[mid].base <= gpu) lo = mid + 1;
        else hi = mid;
    }
    int ok = 0;
    if (lo > 0) {
        mtl3_buf_ent e = g_mtl3_bufs[lo - 1];
        if (gpu >= e.base && gpu < e.end) {
            *out_buf = e.buf;
            *out_off = (NSUInteger)(gpu - e.base);
            if (g_mtl3_btls.e[0].buf) {
                int slot = 1 + (g_mtl3_btls.next++ % 15);
                g_mtl3_btls.e[slot] = g_mtl3_btls.e[0];
            }
            g_mtl3_btls.e[0].base = e.base;
            g_mtl3_btls.e[0].end = e.end;
            g_mtl3_btls.e[0].buf = e.buf;
            ok = 1;
        }
    }
    pthread_rwlock_unlock(&g_mtl3_bmu);
    if (!ok) { *out_buf = nil; *out_off = 0; }
    return ok;
}

// Open-addressed hash map for MTLResourceID._impl -> id (textures and samplers)
typedef struct { uint64_t key; __unsafe_unretained id obj; } mtl3_id_ent;
typedef struct { mtl3_id_ent *tab; size_t cap, count; pthread_rwlock_t mu; } mtl3_id_map;
static mtl3_id_map g_mtl3_tex_map = {NULL, 0, 0, PTHREAD_RWLOCK_INITIALIZER};
static mtl3_id_map g_mtl3_samp_map = {NULL, 0, 0, PTHREAD_RWLOCK_INITIALIZER};

static inline uint64_t mtl3_hash64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x ? x : 1;
}

static void mtl3_id_map_grow(mtl3_id_map *m) {
    size_t ncap = m->cap ? m->cap * 2 : 1024;
    mtl3_id_ent *nt = calloc(ncap, sizeof *nt);
    if (!nt) MDIE("mtl3 resource id map");
    size_t mask = ncap - 1;
    for (size_t i = 0; i < m->cap; i++) {
        uint64_t k = m->tab[i].key;
        if (!k || k == UINT64_MAX) continue;
        size_t j = (size_t)mtl3_hash64(k) & mask;
        while (nt[j].key) j = (j + 1) & mask;
        nt[j] = m->tab[i];
    }
    free(m->tab);
    m->tab = nt; m->cap = ncap;
    size_t alive = 0;
    for (size_t i = 0; i < m->cap; i++) if (m->tab[i].key) alive++;
    m->count = alive;
}

static void mtl3_id_map_put(mtl3_id_map *m, uint64_t key, __unsafe_unretained id obj) {
    if (!key || key == UINT64_MAX || !obj) return;
    pthread_rwlock_wrlock(&m->mu);
    if ((m->count + 1) * 10 >= m->cap * 7) mtl3_id_map_grow(m);
    size_t mask = m->cap - 1, j = (size_t)mtl3_hash64(key) & mask, tomb = SIZE_MAX;
    for (;;) {
        uint64_t k = m->tab[j].key;
        if (k == key) { m->tab[j].obj = obj; pthread_rwlock_unlock(&m->mu); return; }
        if (k == 0) {
            size_t dst = tomb != SIZE_MAX ? tomb : j;
            m->tab[dst] = (mtl3_id_ent){key, obj};
            if (tomb == SIZE_MAX) m->count++;
            pthread_rwlock_unlock(&m->mu);
            return;
        }
        if (k == UINT64_MAX && tomb == SIZE_MAX) tomb = j;
        j = (j + 1) & mask;
    }
}

static void mtl3_id_map_del(mtl3_id_map *m, uint64_t key, __unsafe_unretained id obj) {
    if (!key || key == UINT64_MAX || !m->cap) return;
    pthread_rwlock_wrlock(&m->mu);
    if (!m->cap) { pthread_rwlock_unlock(&m->mu); return; }
    size_t mask = m->cap - 1, j = (size_t)mtl3_hash64(key) & mask;
    for (;;) {
        uint64_t k = m->tab[j].key;
        if (k == 0) break;
        if (k == key && (!obj || m->tab[j].obj == obj)) {
            m->tab[j].key = UINT64_MAX;
            m->tab[j].obj = nil;
            break;
        }
        j = (j + 1) & mask;
    }
    pthread_rwlock_unlock(&m->mu);
}

static id mtl3_id_map_get(mtl3_id_map *m, uint64_t key) {
    if (!key || key == UINT64_MAX || !m->cap) return nil;
    pthread_rwlock_rdlock(&m->mu);
    if (!m->cap) { pthread_rwlock_unlock(&m->mu); return nil; }
    size_t mask = m->cap - 1, j = (size_t)mtl3_hash64(key) & mask;
    id out = nil;
    for (;;) {
        uint64_t k = m->tab[j].key;
        if (k == 0) break;
        if (k == key) { out = m->tab[j].obj; break; }
        j = (j + 1) & mask;
    }
    pthread_rwlock_unlock(&m->mu);
    return out;
}

static inline void mtl3_tex_reg(__unsafe_unretained id<MTLTexture> t) {
    if (g_mtl3 && t) mtl3_id_map_put(&g_mtl3_tex_map, t.gpuResourceID._impl, t);
}
static inline void mtl3_tex_unreg(__unsafe_unretained id<MTLTexture> t) {
    if (g_mtl3 && t) mtl3_id_map_del(&g_mtl3_tex_map, t.gpuResourceID._impl, t);
}
static inline id<MTLTexture> mtl3_tex_lookup(uint64_t rid) {
    return (id<MTLTexture>)mtl3_id_map_get(&g_mtl3_tex_map, rid);
}
static inline void mtl3_samp_reg(__unsafe_unretained id<MTLSamplerState> s) {
    if (g_mtl3 && s) mtl3_id_map_put(&g_mtl3_samp_map, s.gpuResourceID._impl, s);
}
static inline id<MTLSamplerState> mtl3_samp_lookup(uint64_t rid) {
    return (id<MTLSamplerState>)mtl3_id_map_get(&g_mtl3_samp_map, rid);
}

static inline uint64_t mtl3_tex_rid(__unsafe_unretained id<MTLTexture> t) {
    if (!t) return 0;
    uint64_t rid = t.gpuResourceID._impl;
    if (g_mtl3) mtl3_id_map_put(&g_mtl3_tex_map, rid, t);
    return rid;
}
static inline MTLResourceID mtl3_tex_id(__unsafe_unretained id<MTLTexture> t) {
    return (MTLResourceID){mtl3_tex_rid(t)};
}
static inline uint64_t mtl3_samp_rid(__unsafe_unretained id<MTLSamplerState> s) {
    if (!s) return 0;
    uint64_t rid = s.gpuResourceID._impl;
    if (g_mtl3) mtl3_id_map_put(&g_mtl3_samp_map, rid, s);
    return rid;
}
static inline MTLResourceID mtl3_samp_id(__unsafe_unretained id<MTLSamplerState> s) {
    return (MTLResourceID){mtl3_samp_rid(s)};
}

// ---------- Function descriptors (Metal 4 or Metal 3 proxy) ----------
@interface DmMtl3LibraryFunctionDescriptor : NSObject
@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, copy) NSString *name;
@end
@implementation DmMtl3LibraryFunctionDescriptor @end

@interface DmMtl3SpecializedFunctionDescriptor : NSObject
@property (nonatomic, strong) id functionDescriptor;
@property (nonatomic, copy) MTLFunctionConstantValues *constantValues;
@end
@implementation DmMtl3SpecializedFunctionDescriptor @end

static inline id dm_lib_fn_desc(id<MTLLibrary> lib, NSString *name) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) {
            MTL4LibraryFunctionDescriptor *ld = [MTL4LibraryFunctionDescriptor new];
            ld.library = lib; ld.name = name; return ld;
        }
    }
    DmMtl3LibraryFunctionDescriptor *ld = [DmMtl3LibraryFunctionDescriptor new];
    ld.library = lib; ld.name = name; return ld;
}
static inline id dm_spec_fn_desc(id fd, MTLFunctionConstantValues *cv) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) {
            MTL4SpecializedFunctionDescriptor *sd = [MTL4SpecializedFunctionDescriptor new];
            sd.functionDescriptor = fd; sd.constantValues = cv; return sd;
        }
    }
    DmMtl3SpecializedFunctionDescriptor *sd = [DmMtl3SpecializedFunctionDescriptor new];
    sd.functionDescriptor = fd; sd.constantValues = cv; return sd;
}
static inline int dm_is_spec_fn_desc(id fd) {
    if (!fd) return 0;
    if ([fd isKindOfClass:[DmMtl3SpecializedFunctionDescriptor class]]) return 1;
    if (@available(iOS 26.0, macOS 26.0, *)) return [fd isKindOfClass:MTL4SpecializedFunctionDescriptor.class];
    return 0;
}
static inline int dm_is_lib_fn_desc(id fd) {
    if (!fd) return 0;
    if ([fd isKindOfClass:[DmMtl3LibraryFunctionDescriptor class]]) return 1;
    if (@available(iOS 26.0, macOS 26.0, *)) return [fd isKindOfClass:MTL4LibraryFunctionDescriptor.class];
    return 0;
}

// ---------- DmMtl3ResidencySet ----------
// Separates allocations into read-only textures, writable textures, buffers, and heaps
// so encoders only declare what shaders actually read/write instead of marking everything Read|Write.
enum {
    MTL3_GLOB_TEX_RO = 1 << 0,
    MTL3_GLOB_IMG_RW = 1 << 1,
    MTL3_GLOB_BUF_RO = 1 << 2,
    MTL3_GLOB_BUF_RW = 1 << 3,
    MTL3_GLOB_ALL    = MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW | MTL3_GLOB_BUF_RO | MTL3_GLOB_BUF_RW,
};
enum { MTL3_RS_TEX_RO = 0, MTL3_RS_TEX_RW = 1, MTL3_RS_BUF = 2, MTL3_RS_HEAP = 3 };
enum {
    MTL3_BKT_TEX_RO = 1 << 0,
    MTL3_BKT_TEX_RW = 1 << 1,
    MTL3_BKT_BUF    = 1 << 2,
    MTL3_BKT_HEAP   = 1 << 3,
};
typedef struct { uintptr_t ptr; uint32_t idx1; uint8_t bucket; } mtl3_rs_slot;

static int g_mtl3_res_all_v = -1;
static inline int mtl3_res_all(void) {
    if (__builtin_expect(g_mtl3_res_all_v >= 0, 1)) return g_mtl3_res_all_v;
    const char *e = getenv("DM_MTL3_RES_ALL");
    g_mtl3_res_all_v = e && atoi(e) > 0;
    return g_mtl3_res_all_v;
}

@interface DmMtl3ResidencySet : NSObject {
    os_unfair_lock _lk;
    __unsafe_unretained id<MTLResource> *_texRo;
    uint32_t _ntexRo, _ctexRo;
    __unsafe_unretained id<MTLResource> *_texRw;
    uint32_t _ntexRw, _ctexRw;
    __unsafe_unretained id<MTLResource> *_bufs;
    uint32_t _nbufs, _cbufs;
    __unsafe_unretained id<MTLHeap> *_heaps;
    uint32_t _nheaps, _cheaps;
    mtl3_rs_slot *_tab;
    size_t _cap, _used;
    uint64_t _bytes;
    _Atomic uint32_t _total;
}
- (void)addAllocation:(id<MTLAllocation>)allocation;
- (void)addAllocations:(const id<MTLAllocation> *)allocations count:(NSUInteger)count;
- (void)removeAllocation:(id<MTLAllocation>)allocation;
- (void)removeAllocations:(const id<MTLAllocation> *)allocations count:(NSUInteger)count;
- (void)commit;
- (NSArray<id<MTLAllocation>> *)allAllocations;
- (NSUInteger)allocationCount;
- (uint64_t)allocatedSize;
- (void)applyBuckets:(uint8_t)dirtyBuckets rwMask:(uint8_t)cumMask toRenderEncoder:(id<MTLRenderCommandEncoder>)re texRoSt:(MTLRenderStages)sRo texRwSt:(MTLRenderStages)sRw bufSt:(MTLRenderStages)sBuf heapSt:(MTLRenderStages)sHeap;
- (void)applyBuckets:(uint8_t)dirtyBuckets rwMask:(uint8_t)cumMask toComputeEncoder:(id<MTLComputeCommandEncoder>)ce;
- (void)applyGlobalMask:(uint8_t)mask toRenderEncoder:(id<MTLRenderCommandEncoder>)re stages:(MTLRenderStages)stages;
- (void)applyGlobalMask:(uint8_t)mask toComputeEncoder:(id<MTLComputeCommandEncoder>)ce;
- (void)applyToRenderEncoder:(id<MTLRenderCommandEncoder>)re;
- (void)applyToComputeEncoder:(id<MTLComputeCommandEncoder>)ce;
@end

static inline uint64_t mtl3_ptr_hash(uintptr_t p) { return mtl3_hash64((uint64_t)p); }

@implementation DmMtl3ResidencySet
- (instancetype)init {
    if ((self = [super init])) _lk = OS_UNFAIR_LOCK_INIT;
    return self;
}
- (void)dealloc {
    for (uint32_t i = 0; i < _ntexRo; i++) CFRelease((__bridge CFTypeRef)_texRo[i]);
    for (uint32_t i = 0; i < _ntexRw; i++) CFRelease((__bridge CFTypeRef)_texRw[i]);
    for (uint32_t i = 0; i < _nbufs; i++) CFRelease((__bridge CFTypeRef)_bufs[i]);
    for (uint32_t i = 0; i < _nheaps; i++) CFRelease((__bridge CFTypeRef)_heaps[i]);
    free(_texRo); free(_texRw); free(_bufs); free(_heaps); free(_tab);
}
- (void)_growMap {
    size_t ncap = _cap ? _cap * 2 : 512;
    mtl3_rs_slot *nt = calloc(ncap, sizeof *nt);
    if (!nt) MDIE("DmMtl3ResidencySet map");
    size_t mask = ncap - 1;
    for (size_t i = 0; i < _cap; i++) {
        uintptr_t p = _tab[i].ptr;
        if (!p || p == UINTPTR_MAX) continue;
        size_t j = (size_t)mtl3_ptr_hash(p) & mask;
        while (nt[j].ptr) j = (j + 1) & mask;
        nt[j] = _tab[i];
    }
    free(_tab); _tab = nt; _cap = ncap;
    size_t alive = 0;
    for (size_t i = 0; i < _cap; i++) if (_tab[i].ptr) alive++;
    _used = alive;
}
- (void)_mapSet:(uintptr_t)p idx1:(uint32_t)idx1 bucket:(uint8_t)bucket {
    if ((_used + 1) * 10 >= _cap * 7) [self _growMap];
    size_t mask = _cap - 1, j = (size_t)mtl3_ptr_hash(p) & mask, tomb = SIZE_MAX;
    for (;;) {
        uintptr_t q = _tab[j].ptr;
        if (q == p) { _tab[j].idx1 = idx1; _tab[j].bucket = bucket; return; }
        if (q == 0) {
            size_t d = tomb != SIZE_MAX ? tomb : j;
            _tab[d] = (mtl3_rs_slot){p, idx1, bucket};
            if (tomb == SIZE_MAX) _used++;
            return;
        }
        if (q == UINTPTR_MAX && tomb == SIZE_MAX) tomb = j;
        j = (j + 1) & mask;
    }
}
- (BOOL)_mapFind:(uintptr_t)p slotOut:(size_t *)slotOut {
    if (!_cap) return NO;
    size_t mask = _cap - 1, j = (size_t)mtl3_ptr_hash(p) & mask;
    for (;;) {
        uintptr_t q = _tab[j].ptr;
        if (q == 0) return NO;
        if (q == p) { if (slotOut) *slotOut = j; return YES; }
        j = (j + 1) & mask;
    }
}
- (void)addAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return;
    uintptr_t p = (uintptr_t)(__bridge void *)allocation;
    int is_buf = [(id)allocation conformsToProtocol:@protocol(MTLBuffer)];
    int is_tex = !is_buf && [(id)allocation conformsToProtocol:@protocol(MTLTexture)];
    int is_heap = !is_buf && !is_tex && [(id)allocation conformsToProtocol:@protocol(MTLHeap)];
    if (is_buf) mtl3_buf_reg((id<MTLBuffer>)allocation);
    else if (is_tex) mtl3_tex_reg((id<MTLTexture>)allocation);
    os_unfair_lock_lock(&_lk);
    if ([self _mapFind:p slotOut:NULL]) { os_unfair_lock_unlock(&_lk); return; }
    uint64_t sz = is_heap ? ((id<MTLHeap>)allocation).size : (is_tex && ((id<MTLTexture>)allocation).buffer) ? 0 : ((id<MTLResource>)allocation).allocatedSize;
    CFBridgingRetain(allocation);
    if (is_heap) {
        if (_nheaps == _cheaps) { _cheaps = _cheaps ? _cheaps * 2 : 64; void *np = realloc_or_die(_heaps, _cheaps * sizeof *_heaps, "mtl3 heaps"); memcpy(&_heaps, &np, sizeof _heaps); }
        _heaps[_nheaps] = (__bridge id<MTLHeap>)(void *)p;
        [self _mapSet:p idx1:_nheaps + 1 bucket:MTL3_RS_HEAP];
        _nheaps++;
    } else if (is_buf) {
        if (_nbufs == _cbufs) { _cbufs = _cbufs ? _cbufs * 2 : 256; void *np = realloc_or_die(_bufs, _cbufs * sizeof *_bufs, "mtl3 bufs"); memcpy(&_bufs, &np, sizeof _bufs); }
        _bufs[_nbufs] = (__bridge id<MTLResource>)(void *)p;
        [self _mapSet:p idx1:_nbufs + 1 bucket:MTL3_RS_BUF];
        _nbufs++;
    } else if (is_tex && (((id<MTLTexture>)allocation).usage & MTLTextureUsageShaderWrite)) {
        if (_ntexRw == _ctexRw) { _ctexRw = _ctexRw ? _ctexRw * 2 : 128; void *np = realloc_or_die(_texRw, _ctexRw * sizeof *_texRw, "mtl3 texRw"); memcpy(&_texRw, &np, sizeof _texRw); }
        _texRw[_ntexRw] = (__bridge id<MTLResource>)(void *)p;
        [self _mapSet:p idx1:_ntexRw + 1 bucket:MTL3_RS_TEX_RW];
        _ntexRw++;
    } else {
        if (_ntexRo == _ctexRo) { _ctexRo = _ctexRo ? _ctexRo * 2 : 256; void *np = realloc_or_die(_texRo, _ctexRo * sizeof *_texRo, "mtl3 texRo"); memcpy(&_texRo, &np, sizeof _texRo); }
        _texRo[_ntexRo] = (__bridge id<MTLResource>)(void *)p;
        [self _mapSet:p idx1:_ntexRo + 1 bucket:MTL3_RS_TEX_RO];
        _ntexRo++;
    }
    _bytes += sz;
    atomic_store_explicit(&_total, _ntexRo + _ntexRw + _nbufs + _nheaps, memory_order_relaxed);
    os_unfair_lock_unlock(&_lk);
}
- (void)addAllocations:(const id<MTLAllocation> *)allocations count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) [self addAllocation:allocations[i]];
}
- (void)removeAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return;
    uintptr_t p = (uintptr_t)(__bridge void *)allocation;
    int is_buf = [(id)allocation conformsToProtocol:@protocol(MTLBuffer)];
    int is_tex = !is_buf && [(id)allocation conformsToProtocol:@protocol(MTLTexture)];
    if (is_buf) mtl3_buf_unreg((id<MTLBuffer>)allocation);
    else if (is_tex) mtl3_tex_unreg((id<MTLTexture>)allocation);
    os_unfair_lock_lock(&_lk);
    size_t slot = 0;
    if (![self _mapFind:p slotOut:&slot]) { os_unfair_lock_unlock(&_lk); return; }
    uint32_t idx = _tab[slot].idx1 - 1;
    uint8_t bucket = _tab[slot].bucket;
    _tab[slot].ptr = UINTPTR_MAX;
    uint64_t sz = (bucket == MTL3_RS_HEAP) ? ((id<MTLHeap>)allocation).size : (is_tex && ((id<MTLTexture>)allocation).buffer) ? 0 : ((id<MTLResource>)allocation).allocatedSize;
    if (_bytes >= sz) _bytes -= sz; else _bytes = 0;
    if (bucket == MTL3_RS_HEAP) {
        uint32_t last = --_nheaps;
        if (idx < last) { id<MTLHeap> moved = _heaps[last]; _heaps[idx] = moved; [self _mapSet:(uintptr_t)(__bridge void *)moved idx1:idx + 1 bucket:bucket]; }
    } else {
        __unsafe_unretained id<MTLResource> *arr = bucket == MTL3_RS_BUF ? _bufs : bucket == MTL3_RS_TEX_RW ? _texRw : _texRo;
        uint32_t *cnt = bucket == MTL3_RS_BUF ? &_nbufs : bucket == MTL3_RS_TEX_RW ? &_ntexRw : &_ntexRo;
        uint32_t last = --(*cnt);
        if (idx < last) { id<MTLResource> moved = arr[last]; arr[idx] = moved; [self _mapSet:(uintptr_t)(__bridge void *)moved idx1:idx + 1 bucket:bucket]; }
    }
    atomic_store_explicit(&_total, _ntexRo + _ntexRw + _nbufs + _nheaps, memory_order_relaxed);
    os_unfair_lock_unlock(&_lk);
    CFRelease((__bridge CFTypeRef)allocation);
}
- (void)removeAllocations:(const id<MTLAllocation> *)allocations count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; i++) [self removeAllocation:allocations[i]];
}
- (void)commit {}
- (NSArray<id<MTLAllocation>> *)allAllocations {
    os_unfair_lock_lock(&_lk);
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:_ntexRo + _ntexRw + _nbufs + _nheaps];
    for (uint32_t i = 0; i < _ntexRo; i++) [arr addObject:_texRo[i]];
    for (uint32_t i = 0; i < _ntexRw; i++) [arr addObject:_texRw[i]];
    for (uint32_t i = 0; i < _nbufs; i++) [arr addObject:_bufs[i]];
    for (uint32_t i = 0; i < _nheaps; i++) [arr addObject:_heaps[i]];
    os_unfair_lock_unlock(&_lk);
    return arr;
}
- (NSUInteger)allocationCount {
    os_unfair_lock_lock(&_lk);
    NSUInteger n = (NSUInteger)_ntexRo + (NSUInteger)_ntexRw + (NSUInteger)_nbufs + (NSUInteger)_nheaps;
    os_unfair_lock_unlock(&_lk);
    return n;
}
- (uint64_t)allocatedSize {
    os_unfair_lock_lock(&_lk);
    uint64_t b = _bytes;
    os_unfair_lock_unlock(&_lk);
    return b;
}
- (void)applyBuckets:(uint8_t)dirtyBuckets rwMask:(uint8_t)cumMask toRenderEncoder:(id<MTLRenderCommandEncoder>)re texRoSt:(MTLRenderStages)sRo texRwSt:(MTLRenderStages)sRw bufSt:(MTLRenderStages)sBuf heapSt:(MTLRenderStages)sHeap {
    if (!re || !dirtyBuckets || !atomic_load_explicit(&_total, memory_order_relaxed)) return;
    os_unfair_lock_lock(&_lk);
    if ((dirtyBuckets & MTL3_BKT_TEX_RO) && _ntexRo && sRo) [re useResources:_texRo count:_ntexRo usage:MTLResourceUsageRead stages:sRo];
    if ((dirtyBuckets & MTL3_BKT_TEX_RW) && _ntexRw && sRw) {
        MTLResourceUsage u = (cumMask & MTL3_GLOB_IMG_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [re useResources:_texRw count:_ntexRw usage:u stages:sRw];
    }
    if ((dirtyBuckets & MTL3_BKT_HEAP) && _nheaps && sHeap) [re useHeaps:_heaps count:_nheaps stages:sHeap];
    if ((dirtyBuckets & MTL3_BKT_BUF) && _nbufs && sBuf) {
        MTLResourceUsage u = (cumMask & MTL3_GLOB_BUF_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [re useResources:_bufs count:_nbufs usage:u stages:sBuf];
    }
    os_unfair_lock_unlock(&_lk);
}
- (void)applyBuckets:(uint8_t)dirtyBuckets rwMask:(uint8_t)cumMask toComputeEncoder:(id<MTLComputeCommandEncoder>)ce {
    if (!ce || !dirtyBuckets || !atomic_load_explicit(&_total, memory_order_relaxed)) return;
    os_unfair_lock_lock(&_lk);
    if ((dirtyBuckets & MTL3_BKT_TEX_RO) && _ntexRo) [ce useResources:_texRo count:_ntexRo usage:MTLResourceUsageRead];
    if ((dirtyBuckets & MTL3_BKT_TEX_RW) && _ntexRw) {
        MTLResourceUsage u = (cumMask & MTL3_GLOB_IMG_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [ce useResources:_texRw count:_ntexRw usage:u];
    }
    if ((dirtyBuckets & MTL3_BKT_HEAP) && _nheaps) [ce useHeaps:_heaps count:_nheaps];
    if ((dirtyBuckets & MTL3_BKT_BUF) && _nbufs) {
        MTLResourceUsage u = (cumMask & MTL3_GLOB_BUF_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [ce useResources:_bufs count:_nbufs usage:u];
    }
    os_unfair_lock_unlock(&_lk);
}
- (void)applyGlobalMask:(uint8_t)mask toRenderEncoder:(id<MTLRenderCommandEncoder>)re stages:(MTLRenderStages)stages {
    if (!re || !mask || !atomic_load_explicit(&_total, memory_order_relaxed)) return;
    os_unfair_lock_lock(&_lk);
    if (mask & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) {
        if (_ntexRo && (mask & MTL3_GLOB_TEX_RO)) [re useResources:_texRo count:_ntexRo usage:MTLResourceUsageRead stages:stages];
        if (_ntexRw) {
            MTLResourceUsage u = (mask & MTL3_GLOB_IMG_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
            [re useResources:_texRw count:_ntexRw usage:u stages:stages];
        }
        if (_nheaps) [re useHeaps:_heaps count:_nheaps stages:stages];
    }
    if (mask & (MTL3_GLOB_BUF_RO | MTL3_GLOB_BUF_RW)) {
        if (_nbufs) {
            MTLResourceUsage u = (mask & MTL3_GLOB_BUF_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
            [re useResources:_bufs count:_nbufs usage:u stages:stages];
        }
    }
    os_unfair_lock_unlock(&_lk);
}
- (void)applyGlobalMask:(uint8_t)mask toComputeEncoder:(id<MTLComputeCommandEncoder>)ce {
    if (!ce || !mask || !atomic_load_explicit(&_total, memory_order_relaxed)) return;
    os_unfair_lock_lock(&_lk);
    if (mask & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) {
        if (_ntexRo && (mask & MTL3_GLOB_TEX_RO)) [ce useResources:_texRo count:_ntexRo usage:MTLResourceUsageRead];
        if (_ntexRw) {
            MTLResourceUsage u = (mask & MTL3_GLOB_IMG_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
            [ce useResources:_texRw count:_ntexRw usage:u];
        }
        if (_nheaps) [ce useHeaps:_heaps count:_nheaps];
    }
    if (mask & (MTL3_GLOB_BUF_RO | MTL3_GLOB_BUF_RW)) {
        if (_nbufs) {
            MTLResourceUsage u = (mask & MTL3_GLOB_BUF_RW) ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
            [ce useResources:_bufs count:_nbufs usage:u];
        }
    }
    os_unfair_lock_unlock(&_lk);
}
- (void)applyToRenderEncoder:(id<MTLRenderCommandEncoder>)re {
    MTLRenderStages stages = MTLRenderStageVertex | MTLRenderStageFragment;
    if (mtl3_has_mesh()) stages |= MTLRenderStageObject | MTLRenderStageMesh;
    [self applyGlobalMask:MTL3_GLOB_ALL toRenderEncoder:re stages:stages];
}
- (void)applyToComputeEncoder:(id<MTLComputeCommandEncoder>)ce {
    [self applyGlobalMask:MTL3_GLOB_ALL toComputeEncoder:ce];
}
@end

// ---------- Commit feedback / options / allocator ----------
@interface DmMtl3CommitFeedback : NSObject { @public CFTimeInterval t0, t1; NSError *err; }
@end
@implementation DmMtl3CommitFeedback
- (CFTimeInterval)GPUStartTime { return t0; }
- (CFTimeInterval)GPUEndTime { return t1; }
- (NSError *)error { return err; }
@end

@interface DmMtl3CommitOptions : NSObject { @public NSMutableArray *blocks; }
- (void)addFeedbackHandler:(void (^)(id))b;
@end
@implementation DmMtl3CommitOptions
- (instancetype)init { if ((self = [super init])) blocks = [NSMutableArray array]; return self; }
- (void)addFeedbackHandler:(void (^)(id))b { if (b) [blocks addObject:[b copy]]; }
@end

@interface DmMtl3CommandAllocator : NSObject
@property (nonatomic, copy) NSString *label;
- (uint64_t)allocatedSize;
- (void)reset;
@end
@implementation DmMtl3CommandAllocator
- (uint64_t)allocatedSize { return 0; }
- (void)reset {}
@end

// ---------- DmMtl3ArgumentTable ----------
@interface DmMtl3ArgumentTable : NSObject {
@public
    __strong id<MTLBuffer> _buf[32];
    NSUInteger _bufOff[32];
    uint64_t _bufGpu[32];
    uint64_t _bgen;
    uint32_t _bufGen[32], _bufMask;
    __strong id<MTLTexture> _tex[32];
    uint32_t _texGen[32], _texMask;
    __strong id<MTLSamplerState> _samp[16];
    uint32_t _sampGen[16], _sampMask;
    uint32_t _gen;
}
- (void)setAddress:(uint64_t)gpu atIndex:(NSUInteger)i;
- (void)setAddress:(uint64_t)gpu attributeStride:(NSUInteger)stride atIndex:(NSUInteger)i;
- (void)setTexture:(MTLResourceID)t atIndex:(NSUInteger)i;
- (void)setSamplerState:(MTLResourceID)s atIndex:(NSUInteger)i;
- (void)setResource:(MTLResourceID)r atBufferIndex:(NSUInteger)i;
@end

static inline void mtl3_at_set_addr(__unsafe_unretained DmMtl3ArgumentTable *t, uint64_t gpu, NSUInteger i) {
    if (__builtin_expect(!t || i >= 31, 0)) return;
    uint64_t gen = atomic_load_explicit(&g_mtl3_bgen, memory_order_acquire);
    if (__builtin_expect(t->_bgen == gen, 1)) {
        if (gpu ? ((t->_bufMask & (1u << i)) && t->_bufGpu[i] == gpu) : !(t->_bufMask & (1u << i))) return;
    } else {
        memset(t->_bufGpu, 0, sizeof t->_bufGpu);
        t->_bgen = gen;
    }
    __unsafe_unretained id<MTLBuffer> b = nil; NSUInteger off = 0;
    if (gpu && !mtl3_buf_lookup(gpu, &b, &off)) {
        static int once;
        if (once++ < 16) MLOG("[RED] mtl3: unregistered GPU buffer address %#llx at slot %lu", (unsigned long long)gpu, (unsigned long)i);
    }
    if (t->_buf[i] != b) t->_buf[i] = b;
    t->_bufOff[i] = off;
    t->_bufGpu[i] = b ? gpu : 0;
    if (b) t->_bufMask |= (1u << i); else t->_bufMask &= ~(1u << i);
    t->_bufGen[i] = ++t->_gen;
}

@implementation DmMtl3ArgumentTable
- (void)setAddress:(uint64_t)gpu atIndex:(NSUInteger)i {
    mtl3_at_set_addr(self, gpu, i);
}
- (void)setAddress:(uint64_t)gpu attributeStride:(NSUInteger)stride atIndex:(NSUInteger)i {
    (void)stride;
    mtl3_at_set_addr(self, gpu, i);
}
- (void)setTexture:(MTLResourceID)t atIndex:(NSUInteger)i {
    if (i >= 32) return;
    id<MTLTexture> tex = t._impl ? mtl3_tex_lookup(t._impl) : nil;
    if (t._impl && !tex) {
        static int once;
        if (once++ < 16) MLOG("[RED] mtl3: unregistered texture resource ID %#llx at slot %lu", (unsigned long long)t._impl, (unsigned long)i);
    }
    if (_tex[i] != tex) _tex[i] = tex;
    if (tex) _texMask |= (1u << i); else _texMask &= ~(1u << i);
    _texGen[i] = ++_gen;
}
- (void)setSamplerState:(MTLResourceID)s atIndex:(NSUInteger)i {
    if (i >= 16) return;
    id<MTLSamplerState> ss = s._impl ? mtl3_samp_lookup(s._impl) : nil;
    if (s._impl && !ss) {
        static int once;
        if (once++ < 16) MLOG("[RED] mtl3: unregistered sampler resource ID %#llx at slot %lu", (unsigned long long)s._impl, (unsigned long)i);
    }
    if (_samp[i] != ss) _samp[i] = ss;
    if (ss) _sampMask |= (1u << i); else _sampMask &= ~(1u << i);
    _sampGen[i] = ++_gen;
}
- (void)setResource:(MTLResourceID)r atBufferIndex:(NSUInteger)i { (void)r; (void)i; }
@end

static inline id mtl3_buf_from_gpu(uint64_t gpu, NSUInteger *off_out, const char *what) {
    __unsafe_unretained id<MTLBuffer> b = nil; NSUInteger off = 0;
    if (gpu && !mtl3_buf_lookup(gpu, &b, &off)) {
        static int once;
        if (once++ < 16) MLOG("[RED] mtl3: unregistered %s address %#llx", what, (unsigned long long)gpu);
    }
    *off_out = off;
    return b;
}

static inline __attribute__((noreturn)) void mtl3_missing(id o, SEL s) {
    MDIE("mtl3 proxy %s does not implement -%s", object_getClassName(o), sel_getName(s));
}

static inline MTLRenderStages mtl3_to_render_stages(MTLStages s, MTLRenderStages fallback) {
    MTLRenderStages out = 0;
    if (s & MTLStageVertex) out |= MTLRenderStageVertex;
    if (s & MTLStageFragment) out |= MTLRenderStageFragment;
    if (mtl3_has_mesh()) {
        if (s & MTLStageObject) out |= MTLRenderStageObject;
        if (s & MTLStageMesh) out |= MTLRenderStageMesh;
    }
    return out ? out : fallback;
}

// Per-encoder open-addressed deduplication table for useResource:/useHeap: with O(1) generation reset.
// Keeps repeated argument-buffer encodings within a pass from calling Metal's useResource: redundantly.
enum { MTL3_USE_CAP = 4096 };
typedef struct { uintptr_t ptr; uint32_t gen; uint8_t flags; } mtl3_use_ent;
typedef struct { mtl3_use_ent tab[MTL3_USE_CAP]; uint32_t gen; uint16_t used; uintptr_t owner; } mtl3_use_set;

static inline void mtl3_use_reset(mtl3_use_set *s, uintptr_t owner) {
    s->owner = owner;
    s->used = 0;
    if (++s->gen == 0) { memset(s->tab, 0, sizeof s->tab); s->gen = 1; }
}

static inline uint8_t mtl3_use_flags(MTLResourceUsage usage, MTLRenderStages stages) {
    uint8_t f = 0;
    if (usage & MTLResourceUsageRead) f |= 1;
    if (usage & MTLResourceUsageWrite) f |= 2;
    if (!f) f = 1;
    if (stages & MTLRenderStageVertex) f |= 4;
    if (stages & MTLRenderStageFragment) f |= 8;
    if (mtl3_has_mesh()) {
        if (stages & MTLRenderStageObject) f |= 16;
        if (stages & MTLRenderStageMesh) f |= 32;
    }
    return f;
}

static inline MTLRenderStages mtl3_flags_to_stages(uint8_t f) {
    MTLRenderStages s = 0;
    if (f & 4) s |= MTLRenderStageVertex;
    if (f & 8) s |= MTLRenderStageFragment;
    if (mtl3_has_mesh()) {
        if (f & 16) s |= MTLRenderStageObject;
        if (f & 32) s |= MTLRenderStageMesh;
    }
    return s;
}

static inline int mtl3_use_insert(mtl3_use_set *s, __unsafe_unretained id obj, uint8_t want, uint8_t *out_flags) {
    if (__builtin_expect(!s->gen, 0)) mtl3_use_reset(s, s->owner);
    uintptr_t p = (uintptr_t)(__bridge void *)obj;
    size_t mask = MTL3_USE_CAP - 1, j = (size_t)mtl3_ptr_hash(p) & mask;
    uint32_t gen = s->gen;
    for (;;) {
        if (s->tab[j].gen == gen && s->tab[j].ptr == p) {
            if ((s->tab[j].flags & want) == want) return 0;
            uint8_t nf = s->tab[j].flags | want;
            s->tab[j].flags = nf;
            if (out_flags) *out_flags = nf;
            return 1;
        }
        if (s->tab[j].gen != gen) {
            if (s->used < 3072) {
                s->tab[j] = (mtl3_use_ent){p, gen, want};
                s->used++;
            }
            if (out_flags) *out_flags = want;
            return 1;
        }
        j = (j + 1) & mask;
    }
}

static int g_mtl3_fence_all_v = -1;
static inline int mtl3_fence_all(void) {
    if (__builtin_expect(g_mtl3_fence_all_v >= 0, 1)) return g_mtl3_fence_all_v;
    const char *e = getenv("DM_MTL3_FENCE_ALL");
    g_mtl3_fence_all_v = e && atoi(e) > 0;
    return g_mtl3_fence_all_v;
}

static _Thread_local mtl3_use_set g_mtl3_re_use_tls;
static _Thread_local mtl3_use_set g_mtl3_ce_use_tls;

enum { MTL3_FENCE_RING = 8 };

static __strong id<MTLEvent> g_mtl3_aux_ev;
static _Atomic uint64_t g_mtl3_aux_seq;
static uint64_t g_mtl3_aux_waited;

static inline void mtl3_note_aux_signal(id<MTLEvent> ev, uint64_t val) {
    if (!g_mtl3 || !ev || !val) return;
    if (!g_mtl3_aux_ev) g_mtl3_aux_ev = ev;
    uint64_t cur = atomic_load_explicit(&g_mtl3_aux_seq, memory_order_relaxed);
    while (val > cur && !atomic_compare_exchange_weak_explicit(&g_mtl3_aux_seq, &cur, val, memory_order_release, memory_order_relaxed)) {}
}

@interface DmMtl3FenceChain : NSObject {
@public
    __strong id<MTLFence> _fences[MTL3_FENCE_RING];
    BOOL _hasPendingFence;
    int _pendingFenceIdx;
    MTLStages _pendingBeforeStages;
}
- (id<MTLFence>)fenceAt:(int)idx;
@end

@implementation DmMtl3FenceChain
- (id<MTLFence>)fenceAt:(int)idx {
    if (idx < 0 || idx >= MTL3_FENCE_RING) return nil;
    if (!_fences[idx] && g_dev) _fences[idx] = [g_dev newFence];
    return _fences[idx];
}
@end

@interface DmMtl3CommandBuffer : NSObject {
    id<MTLCommandQueue> _q;
    id<MTLCommandBuffer> _cb;
    DmMtl3FenceChain *_chain;
    BOOL _isMainChain;
    NSMutableArray *_resSets;
}
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q;
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q sharedChain:(DmMtl3FenceChain *)chain;
- (id<MTLCommandBuffer>)realCB;
- (DmMtl3FenceChain *)fenceChain;
- (id<MTLFence>)fenceAt:(int)idx;
- (id<MTLFence>)fence;
- (void)beginCommandBufferWithAllocator:(id)a;
- (void)endCommandBuffer;
- (id)renderCommandEncoderWithDescriptor:(id)d;
- (id)computeCommandEncoder;
- (void)useResidencySet:(id)rs;
@end

// ---------- DmMtl3RenderEncoder ----------
@interface DmMtl3RenderEncoder : NSObject {
@public
    id<MTLRenderCommandEncoder> _re;
    DmMtl3CommandBuffer *_cbObj;
    DmMtl3FenceChain *_chain;
    DmMtl3ArgumentTable *_vt, *_ft, *_ot, *_mt;
    uint32_t _vtGen, _ftGen, _mtGen, _otGen;
    uint32_t _vBufG[32], _vTexG[32], _vSampG[16];
    uint32_t _fBufG[32], _fTexG[32], _fSampG[16];
    uint32_t _oBufG[32], _oTexG[32], _oSampG[16];
    uint32_t _mBufG[32], _mTexG[32], _mSampG[16];
    __unsafe_unretained id<MTLBuffer> _vLastBuf[32], _fLastBuf[32], _oLastBuf[32], _mLastBuf[32];
    void *_pendRV[64];
    void *_pendRF[64];
    void *_pendRVF[64];
    void *_pendRWF[32];
    void *_pendHeap[32];
    uint16_t _nPendRV, _nPendRF, _nPendRVF, _nPendRWF, _nPendHeap;
    MTLRenderStages _pendHeapSt;
    BOOL _hasPendUse;
    MTLRenderStages _stages;
    MTLRenderStages _waitBefore;
    MTLRenderStages _waitedStages;
    id<MTLFence> _entryFence;
    uint8_t _storeColorMask;
    BOOL _updatedFence;
    BOOL _storeDepth;
    BOOL _storeStencil;
    BOOL _hasShaderWrite;
    BOOL _hasDraw;
    BOOL _waitedOk;
    uint8_t _globMask;
    MTLRenderStages _gTexRoSt, _gTexRwSt, _gBufSt, _gHeapSt;
}
- (instancetype)initWithEncoder:(id<MTLRenderCommandEncoder>)re cbObj:(DmMtl3CommandBuffer *)cbObj resSets:(NSArray *)sets storeColorMask:(uint8_t)storeColorMask storeDepth:(BOOL)storeDepth storeStencil:(BOOL)storeStencil hasVis:(BOOL)hasVis;
- (void)_ensureWait;
- (void)_flushTable:(DmMtl3ArgumentTable *)t stage:(int)st bufG:(uint32_t *)bg texG:(uint32_t *)tg sampG:(uint32_t *)sg lastBuf:(__unsafe_unretained id<MTLBuffer> *)lastBuf;
- (void)mtl3UseResource:(id<MTLResource>)res usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages;
- (void)mtl3UseGlobal:(uint8_t)mask stages:(MTLRenderStages)stages;
@end

static inline void mtl3_flush_res_batch(id<MTLRenderCommandEncoder> re, void **arr, uint16_t *cnt, MTLResourceUsage u, MTLRenderStages st) {
    uint16_t n = *cnt;
    if (!n) return;
    __unsafe_unretained id<MTLResource> tmp[64];
    for (uint16_t i = 0; i < n; i++) tmp[i] = (__bridge id<MTLResource>)arr[i];
    [re useResources:tmp count:n usage:u stages:st];
    for (uint16_t i = 0; i < n; i++) CFRelease(arr[i]);
    *cnt = 0;
}

static inline void mtl3_flush_heap_batch(id<MTLRenderCommandEncoder> re, void **arr, uint16_t *cnt, MTLRenderStages st) {
    uint16_t n = *cnt;
    if (!n) return;
    __unsafe_unretained id<MTLHeap> tmp[32];
    for (uint16_t i = 0; i < n; i++) tmp[i] = (__bridge id<MTLHeap>)arr[i];
    [re useHeaps:tmp count:n stages:st];
    for (uint16_t i = 0; i < n; i++) CFRelease(arr[i]);
    *cnt = 0;
}

static void mtl3_re_release_pend(DmMtl3RenderEncoder *self) {
    for (uint16_t i = 0; i < self->_nPendRV; i++) CFRelease(self->_pendRV[i]);
    self->_nPendRV = 0;
    for (uint16_t i = 0; i < self->_nPendRF; i++) CFRelease(self->_pendRF[i]);
    self->_nPendRF = 0;
    for (uint16_t i = 0; i < self->_nPendRVF; i++) CFRelease(self->_pendRVF[i]);
    self->_nPendRVF = 0;
    for (uint16_t i = 0; i < self->_nPendRWF; i++) CFRelease(self->_pendRWF[i]);
    self->_nPendRWF = 0;
    for (uint16_t i = 0; i < self->_nPendHeap; i++) CFRelease(self->_pendHeap[i]);
    self->_nPendHeap = 0;
    self->_pendHeapSt = 0;
    self->_hasPendUse = NO;
}

static inline void mtl3_re_flush_use(DmMtl3RenderEncoder *self) {
    id<MTLRenderCommandEncoder> re = self->_re;
    if (!re) { mtl3_re_release_pend(self); return; }
    if (self->_nPendRV) mtl3_flush_res_batch(re, self->_pendRV, &self->_nPendRV, MTLResourceUsageRead, MTLRenderStageVertex);
    if (self->_nPendRF) mtl3_flush_res_batch(re, self->_pendRF, &self->_nPendRF, MTLResourceUsageRead, MTLRenderStageFragment);
    if (self->_nPendRVF) mtl3_flush_res_batch(re, self->_pendRVF, &self->_nPendRVF, MTLResourceUsageRead, MTLRenderStageVertex | MTLRenderStageFragment);
    if (self->_nPendRWF) mtl3_flush_res_batch(re, self->_pendRWF, &self->_nPendRWF, MTLResourceUsageRead | MTLResourceUsageWrite, MTLRenderStageFragment);
    if (self->_nPendHeap) { mtl3_flush_heap_batch(re, self->_pendHeap, &self->_nPendHeap, self->_pendHeapSt); self->_pendHeapSt = 0; }
    self->_hasPendUse = NO;
}

static inline void mtl3_re_use_res_ex(__unsafe_unretained DmMtl3RenderEncoder *self, __unsafe_unretained id<MTLResource> res, MTLResourceUsage usage, MTLRenderStages stages, int already_deduped) {
    if (!self || !self->_re || !res || mtl3_res_all()) return;
    if (usage & MTLResourceUsageWrite) self->_hasShaderWrite = YES;
    MTLRenderStages st = stages ? stages : self->_stages;
    MTLResourceUsage u;
    MTLRenderStages mst;
    uint8_t hwant;
    uintptr_t me = (uintptr_t)(__bridge void *)self;
    if (__builtin_expect(g_mtl3_re_use_tls.owner != me, 0)) mtl3_use_reset(&g_mtl3_re_use_tls, me);
    if (!already_deduped) {
        uint8_t want = mtl3_use_flags(usage, st), merged = want;
        if (!mtl3_use_insert(&g_mtl3_re_use_tls, res, want, &merged)) return;
        u = (MTLResourceUsage)(merged & 3);
        mst = mtl3_flags_to_stages(merged);
        hwant = want & ~3u;
    } else {
        u = usage ? (usage & (MTLResourceUsageRead | MTLResourceUsageWrite)) : MTLResourceUsageRead;
        mst = st;
        hwant = mtl3_use_flags(u, mst) & ~3u;
    }
    if (u == MTLResourceUsageRead && mst == MTLRenderStageVertex) {
        if (self->_nPendRV == 64) mtl3_flush_res_batch(self->_re, self->_pendRV, &self->_nPendRV, MTLResourceUsageRead, MTLRenderStageVertex);
        self->_pendRV[self->_nPendRV++] = (void *)CFBridgingRetain(res);
        self->_hasPendUse = YES;
    } else if (u == MTLResourceUsageRead && mst == MTLRenderStageFragment) {
        if (self->_nPendRF == 64) mtl3_flush_res_batch(self->_re, self->_pendRF, &self->_nPendRF, MTLResourceUsageRead, MTLRenderStageFragment);
        self->_pendRF[self->_nPendRF++] = (void *)CFBridgingRetain(res);
        self->_hasPendUse = YES;
    } else if (u == MTLResourceUsageRead && mst == (MTLRenderStageVertex | MTLRenderStageFragment)) {
        if (self->_nPendRVF == 64) mtl3_flush_res_batch(self->_re, self->_pendRVF, &self->_nPendRVF, MTLResourceUsageRead, MTLRenderStageVertex | MTLRenderStageFragment);
        self->_pendRVF[self->_nPendRVF++] = (void *)CFBridgingRetain(res);
        self->_hasPendUse = YES;
    } else if (u == (MTLResourceUsageRead | MTLResourceUsageWrite) && mst == MTLRenderStageFragment) {
        if (self->_nPendRWF == 32) mtl3_flush_res_batch(self->_re, self->_pendRWF, &self->_nPendRWF, MTLResourceUsageRead | MTLResourceUsageWrite, MTLRenderStageFragment);
        self->_pendRWF[self->_nPendRWF++] = (void *)CFBridgingRetain(res);
        self->_hasPendUse = YES;
    } else {
        [self->_re useResource:res usage:u stages:mst];
    }
    id<MTLHeap> h = res.heap;
    if (h) {
        uint8_t hmerged = hwant;
        if (hwant && mtl3_use_insert(&g_mtl3_re_use_tls, h, hwant, &hmerged)) {
            MTLRenderStages hst = mtl3_flags_to_stages(hmerged);
            if (self->_nPendHeap && (self->_nPendHeap == 32 || self->_pendHeapSt != hst)) {
                mtl3_flush_heap_batch(self->_re, self->_pendHeap, &self->_nPendHeap, self->_pendHeapSt);
            }
            self->_pendHeapSt = hst;
            self->_pendHeap[self->_nPendHeap++] = (void *)CFBridgingRetain(h);
            self->_hasPendUse = YES;
        }
    }
}

static inline void mtl3_re_flush(__unsafe_unretained DmMtl3RenderEncoder *self) {
    if (__builtin_expect(!self->_waitedOk, 0)) [self _ensureWait];
    if (__builtin_expect(self->_hasPendUse, 0)) mtl3_re_flush_use(self);
    DmMtl3ArgumentTable *vt = self->_vt;
    if (vt && self->_vtGen != vt->_gen) {
        [self _flushTable:vt stage:0 bufG:self->_vBufG texG:self->_vTexG sampG:self->_vSampG lastBuf:self->_vLastBuf];
        self->_vtGen = vt->_gen;
    }
    DmMtl3ArgumentTable *ft = self->_ft;
    if (ft && self->_ftGen != ft->_gen) {
        [self _flushTable:ft stage:1 bufG:self->_fBufG texG:self->_fTexG sampG:self->_fSampG lastBuf:self->_fLastBuf];
        self->_ftGen = ft->_gen;
    }
    if (mtl3_has_mesh()) {
        DmMtl3ArgumentTable *mt = self->_mt;
        if (mt && self->_mtGen != mt->_gen) {
            [self _flushTable:mt stage:2 bufG:self->_mBufG texG:self->_mTexG sampG:self->_mSampG lastBuf:self->_mLastBuf];
            self->_mtGen = mt->_gen;
        }
        DmMtl3ArgumentTable *ot = self->_ot;
        if (ot && self->_otGen != ot->_gen) {
            [self _flushTable:ot stage:3 bufG:self->_oBufG texG:self->_oTexG sampG:self->_oSampG lastBuf:self->_oLastBuf];
            self->_otGen = ot->_gen;
        }
    }
}

@implementation DmMtl3RenderEncoder
- (instancetype)initWithEncoder:(id<MTLRenderCommandEncoder>)re cbObj:(DmMtl3CommandBuffer *)cbObj resSets:(NSArray *)sets storeColorMask:(uint8_t)storeColorMask storeDepth:(BOOL)storeDepth storeStencil:(BOOL)storeStencil hasVis:(BOOL)hasVis {
    if ((self = [super init])) {
        _re = re;
        _cbObj = cbObj;
        _chain = [cbObj fenceChain];
        _storeColorMask = storeColorMask;
        _storeDepth = storeDepth;
        _storeStencil = storeStencil;
        _hasShaderWrite = hasVis;
        _stages = MTLRenderStageVertex | MTLRenderStageFragment | (mtl3_has_mesh() ? (MTLRenderStageObject | MTLRenderStageMesh) : 0);
        mtl3_use_reset(&g_mtl3_re_use_tls, (uintptr_t)(__bridge void *)self);
        if (mtl3_res_all() && g_mtl3_res_global) [(DmMtl3ResidencySet *)g_mtl3_res_global applyToRenderEncoder:re];
        for (id rs in sets) if ([rs isKindOfClass:[DmMtl3ResidencySet class]]) [(DmMtl3ResidencySet *)rs applyToRenderEncoder:re];
    }
    return self;
}
- (void)dealloc {
    if (_hasPendUse) mtl3_re_release_pend(self);
}
- (BOOL)conformsToProtocol:(Protocol *)p {
    if (@available(iOS 26.0, macOS 26.0, *)) {
        if (p == @protocol(MTL4CommandEncoder) || p == @protocol(MTL4RenderCommandEncoder)) return YES;
    }
    return [super conformsToProtocol:p];
}
- (id)forwardingTargetForSelector:(SEL)s { mtl3_missing(self, s); }
- (void)_ensureWait {
    if (!_chain) { _waitedOk = YES; return; }
    if (!_entryFence) {
        if (!_chain->_hasPendingFence) { _waitedOk = YES; return; }
        _entryFence = [_chain fenceAt:_chain->_pendingFenceIdx];
        if (!_entryFence) { _waitedOk = YES; return; }
    }
    MTLRenderStages want = _waitBefore | mtl3_to_render_stages(_chain->_pendingBeforeStages, MTLRenderStageFragment);
    if (mtl3_fence_all()) want |= MTLRenderStageVertex | MTLRenderStageFragment;
    MTLRenderStages need = want & ~_waitedStages;
    if (need) {
        [_re waitForFence:_entryFence beforeStages:need];
        _waitedStages |= need;
    }
    _waitedOk = YES;
}
- (void)_publishFenceAfter:(MTLRenderStages)after beforeQueue:(MTLStages)b {
    if (!_chain || _updatedFence) return;
    [self _ensureWait];
    BOOL hasWrite = _hasShaderWrite || _storeColorMask != 0 || _storeDepth || _storeStencil || mtl3_fence_all();
    if (!hasWrite) return;
    MTLStages prevBefore = _chain->_hasPendingFence ? _chain->_pendingBeforeStages : 0;
    MTLStages nextBefore = b ? b : MTLStageAll;
    if (!_hasDraw && (prevBefore & MTLStageVertex)) {
        nextBefore |= MTLStageVertex | (mtl3_has_mesh() ? (MTLStageObject | MTLStageMesh) : 0);
    }
    int nextIdx = _chain->_hasPendingFence ? ((_chain->_pendingFenceIdx + 1) & (MTL3_FENCE_RING - 1)) : 0;
    id<MTLFence> f = [_chain fenceAt:nextIdx];
    if (f) {
        MTLRenderStages upd = (after & MTLRenderStageFragment) ? MTLRenderStageFragment : after;
        [_re updateFence:f afterStages:upd];
        _updatedFence = YES;
        _chain->_hasPendingFence = YES;
        _chain->_pendingFenceIdx = nextIdx;
        _chain->_pendingBeforeStages = nextBefore;
    }
}
- (void)mtl3UseResource:(id<MTLResource>)res usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    mtl3_re_use_res_ex(self, res, usage, stages, 0);
}
- (void)mtl3UseGlobal:(uint8_t)mask stages:(MTLRenderStages)stages {
    if (!_re || !mask || !g_mtl3_res_global || mtl3_res_all()) return;
    if (mask & (MTL3_GLOB_IMG_RW | MTL3_GLOB_BUF_RW)) _hasShaderWrite = YES;
    MTLRenderStages st = stages ? stages : _stages;
    uint8_t prevMask = _globMask;
    uint8_t newMask = prevMask | mask;
    uint8_t dirty = 0;
    if ((mask & MTL3_GLOB_TEX_RO) && (st & ~_gTexRoSt)) {
        _gTexRoSt |= st;
        dirty |= MTL3_BKT_TEX_RO;
    }
    if (mask & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) {
        BOOL rwGrew = (newMask & MTL3_GLOB_IMG_RW) && !(prevMask & MTL3_GLOB_IMG_RW);
        if ((st & ~_gTexRwSt) || rwGrew) {
            _gTexRwSt |= st;
            dirty |= MTL3_BKT_TEX_RW;
        }
    }
    if ((mask & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) && (st & ~_gHeapSt)) {
        _gHeapSt |= st;
        dirty |= MTL3_BKT_HEAP;
    }
    if (mask & (MTL3_GLOB_BUF_RO | MTL3_GLOB_BUF_RW)) {
        BOOL rwGrew = (newMask & MTL3_GLOB_BUF_RW) && !(prevMask & MTL3_GLOB_BUF_RW);
        if ((st & ~_gBufSt) || rwGrew) {
            _gBufSt |= st;
            dirty |= MTL3_BKT_BUF;
        }
    }
    _globMask = newMask;
    if (dirty) {
        [(DmMtl3ResidencySet *)g_mtl3_res_global applyBuckets:dirty rwMask:newMask toRenderEncoder:_re texRoSt:_gTexRoSt texRwSt:_gTexRwSt bufSt:_gBufSt heapSt:_gHeapSt];
    }
}
- (void)_flushTable:(DmMtl3ArgumentTable *)t stage:(int)st bufG:(uint32_t *)bg texG:(uint32_t *)tg sampG:(uint32_t *)sg lastBuf:(__unsafe_unretained id<MTLBuffer> *)lastBuf {
    if (!t) return;
    uint32_t bm = t->_bufMask;
    while (bm) {
        int i = __builtin_ctz(bm); bm &= bm - 1;
        if (bg[i] != t->_bufGen[i]) {
            bg[i] = t->_bufGen[i];
            id<MTLBuffer> b = t->_buf[i];
            NSUInteger off = t->_bufOff[i];
            if (b && lastBuf[i] == b) {
                if (st == 0) [_re setVertexBufferOffset:off atIndex:(NSUInteger)i];
                else if (st == 1) [_re setFragmentBufferOffset:off atIndex:(NSUInteger)i];
                else if (mtl3_has_mesh()) {
                    if (st == 2) [_re setMeshBufferOffset:off atIndex:(NSUInteger)i];
                    else [_re setObjectBufferOffset:off atIndex:(NSUInteger)i];
                }
            } else {
                lastBuf[i] = b;
                if (st == 0) [_re setVertexBuffer:b offset:off atIndex:(NSUInteger)i];
                else if (st == 1) [_re setFragmentBuffer:b offset:off atIndex:(NSUInteger)i];
                else if (mtl3_has_mesh()) {
                    if (st == 2) [_re setMeshBuffer:b offset:off atIndex:(NSUInteger)i];
                    else [_re setObjectBuffer:b offset:off atIndex:(NSUInteger)i];
                }
            }
        }
    }
    uint32_t tm = t->_texMask;
    while (tm) {
        int i = __builtin_ctz(tm); tm &= tm - 1;
        if (tg[i] != t->_texGen[i]) {
            tg[i] = t->_texGen[i];
            id<MTLTexture> tx = t->_tex[i];
            if (st == 0) [_re setVertexTexture:tx atIndex:(NSUInteger)i];
            else if (st == 1) [_re setFragmentTexture:tx atIndex:(NSUInteger)i];
            else if (mtl3_has_mesh()) {
                if (st == 2) [_re setMeshTexture:tx atIndex:(NSUInteger)i];
                else [_re setObjectTexture:tx atIndex:(NSUInteger)i];
            }
        }
    }
    uint32_t sm = t->_sampMask;
    while (sm) {
        int i = __builtin_ctz(sm); sm &= sm - 1;
        if (sg[i] != t->_sampGen[i]) {
            sg[i] = t->_sampGen[i];
            if (st == 0) [_re setVertexSamplerState:t->_samp[i] atIndex:(NSUInteger)i];
            else if (st == 1) [_re setFragmentSamplerState:t->_samp[i] atIndex:(NSUInteger)i];
            else if (mtl3_has_mesh()) {
                if (st == 2) [_re setMeshSamplerState:t->_samp[i] atIndex:(NSUInteger)i];
                else [_re setObjectSamplerState:t->_samp[i] atIndex:(NSUInteger)i];
            }
        }
    }
}
- (void)_flush {
    mtl3_re_flush(self);
}
- (void)setArgumentTable:(id)t atStages:(MTLRenderStages)s {
    DmMtl3ArgumentTable *at = (DmMtl3ArgumentTable *)t;
    if (s & MTLRenderStageVertex) {
        if (_vt != at) { memset(_vBufG, 0, sizeof _vBufG); memset(_vTexG, 0, sizeof _vTexG); memset(_vSampG, 0, sizeof _vSampG); _vtGen = 0; }
        _vt = at;
    }
    if (s & MTLRenderStageMesh) {
        if (_mt != at) { memset(_mBufG, 0, sizeof _mBufG); memset(_mTexG, 0, sizeof _mTexG); memset(_mSampG, 0, sizeof _mSampG); _mtGen = 0; }
        _mt = at;
    }
    if (s & MTLRenderStageFragment) {
        if (_ft != at) { memset(_fBufG, 0, sizeof _fBufG); memset(_fTexG, 0, sizeof _fTexG); memset(_fSampG, 0, sizeof _fSampG); _ftGen = 0; }
        _ft = at;
    }
    if (s & MTLRenderStageObject) {
        if (_ot != at) { memset(_oBufG, 0, sizeof _oBufG); memset(_oTexG, 0, sizeof _oTexG); memset(_oSampG, 0, sizeof _oSampG); _otGen = 0; }
        _ot = at;
    }
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p { [_re setRenderPipelineState:p]; }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)s { [_re setDepthStencilState:s]; }
- (void)setViewport:(MTLViewport)v { [_re setViewport:v]; }
- (void)setScissorRect:(MTLScissorRect)r { [_re setScissorRect:r]; }
- (void)setCullMode:(MTLCullMode)m { [_re setCullMode:m]; }
- (void)setFrontFacingWinding:(MTLWinding)w { [_re setFrontFacingWinding:w]; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { [_re setTriangleFillMode:m]; }
- (void)setDepthBias:(float)u slopeScale:(float)s clamp:(float)c { [_re setDepthBias:u slopeScale:s clamp:c]; }
- (void)setDepthClipMode:(MTLDepthClipMode)m { [_re setDepthClipMode:m]; }
- (void)setDepthTestMinBound:(float)lo maxBound:(float)hi {
    if (@available(iOS 26.0, macOS 26.0, *)) {
        if ([_re respondsToSelector:@selector(setDepthTestMinBound:maxBound:)]) [_re setDepthTestMinBound:lo maxBound:hi];
    }
}
- (void)setStencilReferenceValue:(uint32_t)v { [_re setStencilReferenceValue:v]; }
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b { [_re setStencilFrontReferenceValue:f backReferenceValue:b]; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a { [_re setBlendColorRed:r green:g blue:b alpha:a]; }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)m offset:(NSUInteger)o { [_re setVisibilityResultMode:m offset:o]; }
- (void)setVertexAmplificationCount:(NSUInteger)n viewMappings:(const MTLVertexAmplificationViewMapping *)m { [_re setVertexAmplificationCount:n viewMappings:m]; }
- (void)setColorAttachmentMap:(id)m { (void)m; }
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i {
    if (i < 8) {
        if (a == MTLStoreActionDontCare) _storeColorMask &= ~(uint8_t)(1u << i);
        else _storeColorMask |= (uint8_t)(1u << i);
    }
    [_re setColorStoreAction:a atIndex:i];
}
- (void)setDepthStoreAction:(MTLStoreAction)a { _storeDepth = (a != MTLStoreActionDontCare); [_re setDepthStoreAction:a]; }
- (void)setStencilStoreAction:(MTLStoreAction)a { _storeStencil = (a != MTLStoreActionDontCare); [_re setStencilStoreAction:a]; }
- (void)setLabel:(NSString *)l { _re.label = l; }
- (void)writeTimestampWithGranularity:(NSUInteger)g afterStage:(MTLRenderStages)st intoHeap:(id)h atIndex:(NSUInteger)i { (void)g; (void)st; (void)h; (void)i; }
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(NSUInteger)v {
    (void)a; (void)v;
    MTLRenderStages st = mtl3_to_render_stages(b, MTLRenderStageVertex | MTLRenderStageFragment);
    if (st & ~_waitBefore) {
        _waitBefore |= st;
        _waitedOk = NO;
        if (_waitedStages) [self _ensureWait];
    }
}
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(NSUInteger)v {
    (void)v;
    [self _publishFenceAfter:mtl3_to_render_stages(a, MTLRenderStageFragment) beforeQueue:b];
}
- (void)barrierAfterEncoderStages:(MTLStages)a beforeEncoderStages:(MTLStages)b visibilityOptions:(NSUInteger)v {
    (void)v;
    MTLRenderStages after = mtl3_to_render_stages(a, MTLRenderStageFragment);
    MTLRenderStages before = mtl3_to_render_stages(b, MTLRenderStageVertex);
    [_re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures afterStages:after beforeStages:before];
}
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)v vertexCount:(NSUInteger)n {
    _hasDraw = YES;
    mtl3_re_flush(self);
    [_re drawPrimitives:p vertexStart:v vertexCount:n];
}
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)v vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
    _hasDraw = YES;
    mtl3_re_flush(self);
    [_re drawPrimitives:p vertexStart:v vertexCount:n instanceCount:i baseInstance:b];
}
- (void)drawPrimitives:(MTLPrimitiveType)p indirectBuffer:(uint64_t)gpu {
    _hasDraw = YES;
    mtl3_re_flush(self);
    NSUInteger off = 0; id<MTLBuffer> b = mtl3_buf_from_gpu(gpu, &off, "indirect buffer");
    if (b) [_re drawPrimitives:p indirectBuffer:b indirectBufferOffset:off];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexCount:(NSUInteger)n indexType:(MTLIndexType)t indexBuffer:(uint64_t)gpu indexBufferLength:(NSUInteger)len instanceCount:(NSUInteger)i baseVertex:(NSInteger)bv baseInstance:(NSUInteger)bi {
    (void)len;
    _hasDraw = YES;
    mtl3_re_flush(self);
    NSUInteger off = 0; id<MTLBuffer> b = mtl3_buf_from_gpu(gpu, &off, "index buffer");
    if (b) [_re drawIndexedPrimitives:p indexCount:n indexType:t indexBuffer:b indexBufferOffset:off instanceCount:i baseVertex:bv baseInstance:bi];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexType:(MTLIndexType)t indexBuffer:(uint64_t)gpu indexBufferLength:(NSUInteger)len indirectBuffer:(uint64_t)ind {
    (void)len;
    _hasDraw = YES;
    mtl3_re_flush(self);
    NSUInteger ioff = 0, indoff = 0;
    id<MTLBuffer> ib = mtl3_buf_from_gpu(gpu, &ioff, "index buffer");
    id<MTLBuffer> indb = mtl3_buf_from_gpu(ind, &indoff, "indirect buffer");
    if (ib && indb) [_re drawIndexedPrimitives:p indexType:t indexBuffer:ib indexBufferOffset:ioff indirectBuffer:indb indirectBufferOffset:indoff];
}
- (void)drawMeshThreadgroups:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
    _hasDraw = YES;
    mtl3_re_flush(self);
    [_re drawMeshThreadgroups:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(uint64_t)gpu threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
    _hasDraw = YES;
    mtl3_re_flush(self);
    NSUInteger off = 0; id<MTLBuffer> b = mtl3_buf_from_gpu(gpu, &off, "mesh indirect buffer");
    if (b) [_re drawMeshThreadgroupsWithIndirectBuffer:b indirectBufferOffset:off threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
}
- (void)endEncoding {
    if (_re) {
        if (_hasPendUse) mtl3_re_flush_use(self);
        [self _ensureWait];
        if (!_updatedFence) [self _publishFenceAfter:MTLRenderStageFragment beforeQueue:MTLStageAll];
        [_re endEncoding];
        _re = nil;
    } else if (_hasPendUse) {
        mtl3_re_release_pend(self);
    }
    _entryFence = nil;
    _chain = nil;
    _cbObj = nil;
}
@end

// ---------- DmMtl3ComputeEncoder ----------
// Switches lazily between MTLComputeCommandEncoder and MTLBlitCommandEncoder on the underlying MTLCommandBuffer.
@interface DmMtl3ComputeEncoder : NSObject {
    id<MTLCommandBuffer> _cb;
    DmMtl3CommandBuffer *_cbObj;
    DmMtl3FenceChain *_chain;
    id<MTLComputeCommandEncoder> _ce;
    id<MTLBlitCommandEncoder> _be;
    NSArray *_resSets;
    DmMtl3ArgumentTable *_ct;
    uint32_t _ctGen;
    id<MTLComputePipelineState> _pso;
    NSUInteger _tgMem[32];
    uint32_t _tgMask, _bufG[32], _texG[32], _sampG[16];
    __unsafe_unretained id<MTLBuffer> _lastBuf[32];
    NSString *_label;
    MTLStages _pendingAfter;
    uint8_t _pendGlob, _ceGlob;
    BOOL _ceHasWork, _beHasWork;
    id<MTLFence> _ceWaitedFence, _beWaitedFence;
    struct { void *res; MTLResourceUsage usage; } _pendRes[128];
    uint16_t _nPendRes;
}
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)cb cbObj:(DmMtl3CommandBuffer *)cbObj resSets:(NSArray *)sets;
- (void)mtl3UseResource:(id<MTLResource>)res usage:(MTLResourceUsage)usage;
- (void)mtl3UseGlobal:(uint8_t)mask;
@end

@implementation DmMtl3ComputeEncoder
- (instancetype)initWithCommandBuffer:(id<MTLCommandBuffer>)cb cbObj:(DmMtl3CommandBuffer *)cbObj resSets:(NSArray *)sets {
    if ((self = [super init])) { _cb = cb; _cbObj = cbObj; _chain = [cbObj fenceChain]; _resSets = sets; }
    return self;
}
- (void)dealloc {
    for (uint16_t i = 0; i < _nPendRes; i++) if (_pendRes[i].res) CFRelease(_pendRes[i].res);
    _nPendRes = 0;
}
- (BOOL)conformsToProtocol:(Protocol *)p {
    if (@available(iOS 26.0, macOS 26.0, *)) {
        if (p == @protocol(MTL4CommandEncoder) || p == @protocol(MTL4ComputeCommandEncoder)) return YES;
    }
    return [super conformsToProtocol:p];
}
- (id)forwardingTargetForSelector:(SEL)s { mtl3_missing(self, s); }
- (void)_waitPendingOnCE:(id<MTLComputeCommandEncoder>)ce {
    if (!_chain || !_chain->_hasPendingFence) { _ceWaitedFence = nil; return; }
    id<MTLFence> f = [_chain fenceAt:_chain->_pendingFenceIdx];
    if (f) [ce waitForFence:f];
    _ceWaitedFence = f;
}
- (void)_waitPendingOnBE:(id<MTLBlitCommandEncoder>)be {
    if (!_chain || !_chain->_hasPendingFence) { _beWaitedFence = nil; return; }
    id<MTLFence> f = [_chain fenceAt:_chain->_pendingFenceIdx];
    if (f) [be waitForFence:f];
    _beWaitedFence = f;
}
- (void)_closeCE {
    if (!_ce) return;
    if (_chain && (_ceHasWork || mtl3_fence_all())) {
        int nextIdx = _chain->_hasPendingFence ? ((_chain->_pendingFenceIdx + 1) & (MTL3_FENCE_RING - 1)) : 0;
        id<MTLFence> f = [_chain fenceAt:nextIdx];
        if (f) {
            [_ce updateFence:f];
            _chain->_hasPendingFence = YES;
            _chain->_pendingFenceIdx = nextIdx;
            _chain->_pendingBeforeStages = _pendingAfter ? _pendingAfter : MTLStageAll;
        }
    }
    [_ce endEncoding];
    _ce = nil;
    _ceHasWork = NO;
    _ceWaitedFence = nil;
    _pendingAfter = 0;
    mtl3_use_reset(&g_mtl3_ce_use_tls, (uintptr_t)(__bridge void *)self);
    _ceGlob = 0;
}
- (void)_closeBE {
    if (!_be) return;
    if (_chain && (_beHasWork || mtl3_fence_all())) {
        int nextIdx = _chain->_hasPendingFence ? ((_chain->_pendingFenceIdx + 1) & (MTL3_FENCE_RING - 1)) : 0;
        id<MTLFence> f = [_chain fenceAt:nextIdx];
        if (f) {
            [_be updateFence:f];
            _chain->_hasPendingFence = YES;
            _chain->_pendingFenceIdx = nextIdx;
            _chain->_pendingBeforeStages = _pendingAfter ? _pendingAfter : MTLStageAll;
        }
    }
    [_be endEncoding];
    _be = nil;
    _beHasWork = NO;
    _beWaitedFence = nil;
    _pendingAfter = 0;
}
- (id<MTLComputeCommandEncoder>)_ce {
    if (_be) [self _closeBE];
    if (!_ce) {
        _ce = [_cb computeCommandEncoder];
        if (_label) _ce.label = _label;
        if (_chain && _chain->_hasPendingFence) {
            [self _waitPendingOnCE:_ce];
        }
        mtl3_use_reset(&g_mtl3_ce_use_tls, (uintptr_t)(__bridge void *)self);
        if (mtl3_res_all() && g_mtl3_res_global) [(DmMtl3ResidencySet *)g_mtl3_res_global applyToComputeEncoder:_ce];
        for (id rs in _resSets) if ([rs isKindOfClass:[DmMtl3ResidencySet class]]) [(DmMtl3ResidencySet *)rs applyToComputeEncoder:_ce];
        if (_pso) [_ce setComputePipelineState:_pso];
        uint32_t tm = _tgMask;
        while (tm) { int i = __builtin_ctz(tm); tm &= tm - 1; [_ce setThreadgroupMemoryLength:_tgMem[i] atIndex:(NSUInteger)i]; }
        memset(_bufG, 0, sizeof _bufG); memset(_texG, 0, sizeof _texG); memset(_sampG, 0, sizeof _sampG);
        memset(_lastBuf, 0, sizeof _lastBuf);
        _ctGen = 0;
    }
    return _ce;
}
- (id<MTLBlitCommandEncoder>)_be {
    if (_ce) [self _closeCE];
    if (!_be) {
        _be = [_cb blitCommandEncoder];
        if (_label) _be.label = _label;
        if (_chain && _chain->_hasPendingFence) {
            [self _waitPendingOnBE:_be];
        }
    }
    return _be;
}
- (void)_applyPendToCE:(id<MTLComputeCommandEncoder>)ce {
    if (!mtl3_res_all()) {
        if (_pendGlob && g_mtl3_res_global) {
            uint8_t prevMask = _ceGlob;
            uint8_t newMask = prevMask | _pendGlob;
            uint8_t dirty = 0;
            if ((_pendGlob & MTL3_GLOB_TEX_RO) && !(prevMask & MTL3_GLOB_TEX_RO)) {
                dirty |= MTL3_BKT_TEX_RO;
            }
            if (_pendGlob & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) {
                if (!(prevMask & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) || ((newMask & MTL3_GLOB_IMG_RW) && !(prevMask & MTL3_GLOB_IMG_RW))) {
                    dirty |= MTL3_BKT_TEX_RW;
                }
            }
            if ((_pendGlob & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW)) && !(prevMask & (MTL3_GLOB_TEX_RO | MTL3_GLOB_IMG_RW))) {
                dirty |= MTL3_BKT_HEAP;
            }
            if (_pendGlob & (MTL3_GLOB_BUF_RO | MTL3_GLOB_BUF_RW)) {
                if (!(prevMask & (MTL3_GLOB_BUF_RO | MTL3_GLOB_BUF_RW)) || ((newMask & MTL3_GLOB_BUF_RW) && !(prevMask & MTL3_GLOB_BUF_RW))) {
                    dirty |= MTL3_BKT_BUF;
                }
            }
            _ceGlob = newMask;
            if (dirty) {
                [(DmMtl3ResidencySet *)g_mtl3_res_global applyBuckets:dirty rwMask:newMask toComputeEncoder:ce];
            }
        }
        if (_nPendRes) {
            uintptr_t me = (uintptr_t)(__bridge void *)self;
            if (g_mtl3_ce_use_tls.owner != me) mtl3_use_reset(&g_mtl3_ce_use_tls, me);
            __unsafe_unretained id<MTLResource> ro[128], rw[128];
            __unsafe_unretained id<MTLHeap> heaps[64];
            uint16_t nro = 0, nrw = 0, nheaps = 0;
            for (uint16_t i = 0; i < _nPendRes; i++) {
                __unsafe_unretained id<MTLResource> res = (__bridge id<MTLResource>)_pendRes[i].res;
                if (!res) continue;
                MTLResourceUsage usage = _pendRes[i].usage;
                uint8_t want = (usage & MTLResourceUsageRead ? 1 : 0) | (usage & MTLResourceUsageWrite ? 2 : 0) | 4;
                if (!(want & 3)) want |= 1;
                uint8_t merged = want;
                if (mtl3_use_insert(&g_mtl3_ce_use_tls, res, want, &merged)) {
                    MTLResourceUsage u = (MTLResourceUsage)(merged & 3);
                    if (u == MTLResourceUsageRead) ro[nro++] = res;
                    else if (u == (MTLResourceUsageRead | MTLResourceUsageWrite)) rw[nrw++] = res;
                    else [ce useResource:res usage:u];
                    id<MTLHeap> h = res.heap;
                    if (h && mtl3_use_insert(&g_mtl3_ce_use_tls, h, 4, NULL)) {
                        if (nheaps == 64) { [ce useHeaps:heaps count:nheaps]; nheaps = 0; }
                        heaps[nheaps++] = h;
                    }
                }
            }
            if (nro) [ce useResources:ro count:nro usage:MTLResourceUsageRead];
            if (nrw) [ce useResources:rw count:nrw usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            if (nheaps) [ce useHeaps:heaps count:nheaps];
            for (uint16_t i = 0; i < _nPendRes; i++) if (_pendRes[i].res) { CFRelease(_pendRes[i].res); _pendRes[i].res = NULL; }
        }
    } else {
        for (uint16_t i = 0; i < _nPendRes; i++) if (_pendRes[i].res) { CFRelease(_pendRes[i].res); _pendRes[i].res = NULL; }
    }
    _pendGlob = 0;
    _nPendRes = 0;
}
- (void)mtl3UseResource:(id<MTLResource>)res usage:(MTLResourceUsage)usage {
    if (!res || mtl3_res_all()) return;
    if (_nPendRes == (uint16_t)(sizeof _pendRes / sizeof _pendRes[0])) {
        id<MTLComputeCommandEncoder> ce = [self _ce];
        [self _applyPendToCE:ce];
    }
    _pendRes[_nPendRes].res = (void *)CFBridgingRetain(res);
    _pendRes[_nPendRes].usage = usage;
    _nPendRes++;
}
- (void)mtl3UseGlobal:(uint8_t)mask {
    if (!mask || mtl3_res_all()) return;
    _pendGlob |= mask;
}
- (void)_flushCompute:(id<MTLComputeCommandEncoder>)ce {
    if (_pendGlob || _nPendRes) [self _applyPendToCE:ce];
    if (!_ct || _ctGen == _ct->_gen) return;
    _ctGen = _ct->_gen;
    uint32_t bm = _ct->_bufMask;
    while (bm) {
        int i = __builtin_ctz(bm); bm &= bm - 1;
        if (_bufG[i] != _ct->_bufGen[i]) {
            _bufG[i] = _ct->_bufGen[i];
            id<MTLBuffer> b = _ct->_buf[i];
            NSUInteger off = _ct->_bufOff[i];
            if (b && _lastBuf[i] == b) [ce setBufferOffset:off atIndex:(NSUInteger)i];
            else { _lastBuf[i] = b; [ce setBuffer:b offset:off atIndex:(NSUInteger)i]; }
        }
    }
    uint32_t tm = _ct->_texMask;
    while (tm) {
        int i = __builtin_ctz(tm); tm &= tm - 1;
        if (_texG[i] != _ct->_texGen[i]) {
            _texG[i] = _ct->_texGen[i];
            [ce setTexture:_ct->_tex[i] atIndex:(NSUInteger)i];
        }
    }
    uint32_t sm = _ct->_sampMask;
    while (sm) {
        int i = __builtin_ctz(sm); sm &= sm - 1;
        if (_sampG[i] != _ct->_sampGen[i]) {
            _sampG[i] = _ct->_sampGen[i];
            [ce setSamplerState:_ct->_samp[i] atIndex:(NSUInteger)i];
        }
    }
}
- (void)setArgumentTable:(id)t {
    if (_ct != t) { memset(_bufG, 0, sizeof _bufG); memset(_texG, 0, sizeof _texG); memset(_sampG, 0, sizeof _sampG); _ctGen = 0; }
    _ct = (DmMtl3ArgumentTable *)t;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p { _pso = p; if (_ce) [_ce setComputePipelineState:p]; }
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
    if (i < 32) { _tgMem[i] = n; _tgMask |= (1u << i); }
    if (_ce) [_ce setThreadgroupMemoryLength:n atIndex:i];
}
- (void)dispatchThreadgroups:(MTLSize)n threadsPerThreadgroup:(MTLSize)t {
    id<MTLComputeCommandEncoder> ce = [self _ce];
    [self _flushCompute:ce];
    _ceHasWork = YES;
    [ce dispatchThreadgroups:n threadsPerThreadgroup:t];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(uint64_t)gpu threadsPerThreadgroup:(MTLSize)t {
    id<MTLComputeCommandEncoder> ce = [self _ce];
    [self _flushCompute:ce];
    NSUInteger off = 0; id<MTLBuffer> b = mtl3_buf_from_gpu(gpu, &off, "compute indirect buffer");
    if (b) { _ceHasWork = YES; [ce dispatchThreadgroupsWithIndirectBuffer:b indirectBufferOffset:off threadsPerThreadgroup:t]; }
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)doff size:(NSUInteger)n {
    _beHasWork = YES;
    [[self _be] copyFromBuffer:s sourceOffset:so toBuffer:d destinationOffset:doff size:n];
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)img sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)sl destinationLevel:(NSUInteger)lv destinationOrigin:(MTLOrigin)o {
    _beHasWork = YES;
    [[self _be] copyFromBuffer:s sourceOffset:so sourceBytesPerRow:row sourceBytesPerImage:img sourceSize:z toTexture:d destinationSlice:sl destinationLevel:lv destinationOrigin:o];
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)img sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)sl destinationLevel:(NSUInteger)lv destinationOrigin:(MTLOrigin)o options:(MTLBlitOption)opt {
    _beHasWork = YES;
    [[self _be] copyFromBuffer:s sourceOffset:so sourceBytesPerRow:row sourceBytesPerImage:img sourceSize:z toTexture:d destinationSlice:sl destinationLevel:lv destinationOrigin:o options:opt];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)sl sourceLevel:(NSUInteger)lv sourceOrigin:(MTLOrigin)o sourceSize:(MTLSize)z toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)doff destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)img {
    _beHasWork = YES;
    [[self _be] copyFromTexture:s sourceSlice:sl sourceLevel:lv sourceOrigin:o sourceSize:z toBuffer:d destinationOffset:doff destinationBytesPerRow:row destinationBytesPerImage:img];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)sl sourceLevel:(NSUInteger)lv sourceOrigin:(MTLOrigin)o sourceSize:(MTLSize)z toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)doff destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)img options:(MTLBlitOption)opt {
    _beHasWork = YES;
    [[self _be] copyFromTexture:s sourceSlice:sl sourceLevel:lv sourceOrigin:o sourceSize:z toBuffer:d destinationOffset:doff destinationBytesPerRow:row destinationBytesPerImage:img options:opt];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)sl sourceLevel:(NSUInteger)lv sourceOrigin:(MTLOrigin)o sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)dsl destinationLevel:(NSUInteger)dlv destinationOrigin:(MTLOrigin)dorg {
    _beHasWork = YES;
    [[self _be] copyFromTexture:s sourceSlice:sl sourceLevel:lv sourceOrigin:o sourceSize:z toTexture:d destinationSlice:dsl destinationLevel:dlv destinationOrigin:dorg];
}
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)rg value:(uint8_t)v {
    _beHasWork = YES;
    [[self _be] fillBuffer:b range:rg value:v];
}
- (void)setLabel:(NSString *)l { _label = [l copy]; if (_ce) _ce.label = _label; if (_be) _be.label = _label; }
- (void)writeTimestampWithGranularity:(NSUInteger)g intoHeap:(id)h atIndex:(NSUInteger)i { (void)g; (void)h; (void)i; }
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(NSUInteger)v {
    (void)a; (void)b; (void)v;
    if (_ce && _chain && _chain->_hasPendingFence) {
        id<MTLFence> f = [_chain fenceAt:_chain->_pendingFenceIdx];
        if (f && f != _ceWaitedFence) {
            [_ce waitForFence:f];
            _ceWaitedFence = f;
        }
    }
}
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(NSUInteger)v {
    (void)a; (void)v;
    _pendingAfter = b ? b : MTLStageAll;
}
- (void)barrierAfterEncoderStages:(MTLStages)a beforeEncoderStages:(MTLStages)b visibilityOptions:(NSUInteger)v {
    (void)a; (void)b; (void)v;
    if (_ce) [_ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    if (_be) [self _closeBE];
}
- (void)endEncoding {
    [self _closeCE];
    [self _closeBE];
    for (uint16_t i = 0; i < _nPendRes; i++) if (_pendRes[i].res) { CFRelease(_pendRes[i].res); _pendRes[i].res = NULL; }
    _nPendRes = 0; _pendGlob = 0;
    _cb = nil; _chain = nil; _cbObj = nil;
}
@end

// ---------- DmMtl3CommandBuffer ----------
@implementation DmMtl3CommandBuffer
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q {
    return [self initWithQueue:q sharedChain:nil];
}
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q sharedChain:(DmMtl3FenceChain *)chain {
    if ((self = [super init])) {
        _q = q;
        _resSets = [NSMutableArray array];
        if (chain) { _chain = chain; _isMainChain = YES; }
        else { _chain = [DmMtl3FenceChain new]; _isMainChain = NO; }
    }
    return self;
}
- (id)forwardingTargetForSelector:(SEL)s { mtl3_missing(self, s); }
- (id<MTLCommandBuffer>)realCB { return _cb; }
- (DmMtl3FenceChain *)fenceChain { return _chain; }
- (id<MTLFence>)fenceAt:(int)idx { return [_chain fenceAt:idx]; }
- (id<MTLFence>)fence { return [_chain fenceAt:0]; }
- (void)_waitAuxIfNeeded {
    if (!_isMainChain || !_cb) return;
    uint64_t seq = atomic_load_explicit(&g_mtl3_aux_seq, memory_order_acquire);
    if (seq > g_mtl3_aux_waited && g_mtl3_aux_ev) {
        [_cb encodeWaitForEvent:g_mtl3_aux_ev value:seq];
        g_mtl3_aux_waited = seq;
    }
}
- (void)beginCommandBufferWithAllocator:(id)a {
    (void)a;
    _cb = [_q commandBuffer];
    [_resSets removeAllObjects];
    if (!_isMainChain) {
        _chain->_hasPendingFence = NO;
        _chain->_pendingFenceIdx = 0;
        _chain->_pendingBeforeStages = 0;
    }
}
- (void)endCommandBuffer {}
- (id)renderCommandEncoderWithDescriptor:(id)d {
    [self _waitAuxIfNeeded];
    MTLRenderPassDescriptor *rpd = (MTLRenderPassDescriptor *)d;
    uint8_t storeColorMask = 0;
    for (NSUInteger i = 0; i < 8; i++) {
        MTLRenderPassColorAttachmentDescriptor *ca = rpd.colorAttachments[i];
        if (ca.texture && ca.storeAction != MTLStoreActionDontCare) storeColorMask |= (uint8_t)(1u << i);
    }
    BOOL storeDepth = rpd.depthAttachment.texture && rpd.depthAttachment.storeAction != MTLStoreActionDontCare;
    BOOL storeStencil = rpd.stencilAttachment.texture && rpd.stencilAttachment.storeAction != MTLStoreActionDontCare;
    BOOL hasVis = rpd.visibilityResultBuffer != nil;
    id<MTLRenderCommandEncoder> re = [_cb renderCommandEncoderWithDescriptor:rpd];
    return re ? [[DmMtl3RenderEncoder alloc] initWithEncoder:re cbObj:self resSets:_resSets storeColorMask:storeColorMask storeDepth:storeDepth storeStencil:storeStencil hasVis:hasVis] : nil;
}
- (id)computeCommandEncoder {
    [self _waitAuxIfNeeded];
    return _cb ? [[DmMtl3ComputeEncoder alloc] initWithCommandBuffer:_cb cbObj:self resSets:_resSets] : nil;
}
- (void)useResidencySet:(id)rs {
    if (rs && rs != g_mtl3_res_global && rs != g_mtl3_snap_res_global) [_resSets addObject:rs];
}
@end

// ---------- DmMtl3CommandQueue ----------
@interface DmMtl3CommandQueue : NSObject {
    id<MTLCommandQueue> _q;
    dispatch_queue_t _fbq;
}
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q feedbackQueue:(dispatch_queue_t)fbq;
- (void)commit:(const id *)buffers count:(NSUInteger)count;
- (void)commit:(const id *)buffers count:(NSUInteger)count options:(id)options;
- (void)signalEvent:(id<MTLEvent>)ev value:(uint64_t)v;
- (void)waitForEvent:(id<MTLEvent>)ev value:(uint64_t)v;
- (void)waitForDrawable:(id<CAMetalDrawable>)dr;
- (void)signalDrawable:(id<CAMetalDrawable>)dr;
@end

@implementation DmMtl3CommandQueue
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q feedbackQueue:(dispatch_queue_t)fbq {
    if ((self = [super init])) { _q = q; _fbq = fbq; }
    return self;
}
- (id)forwardingTargetForSelector:(SEL)s { mtl3_missing(self, s); }
- (void)commit:(const id *)buffers count:(NSUInteger)count { [self commit:buffers count:count options:nil]; }
- (void)commit:(const id *)buffers count:(NSUInteger)count options:(id)options {
    if (!count) return;
    NSArray *blocks = options ? [((DmMtl3CommitOptions *)options)->blocks copy] : nil;
    id<MTLCommandBuffer> last = nil;
    for (NSUInteger i = 0; i < count; i++) {
        id<MTLCommandBuffer> cb = [(DmMtl3CommandBuffer *)buffers[i] realCB];
        if (!cb) continue;
        last = cb;
        if (i + 1 < count || !blocks.count) [cb commit];
    }
    if (last && blocks.count) {
        dispatch_queue_t fbq = _fbq;
        [last addCompletedHandler:^(id<MTLCommandBuffer> c) {
            DmMtl3CommitFeedback *fb = [DmMtl3CommitFeedback new];
            fb->t0 = c.GPUStartTime;
            fb->t1 = c.GPUEndTime;
            fb->err = c.error;
            if (fbq) {
                dispatch_async(fbq, ^{ for (void (^b)(id) in blocks) b(fb); });
            } else {
                for (void (^b)(id) in blocks) b(fb);
            }
        }];
        [last commit];
    }
}
- (void)signalEvent:(id<MTLEvent>)ev value:(uint64_t)v {
    id<MTLCommandBuffer> cb = [_q commandBuffer];
    [cb encodeSignalEvent:ev value:v];
    [cb commit];
}
- (void)waitForEvent:(id<MTLEvent>)ev value:(uint64_t)v {
    id<MTLCommandBuffer> cb = [_q commandBuffer];
    [cb encodeWaitForEvent:ev value:v];
    [cb commit];
}
- (void)waitForDrawable:(id<CAMetalDrawable>)dr { (void)dr; }
- (void)signalDrawable:(id<CAMetalDrawable>)dr { (void)dr; }
@end

// ---------- Shared factory helpers for Metal 4 / Metal 3 ----------
static inline id dm_rpd_new(void) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) return [MTL4RenderPassDescriptor new];
    }
    return [MTLRenderPassDescriptor new];
}
static inline id dm_commit_opts_new(void) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) return [MTL4CommitOptions new];
    }
    return [DmMtl3CommitOptions new];
}
static inline id dm_alloc_new(NSString *label, NSError **err_out) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) {
            MTL4CommandAllocatorDescriptor *ad = [MTL4CommandAllocatorDescriptor new];
            if (label) ad.label = label;
            return [g_dev newCommandAllocatorWithDescriptor:ad error:err_out];
        }
    }
    DmMtl3CommandAllocator *a = [DmMtl3CommandAllocator new];
    if (label) a.label = label;
    if (err_out) *err_out = nil;
    return a;
}
static inline id dm_cb_new(void) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) return [g_dev newCommandBuffer];
    }
    return [[DmMtl3CommandBuffer alloc] initWithQueue:g_q];
}
static inline id dm_cb_new_main(void) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) return [g_dev newCommandBuffer];
    }
    static DmMtl3FenceChain *main_chain;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ main_chain = [DmMtl3FenceChain new]; });
    return [[DmMtl3CommandBuffer alloc] initWithQueue:g_q sharedChain:main_chain];
}
static inline id dm_arg_table_new(NSUInteger bufs, NSUInteger texs, NSUInteger samps, BOOL stride, NSError **err_out) {
    if (!g_mtl3) {
        if (@available(iOS 26.0, macOS 26.0, *)) {
            MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
            ad.maxBufferBindCount = bufs;
            ad.maxTextureBindCount = texs;
            ad.maxSamplerStateBindCount = samps;
            ad.supportAttributeStrides = stride;
            return [g_dev newArgumentTableWithDescriptor:ad error:err_out];
        }
    }
    if (err_out) *err_out = nil;
    return [DmMtl3ArgumentTable new];
}
static inline id<MTLSamplerState> dm_sampler_new(id<MTLDevice> dev, MTLSamplerDescriptor *d) {
    id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:d];
    if (g_mtl3 && s) mtl3_samp_reg(s);
    return s;
}

#endif
