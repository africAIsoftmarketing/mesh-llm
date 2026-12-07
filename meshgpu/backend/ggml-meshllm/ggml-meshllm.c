// ggml-meshllm: external ggml backend exposing a virtual GPU "MeshLLM0".
// Mode "local"  : buffers in aligned host memory, graph_compute delegated to the CPU backend.
// Mode "remote" : buffers and graph_compute delegated to a remote stage worker reached through
//                 an encrypted tunnel (MESHLLM_ENDPOINT=host:port), KV cache stays remote.
// Depends only on ggml-base at link time; CPU/RPC backends are resolved at runtime.

#ifndef _WIN32
#  define _GNU_SOURCE
#endif
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
static void sleep_ms(unsigned ms) { Sleep(ms); }
typedef HMODULE dl_handle_t;
static dl_handle_t dl_open(const char * p) { return LoadLibraryExA(p, NULL, LOAD_WITH_ALTERED_SEARCH_PATH); }
static void * dl_sym(dl_handle_t h, const char * s) { return (void *) GetProcAddress(h, s); }
#  define DL_PREFIX ""
#  define DL_SUFFIX ".dll"
#  define PATH_SEP '\\'
#else
#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#  endif
#  include <dlfcn.h>
#  include <unistd.h>
static void sleep_ms(unsigned ms) { usleep((useconds_t) ms * 1000u); }
typedef void * dl_handle_t;
static dl_handle_t dl_open(const char * p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void * dl_sym(dl_handle_t h, const char * s) { return dlsym(h, s); }
#  define DL_PREFIX "lib"
#  define DL_SUFFIX ".so"
#  define PATH_SEP '/'
#endif

#define MESHLLM_NAME "MeshLLM"
#define MESHLLM_ALIGN 64

// ---------------------------------------------------------------- logging / env

static int g_log = -1;
static int g_local_diag = 0; // MESHLLM_MODE=local: explicit CPU diagnostic mode, never a fallback

static void mlog(const char * fmt, ...) {
    if (g_log < 0) {
        const char * v = getenv("MESHLLM_LOG");
        g_log = v ? atoi(v) : 1;
    }
    if (g_log <= 0) return;
    if (g_local_diag) fprintf(stderr, "\x1b[31m[meshllm][MODE DIAGNOSTIC LOCAL - CALCUL SUR LE PC]\x1b[0m ");
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[meshllm] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    fflush(stderr);
    va_end(ap);
}

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double) c.QuadPart * 1000.0 / (double) f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

// ---------------------------------------------------------------- base dir + dynamic backends

// Directory of the module containing addr (ggml-base for siblings, or this backend itself).
static void module_dir(const void * addr, char * out, size_t n) {
    out[0] = 0;
#ifdef _WIN32
    HMODULE h = NULL;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR) addr, &h)) {
        GetModuleFileNameA(h, out, (DWORD) n);
    }
#else
    Dl_info info;
    if (dladdr(addr, &info) && info.dli_fname) {
        snprintf(out, n, "%s", info.dli_fname);
    }
#endif
    char * s = strrchr(out, PATH_SEP);
    if (s) *s = 0; else out[0] = 0;
}

static void base_dir(char * out, size_t n) { module_dir((const void *) &ggml_backend_buffer_init, out, n); }

static dl_handle_t open_in(const char * dir, const char * stem, char * path, size_t n) {
    snprintf(path, n, "%s%c%s%s%s", dir, PATH_SEP, DL_PREFIX, stem, DL_SUFFIX);
    return dir[0] ? dl_open(path) : NULL;
}

// Load a backend library (next to ggml-base first, then next to this backend) and call its
// ggml_backend_init without registering it globally.
static ggml_backend_reg_t load_sibling(const char * stem) {
    char dir[1024], path[1200];
    base_dir(dir, sizeof(dir));
    dl_handle_t h = open_in(dir, stem, path, sizeof(path));
    if (!h) {
        module_dir((const void *) &load_sibling, dir, sizeof(dir));
        h = open_in(dir, stem, path, sizeof(path));
    }
    if (!h) { mlog("cannot load %s%s%s (next to ggml-base or ggml-meshllm)", DL_PREFIX, stem, DL_SUFFIX); return NULL; }
    ggml_backend_init_t init = (ggml_backend_init_t) dl_sym(h, "ggml_backend_init");
    if (!init) {
        // non-DL builds (LM Studio runtime) only export ggml_backend_<name>_reg, e.g. ggml_backend_cpu_reg
        char reg_sym[128];
        const char * dash = strchr(stem, '-');
        snprintf(reg_sym, sizeof(reg_sym), "ggml_backend_%s_reg", dash ? dash + 1 : stem);
        init = (ggml_backend_init_t) dl_sym(h, reg_sym);
        if (init) mlog("%s: using %s (library built without GGML_BACKEND_DL)", path, reg_sym);
    }
    if (!init) { mlog("%s has neither ggml_backend_init nor ggml_backend_<name>_reg", path); return NULL; }
    mlog("loaded %s", path);
    return init();
}

static ggml_backend_dev_t g_cpu_dev = NULL;

// Prefer the plain ggml-cpu library (LM Studio, single-variant builds), else the best scoring CPU variant.
static ggml_backend_dev_t cpu_dev(void) {
    if (g_cpu_dev) return g_cpu_dev;
    ggml_backend_reg_t reg = load_sibling("ggml-cpu");
    if (!reg) {
        static const char * variants[] = { "ggml-cpu-zen4", "ggml-cpu-alderlake", "ggml-cpu-icelake", "ggml-cpu-skylakex",
                                           "ggml-cpu-haswell", "ggml-cpu-sandybridge", "ggml-cpu-sse42", "ggml-cpu-x64",
                                           "ggml-cpu-armv8.2_2", "ggml-cpu-armv8.0_1" };
        int best = 0;
        for (size_t i = 0; i < sizeof(variants) / sizeof(variants[0]); ++i) {
            char dir[1024], path[1200];
            base_dir(dir, sizeof(dir));
            snprintf(path, sizeof(path), "%s%c%s%s%s", dir, PATH_SEP, DL_PREFIX, variants[i], DL_SUFFIX);
            dl_handle_t h = dl_open(path);
            if (!h) continue;
            ggml_backend_score_t sc = (ggml_backend_score_t) dl_sym(h, "ggml_backend_score");
            ggml_backend_init_t init = (ggml_backend_init_t) dl_sym(h, "ggml_backend_init");
            int s = sc ? sc() : 0;
            if (init && s > best) { best = s; reg = init(); mlog("CPU variant %s (score %d)", variants[i], s); }
        }
    }
    if (reg && ggml_backend_reg_dev_count(reg) > 0) g_cpu_dev = ggml_backend_reg_dev_get(reg, 0);
    if (!g_cpu_dev) mlog("FATAL: no CPU backend available for delegation");
    return g_cpu_dev;
}

typedef void (*set_n_threads_fn)(ggml_backend_t, int);

// ---------------------------------------------------------------- config

struct meshllm_cfg {
    char device_name[64];
    char description[256];
    char endpoint[256];   // remote stage worker (through tunnel); empty = local mode
    size_t vram;          // 0 = ask remote
    double connect_timeout_ms; // how long to keep retrying the node before failing hard
    int report_only;      // MESHLLM_ON_UNREACHABLE=report: announce 0 MiB instead of aborting (listing only)
};

static struct meshllm_cfg g_cfg;

static void cfg_init(void) {
    const char * n = getenv("MESHLLM_DEVICE_NAME");
    const char * e = getenv("MESHLLM_ENDPOINT");
    const char * v = getenv("MESHLLM_VRAM_GB");
    const char * m = getenv("MESHLLM_MODE");
    const char * t = getenv("MESHLLM_CONNECT_TIMEOUT_S");
    const char * u = getenv("MESHLLM_ON_UNREACHABLE");
    g_local_diag = m && strcmp(m, "local") == 0;
    snprintf(g_cfg.device_name, sizeof(g_cfg.device_name), "%s", n && *n ? n : "MeshLLM0");
    snprintf(g_cfg.endpoint, sizeof(g_cfg.endpoint), "%s", e ? e : "");
    g_cfg.vram = v ? (size_t) (atof(v) * 1024.0 * 1024.0 * 1024.0) : 0;
    g_cfg.connect_timeout_ms = (t && *t ? atof(t) : 20.0) * 1000.0;
    g_cfg.report_only = u && strcmp(u, "report") == 0;
    if (g_local_diag) g_cfg.endpoint[0] = 0;
    if (!g_cfg.vram && g_local_diag) g_cfg.vram = (size_t) 8 << 30;
    if (!g_local_diag && !g_cfg.endpoint[0]) mlog("ERROR: MESHLLM_ENDPOINT not set and MESHLLM_MODE!=local: MeshLLM0 has no node and will refuse to allocate or compute");
    snprintf(g_cfg.description, sizeof(g_cfg.description), "mesh-llm virtual GPU (%s)",
             g_cfg.endpoint[0] ? g_cfg.endpoint : "local delegation");
}

// ---------------------------------------------------------------- remote (stage worker) plumbing

static ggml_backend_dev_t g_remote_dev = NULL;
static int g_remote_failed = 0; // connection window exhausted: never retried in this process

// Called whenever remote mode needs the node and it is not there. The device then announces 0 MiB,
// refuses to allocate and to initialise (llama.cpp stops with "failed to initialize MeshLLM0 backend"
// as soon as MeshLLM0 is one of the model's devices), so its layers can never run on the PC; a model
// using only CUDA0 keeps working (§2.4). Being asked to run an op without a node is a bug: abort.
static void remote_unavailable(const char * where, int fatal) {
    static int said = 0;
    if (!said++ && !g_cfg.report_only) {
        mlog("FATAL (%s): MeshLLM0 cannot reach its node (%s): announcing 0 MiB, refusing buffers and compute, no local fallback. "
             "MeshLLM0 ne joint pas son noeud : 0 Mio annonce, aucun repli local. Verifiez le tunnel MeshGPU et l'executeur du noeud.",
             where, g_cfg.endpoint[0] ? g_cfg.endpoint : "MESHLLM_ENDPOINT absent");
    }
    if (fatal) GGML_ABORT("MeshLLM0: node unreachable, no local fallback");
}

// Transport: how MeshLLM0 reaches the node's memory/executor. Swapping the route (5.1 a/b/c)
// only adds an entry here; buffers, graph_compute and the device stay untouched.
typedef struct {
    const char * name;
    ggml_backend_dev_t (*open)(const char * endpoint); // NULL on failure, never a local device
} meshllm_transport;

// 5.1(b): ggml-rpc protocol of the same llama.cpp commit, carried by the authenticated TLS 1.3
// MeshGPU tunnel (endpoint = local tunnel port); hashed set_tensor gives the weight cache.
static ggml_backend_dev_t transport_rpc_tunnel_open(const char * endpoint) {
    ggml_backend_reg_t rpc = load_sibling("ggml-rpc");
    if (!rpc) { mlog("remote mode: stage transport library (ggml-rpc) unavailable"); return NULL; }
    typedef ggml_backend_reg_t (*add_server_fn)(const char *);
    add_server_fn add = (add_server_fn) ggml_backend_reg_get_proc_address(rpc, "ggml_backend_rpc_add_server");
    if (!add) { mlog("remote mode: ggml_backend_rpc_add_server missing"); return NULL; }
    ggml_backend_reg_t srv = add(endpoint);
    return (srv && ggml_backend_reg_dev_count(srv) > 0) ? ggml_backend_reg_dev_get(srv, 0) : NULL;
}

// 5.1(a): skippy-stage/2 cannot host private ggml buffers (see docs/choix-techniques.md); explicit failure.
static ggml_backend_dev_t transport_skippy_open(const char * endpoint) {
    (void) endpoint;
    mlog("FATAL: transport skippy-stage/2 not available: mesh-llm stages only load hf:// packages");
    return NULL;
}

static const meshllm_transport g_transports[] = {
    { "rpc-tunnel", transport_rpc_tunnel_open },
    { "skippy",     transport_skippy_open },
};

// Opens the node through the selected transport, retrying for MESHLLM_CONNECT_TIMEOUT_S seconds
// (the tunnel or the node executor may still be starting). Never returns a local device.
static ggml_backend_dev_t remote_dev(void) {
    if (g_remote_dev || g_remote_failed) return g_remote_dev;
    if (!g_cfg.endpoint[0]) { g_remote_failed = 1; return NULL; }
    const char * want = getenv("MESHLLM_TRANSPORT");
    if (!want || !*want) want = "rpc-tunnel";
    const meshllm_transport * t = NULL;
    for (size_t i = 0; i < sizeof(g_transports) / sizeof(g_transports[0]); i++)
        if (strcmp(g_transports[i].name, want) == 0) t = &g_transports[i];
    if (!t) { mlog("FATAL: unknown MESHLLM_TRANSPORT=%s", want); g_remote_failed = 1; return NULL; }
    double t0 = now_ms();
    int attempt = 0;
    for (;;) {
        double ta = now_ms();
        g_remote_dev = t->open(g_cfg.endpoint);
        attempt++;
        if (g_remote_dev) {
            // the last attempt is a full handshake through the tunnel: a fair connection-RTT estimate
            mlog("remote mode: connected to stage worker %s (%s) via %s in %.1f ms (attempt %d, handshake %.1f ms)",
                 g_cfg.endpoint, ggml_backend_dev_description(g_remote_dev), t->name, now_ms() - t0, attempt, now_ms() - ta);
            return g_remote_dev;
        }
        if (now_ms() - t0 >= g_cfg.connect_timeout_ms) break;
        if (attempt == 1) mlog("node executor %s not answering yet via %s, retrying for %.0f s", g_cfg.endpoint, t->name, g_cfg.connect_timeout_ms / 1000.0);
        sleep_ms(500);
    }
    g_remote_failed = 1;
    mlog("FATAL: node executor %s unreachable via %s after %d attempts (tunnel down, wrong pin/secret, or node offline); no local fallback",
         g_cfg.endpoint, t->name, attempt);
    return NULL;
}

// ---------------------------------------------------------------- traffic counters (remote buffers)

// Every remote buffer shares the ggml-rpc buffer functions: they are wrapped once to count what
// MeshLLM0 hands to the node. Weights are "offered": ggml-rpc then skips the ones the node already
// holds (hash cache), so the bytes really sent are measured by the tunnel ("[tunnel] total").
static uint64_t g_bytes_weights = 0, g_bytes_act_up = 0, g_bytes_act_down = 0, g_n_set = 0, g_n_get = 0;
static void (*g_rpc_set)(ggml_backend_buffer_t, struct ggml_tensor *, const void *, size_t, size_t) = NULL;
static void (*g_rpc_get)(ggml_backend_buffer_t, const struct ggml_tensor *, void *, size_t, size_t) = NULL;

static void cnt_set(ggml_backend_buffer_t b, struct ggml_tensor * t, const void * d, size_t off, size_t sz) {
    if (b->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) g_bytes_weights += sz; else g_bytes_act_up += sz;
    g_n_set++;
    g_rpc_set(b, t, d, off, sz);
}

static void cnt_get(ggml_backend_buffer_t b, const struct ggml_tensor * t, void * d, size_t off, size_t sz) {
    g_bytes_act_down += sz;
    g_n_get++;
    g_rpc_get(b, t, d, off, sz);
}

static void log_counters(const char * when) {
    mlog("counters (%s): weights offered %.2f MiB, activations up %.1f KiB, down %.1f KiB, %llu set / %llu get calls",
         when, g_bytes_weights / 1048576.0, g_bytes_act_up / 1024.0, g_bytes_act_down / 1024.0,
         (unsigned long long) g_n_set, (unsigned long long) g_n_get);
}

static int is_remote(void) { return !g_local_diag; }

// ---------------------------------------------------------------- local buffer

struct mbuf_ctx { void * data; };

static void * aligned_alloc_host(size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, MESHLLM_ALIGN);
#else
    void * p = NULL;
    if (posix_memalign(&p, MESHLLM_ALIGN, size ? size : MESHLLM_ALIGN) != 0) return NULL;
    return p;
#endif
}

static void aligned_free_host(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static void mbuf_free(ggml_backend_buffer_t b) {
    struct mbuf_ctx * c = (struct mbuf_ctx *) b->context;
    aligned_free_host(c->data);
    free(c);
}
static void * mbuf_base(ggml_backend_buffer_t b) { return ((struct mbuf_ctx *) b->context)->data; }
static void mbuf_memset(ggml_backend_buffer_t b, struct ggml_tensor * t, uint8_t v, size_t off, size_t sz) {
    (void) b; memset((char *) t->data + off, v, sz);
}
static void mbuf_set(ggml_backend_buffer_t b, struct ggml_tensor * t, const void * d, size_t off, size_t sz) {
    (void) b; memcpy((char *) t->data + off, d, sz);
}
static void mbuf_get(ggml_backend_buffer_t b, const struct ggml_tensor * t, void * d, size_t off, size_t sz) {
    (void) b; memcpy(d, (const char *) t->data + off, sz);
}
static bool mbuf_cpy(ggml_backend_buffer_t b, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    (void) b;
    if (src->buffer && ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}
static void mbuf_clear(ggml_backend_buffer_t b, uint8_t v) { memset(mbuf_base(b), v, b->size); }

static const struct ggml_backend_buffer_i mbuf_iface = {
    /* free_buffer   */ mbuf_free,
    /* get_base      */ mbuf_base,
    /* init_tensor   */ NULL,
    /* memset_tensor */ mbuf_memset,
    /* set_tensor    */ mbuf_set,
    /* get_tensor    */ mbuf_get,
    /* set_tensor_2d */ NULL,
    /* get_tensor_2d */ NULL,
    /* cpy_tensor    */ mbuf_cpy,
    /* clear         */ mbuf_clear,
    /* reset         */ NULL,
    /* set_tensor_n  */ NULL,
    /* get_tensor_n  */ NULL,
    /* cpy_tensor_n  */ NULL,
};

// ---------------------------------------------------------------- buffer type

static struct ggml_backend_buffer_type g_buft;
static struct ggml_backend_device g_dev;
static struct ggml_backend_reg g_reg;
static size_t g_alloc_total = 0;

static ggml_backend_buffer_type_t inner_buft(void) {
    ggml_backend_dev_t r = remote_dev();
    return r ? ggml_backend_dev_buffer_type(r) : NULL;
}

static const char * buft_name(ggml_backend_buffer_type_t b) { (void) b; return g_cfg.device_name; }

static ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t bt, size_t size) {
    if (is_remote()) {
        ggml_backend_buffer_type_t in = inner_buft();
        if (!in) { remote_unavailable("alloc_buffer", 0); return NULL; }
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(in, size);
        if (!b) { mlog("remote buffer of %.2f MiB refused by the node (out of VRAM?)", size / 1048576.0); return NULL; }
        b->buft = bt; // keep the remote buffer implementation, expose it as MeshLLM0 memory
        // count traffic; ggml-rpc recognises its buffers by free_buffer, which stays untouched
        if (!g_rpc_set) { g_rpc_set = b->iface.set_tensor; g_rpc_get = b->iface.get_tensor; }
        if (b->iface.set_tensor == g_rpc_set) b->iface.set_tensor = cnt_set;
        if (b->iface.get_tensor == g_rpc_get) b->iface.get_tensor = cnt_get;
        g_alloc_total += size;
        mlog("remote buffer %.2f MiB allocated on stage worker (total %.2f MiB)", size / 1048576.0,
             g_alloc_total / 1048576.0);
        return b;
    }
    struct mbuf_ctx * c = (struct mbuf_ctx *) calloc(1, sizeof(*c));
    c->data = aligned_alloc_host(size);
    if (!c->data) { free(c); mlog("alloc of %zu bytes failed", size); return NULL; }
    g_alloc_total += size;
    mlog("buffer %.2f MiB allocated (total %.2f MiB)", size / 1048576.0, g_alloc_total / 1048576.0);
    return ggml_backend_buffer_init(bt, mbuf_iface, c, size);
}

static size_t buft_align(ggml_backend_buffer_type_t b) {
    (void) b;
    if (is_remote() && inner_buft()) return ggml_backend_buft_get_alignment(inner_buft());
    return MESHLLM_ALIGN;
}

static size_t buft_max(ggml_backend_buffer_type_t b) {
    (void) b;
    if (is_remote() && inner_buft()) return ggml_backend_buft_get_max_size(inner_buft());
    return SIZE_MAX;
}

static size_t buft_alloc_size(ggml_backend_buffer_type_t b, const struct ggml_tensor * t) {
    (void) b;
    if (is_remote() && inner_buft()) return ggml_backend_buft_get_alloc_size(inner_buft(), (struct ggml_tensor *) t);
    return ggml_nbytes(t);
}

static bool buft_is_host(ggml_backend_buffer_type_t b) { (void) b; return false; }

static struct ggml_backend_buffer_type g_buft = {
    /* iface */ {
        /* get_name         */ buft_name,
        /* alloc_buffer     */ buft_alloc,
        /* alloc_buffer_n   */ NULL,
        /* get_alignment    */ buft_align,
        /* get_max_size     */ buft_max,
        /* get_alloc_size   */ buft_alloc_size,
        /* get_alloc_size_n */ NULL,
        /* is_host          */ buft_is_host,
    },
    /* device  */ &g_dev,
    /* context */ NULL,
};

// ---------------------------------------------------------------- backend

struct mback_ctx {
    ggml_backend_t inner;  // CPU backend (local) or remote stage backend
    uint64_t n_compute;
    double   ms_total;
    uint64_t bytes_in;
    uint64_t bytes_out;
    int      layer_lo, layer_hi;
};

static const char * mback_name(ggml_backend_t b) { (void) b; return g_cfg.device_name; }

static void mback_free(ggml_backend_t b) {
    struct mback_ctx * c = (struct mback_ctx *) b->context;
    mlog("backend freed: %llu graph computes, %.1f ms total, in %.2f MiB, out %.2f MiB",
         (unsigned long long) c->n_compute, c->ms_total, c->bytes_in / 1048576.0, c->bytes_out / 1048576.0);
    if (is_remote() && (g_n_set || g_n_get)) log_counters("end");
    if (c->inner) ggml_backend_free(c->inner);
    free(c);
    free(b);
}

static void mback_sync(ggml_backend_t b) {
    struct mback_ctx * c = (struct mback_ctx *) b->context;
    if (c->inner) ggml_backend_synchronize(c->inner);
}

// llama.cpp names graph nodes "<op>-<layer>" (e.g. "attn_norm-4", "l_out-7").
static int layer_of(const char * name) {
    const char * d = strrchr(name, '-');
    if (!d || !d[1]) return -1;
    for (const char * p = d + 1; *p; ++p) if (*p < '0' || *p > '9') return -1;
    return atoi(d + 1);
}

static int is_param(const struct ggml_tensor * t) {
    return strncmp(t->name, "blk.", 4) == 0 || strncmp(t->name, "cache_", 6) == 0 ||
           strncmp(t->name, "token_embd", 10) == 0 || strncmp(t->name, "output", 6) == 0;
}

static void describe_graph(struct mback_ctx * c, struct ggml_cgraph * g, double ms) {
    int n = ggml_graph_n_nodes(g);
    int lo = 1 << 30, hi = -1;
    const char * in_name = "?";
    size_t in_bytes = 0, out_bytes = 0;
    int64_t in_ne0 = 0, in_ne1 = 0;
    for (int i = 0; i < n; ++i) {
        struct ggml_tensor * t = ggml_graph_node(g, i);
        int l = layer_of(t->name);
        if (l >= 0) { if (l < lo) lo = l; if (l > hi) hi = l; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            struct ggml_tensor * src = t->src[s];
            if (!src || is_param(src) || src->op != GGML_OP_NONE) continue;
            if (g_log >= 3) mlog("  src leaf %s view=%d", src->name, src->view_src != NULL);
            // scheduler copies of incoming tensors are named "<dev>#<name>#k"; activations carry a layer suffix
            const char * h = strchr(src->name, '#');
            if (h && !strstr(src->name, "inp_pos") && !strstr(src->name, "attn_inp") && !strstr(src->name, "out_ids")) {
                in_name = src->name; in_bytes = ggml_nbytes(src); in_ne0 = src->ne[0]; in_ne1 = src->ne[1];
            }
        }
    }
    struct ggml_tensor * last = n > 0 ? ggml_graph_node(g, n - 1) : NULL;
    if (last) out_bytes = ggml_nbytes(last);
    c->bytes_in += in_bytes;
    c->bytes_out += out_bytes;
    if (hi >= 0) { c->layer_lo = lo; c->layer_hi = hi; }
    uint64_t k = c->n_compute;
    if (k <= 3 || (k % 32) == 0 || g_log >= 2) {
        mlog("graph_compute #%llu: %d nodes, layers %d..%d, input %s [%lld x %lld] %.1f KiB, output %s %.1f KiB, %.2f ms (%s)",
             (unsigned long long) k, n, lo == (1 << 30) ? -1 : lo, hi, in_name, (long long) in_ne0, (long long) in_ne1,
             in_bytes / 1024.0, last ? last->name : "-", out_bytes / 1024.0, ms, is_remote() ? "remote stage" : "local");
        if (is_remote()) log_counters("running");
    }
}

static enum ggml_status mback_compute(ggml_backend_t b, struct ggml_cgraph * g) {
    struct mback_ctx * c = (struct mback_ctx *) b->context;
    double t0 = now_ms();
    enum ggml_status st = ggml_backend_graph_compute(c->inner, g);
    ggml_backend_synchronize(c->inner);
    double ms = now_ms() - t0;
    c->n_compute++;
    c->ms_total += ms;
    describe_graph(c, g, ms);
    return st;
}

static const struct ggml_backend_i mback_iface = {
    /* get_name            */ mback_name,
    /* free                */ mback_free,
    /* set_tensor_async    */ NULL,
    /* get_tensor_async    */ NULL,
    /* set_tensor_2d_async */ NULL,
    /* get_tensor_2d_async */ NULL,
    /* cpy_tensor_async    */ NULL,
    /* synchronize         */ mback_sync,
    /* graph_plan_create   */ NULL,
    /* graph_plan_free     */ NULL,
    /* graph_plan_update   */ NULL,
    /* graph_plan_compute  */ NULL,
    /* graph_compute       */ mback_compute,
    /* event_record        */ NULL,
    /* event_wait          */ NULL,
    /* graph_optimize      */ NULL,
};

static ggml_guid_t mback_guid(void) {
    static ggml_guid guid = { 0x6d, 0x65, 0x73, 0x68, 0x6c, 0x6c, 0x6d, 0x30, 0x67, 0x70, 0x75, 0x00, 0x00, 0x00, 0x00, 0x01 };
    return &guid;
}

static void meshllm_set_n_threads(ggml_backend_t b, int n) {
    struct mback_ctx * c = (struct mback_ctx *) b->context;
    if (is_remote() || !c->inner) return;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev());
    set_n_threads_fn fn = (set_n_threads_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(c->inner, n);
}

// ---------------------------------------------------------------- device

static const char * dev_name(ggml_backend_dev_t d) { (void) d; return g_cfg.device_name; }
static const char * dev_desc(ggml_backend_dev_t d) { (void) d; return g_cfg.description; }

static void dev_memory(ggml_backend_dev_t d, size_t * free_b, size_t * total) {
    (void) d;
    if (g_cfg.vram && (g_local_diag || getenv("MESHLLM_VRAM_GB"))) { *total = g_cfg.vram; *free_b = g_cfg.vram > g_alloc_total ? g_cfg.vram - g_alloc_total : 0; return; }
    ggml_backend_dev_t r = remote_dev(); // remote: VRAM announced = node free memory unless overridden
    if (r) { ggml_backend_dev_memory(r, free_b, total); return; }
    *free_b = *total = 0;
    remote_unavailable("get_memory", 0);
}

static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t d) { (void) d; return GGML_BACKEND_DEVICE_TYPE_GPU; }

static void dev_props(ggml_backend_dev_t d, struct ggml_backend_dev_props * p) {
    p->name = dev_name(d);
    p->description = dev_desc(d);
    dev_memory(d, &p->memory_free, &p->memory_total);
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    p->device_id = NULL;
    p->caps.async = false;
    p->caps.host_buffer = false;
    p->caps.buffer_from_host_ptr = false;
    p->caps.events = false;
    p->caps.mmap_support = false;
}

static ggml_backend_t dev_init(ggml_backend_dev_t d, const char * params) {
    (void) params;
    ggml_backend_t inner = NULL;
    if (is_remote()) {
        ggml_backend_dev_t r = remote_dev();
        if (r) inner = ggml_backend_dev_init(r, NULL);
        if (!inner) remote_unavailable("init_backend", 0);
    } else {
        ggml_backend_dev_t cpu = cpu_dev();
        if (cpu) inner = ggml_backend_dev_init(cpu, NULL);
    }
    if (!inner) {
        mlog("FATAL: MeshLLM0 node %s unreachable or not configured; no local fallback (set MESHLLM_MODE=local only for diagnostics)",
             g_cfg.endpoint[0] ? g_cfg.endpoint : "(none)");
        return NULL;
    }
    struct mback_ctx * c = (struct mback_ctx *) calloc(1, sizeof(*c));
    c->inner = inner;
    c->layer_lo = c->layer_hi = -1;
    ggml_backend_t b = (ggml_backend_t) calloc(1, sizeof(struct ggml_backend));
    b->guid = mback_guid();
    b->iface = mback_iface;
    b->device = d;
    b->context = c;
    mlog("backend %s initialised (%s via %s)", g_cfg.device_name, is_remote() ? "remote" : "local",
         ggml_backend_name(inner));
    return b;
}

static ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t d) { (void) d; return &g_buft; }

static bool dev_supports_op(ggml_backend_dev_t d, const struct ggml_tensor * op) {
    (void) d;
    if (is_remote()) {
        ggml_backend_dev_t r = remote_dev();
        if (!r) { remote_unavailable("supports_op", 1); return false; }
        return ggml_backend_dev_supports_op(r, op);
    }
    ggml_backend_dev_t cpu = cpu_dev();
    return cpu ? ggml_backend_dev_supports_op(cpu, op) : false;
}

static bool dev_supports_buft(ggml_backend_dev_t d, ggml_backend_buffer_type_t b) { (void) d; return b == &g_buft; }

static bool dev_offload_op(ggml_backend_dev_t d, const struct ggml_tensor * op) { (void) d; (void) op; return false; }

static struct ggml_backend_device g_dev = {
    /* iface */ {
        /* get_name             */ dev_name,
        /* get_description      */ dev_desc,
        /* get_memory           */ dev_memory,
        /* get_type             */ dev_type,
        /* get_props            */ dev_props,
        /* init_backend         */ dev_init,
        /* get_buffer_type      */ dev_buft,
        /* get_host_buffer_type */ NULL,
        /* buffer_from_host_ptr */ NULL,
        /* supports_op          */ dev_supports_op,
        /* supports_buft        */ dev_supports_buft,
        /* offload_op           */ dev_offload_op,
        /* event_new            */ NULL,
        /* event_free           */ NULL,
        /* event_synchronize    */ NULL,
    },
    /* reg     */ &g_reg,
    /* context */ NULL,
};

// ---------------------------------------------------------------- registry

static const char * reg_name(ggml_backend_reg_t r) { (void) r; return MESHLLM_NAME; }
static size_t reg_count(ggml_backend_reg_t r) { (void) r; return 1; }
static ggml_backend_dev_t reg_dev(ggml_backend_reg_t r, size_t i) { (void) r; return i == 0 ? &g_dev : NULL; }
static void * reg_proc(ggml_backend_reg_t r, const char * name) {
    (void) r;
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) return (void *) meshllm_set_n_threads;
    return NULL;
}

static struct ggml_backend_reg g_reg = {
    /* api_version */ GGML_BACKEND_API_VERSION,
    /* iface */ { reg_name, reg_count, reg_dev, reg_proc },
    /* context */ NULL,
};

// ggml-rpc aborts the process when the node connection breaks (RPC_STATUS_ASSERT). Say why, in the
// user's terms: the layers were NOT moved to the PC. (ggml_abort calls abort() right after.)
static ggml_abort_callback_t g_prev_abort = NULL;
static void meshllm_abort_cb(const char * msg) {
    if (msg && (strstr(msg, "RPC") || strstr(msg, "rpc"))) {
        fprintf(stderr, "[meshllm] FATAL: connection to the MeshLLM0 node lost during computation (%s). "
                        "No local fallback: the engine stops. Connexion au noeud MeshLLM0 perdue : arret franc, aucun repli local.\n",
                g_cfg.endpoint);
        log_counters("lost");
    }
    if (g_prev_abort) { g_prev_abort(msg); return; }
    fprintf(stderr, "%s\n", msg ? msg : "");
    fflush(stderr);
}

static ggml_backend_reg_t meshllm_reg(void) {
    static int inited = 0;
    if (!inited) {
        inited = 1;
        cfg_init();
        if (is_remote()) {
#ifndef _WIN32
            // a write to a closed node socket must fail with EPIPE (then a clear error), not kill the host silently
            signal(SIGPIPE, SIG_IGN);
#endif
            g_prev_abort = ggml_set_abort_callback(meshllm_abort_cb);
        }
        mlog("registry %s loaded: device %s, mode %s, api v%d", MESHLLM_NAME, g_cfg.device_name,
             is_remote() ? "remote" : "local", GGML_BACKEND_API_VERSION);
    }
    return &g_reg;
}

static int meshllm_score(void) { return 1; }

GGML_BACKEND_DL_IMPL(meshllm_reg)
GGML_BACKEND_DL_SCORE_IMPL(meshllm_score)
