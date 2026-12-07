// LM Studio shim: replaces the runtime's ggml_llamacpp.dll (the ggml registry, renamed by LM Studio)
// and forwards every export to ggml_llamacpp_orig.dll. LM Studio's engine (llm_engine.dll -> llama.dll)
// only calls ggml_backend_load_all() when no backend is registered, which never happens because CPU and
// CUDA are linked in; GGML_BACKEND_PATH is therefore ignored. The shim loads that backend itself, once,
// on the first registry query.
#define GGML_BUILD
#define GGML_SHARED
#define GGML_BACKEND_BUILD
#define GGML_BACKEND_SHARED
#include "ggml-backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

static HMODULE g_orig;
static volatile LONG g_injected;

static FARPROC orig(const char * name) {
    if (!g_orig) {
        char path[MAX_PATH];
        HMODULE self = NULL;
        GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR) (void *) &orig, &self);
        GetModuleFileNameA(self, path, MAX_PATH);
        char * s = strrchr(path, '\\');
        if (s) strcpy(s + 1, "ggml_llamacpp_orig.dll");
        g_orig = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!g_orig) { fprintf(stderr, "[meshllm-shim] cannot load %s\n", path); abort(); }
    }
    FARPROC p = GetProcAddress(g_orig, name);
    if (!p) { fprintf(stderr, "[meshllm-shim] missing export %s\n", name); abort(); }
    return p;
}

#define FWD(ret, name, params, args)                       \
    typedef ret (*name##_t) params;                        \
    static ret name##_impl params { return ((name##_t) orig(#name)) args; }

FWD(ggml_backend_reg_t, ggml_backend_load, (const char * path), (path))

static void inject(void) {
    if (InterlockedCompareExchange(&g_injected, 1, 0) != 0) return;
    const char * p = getenv("GGML_BACKEND_PATH");
    if (p && *p) {
        ggml_backend_reg_t r = ggml_backend_load_impl(p);
        fprintf(stderr, "[meshllm-shim] GGML_BACKEND_PATH=%s -> %s\n", p, r ? "registered" : "FAILED");
    }
}

#define HOOKED(ret, name, params, args) \
    FWD(ret, name, params, args)        \
    ret name params { inject(); return name##_impl args; }

#define PLAIN(ret, name, params, args) \
    FWD(ret, name, params, args)       \
    ret name params { return name##_impl args; }

HOOKED(size_t, ggml_backend_dev_count, (void), ())
HOOKED(ggml_backend_dev_t, ggml_backend_dev_get, (size_t i), (i))
HOOKED(ggml_backend_dev_t, ggml_backend_dev_by_type, (enum ggml_backend_dev_type t), (t))
HOOKED(ggml_backend_dev_t, ggml_backend_dev_by_name, (const char * n), (n))
HOOKED(size_t, ggml_backend_reg_count, (void), ())
HOOKED(ggml_backend_reg_t, ggml_backend_reg_get, (size_t i), (i))
HOOKED(ggml_backend_reg_t, ggml_backend_reg_by_name, (const char * n), (n))
HOOKED(ggml_backend_t, ggml_backend_init_by_name, (const char * n, const char * p), (n, p))
HOOKED(ggml_backend_t, ggml_backend_init_by_type, (enum ggml_backend_dev_type t, const char * p), (t, p))
HOOKED(ggml_backend_t, ggml_backend_init_best, (void), ())
PLAIN(void, ggml_backend_register, (ggml_backend_reg_t r), (r))
PLAIN(void, ggml_backend_device_register, (ggml_backend_dev_t d), (d))
PLAIN(void, ggml_backend_unload, (ggml_backend_reg_t r), (r))
PLAIN(void, ggml_backend_load_all_from_path, (const char * d), (d))

ggml_backend_reg_t ggml_backend_load(const char * path) { return ggml_backend_load_impl(path); }

typedef void (*load_all_t)(void);
void ggml_backend_load_all(void) {
    ((load_all_t) orig("ggml_backend_load_all"))();  // already honours GGML_BACKEND_PATH
    InterlockedExchange(&g_injected, 1);
}
