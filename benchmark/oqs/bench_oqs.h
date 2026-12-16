/* Included after wolfssl/ssl.h by the three DTLS integrations.
 * Load the optional module from this installation only. Keep it loaded
 * for the lifetime of the wolfCrypt callback registry. */
#include <dlfcn.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

static int bench_kem_init(WOLFSSL_CTX *ctx) {
    const char *backend = getenv("BENCH_KEM_BACKEND");
    int (*init)(WOLFSSL_CTX *);
    void *module, *symbol;

    if (!backend || !strcmp(backend, "native"))
        return 1;
    if (strcmp(backend, "liboqs"))
        return 0;
    module = dlopen(BENCH_OQS_PATH, RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        fprintf(stderr, "Cannot load liboqs adapter: %s\n", dlerror());
        return 0;
    }
    symbol = dlsym(module, "bench_register_oqs");
    if (!symbol)
        return 0;
    memcpy(&init, &symbol, sizeof(init));
    return init(ctx);
}
