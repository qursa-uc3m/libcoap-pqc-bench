// Adapt the benchmark's optional ML-KEM callback to Paho's context hook.
// Private-use KEMs are provided by the experimental wolfSSL build itself.
#include <wolfssl/options.h>
#include <wolfssl/ssl.h>
#include <bench_oqs.h>

extern "C" int mqttsn_configure_wolfssl(WOLFSSL_CTX* ctx)
{
    return bench_kem_init(ctx);
}
