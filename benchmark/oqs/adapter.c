/* Keep benchmark registration and operation evidence outside the callback
 * library. The library owns key conversion, randomness and ML-KEM calls. */
#include <woqs.h>
#include <wolfssl/ssl.h>
#include <wolfssl/wolfcrypt/wc_mlkem.h>
#include <wolfssl/wolfcrypt/error-crypt.h>
#include <oqs/oqs.h>
#include <stdio.h>

static int measured_callback(int id, wc_CryptoInfo *info, void *ctx)
{
    const MlKemKey *key;
    const char *operation, *name;
    int rc = woqs_mlkem_cb(id, info, ctx);
    if (rc != 0)
        return rc;

    switch (info->pk.type) {
    case WC_PK_TYPE_PQC_KEM_KEYGEN:
        operation = "keygen";
        key = info->pk.pqc_kem_kg.key;
        break;
    case WC_PK_TYPE_PQC_KEM_ENCAPS:
        operation = "encaps";
        key = info->pk.pqc_encaps.key;
        break;
    case WC_PK_TYPE_PQC_KEM_DECAPS:
        operation = "decaps";
        key = info->pk.pqc_decaps.key;
        break;
    default:
        return BAD_STATE_E;
    }
    switch (key->type) {
    case WC_ML_KEM_512:  name = OQS_KEM_alg_ml_kem_512; break;
    case WC_ML_KEM_768:  name = OQS_KEM_alg_ml_kem_768; break;
    case WC_ML_KEM_1024: name = OQS_KEM_alg_ml_kem_1024; break;
    default: return BAD_STATE_E;
    }
    fprintf(stderr, "liboqs %s %s\n", operation, name);
    return 0;
}

int bench_register_oqs(WOLFSSL_CTX *ctx)
{
    const int device = 1234;
    OQS_init();
    if (wc_CryptoCb_RegisterDevice(device, measured_callback, NULL) != 0)
        return 0;
    if (wolfSSL_CTX_SetDevId(ctx, device) != WOLFSSL_SUCCESS) {
        wc_CryptoCb_UnRegisterDevice(device);
        return 0;
    }
    fprintf(stderr, "wolfssl-oqs-callback %s\n", WOQS_REVISION);
    return 1;
}
