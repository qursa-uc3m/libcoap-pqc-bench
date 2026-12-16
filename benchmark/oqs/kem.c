/* Optional ML-KEM implementation for the benchmark. wolfSSL owns the
 * DTLS transcript, group IDs and key storage. Convert at the callback
 * boundary so that both backends use the same wire format. */
#include <wolfssl/options.h>
#include <wolfssl/ssl.h>
#include <wolfssl/wolfcrypt/cryptocb.h>
#include <wolfssl/wolfcrypt/error-crypt.h>
#include <wolfssl/wolfcrypt/wc_mlkem.h>
#include <oqs/oqs.h>
#include <stdio.h>

static int kem_callback(int id, wc_CryptoInfo *info, void *ctx)
{
    MlKemKey *key;
    OQS_KEM *kem;
    const char *name, *operation;
    unsigned char pk[WC_ML_KEM_MAX_PUBLIC_KEY_SIZE];
    unsigned char sk[WC_ML_KEM_MAX_PRIVATE_KEY_SIZE];
    word32 pk_len, sk_len, ct_len;
    int rc = BAD_STATE_E;
    (void)id;
    (void)ctx;
    if (info->algo_type != WC_ALGO_TYPE_PK)
        return CRYPTOCB_UNAVAILABLE;
    switch (info->pk.type) {
    case WC_PK_TYPE_PQC_KEM_KEYGEN:
        if (info->pk.pqc_kem_kg.type != WC_PQC_KEM_TYPE_MLKEM)
            return BAD_FUNC_ARG;
        key = info->pk.pqc_kem_kg.key;
        operation = "keygen";
        break;
    case WC_PK_TYPE_PQC_KEM_ENCAPS:
        if (info->pk.pqc_encaps.type != WC_PQC_KEM_TYPE_MLKEM)
            return BAD_FUNC_ARG;
        key = info->pk.pqc_encaps.key;
        operation = "encaps";
        break;
    case WC_PK_TYPE_PQC_KEM_DECAPS:
        if (info->pk.pqc_decaps.type != WC_PQC_KEM_TYPE_MLKEM)
            return BAD_FUNC_ARG;
        key = info->pk.pqc_decaps.key;
        operation = "decaps";
        break;
    default:
        return CRYPTOCB_UNAVAILABLE;
    }
    switch (key->type) {
    case WC_ML_KEM_512:  name = OQS_KEM_alg_ml_kem_512; break;
    case WC_ML_KEM_768:  name = OQS_KEM_alg_ml_kem_768; break;
    case WC_ML_KEM_1024: name = OQS_KEM_alg_ml_kem_1024; break;
    default: return BAD_FUNC_ARG;
    }
    kem = OQS_KEM_new(name);
    if (!kem)
        return BAD_STATE_E;
    if (wc_MlKemKey_PublicKeySize(key, &pk_len) ||
        wc_MlKemKey_PrivateKeySize(key, &sk_len) ||
        wc_MlKemKey_CipherTextSize(key, &ct_len) ||
        pk_len != kem->length_public_key || sk_len != kem->length_secret_key ||
        ct_len != kem->length_ciphertext || kem->length_shared_secret != WC_ML_KEM_SS_SZ)
        goto done;
    switch (info->pk.type) {
    case WC_PK_TYPE_PQC_KEM_KEYGEN:
        if (OQS_KEM_keypair(kem, pk, sk) == OQS_SUCCESS)
            rc = wc_MlKemKey_DecodePrivateKey(key, sk, sk_len);
        break;
    case WC_PK_TYPE_PQC_KEM_ENCAPS:
        if (info->pk.pqc_encaps.ciphertextLen == ct_len &&
            info->pk.pqc_encaps.sharedSecretLen == WC_ML_KEM_SS_SZ &&
            !wc_MlKemKey_EncodePublicKey(key, pk, pk_len) &&
            OQS_KEM_encaps(kem, info->pk.pqc_encaps.ciphertext,
                           info->pk.pqc_encaps.sharedSecret, pk) == OQS_SUCCESS)
            rc = 0;
        break;
    case WC_PK_TYPE_PQC_KEM_DECAPS:
        if (info->pk.pqc_decaps.ciphertextLen == ct_len &&
            info->pk.pqc_decaps.sharedSecretLen == WC_ML_KEM_SS_SZ &&
            !wc_MlKemKey_EncodePrivateKey(key, sk, sk_len) &&
            OQS_KEM_decaps(kem, info->pk.pqc_decaps.sharedSecret,
                           info->pk.pqc_decaps.ciphertext, sk) == OQS_SUCCESS)
            rc = 0;
        break;
    }
done:
    OQS_MEM_cleanse(sk, sizeof(sk));
    OQS_KEM_free(kem);
    if (!rc)
        fprintf(stderr, "liboqs %s %s\n", operation, name);
    return rc;
}

int bench_register_oqs(WOLFSSL_CTX *ctx)
{
    const int device = 1234;
    OQS_init();
    return wc_CryptoCb_RegisterDevice(device, kem_callback, NULL) == 0 &&
           wolfSSL_CTX_SetDevId(ctx, device) == WOLFSSL_SUCCESS;
}
