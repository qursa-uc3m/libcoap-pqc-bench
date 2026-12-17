# Local certificate tools

Run these commands from the repository root.

```bash
./certs/oqs_prov_install/install_openssl3_and_oqs_provider.sh
source ./openssl_env.sh
openssl version
openssl list -providers
```

The installer builds OpenSSL 3.6.5 in `.deps/openssl-local`, liboqs 0.17.0 in `.deps/local`, and the oqs-provider module in `oqs-provider/build/lib`. The provider uses commit `9b60faa` because release 0.12.0 uses outdated liboqs identifiers for SNOVA and MQOM. OpenSSL supplies ML-DSA and the provider supplies Falcon. When wolfSSL has already been installed, this also builds the optional liboqs ML-KEM adapter. The provider is only used for certificates.

The generation and test scripts load the environment automatically. The source command above is only needed for interactive use. It affects the current shell. No system configuration changes are required.

The generated certificates cover localhost, 127.0.0.1 and ::1. The generator also includes `RASPBERRY_PI_IP` or the address passed with `--rpi-address`. Use `--rasp` to copy test credentials to the Pi. Legacy Falcon and Dilithium files are left in place. The current generator uses `falcon512`, `falcon1024` and `mldsa*` filenames.
