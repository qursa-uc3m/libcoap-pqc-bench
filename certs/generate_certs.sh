#!/bin/bash
set -e
umask 077

# Import configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# Load environment configuration
source "${REPO_ROOT}/config.env"
if [ -f "${REPO_ROOT}/config.local.env" ]; then
    source "${REPO_ROOT}/config.local.env"
fi

# Default values
source "$REPO_ROOT/openssl_env.sh"
OPENSSL=${OPENSSL:-$OPENSSL_DIR/bin/openssl}
RASP_SYNC=false
RPI_ADDRESS="${RASPBERRY_PI_IP}"
RPI_USER="${RASPBERRY_PI_USER:-root}"
RPI_PATH="${RASPBERRY_PI_PATH:-~/libcoap-pqc-bench}"

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --rasp)
      RASP_SYNC=true
      shift
      ;;
    --rpi-address)
      RPI_ADDRESS="$2"
      shift 2
      ;;
    --rpi-user)
      RPI_USER="$2"
      shift 2
      ;;
    --help)
      echo "Usage: $0 [options]"
      echo "Options:"
      echo "  --rasp              Sync certificates to Raspberry Pi after generation"
      echo "  --rpi-address ADDR  Specify Raspberry Pi IP address (default: ${RPI_ADDRESS})"
      echo "  --rpi-user USER     Specify Raspberry Pi username (default: ${RPI_USER})"
      echo "  --help              Display this help message"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      echo "Use --help for usage information"
      exit 1
      ;;
  esac
done

if [[ ! -x "$OPENSSL" || ! -f "$OPENSSL_MODULES/oqsprovider.so" ]]; then
    echo "Build the certificate tools with certs/oqs_prov_install/install_openssl3_and_oqs_provider.sh" >&2
    exit 1
fi
CERT_BASE_DIR="${CERT_OUTPUT_DIR:-$SCRIPT_DIR}"
mkdir -p "$CERT_BASE_DIR"/{mldsa,falcon,rsa,ec}
CERT_BASE_DIR=$(realpath "$CERT_BASE_DIR")
work=$(mktemp -d)
trap 'rm -f "$work/root.conf" "$work/entity.conf"; rmdir "$work"' EXIT
cd "$work"
"$OPENSSL" list -providers

# Generate conf files.
printf "\
[ req ]\n\
prompt                 = no\n\
distinguished_name     = req_distinguished_name\n\
\n\
[ req_distinguished_name ]\n\
C                      = CA\n\
ST                     = ON\n\
L                      = Waterloo\n\
O                      = wolfSSL Inc.\n\
OU                     = Engineering\n\
CN                     = Root Certificate\n\
emailAddress           = root@wolfssl.com\n\
\n\
[ ca_extensions ]\n\
subjectKeyIdentifier   = hash\n\
authorityKeyIdentifier = keyid:always,issuer:always\n\
keyUsage               = critical, keyCertSign\n\
basicConstraints       = critical, CA:true\n" > root.conf

printf "\
[ req ]\n\
prompt                 = no\n\
distinguished_name     = req_distinguished_name\n\
\n\
[ req_distinguished_name ]\n\
C                      = CA\n\
ST                     = ON\n\
L                      = Waterloo\n\
O                      = wolfSSL Inc.\n\
OU                     = Engineering\n\
CN                     = Entity Certificate\n\
emailAddress           = entity@wolfssl.com\n\
\n\
[ x509v3_extensions ]\n\
subjectAltName = IP:127.0.0.1,IP:::1,DNS:localhost${RPI_ADDRESS:+,IP:$RPI_ADDRESS}\n\
subjectKeyIdentifier   = hash\n\
authorityKeyIdentifier = keyid:always,issuer:always\n\
keyUsage               = critical, digitalSignature\n\
extendedKeyUsage       = critical, serverAuth,clientAuth\n\
basicConstraints       = critical, CA:false\n" > entity.conf

generate_chain() {
    local prefix="$CERT_BASE_DIR/$1" serial=$2
    shift 2
    echo "Generating ${prefix##*/}"
    "$OPENSSL" genpkey "$@" -out "${prefix}_root_key.pem"
    "$OPENSSL" genpkey "$@" -out "${prefix}_entity_key.pem"
    "$OPENSSL" req -x509 -config root.conf -extensions ca_extensions -days 1095 \
        -set_serial "$serial" -key "${prefix}_root_key.pem" -out "${prefix}_root_cert.pem"
    "$OPENSSL" req -new -config entity.conf -key "${prefix}_entity_key.pem" \
        -out "${prefix}_entity_req.pem"
    "$OPENSSL" x509 -req -in "${prefix}_entity_req.pem" -CA "${prefix}_root_cert.pem" \
        -CAkey "${prefix}_root_key.pem" -extfile entity.conf -extensions x509v3_extensions \
        -days 1095 -set_serial "$((serial + 1))" -out "${prefix}_entity_cert.pem"
    "$OPENSSL" verify -no-CApath -check_ss_sig -CAfile "${prefix}_root_cert.pem" "${prefix}_entity_cert.pem"
}

generate_chain mldsa/mldsa44 256 -algorithm ML-DSA-44
generate_chain mldsa/mldsa65 512 -algorithm ML-DSA-65
generate_chain mldsa/mldsa87 1024 -algorithm ML-DSA-87
generate_chain falcon/falcon512 512 -algorithm falcon512
generate_chain falcon/falcon1024 1024 -algorithm falcon1024
generate_chain rsa/rsa_2048 512 -algorithm RSA -pkeyopt rsa_keygen_bits:2048
generate_chain ec/p256 2048 -algorithm EC -pkeyopt ec_paramgen_curve:prime256v1
generate_chain ec/Ed25519 4096 -algorithm ED25519

# Sync to Raspberry Pi if requested
###############################################################################

if [ "$RASP_SYNC" = true ]; then
    echo "----------------------------------------------------------"
    echo "Syncing certificates to Raspberry Pi at ${RPI_ADDRESS}..."
    
    # Create the directory on the RPi first
    ssh ${RPI_USER}@${RPI_ADDRESS} "mkdir -p ${RPI_PATH}/certs"
    
    # Only the test leaf credentials and trust anchors belong on the Pi.
    rsync -avz --include='*/' --include='*_entity_cert.pem' --include='*_entity_key.pem' \
        --include='*_root_cert.pem' --exclude='*' "${CERT_BASE_DIR}/"{mldsa,falcon,rsa,ec} \
        "${RPI_USER}@${RPI_ADDRESS}:${RPI_PATH}/certs/"
    
    echo "Certificate sync to Raspberry Pi successful!"
fi
