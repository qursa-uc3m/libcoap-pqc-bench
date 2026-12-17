#!/bin/bash

# run_benchmarks.sh - automated PQC protocol benchmark runner

# Script directory and repository root
BENCHMARK_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$BENCHMARK_SCRIPT_DIR")"

# Source certificate configuration (note: this will overwrite SCRIPT_DIR, so we use BENCHMARK_SCRIPT_DIR)
source "${REPO_ROOT}/certs/config_certs.sh"

source "$REPO_ROOT/config.env"
if [[ -f "$REPO_ROOT/config.local.env" ]]; then source "$REPO_ROOT/config.local.env"; fi
PYTHON="$REPO_ROOT/.bench-env/bin/python"
[[ -x $PYTHON ]] || PYTHON=python3
BACKEND=native
REPORT=false
REPORT_ARGS=()
RUN_COUNT=0
# Set timing defaults (can be overridden in config.env or config.local.env)
TIMING_RETRY_LOCAL="${TIMING_RETRY_LOCAL:-2.0}"
TIMING_RETRY_REMOTE="${TIMING_RETRY_REMOTE:-5.0}"
TIMING_PAUSE_BETWEEN_RUNS_LOCAL="${TIMING_PAUSE_BETWEEN_RUNS_LOCAL:-2}"
TIMING_PAUSE_BETWEEN_RUNS_REMOTE="${TIMING_PAUSE_BETWEEN_RUNS_REMOTE:-10}"

# Color codes for output formatting
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Default values
NUM_CLIENTS=""
OBSERVE_TIME=""
PARALLELIZATION=""
CLIENT_AUTH="no"
# Protocol selection: coap (default) or mqttsn
PROTOCOL="coap"
# Pause between benchmark runs (uses config values, can be overridden with -pause)
PAUSE_BETWEEN_RUNS=""
RASP_SERVER="false"
MEASURE_ENERGY="${MEASURE_ENERGY:-false}"
CERT_CONFIGS_FILTER=""
SECURITY_MODES="pki psk nosec"
SKIP_CONFIRM="false"
VERBOSE="false"
MAX_RETRIES=1
BENCH_SEED=1
BENCH_MESSAGES=${BENCH_MESSAGES:-1}
BENCH_GATEWAY_WAKEUP=${BENCH_GATEWAY_WAKEUP:-eventfd}
export BENCH_MQTTSN_CLIENT=${BENCH_MQTTSN_CLIENT:-paho}
BENCH_QOS=0
export BENCH_MQTTSN_RETRY_MS=0
export BENCH_DEADLINE=""
export BENCH_QOS BENCH_MESSAGES BENCH_GATEWAY_WAKEUP BENCH_TRACE_SEED BENCH_OUTCOME
BENCHMARK_FAILURES=0
RESOURCES="time,async"  # Default resources to test
ASYNC_DELAY=""          # Optional delay parameter for async resource
ITERATIONS=1            # Default to 1 iteration (no iteration mode)
SESSION_ID=""           # Unique identifier for this benchmark session
SCENARIOS="A,B,C"       # Default scenarios: A,B,C for CoAP; pub,sub for MQTT-SN
NETWORK_CONDITION=""    # Network condition label for data organization

# Algorithm configuration (new flags: -groups and -signatures)
GROUPS_LIST=""  # Choose the default once the backend is known.
SIGNATURES_LIST="ML_DSA_65"  # Default signature algorithm

# Available algorithm lists for "all" option
source "$BENCHMARK_SCRIPT_DIR/groups.sh"
ALL_SIGNATURES="RSA_2048,EC_P256,EC_ED25519,ML_DSA_44,ML_DSA_65,ML_DSA_87,FALCON_LEVEL1,FALCON_LEVEL5"

# Benchmark data directories - all data stored under benchmark/data/
DATA_BASE="${BENCH_DATA_ROOT:-$BENCHMARK_SCRIPT_DIR/data}"
RAW_DATA_DIR="${DATA_BASE}/raw"
export BENCH_DATA_DIR

show_help() {
    echo -e "${BLUE}Benchmark Automation Script for PQC Protocols${NC}"
    echo
    echo "Usage: $0 -n NUM_CLIENTS [OPTIONS]"
    echo
    echo "Required arguments:"
    echo "  -n NUM_CLIENTS        Number of clients for benchmarking"
    echo
    echo "Protocol selection:"
    echo "  -protocol PROTOCOL    Protocol to benchmark [coap|mqttsn] (default: coap)"
    echo "                        coap: CoAP over DTLS (libcoap)"
    echo "                        mqttsn: MQTT-SN 1.2 via the Paho gateway"
    echo "  -mqttsn-client STACK  paho (default) or wolfmqtt"
    echo "  -mqttsn-retry-ms MS   MQTT-SN response timeout, up to 3 resends (0 disables, default)"
    echo
    echo "Optional arguments:"
    echo "  -s TIME               Time for observer mode in seconds (enables observer mode)"
    echo "  -parallelization MODE Parallelization mode [background|parallel] (default: none)"
    echo "                        background starts concurrent processes"
    echo "                        parallel uses GNU parallel"
    echo "  -client-auth MODE     Client authentication mode [yes|no] (default: no)"
    echo "  -pause SECONDS        Pause between runs (defaults in config.env)"
    echo "  -rasp                 Enable RASP server mode (default: local server)"
    echo "  -energy               CodeCarbon locally or FNIRSI with -rasp"
    echo "  -backend NAME         native (default), liboqs (ML-KEM callback), oqs-experimental or mixed"
    echo "  -report               Aggregate and plot this session after completion"
    echo "  -comprehensive        Include the full plot gallery and comparison tables"
    echo "  -cert-filter PATTERN  Only run certificate configs matching pattern (comma-separated)"
    echo "  -security MODES       Security modes to test (comma-separated: pki,psk,nosec)"
    echo "                        Note: MQTT-SN only supports pki,nosec (no PSK)"
    echo "  -resources RES        Resources to test (comma-separated: time,async or async?2,example_data)"
    echo "                        For async, you can specify delay with async?N where N is seconds"
    echo "  -async-delay SECONDS  Set delay for async resource (alternative to async?N syntax)"
    echo "  -scenarios SCENARIOS  Scenarios to run (comma-separated):"
    echo "                        CoAP: A,B,C (A=time+con, B=async, C=time+non)"
    echo "                        MQTT-SN: pub,sub (pub=publisher, sub=subscriber)"
    echo "                        Default: A,B,C (CoAP) or pub,sub (MQTT-SN)"
    echo "  -iterations N         Run each test configuration N times (enables iteration mode)"
    echo "  -network NAME         Verify a named profile or record a custom label"
    echo "  -seed N               Randomized complete blocks and Observe trace (default 1)"
    echo "  -messages N           GETs or publishes per session (default 1)"
    echo "  -deadline SECONDS     Override client process timeout (positive seconds)"
    echo "  -attempts N           Maximum batch attempts (default 1)"
    echo "  -gateway-wakeup MODE  eventfd (default) or poll"
    echo "  -qos 0|1              MQTT-SN publish submission (0) or PUBACK (1)"
    echo "  -groups GROUPS        KEM groups, comma separated (default ML_KEM_768)"
    echo "                        'all' selects $ALL_GROUPS"
    echo "                        with -backend liboqs, all selects $OQS_GROUPS"
    echo "                        with -backend oqs-experimental, all selects $EXPERIMENTAL_GROUPS (default HQC_1)"
    echo "  -signatures SIGS      Certificate types, comma separated (default ML_DSA_65)"
    echo "                        'all' selects $ALL_SIGNATURES"
    echo "  -y                    Skip confirmation prompts"
    echo "  -v                    Verbose output"
    echo "  -h, --help            Show this help message"
    echo
    echo "CoAP Examples:"
    echo "  $0 -n 100 -protocol coap"
    echo "  $0 -n 50 -s 30 -parallelization parallel -client-auth yes"
    echo "  $0 -n 20 -signatures ML_DSA_65,FALCON_LEVEL1 -security pki,psk -energy"
    echo
    echo "MQTT-SN Examples:"
    echo "  $0 -n 100 -protocol mqttsn -security pki -scenarios pub"
    echo "  $0 -n 50 -protocol mqttsn -scenarios pub,sub -groups KYBER_LEVEL3"
    echo
}

# Log messages with timestamps and colors
log() {
    local level=$1
    local message=$2
    local timestamp=$(date +"%Y-%m-%d %H:%M:%S")

    case "$level" in
        "INFO")
            echo -e "${BLUE}[$timestamp] [INFO] ${message}${NC}"
            ;;
        "SUCCESS")
            echo -e "${GREEN}[$timestamp] [SUCCESS] ${message}${NC}"
            ;;
        "WARNING")
            echo -e "${YELLOW}[$timestamp] [WARNING] ${message}${NC}"
            ;;
        "ERROR")
            echo -e "${RED}[$timestamp] [ERROR] ${message}${NC}"
            ;;
        "HEADER")
            echo -e "\n${CYAN}[$timestamp] ======================${NC}"
            echo -e "${CYAN}[$timestamp] ${message}${NC}"
            echo -e "${CYAN}[$timestamp] ======================${NC}"
            ;;
        *)
            echo -e "[$timestamp] ${message}"
            ;;
    esac
}

# Check if required dependencies are installed
fail() { log ERROR "$1" >&2; exit 1; }

check_dependencies() {
    local tool
    for tool in tshark dumpcap ss; do
        command -v "$tool" >/dev/null || fail "Missing $tool"
    done
    if [[ $PARALLELIZATION == parallel ]]; then
        command -v parallel >/dev/null || fail "Install GNU parallel"
    fi
    if [[ $PROTOCOL == coap ]]; then
        [[ -x $REPO_ROOT/libcoap/build/bin/coap-client ]] || fail "Install libcoap"
        if [[ $SECURITY_MODES == *psk* ]]; then
            [[ -s $REPO_ROOT/pskeys/active_psk.txt ]] || fail "Activate a PSK first"
        fi
    else
        source "$BENCHMARK_SCRIPT_DIR/mqttsn-client.sh"
        for tool in pub sub; do
            [[ -x $REPO_ROOT/$mqttsn_client_dir/build/bin/sn-$tool ]] || fail "Run scripts/install_mqttsn_clients.sh $BENCH_MQTTSN_CLIENT"
        done
    fi
    if [[ $BACKEND == liboqs ]]; then
        [[ -f $REPO_ROOT/.deps/local/lib/bench_oqs.so ]] || fail "Run scripts/install_liboqs_for_wolfssl.sh"
    elif [[ $BACKEND == oqs-experimental || $BACKEND == mixed ]]; then
        grep -q 'wolfssl/oqs_groups.def' "$REPO_ROOT/.deps/local/include/wolfssl/ssl.h" ||
            fail "Build both endpoints with scripts/install_wolfssl.sh --experimental-oqs"
    fi
    "$PYTHON" -c 'import numpy, pandas' || fail "Install benchmark/requirements.txt"
    if [[ $REPORT == true ]]; then
        "$PYTHON" -c 'import scipy, matplotlib' || fail "Install benchmark/requirements.txt for reports"
    fi
}

# Reject typos and duplicates before any timed work. A repeated configuration
# would otherwise overwrite a result in the same iteration.
validate_list() {
    local value=$1 allowed=$2 item seen=,
    local -a items
    [[ $value =~ ^[[:alnum:]_-]+(,[[:alnum:]_-]+)*$ ]] || fail "Invalid list: $value"
    IFS=, read -ra items <<< "$value"
    for item in "${items[@]}"; do
        [[ ,$allowed, == *",$item,"* ]] || fail "Unsupported $item. Choose from $allowed"
        [[ $seen != *",$item,"* ]] || fail "Duplicate $item"
        seen+="$item,"
    done
}

# Parse resource string to extract resource and parameters
parse_resource() {
    local resource_str="$1"
    local resource_name=""
    local delay_param=""

    # Check if this is an async resource with delay parameter
    if [[ "$resource_str" =~ ^async\?([0-9]+)$ ]]; then
        resource_name="async"
        delay_param="${BASH_REMATCH[1]}"
    else
        resource_name="$resource_str"
    fi

    # Output resource_name and delay_param separated by semicolon
    echo "${resource_name};${delay_param}"
}

# Run all selected scenarios for a given security mode and certificate config
# Arguments: sec_mode, cert_config (can be empty), iteration
run_scenarios_for_config() {
    local sec_mode="$1"
    local cert_config="$2"
    local iteration="$3"

    # MQTT-SN uses different scenarios (pub, sub) than CoAP (A, B, C)
    if [ "$PROTOCOL" == "mqttsn" ]; then
        # MQTT-SN scenarios: pub and sub
        [[ "$SCENARIOS" == *"pub"* ]] && queue_case "$sec_mode" "pub" "" "$cert_config" "" "$iteration"
        [[ "$SCENARIOS" == *"sub"* ]] && queue_case "$sec_mode" "sub" "" "$cert_config" "" "$iteration"
        return
    fi

    # CoAP scenarios: A, B, C
    for resource_item in "${RESOURCE_ARRAY[@]}"; do
        # Parse resource to extract name and parameters
        local parsed=$(parse_resource "$resource_item")
        local resource=$(echo "$parsed" | cut -d';' -f1)
        local delay=$(echo "$parsed" | cut -d';' -f2)

        # Use ASYNC_DELAY if specified and no specific delay in resource
        if [ "$resource" == "async" ] && [ -z "$delay" ] && [ -n "$ASYNC_DELAY" ]; then
            delay="$ASYNC_DELAY"
        fi

        # Run scenarios based on resource type
        case "$resource" in
            time)
                # Scenario A: time + confirmable
                [[ "$SCENARIOS" == *"A"* ]] && queue_case "$sec_mode" "$resource" "con" "$cert_config" "$delay" "$iteration"
                # Scenario C: time + non-confirmable
                [[ "$SCENARIOS" == *"C"* ]] && queue_case "$sec_mode" "$resource" "non" "$cert_config" "$delay" "$iteration"
                ;;
            async|example_data)
                # Scenario B: async/observe
                [[ "$SCENARIOS" == *"B"* ]] && queue_case "$sec_mode" "$resource" "" "$cert_config" "$delay" "$iteration"
                ;;
            *)
                log "WARNING" "Unknown resource type: $resource, skipping"
                ;;
        esac
    done
}

queue_case() {
    printf '%s;%s;%s;%s;%s;%s\n' "$BENCH_GROUP" "$1" "$2" "$3" "$4" "$5"
}

run_benchmark() {
    local mode=$1 resource=$2 confirm=$3 cert=$4 delay=$5 iteration=$6
    local retry log_file status=1
    trap 'exit 130' INT TERM
    local -a args=(-n "$NUM_CLIENTS" -sec-mode "$mode")
    local backend=native
    if [[ $mode == pki ]]; then
        backend=$BACKEND
        if [[ $backend == mixed ]]; then
            backend=native
            [[ ,$EXPERIMENTAL_GROUPS, != *",$BENCH_GROUP,"* ]] || backend=oqs-experimental
        fi
        args+=(-backend "$backend" -cert-config "$cert")
    fi
    if [[ $PROTOCOL == mqttsn ]]; then
        args+=(-role "$resource")
    else
        args+=(-r "$resource${delay:+?$delay}")
        [[ -z $confirm ]] || args+=(-confirm "$confirm")
        [[ -z $OBSERVE_TIME || $resource == async ]] || args+=(-s "$OBSERVE_TIME")
        [[ $mode != pki ]] || args+=(-client-auth "$CLIENT_AUTH")
    fi
    [[ $RASP_SERVER != true ]] || args+=(-rasp)
    [[ -z $PARALLELIZATION ]] || args+=(-parallelization "$PARALLELIZATION")
    RUN_COUNT=$((RUN_COUNT+1))
    for ((retry=1; retry<=MAX_RETRIES; retry++)); do
        BENCH_OUTCOME="outcome_${RUN_COUNT}_$retry.json"
        log_file="$BENCH_DATA_DIR/run_${RUN_COUNT}_${retry}.log"
        log INFO "Running $BENCH_GROUP ${args[*]} (attempt $retry)"
        "$BENCHMARK_SCRIPT_DIR/${PROTOCOL}_benchmark.sh" "${args[@]}" >"$log_file" 2>&1
        status=$?
        if [[ $VERBOSE == true || $status != 0 ]]; then
            cat "$log_file"
        else
            grep -E '^Warning:|^Saved ' "$log_file"
        fi
        printf '%s;%s;%s;%s;%s;%s;%s;%s;%s;%s;%s\n' "$iteration" "$RUN_COUNT" "$retry" "$mode" "$BENCH_GROUP" "$cert" "$resource" "$confirm" "$status" "$backend" "$BENCH_OUTCOME" >> "$SESSION_DIR/attempts.csv"
        ((status)) || break
        if (( retry < MAX_RETRIES )); then
            if [[ $RASP_SERVER == true ]]; then sleep "$TIMING_RETRY_REMOTE"; else sleep "$TIMING_RETRY_LOCAL"; fi
        fi
    done
    if ((status)); then
        BENCHMARK_FAILURES=$((BENCHMARK_FAILURES+1))
        log ERROR "Run failed. See $log_file"
    fi
    sleep "$PAUSE_BETWEEN_RUNS"
    if [[ $resource == async || $status != 0 ]]; then sleep "$PAUSE_BETWEEN_RUNS"; fi
}

# Function to create a summary file with all iteration directories
create_iteration_summary() {
    local summary_file="${DATA_BASE}/sessions.txt"

    echo "Session: ${SESSION_ID}" >> "$summary_file"
    echo "Protocol: ${PROTOCOL}" >> "$summary_file"
    echo "Network Condition: ${NETWORK_CONDITION}" >> "$summary_file"
    echo "Timestamp: $(date)" >> "$summary_file"
    echo "Iterations: ${ITERATIONS}" >> "$summary_file"
    echo "Directory: raw/${PROTOCOL}/${SESSION_ID}/" >> "$summary_file"
    echo "Iteration folders:" >> "$summary_file"
    for ((i=1; i<=ITERATIONS; i++)); do
        echo "  - iter_${i}/" >> "$summary_file"
    done
    echo "-------------------------------------" >> "$summary_file"

    log "INFO" "Created session summary in ${summary_file}"

    # Also update session metadata with end time
    if [ -f "$METADATA_FILE" ]; then
        echo "End Time: $(date -Iseconds)" >> "$METADATA_FILE"
        echo "Total Iterations Completed: $ITERATIONS" >> "$METADATA_FILE"
    fi
}

# ==============================================
# Parse command-line arguments
# ==============================================

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -rasp|-energy|-report|-comprehensive|-y|-v|-h|--help) ;;
        *) [[ $# -ge 2 && -n $2 && $2 != -* ]] || fail "Missing value for $1" ;;
    esac
    case $1 in
        -mqttsn-client) BENCH_MQTTSN_CLIENT=$2; shift 2 ;;
        -mqttsn-retry-ms) BENCH_MQTTSN_RETRY_MS=$2; shift 2 ;;
        -qos) BENCH_QOS=$2; shift 2 ;;
        -seed) BENCH_SEED=$2; shift 2 ;;
        -messages) BENCH_MESSAGES=$2; shift 2 ;;
        -deadline) BENCH_DEADLINE=$2; shift 2 ;;
        -attempts) MAX_RETRIES=$2; shift 2 ;;
        -gateway-wakeup) BENCH_GATEWAY_WAKEUP=$2; shift 2 ;;
        -backend) BACKEND=$2; shift 2 ;;
        -report) REPORT=true; shift ;;
        -comprehensive) REPORT=true; REPORT_ARGS=(--comprehensive); shift ;;
        -n)
            NUM_CLIENTS="$2"
            shift 2
            ;;
        -s)
            OBSERVE_TIME="$2"
            shift 2
            ;;
        -parallelization)
            PARALLELIZATION="$2"
            shift 2
            ;;
        -client-auth)
            CLIENT_AUTH="$2"
            shift 2
            ;;
        -pause)
            PAUSE_BETWEEN_RUNS="$2"
            shift 2
            ;;
        -rasp)
            RASP_SERVER="true"
            shift
            ;;
        -protocol)
            PROTOCOL="$2"
            if [[ "$PROTOCOL" != "coap" && "$PROTOCOL" != "mqttsn" ]]; then
                log "ERROR" "Protocol must be 'coap' or 'mqttsn'"
                exit 1
            fi
            shift 2
            ;;
        -energy)
            MEASURE_ENERGY="true"
            shift
            ;;
        -cert-filter)
            CERT_CONFIGS_FILTER="$2"
            shift 2
            ;;
        -security)
            SECURITY_EXPLICIT=true
            SECURITY_MODES=$(echo "$2" | tr ',' ' ')
            shift 2
            ;;
        -resources)
            RESOURCES="$2"
            shift 2
            ;;
        -async-delay)
            ASYNC_DELAY="$2"
            shift 2
            ;;
        -iterations)
            ITERATIONS="$2"
            shift 2
            ;;
        -network)
            NETWORK_CONDITION="$2"
            shift 2
            ;;
        -scenarios)
            SCENARIOS="$2"
            SCENARIOS_USER_SET=1
            shift 2
            ;;
        -groups)
            # Accept the previous spelling for the NIST curves.
            [[ -n $2 ]] || fail "Empty group list"
            GROUPS_LIST=$(sed -E 's/(^|,)P(256|384|521)\b/\1P-\2/g' <<< "$2")
            shift 2
            ;;
        -signatures)
            SIG_EXPLICIT=true
            if [ "$2" = "all" ]; then
                SIGNATURES_LIST="$ALL_SIGNATURES"
            else
                SIGNATURES_LIST="$2"
            fi
            shift 2
            ;;
        -y)
            SKIP_CONFIRM="true"
            shift
            ;;
        -v)
            VERBOSE="true"
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            log "ERROR" "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# ==============================================
# Validate arguments and environment
# ==============================================

# Check required arguments
if [ -z "$NUM_CLIENTS" ]; then
    log "ERROR" "Number of clients (-n) is required"
    show_help
    exit 1
fi

# Validate NUM_CLIENTS is a positive integer
if ! [[ "$NUM_CLIENTS" =~ ^[0-9]+$ ]] || [ "$NUM_CLIENTS" -lt 1 ]; then
    log "ERROR" "Number of clients must be a positive integer"
    exit 1
fi

# Validate OBSERVE_TIME is a positive integer if provided
if [ -n "$OBSERVE_TIME" ] && { ! [[ "$OBSERVE_TIME" =~ ^[0-9]+$ ]] || [ "$OBSERVE_TIME" -lt 1 ]; }; then
    log "ERROR" "Observer time must be a positive integer"
    exit 1
fi

# Validate PARALLELIZATION
if [ -n "$PARALLELIZATION" ] && [ "$PARALLELIZATION" != "background" ] && [ "$PARALLELIZATION" != "parallel" ]; then
    log "ERROR" "Parallelization must be either 'background' or 'parallel'"
    exit 1
fi

# Validate CLIENT_AUTH
if [ "$CLIENT_AUTH" != "yes" ] && [ "$CLIENT_AUTH" != "no" ]; then
    log "ERROR" "Client authentication must be either 'yes' or 'no'"
    exit 1
fi

# Validate ITERATIONS
if ! [[ "$ITERATIONS" =~ ^[0-9]+$ ]] || [ "$ITERATIONS" -lt 1 ]; then
    log "ERROR" "Number of iterations must be a positive integer"
    exit 1
fi

# Apply protocol-aware scenario default
if [[ -n $BENCH_DEADLINE ]]; then
    [[ $BENCH_DEADLINE =~ ^([1-9][0-9]*(\.[0-9]+)?|0\.[0-9]*[1-9][0-9]*)$ ]] || fail "Invalid deadline"
fi
[[ $BENCH_SEED =~ ^[0-9]+$ && $MAX_RETRIES =~ ^[1-9][0-9]*$ ]] || fail "Invalid seed or attempt count"
[[ $BENCH_MESSAGES =~ ^[1-9][0-9]{0,5}$ && $BENCH_MESSAGES -le 100000 ]] || fail "Invalid message count"
[[ $BENCH_GATEWAY_WAKEUP == eventfd || $BENCH_GATEWAY_WAKEUP == poll ]] || fail "Invalid gateway wakeup"
if [[ $BENCH_MQTTSN_RETRY_MS != 0 ]]; then
    [[ $PROTOCOL == mqttsn && $BENCH_MQTTSN_RETRY_MS =~ ^[1-9][0-9]{0,4}$ && $BENCH_MQTTSN_RETRY_MS -le 60000 ]] ||
        fail "Use -mqttsn-retry-ms 1..60000 with MQTT-SN, or 0 to disable"
fi
[[ $BACKEND == native || $BACKEND == liboqs || $BACKEND == oqs-experimental || $BACKEND == mixed ]] || fail "Use native, liboqs, oqs-experimental or mixed"
if [[ $RASP_SERVER == true ]]; then
    LOCAL_MODE=false
    ENERGY_MONITOR_TYPE=fnirsi
    PAUSE_BETWEEN_RUNS=${PAUSE_BETWEEN_RUNS:-$TIMING_PAUSE_BETWEEN_RUNS_REMOTE}
else
    LOCAL_MODE=true
    PAUSE_BETWEEN_RUNS=${PAUSE_BETWEEN_RUNS:-$TIMING_PAUSE_BETWEEN_RUNS_LOCAL}
fi
export MEASURE_ENERGY ENERGY_MONITOR_TYPE LOCAL_MODE BENCH_GROUP
[[ $PAUSE_BETWEEN_RUNS =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "Invalid pause"
SCENARIOS=${SCENARIOS// /}
if [[ $PROTOCOL == mqttsn ]]; then
    [[ -n ${SCENARIOS_USER_SET:-} ]] || SCENARIOS=pub,sub
    [[ -n ${SECURITY_EXPLICIT:-} ]] || SECURITY_MODES="pki nosec"
    validate_list "${SECURITY_MODES// /,}" pki,nosec
    [[ -z $OBSERVE_TIME && $CLIENT_AUTH == no ]] || fail "Observe and client authentication are CoAP only"
    SCENARIOS=${SCENARIOS,,}
    validate_list "$SCENARIOS" pub,sub
else
    validate_list "${SECURITY_MODES// /,}" pki,psk,nosec
    SCENARIOS=${SCENARIOS^^}
    validate_list "$SCENARIOS" A,B,C
    [[ -z $ASYNC_DELAY || $ASYNC_DELAY =~ ^[1-9][0-9]*$ ]] || fail "Invalid async delay"
    [[ $RESOURCES =~ ^(time|example_data|async(\?[1-9][0-9]*)?)(,(time|example_data|async(\?[1-9][0-9]*)?))*$ ]] || fail "Invalid resources"
    validate_list "$(sed -E 's/\?[0-9]+//g' <<< "$RESOURCES")" time,async,example_data
    if [[ $SCENARIOS == *B* && $RESOURCES != *async* && $RESOURCES != *example_data* ]]; then
        [[ -z ${SCENARIOS_USER_SET:-} ]] || fail "B requires async or example_data"
        SCENARIOS=A,C
    elif [[ $RESOURCES != *time* && $SCENARIOS != B ]]; then
        [[ -z ${SCENARIOS_USER_SET:-} ]] || fail "A and C require time"
        SCENARIOS=B
    fi
    if [[ -n $OBSERVE_TIME && $RESOURCES != *time* && $RESOURCES != *example_data* ]]; then
        fail "Observe requires time or example_data"
    fi
    if [[ -n $OBSERVE_TIME && -z $PARALLELIZATION ]]; then PARALLELIZATION=background; fi
fi
if [[ $BENCH_QOS != 0 && ( $BENCH_QOS != 1 || $PROTOCOL != mqttsn || $SCENARIOS != *pub* ) ]]; then
    fail "QoS 1 requires MQTT-SN publish"
fi
if (( BENCH_MESSAGES > 1 )) && [[ -n $OBSERVE_TIME || $SCENARIOS == *sub* ]]; then
    fail "Session reuse requires GET without Observe or publish only"
fi
if [[ $SECURITY_MODES == *pki* ]]; then
    allowed=$ALL_GROUPS
    if [[ $BACKEND == liboqs ]]; then
        allowed=$OQS_GROUPS
    elif [[ $BACKEND == mixed ]]; then
        allowed="$ALL_GROUPS,$EXPERIMENTAL_GROUPS"
        GROUPS_LIST=${GROUPS_LIST:-ML_KEM_768,HQC_3}
    elif [[ $BACKEND == oqs-experimental ]]; then
        allowed=$EXPERIMENTAL_GROUPS
        GROUPS_LIST=${GROUPS_LIST:-HQC_1}
    fi
    GROUPS_LIST=${GROUPS_LIST:-ML_KEM_768}
    [[ $GROUPS_LIST != all ]] || GROUPS_LIST=$allowed
    validate_list "$GROUPS_LIST" "$allowed"
    if [[ -n $CERT_CONFIGS_FILTER && -z ${SIG_EXPLICIT:-} ]]; then SIGNATURES_LIST=$ALL_SIGNATURES; fi
    validate_list "$SIGNATURES_LIST" "$ALL_SIGNATURES"
    cert_configs=""
    for cert in ${SIGNATURES_LIST//,/ }; do
        if [[ -n $CERT_CONFIGS_FILTER ]]; then
            match=false
            for filter in ${CERT_CONFIGS_FILTER//,/ }; do
                [[ $cert != *"$filter"* ]] || match=true
            done
            [[ $match == true ]] || continue
        fi
        validate_cert_files "$cert" || exit 1
        cert_configs+=" $cert"
    done
    [[ -n $cert_configs ]] || fail "No matching certificates"
    SIGNATURES_LIST=${cert_configs:1}
    SIGNATURES_LIST=${SIGNATURES_LIST// /,}
elif [[ $BACKEND != native ]]; then
    fail "$BACKEND requires a PKI run"
fi
check_dependencies
log INFO "PKI KEM backend: $BACKEND"

log "HEADER" "Benchmark Configuration"
log "INFO" "Number of clients: $NUM_CLIENTS"
log "INFO" "Security modes: $SECURITY_MODES"
log "INFO" "Resources to test: $RESOURCES"
log "INFO" "Server mode: $([ "$RASP_SERVER" == "true" ] && echo "Raspberry Pi (remote)" || echo "Local")"
log "INFO" "Local mode config: $LOCAL_MODE"
log "INFO" "Parallelization mode: $PARALLELIZATION"
log "INFO" "KEM groups to test: $GROUPS_LIST"
log "INFO" "Signature filter: $SIGNATURES_LIST"
if [ "$PROTOCOL" == "mqttsn" ]; then
    log "INFO" "Scenarios to run: $SCENARIOS (pub=publish session, sub=subscribe session)"
else
    log "INFO" "Scenarios to run: $SCENARIOS (A=time+con, B=async, C=time+non)"
fi
[ -n "$ASYNC_DELAY" ] && log "INFO" "Async delay parameter: $ASYNC_DELAY seconds"

if [ -n "$CERT_CONFIGS_FILTER" ]; then
    log "INFO" "Certificate filter (legacy): $CERT_CONFIGS_FILTER"
fi

if [ -n "$OBSERVE_TIME" ]; then
    log "INFO" "Observer mode enabled: $OBSERVE_TIME seconds"
    log "INFO" "Parallelization mode: $PARALLELIZATION"
else
    log "INFO" "Observer mode: disabled"
fi

log "INFO" "Client authentication: $CLIENT_AUTH"
log "INFO" "Pause between runs: $PAUSE_BETWEEN_RUNS seconds"
log "INFO" "Energy measurements: $MEASURE_ENERGY"
if [ "$MEASURE_ENERGY" == "true" ]; then
    log "INFO" "Energy monitor type: $ENERGY_MONITOR_TYPE"
fi

if [ $ITERATIONS -gt 1 ]; then
    log "INFO" "Iteration mode: enabled (${ITERATIONS} iterations per test)"
fi

if [ "$SKIP_CONFIRM" != "true" ]; then
    echo
    read -p "Start benchmarks with these settings? (y/n): " confirm
    if [[ "$confirm" != [yY] && "$confirm" != [yY][eE][sS] ]]; then
        log "INFO" "Benchmark canceled by user"
        exit 0
    fi
fi

# ==============================================
# Execute benchmarks
# ==============================================

log "HEADER" "Starting Benchmark Suite"

# Track start time for overall benchmarks
BENCHMARK_START_TIME=$(date +%s)

# Convert comma-separated resources to array
IFS=',' read -ra RESOURCE_ARRAY <<< "$RESOURCES"

# Convert comma-separated groups (KEM algorithms) to array
IFS=',' read -ra GROUPS_ARRAY <<< "$GROUPS_LIST"

# Record how the network label was obtained.
NETWORK_CONDITION_SOURCE="provided"
if [ -z "$NETWORK_CONDITION" ]; then
    NETWORK_CONDITION_SOURCE="auto-detected"
    NET_CONFIG_SCRIPT="${REPO_ROOT}/network_emulation/net_config.sh"
    if [ -x "$NET_CONFIG_SCRIPT" ]; then
        flag=--local
        [[ $RASP_SERVER != true ]] || flag=--remote
        NETWORK_CONDITION=$(timeout 8 "$NET_CONFIG_SCRIPT" "$flag" get-current 2>/dev/null)
        if [ -z "$NETWORK_CONDITION" ] || [ "$NETWORK_CONDITION" == "unknown" ]; then
            log "WARNING" "Could not detect network condition, using 'unknown'"
            NETWORK_CONDITION="unknown"
            NETWORK_CONDITION_SOURCE="default"
        fi
    else
        log "WARNING" "Network config script not found, using 'unknown'"
        NETWORK_CONDITION="unknown"
        NETWORK_CONDITION_SOURCE="default"
    fi
fi

# Generate session ID: local_PROTOCOL_MMDD_NETCOND_RANDOM
[[ $NETWORK_CONDITION =~ ^[a-zA-Z0-9_-]+$ ]] || fail "Invalid network label"
SESSION_PREFIX="$([ "$RASP_SERVER" == "true" ] && echo "rasp" || echo "local")"
mkdir -p "$RAW_DATA_DIR/$PROTOCOL" || exit 1
SESSION_DIR=$(mktemp -d "$RAW_DATA_DIR/$PROTOCOL/${SESSION_PREFIX}_${PROTOCOL}_$(date +%m%d)_${NETWORK_CONDITION}_XXXXXX") || exit 1
SESSION_ID=${SESSION_DIR##*/}
echo "iteration;run;attempt;mode;group;cert;resource;confirm;exit_status;backend;outcome" > "$SESSION_DIR/attempts.csv"

log "INFO" "Session ID: $SESSION_ID"
log "INFO" "Network condition: $NETWORK_CONDITION ($NETWORK_CONDITION_SOURCE)"
log "INFO" "Session directory: $SESSION_DIR"

# Create session directory structure
mkdir -p "$SESSION_DIR"

# Create metadata file for this session
METADATA_FILE="${SESSION_DIR}/session_metadata.txt"
{
    echo "Seed: $BENCH_SEED"
    if [[ $PROTOCOL == mqttsn ]]; then
        echo "MQTT-SN client: $BENCH_MQTTSN_CLIENT"
        echo "MQTT-SN version: 1.2"
        echo "MQTT-SN retry interval (ms): $BENCH_MQTTSN_RETRY_MS"
    fi
    echo "Publish QoS: $BENCH_QOS"
    echo "Messages per session: $BENCH_MESSAGES"
    echo "Client deadline: ${BENCH_DEADLINE:-protocol default}"
    echo "Maximum attempts: $MAX_RETRIES"
    echo "Gateway wakeup: $BENCH_GATEWAY_WAKEUP"
    echo "Session ID: $SESSION_ID"
    echo "Protocol: $PROTOCOL"
    echo "Network Condition: $NETWORK_CONDITION"
    echo "Network label source: $NETWORK_CONDITION_SOURCE"
    echo "Start Time: $(date -Iseconds)"
    echo "Number of Clients: $NUM_CLIENTS"
    echo "Security Modes: $SECURITY_MODES"
    echo "Scenarios: $SCENARIOS"
    echo "Iterations: $ITERATIONS"
    echo "Groups: $GROUPS_LIST"
    echo "Signatures: $SIGNATURES_LIST"
    echo "Parallelization: ${PARALLELIZATION:-sequential}"
    if [[ -z $PARALLELIZATION ]]; then echo "Sequential client gap (s): $TIMING_CLIENT_POLL"; fi
    echo "PKI KEM backend: $BACKEND"
    if [[ $MEASURE_ENERGY == true ]]; then echo "Energy source: $ENERGY_MONITOR_TYPE"; fi
    echo "Observer seconds: $OBSERVE_TIME"
    echo "Resources: $RESOURCES"
    echo "Async delay: $ASYNC_DELAY"
    echo "Client authentication: $CLIENT_AUTH"
    for dir in . wolfssl liboqs libcoap wolfMQTT paho-mqttsn-gateway paho-mqttsn-pqc-clients pq-mqtt-sn-clients; do
        [[ ! -e $REPO_ROOT/$dir/.git ]] || echo "$dir revision: $(git -C "$REPO_ROOT/$dir" rev-parse HEAD)"
    done
    echo "Energy Measurement: $MEASURE_ENERGY"
    echo "RASP Server: $RASP_SERVER"
} > "$METADATA_FILE"
log "INFO" "Session metadata saved to: $METADATA_FILE"

check_network() {
    local file=$1 flag=--local actual=unknown
    [[ $RASP_SERVER != true ]] || flag=--remote
    if timeout 8 "$REPO_ROOT/network_emulation/net_config.sh" "$flag" snapshot >"$file"; then
        actual=$("$PYTHON" "$REPO_ROOT/network_emulation/profiles.py" <"$file")
    fi
    case "$NETWORK_CONDITION" in
        fiducial|smart-home|smart-factory|public-transport)
            [[ $NETWORK_CONDITION == "$actual" ]] || fail "Expected $NETWORK_CONDITION, detected $actual. See $file" ;;
    esac
}

# One complete block per iteration. Save the actual order before starting.
for ((iteration=1; iteration<=ITERATIONS; iteration++)); do
    BENCH_DATA_DIR="$SESSION_DIR/iter_$iteration"
    mkdir "$BENCH_DATA_DIR" || exit 1
    BENCH_TRACE_SEED="$BENCH_SEED/$iteration"
    check_network "$BENCH_DATA_DIR/network-before.txt"
    {
        for sec_mode in $SECURITY_MODES; do
            if [[ $sec_mode == pki ]]; then
                for BENCH_GROUP in "${GROUPS_ARRAY[@]}"; do
                    for cert in $cert_configs; do
                        run_scenarios_for_config pki "$cert" "$iteration"
                    done
                done
            else
                BENCH_GROUP=""
                run_scenarios_for_config "$sec_mode" "" "$iteration"
            fi
        done
    } | "$PYTHON" "$BENCHMARK_SCRIPT_DIR/block.py" "$BENCH_SEED" "$iteration" >"$BENCH_DATA_DIR/order.csv" || exit 1
    while IFS=';' read -r BENCH_GROUP mode resource confirm cert delay; do
        run_benchmark "$mode" "$resource" "$confirm" "$cert" "$delay" "$iteration" </dev/null
    done < "$BENCH_DATA_DIR/order.csv"
    check_network "$BENCH_DATA_DIR/network-after.txt"
done
create_iteration_summary
echo "Failed runs: $BENCHMARK_FAILURES" >> "$METADATA_FILE"
(( RUN_COUNT )) || fail "No matching scenarios and resources"
BENCHMARK_END_TIME=$(date +%s)
BENCHMARK_DURATION=$((BENCHMARK_END_TIME - BENCHMARK_START_TIME))
HOURS=$((BENCHMARK_DURATION / 3600))
MINUTES=$(( (BENCHMARK_DURATION % 3600) / 60 ))
SECONDS=$((BENCHMARK_DURATION % 60))

log "HEADER" "Benchmark Suite Completed"
log "SUCCESS" "Total duration: ${HOURS}h ${MINUTES}m ${SECONDS}s"

log INFO "Results in $SESSION_DIR"
if [[ $REPORT == true ]]; then
    "$PYTHON" "$REPO_ROOT/libcoap-plots/report.py" "$SESSION_DIR" "${REPORT_ARGS[@]}" || exit 1
else
    log INFO "Analyze with $PYTHON $REPO_ROOT/libcoap-plots/report.py $SESSION_DIR"
fi
(( BENCHMARK_FAILURES == 0 )) || fail "$BENCHMARK_FAILURES runs failed. See $SESSION_DIR/attempts.csv"
log SUCCESS "All $RUN_COUNT configurations completed"
