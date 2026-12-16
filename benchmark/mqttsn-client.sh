# The runner uses the same executable layout for both MQTT-SN 1.2 stacks.
case "${BENCH_MQTTSN_CLIENT:-paho}" in
    paho) mqttsn_client_dir=paho-mqttsn-pqc-clients ;;
    wolfmqtt) mqttsn_client_dir=pq-mqtt-sn-clients ;;
    *) echo "Select paho or wolfmqtt for the MQTT-SN client" >&2; exit 1 ;;
esac
