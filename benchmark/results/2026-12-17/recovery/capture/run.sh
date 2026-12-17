set -eu
cd "$(dirname "$0")"
mkdir -p ../raw
for i in {0..7};do
 bash start.sh "lane$i" "$i" 8 public-transport >"../raw/lane$i.log" 2>&1 &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit "$rc"
