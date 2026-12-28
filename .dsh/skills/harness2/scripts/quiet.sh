#!/bin/bash
# quiet.sh [MAX_SECONDS]: returns 0 once the GPU has been idle for 5 samples in a row, 1 after MAX_SECONDS (default 1500).
# Another program's GPU work makes every timing here worthless, and this repo's GPU lock does not cover it.
end=$(( $(date +%s) + ${1:-1500} )); ok=0
while [ "$(date +%s)" -lt "$end" ]; do
  u=$(ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2)
  if [ "${u:-100}" -lt 30 ]; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -ge 5 ] && exit 0
  sleep 1
done
echo "GPU still busy" >&2
exit 1
