#!/bin/bash
# v2 (22/12): B must not load while A is still paying its first-request capture
# (observed 390 s when both boot-tasks raced RAM/IO; user requests piled in queue).
KEY="$(cat /secrets/.api)"
for i in $(seq 1 240); do
  curl -s -m 5 -H "Authorization: Bearer $KEY" http://nemo-a:8080/health 2>/dev/null | grep -q "\"loaded\": true" && break
  sleep 5
done
for i in $(seq 1 140); do
  M=$(curl -s -m 5 -H "Authorization: Bearer $KEY" http://nemo-a:8080/metrics 2>/dev/null)
  echo "$M" | grep -q "\"requests\": \[{\"prompt_total\"" && echo "$M" | grep -q "\"state\": \"idle\"" && echo "A WARM-AND-IDLE after $((i*5))s" && break
  sleep 5
done
cd /work && exec python3 -m serve.nemo --config /configs/nemo.json
