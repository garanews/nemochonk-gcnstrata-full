#!/bin/bash
# restart-A-when-idle: cho A idle (in_flight=0 va khong co REQ moi trong 4 phut) roi restart
K=$(cat /home/toriai/gcn-nemo/.api | tr -d "\n")
for i in $(seq 1 120); do
  IF=$(curl -s -m 4 -H "Authorization: Bearer $K" http://127.0.0.1:8010/v1/status 2>/dev/null | grep -oE "in_flight.: [0-9]+" | grep -oE "[0-9]+")
  AGE=$(docker logs --since 4m strata-nemo-a 2>&1 | grep -c "^\[REQ\]")
  if [ "$IF" = "0" ] && [ "$AGE" = "0" ]; then
    echo "A-IDLE after $((i*15))s -> restart"
    docker restart strata-nemo-a >/dev/null
    for j in $(seq 1 60); do sleep 5; curl -s -m 3 http://127.0.0.1:8010/health 2>/dev/null | grep -q "loaded\": true" && echo "A-LOADED $((j*5))s" && break; done
    bash /home/toriai/gcn-nemo/nemo-warm.sh 8010 | tail -1
    C=$(curl -s -m 120 -o /dev/null -w "%{http_code}" -X POST -H "Content-Type: application/json" -H "Authorization: Bearer $K" -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"ok"}],"max_tokens":8,"reasoning_effort":"medium"}' http://127.0.0.1:8010/v1/chat/completions)
    M=$(curl -s -m 4 -H "Authorization: Bearer $K" http://127.0.0.1:8010/v1/models | grep -c "\"name\"")
    echo "A-VERIFIED medium=$C name_fields=$M"
    exit 0
  fi
  sleep 10
done
echo "A-STILL-BUSY after 30 loops - no restart"
