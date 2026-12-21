#!/bin/bash
# nemo-warm.sh — hâm máy engine sau restart. LUẬT MỚI: capture request ĐẦU TIÊN mất tới ~190s
# (500K; 650K có thể >300s) — KHÔNG bắn chồng curl khi /v1/status còn in_flight>0,
# nếu không queue pile-up sẽ khiÕn adapter kill engine gi?a capture (boot-loop ảo).
P=${1:-8010}
KEY=$(cat /home/toriai/gcn-nemo/.api)
for a in 1 2 3; do
  for i in $(seq 1 40); do
    curl -s -m 3 http://localhost:$P/health | grep -q '"loaded": true' && break
    sleep 6
  done
  IF=$(curl -s -m 4 -H "Authorization: Bearer $KEY" http://localhost:$P/v1/status 2>/dev/null | grep -oE '"in_flight": [0-9]+' | grep -oE '[0-9]+$')
  if [ "${IF:-0}" != "0" ]; then echo "attempt=$a queue busy (in_flight=$IF), choi 60s..."; sleep 60; continue; fi
  code=$(curl -s -m 620 -o /tmp/warmresp -w '%{http_code}' -H "Authorization: Bearer $KEY" \
    -H 'Content-Type: application/json' \
    -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"warm"}],"max_tokens":8,"reasoning_effort":"low"}' \
    http://localhost:$P/v1/chat/completions)
  if [ "$code" = "200" ]; then echo "WARM-OK attempt=$a"; exit 0; fi
  echo "attempt=$a code=$code, choi 20s..."; sleep 20
done
echo "WARM-FAILED"; exit 1
