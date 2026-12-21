# D7 — decode speedup through speculative-execution architecture (selective Top-2, cheaper restart)

Status: opened 2026-12-19 15:00 UTC. Baseline: production D6c (`839cd26a`, ELF `f680ffc3`). Branch `research/nemo-d7`.

## Assignment (verbatim)

Следующий раунд R&D — D7. Цель: существенно ускорить decode через изменение архитектуры спекулятивного исполнения. Основные направления — selective Top-2 и удешевление restart. Рассматривай их совместно, архитектуру движка менять можно и рекомендуется.

Baseline — продовый D6c. Используй накопленные измерения D6, AC/census, архивы экспериментов и записанную сессию OpenCode из 32 запросов.

Что уже знаем:
- Reasoning на 90–138K, T=1: acceptance 62,4%, fresh MTP 69%, target argmax 86,2%, Top-2 coverage 74,4%, Top-4 84,2%.
- Второй кандидат при margin < 1 примерно на 25% позиций потенциально даёт +5,8 п.п. acceptance.
- Исторически на длинном контексте hit ~4,4 мс, restart ~10,3 мс. При этих предпосылках бюджет дополнительной работы Top-2 до безубыточности ~0,34 мс/токен в среднем, или ~1,36 мс на активированную позицию. Перемерь на D6c.
- В текущем конвейере остаются незанятые вычислительные и временные ресурсы GPU из-за зависимостей между стадиями. Исследуй возможность использовать их для полезной спекулятивной работы.
- D6c на идентичном OpenCode replay: 328,9 с, 36990 generated, 166,4 t/s, acceptance 67,28%.

Selective Top-2. Выясни, где и когда вторая ветка экономически оправдана. Исследуй совместное вычисление кандидатов, частичное продвижение альтернативной ветки, переиспользование загрузок весов и промежуточных вычислений, размещение альтернативной работы в свободных слотах конвейера. Не ограничивайся фиксированным margin, глубиной и числом кандидатов. Учитывай совместную работу с Copy12. Оптимизируй ожидаемую стоимость получения подтверждённого токена.

Restart. Разбери на уровне GPU timeline, зависимостей и состояния, какая работа при промахе действительно неизбежна, какая выбрасывается и какую можно сохранить, выполнить заранее или перекрыть. Исследуй другую организацию committed/speculative state, частичный restart, раннее продвижение правильной ветки, изменение границ стадий и глубины конвейера. Если фундаментальное ограничение заложено в текущей архитектуре — перепроектируй её.

Особенно интересна композиция этих направлений: насколько далеко нужно продвинуть альтернативного кандидата, чтобы при попадании в него существенно удешевить промах, не оплачивая полную вторую ветку. Это гипотеза, не предписание реализации.

При планировании уже проводи эксперименты: временные прототипы, микробенчмарки, counterfactual replay на реальных трассах, измерение критического пути без искажений профайлера. Установи экспериментально достижимые пределы и стоимость механизмов. Не отбрасывай архитектурную гипотезу по результатам одной неудачной реализации.

Привлеки @general для независимого исследования архитектурных альтернатив, Gravedigger-аудита отклонённых гипотез и ревью. Если мешает VRAM, пересмотри ранее исследованные способы её освобождения под конкретную выигрышную архитектуру.

Ориентиры: устойчивые 180–190+ t/s на длинном OpenCode reasoning, 205–220+ на High, дальнейшее сокращение 328,9 с на идентичном replay. Не останавливайся при достижении ориентиров, если остаются перспективные проверяемые гипотезы.

Главный критерий — измеренный E2E выигрыш на одинаковой полезной работе. Проверяй отдельно hit, miss, alternative hit, стоимость неудачной спекуляции, acceptance, ms/token, TTCR и VRAM. Добавь независимые траектории, чтобы не оптимизироваться под одну запись. Не считай ускорение на reasoning-петлях репрезентативным результатом.

Сохрани точную семантику target sampling и seeded replay, детерминизм состояния, 350K, качество, warm reuse, prefill и API. Не меняй параметры генерации ради ускорения. Полный набор квалификационных проверок перед выкладкой.

Работай автономно длинными исследовательскими циклами. План — GPS, а не рельсы. Меняй приоритеты по результатам измерений, после каждого существенного выигрыша перепрофилируй новый baseline. Создай goal D7, сохрани туда исходную постановку, веди ledger удачных и неудачных экспериментов с доказательствами.

Коммиты, push в main/master, остановка продакшена для лабораторных окон и выкладка квалифицированных победителей разрешены. Чужие изменения не трогай.

Я ушёл спать. Вопросов не задавай, принимай инженерные решения самостоятельно. Не заканчивай на RECON, плане или первом успешном ускорении. Продолжай исследование и реализацию, пока остаются содержательные гипотезы. В финале оставь лучший проверенный healthy прод, воспроизводимые измерения, артефакты и оценку оставшихся фундаментальных ограничений.

## Additional hypothesis map (verbatim summary, added 2026-12-19 ~16:30 UTC)

Дополнительная карта гипотез для D7. Продолжай текущий R&D, интегрируй эти направления в исследование. Архитектуру исполнения, размещение весов, scheduler и арифметику draft менять рекомендуется.

Ключевая идея: пересмотреть распределение вычислений и памяти всей системы целиком. GPU0 насыщен, остальные GPU имеют свободные окна, host RAM практически не используется вычислительным движком. Попробуй конвертировать эти ресурсы в ускорение decode.

1. Архитектура MTP и speculative execution — несколько резидентных копий MTP, phase-specific placement, параллельное продвижение независимых веток и их потомков; на restart hidden[pos−1] и подтверждённый id доступны до окончания S0 — подготовить B′/C′ на другой карте и использовать освободившийся ресурс GPU0 для полезной спекуляции; две полные копии GPU0/3, гетерогенные replicas, распределение компонентов, вплоть до четырёх копий при доказанной пользе (D5 V2: перенос MTP на GPU3 и GD_EARLY без самостоятельного выигрыша; новая предпосылка — репликация вместе с изменением scheduler, ownership, draft head, S0 и архитектуры веток).
2. Освобождение VRAM и смешанная точность MTP — MTP: routed MXFP4 UP/DOWN по 816 MiB, dense Q8_0 78.5 MiB, FP32 6.1 MiB, router BF16-exact; 1716.6 MiB весов + 427 MiB FP16 KV+index при 350K ≈ 2163 MiB; свободно на D6c при 350K ≈ 439/452/444/3450 MiB. SplitHead и DraftHead дублируют full-vocabulary quarters (204 MiB/карту, 816 MiB всего); exact host embedding ≈814 MiB GPU0. MTP proposal-only: компактная/дешёвая draft arithmetic, mixed precision по экспертам, UP/DOWN, по чувствительности и частоте маршрутов; lossy draft допустим при точной seeded target-траектории. Ориентиры routed experts: MXFP4 1632, Q3_K 1320, Q2_K 1008, IQ2_XXS 792, mixed 128 MXFP4 + 384 Q2_K = 1164 MiB. Композиция оригинального MTP и компактных реплик; комплементарность ошибок.
3. FP8 KV с новой целью — официальный params.json (revision 8b1fcd46…): dsa.fp8_indexer=true, dsa.fp8_kv_cache=true, mtp.dsa.fp8_indexer=true, mtp.dsa.fp8_kv_cache=false; у нас FP16 KV и index; D5 V/fp E4M3 ≈1476 MiB, KL .002805, top1 42/42; D2 joint INT8 1656 MiB без стабильного TTCR. Использовать память под более эффективную архитектуру; изменение target arithmetic квалифицировать отдельно; сначала capacity-relaxed прототипы (уменьшенный ctx допустим), прод сохраняет 350K.
4. Host RAM и CPU — Xeon E5-2698B v3 16C/32T AVX2, 121 GiB (≈115 GiB свободно), MI50 на PCIe 3.0 x8; асинхронный CPU predictor, разгружающий GPU0. Предварительно на 55175 reasoning-позициях после 80K (run1/0031, run2/0013, run3/0030, causal, без двух последних позиций): direct-mapped Copy12 1536 совпадений / 1368 правильных; exact index +91 / +84; backoff 10/8/6 с двумя одинаковыми последними продолжениями +872 / +727 (83.4%). Multi-length suffix index, несколько продолжений и частоты, confidence, multi-token proposals, асинхронная подготовка альтернатив; изоляция сессий, causal lookup, корректный rewind. Композиция: уверенный CPU draft → только committed MTP append вместо step+chain+pick, освобождая GPU0; конвертировать это время в более глубокую альтернативную ветку или сокращение refill.

Поручить @general независимое исследование и Gravedigger-аудит; координировать GPU-окна; главная цель — минимальный wall/TTCR, не метрики ресурсов; оценивать механизмы и композицию; отрицательный standalone не закрывает композицию; сохранить execution contract D7.

## Batched verification direction (owner, verbatim, added 2026-12-19 ~20:15 UTC)

Не закрывай batched verification по результатам текущего BV. Выдели это в самостоятельное направление R&D. Архитектуру исполнения, размещение вычислений и speculative scheduler менять можно.

Первый BV на 90K показал forward n=1/2/3/4 за 9,67/19,97/29,37/32,66 мс. Но проверь, что именно измерили:

- src/nemo/main.hip:515 — при n>1 теряем fork и fused decode.
- src/nemo/moe.hpp:761 — grouped MX включается при n>=64.
- src/nemo/q8i.hpp:313 — основной batch-путь начинается с n>=16.
- В BV выходная голова вызывается последовательно для каждой строки.

Между оптимизированным decode n=1 и крупным prefill существует недостаточно исследованная область маленьких батчей.

По сырой трассе BV/0010.log на реальном reasoning среди соседних токенов на 28 MoE-слоях потенциальное сокращение чтений весов routed experts составляет 17,2% / 26,1% / 31,6% / 44,7% для окон 2/3/4/8. Проверь самостоятельно. Для dense-проекций потенциал переиспользования ещё выше.

Цель — выяснить достижимую стоимость специализированного verify для n=2–8 на gfx906. Раскопай small-batch kernels с однократной загрузкой весов на несколько строк, переиспользованием декодированных MXFP4 и Q8, группировкой совпадающих экспертов, сохранением конкурентности веток GDP/MoE, батчевой головой. Исследуй стоимость регистров, occupancy, LDS, повторных загрузок, launch overhead и межстадийных зависимостей. Свободно меняй архитектуру, если текущая мешает.

Изучи реализацию Mistral 5 Nano в качестве источника гипотез:
- https://github.com/jesdga95/basalt — decode windows, weight reuse, grouped experts.
- https://codeberg.org/StillDeadcode/radiance — narrow-N GEMM, adaptive draft depth, hybrid prompt lookup, traversal verification.

Особенно интересен гибрид pipe3 и batched verification. Возможно, выгоднее батчить отдельные стадии, альтернативные ветки или восстановление после промаха, сохраняя дешёвый steady cycle. Отдельно оцени длинные предсказуемые продолжения кода и копирование последовательностей из контекста с использованием свободной RAM.

На 90K предварительная оценка для окна 4 — около 2,22 полезного токена за проверку. Для 180/200 t/s бюджет полного окна ≈12,36/11,12 мс. Пересчитай экономику по реальным траекториям, включая drafting, rejection, commit и восстановление состояния. Не ограничивай исследование фиксированными окнами.

Прежде чем закрывать направление, получи измерения специализированных прототипов и обоснованную нижнюю границу стоимости по компонентам. Провал существующего общего batch-пути не является доказательством бесперспективности архитектуры.

Используй @general для независимого исследования ядер и архитектуры, Gravedigger для пересмотра прежних отрицательных результатов в изменившихся условиях.

Сохраняй действующий контракт корректности D7. Победителей проверяй на реальных OpenCode replay, отдельно reasoning, code/tool calls, коротком и длинном контексте. Главная метрика — итоговый decode и время выполнения задачи при сохранении качества.

Продолжай автономно. D7c можно квалифицировать и выкатить независимо от продолжительности этого исследования. Не останавливай R&D после выкладки промежуточного результата.

(и правки в main ветку лить не забывай, чтобы не потерять прогресс)

## Recovery pointers','\n## Additional hypothesis map (verbatim, added 2026-12-19 ~16:30 UTC)\n\n'+amap.strip()+'\n\n## Recovery pointers',1)
open(p,'w').write(s)

## Recovery pointers

- Lab: `amude:~/strata-rd/d5-20261218/` (build.sh, abdec.sh, dec.py with `cap:` prompts and `APIMODE=1`, gpujob, stop.sh/restore.sh, rel*/switch), D6 data `~/strata-rd/d6-20261219/` (captures `cap/run1..3`, AC census `AC/census/probe.jsonl(.eng)` with per-position records, analyzer `AC/analyze.py`, replay harness `AB/replay/` with the 32-request capture `AB/cap_d5h`). D7 lab dir `~/strata-rd/d7-20261219/`.
- Replay A/B method: seed from SHA-256 of the stripped request body (lab-only `NEMO_LAB_SEED` patch in `eng/ab_*` adapter copies); all replies must match the capture.

## Log

### B0 — D6c baseline (2026-12-19 15:00–15:19 UTC, prod stopped, `~/strata-rd/d7-20261219/base/`)

Real OpenCode prompts from three independent sessions, API sampling (T=1), 1024 tokens each, `NEMO_CHAIN_TIMES=1`:

| prompt | ctx | t/s | acceptance | steady total (A / B / C) ms | restart ms (S0 / S1 / S2 / S3 / head cumulative) |
|---|---:|---:|---:|---|---|
| run1/0010 | 90287 | 161.9 | .648 | 4.04 (4.02 / 3.72 / 3.46) | 9.67 (2.28 / 4.61 / 6.91 / 9.25 / 9.66) |
| run1/0013 | 137886 | 160.1 | .659 | 4.13 (4.11 / 3.77 / 3.88) | 9.86 |
| run2/0008 | 117607 | 159.1 | .634 | 4.05 (4.04 / 3.72 / 3.75) | 9.73 |
| run3/0030 | 125061 | 155.9 | .617 | 4.09 (4.07 / 3.76 / 3.76) | 9.75 |
| run3/0093 | 89218 | 158.7 | .628 | 4.06 (4.04 / 3.72 / 3.63) | 9.66 |

Cost model `acc·4.07 + (1−acc)·9.75` ≈ 6.1 ms/token at .64 (matches ~164 t/s). Per steady cycle GPU 0 is busy ≈4.0 of 4.07 ms (MTP 1.1–1.4 + S0 2.3–2.5 + head share), GPUs 1–3 idle ≈1.3 ms; during a restart each GPU is busy ≈2.3 of ≈9.7 ms. An alternative hit priced like a hit saves ≈5.7 ms; +5.8 points at 25% activation ⇒ ≈0.33 ms/token gain, ≈1.3 ms budget per activation.

### R1 — restart anatomy (agent RS, `~/strata-rd/d7-20261219/RS/`)

- Host-timestamped restart at 90K (instrumented 160.45 vs 161.86 t/s, same digest): corrected token S0 0→2.37, S1 →4.70, S2 →7.02, S3 →9.38, head →9.79 ms; B′ MTP+pick 2.40→3.60, B′ S0/S1/S2-prefix →5.88/8.16/9.31; C′ chain 5.92→7.19, C′ S0 →9.55; joined 9.80 ms. Occupied spans per GPU 9.47 / 4.61 / 3.46 / 3.67 ms (GPU 0 saturated by MTP + S0; GPUs 1–3 idle 5–6 ms). Failed steady speculation 4.08 ms discards ≈6.0 GPU-ms of B/C work, failed restart speculation ≈8.1 GPU-ms — mostly overlapped, not recoverable wall time. Nothing after the divergence is reusable (embeddings, GDP state, queries, KV are token dependent); ring flush is metadata only.
- **Oracle recovery by alternative progress** (corrected token pre-run through a prefix, then recovery timed; 138K, 350 restarts, identical digests): none 10.01 ms, S0 7.59, S0+S1 7.59, S0+S1+half S2 7.67. Past S0 the descendants' refill is critical (C′ in 87/87 at depth 2, B′ in 87/87 at depth 3). ⇒ an alternative advanced through S0 saves ≈2.4 ms, not the 5.7 ms hit/miss difference; break-even ≈0.54 ms per activation at margin<1 (202 alternative hits in 894 activations, census) or 0.136 ms/token; even a free S0 alternative gives ≈164 t/s. Larger gains need the alternative's descendant pre-advanced too (a second branch), while GPU 0 is already saturated.
- State mechanics for an S0 sibling: own GDP bank from the committed parent (≈0.94 MiB/block, ≈7.5 MiB for stage 0), own residual/edge, shadow DSA KV/index rows (1.3 KB/layer); the three-bank ring needs a fourth bank or to recycle C.
- Rejected prototypes (API, 1024 tokens, identical digests): restart-aware Copy8 90K 161.86 → 161.42, 138K 160.22 → 160.34; elastic stage-2 frontier 90K 161.86 → 161.33 (restart 9.67 → 9.71).
- **Pipe tail at long context (negative):** stage-2 split 4/5/6 blocks, API 512 tokens, identical digests: 89K 158.8 / 162.7 / 158.4 t/s, 90K 172.2 / 176.9 / 170.9, 118K 162.1 / 166.3 / 161.7 — five stays, although slot A is nominally the critical slot.

### R2 — Gravedigger D7 (`~/strata-rd/d7-20261219/GD/`)

- **REOPEN, measured: selective fresh sibling in slot C (`gd7_gate.diff`).** When the previous chained draft's MTP margin < 1 and the position is not copy-covered, C projects a fresh prediction for B's position; on disagreement it runs the fresh sibling through S0 from the committed parent instead of B's descendant (C's third GDP bank, B's two S0 DSA rows saved; no new weights, no sampler change). B wins → finish B without a descendant; sibling wins → promote its S0 state and refill from S1; neither → ordinary restart. API 1024 tokens, identical digests: 90K 162.10 → 162.90 t/s, 138K 160.04 → 161.02, 89K 158.68 → 160.55 (−0.030…−0.073 ms/token); sibling recovery 7.37 ms vs ≈9.75 restart; steady 4.092 → 4.119 ms. Ungated sibling (every check) too costly on agreement (steady 4.277 ms). Census: 600 non-copy disagreements → 301 fresh wins vs 90 chained wins; margin<1 non-copy 503 checks → 138 fresh wins, 49 chained wins (18 with a correct follow-up) ⇒ ≈0.064 ms/token counterfactual. Needs state-correctness tests for every branch before promotion.
- KEEP CLOSED / negative: draft-head shard GPU2→3 (wall +0.09…+0.10 ms/token: A 4.069 → 4.192, C 3.665 → 3.983); four in flight (needs >58% depth-3 acceptance for parity); replace-on-disagree dropping B; stage boundary tuning; E4M3 for capacity (not exact). WATCH: MTP GPU0 → GPU3 (≈2.16 GiB incl. 350K cache fits GPU3's 3.4 GiB, but no standalone gain). REFRAME: true Top-2 with descendant (free full-depth ceiling 5.79 ms/token engine model, S0-only 5.98).
- Memory map (historical allocation): MTP ≈2163 MiB incl. 350K cache, routed GDP+MoE block ≈1732 MiB, routed DSA+MoE ≈2128 MiB, first five S0 blocks ≈344 MiB, head quarter 204 MiB (lexical 102), host embedding frees ≈814 MiB on GPU 0.

### R3 — selective Top-2 with added work (agent T2, `~/strata-rd/d7-20261219/T2/`): rejected

- Counterfactual on the census with D6c prices (steady 4.075, restart 9.732, S0 2.300 ms; baseline 6.154 ms/token, Copy12 overlay acceptance .6325): margin<1 activates 24.4% for +5.53 pp coverage (conditional alternative hit 22.6%, full-recovery budget 1.28 ms/activation); best gates: live second-draft probability > .25 (13.6% active, 29.1% conditional, 1.65 ms budget), margin<1 ∧ entropy<1.6 (12.0%, 30.8%, 1.75 ms). Modeled ms/token for top-2: free full recovery 5.84, serial S0 sibling 6.59, joint S0 at 55% marginal price 6.34, free .35 ms prefix 6.13 — anything that adds work on the saturated path loses.
- Hardware prices: dense Q8 two-row shared-weight GEMV 143 vs 117 µs single (+22%); exact runner-up head ≈ single; full S0 sibling state 7.96 MB.
- Five prototypes, all with identical digests, none positive (API, 1024 tokens, D6c → candidate): post-C two-block sibling 90K 161.52 → 160.22, 89K 158.45 → 156.97; GPU3 four-block replica 159.04 / 155.86; pre-return four-block (restart B only) 160.88 / 157.61 — alternative-hit recovery 9.43 vs 9.87 ms miss but failed issue costs; clean pre-return two-block 161.74 vs 162.18. GPU-3 on-demand state return costs more than a miss (≈10.03 ms).
- Conclusion with R1/R2: extra speculative work only pays if it replaces low-value work already on the critical resource (as the R2 sibling does with C's descendant); a full second branch needs ≈1.3 ms per activation of free capacity that the pipeline does not have on GPU 0.

### Map triage (coordinator, against R1–R3)

- The restart wall is the corrected token's serial four-stage path (≈9.3 ms + head); preparing B′/C′ elsewhere does not shorten it (they already finish at 9.3/9.55 ms). Restart only shortens when the token skips stages (an alternative already through S0, −2.4 ms).
- What MTP replication / a CPU draft can really buy is GPU 0 time in the steady cycle (MTP step+chain+pick ≈1.1–1.4 ms): enough to run an S0 alternative **without** sacrificing B's descendant (R2's sibling sacrifices it). Census estimate ≈0.24 activation × 0.23 alternative hit × 2.4 ms ≈ 0.13 ms/token if the S0 pass is free.
- An MTP replica fits GPU 3 without freeing memory (≈2163 of 3450 MiB). Head-quarter sharing (204 MiB per GPU) is exact and implemented as `hs1` (under test).

### R4 — memory and CPU drafts (coordinator)

- **Head-quarter sharing (`hs1`, committed):** DraftHead reuses SplitHead's identical full quarters: +204 MiB free per GPU (GPU 0 after the draft head 660 → 864 MiB), digests and speed identical (42/8K/90K 194.0/130.7/177.1 vs 194.3/130.6/177.0 t/s).
- **Exact multi-length suffix index with backoff (negative on speculative positions):** seeded D6c trajectories with per-step draft outcomes (5 real prompts × 1024 tokens, `CP/traj.jsonl`), steady chained positions at ≥80K: 2081 positions, MTP acceptance .692; exact 12-gram candidates 359 (339 correct, already used by Copy12); backoff 10/8/6 with two agreeing continuations 93 candidates, 69 correct (74%), but MTP was already right on most of them: +15 / −14 positions → **+0.05 points**. The offline coverage figures (83% precision) overstate the value because they ignore MTP outcomes. Not pursued.

### R5 — sibling replication and correctness review

- **Replication (2 alternating rounds, 1024 tokens, API, identical digests):** 42 191.5 → 190.7 t/s, 8K 135.3 → 135.0, 89K 158.6 → 160.6, 90K 162.0 → 162.8, 118K 158.9 → 159.0, 125K 156.0 → 156.9, 138K 160.0 → 161.2 (one 97 t/s outlier round excluded) ⇒ ≈ +0.5% at long context, −0.2…−0.4% short.
- **Independent correctness review (agent RV, `~/strata-rd/d7-20261219/RV/`): no regression.** Differential runs vs D6c on 42/8K and five real long prompts (1024 seeded samples + warm reuse + 64 continuation samples): tokens, `D` (incl. logits), `J` (MTP cache), reuse length identical; natural coverage 477 disagreements, 225 sibling recoveries, 65 B wins, 187 neither; forced B / sibling / neither / copy branches; first-`[ARGS]` checkpoint → rewind → changed suffix; context exhaustion incl. a sibling at ctx−2; cancel with an outstanding sibling → warm delta continuation; speculation.py (1408 ids, 32 state boundaries) and partition.py pass.
- **Inherited D6c defect found (medium, not in production):** with `NEMO_CHUNK` 1 or 2, `batch=max(2,chunk)` gives only two slots per edge while `slot_edge` uses `position % 3`, so `slot_edge(2,2)` aliases `previous` and a delayed steady C can read an overwritten hidden for MTP (`J` divergence reproduced). Production uses `NEMO_CHUNK=8192`. Fix: at least three slots with pipe3.

### R6 — cross-cycle pre-tail (agent PT2, negative)

- Idea: run the S2 tail for B's token right after B's S2a (≈3.7 ms) asynchronously across the cycle boundary; on a hit A starts S3 earlier. Patch `~/strata-rd/d7-20261219/PT2/pretail.diff` (correct: identical tokens, `D`, speculation/partition/[ARGS] restore pass).
- Timings (2 rounds, 7 prompts, 4387 steady + 2801 restart cycles each): A through head 3.974 → 3.834 ms, but B through S2a 3.656 → 3.868 (S2a 1.171 → 1.370 ms: GPU 2 now overlaps the previous tail and the head), C 3.612 → 3.733, head GEMV on GPU 2 0.290 → 0.382 ms; steady cycle 3.992 → 3.983, restart 9.557 → 9.613. B becomes last in 67% of hits (6% before).
- API A/B (1024 × 2): long-context mean 159.05 → 158.27 t/s (−0.5%). **Rejected.** Lesson: the three slots are balanced within ≈0.3 ms; moving work between them on shared GPUs only moves the bottleneck. A cycle gain needs less total work per GPU, not rescheduling.
- **Sibling gate threshold (1 round each, same prompts, identical digests):** long-context mean (89/90/118/125/138K) D6c 159.1, gap 1.0 160.1, gap 0.5 159.8, **gap 1.5 160.7 t/s (+1.0%)**; short 42/8K: 190.0/134.9 vs D6c 191.5/135.3 (−0.3…−0.8%). Gap 1.5 is the candidate setting.

### R7 — Gravedigger audit of the owner's map (agent GV, `~/strata-rd/d7-20261219/GV/`)

- **Component breakdown** (HIP events, instrumented; S0 median µs 42 / 8K / 90K / 138K): total 2296/2512/2580/2614; GDP 1032–1044 (context-independent, ≈40% of the stage); dense FFN ≈246; norms/residual ≈296; shared expert + join ≈332; routed experts (concurrent) 934–1011; DSA projections 71–115, store 19–35, index scoring —/45/96/126, selection —/111/100/113, attention+merge 92–138, output projection 56–89. One MTP layer 402/499/532/562. From 8K to 138K the increment is index scoring (+82 µs per S0); selection and attention barely grow.
- **Index/KV precision microbenchmarks** (single-query score, µs at 90K/118K/138K/350K): FP16 33.5/42.0/48.4/115.1; software E4M3 slower; archived INT8 `f4ed285f` slower than today's FP16 (42.9…153.3); new coalesced INT8 + pack 30.5/37.2/42.2/94.0, prepacked 27.7/34.4/39.3/91.1. E4M3 KV attention saves 2.4 µs per layer. Per-token bound (≈4.6–4.75 × per-layer saving through the slot maxima): INT8 index 0.014–0.042 ms/token, E4M3 KV ≈0.011, ideal half-price FP16 scoring 0.079–0.112. **E4M3 index CLOSED; INT8 index REOPEN as a kernel only (≤0.7%, needs separate target qualification); KV FP8 WATCH for capacity.**
- **MTP replicas / placement:** replaying 663/674 measured steady cycles and 361 restarts, C was last in 10%/27% of steady cycles; removing 1.5 ms from C saves 0.002–0.006 ms/token, from restart MTP 0.0015. **Standalone placement/replication CLOSED; REOPEN only as a dual-owner scheduler where GPU 0 does useful alternate S0 work** (S0-only ceiling ≈0.13 ms/token; the ≈1 ms freed by moving MTP is shorter than a 2.3 ms S0).
- **Lossy MTP experts:** only 10/512 experts are active per layer (≈32 MiB, MX pair ≈75 µs); Q2/IQ2 would save ≤0.08 ms per chain, worth ≤0.006 ms/token, while −0.1 acceptance point costs 0.006. **CLOSED standalone.**
- **CPU predictors:** exact Copy12 collision repair 30 opportunities, 3 wins vs MTP (≈0.003 ms/token); generic backoff variants net ≈0. **CLOSED.**
- Verdict: no direction in the map closes the ≈0.55 ms/token gap to 180 t/s; the per-stage floor is dominated by context-independent GDP, experts and FFN.

### R8 — same-draw (coupled) drafts (agent CS, negative)

- Idea: real clients sample at T=1/p=1 (ID-ordered inverse CDF, `u=uniform(seed)`, adapter seed stream deterministic), so the draft could pick the token that the target's own `u` selects in the draft distribution.
- Exact paired probe (5 real prompts, 5115 speculative positions, real target samples and seeds, full and lexical draft reprojection, FP64 CDF): current policy 63.71% → coupled + copy 63.36% (−0.35 pp). Fresh full MTP argmax 69.60% vs coupled 69.15%; chained 62.17% vs 61.19%; copy-covered positions copy 93.9% vs coupled 68.7%. Top-2 argmax coverage 74.82%; adding the coupled pick as a third candidate 76.25%.
- **Rejected:** the miss is draft–target mismatch (and chain degradation), not sampling noise; shared uniforms do not align distributions whose cumulative masses diverge across token IDs. Evidence `~/strata-rd/d7-20261219/CS/`, branch `research/nemo-d7-coupled` (local, retired).
- Also adopted into the D7 candidate: D5 agent SK's exact GDP early loads (`8067de92`, never shipped) → `c3e49ca4`.

### C1 — combined candidate d7a (ELF `c665405c` = D6c + head sharing + sibling gap 1.5 + small-chunk fix), 2 rounds, API 1024, identical digests

| ctx | D6c t/s | d7a t/s |
|---|---:|---:|
| 42 | 191.6 | 190.5 |
| 8192 | 135.3 | 134.9 |
| 89218 | 158.7 | 161.3 |
| 90287 | 162.0 | 163.0 |
| 117607 | 159.0 | 159.4 |
| 125061 | 155.7 | 157.2 |
| 137886 | 159.9 | 161.8 |

Long-context mean 159.05 → 160.56 t/s (+0.95%); short −0.3…−0.6%.

### R9 — stage efficiency (agent ST, negative; `~/strata-rd/d7-20261219/ST/`, local branch `research/nemo-d7-stage`)

- rocprofv3, d7b, S0 GDP+MoE block (median of 359 concurrent / 252 serialized): concurrent block **221.8 µs** (serialized 275.0); nominal payload ≈136 MB per block → ≈165 µs at 830 GB/s, i.e. the block runs at ≈74% of the bandwidth floor. GDP input projection 60.5 MB at 804 GB/s isolated / 669 concurrent (floor 72.9 µs vs 90.4); MX up/down, shared up/down 480–650 GB/s; small kernels (norms, prepare, quad_step, packs, router selection) are latency-bound. S0 = 126 launches (78 main + 48 route), kernel-union gaps 94 µs, mostly six fork/join pairs (7–8 µs each).
- Tried (all identical digests): precomputed residual coefficients (±0, inconsistent), three-block weight prefetch in the fused projection (GDP 90 → 129 µs, −3%), eight-row GDP CTA (GDP 90 → 83 µs but router 48 → 88 and shared down 22 → 36 µs through interference with the concurrent route, −1.4%). **No candidate.** The stage is a bandwidth-sharing problem between the main stream and the route; local kernel speedups move contention rather than remove bytes.

### R10 — sibling refinement (agent SG, `~/strata-rd/d7-20261219/SG/`)

- Kept `d64cae43` → `1368b6e1`: issue all four draft-head Q8 projections before reductions; skip runner-up selection when the next cycle cannot use the margin (incl. below 80K). vs d7b, 2 rounds × 1024, identical digests and acceptance: 42 +0.55%, 8K +0.24%, long 89–138K +0.05…+0.38% (mean 161.07 → 161.43 t/s). speculation, partition (350K) and `[ARGS]` restore pass.
- Instrumented sibling economics (5 long prompts): 961 fresh checks, 571 disagreements → 283 sibling recoveries (restart 9.876 → 7.440 ms, ≈689 ms saved), 71 primary wins forcing refills (28 displaced genuine steady hits, ≈151 ms), 217 neither. Fresh agreement (not disagreement) is the expensive gate outcome (A/B/C 4.31/3.82/4.39 ms).
- Rejected: extra fresh-margin cutoff 0.25 (training +15 ms, held-out −23 ms); winner-only short projection alone neutral. d7b vs d7a (GDP early loads) neutral within noise (kept: exact).
- Release candidate **d7c** = D6c + head sharing + sibling (gap 1.5) + small-chunk fix + GDP early loads + draft-head read ordering; ELF `debf3bfa` (same sources as SG's `1445060e`; the build path changes the ELF hash).

### BV1 — batched verification, generic path and trajectory economics (agent BV, `~/strata-rd/d7-20261219/BV/`; direction stays OPEN per owner)

- Generic multi-row path (no fork/fused decode for n>1, MX grouping only n≥64, Q8 batch only n≥16, per-row head) at 90K, ms: n=1 9.66 (S0..S3 2.27/2.31/2.30/2.37 + head 0.42), n=2 19.95, n=3 29.35, n=4 32.65 (138K: 9.80/20.30/29.75/33.08). Expert union per layer for 2/3/4 consecutive real tokens: 16.6/22.2/27.3 of 10/20/30/40 (S0 worst: 18.7 for two rows, S3 15.5).
- MTP chain acceptance (fresh full proposals vs captured T=1 trajectories): depth 1 69.6% / 72.8%, depth 2 | 1 62.4% / 66.9%, depth 3 | 1–2 54.9% / 64.4% (90K / 138K). Serial-verify yields for widths 2/3/4: 1.67/2.05/2.23 (90K), 1.70/2.11/2.32 (138K).
- Schedule replays with the generic costs (ms/token, vs ≈6.2 now): serial verify 2/3/4 12.6/15.4/16.2; three slots × 2 rows 10.8; hybrid width 2 when fresh gap ≥2 5.92/5.89 (+1.8/+3.4% before switching cost); hindsight-oracle packing into widths 1–4 +5.2/+5.5%.
- **Break-even for +8% in the pipelined form:** two-row stage cost ≤1.15–1.17× one row (three rows ≤1.27–1.31×, four ≤1.33–1.36×); generic path is ≈2.08×. Counterfactual paying only marginal routed-union bytes at 830 GB/s: two rows 5.37/5.31 ms/token; adding R3-like increments for GDP input and shared projections 5.79/5.71. So a specialised kernel family is the deciding question (agent SB, in progress).

### SB1 — specialised small-batch verify kernels (agent SB, branch `research/nemo-d7-smallbatch` `52f8662b`, `~/strata-rd/d7-20261219/SB/`)

- Q8 GEMV sharing LDS activation stripes and weight tiles across row accumulators (no spills; GDP n=4 40 VGPR, 24 waves/CU), MXFP4 grouped by expert (weights decoded once per group, token-major reduction kept), GDP recurrence across rows in registers, DSA paired causal scoring + per-row radix + causal attention, fork/deferred residual kept, batched split head.
- **Bitwise exact** vs sequential n=1 for windows n=2..8 at 90K and 138K (normalized hidden, all 262144 logits per row, recurrent state, committed KV suffix).
- Full window (4 stages + transfers + head), 90K ms (138K): n=1 9.68 (9.77), **n=2 13.74 (14.04)**, n=3 16.19 (16.60), n=4 18.94 (19.40), n=6 24.17, n=8 30.24 (31.15); generic path was 19.95/29.35/32.65 for n=2/3/4. Nominal payload floors at 830 GB/s: 5.99/6.73/7.37/7.94 for n=1..4.
- Stage ratio n=2/n=1 ≈1.42 (break-even for +8% pipelined ≈1.15–1.17). Biggest excesses at n=2 (90K, µs n=1→2): grouped MX down 45→122, MX up 45→81, DSA selection 121→170, attention 68→108, shared down 28→48; head per shard runs at 217 GB/s (n=4 987 µs vs floor 258). Route union recount confirms 17.2/26.0/31.8/44.7% savings for n=2/3/4/8.

### SB2 — kernel iteration 2 (agent SB, `43c8ac0b`)

- Two-row forward ratio **1.42 → 1.305×** (90K: n=1 9.20, n=2 12.01, n=3 14.26 (1.55×), n=4 16.56 ms (1.80×); window incl. head 9.63/12.59/14.99/17.57; 138K identical ratios). 102 first-window comparisons bitwise exact (hidden, all logits, recurrent state, KV suffix).
- What worked: MX via the decode two-output LDS tile per routed slot (n=2 down 122 → 82 µs, up 80 → 65; dynamic grouping spilled); fixed Q8 K128 panels with one barrier (shared down 48 → 31); dense 96-block chunks; thinner radix bins (selection 172 → 160); head 556 GB/s at n=2. Negative: rank-preserving deduplicated KV gather (adjacent selections overlap 67% but only 26 at equal rank; attention 102 → 130 µs), wider scoring. The main/route concurrency is intact (serialising costs +25%).
- Remaining for the +8% pipelined threshold at 90K: −1.24…−1.42 ms per n=2 forward, −2.2…−2.6 ms per n=3. Open: joint radix for causal row pairs, explicit MX up/act/down fusion, n≥3 head.

### BV2 — schedules with SB2 costs, copy spans, Gravedigger (agent BV, CPU models `~/strata-rd/d7-20261219/BV/bv2.py`, `span.py`, `burst.py`)

- Modeled ms/token (90K / 138K; baseline 6.18 / 6.25): serial verify 2/3/4 8.44/8.65/9.66; three slots × 2 rows 7.76; pipe3 + 2-row restart 6.82 (fresh first-draft acceptance on restart positions only 58–62%); restart batch only when gap ≥4 6.22; selective Top-2 S0 sibling 6.07 / 6.22; **Copy8 four-row bursts 5.70 / 6.17** (copy-rich 0010 vs low-copy 0013).
- Copy spans (causal exact most-recent-match, Copy12): 32 OpenCode replies 36.9K positions → 4398 offers, 4063 correct; reasoning 356 offers (median correct run 4), tool calls 4011 (median run 9, max 132; 2650 tokens in runs ≥16). **Freezing the source cursor** after a match instead of re-resolving the suffix every token extends correct spans to 531 tokens (shell calls) / 213 (CP 0010). Copy12→8→6: 4063→5239→6192 correct, precision 92.4→89.5→84.7%. RAM is not a constraint (≈22 MB per 350K request).
- Workload projection (32 replies, optimistic bursts): Copy12 6.05, Copy8 6.04 ms/token (+2.5–2.7%). Restart-only batching would need below-single-row stage prices for +8% → closed. +8% on the representative workload is limited by coverage, not kernel cost.
- Gravedigger: depth-2/3 MTP chains stay closed (conditional decay unchanged); R3 Top-2 reopens only as a cheap composition; **frozen-source traversal reopens** (generic one-token suffix substitution stays closed); R1/R6 scheduling constraints still bind.

### SB3 — kernel iteration 3 (agent SB, `2248e65c`, final)

- Best forward ratios at 90K: **n=2 1.298×, n=3 1.522×, n=4 1.749×** (9.22/11.97/14.03/16.13 ms; windows incl. head 9.65/12.51/14.65/16.83); 138K 1.307/1.532/1.768×. 87 more first-window comparisons bitwise exact.
- Second-row cost per stage (90K, µs): S0 +628, S1 +749, S2 +749, S3 +632; GDP+MoE blocks +280…+420 each (route and main streams compete: recurrence 47→81, GDP output 20→34, router 54→77, MX up/down 44→64/46→72), DSA blocks +185…+225. Concurrency preserved; no large exposed join gap.
- Tried: paired radix histogram (neutral), two-query shared-LDS attention (107→161 µs, spills), explicit MX up→act→down fusion per routed slot (n=2 forward 12.0→17.9 ms), shared router gate weights + GDP output specialisation (moves contention), spill-free batched head (n=2/3/4 shard 327/403/488 µs, 653/530/439 GB/s).
- Remaining to the +8% pipelined break-even: −1.18…−1.37 ms per n=2 forward, −1.95…−2.32 ms per n=3.

## Outcome (round closed 2026-12-19 22:20 UTC; R&D paused by the owner)

**Deployed: D7, tag `nemo-mc-debf3bfa-20261219-d7`, source `1368b6e1`, ELF `debf3bfa…`** = D6c + selective fresh sibling (`ea584a05`, gap 1.5) + DraftHead/SplitHead head-quarter sharing (`cebce36d`, +204 MiB per GPU) + three edge slots for small chunks (`7fe9a5c3`) + GDP early loads (`c3e49ca4`) + draft-head read ordering (`1368b6e1`). Outputs bitwise identical to D6c (tokens, D/J state, replies).

| Qualification (d7c vs D6c) | D6c | D7 |
|---|---:|---:|
| Real prompts 89/90/118/125/138K, API, 1024 tok × 2 (C1 + SB A/B) | 159.1 t/s mean | 161.4 (+1.2–1.5%) |
| 90K / 138K, 512 tok, chain times | 176.6 / 159.4 | 177.3 / 161.3 |
| 42 / 8192 / 16384 native | 178.5 / 161.6 / 145.9 | 178.2 / 161.9 / 145.6 |
| Cold PP 8192 / 16384 (D/J identical) | 1984 / 1970 | 1985 / 1970 |
| 32-request OpenCode replay (2 paired rounds, all replies = capture) | 328.90 / 328.58 s | **325.41 / 325.57 s (−0.99%)** |

speculation 1408/32, partition 350K, real 350K fill + rewind (`capacity_state` pass), High 1234–1236 and API PASS, Advanced = D6c (same `spec-journal` BoundaryError on an identical 21951-token trajectory; `batch-plan` harness-nondeterministic), `[ARGS]` restore tests (agent runs) pass. Installed: healthy, live ELF, auth/reasoning/warm reuse/MTP/tool probe PASS, telemetry validated, AWG and nginx `/health` 200.

### Decode performance map (D7, real OpenCode prompts 89–138K, API sampling)

- ≈6.2 ms/token = acc·cycle + (1−acc)·restart with acc ≈ .62–.66, steady cycle ≈4.05 ms, restart ≈9.7 ms (sibling recovery 7.4 ms on ≈30% of the gated misses).
- Steady cycle = max of three ≈4 ms slots on disjoint GPUs (A: S2 tail + S3 + head 4.02–4.11, B: S1 + S2 head 3.72–3.77, C: draft + S0 3.46–3.88), balanced within ≈0.3 ms; GPU 0 is saturated (MTP + S0), GPUs 1–3 idle ≈1.3 ms per cycle.
- Stage ≈2.3 ms (12/10/10/12 blocks); a GDP+MoE block ≈222 µs concurrent vs a ≈165 µs payload floor (≈74%); GDP ≈45% of a stage and context-independent; from 8K to 138K only DSA index scoring grows (+82 µs per S0).
- Acceptance ceiling at T=1: target argmax would reach .862; fresh MTP .69, chained .62; copy drafts 94% on 6–8% of reasoning positions, 88% acceptance on tool arguments.
- Prefill: ≈1985 t/s cold at 8–16K, ~1300–1750 t/s at 96–224K (only DSA scales); warm reuse via `[ARGS]` checkpoints and delta K prompts (D6).

### Architectural limits established

1. **Amdahl on the speculative pipeline:** any added work on the saturated GPU 0 or on the balanced slots loses (R3 Top-2 prototypes, R6 pre-tail, R7 placement); rescheduling moves the bottleneck between slots. Only replacing existing work pays (sibling: +1%).
2. **Restart is the serial four-stage path** of the corrected token (≈9.3 ms + head); preparing descendants elsewhere cannot shorten it; skipping S0 via an alternative saves ≤2.4 ms (S0-only ceiling ≈0.13 ms/token).
3. **Acceptance is bounded by draft–target mismatch, not sampling noise** (coupled draws −0.35 pp, R8); suffix/backoff predictors add ≈0 on real speculative positions (R4/R7); the frozen copy cursor adds no reliable gain (BV3).
4. **Stage efficiency** is a bandwidth-sharing problem between the main stream and the concurrent route (R9); local kernel speedups move contention.
5. **Batched verification:** specialised exact small-batch kernels bring the two-row stage to 1.30× (three rows 1.52×, four 1.75×), but the pipelined +8% break-even is ≤1.15–1.17×; MTP chains decay (depth 2|1 62–67%, restart positions 58–62%); on the representative workload coverage, not kernel cost, limits even copy bursts (≈+2.5% ceiling).

Reaching 180–190 t/s on long reasoning needs acc ≈ .735 at today's costs, or a stage ≈20% closer to the payload floor, or a different execution model; none was available as an exact change in D7.

### Negative results (kept in history/branches)

R3 Top-2 prototypes; R1 restart-aware Copy8 and elastic frontier; pipe-tail 4/6; R6 cross-cycle pre-tail (−0.5%); R4 exact multi-length suffix/backoff copy (+0.05 pp); R7 FP8 index (E4M3 slower), lossy MTP experts, MTP placement/replication standalone; R8 coupled draws; R9 GDP prefetch / eight-row CTA / precomputed coefficients; sibling margin cutoff 0.25; BV1/BV2 generic batched verification and restart batching; SB explicit MX fusion, shared-LDS two-query attention, deduplicated KV gather; BV3 frozen Copy8 cursor (branch `research/nemo-d7-copycursor` `86e48fb5`: long mean 161.47 → 161.17 t/s, replay gain from one request).

### Next-generation directions (when R&D resumes)

- **Batched verification** — resume when a multi-row stage reaches ≤1.15–1.17× of one row for n=2 (≤1.27–1.31× for n=3), or when a predictor yields long verified spans on the representative workload (tool-heavy sessions, frozen-source copy runs ≥16 tokens), or when the draft improves chain acceptance substantially. Kernels, replay harness, CSVs and the resume criteria: branch `research/nemo-d7-smallbatch` (`docs/goals/nemo-d7-sb-README.md`).
- **INT8 index scoring** (coalesced layout, 0.014–0.042 ms/token, needs a separate target qualification) and exact long-row selection improvements.
- **A better draft** (draft–target mismatch is the acceptance limit: target-argmax ceiling .862 vs fresh MTP .69) — e.g. a trained/fine-tuned draft head or multi-layer drafter, evaluated by acceptance on real reasoning.
- **Dual-owner scheduler** (MTP replica on GPU 3 + useful alternate S0 on GPU 0), only with joint execution that replaces scheduled low-value work (ceiling ≈0.13 ms/token).
- **Different execution model** for the main stream/route bandwidth sharing (e.g. expert-parallel MoE across GPUs or stage re-cuts with route/GDP separation) to approach the ≈165 µs block floor.
