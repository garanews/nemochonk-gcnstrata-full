# TB — fast and trustworthy test/benchmark loop for Nemo on amude

Started 2026-12-20 ~07:20 UTC after the D8 deploy. Coordinator branch `research/nemo-testbench` (worktree `GCNStrata-tb`); lab `amude:~/strata-rd/tb-20261220/`. GPU access only through `./stratactl lab` leases (control-plane RUNBOOK "Аренда GPU и возврат production"); a parallel agent owns the watchdog work.

## Assignment (verbatim)

Новый раунд R&D — существенно ускорить инфраструктуру тестирования и бенчмаркинга GCNStrata на amude. Архитектуру тестового контура можно и рекомендуется менять.

Цель — кратно сократить цикл проверки гипотез, сохранив достоверность измерений, воспроизводимость и полноту релизной квалификации. У нас 128 GiB системной RAM, значительная часть постоянно свободна. Используй её для устранения повторных вычислений.

Контекст

Изучи актуальные AGENTS.md, RUNBOOK, D7/D8 goal-документы, реализацию движка и фактическую лабораторию на amude:
- ~/strata-rd/d5-20261218/
- ~/strata-rd/d6-20261219/AB/
- ~/strata-rd/d8-20261220/{Q8,REPLAY,LIVE,KV}/

По свежему D8 парный decode-бенчмарк D7/D8 занял 762 секунды:
- 620 секунд prefill;
- 90 секунд непосредственно decode;
- 52 секунды загрузка и прочее.

Для измерения 14 336 выходных токенов повторно обработано 1 136 586 входных. dec.py принудительно сбрасывает состояние перед каждым промптом. При этом cap:0010 из 90287 токенов целиком является префиксом cap:0013 из 137886 токенов.

Каждая загрузка движка занимает около 19 секунд. High 1234/1235/1236, API и Advanced поднимают отдельные экземпляры сервера.

Это исходные наблюдения. Самостоятельно перепроверь их и проведи более глубокое профилирование всей цепочки тестирования.

Основное направление — полноценные RAM snapshots состояния движка

Исследуй и реализуй механизм, позволяющий один раз выполнить дорогой prefill реального промпта, сохранить состояние в системной памяти и многократно восстанавливать его для независимых decode-экспериментов, в том числе между запусками разных совместимых бинарников.

В движке уже есть checkpoint/rewind рекуррентного состояния в pinned host memory. Изучи, что можно переиспользовать. Нужен полный контракт восстановления KV, DSA index, GDP/recurrent state, MTP, token cursor и остальных необходимых состояний.

Рассмотри shared memory, mmap, отдельный cache daemon, NUMA-aware размещение, асинхронный DMA, параллельное восстановление на четыре GPU, инкрементальные снимки, дедупликацию общих префиксов, copy-on-write и другие подходы. Выбирай по измерениям.

Свободную RAM используй активно, но оставляй измеренный резерв для ОС, page cache весов, Vision и рабочих буферов. Не допускай swap thrashing, OOM, чрезмерного pinning и ухудшения production performance.

Критически важна совместимость снимков. Не привязывай кеш исключительно к SHA бинарника, иначе потеряем основной смысл ускорения R&D. Спроектируй версионируемый контракт совместимости состояния с учётом весов, арифметики, KV-формата, layout, конфигурации, токенов и прочих существенных параметров. При несовместимости — безопасный cache miss. D7 FP16 и D8 FP8 не считать совместимыми.

Восстановление не должно маскировать ошибки кандидата или подменять проверку его собственного prefill. Изменения, влияющие на вычисление состояния, требуют независимого построения либо доказанной эквивалентности.

Дополнительные направления

- Устранить избыточные повторения baseline. Сделать хранилище квалифицированных результатов с идентификацией условий измерения и короткими контрольными прогонами для обнаружения дрейфа. Финальный paired A/B сохранить.
- Переиспользовать общие префиксы реальных промптов, минимизировать повторный prefill внутри серии.
- Исследовать постоянно прогретый экземпляр движка для независимых тестов с доказанным полным reset между задачами.
- Профилировать запуск процессов, загрузку весов, CPU-токенизацию, подготовку AgentOps sandbox, сериализацию, ожидания GPU и другие накладные расходы.
- Разделить быстрый исследовательский цикл, проверку кандидата и полную релизную квалификацию. Интегрировать в штатный инструментарий, чтобы ускорение автоматически использовалось последующими агентами.
- Исследовать независимое ускорение AgentOps, replay, speculation, partition и 500K qualification. Не сокращать покрытие ради красивых цифр.
- Исключить удержание production выключенным во время CPU-only работ, когда это технически возможно.

Ориентиры

- Повторный decode на пяти реальных длинных промптах с совместимым состоянием — 60–120 секунд на кандидата вместо нынешних ~380.
- Быстрая проверка исследовательской гипотезы — 1–3 минуты.
- Существенное сокращение общего времени квалификации и суммарного production downtime.
- Конечная метрика — количество достоверно проверенных гипотез за восьмичасовое лабораторное окно.

Это ориентиры, пересматривай их после получения измеренного аппаратного и программного потолка.

Критерии приёмки

На настоящем оборудовании сравни cold prefill и restore одного состояния. Докажи эквивалентность target/draft state, logits, generated tokens, MTP acceptance, accept/reject, sibling, rollback, продолжения и состояния после decode. Проверь 8K, 90K, 138K и 500K, включая граничные позиции.

Проверь независимость последовательных экспериментов, несовместимые бинарники и форматы, поврждённые или неполные snapshots, eviction, аварийное завершение, очистку ресурсов и отсутствие утечек RAM/VRAM.

Покажи отдельно:
- стоимость создания снимка;
- размер и потребление RAM;
- время восстановления и эффективную пропускную способность по каждой карте;
- amortized cost и точку окупаемости;
- cold/warm wall time полного бенчмарка;
- влияние на измеряемый decode и prefill;
- реальное ускорение последовательной серии экспериментов.

Не допускай подмены cold prefill результатами кеша, изменения sampling policy, уменьшения числа токенов, задач, сидов или проверок при сопоставлении одинакового покрытия.

Работай итеративно: профилирование, гипотеза, прототип, измерение, анализ, интеграция подтверждённого результата, повторное профилирование. План адаптируй по evidence. Не зацикливайся на snapshots, если обнаружишь более выгодный механизм.

Используй @general для независимого исследования архитектуры кеша и ревью корректности измерений.

Учитывай параллельную работу над watchdog и D8. Не вмешивайся в чужую лабораторию. Используй штатную аренду GPU через stratactl, когда она доступна. Не обходи механизмы восстановления production.

Коммиты, push в main/master, установка обновлённого инструментария и контролируемые лабораторные окна разрешены. Сохрани чужие незакоммиченные правки.

Оформи отдельный goal-документ с результатами, отрицательными экспериментами и воспроизводимыми бенчмарками. Обнови AGENTS.md и RUNBOOK так, чтобы следующие R&D-агенты сразу использовали ускоренный контур.

В финале нужен установленный, проверенный и реально используемый инструментарий, измеренное ускорение относительно текущего baseline и healthy production.

Приступай.

## Baseline profile (verified)

D8 paired decode benchmark (`~/strata-rd/d8-20261220/Q8/dec`, `abdec.sh` with 7 sizes × 2 arms, 1024 tokens, one round): wall 762 s (06:42:37–06:55:19); per arm prompts 568,293 input tokens, prefill 308.8/310.8 s, decode 44.6/44.9 s; total prefill 619.6 s, decode 89.5 s, overhead ≈52 s (two engine loads, tokenization, `R` resets). 1,136,586 input tokens processed for 14,336 output tokens (79:1).

## Log
- Prompt structure (render 0.19–0.33 s each, negligible): cap:0010 (90287) is a strict prefix of cap:0013 (137886); all five captures share only a ≈6.5K system prefix otherwise. A prefix-aware plan saves ≈90K of 568K prefill per arm (≈16%) with no engine change (adapter delta `K` + the engine's prompt-end checkpoint); the big lever is cross-run state reuse (agent SNAP).
- Engine load: the four stages are built serially (`Session` ctor), each converting and uploading ≈12 GB with synchronous `hipMemcpy`; each MI50 has its own PCIe x8 link. `NEMO_PAR_LOAD=1` builds the stages on four host threads (shared state is already mutex-protected); build `tb_pload` (`14d07207`), test queued.
- `tools/nemo_bench/dec2.py`: dec.py-compatible measurement plus full result identity (ELF sha256, NEMO_* env, prompt token sha256, mode, seed, harness version), prefix-aware planning (`reused`/`computed`/`prefill_mode` recorded; `--cold` keeps the old behaviour) and an append-only `--store`.
- GPU leases are contended by the parallel watchdog work (`qualification-*` owners); TB jobs wait for `lab status` idle and never use gpujob/stop/restore scripts.
- 10:00 Resumed after the lab reorganisation on the new layout (`push-build`, `inputs/`, `labctl` experiments `tb-coord-load-prefix`, `tb-snapshot`).
- **Parallel stage load (`NEMO_PAR_LOAD=1`, build `tb-pload`):** load 28.64/27.60 s serial → 25.49/24.73 s parallel (−3 s, ≈10%); cold PP 8192 D/J identical (`9a5fb1c8…`/`a483cc54…`, 1968 t/s). Stage construction is not the load bottleneck; kept env-gated, not a priority.
- **Snapshots (agent SNAP, `research/nemo-snapshot` `d3dae3d5`, build `tb-snap3`):** 7 sizes × 1024 tokens: cold incl. snapshot creation 392.97 s, warm parallel pageable restore 78.48 s, bounded pinned staging 80.54 s; all 7,168 tokens and draft verdicts identical; creation overhead 3.47 s for seven prompts. File-backed mmap (tmpfs pages had been swapped out despite >100 GiB available). 500K snapshot 4.0 GB restored in 0.66–0.68 s. Open: equivalence vs production D8 through the same runner, crash/incompatible/eviction/leak tests, runner integration.
- Lease lesson: a coordinator `lab run` longer than the 300 s TTL without heartbeats was revoked ("heartbeat lost", job rc=124, production restored by the watchdog); long jobs now go through the local `ops/lab-owner` client.

### SNAP — D8 equivalence and integration

`tb-snap3` vs `lt-push1`, `ab-decode` forced cold, APIMODE=1, seed 1234,
1024 tokens each: output SHA identical at 42/8192/90287/137886, digests
691584497/4272508983/1602989785/1549760039. The earlier mismatch compared
B3 against API, not two engines under the same policy. Standard opt-in
[runner](../../tools/nemo_bench/README.md) cold vs restored also matches API
outputs and verdicts at 42 and 8192. Seven-size B3 file-backed fill 392.97 s,
warm 78.48/80.54 s, decode 42.23/42.21/42.21 s. No swap-out during these runs.
Migrated 499936+64 passed: cold 323.35 s, save 1.72 s, reload 0.52–0.93 s
(4,006,518,792 bytes). Killed writers/readers, foreign ABI, eviction and 22
cycles tested. Evidence on amude: `~/strata-rd/exp/tb-snapshot/evidence/`
(`equiv`, `paired`, `migrated500`, `stress.jsonl`, `standard`). Research only;
never qualify a state-changing candidate on another build's prefix.

## Outcome (round closed 2026-12-20 ~10:45 UTC)

Installed on amude (`~/strata-rd/bin`, VERSION `ab3ba2de`), documented in `tools/nemo_bench/README.md`, merged to `main`.

| Measurement (same engine, API sampling, 1024 tokens) | Before | After |
|---|---:|---:|
| 7 sizes × 1 arm decode benchmark, cold incl. snapshot creation vs warm restore | 392.97 s | **78.48 s** (5.0×), identical 7,168 tokens, draft verdicts, sibling counters |
| cap:0010 + cap:0013 (90K ⊂ 138K) without snapshots, prefix-aware plan (`dec2`) | 169 s (0013 prefill 76.1 s) | **124 s** (0013 prefill 27.6 s, 90,287 reused), identical digests |
| 500K state | ≈323 s cold prefill | 4.0 GB snapshot, save 1.7 s, restore 0.52–0.93 s |
| Engine load (`NEMO_PAR_LOAD=1`, optional) | 28.1 s | 25.1 s (D/J identical) |
| Lab build | skeleton copy + 211 MB llama.cpp per tree | `push-build` ≈40 s, 35 MB, path-independent ELF |

Equivalence: snapshot-capable `tb-snap3` cold = production-source `lt-push1` (= D8) on 42/8K/90K/138K (full output sha256 and accepted drafts). Qualification: SIGKILL during save/load, incompatible STATE_ABI → miss, cap eviction, 22 restore/decode cycles without leaks, 500K. Snapshots are lab-only (`NEMO_STATE_TEST=1`, `SW`/`SL` commands); production behaviour unchanged. Cold qualification always runs without them (`DEC2_ARGS=--cold`). The historical 762 s D7/D8 pair is not a matched reference (different builds/sampling).

How to use: build with `tools/lab/push-build`, create the experiment with `labctl new`, run `ab-decode`/`pp`/`live` as `stratactl lab run` jobs through `ops/lab-owner` (heartbeats), add `DEC_SNAPSHOTS=<exp scratch>` for repeated decode experiments on compatible state, keep `--cold` for qualification.
