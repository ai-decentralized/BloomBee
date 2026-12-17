# layer_planner — планировщик раскладки слоёв для BloomBee fast-chain

Отдельный stdlib-only пакет. Он принимает **готовый профиль** (модель, узлы,
сеть, скорость GPU), считает раскладку слоёв и выдаёт:

- `--block_indices` для каждого воркера;
- `BLOOMBEE_CHAIN_LISTEN`, `BLOOMBEE_CHAIN_NEXT`, `BLOOMBEE_HEAD_ON_EDGE`;
- `BLOOMBEE_MONO_SESSIONS`, `BLOOMBEE_CHAIN_BATCH=1`;
- `--initial_peers`, `--dht_prefix`, `--host_maddrs`, `--announce_maddrs`;
- метрики памяти, latency, bottleneck и оценку throughput;
- опционально recovery-план для каждого отказа узла.

Профилировщик и рантайм-оркестратор в этот этап не входят. Реальный
профиль будет собираться отдельным `collect.py` и подаваться сюда.

## Область модели

- Текущий fast-path: `batch = 1`.
- Один непустой непрерывный диапазон слоёв на узел; используются все узлы.
- Веса реплик общие, KV-кэш у каждой сессии свой.
- `embed` — на первом узле; `head` — на последнем или на первом
  (`BLOOMBEE_HEAD_ON_EDGE=1`).
- Без offload, tensor parallel и adapters.
- `HEAD_ON_EDGE=1` выставляется всем воркерам, чтобы последний узел не грузил
  head.
- 1-fault — только планирование: для каждого отказа строится новый набор
  диапазонов, новая цепочка и новые `head`/`embed`. Рантайм не перестраивается.
- RTO и prefill/TTFT пока не моделируются.

## Вход

Полный вход — JSON. Профилировщик будет заполнять секции `model`,
`gpu_profiles`, `cluster`, `network`; `workload` и `policy` задаёт запрос.
Пример:

```json
{
  "schema_version": 2,
  "model": {
    "name": "google/gemma-4-31B-it",
    "dtype": "float16",
    "hidden_size": 5376,
    "activation_bytes_per_token": 21504,
    "embed_weight_bytes": 2818572288,
    "head_weight_bytes": 2818593792,
    "tied_embeddings": true,
    "layers": [
      {
        "kind": "sliding",
        "weight_bytes": 914000000,
        "kv_bytes_per_token": 32768
      }
    ]
  },
  "gpu_profiles": {
    "rtx4060ti_8gb": {
      "source": "estimated",
      "layer_ms": {"sliding": 4.2, "full": 4.9},
      "embed_ms": 0.05,
      "head_ms": 1.2
    }
  },
  "cluster": {
    "bootstrap": "/ip4/10.0.0.1/tcp/31340/p2p/REPLACE_ME",
    "dht_prefix": "bb",
    "chain_port": 32801,
    "dht_port": 31341,
    "nodes": [
      {
        "id": "n01",
        "ip": "10.0.0.10",
        "vram_mb": 8192,
        "gpu_profile": "rtx4060ti_8gb",
        "reserve_mb": 256,
        "workspace_mb": 614
      }
    ]
  },
  "network": {
    "default_rtt_ms": 0.5,
    "default_bandwidth_bps": 1000000000,
    "rtt_ms": {"n01->n02": 0.42},
    "bandwidth_bps": {"n01->n02": 940000000}
  },
  "workload": {
    "context_length": 2048,
    "sessions": 1
  },
  "policy": {
    "objective": "latency",
    "require_one_fault": false,
    "min_gpu_utilization": 0.0,
    "recovery_min_throughput_ratio": 0.0
  },
  "runtime": {
    "min_replicas": 2,
    "main_order_evaluations": 120,
    "recovery_order_evaluations": 30,
    "exhaustive_order_limit": 5,
    "random_seed": 0
  }
}
```

Единицы:
- `vram_mb`, `reserve_mb`, `workspace_mb` — MiB;
- `weight_bytes`, `kv_bytes_per_token`, `*_weight_bytes` — байты;
- `*_ms` — миллисекунды;
- `network.bandwidth_bps` — бит/с;
- `network.rtt_ms` — миллисекунды.

`activation_bytes_per_token` — это размер hidden-state, который реально
передаётся между стадиями. Текущий `decode_chain` переводит hidden states в
`float32`, поэтому для Gemma это `5376 * 4`, а не `5376 * 2`.

`min_replicas` — минимум реплик, который создаёт текущий BloomBee. Веса общие,
KV у каждой реплики свой, поэтому память KV умножается на
`max(sessions, min_replicas)`.

`policy.min_gpu_utilization` считается от доступной VRAM
(`vram_mb - reserve_mb`). В отчёте дополнительно выводится доля от полной VRAM.

## Запуск

```bash
cd /home/tobuso/study-nsu/BloomBee-Enterprise/tools/layer_planner
python3 plan.py \
  --input examples/gemma_homogeneous_s1.json \
  --output examples/gemma_homogeneous_s1.plan.json \
  --validate
```

Политику можно переопределить из CLI:

```bash
python3 plan.py --input examples/gemma_homogeneous_s1.json \
  --sessions 7 --objective throughput --one-fault --validate
```

## Профилировщик

Профилировщик — отдельный CLI. Он собирает:

- точные веса слоёв из заголовков `.safetensors`, типы слоёв и KV-размер по правилам BloomBee;
- `embed`/`lm_head`/norm;
- GPU name/VRAM через `nvidia-smi`;
- измеренные bandwidth и FP16 TFLOPS коротким микро-бенчмарком (Python torch или Docker-образ);
- RTT и полосу между всеми узлами (TCP-probe).

Он ничего не читает из SRS: на выходе только профиль и `workload.context_length`,
`policy` остаётся за CLI планировщика.

```bash
cd /home/tobuso/study-nsu/BloomBee-Enterprise/tools/layer_planner

# локальная машина, один узел
python3 collect.py --local \
  --model /srv/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/<hash> \
  --context 512 \
  --output /tmp/qwen_profile.json

# кластер: nodes.txt — по одному IP / user@host на строку
python3 collect.py \
  --model /srv/hf/models/gemma-4-31B-it \
  --nodes nodes.txt \
  --ssh-user tobuso \
  --context 2048 \
  --bootstrap '/ip4/10.0.0.1/tcp/31340/p2p/<peer-id>' \
  --output profiles/gemma.json
```

Для SSH-режима нужны:

- SSH-ключи без интерактивного пароля;
- доступный между узлами TCP-порт probe (по умолчанию `32900`);
- Docker-образ с CUDA/torch на узлах для GPU-бенчмарка. Если образ недоступен,
  профилировщик падает на таблицу характеристик GPU и пишет warning.

После сбора профиль можно сразу передать планировщику:

```bash
python3 plan.py --input profiles/gemma.json --validate
```

`collect.py` также пишет `workload.context_length`, поэтому повторно указывать
`--context` при планировании не нужно. Если контекст в профиле отличается от
желаемого, планировщик откажется продолжать, чтобы не смешивать разные режимы.

По умолчанию `--calibrate-speed auto` запускает на представителе каждого типа
GPU временные воркеры с 4–5 внутренними слоями (для коротких моделей — 1–2),
измеряет hidden-state шаг по тому же chain-протоколу и восстанавливает:

- `layer_ms` по каждому типу слоя;
- `stage_overhead_ms` — фиксированная стоимость стадии;
- `head_ms` — отдельным прогоном последнего слоя с head и без него.

Измерения повторяются, берётся медиана; это уменьшает шум GPU-частот.
`embed` остаётся roofline (сейчас это доли микросекунды и в цепочке не
доминирует). Планировщик учитывает `stage_overhead_ms`.

Если временный воркер не поднялся (нет Docker/образа/модели на узле),
профилировщик оставляет roofline-оценку и пишет warning.

Для калибровки нужны:

- `--source-dir /path/to/src/bloombee` — если образ не содержит свежий fast-path;
- `--model-cache-mount` (по умолчанию `/srv/hf`) и `--worker-model`;
- Docker-образ с моделью;
- временные воркеры запускаются с `--new_swarm`, bootstrap для них не нужен.

Полностью отключить калибровку: `--calibrate-speed off`.

## Тесты и кейсы

```bash
cd /home/tobuso/study-nsu/BloomBee-Enterprise/tools/layer_planner
python3 -m unittest discover -s tests -v
python3 scripts/make_cases.py
python3 scripts/run_cases.py
```

Результаты лежат в `examples/`:

- `cases_summary.md` — метрики;
- `cases_details.md` — кто куда получил диапазоны и память;
- `*.plan.json` — полные планы с `worker_args` и `env`.

## Что сгенерировано

- `gemma_homogeneous_s1` — 15×8 GiB, один поток, минимум latency.
- `gemma_homogeneous_s4`, `s7` — больше сессий/реплик; `s8` уже не помещается.
- `gemma_1fault_s1` — все 15 recovery-планов.
- `gemma_min_utilization_90`, `..._s7` — жёсткое требование 90% памяти
  (под текущим профилем невыполнимо).
- `hetero_vram` — разная VRAM и разные GPU.
- `hetero_gpu_speed` — одинаковая VRAM, разная скорость GPU.
- `uneven_layers` — модель с тяжёлыми и лёгкими слоями.
- `network_topology` — две группы с разной RTT; входной порядок перемешивает
  группы, планировщик должен порядок перестроить.
- `tied_embed_head_on_edge` — связанные embed/head выгодно положить на первый
  узел.
- `qwen3_0.6b_gtx1660s.profile.json` — реально собранный профиль для текущей
  WSL-машины; можно передать в `plan.py`.

## Локальный замер fast-path

На текущей WSL-машине (GTX 1660 SUPER 6 GiB, Qwen3-0.6B) проверил
fast-path с row engine и `fast-only`:

| width | clients | aggregate tok/s |
|---:|---:|---:|
| 1 | 1 | 34.1–34.2 |
| 4 | 4 | 60.4–60.9 |
| 8 | 8 | 89.8–92.1 |
| 16 | 16 | 130.6 |
| 32 | 32 | 132.3 |

Подробности: [benchmarks/wsl_gtx1660s_qwen3_0.6b.md](benchmarks/wsl_gtx1660s_qwen3_0.6b.md).
Это одна карта и модель 0.6B, а не 15-узловой Gemma-прогон.

Повторный sweep через `scripts/run_fast_path.sh` (64 токена, `--no-check`,
rows=clients) на той же карте: rows 1/2/4/8/16/32 дали aggregate
32.5/32.8/59.1/91.0/131.4/136.1 tok/s, а per-client 35.3/17.1/15.2/11.7/8.3/4.3.
То есть на 1660S максимум aggregate — width 32, но практический баланс — 8–16.

Без fast-path флагов (обычный RPC-путь, B=32) получилось 45.2 tok/s с
CPU-клиентом и до 156.8 tok/s с GPU-клиентом. Fast-path выигрывает на одном
потоке (34.1 против 2.78/9.51 tok/s при B=1), но на агрегате в этой старой
конфигурации обычный batch-путь не хуже.

## Ограничения и связь с текущим BloomBee

- Планировщик сам не собирает профиль и не запускает воркеры: сбор — `collect.py`,
  планирование — `plan.py`. Это намеренно разные CLI.
- Скорость слоёв берётся из профиля. При `--calibrate-speed auto` это замер
  fast-chain; без калибровки/при её сбое — roofline с предупреждением.
- Инструменты не меняют рантайм BloomBee и на момент проверки работали с main
  `328917b` (fast-only, decode-chain, dashboard). Они лежат отдельным инструментом
  в `tools/layer_planner`, а не внутри пакета `bloombee`.
- `scripts/run_fast_path.sh` — канонический одноузловой запуск. Для профилировщика
  можно передать тот же образ/кэш через `--docker-image`, `--model-cache-mount`,
  `--worker-model`; дефолты у него отдельные.
- Dashboard сейчас использует обычный RPC-путь (`generate` по одному токену), а не
  decode-chain; его `decode_tokens_per_s` нельзя напрямую сравнивать с нашим
  chain-профилем.
- Для 15-узловой Gemma row engine остаётся отключён: он требует single-node span с
  embed+head. Планировщик это учитывает (только реплики/сессии), но отдельную
  модель row-batching для одного узла не строит.
- Порядок узлов: точный перебор для `N <= exhaustive_order_limit` при достаточном
  бюджете, иначе стартовые порядки + локальный поиск свопами.
- Throughput — идеализированная оценка `min(S/L, 1/T_max, network_capacity)`;
  очередь, admission и реальный шум не моделируются.
- RTT и полоса между узлами заданы матрицей; без записей используется default.
- 1-fault не перестраивает рантайм и не моделирует RTO.
- Многомашинный SSH-сбор профиля реализован, но на этой машине проверен только
  local/loopback: здесь один GPU.
