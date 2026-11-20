# Реальный training path: Qwen через Adaption

## Background

До этого этапа проект измерял, что Qwen может или не может сделать в окружении, но базовые веса модели не менялись. Это полезно для проверки протоколов, однако само по себе остаётся экспериментальным harness. Платформа Adaption действительно поддерживает загрузку собственного датасета и AutoScientist SFT; прежнее утверждение об обратном было ошибочным.

Этот этап вводит именно изменение весов: наблюдаемая история и допустимые действия превращаются в prompt/completion rows, датасет принимается Adaption, затем явная Qwen-модель проходит ограниченный instruction-training run. Датасет не содержит скрытого состояния миров.

> **Ограничение:** обучение на экспертных траекториях — это adaptation/имитация поведения, а не AGI. Валидный результат здесь — измеримый перенос и/или отрицательный результат против baselines, не красивое название.

Источники API: [Adaption AutoScientist overview](https://docs.adaptionlabs.ai/autoscientist/overview/), [running AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/), [raw dataset upload](https://docs.adaptionlabs.ai/autoscientist/run-on-non-adapted-data/), [training models](https://docs.adaptionlabs.ai/api/python/resources/training_models/).

## Intuition

В каждом training row агент видит только публичный task graph:

```text
observation = {tasks, completed flags, prerequisites, allowed actions}
completion  = {"name": "perform", "argument": "task-3|packet"}
```

Эксперт выбирает минимальный доступный узел графа. Он не обращается к `_audit_hidden_state`, не видит seed и не получает reward. Мы обучаем Qwen воспроизводить контракт выбора действия, а затем проверяем held-out протоколы и новые семантики.

Почему это важнее очередного prompt-controller: если после дообучения нет выигрыша на несамовыбранных семействах, значит изменение весов не создало общей способности. Если выигрыш есть только на тех же шаблонах, это обычная узкая адаптация.

## Code

- `evals/adaption_sft_dataset.py` создаёт 1 700 строк из двух процедурных train-семейств: обычные DAG и семантически типизированные DAG.
- `scripts/adaption_train_qwen.py` реализует официальный SDK flow: `upload_file(..., processing_mode="raw")`, ожидание обработки, `autoscientist.create(...)`, bounded `max_iterations=1`, затем ожидание результата и опциональную загрузку checkpoint.
- `evals/live_qwen_adaption_baseline.py` делает bounded pre-training контроль на held-out protocol world через Qwen inference stack. Provider text намеренно не сохраняется.

Минимальный запуск:

```bash
python evals/adaption_sft_dataset.py
ADAPTION_API_KEY=... python scripts/adaption_train_qwen.py \
  --dataset artifacts/adaption_sft_train.csv \
  --model Qwen/Qwen3.5-4B \
  --iterations 1 \
  --download artifacts/qwen35-4b-sft.tgz
```

Ключ передаётся только через окружение. В репозитории нет ключа, raw provider responses или hidden world state. Скачанный checkpoint — adapter, а не полный Qwen base: его model card указывает `togethercomputer/Qwen3.5-4B`, поэтому для post-training inference нужны базовые веса и PEFT-compatible runtime.

## Verification

Фактически выполнено:

1. Установлен официальный `adaption==0.19.0`.
2. Через API проверены доступные Qwen training IDs; найдено шесть, включая `Qwen/Qwen3.5-4B`.
3. Сгенерирован датасет из 1 700 строк; локальная проверка подтвердила CSV с колонками `prompt,completion`.
4. Adaption принял датасет: `row_count=1700`, status `succeeded`.
5. Запущен bounded SFT run: `Qwen/Qwen3.5-4B`, instruction, `max_iterations=1`.
6. До обучения выполнен Qwen inference контроль на 9 held-out cases. В текущем запуске baseline дал `valid_json=0/9` и `exact_target=0/9`; это наблюдение о конкретном output contract, не доказательство общего качества модели.
7. Обучение завершилось успешно: `status=succeeded`, `best_win_rate=0.6523`, `download_available=true`. Скачан 81.6 MB PEFT adapter checkpoint; trainer state содержит `epoch=1`, `global_step=22`. Это platform-reported training metric, а не held-out capability score.

Для честного acceptance необходим следующий парный эксперимент: тот же held-out набор до/после checkpoint, одинаковая температура и token budget, минимум 3 seeds, плюс baselines random/heuristic/fresh-copy. Только совпадение с train-семействами не считается переносом.

## Alternatives

| Подход | Плюсы | Минусы |
|---|---|---|
| **SFT через Adaption (этот этап)** | Меняет веса; воспроизводим; использует реальный training API; можно скачать checkpoint | Имитирует заданного эксперта; риск узкого переноса; требует credit/time |
| **Только prompt/controller** | Дешевле; быстрый цикл; сохраняет исходную модель | Не меняет представление модели; легко перепутать orchestration с обучением; перенос часто исчезает без scaffold |
| **Локальный full fine-tune** | Полный контроль данных и loss; удобно для исследовательских ablations | Требует GPU/infra; отличается от production training path; сложнее честно сравнивать с Qwen stack |

## Suggested people to talk to:

Пока не добавляется: в текущем изменении нет подтверждённой авторской истории по затронутому SDK-коду, которую можно было бы надёжно атрибутировать.

## Quiz

<details><summary>1. Что именно меняется в этом эксперименте?</summary>

A) Только текст system prompt. B) Веса Qwen через instruction SFT. C) Скрытое состояние мира. D) Правила effect boundary.

**Ответ: B.** Остальные варианты либо не меняют веса, либо нарушили бы экспериментальный контракт.
</details>

<details><summary>2. Почему 1 700 строк не доказывают AGI?</summary>

A) Потому что это expert imitation на конечных семействах. B) Потому что CSV всегда плох. C) Потому что SFT не бывает полезен. D) Потому что held-out не нужен.

**Ответ: A.** Нужен перенос на новые семейства, seeds и задачи против ablations.
</details>

<details><summary>3. Что является честным held-out тестом?</summary>

A) Те же seeds, что в train. B) Перемешанные строки train. C) Новая механика/семантика с тем же бюджетом. D) Проверка только loss на train.

**Ответ: C.** Только семейство, не использованное при обучении, проверяет перенос механизма.
</details>

<details><summary>4. Что означает `valid_json=0/9` у baseline?</summary>

A) AGI невозможен. B) Конкретный inference output contract не был выполнен в этом bounded запуске. C) Скрытое состояние протекло. D) SFT уже успешен.

**Ответ: B.** Это ограниченный наблюдаемый факт, который требует диагностировать контракт и повторить парный тест.
</details>

<details><summary>5. Когда можно заявлять capability gain?</summary>

A) После успешного upload. B) После любого `best_win_rate`. C) После paired held-out сравнения с fresh-copy, random, heuristic и ablations на нескольких seeds. D) После красивого JSON.

**Ответ: C.** Training status — инфраструктурный факт; capability claim требует независимой оценки.
</details>

## Post-training gate: why the held-out score is not fabricated

A fail-closed evaluator was added as `evals/local_peft_heldout.py`. It attempts to load the exact base model named by the adapter and attach the PEFT weights; it emits no score if that gate fails. The run was attempted locally and produced `status=blocked`, `calls=0`: the adapter names the provider base `togethercomputer/Qwen3.5-4B`, which is not publicly resolvable from the sandbox, and the sandbox has only 4.2 GiB RAM with no GPU. A public `Qwen/Qwen3.5-4B` repository exists, but substituting it would invalidate the exact-base comparison until weight identity is verified.

Therefore the current evidence boundary is explicit:

- **Confirmed:** Adaption accepted 1,700 rows; Qwen SFT succeeded; platform reported `best_win_rate=0.6523`; PEFT adapter downloaded.
- **Not confirmed:** post-training held-out improvement, transfer, autonomy, or AGI.
- **Required next run:** serve the adapter with its exact base in a compatible Qwen/PEFT runtime, then run identical held-out cases against base, adapter, random and heuristic baselines for at least three seeds.

## Проверка custom-checkpoint inference через Adaption

SDK `0.19.0` и актуальная документация были проверены отдельно. В SDK есть `responses.create(...)` и `models.list(...)`, но нет ресурса `inference_stacks.create`, `checkpoint.deploy` или аналога загрузки собственного adapter-а. `responses.create` принимает hosted model ID либо `stack:<slug>`.

Документация прямо говорит, что inference stacks создаются и управляются в Adaption app; API может только вызывать уже существующий stack. Сам stack сохраняет конфигурацию модели, tools, datasets и memory, но публичного пути привязать к нему скачанный AutoScientist PEFT checkpoint не описано. Проверка `models.list()` для предоставленного ключа показала 11 доступных platform/proteus entries и ни одного custom checkpoint ID.

Итог: через текущий SDK самостоятельно зарегистрировать скачанный checkpoint для remote inference нельзя. Реальные варианты:

1. попросить Adaption включить deployment/serving для AutoScientist checkpoint в аккаунте;
2. создать stack в приложении, если UI поддерживает выбор этого checkpoint;
3. запустить adapter локально или на отдельной GPU-машине с точной базовой моделью.

Подмена provider base на похожую публичную Qwen-модель запрещена нашим acceptance contract до проверки идентичности весов.

## Новый stack: фактическая paired-проверка

После создания stack `stack:qwen3-5-397b-2` он появился в `models.list()` и один контрольный `responses.create()` завершился успешно. В ответе Adaption он резолвится как `self-improving-model`, что подтверждает callable endpoint, но само по себе ещё не доказывает, какой checkpoint подключён внутри.

Для оценки использован строгий function-call contract, а не свободный JSON-текст. На одинаковых 9 held-out случаях (`3 seeds × 3 steps`):

| Вариант | Valid calls | Exact target |
|---|---:|---:|
| Новый stack `qwen3-5-397b-2` | 7/9 | **7/9** |
| Frozen Qwen stack `qwen3-5-397b-1` | 8/9 | **8/9** |
| Публичный heuristic (frontier expert) | 9/9 | **9/9** |
| Random public candidate | 9/9 | **0/9** |

Это первый реальный paired результат после появления stack. На этой маленькой выборке новый stack **не превзошёл** frozen baseline: разница `−1/9`. Следовательно, adaptation gain пока не подтверждён; результат следует считать отрицательным/нейтральным, пока не будет расширение до минимум 3 seeds × 3 мира и проверка того, какой checkpoint stack действительно использует.

## Проверка загруженных датасетов и операций Adaptive Data

Проверка аккаунта через официальный SDK/API была выполнена read-only. В аккаунте обнаружено 8 датасетов: 5 со статусом `succeeded` и 3 со статусом `pending`. В частности, `standardized_test_qa` и оба `Invented dataset` пока имеют `row_count=null` и не готовы для AutoScientist. Полный обезличенный inventory сохранён в `artifacts/adaption_dataset_inventory.json`.

Для готовых датасетов были запрошены рекомендации AutoScientist под `Qwen/Qwen3.5-4B`, а также оценки без запуска изменений:

| Датасет | Строки | Qwen LR | Adapt estimate | Augment estimate |
|---|---:|---:|---:|---:|
| `agi-research-public-world-sft-v1` | 1 700 | 5e-5 | 17 credits / 32 min | 18 300 rows / 184 credits |
| `trading_analyst_preferences` | 4 236 | 1e-5 | — | 15 764 rows / 158 credits |
| `trading_analyst_preferences (augmented)` | 31 795 | 1e-5 | 318 credits / 408 min | 22 257 rows / 224 credits |

Оценки не создавали новые датасеты и не резервировали запуск. Для уже подготовленного SFT-датасета адаптация не обязательна: его можно передать в AutoScientist напрямую. Для `Invented dataset` SDK сообщает, что адаптация должна идти через отдельный launch-маршрут; это не означает, что pending-объект уже готов к обучению.

> **Критическая граница:** Adaption обучает новый Qwen checkpoint/adapter через AutoScientist. Это не доказанный механизм загрузки датасета «в старую модель» и не in-place обновление существующего `stack:qwen3-5-397b-*`. Обучение и inference stack следует считать двумя отдельными объектами, пока платформа явно не предоставит deployment/checkpoint binding.

Доступные функции имеют разные контракты: `adapt` улучшает существующие строки, `augment` создаёт новый датасет с дополнительными строками, `expand` расширяет retrieval/translation/localization, а `invent` создаёт новый датасет по taxonomy или prompt. Все они поддерживают estimate-режим, поэтому сначала нужно получить quote, затем явно выбрать датасет, объём и операцию. Это соответствует публичной документации [Adaptive Data overview](https://docs.adaptionlabs.ai/adaptive-data/overview/), [Invent a Dataset](https://docs.adaptionlabs.ai/adaptive-data/invent-a-dataset/) и [Expand Data](https://docs.adaptionlabs.ai/adaptive-data/expand-data/).

### Фактический вывод

Реально проверено, что:

- датасет проекта успешно загружен и пригоден для повторного Qwen SFT;
- платформа видит ещё несколько готовых датасетов, включая пользовательские trading-наборы;
- три новых/pending объекта сейчас нельзя честно объявить готовыми к обучению;
- готовый датасет можно обучить через AutoScientist, но это создаёт отдельный checkpoint, а не меняет старый inference stack;
- estimate-контракт работает и позволяет оценивать стоимость до платной мутации.

Это полезный инфраструктурный результат, но не capability/AGI результат. Следующий экспериментальный шаг — после явного выбора датасета запустить один bounded SFT и сравнить base/adapter/stack на независимом held-out наборе, а не считать статус `succeeded` доказательством улучшения.


### Bounded augmentation: фактический запуск

После estimate был запущен один ограниченный `augment` для `agi-research-public-world-sft-v1`: 100 domain-строк + 100 general-строк. API подтвердил оценку 2 credits и вернул новый dataset `a0347b8a-6818-4d13-9f15-4b6d8b566f60`. После 30 status-проверок (примерно 6 минут) его состояние оставалось `running`, без `row_count` и без финального результата. Поэтому этот объект не передавался в обучение и не учитывается как созданный обучаемый датасет; фактический результат пока **не завершён**.


### Результат расширения и новый SFT run

Повторная проверка API показала, что расширенный датасет `a0347b8a-6818-4d13-9f15-4b6d8b566f60` завершён успешно: **1 900 строк**, прогресс 100%. На нём запущен отдельный bounded AutoScientist run `e4b80ee4-feb4-4c8f-94bd-f071651c7774` с `Qwen/Qwen3.5-4B`, `training_method=instruction` и `max_iterations=1`. API принял запуск (`202`), но на последней проверке run ещё имел статус `running`; `best_win_rate` и checkpoint пока недоступны. Поэтому capability gain после расширения ещё не измерен.


### Диагностика SFT после расширения

Первый bounded AutoScientist run `e4b80ee4-feb4-4c8f-94bd-f071651c7774` завершился `failed`; API не вернул диагностического `error` или `message`. Сравнение с предыдущим успешным скриптом выявило различие в явном `data_format=instruction`. Выполнен ровно один retry `02a44a61-4da1-4c02-adb9-ed2e52dc2b6b` с этим параметром; на последней проверке он всё ещё `running`, `iterations_completed=0`, checkpoint недоступен. Новые параллельные запуски не создаются.


### Проверка качества augmented CSV и mapping

Приватная загрузка результата показала CSV с колонками `original_prompt`, `original_completion`, `enhanced_prompt`, `enhanced_completion`, 1 900 строками, без пустых строк и дубликатов. Это не является capability-оценкой; это только проверка целостности данных. AutoScientist отклонил mapping на `enhanced_*` сообщением, что выбранная колонка отсутствует в серверной схеме, хотя она есть в export. Mapping на `original_prompt/original_completion` был принят, и последний bounded run `480b2316-b608-4d15-947a-b584976e2128` остаётся `running` с `iterations_completed=0`. Новых запусков не создаётся.


### Финал SFT и граница проверки capability

Mapping-aware run `480b2316-b608-4d15-947a-b584976e2128` завершился успешно: `iterations_completed=1`, platform-reported `best_win_rate=0.5714`, `download_available=true`. Adapter скачан; metadata указывает точную базу `togethercomputer/Qwen3.5-4B`, LoRA rank 16 и target modules Q/K/V/O/Gate/Up/Down.

Fail-closed held-out gate был запущен с этой точной базой. Он вернул `status=blocked`, `calls=0`, причина — отсутствует локальный PEFT/Transformers runtime (`ModuleNotFoundError`). Даже если бы runtime был установлен, публичная подмена базы на похожую `Qwen/Qwen3.5-4B` нарушила бы сравнение: provider base не был подтверждён идентичным. Поэтому `best_win_rate=0.5714` остаётся platform training metric; held-out capability improvement, transfer и AGI не подтверждены.


### Расширенный live sweep после загрузки

Чтобы не делать вывод по 9 вызовам, старый и новый stack были проверены на одинаковых 27 held-out шагах (`9 seeds × 3 steps`) со строгим function-call контрактом. Старый `stack:qwen3-5-397b-1`: **21/27 exact**, новый `stack:qwen3-5-397b-2`: **20/27 exact**; valid function calls совпали с exact в обоих случаях. На первых трёх seeds старый stack дал 9/9, поэтому прежняя разница 8/9 против 7/9 объясняется вариативностью bounded live-вызовов, а не доказанным эффектом загрузки. Устойчивого gain после загрузки не обнаружено, а binding dataset→stack API по-прежнему не раскрывает.


### Три повтора после загрузки всех датасетов

Старый stack был проверен ещё тремя независимыми 27-case прогонами после изменения metadata: **25/27**, **22/27**, **23/27** exact, среднее **23.3/27 (86.4%)**. Это примерно соответствует прежнему frozen-результату 8/9 (88.9%) и не даёт устойчивого доказательства улучшения. API metadata подтверждает `status=active` и изменённый `updated_at`, но не возвращает список datasets; поэтому факт загрузки всех наборов в stack остаётся неподтверждённым на уровне binding metadata.


### Фактическая проверка Notion MCP старого stack

Старый `stack:qwen3-5-397b-1` получил bounded-инструкцию создать одну тестовую страницу через подключённый Notion MCP. В ответе API зафиксирован `mcp_call` с именем `notion-create-pages` и статусом `completed`; возвращён page ID `41ebb6f8-fb1d-8194-be62-c0077144f317`. Read-back этой страницы нашим агентом отдельно заблокирован Notion permission check, поэтому содержимое не считается независимо проверенным. Это подтверждает operational MCP access старого stack, но не активирует постоянный self-trigger: draft изменения Custom Agent всё ещё не опубликованы из-за конфликта с существующим status-trigger.

## Свежая live-проверка переноса между доменами

Чтобы проверить не только наличие datasets, а фактическую generalization-способность callable Qwen stack, выполнены два новых bounded-прогона на одном и том же наборе из девяти задач: три `seq<int>`, три `seq<pair<int,int>>` и три текстовые задачи. Для каждой задачи модель должна была предложить typed capability; локальный admission checker скрывал третий пример и проверял выполнение на отдельном входе. Сырые ответы модели не сохранялись.

| Условие | Accepted | Held-out | Execution match | API calls |
| --- | ---: | ---: | ---: | ---: |
| Repair-enabled | 8/9 | 8/9 | 8/9 | 9 |
| No-repair ablation | **9/9** | **9/9** | **9/9** | 9 |

В repair-enabled прогоне один вызов завершился `TimeoutError` на текстовой задаче; остальные восемь прошли без repair. В no-repair абляции все девять задач прошли за один вызов, включая все три текстовых задачи. Это важная отрицательная оговорка: в этом срезе дополнительный repair не дал прироста и даже добавил один недоступный случай. Следовательно, результат поддерживает узкий факт о переносе typed-proposal protocol между тремя доменами, но не подтверждает обучение, самосовершенствование или AGI.

Артефакты: `artifacts/live_qwen_cross_domain_transfer_fresh_20260309.json` и `artifacts/live_qwen_cross_domain_no_repair_fresh_20260309.json`. Это один новый stochastic snapshot на старом stack, а не пять независимых seeds; для Gate B всё ещё нужны disjoint task families, fresh-copy baseline, matched heuristics и повторение на заранее фиксированном числе seeds.

## Пятиseedовый self-goal/recovery прогон

Следующий bounded live-тест расширил существующий evaluator до пяти seeds
(`211, 223, 235, 247, 259`) и двух миров (`mailbox`, `balance`). В каждом
эпизоде Qwen либо сам выбирал goal-contract, либо использовался
seeded-random контракт; после второго шага evaluator вводил disturbance.
Скрытое состояние использовалось только для финального scoring, сырые ответы
не сохранялись.

| Условие | Эпизоды | Доступны | Успех / recovery |
| --- | ---: | ---: | ---: |
| Self-contract | 10 | 8 | **7/8** |
| Random-contract | 10 | 10 | 6/10 |

Все доступные контракты были структурно валидны. Два недоступных self-contract
эпизода завершились `ValueError` при разборе ответа и не засчитываются как
успех. По мирам self-contract дал 3/4 в mailbox и 4/4 в balance; random —
1/5 и 5/5 соответственно. Значит, наблюдается предварительный сигнал
преимущества self-selection, но он зависит от семейства мира и пока не
является доказательством автономной постановки целей или AGI.

Ограничения сохраняются: миры, список целей, vocabulary критериев и schedule
disturbance заданы исследователем; novelty-only и fresh-copy controls в этом
прогоне отсутствуют. Следующая репликация должна отдельно считать invalid
responses, добавить эти controls и удержать одинаковые call/step budgets.

## Recursive world-model snapshot

Отдельно выполнен bounded Qwen-only тест recursive prediction на четырёх
held-out cases для каждого из трёх миров, с horizon=4. После initial public
history модель видела последовательность будущих действий и полный список
вариантов исхода, но не видела промежуточных observations. Сравнение шло с
recursive smoothed-history baseline.

| World | Qwen log-loss | Baseline log-loss | Qwen top-1 | Valid steps | Unavailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relational | **0.7714** | 1.1089 | 0.6875 | 16/16 | 0/4 |
| Protocol | 0.6519 | **0.5778** | 0.6875 | 16/16 | 0/4 |
| Numeric dynamics | 2.0292 | 2.6571 | 0.5000 | 4/16 | 3/4 |

Результат смешанный: Qwen выигрывает relational, проигрывает protocol по
log-loss, а numeric-срез недостаточно доступен для надёжной оценки. Поэтому
persistent world model не подтверждён; это диагностический результат,
который ограничивает AGI-гипотезу, а не поддерживает её.

## Повторная проверка пути checkpoint → inference

После остановки повторяющихся evaluator-прогонов был отдельно проверен
практический путь запуска обученной модели. В изолированное окружение
установлен официальный `adaption==0.19.0`. Его клиент предоставляет только
`autoscientist`, `datasets`, `models`, `responses`, `tools` и
`training_models`; ресурсов `checkpoint.deploy`, `inference_stacks.create`,
`stack.update` или эквивалента нет.

Read-only metadata конкретного успешного run
`480b2316-b608-4d15-947a-b584976e2128` также не содержит deployment ID:
только статус обучения, выбранную training model, hyperparameters, mapping и
флаг доступности download. Проверка нескольких стандартных OpenAPI paths
вернула `404`; это не доказывает отсутствие внутренних сервисов, но не даёт
разрешённого API-контракта для deployment.

Документация AutoScientist описывает скачанный archive как LoRA checkpoint и
показывает его ручную публикацию; archive содержит `adapter_model.safetensors`
и `adapter_config.json`, но не base weights. В нашем archive metadata указывает
base `togethercomputer/Qwen3.5-4B`. Read-only проверка Hugging Face вернула
`401` для этого exact repo, тогда как `Qwen/Qwen3.5-4B` доступен, но является
другим base и не может использоваться для честной оценки. Поэтому подмена
base запрещена.

Итог: самостоятельно включить exact checkpoint в remote stack сейчас нельзя
без platform-side deployment или доступа к exact base weights. Мы не стали
перебирать догадочные model IDs и не запускали платные training/deployment
операции без явного разрешения. Полный обезличенный результат:
`artifacts/adaption_custom_checkpoint_serving_recheck.json`.
