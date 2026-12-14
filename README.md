# indic-agent-eval

**Does LLM tool calling get worse when the user stops writing in English?**

Agent frameworks are built and benchmarked almost entirely in English. Indian
products are not used in English. Somewhere between those two facts there is
either a problem or there isn't, and as far as I can tell nobody has published
the measurement.

This is a small harness that measures it. Same task, same tools, same expected
tool call — asked three ways:

| | |
| --- | --- |
| `en` | English |
| `hi` | Hindi, Devanagari |
| `hi_latn` | Hinglish, romanised Hindi mixed with English, as people actually type |

Thirty tasks across six tools, so ninety prompts per model.

Models are called through [LiteLLM](https://docs.litellm.ai/), which has a
built-in `sarvam/` provider, so the default run compares
[Sarvam-105B](https://docs.sarvam.ai/) against the open-weight models served on
the same endpoint (`glm5.3`, `gemma4`) using a single API key.

## What gets measured

Per run:

| Metric | Meaning |
| --- | --- |
| **Tool selected** | the first tool called was the right one |
| **Args correct** | every expected argument present and equal, nested ones included |
| **Schema valid** | arguments validate against the tool's JSON Schema |
| **Error recovery** | after an injected retryable failure, the model retried and succeeded |
| **Hit turn cap** | the run never settled — the agent-loop failure mode that costs real money |
| **No tool call** | the model answered in prose when it should have called a tool |

Results are also broken out by **argument shape**. Two of the six tools take
nested objects (`search_scheme` takes a `filters` object; `book_appointment`
takes both `slot` and `patient`). Nested arguments are where tool calling tends
to come apart, and a model can look fine on flat arguments while failing badly
one level down.

## The tools

Chosen so the argument shapes vary, and so the content is Indian rather than
the usual `get_weather(San Francisco)`:

| Tool | Argument shape |
| --- | --- |
| `get_train_status` | two flat strings, one a date |
| `convert_currency` | number + two enums |
| `calculate_emi` | three numbers, precision matters |
| `search_scheme` | string + **nested** `filters` object |
| `book_appointment` | enum + **two nested** objects (`slot`, `patient`) |
| `get_air_quality` | string + enum; **fails on first call** in every run |

All six are deterministic local fakes. Nothing here hits a real service, so a
run costs exactly one model call per turn and results are reproducible.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your key in it
```

Get a key from [indus.sarvam.ai](https://indus.sarvam.ai/key-management).

```bash
make verify     # full pipeline against a mock model — no key, no credits
make run        # sarvam-105b vs glm5.3 vs gemma4, 270 calls
make score      # re-score existing runs without re-calling the API
```

`make verify` exists so you can confirm the harness works before spending
anything. The mock answers from the task file and degrades itself on purpose —
more mistakes in Hindi than English, more on nested arguments, and it
sometimes gives up after the injected error — so every branch of the runner and
the scorer fires.

### Rate limits

Sarvam's free plan allows 60 requests per minute and penalises bursts, so an
unpaced run collects 429s that land in the results as if they were model
failures. The harness paces itself to 40 req/min by default and retries 429s
with exponential backoff, honouring `Retry-After` when it is given.

If you still see rate-limit errors, slow it down:

```bash
python -m eval.cli run --models sarvam/sarvam-105b --rpm 20 --workers 2
```

Any run that ends in an API error is counted and reported separately, and the
report refuses to let you read past it. **A failed call is not a model result.**

### If LiteLLM rejects the model

Older LiteLLM builds have no built-in `sarvam/` provider and fail with a
`Provider List:` error. The harness does not depend on that provider: it
routes `sarvam/<id>` through LiteLLM's generic OpenAI provider against
Sarvam's OpenAI-compatible endpoint, so any version works.

`sarvam-105b` goes to `/v1` and the open-weight models to `/v2`. Override with:

```bash
python -m eval.cli run --models sarvam/sarvam-105b --api-base https://api.sarvam.ai/v2
```

Use `--limit N` to run only the first N tasks while you are checking setup.

Sarvam-105B has a hybrid thinking mode. To test whether reasoning helps tool
calling in Hindi:

```bash
make run-thinking
```

Runs are written to `results/runs.jsonl` as full transcripts, and scoring is a
pure function over that file. You can re-score without re-running.

## Results

**Full analysis: [`results/FINDINGS.md`](results/FINDINGS.md).**

Base tier, 3 models, 270 runs: no cross-lingual gap at all. 100% tool
selection, argument accuracy and schema validity in all three languages. The
tasks were too easy.

Hard tier, 2 models, 144 runs, 0 API errors:

| | English | Hindi | Hinglish |
| --- | ---: | ---: | ---: |
| `sarvam-105b` | 100.0% | 91.7% | 91.7% |
| `gemma4` | 100.0% | 91.7% | 75.0% |

Tool selection and schema validity stayed at **100% everywhere**. Every
failure was a wrong *value* inside a structurally correct call, and **all
twelve were numeric offset errors** — 11 of 12 moving toward the unit spoken
aloud rather than away from it (p = 0.0032).

`दस बजने में दस मिनट` means 09:50. Both models returned **10:10**.
`नवासी` is 89. Three of four cells returned **90**.
`पौने छह` is 17:45. gemma4 returned **18:45**.

English produced 0 failures in 48 runs against 12 in 96 for the two Hindi
variants (p = 0.0087). The 17-point Hinglish gap between the two models is
**not** significant at this sample size (p = 0.245) and is reported as an
observation, not a result.

Transcripts for every run are committed alongside the tables, so any claim
can be checked against the raw data.

## Hard tier

The base tier found no cross-lingual gap: every model scored 100% in all
three languages. That says the tasks were easy, not that the models are
safe. `data/tasks_hard.yaml` targets constructions that Indic NLP tooling is
documented to get wrong, across six axes:

| Axis | Example | Why |
| --- | --- | --- |
| Subtractive clock | पौने चार = 3:45 | names the **next** hour, not the one spoken |
| Irregular halves | डेढ़ 1.5, ढाई 2.5 | never साढ़े एक / साढ़े दो |
| Additive clock | तीन बजकर बीस = 3:20 | and दस बजने में दस = 9:50, subtractive again |
| Money fractions | सवा दो लाख = 225000 | same words, scale words multiply the error |
| Irregular numerals | उन्यासी 79, नवासी 89 | उन्यासी is 80−1; नवासी is the non-subtractive control |
| Discourse | self-correction, decoys, code-mix, honorifics, Urdu register | the sentence is doing something besides stating a value |

Each task appears in English (no idiom), Devanagari (idiom + script) and
romanised Hinglish (idiom, Latin script), so a failure in Hinglish implicates
the idiom and a failure only in Devanagari implicates the script.

```bash
make verify-hard        # free, mock model
make run-hard           # sarvam-105b, 72 runs
make run-hard-compare   # gemma4, same tasks
```

### Reading the results

```bash
make report     # per-task pass/fail grid plus every mismatched argument
```

`compare` works over saved transcripts, so the failure report costs nothing
to regenerate and anyone can audit a claim against the raw runs.

## A scoring bug worth knowing about

The first clean run showed Hindi argument accuracy at 80% for two of three
models, against 100% for English and Hinglish. It looked like a real
cross-lingual gap.

It was not. Every failure was the same thing: given `राहुल वर्मा` in the
prompt, models put `राहुल वर्मा` in the `patient.name` field, and the
expectation said `Rahul Verma`. Nothing in the tool schema asks for Latin
script. The models were right and the benchmark was wrong.

Two things follow, and both are more interesting than the gap would have been:

1. **Cross-lingual evals manufacture phantom degradation** when ground truth
   is written in English and the comparison is exact. Expectations now use
   `any_of` for values with more than one legitimate form.
2. **A single example in a parameter description decides the output script.**
   `search_scheme.filters.state` is described as *"Full state name, e.g.
   'Rajasthan'"* and every model returned Latin in every language.
   `patient.name` has no description, and models mirrored the user's script.
   If a tool needs a particular script, the schema has to say so.

Because scoring is a pure function over saved transcripts, correcting this
cost nothing — the same runs were re-scored with `--tasks`, no new API calls.

## Limitations

Worth being straight about, since the whole point is to produce an honest
measurement:

- **Thirty tasks is small.** Differences under roughly ten points are noise at
  this sample size. It is enough to spot a real gap, not enough to rank models
  that are close.
- **The Hindi and Hinglish prompts are mine**, written to be natural rather than
  translated literally. Another writer would produce a slightly different set.
  Hinglish especially has no standard orthography.
- **Argument expectations assume one correct answer.** Tasks are written to
  leave one reasonable interpretation, but free-text arguments such as
  `search_scheme.query` are excluded from scoring for exactly that reason.
- **`temperature=0`, single sample per cell.** No variance estimate. Running
  with `n>1` and reporting spread would be the obvious next step.
- **Tools are fakes.** This measures whether a model can form a correct call,
  not whether it can cope with a real API's edge cases.

## Layout

```
eval/tools.py     tool schemas + deterministic fake implementations
eval/tasks.py     task loading and validation
eval/runner.py    the agent loop; records full transcripts
eval/scoring.py   metrics, pure functions over transcripts
eval/report.py    markdown tables
eval/mock.py      self-degrading fake model for `make verify`
data/tasks.yaml   30 tasks x 3 languages
```

## Licence

MIT.
