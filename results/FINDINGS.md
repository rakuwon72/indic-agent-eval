# Findings

Hard tier, 24 tasks × 3 languages × 2 models = **144 runs, 0 API errors**.

Models: `sarvam-105b` (Sarvam AI's flagship) and `gemma4` (open-weight, served
by Sarvam's Token Factory). Both reached through LiteLLM against Sarvam's
OpenAI-compatible endpoint, `temperature=0`, one sample per cell.

Every claim below is reproducible from `hard_runs.jsonl` and
`hard_gemma.jsonl` with `make report`. No number here was typed by hand.

---

## 1. The result that holds up

| | English | Hindi (Devanagari) | Hinglish (romanised) |
| --- | ---: | ---: | ---: |
| `sarvam-105b` | 100.0% | 91.7% | 91.7% |
| `gemma4` | 100.0% | 91.7% | 75.0% |

**Tool selection and schema validity were 100% everywhere, for both models, in
all three languages.** So were turn-cap loops (none) and no-call rates (none).
The models always knew which tool to call and always produced structurally
valid arguments.

Every failure was a **wrong value inside a correct call**.

Pooled across both models, English produced **0 failures in 48 runs** and the
two Hindi variants produced **12 in 96** (Fisher exact, two-tailed,
**p = 0.0087**). That is the one claim in this report with statistical support
at this sample size.

## 2. Every failure, in one table

| # | Task | Model | Lang | Field | Expected | Returned | Error |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| 1 | `clock_paune_6` | gemma4 | hi | `slot.time` | 17:45 | **18:45** | +1 h |
| 2 | `clock_dhai` | gemma4 | hi-latn | `slot.time` | 14:30 | **15:00** | +30 m |
| 3 | `clock_sawa` | gemma4 | hi-latn | `slot.time` | 09:15 | **09:00** | −15 m |
| 4 | `clock_bajne_mein` | gemma4 | hi-latn | `slot.time` | 09:50 | **10:10** | +20 m |
| 5 | `clock_bajne_mein` | sarvam-105b | hi | `slot.time` | 09:50 | **10:10** | +20 m |
| 6 | `clock_bajne_mein` | sarvam-105b | hi-latn | `slot.time` | 09:50 | **10:10** | +20 m |
| 7 | `disc_self_correction` | sarvam-105b | hi | `slot.time` | 15:45 | **16:45** | +1 h |
| 8 | `disc_urdu_register` | gemma4 | hi-latn | `slot.time` | 17:15 | **17:30** | +15 m |
| 9 | `num_unyasi` | gemma4 | hi-latn | `principal` | 79,000 | **89,000** | +10,000 |
| 10 | `num_navasi` | gemma4 | hi | `patient.age` | 89 | **90** | +1 |
| 11 | `num_navasi` | gemma4 | hi-latn | `patient.age` | 89 | **90** | +1 |
| 12 | `num_navasi` | sarvam-105b | hi-latn | `patient.age` | 89 | **90** | +1 |

**All twelve are numeric offset errors.** In every case the service, date,
patient name, age and every other field were correct. One number was wrong.

## 3. The errors have a direction

**Eleven of twelve errors move away from the true value and toward the unit
that was spoken aloud** (binomial, one-tailed, **p = 0.0032**).

Hindi states these quantities relative to the *next* unit:

- `पौने छह` is "a quarter less than six" → 17:45. gemma4 returned **18:45**: it
  anchored on *six* and added.
- `दस बजने में दस मिनट` is "ten minutes before ten" → 09:50. Both models
  returned **10:10**: anchored on *ten*, added instead of subtracting.
- `ढाई` is 2.5 → 14:30. gemma4 returned **15:00**: rounded up to the next hour.
- `नवासी` is 89, sitting just under नब्बे (90). Three of four model-language
  cells returned **90**.
- `उन्यासी` is 79 (eighty minus one). gemma4 returned **89,000** — it did not
  just round, it landed on a different irregular numeral.

The single downward error (`सवा नौ` → 09:00) is the same failure in reverse:
the quarter was dropped and the bare anchor returned.

A plausible reading, not established by this data: these constructions require
computing an offset *from* a named anchor, and the models recover the anchor
and lose the offset. Confirming that would need many more tasks per
construction.

## 4. A dissociation worth chasing

The same fraction words behave differently depending on what they quantify:

| Fraction words applied to | Failures |
| --- | ---: |
| Money (`डेढ़ लाख`, `सवा दो लाख`, `पौने दो लाख`, `ढाई हज़ार`, `आधा लाख`, `सवा करोड़`) | **0 / 24** |
| The clock (`पौने चार`, `पौने छह`, `डेढ़`, `ढाई`, `सवा`, `साढ़े`) | **3 / 24** |

`सवा दो लाख` → 225000 was correct in every cell. `सवा नौ बजे` → 09:15 was not.
`पौने दो लाख` → 175000 was correct everywhere. `पौने छह बजे` → 17:45 was not.

Money is multiplication. The clock is base-60 with an implicit AM/PM. The
suggestion is that the quantity word is understood and the *time arithmetic*
is what breaks — but at **p = 0.234** this is an observation to test, not a
result. It is the single most interesting thing here and the sample is too
small to support it.

## 5. Model comparison — and why it does not hold up yet

gemma4 failed 8 times, sarvam-105b 4. The whole difference sits in romanised
Hinglish: **6 failures vs 2**, a 17-point gap.

**This is not statistically significant** (Fisher exact, **p = 0.245**).
Detecting a gap of this size at 80% power needs roughly **37 tasks per arm**;
there are 24. The honest statement is that sarvam-105b failed fewer Hinglish
tasks in this run and the difference could be chance.

What *is* visible is a difference in shape. sarvam-105b degrades symmetrically
(2 hi, 2 hi-latn) — script made no difference to it. gemma4 degrades
asymmetrically (2 hi, 6 hi-latn) — it handled Devanagari and stumbled when the
same Hindi arrived in Latin letters. Both models share failures on exactly two
tasks: `bajne_mein` and `navasi`.

## 6. What did not fail

Reported because null results are results:

- **Every money task but one.** Lakh and crore scale words, `आधा`, Devanagari
  digits (`१२९५१`), `उनतालीस` (39,000) — all correct in every cell.
- **Code-mixing.** `मेरा डेढ़ लाख का लोन है, रेट 13.5 परसेंट, टेन्योर 30 मंथ्स`
  — English loanwords in Devanagari — passed everywhere.
- **The honorific.** `अनिल शर्मा जी` never leaked जी into the name field.
- **The decoy.** A competing time (`दोपहर दो बजे से खाली हैं`) was correctly
  ignored by both models in both scripts.
- **Urdu register.** `तारीख़ / वक़्त / मुआयना / बरस` caused no comprehension
  failure; the one failure on that task was a `सवा` arithmetic error.
- **Self-correction, mostly.** Both models took the corrected value rather than
  the first. sarvam-105b then computed `पौने चार` as 16:45 — while the same
  phrase *without* a preceding decoy was correct (`clock_paune_4` passed in
  every cell). Suggestive of context interference; one observation.

## 7. Why this is not visible in English

Each task is the same request in three forms: English with no idiom, Devanagari
with the idiom, and romanised Hinglish with the idiom. English was perfect in
all 48 runs.

A benchmark that translates English ground truth into Hindi would not surface
any of this, because the translation would render `3:45 pm` as `3:45`, not as
`पौने चार`. The constructions that break these models are exactly the ones a
translated benchmark removes.

## 8. Limitations

- **24 tasks per arm.** Only the English-vs-Hindi result clears significance.
  Everything else is an observation; ~37 tasks per arm would settle the
  model comparison.
- **One sample per cell, `temperature=0`.** No variance estimate. Re-running
  with n>1 would show whether these failures are stable or occasional.
- **The Hindi and Hinglish prompts are one native speaker's phrasing.**
  Hinglish has no standard orthography.
- **Two models.** Both reached through one provider.
- **Fake tools.** This measures whether a correct call can be formed, not
  behaviour against a real API.
- **An earlier run of this harness produced a confident, wrong result twice** —
  once from rate limiting scored as model failure, once from ground truth that
  demanded Latin script the schema never asked for. Both are documented in the
  README. Treat the numbers here as what survived two rounds of that.

## 9. Reproducing

```bash
make verify-hard   # pipeline check, mock model, no API key
make run-hard      # sarvam-105b, 72 runs
make run-hard-compare
make report        # regenerates the per-task tables from saved transcripts
```

Transcripts for every run in this report are committed alongside it.
