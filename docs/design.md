# Design: a scalable multilingual ASR dataset curation pipeline

## The problem

We start with several thousand hours of unlabelled conversations in several languages, with regional accents,
background noise, overlapping speakers and uneven recording quality. We need a labelled dataset good enough to train
multilingual speech recognition.

Transcribing the audio is the easy part. The hard part is knowing which automatic transcripts to trust, because a
speech recognition system does not reliably say when it is wrong.

**The approach:** two independent systems transcribe every clip, and their agreement is the evidence that a transcript
can be trusted. Disagreements go through steps of rising cost: a third system votes, then a model listens to the
audio, then the clip is flagged for a human check. Uncertain clips are labelled as uncertain, never passed off as good.

```
recordings
  → 1 prepare       check files, separate stereo speakers, convert to 16 kHz mono
  → 2 transcribe    speakers, language, Transcript A                  (Sarvam)
  → 3 segment       single-speaker clips of 1 to 20 seconds
  → 4 transcribe    Transcript B and a second language label          (Gnani)
  → 5 measure       agreement and quality signals
  → 6 decide        accept, reject or flag                            (Whisper votes, Gemini judges)
  → 7 export        clips, transcripts, metadata, report
```

## 1. Segmenting long recordings with multiple speakers

- **Use separate channels when they exist.** Call recordings often have one speaker per channel. If the two channels
  differ in both waveform and loudness pattern, each is treated as one speaker. This is more reliable than separating
  voices by sound, and it removes overlap.
- **Otherwise, detect the speakers.** Speaker diarization runs on the full recording, where there is enough speech to
  tell voices apart.
- **Build clips of 1 to 20 seconds.** Turns by the same speaker less than 0.5 seconds apart are merged. Long turns are
  split at sentence ends or pauses between words, so words are not cut in half.
- **Handle overlap explicitly.** An overlap under 0.3 seconds at the edge of a turn is cut from both the audio and the
  text. A longer one is flagged. A clip with another speaker over more than 20% of it is rejected, or flagged for a
  human check if both transcripts agree.
- **Add up to 0.2 seconds of padding,** but never into another speaker's turn.

**Trade-off:** longer clips give the models more context, while shorter ones are more likely to hold one speaker. The
20-second limit suits common ASR training setups. Replies under 1 second, such as "हाँ", are rejected because they
are too short to validate well. They stay in the manifest, so they can be recovered later.

## 2. Identifying language, including short turns

Each clip gets labels from independent sources:

- **The whole recording** is labelled first, which gives short turns the context of the conversation around them.
- **Each clip** is then labelled alone by the second system, which can catch a change of language.
- **If they differ,** the clip cannot be accepted automatically. A third system must match one of the two labels, or
  the judge must settle the clip.

**Short turns are the hardest case,** because a second of speech carries little evidence. A detector working on the
clip alone often guesses wrong, so its label is never trusted by itself. It either confirms the recording's label or
triggers another check.

**Mixed languages** are common in Indian conversations. If more than 20% of a clip's words are in another script, it
is labelled as mixed, for example `hi-en`. Hindi and Urdu count as a match, since systems label the same speech
either way.

## 3. Generating transcripts

| Transcript | System | Why it was chosen |
|---|---|---|
| A | Sarvam Saaras v4 | Gives speakers, language and word times together, and covers 22 Indian languages |
| B | Gnani Prisma v3.0 | Built for Indian telephone speech and independent of A |
| C | Whisper large-v3 | A third, separately built system, used only for disputed clips |

**Independence matters more than individual accuracy.** Two versions of the same model make the same mistakes, so
their agreement proves little.

Systems A and B are asked for exact wording. Otherwise one may write "12345" while the other spells the number out,
and two correct transcripts look like a disagreement.

## 4. Deciding whether a transcript is accurate enough

A transcript is accepted automatically only if all of these hold:

- The character error rate (CER) between A and B is 0.10 or less.
- Both systems give the same language.
- No quality warning is raised (section 5).

**Why CER.** Many words in Indian languages have more than one accepted spelling. Word error rate counts a small
spelling difference as a whole wrong word. Measures based on shared words ignore word order.

**Text is normalized before comparing.** Case, punctuation and spacing are ignored. If the two texts use different
scripts, both are converted to Latin letters. Punctuation is removed by Unicode category, because common text filters
also delete Indian vowel signs.

**Trade-off:** a strict limit loses some correct clips, while a loose one lets errors into training. This design
prefers to lose clips, because a wrong label teaches the model something false. The limit is one setting in
`config.yaml`. With labelled clips in each language, `scripts/calibrate.py` can tune it.

## 5. Finding incorrect, incomplete or hallucinated transcripts

| Problem | Signal |
|---|---|
| Incorrect text | High CER between systems, or different languages detected |
| Incomplete text | Words cover under 60% of the detected speech, or the speaking rate is unusually low |
| Invented text | Text where there is almost no speech, or an unusually high speaking rate |
| Looping text | The same three words repeated three or more times |
| Translated or romanized text | Under 20% of words in the script expected for the language |
| Unusable audio | Low signal-to-noise ratio, clipping or heavy overlap |

Speaking rate is compared with the median for that language, because normal rates differ between languages.

**Two rules avoid rejecting good speech.** People really do repeat themselves, as in "हाँ हाँ हाँ", so a repetition
that both systems heard is only a warning. Mixed-language speech contains many words in another script, so the script
check only fires when the expected script is nearly absent.

## 6. When validation signals disagree

No single signal decides. They are checked in this order, and the first match wins:

| Step | Situation | Result |
|---|---|---|
| 1 | Serious fault, such as text on silence, looping or heavy overlap | Reject |
| | Only fault is heavy noise, or heavy overlap with both transcripts agreeing | Flag for a human check |
| 2 | A and B agree, with no warnings | Accept |
| 3 | At most one warning, Whisper matches A or B, and two language labels match | Accept the matching text |
| 4 | CER above 0.40 and Whisper has low confidence | Flag for a human check |
| 5 | Anything else | Gemini listens and judges |
| 6 | The judge is unsure, unavailable, hears several speakers or rewrites too much | Flag for a human check |
| | The clip has detected overlap and the judge is known to miss second speakers | Flag for a human check |

- **The judge must hear the audio.** A text-only model would prefer the most fluent transcript, and hallucinated text
  is often fluent.
- **The judge cannot invent a transcript.** A correction is accepted only within a CER of 0.15 of an existing one.
- **A failed check never counts as a pass.** If a service is unavailable, the clip is flagged.

**The order keeps costs down.** Cheap checks settle most clips, so the most expensive model hears only the rest.

## 7. Metadata kept for each segment

| Group | Fields | Why it is kept |
|---|---|---|
| Source | File name, file hash, start and end times | Trace a clip back to its recording |
| Audio | Duration, sampling rate, channels, signal-to-noise ratio, clipping, overlap | Filter by audio quality |
| Speaker | Speaker ID and how it was found | Balance speakers, and keep one speaker out of both train and test |
| Language | Final label, each system's label, whether they agree, mixed-language flag | Balance languages and study label errors |
| Text | Final transcript, every candidate and which one was used | Change the rules later without transcribing again |
| Quality | CER, confidence, speaking rate, coverage, warnings and an overall score | Filter more or less strictly |
| Judge | `judge_review_required` and `judge_result` | Show which clips needed the judge and what it said |
| Decision | Status, reasons and the `needs_review` flag | Explain every outcome |
| Provenance | Pipeline version, model names and processing time | Reproduce the dataset |

## How the output meets the deliverables

| Deliverable | Where it is |
|---|---|
| Single-channel, speaker-wise audio | `clips/<language>/`, 16 kHz mono 16-bit WAV |
| Validated transcripts | `train.jsonl`, accepted clips only |
| Language | `language` for every clip, plus each system's own label |
| Metadata | `manifest.jsonl`, one row per clip, including rejected ones |
| Confidence-based filtering and human-review flags | `status`, `quality_score`, `needs_review` and `reject_reasons` |

## Scalable, reproducible and reliable

### Scaling to thousands of hours

The sample produced about 470 clips per hour of audio, and about 31% of those transcribed needed the judge. At 3,000
hours, that is roughly 1.4 million clips and over 400,000 judge calls. One worker transcribing one clip per second
would need about 16 days for Transcript B alone, so the work has to run in parallel.

| Part | In this version | At full scale |
|---|---|---|
| Speakers and Transcript A | Sarvam API | Higher API limits, or self-hosted pyannote and IndicConformer |
| Transcripts B and C | Gnani and Groq APIs | Higher API limits, or self-hosted models on GPUs |
| Judge | Gemini API | A self-hosted audio model, on disputed clips only |
| Processing | One process | Many recordings in parallel, using Ray or Prefect |
| Metadata | JSONL files | Parquet, split by language |

Recordings are independent of each other and each service sits behind a small client, so these parts can change without
changing the decision rules. The main exception is the normal speaking rate per language, which needs a pass over all
clips.

### Reproducible

- Every model response is saved, so a rerun with the same saved responses and settings gives the same decisions.
- Clip IDs are built from the source file, speaker and start time.
- All thresholds and model names are in `config.yaml`, and each run saves a copy with its output.

### Reliable

- An interrupted run continues from its saved responses.
- Responses are checked before use. Malformed ones are retried, then treated as failures.
- Nothing is dropped silently: rejected clips stay in the manifest with their reasons.
- Automated tests cover the rules, the service clients and a full run with simulated services.

## Results on the sample

The sample has 82 files (330 minutes). Five are stereo with one speaker per channel, which makes 87 recordings
(397 minutes). To limit API use, 75 of them were processed (about 150 minutes), shortest first. `dataset/report.md`
lists the other 12.

| Status | Clips | Minutes |
|---|---|---|
| Accepted | 762 | 67.2 |
| Needs human check | 224 | 31.3 |
| Rejected | 601 | 16.8 |

Most accepted clips are Gujarati (264), Tamil (246) or Bengali (224).

| How it was accepted | Clips |
|---|---|
| The two main systems agreed | 570 |
| The judge settled it | 190 |
| Whisper's vote settled it | 2 |

| Language | Clips compared | Share with CER of 0.10 or less |
|---|---|---|
| Bengali | 225 | 93% |
| Tamil | 465 | 56% |
| Gujarati | 450 | 56% |
| Kannada | 12 | 92% |
| Hindi | 10 | 100% |

**A lighter judge model was used for most disputed clips, and its checking was lenient.** Gemini Helium judged 36 clips
before reaching its daily request limit. The lighter Gemini 3.5 Flash-Lite judged the other 322.

| Judge | Clips | Accepted | Needs human check | Rejected |
|---|---|---|---|---|
| Gemini Helium | 36 | 22 | 14 | 0 |
| Gemini 3.5 Flash-Lite | 322 | 168 | 153 | 1 |

- Flash-Lite approved 313 of its 322 clips. The overlap rule below then kept 145 of those flagged.
- On the 36 clips both models judged, Flash-Lite approved all of them and gave the same verdict on 18.
- Helium heard several speakers in 9 of those clips. Flash-Lite noticed none.
- Flash-Lite also spot-checked 29 clips the two systems agreed on and disputed none. With such a lenient judge, that is
  weak evidence of accuracy.

**Overlap rule.** Each clip should hold one speaker, and Flash-Lite never reported a second one. So if overlap was
detected in a clip, Flash-Lite's approval is recorded but the clip stays `needs_review`, with the reason
`overlap_not_checked`. 8 accepted clips still have some detected overlap: 6 approved by Helium and 2 by Whisper's vote.

`judge_result` names the model for every judged clip, so clips accepted by Flash-Lite can be filtered out or checked
first. A production run should use a stronger judge and compare it with human labels.

## Limitations

- **Shared mistakes.** If both systems make the same error, the clip is accepted. Only a human check can reveal how
  often that happens.
- **Accuracy was not measured.** That needs people who speak each language to label a sample.
- **Easy clips are favoured.** Accents, noise and mixed languages cause disagreement, so accepted clips lean towards
  speech that current systems already handle. Flagged clips are the most valuable ones for people to check.
- **Circularity.** If this data trains a Gnani model, an earlier Gnani model helped select it. Improvement should be
  measured on a separate test set labelled by people.
- **The noise estimate is rough.** It compares the loudest and quietest moments in a clip. Half of the sample scored
  above 55 dB, which is implausibly clean, so it probably misses steady background noise.
- **Unreported overlap.** If speaker detection misses an overlap, only a transcript disagreement or the judge can
  catch it.
- **Speakers are not linked across recordings,** so training and test data should be split by recording.
- **Privacy and terms.** Audio goes to outside services. Before using real customer calls, check consent, data
  handling, and whether each provider allows its output to train another model.
