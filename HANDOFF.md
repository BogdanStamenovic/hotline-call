# Handoff: Ears decodes English as English (hotline-call-5b, 2026-11-20)

Asked by hotline-80 on Bogdan's go (Discord 1573141579865002168, "Change it im all for it").
Commit `278c5fa`, pushed, installed with `ownbox update hotline-call --yes`;
hotline-calld.service restarted 02:27:52 CET, active, /health ok, no degradations.

## What changed

| File | Change |
|---|---|
| `src/hotline_call/media/ears.py` | `HOTLINE_IOS_ASR_LANGUAGE` default `auto-en`: LID per phrase, decode `en` if LID says en, else `sr`. `sr` (or any plain code) forces it, no LID: the old behaviour. `auto-en,de` keeps several. `Ears.last_language` records what each phrase was decoded as. English silence inventions added to `HALLUCINATIONS`. Docstring carries the numbers. |
| same | LID encoder output is reused by the decoder (`_identify` + `_install_reuse`). Mirrors faster-whisper 1.2.1's seek-0 segment; on a mismatch it logs "LID encoder output not reused" and encodes again, which is slower, not wrong. |
| `daemon.py` | default `auto-en`; greeting comment updated. |
| `callagent.py` | guest-manners docstring and turn comment: the ASR no longer forces Serbian; replies stay Serbian because the TTS only speaks Serbian. |
| `conversation.py` | "goodbye"/"good bye" are farewells (they used to arrive translated as "doviđenja"). |
| `tests/test_ears_language.py` | routing, fallback, silence, encoder-reuse tests. |
| `tests/conftest.py` | **The suite was taking real gpu-share call leases**: one full run at 02:09:04 opened 8 and evicted an in-flight qwen3-4b request. An autouse fixture now points `HOTLINE_CALL_GPU_SHARE_URL` at port 9 (refused). |

## Measured (offline, G.711 mu-law roundtrip, large-v3 cuda/int8_float16, best of 3)

| set | WER forced sr | WER auto-en | ms/phrase forced -> auto-en |
|---|---|---|---|
| FLEURS en (6) | 82-97 % | 12.3 % | 1401 -> 735 |
| far-field en 10 dB (4) | 99 % | 8.0 % | 1008 -> 766 |
| Serbian: FLEURS 6, far 4, JV 4 | identical text | identical text | +26 to +58 |
| non-speech (4) | empty | empty | +20 |

- Before the encoder reuse, auto-en cost +350 ms on every Serbian phrase and +330 ms on silence. With it: 0 reuse misses in 28 phrases, output identical to the two-pass run.
- LID said `hr` for 6/14 Serbian clips; all still decoded as `sr`.
- No gpu-share lease taken for the bench (one would have evicted others); it ran with 3-4 GB free.
- Tests: 479 passed, 1 skipped.
- Smoke test with the installed venv (Python 3.12, faster-whisper 1.2.1): en p=0.99 -> en, sr p=0.86 -> sr.

## Not done / limitations

- **No live phone call.** It is night for Bogdan. The first real call should check the journal for `language ID:` lines and for any `not reused` line.
- Short (1-3 s) phone phrases were not benched separately; FLEURS clips are 4-12 s. LID on a two-word phrase is less reliable. A Serbian phrase LID calls `en` will be decoded as English. narative's far-field data puts that at 2-4 % of noisy Serbian clips.
- The call agent still answers in Serbian to an English speaker (the voice is a Serbian piper/cvoice voice). Changing that is a separate decision.
- The reuse hook depends on faster-whisper's internals. A faster-whisper upgrade should be re-checked by grepping the journal for `not reused`.
- Bench script and raw rows: /tmp/claude-1000/-home-bodas-data-hotline-call/c15cc9c7-873f-4e4d-a8dc-a3ed31630543/scratchpad/{bench.py,bench.jsonl,bench2.jsonl}. That is scratch space and may be wiped.
