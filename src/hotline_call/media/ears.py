"""Whisper, tuned for a telephone rather than for a microphone.

Separate from `hotline.audio.Transcriber` because the two want opposite
settings, not because of duplication. That one is fed already-segmented Discord
audio and turns the VAD off on purpose -- "doing it twice clips words". This one
is fed phrases off an 8 kHz phone line, where the last frames of a phrase are
routinely trailing silence, and Whisper does not return nothing for silence: it
invents. Measured on this box, two seconds of room noise transcribes as
*"Hvala vam."* every single time.

Three defences, in order of how much they catch:

1. `vad_filter=True`. Silence comes back empty, it is 6x faster on silence
   (0.45 s to 0.07 s), and real speech is byte-identical. It uses
   faster-whisper's own bundled Silero ONNX, which is why it is available at all
   on a box with no torch.
2. `condition_on_previous_text=False`, or one invention becomes context for the
   next phrase and repeats down the whole turn.
3. A blocklist, because one hallucinated phrase per chunk is enough to make an
   agent answer a question he never asked -- which it did.

**Where the CUDA libraries come from.** `ctranslate2` wants `libcublas.so.12`
and this box's system CUDA is 13, so the GPU is unreachable from this venv. The
libraries do exist, in cvoice's virtualenv, and are loaded here with RTLD_GLOBAL
before ctranslate2 asks for them. Borrowing beats reinstalling 1.2 GB of wheels
onto a root partition at 81%. If the borrow fails this falls back to the CPU and
says so, which costs latency and nothing else.

Measured on 2026-09-09, on 2.5 s of his cloned Serbian through a real G.711
roundtrip: `large-v3` cuda/int8_float16 **0.38 s** and word-perfect;
`large-v3` cpu/int8 5.39 s for the same text; `small` cpu/int8 0.99 s but
*"Zdravo o The Hotline, imam pitanju za tebe"* -- fast and wrong, which on a
phone call is the worse failure.

**Which language it decodes in.** It used to be `language="sr"` always, and
that is wrong for English: told the speech is Serbian, large-v3 does not
transcribe English, it *translates* it into Serbian. narative's bench
(2026-11-19, FLEURS through the same G.711 roundtrip, raw rows in
/mnt/narative/speech/results/asr/scores.csv) measured it: forced `sr` turned
82-86 of 100 English clips into Serbian, 84 % WER, and the temperature fallback
it triggers pushed RTF to 0.22-0.81.

So the default is now `auto-en`: run Whisper's language ID on the phrase, and
decode as English if, and only if, it says `en`. Anything else is decoded as
`sr` exactly as before. Only English is routed, rather than trusting LID
outright, because on the same bench LID was 100 % right on English but said
exactly `sr` for only 49-58 % of Serbian clips (96-99 % within sr/hr/bs) --
letting it pick hr or bs buys nothing and changes the spelling. Simulated from
the same runs, Serbian lost nothing (WER 12.8/25.6/17.4 % on
fleurs/jv/far-field against forced 13.0/25.4/17.45 %); the 2-4 % of noisy
far-field Serbian that LID calls non-BCS is the residual risk: if that is
`en`, the phrase is decoded as English.

Re-measured here on 2026-11-20 (28 clips -- FLEURS en/sr, far-field en/sr at
10 dB SNR, JV Serbian, non-speech -- through 16k -> 8k mu-law -> 16k, best of 3,
large-v3 cuda/int8_float16):

| set | WER forced `sr` | WER `auto-en` | ms/phrase forced -> auto-en |
|---|---|---|---|
| FLEURS English (6) | 82-97 % | 12.3 % | 1401 -> 735 |
| far-field English (4) | 99 % | 8.0 % | 1008 -> 766 |
| Serbian, 14 clips | -- | identical text | +26 to +58 ms |
| non-speech (4) | empty | empty | +20 ms |

English gets *faster*: forced `sr` on English falls into temperature fallback
(one 7.9 s clip took 7.7 s to transcribe). Forced-`sr` English WER moved 82 -> 97 between two
runs for the same reason. LID said `hr` for 6 of the 14 Serbian clips; all
were still decoded as `sr`.

**What it costs.** faster-whisper 1.2.1 does not hand the encoder output of
`detect_language` to the decoder, even inside `transcribe(language=None)`, so
every way of detecting through its public API encodes the phrase twice -- and
the encoder is a fixed ~330 ms on a padded 30 s window however short the
phrase. `_identify` therefore encodes once and the decoder reuses it; see there
for how, and for what happens when it cannot. `HOTLINE_IOS_ASR_LANGUAGE=sr`
restores the old behaviour exactly (no LID at all); any plain code forces that
language.
"""

from __future__ import annotations

import ctypes
import gc
import glob
import logging
import os
import time
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

CUDA_WHEELS = "/home/bodas/data/cvoice/.venv/lib/python*/site-packages"
"""Where the cu12 libraries live on this box. Overridden by HOTLINE_IOS_CUDA_LIBS."""

# Enough audio to be worth asking about. Below a quarter of a second there is
# nothing in it but the tail of a pause.
MIN_SAMPLES = 4000

HALLUCINATIONS = {
    "hvala vam", "hvala na gledanju", "hvala", "titlovi", "prevod",
    "prodavanje", "продавање", "хвала вам", "titlovi hrt", "podnapisi",
    "amara.org", "subscribe", "thanks for watching", "thank you",
    # English silence, now that English is decoded as English. "you" alone is
    # the classic one: Whisper's single most common invention on a quiet tail.
    "you", "thank you for watching", "thank you so much for watching",
    "thanks for watching and see you next time", "please subscribe",
    "like and subscribe", "subtitles by the amara.org community",
}
"""Phrases Whisper produces out of near-silence, not out of him. Written without
trailing punctuation; `_is_invented` strips it before comparing."""


def preload_cuda(pattern: str = "") -> int:
    """Put the CUDA libraries in the process before ctranslate2 looks for them.

    They are dlopened by soname off the linker path, and LD_LIBRARY_PATH cannot
    be changed from inside a running process -- so loading them explicitly with
    RTLD_GLOBAL is the only way to do this without relaunching.
    """
    roots = glob.glob(pattern or os.environ.get("HOTLINE_IOS_CUDA_LIBS", "") or CUDA_WHEELS)
    loaded = 0
    for root in roots:
        for lib in sorted(glob.glob(f"{root}/nvidia/*/lib/*.so*")):
            if not os.path.basename(lib).startswith(
                    ("libcublas", "libcudnn", "libcudart", "libnvrtc")):
                continue
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                loaded += 1
            except OSError:
                continue
    return loaded


AUTO_FALLBACK = "sr"
"""What `auto-*` decodes in when LID names a language it was not told to keep."""


def routing(setting: str) -> tuple[frozenset[str], str]:
    """`HOTLINE_IOS_ASR_LANGUAGE` as (languages LID may pick, the default).

    `auto-en` -> ({"en"}, "sr"): detect, keep English, everything else Serbian.
    `auto-en,de` keeps both. A plain code such as `sr` forces it and skips LID,
    which is the old behaviour. Empty means the default, `auto-en`.
    """
    setting = (setting or "auto-en").strip().lower()
    if setting.startswith("auto"):
        keep = setting[len("auto"):].lstrip("-")
        return frozenset(x.strip() for x in keep.split(",") if x.strip()), AUTO_FALLBACK
    return frozenset(), setting


def _is_invented(text: str) -> bool:
    return text.lower().strip(" .,!?…").strip() in HALLUCINATIONS


def _trim() -> None:
    """Hand freed heap back to the OS.

    Dropping the model frees its memory to glibc, which keeps it: measured
    2026-11-02, five load/transcribe/unload cycles of large-v3 left RSS at
    ~1,950 MB after every unload, and `malloc_trim(0)` brought it to 513 MB (the
    CUDA libraries) every time. Without this a daemon that loads Whisper per
    call holds ~1.5 GB of nothing between calls, and grew to 4.5 GB in swap.
    Best effort: not glibc, no trim."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class Ears:
    """One Whisper model, and the phone-call settings around it."""

    # A screen, not a verdict, and both have to fail before anything is dropped.
    #
    # The reference point is measured rather than assumed: his own voice through
    # a real G.711 roundtrip on 2026-09-09 scored `no_speech=0.127,
    # avg_logprob=-0.123`, which is nowhere near either bar. On 2026-09-10 a turn
    # whose VAD had discarded 13.26 of 14.48 seconds produced the English phrase
    # "Hello there!" out of a Serbian model -- and I could not reproduce that
    # synthetically, so this is deliberately loose. It exists to catch the
    # obviously-bad, and the per-segment numbers are now logged either way so the
    # next occurrence is diagnosable instead of arguable.
    NO_SPEECH_MAX = 0.6
    LOGPROB_MIN = -0.8

    def __init__(
        self,
        model: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        language: str = "auto-en",
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.detect, self.fallback = routing(language)
        self.last_language = ""
        """What the last phrase was decoded as, for logs and for callers."""
        self._model: Any = None
        self._parked: tuple[Any, Any] | None = None
        self._encode_raw: Any = None
        # What was asked for. A CPU fallback changes the three fields above for
        # that one load only: it used to stick, so one moment of a full GPU left
        # every later call on `small` until the daemon restarted.
        self._wanted = (model, device, compute_type)

    def __repr__(self) -> str:
        return f"Ears({self.model_name} on {self.device}/{self.compute_type}, {self.language})"

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self.model_name, self.device, self.compute_type = self._wanted

        if self.device == "cuda":
            found = preload_cuda()
            log.info("borrowed %d cuda libraries for ctranslate2", found)
        began = time.monotonic()
        try:
            self._model = WhisperModel(self.model_name, device=self.device,
                                       compute_type=self.compute_type)
        except Exception as exc:
            if self.device != "cuda":
                raise
            # A full card or a missing library should cost latency, not the
            # call. `small` on this CPU is 0.36x realtime, which is slow and
            # usable; no transcriber at all is a phone call that cannot hear.
            log.warning("GPU transcriber unavailable (%s); falling back to CPU", exc)
            _trim()        # what the failed GPU load allocated, before loading another
            self.device, self.compute_type = "cpu", "int8"
            self.model_name = os.environ.get("HOTLINE_IOS_ASR_CPU_MODEL", "small")
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        self._install_reuse()
        log.info("%r ready in %.1fs", self, time.monotonic() - began)

    def unload(self) -> bool:
        """Drop the model and hand the VRAM back. Idempotent.

        His rule, 2026-09-11: *"nothing should be loaded prematurely ... after
        the call is done then everything unloaded."* `large-v3` int8_float16
        holds 1,918 MiB, and it used to hold it from boot to shutdown whether a
        call ever happened or not.

        ctranslate2 frees the device memory when the `WhisperModel` is
        collected, so the drop has to be a real drop -- hence the explicit
        `gc.collect()` rather than trusting refcounting through faster-whisper's
        own wrapper objects. Returns whether there was anything to unload, so a
        caller tearing down after a call need not track who loaded it.
        """
        if self._model is None:
            return False
        self._model = self._encode_raw = self._parked = None
        gc.collect()
        _trim()
        log.info("%r unloaded", self)
        return True

    def pick_language(self, audio: np.ndarray) -> str:
        """The language to decode this phrase in: a kept LID answer, else the default.

        Any failure here -- an LID error, a faster-whisper whose internals
        moved -- is the default, never a lost phrase. No speech after VAD is
        also the default, without an encoder pass: `transcribe` will return
        nothing for it anyway, and an LID on silence cost 330 ms per phrase."""
        if not self.detect:
            return self.fallback
        began = time.monotonic()
        try:
            found, prob = self._identify(audio)
        except Exception as exc:  # noqa: BLE001 - LID is a refinement, not a gate
            log.info("language ID failed (%s); decoding as %s", exc, self.fallback)
            return self.fallback
        if found is None:
            return self.fallback
        chosen = found if found in self.detect else self.fallback
        log.info("language ID: %s p=%.2f -> decoding as %s (%.0f ms)",
                 found, prob, chosen, (time.monotonic() - began) * 1000)
        return chosen

    def _identify(self, audio: np.ndarray) -> tuple[str | None, float]:
        """Whisper's LID on exactly the window the decoder will encode first.

        **Why this reaches into faster-whisper rather than calling
        `detect_language`.** On a phone phrase the encoder is the whole cost --
        it always runs on a padded 30 s window, so it is ~330 ms on this GPU
        whether the phrase is 2 s or 10 s -- and `detect_language` and
        `transcribe` each run it. Measured 2026-11-20: +350 ms on every
        Serbian phrase. So this builds the same segment `generate_segments`
        builds at seek 0 (the same VAD, the same features, `content_frames =
        frames - 1`, `pad_or_trim`), encodes it once, and parks the result for
        the `encode` hook installed in `load` to hand to the decoder.

        Mirrors faster-whisper 1.2.1. If a later version slices differently the
        hook sees a different array, misses, and the decoder encodes again: the
        old cost, the same text. The misses are logged."""
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

        model = self._model
        chunks = get_speech_timestamps(audio, VadOptions())
        if not chunks:
            return None, 0.0
        pieces, _meta = collect_chunks(audio, chunks)
        features = model.feature_extractor(np.concatenate(pieces, axis=0))
        content = features.shape[-1] - 1
        segment = pad_or_trim(
            features[:, : min(model.feature_extractor.nb_max_frames, content)])
        encoded = self._encode_raw(segment)
        token, prob = model.model.detect_language(encoded)[0][0]
        self._parked = (segment, encoded)
        return token[2:-2], float(prob)

    def _install_reuse(self) -> None:
        """Give the model an `encode` that hands back the LID's encoder output.

        An instance attribute shadowing the method, so faster-whisper's own
        `self.encode(segment)` in `generate_segments` finds it. One slot,
        consumed on first look, and only an identical array is a hit -- a stale
        or concurrent phrase can cost an extra pass, never the wrong audio."""
        if not self.detect or not hasattr(self._model, "encode"):
            return
        self._encode_raw = self._model.encode

        def encode(features: np.ndarray) -> Any:
            parked, self._parked = self._parked, None
            if parked is not None:
                segment, encoded = parked
                if segment.shape == features.shape and np.array_equal(segment, features):
                    return encoded
                log.info("LID encoder output not reused (shape %s vs %s); encoding again",
                         segment.shape, features.shape)
            return self._encode_raw(features)

        self._model.encode = encode

    def transcribe(self, audio: np.ndarray) -> str:
        """What he said, or an empty string. Never a guess at silence."""
        if audio is None or audio.size < MIN_SAMPLES:
            return ""
        self.load()
        language = self.pick_language(audio)
        self.last_language = language
        try:
            segments, _info = self._model.transcribe(
                audio,
                language=language,
                beam_size=1,          # a spoken turn is not worth a beam search
                vad_filter=True,
                condition_on_previous_text=False,
            )
            segments = list(segments)     # the generator is where the encoding happens
        finally:
            self._parked = None
        kept = []
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            no_speech = float(getattr(segment, "no_speech_prob", 0.0))
            logprob = float(getattr(segment, "avg_logprob", 0.0))
            log.info("heard %r (no_speech=%.3f avg_logprob=%+.3f, %.2fs)",
                     text, no_speech, logprob, segment.end - segment.start)
            if _is_invented(text):
                log.info("dropped an invented phrase: %r", text)
                continue
            if no_speech >= self.NO_SPEECH_MAX and logprob <= self.LOGPROB_MIN:
                log.warning("dropped %r as low confidence (no_speech=%.3f "
                            "avg_logprob=%+.3f)", text, no_speech, logprob)
                continue
            kept.append(text)
        return " ".join(kept).strip()
