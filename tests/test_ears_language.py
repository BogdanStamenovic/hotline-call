"""Ears decodes English as English and everything else as Serbian.

Forcing `sr` made large-v3 translate English speech into Serbian (narative's
bench, 2026-11-19: 82-86 of 100 English clips, 84 % WER). The routing is
detect-then-decode; these pin the routing, not Whisper."""

from __future__ import annotations

import types

import numpy as np
import pytest

from hotline_call.conversation import is_farewell
from hotline_call.media.ears import Ears, _is_invented, routing

SPEECH = np.zeros(16000, dtype=np.float32)


class FakeModel:
    def __init__(self, detected="en", prob=0.97, text="hello there", fail=False):
        self.detected, self.prob, self.text, self.fail = detected, prob, text, fail
        self.detect_calls = 0
        self.decoded_as: list[str] = []

    def identify(self, audio):
        self.detect_calls += 1
        if self.fail:
            raise ValueError("need at least one array to concatenate")
        return self.detected, self.prob

    def transcribe(self, audio, language=None, **kw):
        assert language is not None, "never let Whisper pick freely"
        assert kw.get("vad_filter") and kw.get("condition_on_previous_text") is False
        self.decoded_as.append(language)
        seg = types.SimpleNamespace(text=f" {self.text}", start=0.0, end=1.0,
                                    no_speech_prob=0.01, avg_logprob=-0.1)
        return iter([seg]), None


def ears_with(model, language="auto-en"):
    e = Ears(language=language)
    e._model = model
    e._identify = model.identify
    return e


@pytest.mark.parametrize("setting, expect", [
    ("auto-en", (frozenset({"en"}), "sr")),
    ("", (frozenset({"en"}), "sr")),
    ("AUTO-EN", (frozenset({"en"}), "sr")),
    ("auto-en,de", (frozenset({"en", "de"}), "sr")),
    ("sr", (frozenset(), "sr")),
    ("en", (frozenset(), "en")),
])
def test_the_setting_parses(setting, expect):
    assert routing(setting) == expect


def test_english_is_decoded_as_english():
    m = FakeModel(detected="en")
    e = ears_with(m)
    assert e.transcribe(SPEECH) == "hello there"
    assert m.decoded_as == ["en"] and e.last_language == "en"


@pytest.mark.parametrize("lid", ["sr", "hr", "bs", "ru", "mk", "sl"])
def test_everything_else_is_decoded_as_serbian(lid):
    # LID calls Serbian "hr" or "bs" about half the time; that must not change
    # the decoding language.
    m = FakeModel(detected=lid, text="zdravo")
    e = ears_with(m)
    assert e.transcribe(SPEECH) == "zdravo"
    assert m.decoded_as == ["sr"]


def test_forced_sr_skips_language_id():
    m = FakeModel(detected="en")
    e = ears_with(m, language="sr")
    e.transcribe(SPEECH)
    assert m.detect_calls == 0 and m.decoded_as == ["sr"]


def test_a_failed_language_id_falls_back_to_serbian_not_to_nothing():
    m = FakeModel(fail=True, text="ima li koga")
    e = ears_with(m)
    assert e.transcribe(SPEECH) == "ima li koga"
    assert m.decoded_as == ["sr"]


def test_no_speech_after_vad_is_serbian_without_an_lid_verdict():
    m = FakeModel(detected=None, text="")
    e = ears_with(m)
    assert e.transcribe(SPEECH) == "" and m.decoded_as == ["sr"]


def test_too_short_never_reaches_language_id():
    m = FakeModel()
    e = ears_with(m)
    assert e.transcribe(np.zeros(100, dtype=np.float32)) == ""
    assert m.detect_calls == 0


@pytest.mark.parametrize("phrase", [
    "Thank you.", "Thanks for watching!", "you", "You", "Thank you for watching.",
    "Please subscribe.", "Hvala vam.",
])
def test_silence_inventions_in_both_languages_are_dropped(phrase):
    assert _is_invented(phrase)
    m = FakeModel(detected="en", text=phrase)
    assert ears_with(m).transcribe(SPEECH) == ""


def test_real_english_is_not_mistaken_for_an_invention():
    assert not _is_invented("Thank you, that is exactly what I needed")
    assert not _is_invented("you can call me back tomorrow")


def test_an_english_goodbye_ends_the_call():
    assert is_farewell("okay, thanks, goodbye")
    assert not is_farewell("goodbye is not what I want to say yet, tell me more about it")


class EncoderModel:
    """Just enough of WhisperModel to exercise the encoder-reuse hook."""

    def __init__(self):
        self.encoded = 0

    def encode(self, features):
        self.encoded += 1
        return ("encoded", float(features.sum()))


def test_the_decoder_reuses_the_lid_encoder_pass():
    e = Ears(language="auto-en")
    e._model = EncoderModel()
    e._install_reuse()
    segment = np.ones((128, 3000), dtype=np.float32)
    e._parked = (segment, e._encode_raw(segment))       # what _identify leaves
    assert e._model.encoded == 1
    assert e._model.encode(segment.copy()) == ("encoded", float(segment.sum()))
    assert e._model.encoded == 1, "an identical segment must not be encoded twice"
    e._model.encode(segment)                            # slot is consumed
    assert e._model.encoded == 2


def test_a_different_segment_is_encoded_not_reused():
    e = Ears(language="auto-en")
    e._model = EncoderModel()
    e._install_reuse()
    segment = np.ones((128, 3000), dtype=np.float32)
    e._parked = (segment, ("stale", 0.0))
    other = segment.copy()
    other[0, 0] = 2.0
    assert e._model.encode(other) == ("encoded", float(other.sum()))


def test_forced_language_installs_no_hook():
    e = Ears(language="sr")
    m = EncoderModel()
    e._model = m
    e._install_reuse()
    assert "encode" not in vars(m)
