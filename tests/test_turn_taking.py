import pytest

from voice_agent.chunker import Chunker
from voice_agent.metrics import percentile
from voice_agent.text import detect_lang
from voice_agent.turn_taking import (PRESETS, TurnBuffer, has_content, is_filler_only, looks_like_echo,
                                     trailing_state)


@pytest.mark.parametrize("text", ["hmm", "mm-hmm", "okay", "haan ji", "accha", "हाँ जी", "sare", "uh huh"])
def test_backchannels_have_no_content(text):
    assert not has_content(text)


@pytest.mark.parametrize("text", ["wait", "no", "Tuesday", "नहीं", "hmm actually 4 pm"])
def test_real_words_have_content(text):
    assert has_content(text)


def test_filler_only():
    assert is_filler_only("umm")
    assert not is_filler_only("okay")       # "okay" is an answer when the agent is idle


@pytest.mark.parametrize("text,progress,expected", [
    ("I want to come at", False, "incomplete"),
    ("shaam ko hmm", False, "incomplete"),
    ("tomorrow at 4 pm", True, "complete"),
    ("11 am please", False, "complete"),
    ("let me think", False, "neutral"),
])
def test_trailing_state(text, progress, expected):
    assert trailing_state(text, progress) == expected


def test_extra_wait_by_mode():
    fixed, adaptive = PRESETS["baseline"], PRESETS["adaptive"]
    assert fixed.extra_wait("complete") == 0 and fixed.extra_wait("incomplete") == 0.7
    assert adaptive.extra_wait("complete") == 0
    assert adaptive.extra_wait("neutral") < adaptive.extra_wait("incomplete")


def test_turn_buffer_joins_segments():
    b = TurnBuffer()
    b.update("I want", False)
    b.update("I want Tuesday", True)
    b.update("at", False)
    assert b.text == "I want Tuesday at"
    b.reset()
    assert b.text == ""


def test_echo_guard():
    assert looks_like_echo("which day would", "Sure. Which day would you like to come in?")
    assert not looks_like_echo("no wait Tuesday", "Sure. Which day would you like to come in?")


def test_language_detection_is_sticky():
    assert detect_lang("मुझे कल आना है") == "hi"
    assert detect_lang("mujhe kal appointment chahiye") == "hi"
    assert detect_lang("4 pm", current="hi") == "hi"
    assert detect_lang("I would like the appointment please", current="hi") == "en"
    assert detect_lang("అవును") == "te"


def test_chunker_first_piece_is_early():
    c = Chunker(first_chunk_words=4)
    out = []
    for tok in "Sure thing, which day would you like? We are open Monday to Saturday. ".split(" "):
        out += c.push(tok + " ")
    out += c.flush()
    assert out[0] == "Sure thing,"
    assert out[1] == "which day would you like?"
    assert out[-1] == "We are open Monday to Saturday."


def test_chunker_word_limit_and_abbreviation():
    c = Chunker(first_chunk_words=3)
    out = []
    for tok in ["Booked ", "with ", "Dr. ", "Rao ", "today. "]:
        out += c.push(tok)
    out += c.flush()
    assert out == ["Booked with Dr.", "Rao today."]  # cut at 3 words, never split after "Dr."


def test_chunker_naive_waits_for_everything():
    c = Chunker(first_chunk_words=None)
    assert c.push("Hello, there. ") == [] and c.flush() == ["Hello, there."]


def test_percentile_nearest_rank():
    v = list(range(1, 101))
    assert percentile(v, 50) == 50 and percentile(v, 95) == 95 and percentile([7], 95) == 7
