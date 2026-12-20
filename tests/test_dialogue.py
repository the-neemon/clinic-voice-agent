from datetime import date

import pytest

from voice_agent.dialogue import BookingState, Clinic, parse_day, parse_time, yes_no

MON = date(2026, 12, 21)
TUE = date(2026, 12, 22)


@pytest.mark.parametrize("text,expected", [
    ("at 4 pm", (16, 0)),
    ("11 am please", (11, 0)),
    ("11:30", (11, 30)),
    ("eleven thirty in the morning", (11, 30)),
    ("around 3", (15, 0)),                    # clinic hours: 3 means 3 PM
    ("shaam ko saadhe chaar baje", (16, 30)),
    ("subah 10 बजे", (10, 0)),
    ("सुबह दस बजे", (10, 0)),
    ("half past nine", (9, 30)),
    ("4PM", (16, 0)),
    ("I need to do a checkup", None),         # "do" is Hindi for 2, but not here
    ("I have 2 kids", None),
])
def test_parse_time(text, expected):
    assert parse_time(text) == expected


def test_bare_number_counts_only_when_we_asked_for_a_time():
    assert parse_time("4", expecting_time=False) is None
    assert parse_time("4", expecting_time=True) == (16, 0)


@pytest.mark.parametrize("text,expected", [
    ("tomorrow", TUE), ("kal", TUE), ("कल", TUE), ("today", MON),
    ("on Friday", date(2026, 12, 25)), ("मंगलवार को", TUE), ("Monday no Tuesday", TUE),
    ("day after tomorrow", date(2026, 12, 23)), ("no day here", None),
])
def test_parse_day(text, expected):
    assert parse_day(text, MON) == expected


def test_yes_no_prefers_no():
    assert yes_no("haan theek hai") == "yes"
    assert yes_no("ok no wait") == "no"
    assert yes_no("तुम्हारा") is None


def book(lines, taken=frozenset()):
    st = BookingState(Clinic(taken=set(taken)), MON)
    kinds = [st.apply(line).kind for line in lines]
    return st, kinds


def test_happy_path_english():
    st, kinds = book(["I need a dentist", "tomorrow", "11 am", "yes"])
    assert kinds == ["ask_day", "ask_time", "readback", "booked"]
    assert st.booking["day"] == TUE and st.booking["slot"] == (11, 0) and st.booking["dept"] == "Dental"


def test_everything_in_one_sentence():
    _, kinds = book(["dentist tomorrow at 11 am", "yes"])
    assert kinds == ["readback", "booked"]


def test_taken_slot_offers_alternatives_and_caller_picks_second():
    st, kinds = book(["tomorrow at 11 am", "the second one", "yes"], taken={(TUE, (11, 0))})
    assert kinds == ["unavailable", "readback", "booked"]
    assert st.booking["slot"] == (11, 30) or st.booking["slot"] == (10, 30)


def test_outside_hours_and_sunday():
    _, kinds = book(["tomorrow at 1 pm"])       # lunch break
    assert kinds == ["unavailable"]
    _, kinds = book(["on Sunday"])
    assert kinds == ["closed"]


def test_no_at_confirmation_asks_what_to_change():
    _, kinds = book(["tomorrow at 11 am", "no", "make it 12"])
    assert kinds == ["readback", "ask_change", "readback"]


def test_hindi_flow_switches_language():
    st = BookingState(Clinic(taken=set()), MON)
    a = st.apply("namaste mujhe kal appointment chahiye")
    assert a.lang == "hi" and a.kind == "ask_time"
    assert "बजे" in st.apply("4 baje").template()


def test_preview_does_not_change_state():
    st = BookingState(Clinic(taken=set()), MON)
    action, note = st.preview("tomorrow at 11 am")
    assert action.kind == "readback" and "Next step" in note
    assert st.day is None and st.stage == "start"
