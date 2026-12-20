"""Scripted test calls. "Today" is Monday 21 Dec 2026 in every simulation.

Weekday numbers in expect_booking: 0 = Monday ... 6 = Sunday.
"""
from datetime import date

from .sim import Say, Scenario

TODAY = date(2026, 12, 21)  # a Monday
TUE = date(2026, 12, 22)

SCENARIOS = [
    Scenario(
        "en_happy_path", "English, no surprises: dentist tomorrow at 11:30.",
        [Say("hi I need to see a dentist tomorrow"),
         Say("eleven thirty in the morning please"),
         Say("yes please")],
        expect_booking=(1, (11, 30))),
    Scenario(
        "en_barge_in", "Caller cuts the agent off mid-question with the answer.",
        [Say("hello I'd like to book an appointment"),
         Say("sorry tomorrow at 4 pm", after="agent_start", delay=0.6),
         Say("yes")],
        expect_booking=(1, (16, 0)), expect_bargeins=1),
    Scenario(
        "en_backchannels", "Caller says 'mm-hmm' and 'okay' while the agent reads back. Agent must not stop.",
        [Say("I want to book a skin doctor for Wednesday at 10 am"),
         Say("mm-hmm", after="agent_start", delay=0.6),
         Say("okay", after="prev", delay=1.0),
         Say("yes confirm")],
        expect_booking=(2, (10, 0)), expect_backchannels=2),
    Scenario(
        "en_thinking_pause", "Caller pauses on 'umm' for 0.9 s mid-sentence. Agent must wait, not answer.",
        [Say("I need a general checkup on Thursday"),
         Say("let me think <0.3> at umm <0.9> 3 pm"),
         Say("yes")],
        expect_booking=(3, (15, 0))),
    Scenario(
        "hi_romanised", "Hinglish caller, 'haan' backchannel, 'saadhe chaar baje' (4:30).",
        [Say("namaste mujhe kal ka appointment chahiye"),
         Say("haan", after="agent_start", delay=0.4),
         Say("shaam ko saadhe chaar baje"),
         Say("haan theek hai")],
        expect_booking=(1, (16, 30)), expect_backchannels=1),
    Scenario(
        "hi_devanagari_barge_in", "Devanagari Hindi; caller interrupts to change the day.",
        [Say("मुझे सोमवार को डॉक्टर से मिलना है"),
         Say("नहीं रुकिए मंगलवार सुबह 10 बजे", after="agent_start", delay=0.5),
         Say("हाँ ठीक है")],
        expect_booking=(1, (10, 0)), expect_bargeins=1),
    Scenario(
        "en_slot_taken", "Requested slot is booked; agent offers the two nearest; caller picks one.",
        [Say("can I get a dentist appointment tomorrow at 11 am"),
         Say("11:30 is fine"),
         Say("yes")],
        expect_booking=(1, (11, 30)), taken={(TUE, (11, 0))}),
    Scenario(
        "mixed_telugu_backchannel", "English caller who backchannels in Telugu ('sare').",
        [Say("I need an appointment on Friday at 2 pm"),
         Say("sare", after="agent_start", delay=0.6),
         Say("yes confirm")],
        expect_booking=(4, (14, 0)), expect_backchannels=1),
]

SCENARIOS.append(Scenario(
    "en_cough_while_agent_talks",
    "Caller coughs during the read-back: voice activity but no words. Agent must carry on, not stop.",
    [Say("dentist on Wednesday at 9:30 am"),
     Say("<noise:0.3>", after="agent_start", delay=0.8),
     Say("yes please")],
    expect_booking=(2, (9, 30)), expect_resume=True))

SCENARIOS.append(Scenario(
    "stress_mid_sentence_pause",
    "Stress test: a 0.4 s pause after a phrase that already sounds complete. "
    "Fast endpointing cuts in here; slower endpointing does not. The call still books correctly.",
    [Say("I'd like to come in on Thursday <0.4> at 3 pm if possible"),
     Say("yes")],
    expect_booking=(3, (15, 0)), expect_bargeins=None, stress=True))

BY_NAME = {s.name: s for s in SCENARIOS}
