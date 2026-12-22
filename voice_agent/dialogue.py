"""Booking logic: slot filling, clinic calendar and what the agent should say next.

Design choice: the *decision* (which slot to ask for, whether a time is free,
when to book) is made here in plain code, and the LLM only *phrases* it in the
caller's language. That keeps the LLM prompt tiny (fast first token), makes
booking errors impossible to hallucinate, and lets the mock LLM produce the
same conversation without any API.
"""
import copy
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from .text import detect_lang, tokens

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAYS_HI = ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_HI = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]

DAY_WORDS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    "somvar": 0, "somvaar": 0, "mangalvar": 1, "mangalvaar": 1, "budhvar": 2, "budhvaar": 2,
    "guruvar": 3, "guruvaar": 3, "shukravar": 4, "shukravaar": 4, "shanivar": 5, "shanivaar": 5,
    "ravivar": 6, "ravivaar": 6,
    "सोमवार": 0, "मंगलवार": 1, "बुधवार": 2, "गुरुवार": 3, "शुक्रवार": 4, "शनिवार": 5, "रविवार": 6,
}
RELATIVE_DAYS = {"today": 0, "aaj": 0, "आज": 0, "tomorrow": 1, "kal": 1, "कल": 1, "repu": 1,
                 "parso": 2, "parson": 2, "परसों": 2}

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6,
    "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12,
}
MINUTE_WORDS = {"thirty": 30, "fifteen": 15, "forty-five": 45, "o'clock": 0, "oclock": 0}
AM_WORDS = {"am", "morning", "subah", "सुबह"}
PM_WORDS = {"pm", "afternoon", "evening", "shaam", "sham", "dopahar", "शाम", "दोपहर"}
HOUR_MARKERS = {"baje", "बजे", "am", "pm", "o'clock", "oclock", "gantalaku"}
TIME_PREPOSITIONS = {"at", "around", "by", "about", "@"}
HALF_PAST = {"saadhe", "sade", "साढ़े", "साढे"}

PICK_FIRST = {"first", "earlier", "pehla", "pehle", "pehlewala", "पहला", "पहले", "మొదటిది"}
PICK_SECOND = {"second", "later", "other", "doosra", "dusra", "doosre", "दूसरा", "दूसरे", "రెండవది"}
YES = {"yes", "yeah", "yep", "sure", "ok", "okay", "confirm", "correct", "right", "fine", "perfect",
       "haan", "han", "ha", "hanji", "ji", "theek", "thik", "sahi", "हाँ", "हां", "जी", "ठीक", "सही",
       "avunu", "sare", "అవును", "సరే"}
NO = {"no", "nope", "not", "wait", "change", "nahi", "nahin", "na", "ruko", "rukiye", "नहीं", "नही",
      "ना", "रुकिए", "vaddu", "kaadu", "వద్దు", "కాదు"}
BYE = {"bye", "goodbye", "thanks", "thank", "nothing", "done", "dhanyavaad", "shukriya", "धन्यवाद", "शुक्रिया", "बस", "बाय"}
ANOTHER = {"another", "book", "aur", "और"}

DEPARTMENTS = {
    "Dental": ({"dentist", "dental", "tooth", "teeth", "daant", "दांत", "दाँत"}, "Dr. Rao"),
    "Dermatology": ({"skin", "dermatologist", "dermatology", "rash", "twacha", "त्वचा"}, "Dr. Mehta"),
    "Paediatrics": ({"child", "kid", "baby", "son", "daughter", "bachcha", "bacche", "बच्चे", "बच्चा"}, "Dr. Khan"),
    "General": ({"general", "checkup", "check-up", "fever", "cold", "bukhar", "बुखार"}, "Dr. Iyer"),
}

OPEN_HOURS = [(9, 0), (9, 30), (10, 0), (10, 30), (11, 0), (11, 30), (12, 0), (12, 30),
              (14, 0), (14, 30), (15, 0), (15, 30), (16, 0), (16, 30)]   # lunch 1 to 2, closed Sunday


# --------------------------------------------------------------------------- calendar
class Clinic:
    def __init__(self, taken: set[tuple[date, tuple[int, int]]] | None = None, today: date | None = None,
                 seed: int = 16):
        if taken is None:  # a realistic, reproducible calendar: about a third of slots gone
            rng, taken = random.Random(seed), set()
            start = today or date.today()
            for d in range(14):
                for slot in OPEN_HOURS:
                    if rng.random() < 0.33:
                        taken.add((start + timedelta(days=d), slot))
        self.taken = taken
        self.bookings: list[dict] = []

    @staticmethod
    def is_open(day: date, slot: tuple[int, int]) -> bool:
        return day.weekday() != 6 and slot in OPEN_HOURS

    def is_free(self, day: date, slot: tuple[int, int]) -> bool:
        return self.is_open(day, slot) and (day, slot) not in self.taken

    def alternatives(self, day: date, slot: tuple[int, int], n: int = 2) -> list[tuple[date, tuple[int, int]]]:
        """Nearest free slots on the same day, else the first ones on the next open days."""
        target = slot[0] * 60 + slot[1]
        same = sorted((s for s in OPEN_HOURS if self.is_free(day, s)),
                      key=lambda s: abs(s[0] * 60 + s[1] - target))
        out = [(day, s) for s in same[:n]]
        d = day
        while len(out) < n:
            d += timedelta(days=1)
            out += [(d, s) for s in OPEN_HOURS if self.is_free(d, s)][: n - len(out)]
        return sorted(out)

    def book(self, day: date, slot: tuple[int, int], dept: str) -> str:
        self.taken.add((day, slot))
        ref = f"SC{day.day:02d}{slot[0]:02d}{slot[1]:02d}"
        self.bookings.append({"day": day, "slot": slot, "dept": dept, "ref": ref})
        return ref


# --------------------------------------------------------------------------- parsing
def _normalise(text: str) -> str:
    t = text.lower().replace("a.m.", "am").replace("p.m.", "pm")
    t = re.sub(r"(\d)\s*(am|pm)\b", r"\1 \2", t)
    t = re.sub(r"\bhalf past (\w+)", r"saadhe \1", t)
    return t


def parse_day(text: str, today: date) -> date | None:
    t = _normalise(text)
    if "day after tomorrow" in t:
        return today + timedelta(days=2)
    found = None
    for tok in tokens(t):
        if tok in RELATIVE_DAYS:
            found = today + timedelta(days=RELATIVE_DAYS[tok])
        elif tok in DAY_WORDS:
            found = today + timedelta(days=(DAY_WORDS[tok] - today.weekday()) % 7)
    return found  # the last mention wins: "Monday, no, Tuesday" -> Tuesday


def _as_hour(tok: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?", tok)
    if m and 1 <= int(m.group(1)) <= 23:
        return int(m.group(1)), int(m.group(2) or 0)
    if tok in NUMBER_WORDS:
        return NUMBER_WORDS[tok], 0
    return None


def parse_time(text: str, expecting_time: bool = False) -> tuple[int, int] | None:
    """Clock time from free speech. Returns (hour 0-23, minute) or None.

    A bare number counts as a time only with context ("at 4", "4 baje", "4 pm",
    "4:30") or when we just asked for a time, so "I need 2 appointments" or
    the Hindi word "do" in a sentence are not misread.
    """
    toks = tokens(_normalise(text))
    found = None
    for i, tok in enumerate(toks):
        hm = _as_hour(tok)
        if not hm:
            continue
        prev = toks[i - 1] if i else ""
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        has_context = (":" in tok or nxt in HOUR_MARKERS or nxt in MINUTE_WORDS or prev in TIME_PREPOSITIONS
                       or prev in HALF_PAST or (expecting_time and tok[0].isdigit()))
        if not has_context:
            continue
        hour, minute = hm
        if prev in HALF_PAST:
            minute = 30
        if nxt in MINUTE_WORDS:
            minute = MINUTE_WORDS[nxt]
        found = (hour, minute)
    if not found:
        return None
    hour, minute = found
    words = set(toks)
    if hour <= 12:
        if words & PM_WORDS and hour < 12:
            hour += 12
        elif words & AM_WORDS:
            hour = hour % 12
        elif 1 <= hour <= 7:          # clinic hours: "at 4" means 4 pm
            hour += 12
    return hour, minute


def parse_dept(text: str) -> str | None:
    for tok in reversed(tokens(text)):  # the last mention wins, as for days
        for dept, (keys, _) in DEPARTMENTS.items():
            if tok in keys:
                return dept
    return None


def yes_no(text: str) -> str | None:
    toks = set(tokens(text))
    if toks & NO:
        return "no"
    if toks & YES:
        return "yes"
    return None


# --------------------------------------------------------------------------- formatting
def fmt_day(d: date, lang: str) -> str:
    if lang == "hi":
        return f"{WEEKDAYS_HI[d.weekday()]}, {d.day} {MONTHS_HI[d.month - 1]}"
    return f"{WEEKDAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]}"


def fmt_time(slot: tuple[int, int], lang: str) -> str:
    h, m = slot
    if lang == "hi":
        part = "सुबह" if h < 12 else "दोपहर" if h < 16 else "शाम"
        return f"{part} {h % 12 or 12}{f':{m:02d}' if m else ''} बजे"
    return f"{h % 12 or 12}{f':{m:02d}' if m else ''} {'AM' if h < 12 else 'PM'}"


# --------------------------------------------------------------------------- actions
@dataclass
class Action:
    """What the agent should say next. `instruction` is for an LLM, `template` for the mock."""
    kind: str
    lang: str = "en"
    data: dict = field(default_factory=dict)

    @property
    def fixed(self) -> bool:
        """Said word for word, without the LLM: the booking is over, so there is nothing to phrase."""
        return self.kind in ("other", "goodbye")

    def instruction(self) -> str:
        d = self.data
        return {
            "greet": "Greet the caller as Sunrise Clinic and ask how you can help.",
            "ask_day": "Ask which day they would like to come in. The clinic is open Monday to Saturday.",
            "ask_time": f"Ask what time suits them on {d.get('day')}. Hours are 9 AM to 5 PM, lunch 1 to 2.",
            "closed": f"Say the clinic is closed on {d.get('day')} (Sunday) and ask for another day.",
            "unavailable": (f"Say {d.get('time')} on {d.get('day')} is not available ({d.get('reason')}). "
                            f"Offer exactly these two options: {d.get('alt1')} or {d.get('alt2')}."),
            "readback": (f"Read back the booking: {d.get('dept')} with {d.get('doctor')} on {d.get('day')} "
                         f"at {d.get('time')}. Ask them to confirm."),
            "ask_change": "Say no problem and ask what they would like to change.",
            "booked": (f"Confirm it is booked: {d.get('doctor')} on {d.get('day')} at {d.get('time')}. "
                       f"Give the reference {d.get('ref')}. Ask if there is anything else."),
            "other": "Say you can only help with booking appointments.",
            "goodbye": "Thank them for calling and say goodbye.",
        }[self.kind]

    def template(self) -> str:
        d, hi = self.data, self.lang == "hi"
        if self.kind == "greet":
            return "Namaste, Sunrise Clinic. You can speak in English or Hindi. How can I help you today?"
        if hi:
            return {
                "ask_day": "जी, आप किस दिन आना चाहेंगे?",
                "ask_time": f"{d.get('day')} को कितने बजे आना ठीक रहेगा?",
                "closed": "रविवार को क्लिनिक बंद रहता है. कोई और दिन बताइए?",
                "unavailable": f"माफ़ कीजिए, वो समय खाली नहीं है. {d.get('alt1')} या {d.get('alt2')} खाली है, कौन सा ठीक रहेगा?",
                "readback": f"तो {d.get('day')} को {d.get('time')}, {d.get('doctor')} के साथ. कन्फ़र्म कर दूँ?",
                "ask_change": "कोई बात नहीं. क्या बदलना है?",
                "booked": f"हो गया. {d.get('day')} को {d.get('time')} {d.get('doctor')} के साथ बुक है. रेफ़रेंस {d.get('ref')} है.",
                "other": "माफ़ कीजिए, मैं सिर्फ़ अपॉइंटमेंट बुक करने में मदद कर सकती हूँ. क्या आपको एक और अपॉइंटमेंट चाहिए?",
                "goodbye": "फ़ोन करने के लिए धन्यवाद. अपना ख़याल रखिए.",
            }[self.kind]
        return {
            "ask_day": "Sure. Which day would you like to come in?",
            "ask_time": f"What time works for you on {d.get('day')}?",
            "closed": "We're closed on Sundays. Which other day suits you?",
            "unavailable": f"Sorry, that time isn't available. I have {d.get('alt1')} or {d.get('alt2')}. Which one works?",
            "readback": f"So that's {d.get('dept')} with {d.get('doctor')} on {d.get('day')} at {d.get('time')}. Shall I confirm?",
            "ask_change": "No problem. What would you like to change?",
            "booked": f"Done. You're booked with {d.get('doctor')} on {d.get('day')} at {d.get('time')}. Your reference is {d.get('ref')}.",
            "other": "Sorry, I can only help with booking appointments. Would you like to book another one?",
            "goodbye": "Thank you for calling Sunrise Clinic. Take care.",
        }[self.kind]


SYSTEM_PROMPT = f"""You are the phone receptionist at Sunrise Clinic, speaking on a live voice call.
Your words are converted to speech, so:
- Say one or two short sentences. Never use lists, markdown, emojis or brackets.
- Write times and dates the way you would say them.
- Reply in the caller's language. Hindi: write in Devanagari. Telugu: write in Telugu script.
- Do exactly what "Next step" says and include every detail in it. Never invent times, doctors or bookings.
- You have no information about prices, other patients or staff. If asked, say so and never guess.
- The departments are {", ".join(DEPARTMENTS)}. If the caller wants another kind of doctor, say the clinic
  does not have one.
- If the caller interrupted you earlier, do not repeat what you already said unless it is needed."""


OFF_TOPIC = """
The caller's last message gave no booking details. If it was a question about anything other than booking
(general knowledge, sums, weather, what you are or which AI model you use), do not answer it, even if you
know the answer: say you can only help with appointments, then do the next step."""


class BookingState:
    """Slots plus the stage of the call. `apply` mutates; `preview` does not."""

    def __init__(self, clinic: Clinic, today: date):
        self.clinic, self.today = clinic, today
        self.lang = "en"
        self.dept: str | None = None
        self.day: date | None = None
        self.slot: tuple[int, int] | None = None
        self.stage = "start"           # start | collecting | confirming | booked
        self.last_kind = "greet"
        self.on_topic = True           # did the last line say something about the booking?
        self.booking: dict | None = None
        self.offered: list[tuple[date, tuple[int, int]]] = []

    # ---- public
    def apply(self, text: str) -> Action:
        action = self._step(text)
        self.last_kind = action.kind
        return action

    def preview(self, text: str) -> tuple[Action, str]:
        """Same as apply but on a copy, for speculative LLM calls. Returns (action, LLM note)."""
        clone = self.snapshot()
        action = clone.apply(text)
        return action, clone.note(action)

    def snapshot(self) -> "BookingState":
        clone = copy.copy(self)
        clone.clinic = copy.copy(self.clinic)
        clone.clinic.taken = set(self.clinic.taken)
        clone.clinic.bookings = list(self.clinic.bookings)
        return clone

    def restore(self, snap: "BookingState") -> None:
        """Forget everything since the snapshot, bookings included."""
        clinic = self.clinic
        clinic.__dict__.update(snap.clinic.__dict__)
        self.__dict__.update(snap.__dict__)
        self.clinic = clinic

    def makes_progress(self, text: str) -> bool:
        """Would this utterance answer what we just asked? Used by the endpointer."""
        if self.last_kind in ("readback",):
            return yes_no(text) is not None
        if self.last_kind in ("ask_time", "unavailable"):
            return parse_time(text, expecting_time=True) is not None
        if self.last_kind in ("ask_day", "closed", "greet", "ask_change"):
            return parse_day(text, self.today) is not None or parse_time(text) is not None
        return False

    def note(self, action: Action) -> str:
        """Per-turn context for the LLM."""
        lang_name = {"en": "English", "hi": "Hindi", "te": "Telugu"}[action.lang]
        known = ", ".join(f"{k}={v}" for k, v in [
            ("department", self.dept), ("day", self.day and fmt_day(self.day, "en")),
            ("time", self.slot and fmt_time(self.slot, "en"))] if v) or "nothing yet"
        return f"\n\nCaller's language: {lang_name}.\nKnown so far: {known}.\nNext step: {action.instruction()}" + (
            "" if self.on_topic else OFF_TOPIC)

    # ---- internals
    def _act(self, kind: str, **data) -> Action:
        return Action(kind, self.lang, data)

    def _step(self, text: str) -> Action:
        self.lang = detect_lang(text, self.lang)
        self.on_topic = True
        if self.stage == "booked":
            words = set(tokens(text))
            wants_more = words & ANOTHER or (self.last_kind == "other" and yes_no(text) == "yes")
            if not wants_more:
                over = words & BYE or yes_no(text) == "no"
                return self._act("goodbye" if over else "other")
            self.dept = self.day = self.slot = None

        answer = yes_no(text) if self.stage == "confirming" else None
        day = parse_day(text, self.today)
        slot = parse_time(text, expecting_time=self.last_kind in ("ask_time", "unavailable"))
        dept = parse_dept(text)
        if self.last_kind == "unavailable" and not slot and self.offered:
            toks = set(tokens(text))   # "the first one" / "doosra wala"
            pick = 0 if toks & PICK_FIRST else 1 if toks & PICK_SECOND else None
            if pick is not None:
                day, slot = self.offered[pick]
        changed = bool(day or slot or dept)
        self.on_topic = changed or answer is not None
        if dept:
            self.dept = dept
        if day:
            self.day = day
        if slot:
            self.slot = slot

        if self.stage == "confirming" and not changed:
            if answer == "yes":
                return self._book()
            if answer == "no":
                self.stage = "collecting"
                return self._act("ask_change")
        self.stage = "collecting"
        return self._next_question()

    def _next_question(self) -> Action:
        lang = self.lang
        if self.day is None:
            return self._act("ask_day")
        if self.day.weekday() == 6:
            bad = self.day
            self.day = None
            return self._act("closed", day=fmt_day(bad, lang))
        if self.slot is None:
            return self._act("ask_time", day=fmt_day(self.day, lang))
        if not self.clinic.is_free(self.day, self.slot):
            reason = "already booked" if self.clinic.is_open(self.day, self.slot) else "outside clinic hours"
            alts = self.clinic.alternatives(self.day, self.slot)
            self.offered = alts
            requested = self.slot
            self.slot = None
            return self._act("unavailable", reason=reason, time=fmt_time(requested, lang),
                             day=fmt_day(self.day, lang),
                             alt1=self._fmt_alt(*alts[0]), alt2=self._fmt_alt(*alts[1]))
        dept = self.dept or "General"
        self.stage = "confirming"
        return self._act("readback", dept=dept, doctor=DEPARTMENTS[dept][1],
                         day=fmt_day(self.day, lang), time=fmt_time(self.slot, lang))

    def _fmt_alt(self, d: date, slot: tuple[int, int]) -> str:
        t = fmt_time(slot, self.lang)
        return t if d == self.day else f"{fmt_day(d, self.lang)} {t}"

    def _book(self) -> Action:
        dept = self.dept or "General"
        ref = self.clinic.book(self.day, self.slot, dept)
        self.booking = {"day": self.day, "slot": self.slot, "dept": dept, "ref": ref}
        self.stage = "booked"
        return self._act("booked", doctor=DEPARTMENTS[dept][1], day=fmt_day(self.day, self.lang),
                         time=fmt_time(self.slot, self.lang), ref=" ".join(ref))
