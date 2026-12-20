"""Tokenising and language detection for English, Hindi (Devanagari or romanised) and Telugu."""
import re

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TELUGU = re.compile(r"[ఀ-౿]")
_TOKEN = re.compile(r"[\wऀ-ॿఀ-౿:'-]+")

# Romanised words that only show up in Hindi or Telugu speech.
HINGLISH = {
    "mujhe", "hai", "hain", "chahiye", "baje", "kal", "aaj", "parso", "ji", "haan", "nahi",
    "nahin", "theek", "thik", "accha", "achha", "acha", "kya", "mera", "meri", "aap", "ko",
    "ka", "ki", "ke", "subah", "shaam", "sham", "dopahar", "saadhe", "sade", "namaste",
    "dhanyavaad", "doctor", "sahab", "kijiye", "karna", "karo", "milna",
}
TELUGU_ROMAN = {"sare", "avunu", "andi", "kavali", "naaku", "repu", "ivala", "gantalaku", "vaddu", "kaadu"}
# English words that, in numbers, say the caller has switched back to English.
ENGLISH = {"the", "i", "want", "need", "would", "like", "please", "appointment", "can", "could", "what", "is", "it"}


def tokens(text: str) -> list[str]:
    """Lower-cased word tokens; keeps Devanagari and Telugu, drops punctuation."""
    return [t.strip("'-") for t in _TOKEN.findall(text.lower()) if t.strip("'-")]


def detect_lang(text: str, current: str = "en") -> str:
    """Return 'en', 'hi' or 'te'. Sticky: switch only on a clear signal."""
    if TELUGU.search(text):
        return "te"
    if DEVANAGARI.search(text):
        return "hi"
    toks = set(tokens(text))
    if len(toks & TELUGU_ROMAN) >= 1 and current != "hi":
        return "te"
    if len(toks & HINGLISH) >= 2 or (current == "hi" and toks & HINGLISH):
        return "hi"
    if current != "en" and len(toks & ENGLISH) >= 3:
        return "en"
    return current
