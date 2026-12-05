"""Check a provider edit against the traveler's own words before it reaches the draft.

The bounded local parser reads a fixed set of phrasings. When it only fails on
wording ("the wharf", "an hour and a half", "the sixth day"), the request goes to
the provider. The provider is then trusted to read the wording, never to choose a
value: every stop it edits must be named in the message, every stop the message
names must be covered, every number it uses must be one the message states, and
every number the message states must be used. In a compound request each value
and verb must also come from the clause about the stop it is applied to, so two
stops cannot trade values. Anything else returns to the traveler as a question.
"""

from __future__ import annotations

import re
from typing import Any

_GENERIC_NAME_WORDS = frozenset(
    "the of and at in national park parks state natural reserve university main bridge creek viewpoint point "
    "big valley".split()
)
_ANCHOR_WORDS = re.compile(
    r"(?:before|after|following|than|leaving|behind|ahead of|next to|then|until)\W+(?:\w+\W+){0,2}$", re.IGNORECASE
)
# Chinese puts "before/after" after the noun: "排在 wharf 後面" (place it after the wharf).
_CJK_RELATION_AFTER = re.compile(
    r"^[a-z]+(?:[\s'-]+[a-z]+){0,3}\s*的?\s*(?:后面|後面|之后|之後|以后|以後|前面|之前|以前)"
)


def _relation_anchor(text: str, start: int) -> bool:
    return bool(_ANCHOR_WORDS.search(text[:start]) or _CJK_RELATION_AFTER.search(text[start:]))


_PRONOUN = re.compile(
    r"\b(?:it|its|this|that|there|here|this stop|that place|this place)\b|这里|這裡|它", re.IGNORECASE
)

_TYPE_TRIGGERS: dict[str, re.Pattern[str]] = {
    "keep_stop": re.compile(r"\b(?:keep|stays?|fixed|lock|locked|protect|leave)\b|保留|锁|鎖|固定", re.IGNORECASE),
    "lock_stop": re.compile(r"\b(?:lock|locked|fix|fixed|pin|pinned|protect|stays?|keep)\b|锁|鎖|固定", re.IGNORECASE),
    "move_day": re.compile(
        r"\b(?:move|moves|shift|put|swap|switch|bring|push|day|reschedule)\b|移|挪|换到|換到|放到", re.IGNORECASE
    ),
    "set_stop_order": re.compile(
        r"\b(?:first|last|before|after|then|order|position|put|move|swap|start|end|stop\s*\d)\b|先|后|後|第一|最后|最後",
        re.IGNORECASE,
    ),
    "remove_stop": re.compile(
        r"\b(?:remove|delete|drop|skip|cut|nix|ditch|scrap|take\s+\w+(?:\s+\w+)?\s+(?:out|off)|get\s+rid\s+of)\b"
        r"|删除|刪除|去掉|不去",
        re.IGNORECASE,
    ),
    "replace_nearby": re.compile(
        r"\b(?:replace|swap|switch|instead|use|choose|pick|substitute|for)\b|换成|換成|替换|替換", re.IGNORECASE
    ),
    "set_stop_duration": re.compile(
        r"\b(?:minutes?|mins?|hours?|hrs?|duration|spend|give|shorten|extend|longer|shorter|stay|visit|make|reduce)\b"
        r"|分钟|分鐘|小时|小時|停留",
        re.IGNORECASE,
    ),
    "set_stop_time_window": re.compile(
        r"\b(?:window|arrive|arrival|leave|depart|between|from|am|pm|schedule)\b|\d:\d\d|到达|到達|离开|離開",
        re.IGNORECASE,
    ),
}

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8}
_CJK_DIGITS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8}
_HOUR = r"(?:hours?|hrs?|h|小时|小時|个小时|個小時)(?![a-z])"
_MINUTE = r"(?:minutes?|mins?|分钟|分鐘)(?![a-z])"
# Two quantities joined as alternatives or a span ("60 or 90", "1-2", "90 或 60").
_ALTERNATIVE = re.compile(r"\d\s*(?:or|或者|或|到|至|~|-|–|—)\s*\d", re.IGNORECASE)
_TIME_SPAN = re.compile(
    r"\d\s*(?::\d\d)?\s*(?:am|pm)?\s*(?:-|–|—|to)\s*\d{1,2}(?::\d\d)?\s*(?:am|pm)|\d:\d\d\s*(?:-|–|—|to)\s*\d", re.I
)


def _numbers_as_digits(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(?:an|one)\s+hour\s+and\s+a\s+half\b", "90 minutes", text)
    text = re.sub(r"\b(?:half\s+an|a\s+half)\s+hour\b", "30 minutes", text)
    text = re.sub(r"\ba\s+quarter\s+(?:of\s+an\s+)?hour\b", "15 minutes", text)
    text = re.sub(r"\b(?:a\s+full|an|one\s+full)\s+hour\b", "1 hour", text)
    text = re.sub(
        r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]+(one|two|three|four|five|six|seven|eight|nine)\b",
        lambda m: str(_NUMBER_WORDS[m.group(1)] + _NUMBER_WORDS[m.group(2)]),
        text,
    )
    text = re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", lambda m: str(_NUMBER_WORDS[m.group(1)]), text)
    text = re.sub(r"\b(\d+)\s+and\s+a\s+half\s+" + _HOUR, lambda m: f"{int(m.group(1)) * 60 + 30} minutes", text)
    return _cjk_numbers_as_digits(text)


_CJK_VALUES = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "兩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CJK_HOUR = r"(?:小时|小時)"
_CJK_UNIT = rf"(?=\s*(?:个|個)?\s*(?:半\s*)?(?:{_CJK_HOUR}|分钟|分鐘|天|日))"


def _cjk_value(run: str) -> int | None:
    if "十" not in run:
        return _CJK_VALUES.get(run) if len(run) == 1 else None
    tens, _, ones = run.partition("十")
    if (tens and tens not in _CJK_VALUES) or (ones and ones not in _CJK_VALUES) or len(tens) > 1 or len(ones) > 1:
        return None
    return (_CJK_VALUES[tens] if tens else 1) * 10 + (_CJK_VALUES[ones] if ones else 0)


def _cjk_numbers_as_digits(text: str) -> str:
    """Chinese numbers before a unit or after 第 ("九十分鐘", "一個半小時", "兩小時半", "第五天")."""

    def number(match: re.Match[str]) -> str:
        value = _cjk_value(match.group(1))
        return match.group(0) if value is None else str(value)

    text = re.sub(r"([零一二两兩三四五六七八九十]{1,3})" + _CJK_UNIT, number, text)
    text = re.sub(r"(?<=第)([零一二两兩三四五六七八九十]{1,3})", number, text)
    text = re.sub(rf"(\d+)\s*(?:个|個)?\s*半\s*{_CJK_HOUR}", lambda m: f"{int(m.group(1)) * 60 + 30}分钟", text)
    text = re.sub(rf"(\d+)\s*{_CJK_HOUR}\s*半", lambda m: f"{int(m.group(1)) * 60 + 30}分钟", text)
    return re.sub(rf"半\s*(?:个|個)?\s*{_CJK_HOUR}", "30分钟", text)


def _durations(text: str) -> list[float]:
    found: list[float] = []

    def take(match: re.Match[str]) -> str:
        hours = float(match.group(1)) if match.group(1) else 0.0
        minutes = float(match.group(2)) if match.group(2) else 0.0
        found.append(hours * 60 + minutes)
        return " "

    text = re.sub(rf"(\d+(?:\.\d+)?)\s*-?\s*{_HOUR}(?:\s*(?:and\s*)?(\d+(?:\.\d+)?)\s*-?\s*{_MINUTE})?", take, text)
    text = re.sub(rf"()(\d+(?:\.\d+)?)\s*-?\s*{_MINUTE}", take, text)
    return found


def _days(text: str, last_day: int) -> set[float]:
    days: set[float] = set()
    days.update(float(n) for n in re.findall(r"\bday\s*(\d+(?:\.\d+)?)", text))
    days.update(float(n) for n in re.findall(r"\b(\d+)(?:st|nd|rd|th)?\s+day\b", text))
    for word, value in _ORDINALS.items():
        if re.search(rf"\b{word}\s+day\b|\bday\s+{word}\b", text):
            days.add(float(value))
        # "from the third day to the second": the day word is said once.
        if re.search(r"\bday\b", text) and re.search(
            rf"\b(?:to|from)\s+the\s+{word}\b(?!\s+(?:stop|position|place))", text
        ):
            days.add(float(value))
    if re.search(r"\b(?:last|final)\s+day\b", text):
        days.add(float(last_day))
    days.update(float(n) for n in re.findall(r"第\s*(\d+)\s*[天日]", text))
    days.update(float(_CJK_DIGITS[c]) for c in re.findall(r"第([一二三四五六七八])[天日]", text))
    return days


_AMPM_RANGE = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*(?:-|–|—|to)\s*(\d{1,2})(?::(\d\d))?\s*(am|pm)\b")
_AMPM_TIME = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*(am|pm)\b")


def _times(text: str) -> set[str]:
    """Each clock time once: am/pm forms first, then the remaining 24-hour times."""

    def clock(hour: str, minute: str, half: str) -> str:
        return f"{int(hour) % 12 + (12 if half == 'pm' else 0):02d}:{minute or '00'}"

    times: set[str] = set()

    def take_range(match: re.Match[str]) -> str:
        h1, m1, h2, m2, half = match.groups()
        times.update((clock(h1, m1, half), clock(h2, m2, half)))
        return " "

    def take_time(match: re.Match[str]) -> str:
        times.add(clock(*match.groups()))
        return " "

    rest = _AMPM_TIME.sub(take_time, _AMPM_RANGE.sub(take_range, text))
    times.update(f"{int(h):02d}:{m}" for h, m in re.findall(r"\b(\d{1,2}):(\d\d)\b", rest))
    return times


def _positions(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"\b(?:position|stop|place)\s*(?:number\s*)?(\d+(?:\.\d+)?)", text)}


def _mentions(text: str, place: dict[str, Any]) -> list[int]:
    words = set()
    for label in (place.get("name") or "", *(place.get("aliases") or ())):
        words.update(w for w in re.findall(r"[a-z]+", label.lower()) if w not in _GENERIC_NAME_WORDS and len(w) > 2)
    return [m.start() for w in words for m in re.finditer(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text)]


def _editable_places(context: Any) -> dict[str, dict[str, Any]]:
    return {
        p["place_id"]: p
        for p in context.known_places
        if p.get("route_status") in {"accepted_stop", "registered_route_candidate"}
    }


def named_places(context: Any, message: str) -> set[str]:
    """Accepted stops and registered candidates the message names, by name, alias or distinctive word."""
    text = message.lower()
    return {pid for pid, place in _editable_places(context).items() if _mentions(text, place)}


def _minutes_used(intent: dict[str, Any]) -> list[float]:
    duration = ((intent.get("parameters") or {}).get("duration")) or {}
    if duration.get("mode") == "exact":
        return [float(duration.get("preferred_minutes"))]
    return sorted(
        {float(duration[k]) for k in ("minimum_minutes", "preferred_minutes", "maximum_minutes") if duration.get(k)}
    )


# Clause boundaries. A colon followed by a digit is a clock time, not a boundary.
_CLAUSE_BREAK = re.compile(
    r"[,;，；。、]|:(?!\d)|\b(?:and|then|also|but|plus|while)\b|然后|然後|再|并且|並且|而且|并|並|还有|還有"
)
_ACTION_VERB = re.compile(
    r"\b(?:move|shift|put|swap|switch|bring|push|reschedule|lock|keep|protect|pin|fix|remove|delete|drop|skip|nix|ditch|"
    r"cut|take|replace|substitute|use|choose|pick|give|set|make|spend|shorten|extend|reduce|change|schedule|"
    r"leave|visit|stays?|start|end|limit|allow)\b|移|挪|放到|排在|换|換|替|锁|鎖|保留|固定|删|刪|去掉|改|设|設|安排|停留",
    re.IGNORECASE,
)
_KEEP_VERB = re.compile(r"\b(?:leave|leaving|keep|stays?)\b|保留", re.IGNORECASE)
_FIRST = re.compile(r"\bfirst\b(?!\s+day)|第一(?![天日])", re.IGNORECASE)
# "在 + Chinese words" that are not a day, a position, a time of day or "there": a place left in Chinese.
_UNKNOWN_CJK_PLACE = re.compile(
    r"在\s*(?!第|这|這|那|此|该|該|它|最|前|后|後|中|上午|下午|早上|晚上|今天|明天|当天|當天)[㐀-鿿]{2,}"
)


def _clauses(text: str, places: dict[str, dict[str, Any]]) -> list[tuple[str, set[str], str]]:
    """Split the message into clauses and give each the places it is about.

    A clause names its own places. A clause without its own verb continues the one before it
    ("move A and B to day 3"). A clause without a place refers back ("and give it 90 minutes"),
    or, at the start of the message, forward ("spend 90 minutes, at the wharf"). Each row is
    (clause, places, verb text); the verb text of a clause without a verb includes the verb
    clause before it, so "keep A and B" applies "keep" to B. Values stay with their own clause.
    """
    rows: list[tuple[str, set[str], str]] = []
    unknown: set[int] = set()
    pending: set[str] = set()
    last: set[str] = set()
    verb_text = ""
    for part in (p.strip() for p in _CLAUSE_BREAK.split(text)):
        if not part:
            continue
        own = {pid for pid, place in places.items() if _mentions(part, place)}
        verb = bool(_ACTION_VERB.search(part))
        has_value = bool(_durations(part) or _days(part, 99) or _times(part) or _positions(part) or _FIRST.search(part))
        if own:
            subjects = own if verb else own | pending
        elif _UNKNOWN_CJK_PLACE.search(part):
            # "在國王峽谷停留" names a place no check could read; it is not about the stop before it.
            subjects = set()
            unknown.add(len(rows))
        else:
            subjects = set(pending or last)
        verb_text = part if verb else f"{verb_text} {part}".strip()
        rows.append((part, subjects, verb_text))
        if has_value:
            pending = set()
        elif own:
            pending = own if verb else pending | own
        if own:
            last = subjects
    for index in range(len(rows) - 2, -1, -1):
        if not rows[index][1] and index not in unknown and index + 1 not in unknown:
            rows[index] = (rows[index][0], set(rows[index + 1][1]), rows[index][2])
    return rows


def _bound_to_clauses(context: Any, text: str, edits: list[dict[str, Any]], places: dict[str, dict[str, Any]]) -> bool:
    """Every value and verb the provider uses for a stop comes from a clause about that stop."""
    rows = _clauses(text, places)
    positions = {p["stop_id"]: p for p in (getattr(context, "capabilities", None) or {}).get("stop_positions") or ()}
    last_day = max((p["day"] for p in positions.values()), default=1)
    seen: set[tuple[str, Any]] = set()
    for intent in edits:
        target = intent.get("target_stop_id") or intent.get("candidate_id")
        key = (intent["type"], target)
        if key in seen:
            return False
        seen.add(key)
        ids = {intent.get("target_stop_id"), intent.get("candidate_id")} - {None}
        own = " ".join(part for part, subjects, _ in rows if subjects & ids)
        if not own and ids:
            continue  # A selected stop named by pronoun only; the global checks cover it.
        verbs = " ".join(verb for _, subjects, verb in rows if subjects & ids)
        trigger = _TYPE_TRIGGERS.get(intent["type"])
        if trigger is not None and not trigger.search(verbs):
            return False
        if intent["type"] == "set_stop_duration" and not set(_minutes_used(intent)) <= set(_durations(own)):
            return False
        day = intent.get("destination_day") or (intent.get("parameters") or {}).get("day")
        current = positions.get(intent.get("target_stop_id") or "", {}).get("day")
        if day is not None and day != current and float(day) not in _days(own, last_day):
            return False
        if intent["type"] == "set_stop_time_window":
            window = intent.get("parameters") or {}
            used = {t for t in (window.get("earliest_arrival"), window.get("latest_departure")) if t}
            if not used <= _times(own):
                return False
        if intent["type"] == "set_stop_order":
            index = (intent.get("parameters") or {}).get("sequence_index")
            stated = _positions(own)
            if stated and float(index if index is not None else -1) + 1 not in stated:
                return False
            if _FIRST.search(own) and not re.search(r"\b(?:before|after)\b", own) and index != 0:
                return False
    # A clause that asks for an action on no known stop was dropped, not resolved.
    for part, subjects, _ in rows:
        if _ACTION_VERB.search(part) and not subjects and not _KEEP_VERB.search(part) and not _PRONOUN.search(part):
            return False
    # The reverse direction: a clause that asks for a known kind of edit got one. "Lock A and give it
    # 90 minutes" answered with the duration alone drops the lock. A clause whose only verbs mean
    # "keep as is" may get no edit, and a verb no edit type names (set, change, 改) is not judged here.
    for part, _, _ in rows:
        verbs = [match.group(0) for match in _ACTION_VERB.finditer(part)]
        known = [verb for verb in verbs if any(trigger.search(verb) for trigger in _TYPE_TRIGGERS.values())]
        if not known or all(_KEEP_VERB.fullmatch(verb) for verb in known):
            continue
        if not any(_TYPE_TRIGGERS[intent["type"]].search(part) for intent in edits if intent["type"] in _TYPE_TRIGGERS):
            return False
    return True


def faithful_to_message(context: Any, message: str, intents: list[dict[str, Any]]) -> bool:
    """True only when the provider's edits restate the message without choosing anything new."""
    text = _numbers_as_digits(message)
    if _ALTERNATIVE.search(_TIME_SPAN.sub(" ", text)):
        return False
    positions = {p["stop_id"]: p for p in (getattr(context, "capabilities", None) or {}).get("stop_positions") or ()}
    places = {
        p["place_id"]: p
        for p in context.known_places
        if p.get("route_status") in {"accepted_stop", "registered_route_candidate"}
    }
    edits = [i for i in intents if i.get("type") not in {"answer_question", "request_clarification"}]
    if not edits:
        return False
    named = {pid: _mentions(text, place) for pid, place in places.items()}
    used_ids = {i.get("target_stop_id") for i in edits} | {i.get("candidate_id") for i in edits}
    used_ids.discard(None)
    for pid in used_ids:
        if not named.get(pid) and not (pid == getattr(context, "selected_stop_id", None) and _PRONOUN.search(message)):
            return False
    for pid, starts in named.items():
        if starts and pid not in used_ids and not any(_relation_anchor(text, start) for start in starts):
            return False
    for intent in edits:
        trigger = _TYPE_TRIGGERS.get(intent["type"])
        if trigger is None or not trigger.search(message):
            return False
    # Durations: the provider's minutes are exactly the message's stated durations.
    stated = sorted(_durations(text))
    used = sorted(m for i in edits if i["type"] == "set_stop_duration" for m in _minutes_used(i))
    if stated != used or any(m != int(m) for m in stated):
        return False
    # Times: every stated clock time is used, and none is invented.
    windows = [(i.get("parameters") or {}) for i in edits if i["type"] == "set_stop_time_window"]
    used_times = {t for w in windows for t in (w.get("earliest_arrival"), w.get("latest_departure")) if t}
    if used_times != _times(text):
        return False
    # Days: a changed day must be stated; a stated day is either used or names where a stop already is.
    last_day = max((p["day"] for p in positions.values()), default=1)
    stated_days = _days(text, last_day)
    if any(d != int(d) for d in stated_days):
        return False
    current_days = {float(positions[i["target_stop_id"]]["day"]) for i in edits if i.get("target_stop_id") in positions}
    new_days = set()
    for intent in edits:
        day = intent.get("destination_day") or (intent.get("parameters") or {}).get("day")
        if day is not None:
            new_days.add(float(day))
    for day in new_days - current_days:
        if day not in stated_days:
            return False
    if stated_days - new_days - current_days:
        return False
    # Positions: explicit numbered positions must match; order words are checked by the order validator.
    stated_positions = _positions(text)
    if stated_positions:
        used_positions = {
            float((i.get("parameters") or {}).get("sequence_index", -1)) + 1
            for i in edits
            if i["type"] == "set_stop_order"
        }
        if stated_positions != used_positions:
            return False
    orders = [i for i in edits if i["type"] == "set_stop_order"]
    if len(orders) == 1 and re.search(r"\bfirst\b(?!\s+day)", text) and not re.search(r"\b(?:before|after)\b", text):
        if (orders[0].get("parameters") or {}).get("sequence_index") != 0:
            return False
    # "X before/after Y" asks for an order; a reply without an order edit dropped that clause.
    for starts in named.values():
        if any(
            re.search(r"\b(?:before|after)\W+(?:\w+\W+){0,2}$", text[:start])
            or _CJK_RELATION_AFTER.search(text[start:])
            for start in starts
        ):
            if not any(i["type"] == "set_stop_order" for i in edits):
                return False
    return _bound_to_clauses(context, text, edits, places)
