"""Name trip places written in another language with their English catalog names.

The trip catalog, the local parser and the fidelity check all use English place
names. A message such as "金門大橋停留九十分鐘" names Golden Gate Bridge in
Chinese, so no local check can tell which stop it means. The provider reads the
message and returns which exact span of it names which listed place. Nothing
else is translated: the span must occur in the message and the place must be
an editable stop or a registered candidate. The span is then replaced by the
English name, and the rewritten message runs through the normal pipeline. Its
numbers, negations and conditions are still the traveler's own words, so the
fidelity check still holds the provider to them.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

CJK = re.compile(r"[㐀-鿿]")

INSTRUCTIONS = (
    "You map place mentions in a traveler's message to the places of their trip. "
    "The trip places are listed in <trip_places> with an id and an English name. "
    "For every span of the message in <message> that names one of these places, in any language or "
    "spelling, return the span copied exactly as it appears in the message and the place id. "
    "Copy the span character for character; do not translate, shorten or extend it. "
    "Return only places from the list. If a span could name more than one listed place, or no "
    "listed place, leave it out. Do not interpret the request, and return no other text."
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PlaceMentionSchemaV1(_StrictModel):
    text: str = Field(min_length=1, max_length=80)
    place_id: str = Field(min_length=1, max_length=120)


class PlaceTranslationSchemaV1(_StrictModel):
    mentions: list[PlaceMentionSchemaV1] = Field(default_factory=list, max_length=8)


def editable_places(context: Any) -> dict[str, str]:
    return {
        str(place["place_id"]): str(place["name"])
        for place in context.known_places
        if place.get("route_status") in {"accepted_stop", "registered_route_candidate"}
    }


def needs_place_translation(context: Any, message: str, named: set[str], local_gap: bool) -> bool:
    """Only a message in Chinese whose places the local checks cannot name, and only when the local
    parser asks because of wording (not a condition, a negation or a missing value)."""
    return bool(CJK.search(message)) and not named and local_gap and bool(editable_places(context))


# Chinese words of the request itself: verbs, numbers, days, times and particles. What is left
# after removing them (and all English text) may be a place name in Chinese.
_REQUEST_WORDS = re.compile(
    r"第\s*[\d零一二三四五六七八九十两兩]+\s*[天日站个個]|[\d零一二三四五六七八九十百两兩半]+\s*(?:个|個)?\s*"
    r"(?:分鐘|分钟|小時|小时|鐘頭|钟头)|請|请|把|将|將|換成|换成|改成|改为|改為|設為|设为|設成|设成|替換|替换|"
    r"刪除|删除|去掉|移到|挪到|放到|排在|安排|停留|時間|时间|鎖定|锁定|固定|保留|然後|然后|並且|并且|而且|還有|还有|"
    r"之前|之後|之后|以前|以後|以后|前面|後面|后面|最後|最后|一下|其他|其它|不要|不用|別|别|動|动|行程|景點|景点|"
    r"分鐘|分钟|小時|小时|鐘頭|钟头|地方|上午|下午|早上|晚上|中午|這裡|这里|那裡|那里|[並并再和與与及在到從从的了吧嗎吗呢就也都只想要我你它這这那天先換换移挪刪删鎖锁設设改留去]"
)


def has_unnamed_chinese(message: str) -> bool:
    """True when the message has Chinese words that are not request words, so it may name a place.

    "請把 Bixby Creek Bridge 換成 Pfeiffer Big Sur State Park" needs no translation call;
    "把 Sequoia 移到第六天，然后在國王峽谷停留" does, though it also names a place in English.
    """
    rest = _REQUEST_WORDS.sub(" ", re.sub(r"[\x00-\x7f]+", " ", message))
    return bool(re.search(r"[㐀-鿿]{2,}", rest))


def translation_input(context: Any, message: str) -> str:
    places = [{"id": place_id, "name": name} for place_id, name in sorted(editable_places(context).items())]
    return (
        "<trip_places>\n"
        + json.dumps(places, ensure_ascii=False, separators=(",", ":"))
        + "\n</trip_places>\n<message>\n"
        + json.dumps(message, ensure_ascii=False)
        + "\n</message>"
    )


# Words that are never part of a place name here: negations, and "and" joining two places.
_NEGATION = re.compile(r"不要|不用|不必|不想|別|别|勿|沒|没|和|與|与|及|\b(?:not|no|don't|never)\b", re.IGNORECASE)


def _only_a_name(span: str) -> bool:
    """A span names a place only: no edit verb, negation, clause break, day, time or duration.

    Replacing the span erases what it contains, so "國王峽谷停留九十分鐘" as one span would drop
    the 90 minutes and "不要動國王峽谷" would drop the "don't". Numbers alone are allowed, since
    some names contain them.
    """
    from .copilot_fidelity import (
        _ACTION_VERB,
        _CLAUSE_BREAK,
        _days,
        _durations,
        _numbers_as_digits,
        _times,
    )

    digits = _numbers_as_digits(span)
    return not (
        _ACTION_VERB.search(span)
        or _NEGATION.search(span)
        or _CLAUSE_BREAK.search(span)
        or _durations(digits)
        or _times(digits)
        or _days(digits, 99)
    )


def apply_place_mentions(context: Any, message: str, parsed: PlaceTranslationSchemaV1) -> str:
    """Replace each verified span by the English place name; return the message unchanged otherwise."""
    places = editable_places(context)
    accepted: dict[str, str] = {}
    for mention in parsed.mentions:
        span = mention.text.strip()
        # A span must be the traveler's own text, name one listed place, and not be plain English
        # (English names already reach the local checks).
        if len(span) < 2 or span not in message or mention.place_id not in places or not CJK.search(span):
            return message
        if not _only_a_name(span):
            return message  # The span would swallow an action, a negation or a value.
        if accepted.get(span, mention.place_id) != mention.place_id:
            return message  # The same words cannot name two places.
        accepted[span] = mention.place_id
    rewritten = message
    for span in sorted(accepted, key=len, reverse=True):
        rewritten = rewritten.replace(span, f" {places[accepted[span]]} ")
    return re.sub(r"[ \t]{2,}", " ", rewritten).strip()
