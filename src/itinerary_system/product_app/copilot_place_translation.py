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


def translation_input(context: Any, message: str) -> str:
    places = [{"id": place_id, "name": name} for place_id, name in sorted(editable_places(context).items())]
    return (
        "<trip_places>\n"
        + json.dumps(places, ensure_ascii=False, separators=(",", ":"))
        + "\n</trip_places>\n<message>\n"
        + json.dumps(message, ensure_ascii=False)
        + "\n</message>"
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
        if accepted.get(span, mention.place_id) != mention.place_id:
            return message  # The same words cannot name two places.
        accepted[span] = mention.place_id
    rewritten = message
    for span in sorted(accepted, key=len, reverse=True):
        rewritten = rewritten.replace(span, f" {places[accepted[span]]} ")
    return re.sub(r"[ \t]{2,}", " ", rewritten).strip()
