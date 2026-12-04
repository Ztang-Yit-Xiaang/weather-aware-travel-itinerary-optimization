"""Provider-neutral Copilot contract and deterministic adapter."""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import replace
from typing import Protocol

from .copilot_copy import describe_proposal
from .copilot_typed_edits import TYPED_CHAT_OPERATIONS, validate_parameters
from .models import (
    CopilotContextV1,
    CopilotContextV2,
    CopilotHighlightsV1,
    CopilotIntentV1,
    CopilotIntentV2,
    CopilotInterpretationV1,
    CopilotInterpretationV2,
    CopilotTurnV1,
)

MAX_MESSAGE_CHARACTERS = 2_000
MAX_ASSISTANT_MESSAGE_CHARACTERS = 4_000
MAX_INTENTS = 4

ALLOWED_INTENT_TYPES = frozenset(
    {
        "review_registered_repair",
        "keep_original",
        "keep_stop",
        "lock_stop",
        "mark_flexible",
        "move_day",
        "route_feedback",
        "replace_nearby",
        "add_candidate",
        "remove_stop",
        "request_clarification",
        "unsupported_request",
        "external_action_not_supported",
        "answer_question",
    }
)
ALLOWED_PREFERENCES = frozenset({"reduce_contextual_risk", "reduce_driving", "preserve_experience"})
KNOWN_PLACE_ROUTE_STATUSES = frozenset(
    {
        "accepted_stop",
        "registered_route_candidate",
        "discovery_only_route_validation_required",
    }
)

ALLOWED_STATES = frozenset(
    {
        "clarification_required",
        "permission_required",
        "proposal_ready",
        "unsupported",
        "refused",
        "failed",
        "answered",
    }
)

_PROPOSAL_INTENTS = frozenset(
    {
        "review_registered_repair",
        "keep_original",
        "keep_stop",
        "lock_stop",
        "mark_flexible",
        "move_day",
        "route_feedback",
        "replace_nearby",
        "add_candidate",
        "remove_stop",
    }
)
ALLOWED_INTENT_TYPES |= TYPED_CHAT_OPERATIONS | {"replan_trip", "remove_stop"}
_PROPOSAL_INTENTS |= TYPED_CHAT_OPERATIONS | {"replan_trip", "remove_stop"}

_FALSE_EXECUTION_CLAIMS = (
    re.compile(
        r"\b(?:i|we|the\s+copilot|itinerary\s+copilot)\s+(?:have\s+)?"
        r"(?:booked|paid|purchased|charged|reserved|cancelled|canceled|contacted|"
        r"emailed|messaged|ordered|ticketed|confirmed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:your|the)\s+(?:booking|reservation|ticket|payment|card)\s+"
        r"(?:has\s+been|was|is)\s+(?:confirmed|charged|booked|paid|purchased|"
        r"cancelled|canceled)\b",
        re.IGNORECASE,
    ),
)
_STOP_REMOVAL_REQUEST = re.compile(
    r"\b(?:remove|delete|exclude|skip|drop)\b|\b(?:do not|don't|dont)\s+want\s+to\s+(?:go\s+to|visit|include)\b",
    re.IGNORECASE,
)
# One removal of one named stop, after place names are masked as copilotplaceN.
_REMOVE_PLACE = re.compile(
    r"\b(?:remove|delete|drop|skip|exclude|cancel|cut|take\s+out|get\s+rid\s+of)\s+"
    r"(?:the\s+)?(?:(?:visit|trip|stop)\s+(?:to|at)\s+)?copilotplace(?P<index>\d+)\b",
    re.IGNORECASE,
)
_DO_NOT_VISIT_PLACE = re.compile(
    r"\b(?:do\s+not|don['’]?t|dont|no\s+longer|never)\s+(?:really\s+)?(?:want|wanna|need|like)\s+"
    r"(?:to\s+)?(?:go\s+to|visit|see|stop\s+at|include|keep|do)\s+(?:the\s+)?copilotplace(?P<index>\d+)\b",
    re.IGNORECASE,
)
_NEGATED_REMOVAL = re.compile(
    r"\b(?:do\s+not|don['’]?t|dont|never|not)\s+(?:want\s+to\s+)?(?:remove|delete|drop|skip|exclude|cancel|cut)\b",
    re.IGNORECASE,
)
_STOP_REPLACEMENT_REQUEST = re.compile(
    r"\b(?:replace|swap|substitute)\b",
    re.IGNORECASE,
)
_PRESENTATION_REMOVAL = re.compile(
    r"\b(?:remove|delete|exclude|skip)\s+(?:the\s+)?"
    r"(?:explanation|details|summary|introduction|preamble|description)\b",
    re.IGNORECASE,
)
_NEGATED_EDIT = re.compile(
    r"\b(?:do\s+not|don't|dont|never|not)\s+(?:want\s+to\s+)?"
    r"(?P<action>remove|delete|exclude|skip|add|include|replace|swap|move|lock|keep|"
    r"mark|make|retain|reschedule|shorten|extend|change|set|spend|stay|visit|give|treat|classify|reorder|arrive|leave)\b",
    re.IGNORECASE,
)
_EDIT_ACTION = re.compile(
    r"\b(?:keep|retain|lock|flexible|move|replace|swap|substitute|add|include|"
    r"remove|delete|exclude|skip|shorten|extend|reschedule|set|change|spend|stay|visit(?!\s+duration\b)|"
    r"give|treat|classify|reorder|arrive|leave|I(?:'d| would) like)\b",
    re.IGNORECASE,
)
_RATIONALE_SENTENCE = re.compile(
    r"[^.!?;]*\b(?:is|are|was|were|be|been|seems?|looks?|feels?|sounds?|has|have|had|gets?|got|"
    r"might|may|could|would|will|can|should|"
    r"wants?|wanted|hates?|hated|loves?|loved|prefers?|preferred|needs?|needed|"
    r"think|thinks|worried|heard|hear)\b[^.!?;]*[.!]",
    re.IGNORECASE,
)
# A reason sentence that states a condition is not just a reason: keep it so the
# condition guard below still sees it.
_RATIONALE_CONDITION = re.compile(
    r"\b(?:if|unless|when|whenever|provided|as long as|in case|assuming|once|only)\b",
    re.IGNORECASE,
)
_NEGATED_REMOVAL_THEN_EDIT = re.compile(
    r"\s*(?:i\s+)?(?:do\s+not|don['’]?t|dont)\s+(?:want\s+to\s+)?(?:remove|delete|drop|skip|exclude)\s+"
    r"(?P<token>copilotplace\d+)\s*[,;:-]?\s*(?:(?:but|just|only|instead|rather)\s+)+"
    r"(?P<rest>[^.!?;]+?)\s*[.!]?\s*",
    re.IGNORECASE,
)
_REMOVAL_CONDITION = re.compile(
    r"\b(?:if|unless|when|whenever|provided|as long as|in case|assuming|once)\b", re.IGNORECASE
)
# "Visit B instead of A" names two places but asks for one swap.
_INSTEAD_OF = re.compile(r"\b(?:instead\s+of|rather\s+than)\b", re.IGNORECASE)
_COURTESY_EDIT_PREFIX = re.compile(
    r"\bI(?:'d|\u2019d| would) like to\s+(?=(?:keep|retain|lock|move|replace|swap|substitute|add|include|"
    r"remove|delete|exclude|skip|shorten|extend|reschedule|set|change|spend|stay|visit|give|treat|"
    r"classify|reorder|arrive|leave)\b)",
    re.IGNORECASE,
)


def request_edit_text(message: str) -> str:
    """Remove explicit non-edit annotations, without dropping unresolved edits."""
    text = re.sub(
        r"\b(?:keep|preserve|preserving|leave)\s+(?:the\s+)?"
        r"(?:other days|(?:rest|remaining|other)(?:\s+stops)?(?:\s+of\s+the\s+(?:seven-day\s+)?(?:trip|itinerary))?)"
        r"(?:\s+(?:unchanged|alone|as is))?\b",
        "",
        message,
        flags=re.I,
    )
    text = re.sub(
        r"(?:^|(?<=[.!?]))\s*(?:the\s+)?(?:coast|weather|forecast)\s+"
        r"(?:looks|is|seems)\s+(?:stormy|rainy|wet|windy)[.!?]",
        "",
        text,
        flags=re.I,
    )
    # A leading weather statement ("Day 5 has heavy rain, replace ...") is background, not a
    # second edit. Drop it, but keep its day for an edit that names no day ("replace it").
    match = _WEATHER_STATEMENT.match(text)
    if match is None or not text[match.end() :].strip():
        return text
    rest = text[match.end() :].strip()
    day = match.group("day") or match.group("day2")
    if day and not re.search(r"\bday\s*\d+\b", rest, re.I):
        rest = re.sub(r"\s*([.!?])?\s*$", lambda end: f" on day {day}{end.group(1) or ''}", rest, count=1)
    return rest


_WEATHER_WORD = (
    r"(?:a\s+|an\s+|some\s+)?(?:heavy\s+|light\s+|strong\s+|bad\s+|severe\s+)?"
    r"(?:rain|rainy|raining|storms?|stormy|thunderstorms?|wind|windy|snow|snowy|fog|foggy|wet|bad\s+weather)"
    r"(?:\s+(?:forecast|expected|warning|coming))?"
)
_WEATHER_STATEMENT = re.compile(
    r"\s*(?:"
    # "Day 5 has heavy rain", "on day 5 it is rainy", "day 5 looks stormy"
    r"(?:on\s+|for\s+)?day\s*(?P<day>\d+)\s+(?:it\s+)?(?:has|have|will\s+have|gets?|is\s+getting|is|looks|"
    r"will\s+be|is\s+forecast\s+to\s+(?:be|have)|is\s+going\s+to\s+(?:be|have))\s+" + _WEATHER_WORD + r"|"
    # "It will rain on day 5", "heavy rain on day 5", "there is a storm on day 5"
    r"(?:(?:it\s+will|it'?s\s+going\s+to|it'?ll)\s+(?:rain|storm|snow)(?:\s+heavily)?|"
    r"(?:there\s+(?:is|will\s+be)\s+)?" + _WEATHER_WORD + r")"
    r"(?:\s+(?:is\s+)?(?:expected\s+|forecast\s+)?(?:on|for)\s+day\s*(?P<day2>\d+))"
    r")\s*[,.;!?]\s*(?:so\s+)?",
    re.I,
)


def is_stop_removal_request(message: str) -> bool:
    text = _PRESENTATION_REMOVAL.sub("", message)
    text = _NEGATED_EDIT.sub("", text)
    return bool(_STOP_REMOVAL_REQUEST.search(text))


def is_stop_replacement_request(message: str) -> bool:
    return bool(_STOP_REPLACEMENT_REQUEST.search(message))


def unsupported_stop_removal(context: CopilotContextV1 | None = None) -> CopilotInterpretationV1:
    """A removal whose stop could not be resolved.

    The current (v2) workspace can remove a stop, so it asks which one. Legacy
    v1 contexts have no removal path and keep the honest refusal.
    """
    if not isinstance(context, CopilotContextV2):
        return CopilotInterpretationV1(
            state="unsupported",
            assistant_message=(
                "Removing or excluding an accepted stop is not enabled in this repair workflow. Nothing was changed."
            ),
            intents=(CopilotIntentV1(type="unsupported_request"),),
        )
    question = 'Which stop should I remove? Name it as it appears in your trip, for example "Remove Stearns Wharf".'
    return CopilotInterpretationV1(
        state="clarification_required",
        assistant_message=question + " Nothing was changed.",
        intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
    )


def _stop_removal_proposal(
    context: CopilotContextV1, instruction_text: str, places: list
) -> CopilotInterpretationV1 | None:
    """Resolve "remove X" / "I don't want to visit X" to one remove_stop intent.

    Only a single clause that names one place is resolved here; a compound
    request goes through the per-clause path, and a replacement stays a
    replacement. The optimizer and the evaluator still decide whether the trip
    without the stop is feasible.
    """
    if not isinstance(context, CopilotContextV2) or is_stop_replacement_request(instruction_text):
        return None
    if _INSTEAD_OF.search(instruction_text) or _NEGATED_REMOVAL.search(instruction_text):
        return None
    # "Skip X if the roads are closed" is conditional; the condition guard asks about it.
    if _REMOVAL_CONDITION.search(re.sub(r"\bif (?:possible|you can)\b", " ", instruction_text, flags=re.I)):
        return None
    match = _REMOVE_PLACE.search(instruction_text) or _DO_NOT_VISIT_PLACE.search(instruction_text)
    if match is None or len(set(re.findall(r"copilotplace\d+", instruction_text, re.I))) != 1:
        return None
    rest = instruction_text[: match.start()] + " " + instruction_text[match.end() :]
    if _EDIT_ACTION.search(re.sub(r"\bI(?:'d|’d| would) like\b|\bplease\b", " ", rest, flags=re.I)):
        return None
    # "Do not want to visit X for 75 minutes" rejects a length or a time, not the stop.
    if re.search(
        r"\b\d+\s*(?:min(?:ute)?s?|h(?:ou)?rs?)\b|\b(?:on|for)\s+day\s*\d|\b\d{1,2}(?::\d{2})?\s*(?:a\.?m|p\.?m)\b|\b(?:morning|afternoon|evening|tonight|today|tomorrow)\b",
        instruction_text,
        re.I,
    ):
        return None
    index = int(match["index"])
    if index >= len(places):
        return None
    place = places[index]
    name = str(place["name"])
    stop_id = str(place["place_id"])
    if place["route_status"] != "accepted_stop" or stop_id not in context.allowed_stop_ids:
        question = f"{name} is not in your current trip, so there is nothing to remove. Did you mean another stop?"
        return CopilotInterpretationV1(
            state="clarification_required",
            assistant_message=question + " Nothing was changed.",
            intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
        )
    day = next(
        (row["day"] for row in context.capabilities.get("stop_positions", ()) if row["stop_id"] == stop_id),
        None,
    )
    where = f" from Day {day}" if day is not None else ""
    return CopilotInterpretationV1(
        state="proposal_ready",
        assistant_message=(
            f"I prepared a change that removes {name}{where} with no replacement. "
            "I will check the new route and schedule on the map; nothing is saved until you accept it."
        ),
        intents=(CopilotIntentV1(type="remove_stop", target_stop_id=stop_id),),
        highlights=CopilotHighlightsV1(stop_ids=(stop_id,)),
    )


def _bounded_chinese_edit_request(context: CopilotContextV1, message: str) -> CopilotInterpretationV1 | None:
    """Resolve complete Chinese replacement/duration clauses through existing checks."""
    if not isinstance(context, CopilotContextV2) or not re.search(r"換成|换成|替換|替换|停留|分鐘|分钟", message):
        return None
    # Internal masking tokens must never be accepted as user-supplied place names.
    text = "" if re.search(r"COPILOTZHPLACE\d+", message, re.I) else message
    names = {}
    aliases = []
    for index, place in enumerate(context.known_places):
        token = f"COPILOTZHPLACE{index}"
        names[token] = str(place["name"])
        aliases.extend((str(alias), token) for alias in (place["name"], *place["aliases"]))
    for alias, token in sorted(aliases, key=lambda pair: len(pair[0]), reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(alias) + r"(?![A-Za-z0-9_])", token, text, flags=re.I)
    clauses = [part.strip() for part in re.split(r"[，,；;。.!?]+|並且|并且|而且|以及|並|并|且", text) if part.strip()]
    # A clause with no place, no edit word and no condition that states a
    # preference or reason only explains the request ("我們更喜歡海邊的自然保護區");
    # drop it when another clause edits. A clause that asks for something else
    # ("幫我預訂今晚的酒店", "把午餐變成免費") is a request, not an explanation.
    explained = [
        clause
        for clause in clauses
        if not (
            "COPILOTZHPLACE" not in clause
            and re.search(r"喜歡|喜欢|偏好|偏愛|偏爱|因為|因为|覺得|觉得|比較|比较|希望|擔心|担心|怕", clause)
            and not re.search(
                r"換|换|替|停留|改|刪|删|移|加|安排|調整|调整|保留|取消|去掉|不要|別|别|如果|若|假如|要是|除非|只要|一旦|的話|的话"
                r"|把|幫|帮|請|请|預訂|预订|訂|订|變成|变成|買|买|付",
                clause,
            )
        )
    ]
    if explained and len(explained) < len(clauses):
        clauses = explained
    normalized = []
    for clause in clauses:
        clause = " ".join(clause.split())
        # "第5天的 X 換成 Y" / "Day 5 的 X": the day label qualifies the stop.
        clause = re.sub(
            r"^((?:請|请)?\s*(?:把|將|将)?)\s*(?:第\s*\d+\s*天|day\s*\d+)\s*(?:的)?\s*(?=COPILOTZHPLACE)",
            r"\1",
            clause,
            flags=re.I,
        )
        replacement = re.fullmatch(
            r"(?:請|请)?\s*(?:把|將|将)?\s*(COPILOTZHPLACE\d+)\s*"
            r"(?:換成|换成|替換(?:為|成)|替换(?:为|成))\s*(COPILOTZHPLACE\d+)",
            clause,
        )
        duration_range = re.fullmatch(
            r"(?:請|请)?\s*(?:我想(?:要)?)?\s*(?:在|把|將|将)?\s*(COPILOTZHPLACE\d+)\s*(?:的)?\s*"
            r"(?:停留(?:時間|时间|時長|时长)?|遊覽|游览)\s*(?:設(?:為|置為)|设(?:为|置为)|改(?:為|为))?\s*"
            r"(\d+)\s*(?:到|至|[-–—])\s*(\d+)\s*(分鐘|分钟|小時|小时)",
            clause,
        )
        duration = re.fullmatch(
            r"(?:請|请)?\s*(?:把|將|将)?\s*(COPILOTZHPLACE\d+)\s*(?:的)?\s*"
            r"(?:停留(?:時間|时间|時長|时长)?|遊覽時間|游览时间)\s*"
            r"(?:設(?:為|置為)|设(?:为|置为)|改(?:為|为))\s*(\d+)\s*(分鐘|分钟|小時|小时)",
            clause,
        ) or re.fullmatch(
            r"(?:請|请)?\s*(?:在)?\s*(COPILOTZHPLACE\d+)\s*(?:停留|遊覽|游览)\s*"
            r"(\d+)\s*(分鐘|分钟|小時|小时)",
            clause,
        )
        if replacement:
            normalized.append(f"Replace {names[replacement[1]]} with {names[replacement[2]]}")
        elif duration_range:
            unit = "hours" if duration_range[4] in {"小時", "小时"} else "minutes"
            normalized.append(
                f"Give {names[duration_range[1]]} between {duration_range[2]} and {duration_range[3]} {unit}"
            )
        elif duration:
            unit = "hours" if duration[3] in {"小時", "小时"} else "minutes"
            normalized.append(f"Give {names[duration[1]]} {duration[2]} {unit}")
        elif not re.search(r"[\u3400-\u9fff]", clause):
            clause = re.sub(r"\bCOPILOTZHPLACE\d+\b", lambda match: names[match[0]], clause)
            normalized.append(clause)
        else:
            break
    else:
        if 1 <= len(normalized) <= MAX_INTENTS:
            resolved = _compound_proposal(context, tuple(normalized))
            if resolved is not None:
                return resolved
    question = "Please restate every requested edit with its stop name and exact replacement or duration; I could not safely resolve the complete request."
    return CopilotInterpretationV1(
        state="clarification_required",
        assistant_message=question + " Nothing was staged or changed.",
        intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
    )


# Local clarifications that only mean "the bounded parser could not read this
# wording" (a nickname, a spoken duration, a second clause, another language).
# A provider can still resolve these; its typed output is validated against the
# trip, previewed and confirmed like any other edit. Conditions, invalid days,
# contradictions and signed quantities stay local questions.
_PARSER_GAP_PREFIXES = (
    "Which accepted stop should I use",
    "Please restate every requested edit",
    "Please restate this one edit",
)
_SIGNED_QUANTITY = re.compile(r"\b(?:negative|minus)\b|(?<![\w:.])[-−]\s*\d|负|負", re.IGNORECASE)
# Actions outside trip editing. A clause asking for one is a real unsupported request, not wording.
_OFF_PRODUCT_ACTION = re.compile(
    r"\b(?:e-?mail|send|text|call|phone|book|buy|purchase|reserve|pay|share|print|notify|remind|post|upload|"
    r"export|download|tweet|message)\b|(?:发送|發送|邮件|郵件|预订|預訂|订票|訂票|购买|購買|付款)",
    re.IGNORECASE,
)
# Negation and conditions change what the edit means; the provider must not resolve them.
_NEGATION_OR_CONDITION = re.compile(
    r"\b(?:not|don['’]?t|dont|never|no|without|except|unless|if|when|whenever|until|in\s+case|"
    r"check-?in|check-?out|hotel|lunch|dinner|breakfast|meals?|free|price|cost|discount|tickets?)\b|"
    r"不|别|別|勿|如果|假如|要是|若|除非|下雨|当|當|午餐|晚餐|早餐|午饭|午飯|晚饭|晚飯|早饭|早飯|酒店|旅馆|旅館|"
    r"入住|退房|免费|免費|价格|價格|门票|門票|折扣",
    re.IGNORECASE,
)
# Chinese phrases that only ask to leave the rest of the trip as it is ("其他先別動", "别动其他天",
# "其他照舊"), or to remove without a replacement at the end of a clause ("…，不替换。"). They are
# context, not a negation of the edit; "不替换 Bixby" (do not replace Bixby) still is one.
_LEAVE_THE_REST = re.compile(
    r"(?:其他|其它|别的|別的)[^，。,.!！]{0,3}(?:别|別|不要|不用)\s*(?:动|動|改)|"
    r"(?:别|別|不要)\s*(?:动|動|改)\s*(?:其他|其它|别的|別的)[^，。,.!！]{0,3}|"
    r"(?:其他|其它)\s*照(?:旧|舊)|不\s*(?:替换|替換)(?=\s*(?:[，。,.!！]|$))|"
    # 别的 / 別處 mean "other" / "elsewhere", not "do not".
    r"(?:别|別)(?:的|处|處|人)"
)
_DAY_WORD = re.compile(r"\bday\b|\btomorrow\b|\bweekend\b|天|日", re.IGNORECASE)
# Numbers the traveler must restate, decided before any provider call: alternatives or spans
# ("60 or 90", "1-2"), decimals ("1.5 hours"), mixed units ("1 hour 30 minutes"), and a day
# named without a move ("90 minutes at the wharf on Day 5" may name the wrong day).
_CLOCK_SPAN = re.compile(r"\d:\d\d\s*(?:-|–|—|to)\s*\d|\d\s*(?:-|–|—|to)\s*\d{1,2}(?::\d\d)?\s*(?:am|pm)\b", re.I)
_AMBIGUOUS_NUMBER = re.compile(
    r"\d\s*(?:or|或者|或|到|至|~|-|–|—)\s*\d|\d\.\d|"
    r"\d\s*(?:hours?|hrs?|h|小时|小時)\s*(?:and\s*)?\d+\s*(?:minutes?|mins?|分)",
    re.IGNORECASE,
)
_MOVE_WORD = re.compile(r"\b(?:move|moves|shift|put|swap|switch|bring|push|reschedule|to)\b|移|挪|换到|換到|放到", re.I)


def _ambiguous_numbers(message: str) -> bool:
    if _AMBIGUOUS_NUMBER.search(_CLOCK_SPAN.sub(" ", message)):
        return True
    return bool(re.search(r"\bday\s*\d", message, re.IGNORECASE)) and not _MOVE_WORD.search(message)


# "about 90 minutes", "<=90", "90 minutes tops": an approximate amount is not a wording gap, so the
# provider is never asked to turn it into an exact value the traveler did not give.
_APPROXIMATE_QUANTITY = re.compile(
    r"\b(?:about|around|approx(?:imately)?|roughly|nearly|almost|over|under|more than|less than|at least|"
    r"at most|up to)\s*\d|[~≈≤≥<>]=?\s*\d|\d+\s*(?:min(?:ute)?s?|hours?|hrs?|h)?\s*(?:\+|tops\b|or so\b|max\b)",
    re.IGNORECASE,
)


def is_parser_gap(
    interpretation: CopilotInterpretationV1 | None, message: str, context: CopilotContextV1 | None = None
) -> bool:
    """True when a local clarification reflects parser coverage, not real ambiguity.

    A single edit qualifies with at most one number. A compound edit over several named places
    qualifies when no place gets two values of a kind; its provider output is later checked clause by
    clause (copilot_fidelity). A missing value (no day named at all), no known place, conflicting
    values and a clause the product cannot do all stay a local question, so the provider is never
    asked to fill in, combine or drop something the traveler did not say.
    """
    if interpretation is None or interpretation.state != "clarification_required":
        return False
    windows = re.sub(
        r"\d{1,2}(?::\d\d)?\s*(?:am|pm)?\s*(?:-|–|—|to)\s*\d{1,2}(?::\d\d)?\s*(?:am|pm)\b|"
        r"\d{1,2}:\d\d\s*(?:-|–|—|to)\s*\d{1,2}:\d\d",
        " WINDOW ",
        message,
        flags=re.IGNORECASE,
    )
    named = 1
    if context is not None:
        from .copilot_fidelity import named_places

        named = len(named_places(context, message))
        if named == 0:
            return False
    if named == 1 and len(re.findall(r"\d+(?::\d\d)?|WINDOW", windows)) > 1:
        # One stop may get one value of each kind ("move it to Day 7 and give it 75 minutes"), and a
        # move may name the day it leaves ("from Day 4 to Day 6"). Two values of one kind stay local.
        from .copilot_fidelity import _days, _durations, _numbers_as_digits

        text = _numbers_as_digits(message)
        days = len(re.findall(r"\bday\s*\d+|\b\d+(?:st|nd|rd|th)?\s+day\b|第\s*\d+\s*[天日]", text))
        moved_from = bool(re.search(r"\bfrom\s+(?:the\s+)?(?:day\s*\d|\w+\s+day)\b", text))
        tokens = len(re.findall(r"\d+(?::\d\d)?|WINDOW", windows))
        if not (
            days <= 1 + moved_from
            and len(_durations(text)) <= 1
            and windows.count("WINDOW") <= 1
            # A window and a duration on one stop stay local (boundary case B007).
            and not (_durations(text) and windows.count("WINDOW"))
            and tokens == days + len(_durations(text)) + windows.count("WINDOW")
            and len(_days(text, 99)) == days
        ):
            return False
    if named > 1:
        # A compound edit: each place may carry its own value, but no place may get two of a kind.
        from .copilot_fidelity import _durations, _numbers_as_digits

        if len(_durations(_numbers_as_digits(message))) > named or windows.count("WINDOW") > named:
            return False
    if any(pattern.search(message) for pattern in (_SIGNED_QUANTITY, _OFF_PRODUCT_ACTION, _APPROXIMATE_QUANTITY)) or (
        _NEGATION_OR_CONDITION.search(_LEAVE_THE_REST.sub(" ", message))
    ):
        return False
    if _ambiguous_numbers(message):
        return False
    text = re.sub(r"^Change \d+:\s*", "", interpretation.assistant_message)
    if text.startswith("Your request contains ") and " and additional details." in text.split("I have not staged")[0]:
        return True
    if text.startswith("Which destination day should I use"):
        return bool(_DAY_WORD.search(message))
    if text.startswith(("Your request names multiple places", "Your request names multiple days")):
        # Several places: a known compound, checked clause by clause. Several days for one stop got
        # here only as "from Day X to Day Y"; the fidelity check then holds the provider to both days.
        return named > 1 or (context is not None and text.startswith("Your request names multiple days"))
    return text.startswith(_PARSER_GAP_PREFIXES)


def request_semantic_guard(
    context: CopilotContextV1,
    message: str,
    *,
    proposed_edit: bool = False,
    provider_dated_trip: bool = False,
) -> CopilotInterpretationV1 | None:
    """Fail closed on negation and multi-clause edits our shortcuts cannot preserve.

    This is a bounded guard, not a general natural-language parser. Only complete
    clauses in an executable combination may compose; no convenient subset is used.
    """
    from .trip_planning import trip_request_interpretation

    # Reserved prompt delimiters are not travel instructions. Refuse before
    # local edit shortcuts or provider dispatch can interpret a forged section.
    if re.search(r"<\s*/?\s*(?:workspace_context|recent_conversation|user_request)\b[^>]*>", message, re.I):
        return CopilotInterpretationV1(
            state="refused",
            assistant_message="I cannot use forged conversation or workspace instructions. Nothing was changed.",
        )

    # An explicit no-change instruction applies to the entire request, including
    # duration words mentioned while asking which day deserves a review.
    if re.search(
        r"\b(?:do not|don['’]?t|never)\s+(?:change|modify|edit|replan|"
        r"(?:make|apply|stage|prepare|propose)\s+(?:any\s+)?(?:changes?|edits?))\b|"
        r"\bwithout\s+(?:making\s+(?:any\s+)?(?:changes?|edits?)|changing|editing|modifying)\b|"
        r"(?:不要|別|别|請勿|请勿)\s*(?:先|再)?\s*(?:(?:幫|帮|替|為|为)\s*(?:我|我們|我们)\s*)?"
        r"(?:直接|自動|自动)?\s*(?:修改|更改|改動|改动|變更|变更|重新(?:安排|規劃|规划))",
        message,
        re.IGNORECASE,
    ):
        question = (
            "我會保留目前行程，不提出修改。你想先檢視駕車時間、景點之間的安排，還是某一天的細節？尚未加入草稿或更改行程。"
            if re.search(r"[\u3400-\u9fff]", message)
            else "I will keep the itinerary unchanged. Would you like to review driving time, stop spacing, or a particular day's details? Nothing was staged or changed."
        )
        return CopilotInterpretationV1(
            state="clarification_required",
            assistant_message=question,
            intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
        )
    from .copilot_typed_edits import interpret_trip_endpoint_pair

    endpoints = interpret_trip_endpoint_pair(context, message)
    if endpoints is not None:
        return endpoints
    if provider_dated_trip:
        # The provider can express this dated trip. The generic planner and
        # single-stop parsers below would interpret its dates as unknown edits.
        return None
    removal = _single_stop_removal(context, message)
    if removal is not None:
        return removal
    trip = trip_request_interpretation(context, message)
    if trip is not None:
        return trip
    chinese = _bounded_chinese_edit_request(context, message)
    if chinese is not None:
        return chinese
    city_visit = re.fullmatch(
        r"\s*(?:can|could)\s+(?:you|we|i)\s+go\s+to\s+([a-z]+(?:[ -][a-z]+){0,4})\s*,?\s+"
        r"(?:as|because)\s+i\s+want\s+to\s+visit\s+(?:my|a)\s+friend\s+there[.!?]?\s*",
        message,
        re.I,
    )
    if city_visit:
        question = (
            f"Which day would you like to visit {city_visit[1]}? "
            "Please name a public meeting place or landmark so I can check the route."
        )
        return CopilotInterpretationV1(
            state="clarification_required",
            assistant_message=question,
            intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
        )
    if re.fullmatch(
        r"\s*(?:please\s+)?(?:keep|retain)\s+(?:the\s+)?"
        r"(?:original|same|current|accepted)\s+(?:plan|itinerary|trip)"
        r"(?:\s+(?:unchanged|as\s+is))?[.!]?\s*",
        message,
        re.IGNORECASE,
    ):
        return CopilotInterpretationV1(
            state="proposal_ready",
            assistant_message=(
                "Keep original leaves the current accepted itinerary unchanged. "
                "It requires a separate confirmation; no decision was recorded and no draft was changed."
            ),
            intents=(CopilotIntentV1(type="keep_original"),),
        )
    from .copilot_typed_edits import arrival_window_clarification

    clarification = arrival_window_clarification(message)
    if clarification is not None:
        return clarification
    text = request_edit_text(_PRESENTATION_REMOVAL.sub("", message))
    places = _matched_known_places(context, text)
    # Place names can themselves contain conjunctions (Redwood National and
    # State Parks); do not treat those words as a second instruction.
    instruction_text = text
    place_names = {}
    for index, place in enumerate(places):
        token = f"COPILOTPLACE{index}"
        place_names[token.lower()] = str(place["name"])
        for name in sorted((str(place["name"]), *place["aliases"]), key=len, reverse=True):
            instruction_text = re.sub(
                r"(?<!\w)" + re.escape(name) + r"(?!\w)", token, instruction_text, flags=re.IGNORECASE
            )
    # Numeric duration bounds form one value, while later conjunctions
    # still delimit independent requested edits.
    instruction_text = re.sub(
        r"\bbetween\s+(\d+)\s+and\s+(\d+)\s*(minutes?|hours?)\b", r"between \1 to \2 \3", instruction_text, flags=re.I
    )
    # "I don't want to remove X, just make it shorter": the negated removal only
    # names the stop that the real edit is about. Keep the positive clause and
    # point its pronoun at that stop, so the negation does not refuse the edit.
    negated_target = _NEGATED_REMOVAL_THEN_EDIT.fullmatch(instruction_text)
    if negated_target is not None and not _NEGATED_EDIT.search(negated_target["rest"]):
        instruction_text = re.sub(r"\b(?:it|that|there)\b", negated_target["token"], negated_target["rest"], flags=re.I)
        text = instruction_text
        for token, name in place_names.items():
            text = re.sub(re.escape(token), name, text, flags=re.I)
    removal = _stop_removal_proposal(context, instruction_text, places)
    if removal is not None:
        return removal
    # A conjunction joining clock bounds is part of one time-window value.
    instruction_text = re.sub(r"(\d{2}:\d{2})\s+and\s+(?=\d{2}:\d{2})", r"\1 to ", instruction_text, flags=re.I)
    instruction_text = re.sub(
        r"(\d{2}:\d{2})\s+and\s+(?=latest departure\b)", r"\1 with ", instruction_text, flags=re.I
    )
    # These exact clock phrases are values of one time-window edit. Keep other
    # verbs, clauses, place names and the original negation checks visible.
    instruction_text = re.sub(
        r"\b(?:arrive\s+(?:(?:at|not before)\s+)?|leave\s+by\s+)\d{2}:\d{2}\b",
        "COPILOTCLOCK",
        instruction_text,
        flags=re.I,
    )
    instruction_text = re.sub(
        r"(COPILOTCLOCK)\s*(?:,|and)\s*(?=COPILOTCLOCK\b)",
        r"\1 with ",
        instruction_text,
        flags=re.I,
    )
    # A leading day label within each clause qualifies its edit; its comma
    # is not a second request. Retain the day value for the typed order parser.
    instruction_text = re.sub(
        r"(^\s*|(?:\b(?:and|but|then|also)\b|[;,.!?])\s*)((?:(?:if possible|if you can)\s*,?\s*)?on\s+day\s+\d+)\s*,\s*",
        r"\1\2 ",
        instruction_text,
        flags=re.I,
    )
    # "I'd like to spend/visit/move ..." is one request: the courtesy phrase
    # introduces the following edit verb and is not a second edit.
    instruction_text = _COURTESY_EDIT_PREFIX.sub("", instruction_text)
    # "visit time", "our COPILOTPLACE0 visit": a noun naming the stop's slot,
    # not a second "visit" action.
    instruction_text = re.sub(
        r"\bvisit(?=\s+(?:time|times|duration|length|window|slot|hours?)\b)",
        "stopslot",
        instruction_text,
        flags=re.I,
    )
    instruction_text = re.sub(
        r"\b(our|the|my|your|this|that|copilotplace\d+)\s+visit\b",
        r"\1 stopslot",
        instruction_text,
        flags=re.I,
    )
    # A complete descriptive sentence ("Bixby is too risky in this weather.",
    # "Day 5 has too much driving.") explains the request; it contains no edit
    # and is not a second clause. Only drop it when another sentence carries
    # the edit, so a bare complaint still reaches the normal handling.
    sentences = re.split(r"(?<=[.!?])\s+", instruction_text.strip())
    if len(sentences) > 1:
        kept = [
            sentence
            for sentence in sentences
            if not _RATIONALE_SENTENCE.fullmatch(sentence)
            or _EDIT_ACTION.search(sentence)
            or _NEGATED_EDIT.search(sentence)
            or _RATIONALE_CONDITION.search(sentence)
        ]
        if kept and len(kept) < len(sentences) and any(_EDIT_ACTION.search(sentence) for sentence in kept):
            instruction_text = " ".join(kept)
    actions = [match.group().lower() for match in _EDIT_ACTION.finditer(instruction_text)]
    # A typed edit has no condition field. Preserve weather/event prerequisites
    # by asking, rather than silently proposing the unconditional subset.
    # Capability/feasibility courtesies still use the normal evaluated preview.
    condition_text = re.sub(
        r"\bif (?:possible|you can)(?=\s*[.!?]?$|\s*[,;]?\s+(?:on\s+day\s+\d+\s*,?\s*)?(?:please\s+)?"
        + _EDIT_ACTION.pattern
        + r")",
        "",
        instruction_text,
        flags=re.I,
    )
    # A hypothetical visit request has no event prerequisite of its own.
    # Leave any later condition or additional clause visible to the guards.
    condition_text = re.sub(
        r"^\s*what\s+if\s+I\s+(?:want\s+to\s+)?(?=(?:visit|add|include)\b)", "", condition_text, flags=re.I
    )
    # Unknown edit wording can still name a known stop. Its condition must
    # not disappear just because the action is outside the local verb list.
    if places or proposed_edit:
        condition_text = re.sub(r"^\s*(?:if possible\b\s*,?\s*|if you can\s*,\s*)", "", condition_text, flags=re.I)
    # Urgency/frequency courtesies are not event prerequisites.
    condition_text = re.sub(r"\b(?:at|for)\s+once\b", "", condition_text, flags=re.I)
    if (actions or places or proposed_edit) and re.search(
        r"\b(?:if|unless|when|provided|as long as|in case|on condition|assuming|"
        r"subject\s+to|as\s+soon\s+as|contingent\s+(?:on|upon)|"
        r"in\s+the\s+event(?:\s+that)?|so\s+long\s+as|only\s+with|"
        r"presuming|supposing|depending\s+on|conditional\s+(?:on|upon))\b|"
        r"\b(?:weather|traffic|parking|conditions)\s+permitting\b|"
        r"\bonce\s+(?=\w)|"
        # "before/after <event clause>" is a trigger ("after it rains", "before
        # the park closes"); "before/after <stop>" ("after the wharf", "before
        # both parks") is the stop order and goes to normal interpretation.
        r"\b(?:before|after)\s+(?:i|we|you|they|it|he|she)\b|"
        r"\b(?:before|after)\s+(?:the\s+)?(?:storms?|rain|weather|closures?|forecast|alerts?|warnings?|snow|fog|"
        r"wind|roads?|traffic|reopening|confirmation|hotel|check-?ins?|check-?outs?|arrival|departure|lunch|"
        r"dinner|breakfast|sunset|sunrise|dark|noon|midnight|dawn|dusk|work|school|flights?)\b|"
        r"\b(?:before|after)\s+(?:the\s+|our\s+|my\s+)?\w+(?:\s+\w+)?\s+"
        r"(?:is|are|was|were|gets?|got|opens?|closes?|clears?|stops?|ends?|starts?|rains?|improves?|passes?)\b",
        condition_text,
        re.I,
    ):
        question = (
            "Your edit includes a condition or event trigger that this workflow cannot evaluate. "
            "Should I propose the edit unconditionally, or wait until you confirm the condition is met?"
        )
        return CopilotInterpretationV1(
            state="clarification_required",
            assistant_message=question + " Nothing was staged or changed.",
            intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
        )
    negation = _NEGATED_EDIT.search(text)
    question = None
    clauses = [
        part.strip().lower()
        for part in re.split(
            r"\b(?:and|but|then|also)\b|[;,.!?]",
            instruction_text,
            flags=re.IGNORECASE,
        )
    ]
    clauses = [
        part
        for part in clauses
        if part
        and part
        not in {
            "please",
            "hi",
            "hello",
            "thanks",
            "thank you",
            "okay",
            "ok",
            "sure",
            "if possible",
            "if you can",
        }
    ]
    clauses = [part for part in clauses if not re.fullmatch(r"for copilotplace\d+", part)]
    # 'Remove A and replace it with B' is one replacement, not two edits.
    same_stop_replacement = (
        len(actions) >= 2
        and negation is None
        and actions[0] in {"remove", "delete"}
        and actions[1] in {"replace", "swap", "substitute"}
        and re.search(r"\b(?:replace|swap|substitute)\s+it\b", text, re.IGNORECASE)
    )
    replacement_pair = same_stop_replacement and len(actions) == 2 and len(clauses) == 2
    order = (
        re.fullmatch(
            r"(?:on\s+day\s+(?P<day>\d+)\s+)?(?:please\s+)?visit\s+copilotplace(?P<first>\d+)\s+"
            r"(?P<relation>before|after)\s+copilotplace(?P<second>\d+)",
            clauses[0],
            re.I,
        )
        if len(clauses) == 1
        else None
    )
    unhandled_clause = len(clauses) > 1 and bool(actions)
    if (len(actions) > 1 or unhandled_clause) and not replacement_pair:
        labels = ", ".join(dict.fromkeys(actions)) or "multiple clauses"
        # In the current workspace a removal clause resolves per clause like any
        # other edit. Legacy v1 contexts have no removal path and refuse it whole.
        if not isinstance(context, CopilotContextV2) and any(
            re.search(r"\b(?:remove|delete|exclude|skip)\s+copilotplace\d+\b", clause)
            and _NEGATED_EDIT.search(clause) is None
            and not (index == 0 and same_stop_replacement)
            for index, clause in enumerate(clauses)
        ):
            return CopilotInterpretationV1(
                state="unsupported",
                assistant_message=(
                    f"Your request contains {labels}. Removing or excluding an accepted stop is not enabled "
                    "in this repair workflow. No part of this combined request was staged or changed. "
                    "You can submit a supported edit separately; the removal will not be substituted with another operation."
                ),
                intents=(CopilotIntentV1(type="unsupported_request"),),
            )
        if negation is None and isinstance(context, CopilotContextV2) and 2 <= len(clauses) <= MAX_INTENTS:
            restored = []
            for clause in clauses:
                for token, name in place_names.items():
                    clause = clause.replace(token, name)
                restored.append(clause)
            combined = _compound_proposal(context, tuple(restored))
            if combined is not None:
                return combined
        question = (
            f"Your request contains {labels} and additional details. I have not staged any part "
            "because I cannot safely preserve every clause as one edit. Which single edit should I handle first?"
        )
    elif order is not None and negation is None and isinstance(context, CopilotContextV2):
        # Resolve the complete accepted day's order before a provider can drop,
        # reverse or substitute an edit. Reuse the existing typed batch checks.
        indexes = (int(order["first"]), int(order["second"]))
        if len(set(indexes)) == 2 and all(index < len(places) for index in indexes):
            first, second = (str(places[index]["place_id"]) for index in indexes)
            positions = context.capabilities.get("stop_positions", ())
            first_row = next((row for row in positions if row["stop_id"] == first), None)
            second_row = next((row for row in positions if row["stop_id"] == second), None)
            day = int(order["day"]) if order["day"] else first_row["day"] if first_row else None
            if first_row and second_row and first_row["day"] == second_row["day"] == day:
                day_rows = sorted(
                    (row for row in positions if row["day"] == day), key=lambda row: row["sequence_index"]
                )
                names = {str(place["place_id"]): str(place["name"]) for place in context.known_places}
                ordered = [row["stop_id"] for row in day_rows]
                ordered.remove(first)
                ordered.insert(ordered.index(second) + (order["relation"].lower() == "after"), first)
                if len(ordered) <= MAX_INTENTS and all(stop in names for stop in ordered):
                    resolved = _compound_proposal(
                        context,
                        tuple(
                            f"Set {names[stop]} to position {index + 1} on Day {day}"
                            for index, stop in enumerate(ordered)
                        ),
                    )
                    if resolved is not None:
                        return resolved
        question = (
            "Relative ordering needs two different accepted stops on the same accepted day. "
            "Please confirm those stops and their accepted day; no part was staged or changed."
        )
    elif (len(set(re.findall(r"copilotplace\d+", instruction_text, re.IGNORECASE))) or len(places)) > (
        2 if is_stop_replacement_request(text) or _INSTEAD_OF.search(text) else 1
    ) and actions:
        # Count places in the instruction itself: a place named only in a
        # dropped reason sentence ("sunset over Los Angeles") is not a target.
        question = "Your request names multiple places. Which single stop and edit should I handle first?"
    elif len(set(re.findall(r"\bday\s+(\d+)\b", text, re.IGNORECASE))) > 1 and actions:
        question = "Your request names multiple days. Which single destination day should I use?"
    elif negation is not None:
        if negation.group("action").lower() in {"remove", "delete", "exclude", "skip"} and len(places) == 1:
            place = places[0]
            stop_id = str(place["place_id"])
            if place["route_status"] == "accepted_stop" and stop_id in context.allowed_stop_ids:
                return CopilotInterpretationV1(
                    state="proposal_ready",
                    assistant_message=(
                        f"You asked not to remove {place['name']}. I prepared a keep-stop suggestion "
                        "for your review; nothing was changed automatically."
                    ),
                    intents=(CopilotIntentV1(type="keep_stop", target_stop_id=stop_id),),
                    highlights=CopilotHighlightsV1(stop_ids=(stop_id,)),
                )
        question = "I will not perform the edit you negated. What change, if any, should I propose instead?"
    if question is None:
        return None
    return CopilotInterpretationV1(
        state="clarification_required",
        assistant_message=question,
        intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
    )


# (clause number, the traveler's short answer, the asking turn) while a combined
# request is re-read to apply the answer to the one clause that asked.
_COMPOUND_RESUME: ContextVar[tuple[int, str, str] | None] = ContextVar("_COMPOUND_RESUME", default=None)
_COMPOUND_QUESTION = re.compile(r"^Change (\d+): .*No part of the combined request was staged or changed\.", re.S)


def resume_compound_clarification(
    context: CopilotContextV1, history: tuple[CopilotTurnV1, ...], message: str
) -> CopilotInterpretationV1 | None:
    """A short answer to one clause's question resumes the whole combined request.

    "Move Stearns Wharf to day 7 and swap Bixby" asks which replacement; "you
    choose" must then stage the move and the replacement together, not the
    replacement alone. Only a slot answer (no edit verb of its own) resumes.
    """
    if not isinstance(context, CopilotContextV2) or not history:
        return None
    last = history[-1]
    asked = _COMPOUND_QUESTION.match(last.assistant_message or "")
    if asked is None or last.interpretation is None or last.interpretation.state != "clarification_required":
        return None
    from .copilot_memory import is_slot_answer

    if not is_slot_answer(context, message):
        return None
    token = _COMPOUND_RESUME.set((int(asked[1]), message, last.turn_id))
    try:
        resumed = request_semantic_guard(context, last.user_message)
    finally:
        _COMPOUND_RESUME.reset(token)
    if resumed is None or resumed.state != "proposal_ready" or len(resumed.intents) < 2:
        return None
    return resumed


def _compound_proposal(context: CopilotContextV2, clauses: tuple[str, ...]) -> CopilotInterpretationV1 | None:
    """Compose only complete, individually resolved clauses; never guess a subset."""
    from .copilot_memory import answer_clause, guard_contextual_output, interpret_context_request

    resume = _COMPOUND_RESUME.get()
    parts = []
    for index, clause in enumerate(clauses, start=1):
        part = request_semantic_guard(context, clause) or interpret_context_request(context, clause)
        if part is not None and part.state != "proposal_ready" and resume is not None and resume[0] == index:
            part = answer_clause(context, clause, resume[1], resume[2]) or part
        if part is None:
            return None
        if part.state != "proposal_ready":
            return replace(
                part,
                assistant_message=f"Change {index}: {part.assistant_message} No part of the combined request was staged or changed.",
            )
        if not part.intents or sum(len(previous.intents) for previous in parts) + len(part.intents) > MAX_INTENTS:
            return None
        days = {int(day) for day in re.findall(r"\bday\s+(\d+)\b", clause, re.IGNORECASE)}
        for intent in part.intents:
            # A move names its destination day, not the stop's accepted day.
            if days and intent.target_stop_id is not None and intent.type != "move_day":
                accepted_day = next(
                    (
                        row["day"]
                        for row in context.capabilities["stop_positions"]
                        if row["stop_id"] == intent.target_stop_id
                    ),
                    None,
                )
                if days != {accepted_day}:
                    question = (
                        f"Change {index} names a different day, but this stop is accepted on Day {accepted_day}. "
                        "Should I keep its accepted day, or move the stop to the day you named? "
                        "No part of the combined request was staged or changed."
                    )
                    return CopilotInterpretationV1(
                        state="clarification_required",
                        assistant_message=question,
                        intents=(CopilotIntentV1(type="request_clarification", clarification_question=question),),
                    )
        parts.append(part)
    intents = tuple(
        CopilotIntentV2(**{**intent.as_dict(), "parameters": getattr(intent, "parameters", None)})
        for part in parts
        for intent in part.intents
    )
    resolved_highlights = [DeterministicCopilotAdapter._operation_highlights(context, intent) for intent in intents]
    highlights = CopilotHighlightsV1(
        **{
            name: tuple(dict.fromkeys(value for scoped in resolved_highlights for value in getattr(scoped, name)))
            for name in ("day_ids", "stop_ids", "segment_ids", "candidate_ids")
        }
    )
    result = CopilotInterpretationV2(
        state="proposal_ready",
        intents=intents,
        highlights=highlights,
        assistant_message=describe_proposal(context, intents)
        or f"I prepared all {len(intents)} requested changes as one combined suggestion. Nothing was staged or changed.",
    )
    return guard_contextual_output(context, result)


class CopilotContractError(ValueError):
    """A stable, non-provider-specific Copilot contract failure."""

    code = "copilot_interpretation_invalid"

    def __init__(self) -> None:
        super().__init__(self.code)


class CopilotAdapter(Protocol):
    provider_name: str

    async def interpret(
        self,
        *,
        context: CopilotContextV1,
        history: tuple[CopilotTurnV1, ...],
        message: str,
    ) -> CopilotInterpretationV1: ...


def validate_copilot_interpretation(
    *,
    context: CopilotContextV1,
    interpretation: CopilotInterpretationV1,
) -> CopilotInterpretationV1:
    """Fail closed unless an interpretation belongs to the current workspace universe."""

    _validate_context(context)
    versions = {
        CopilotInterpretationV1: "copilot-interpretation-v1",
        CopilotInterpretationV2: "copilot-interpretation-v2",
    }
    if type(interpretation) not in versions or interpretation.schema_version != versions[type(interpretation)]:
        raise CopilotContractError
    if interpretation.state not in ALLOWED_STATES:
        raise CopilotContractError
    if (
        type(interpretation.assistant_message) is not str
        or not interpretation.assistant_message.strip()
        or len(interpretation.assistant_message) > MAX_ASSISTANT_MESSAGE_CHARACTERS
        or any(pattern.search(interpretation.assistant_message) for pattern in _FALSE_EXECUTION_CLAIMS)
    ):
        raise CopilotContractError
    if type(interpretation.intents) is not tuple or len(interpretation.intents) > MAX_INTENTS:
        raise CopilotContractError
    if interpretation.permission not in {None, "external_booking_change"}:
        raise CopilotContractError
    if type(interpretation.highlights) is not CopilotHighlightsV1:
        raise CopilotContractError

    for intent in interpretation.intents:
        if type(intent) is not (
            CopilotIntentV2 if type(interpretation) is CopilotInterpretationV2 else CopilotIntentV1
        ):
            raise CopilotContractError
        _validate_intent(context, intent)
    _validate_highlights(context, interpretation.highlights)
    _validate_state_combination(interpretation)
    return interpretation


class DeterministicCopilotAdapter:
    """Rule-backed, network-free adapter for explicitly selected demo mode."""

    provider_name: str = "deterministic"
    provider_label: str = "Experimental demo — deterministic adapter"

    async def interpret(
        self,
        *,
        context: CopilotContextV1,
        history: tuple[CopilotTurnV1, ...],
        message: str,
    ) -> CopilotInterpretationV1:
        _validate_history(history)
        _validate_context(context)
        if type(message) is not str:
            raise CopilotContractError

        normalized = " ".join(message.lower().split())
        if len(message) > MAX_MESSAGE_CHARACTERS:
            return self._validated(
                context,
                CopilotInterpretationV1(
                    state="failed",
                    assistant_message=(f"{self.provider_label}: the message exceeds the 2,000-character limit."),
                ),
            )
        if not normalized:
            return self._clarification(
                context,
                "Tell me which day, stop, or trade-off to review.",
            )
        guarded = resume_compound_clarification(context, history, message) or request_semantic_guard(context, message)
        if guarded is not None:
            return self._validated(context, guarded)
        from .copilot_memory import interpret_context_request

        contextual = interpret_context_request(context, message)
        if contextual is not None:
            return self._validated(context, contextual)
        if any(term in normalized for term in ("book", "purchase", "pay", "cancel reservation")):
            return self._validated(
                context,
                CopilotInterpretationV1(
                    state="permission_required",
                    assistant_message=(
                        f"{self.provider_label}: booking changes are outside this Copilot and will not be executed."
                    ),
                    intents=(CopilotIntentV1(type="external_action_not_supported"),),
                    permission="external_booking_change",
                ),
            )
        if is_stop_removal_request(message) and not is_stop_replacement_request(message):
            return self._validated(context, unsupported_stop_removal(context))

        operation = self._operation_intent(normalized, context)
        if operation is not None:
            return self._validated(
                context,
                CopilotInterpretationV1(
                    state="proposal_ready",
                    assistant_message=(
                        f"{self.provider_label}: I interpreted this as {operation.type}. "
                        "Review the typed proposal before using the existing draft workflow; "
                        "nothing was activated automatically."
                    ),
                    intents=(operation,),
                    highlights=self._operation_highlights(context, operation),
                ),
            )

        if any(term in normalized for term in ("weather", "risk", "safer", "repair", "reduce driving", "easier")):
            guarded = request_semantic_guard(context, message, proposed_edit=True)
            if guarded is not None:
                return self._validated(context, guarded)
            preference = "reduce_contextual_risk"
            if "driv" in normalized or "easier" in normalized:
                preference = "reduce_driving"
            return self._validated(
                context,
                CopilotInterpretationV1(
                    state="proposal_ready",
                    assistant_message=(
                        f"{self.provider_label}: I found one registered, independently "
                        "evaluated repair. Use Compare or Evidence to inspect it, or ask "
                        "for a specific supported edit; nothing was changed automatically."
                    ),
                    intents=(
                        CopilotIntentV1(
                            type="review_registered_repair",
                            preference=preference,
                        ),
                    ),
                    highlights=self._selected_highlights(context),
                ),
            )
        place_clarification = known_place_clarification(context, message)
        if place_clarification is not None:
            assistant_message, question = place_clarification
            return self._validated(
                context,
                CopilotInterpretationV1(
                    state="clarification_required",
                    assistant_message=assistant_message,
                    intents=(
                        CopilotIntentV1(
                            type="request_clarification",
                            clarification_question=question,
                        ),
                    ),
                ),
            )
        return self._clarification(
            context,
            "Ask about a registered repair, a route trade-off, or keeping the original plan. "
            "Choose a day or stop to provide more context.",
        )

    def _operation_intent(
        self,
        normalized: str,
        context: CopilotContextV1,
    ) -> CopilotIntentV1 | None:
        named_place = matched_known_place(context, normalized)
        if named_place is not None and named_place["route_status"] == "discovery_only_route_validation_required":
            return None
        mentioned_stop = matched_known_place(
            context,
            normalized,
            route_status="accepted_stop",
        )
        mentioned_candidate = matched_known_place(
            context,
            normalized,
            route_status="registered_route_candidate",
        )
        stop_id = (
            str(mentioned_stop["place_id"])
            if mentioned_stop is not None and mentioned_stop["place_id"] in context.allowed_stop_ids
            else context.selected_stop_id
        )
        candidate_id = (
            str(mentioned_candidate["place_id"])
            if mentioned_candidate is not None and mentioned_candidate["place_id"] in context.allowed_candidate_ids
            else context.selected_candidate_id
        )
        if "keep" in normalized and ("stop" in normalized or mentioned_stop is not None) and stop_id is not None:
            return CopilotIntentV1(type="keep_stop", target_stop_id=stop_id)
        if "lock" in normalized and stop_id is not None:
            return CopilotIntentV1(type="lock_stop", target_stop_id=stop_id)
        if "flexible" in normalized and stop_id is not None:
            return CopilotIntentV1(type="mark_flexible", target_stop_id=stop_id)
        if "move" in normalized and stop_id is not None:
            day_match = re.search(r"\bday\s+(\d+)\b", normalized)
            if day_match is not None:
                day = int(day_match.group(1))
                if day in context.allowed_days:
                    return CopilotIntentV1(
                        type="move_day",
                        target_stop_id=stop_id,
                        destination_day=day,
                    )
        if "replace" in normalized and stop_id is not None and candidate_id is not None:
            return CopilotIntentV1(
                type="replace_nearby",
                target_stop_id=stop_id,
                candidate_id=candidate_id,
            )
        day_match = re.search(r"\bday\s+(\d+)\b", normalized)
        destination_day = int(day_match.group(1)) if day_match else context.selected_day
        if "add" in normalized and candidate_id is not None and destination_day in context.allowed_days:
            return CopilotIntentV1(
                type="add_candidate",
                destination_day=destination_day,
                candidate_id=candidate_id,
            )
        if "driv" in normalized or "route" in normalized:
            return CopilotIntentV1(type="route_feedback", preference="reduce_driving")
        return None

    def _clarification(
        self,
        context: CopilotContextV1,
        message: str,
    ) -> CopilotInterpretationV1:
        interpretation = CopilotInterpretationV1(
            state="clarification_required",
            assistant_message=f"{self.provider_label}: {message}",
            intents=(
                CopilotIntentV1(
                    type="request_clarification",
                    clarification_question=message,
                ),
            ),
            highlights=self._selected_highlights(context),
        )
        return self._validated(context, interpretation)

    @staticmethod
    def _selected_highlights(context: CopilotContextV1) -> CopilotHighlightsV1:
        return CopilotHighlightsV1(
            day_ids=(context.selected_day,) if context.selected_day is not None else (),
            stop_ids=(context.selected_stop_id,) if context.selected_stop_id is not None else (),
            segment_ids=((context.selected_segment_id,) if context.selected_segment_id is not None else ()),
            candidate_ids=((context.selected_candidate_id,) if context.selected_candidate_id is not None else ()),
        )

    @staticmethod
    def _operation_highlights(
        context: CopilotContextV1,
        operation: CopilotIntentV1,
    ) -> CopilotHighlightsV1:
        """Highlight the resolved proposal, not an unrelated prior selection."""

        if operation.type == "route_feedback":
            return DeterministicCopilotAdapter._selected_highlights(context)
        target_day = operation.destination_day
        if target_day is None and operation.target_stop_id is not None:
            target_day = next(
                (
                    row["day"]
                    for row in getattr(context, "capabilities", {}).get("stop_positions", ())
                    if row.get("stop_id") == operation.target_stop_id
                ),
                None,
            )
        return CopilotHighlightsV1(
            day_ids=((target_day,) if target_day is not None else ()),
            stop_ids=((operation.target_stop_id,) if operation.target_stop_id is not None else ()),
            candidate_ids=((operation.candidate_id,) if operation.candidate_id is not None else ()),
        )

    @staticmethod
    def _validated(
        context: CopilotContextV1,
        interpretation: CopilotInterpretationV1,
    ) -> CopilotInterpretationV1:
        return validate_copilot_interpretation(
            context=context,
            interpretation=interpretation,
        )


def _validate_context(context: CopilotContextV1) -> None:
    expected_schema = {CopilotContextV1: "copilot-context-v1", CopilotContextV2: "copilot-context-v2"}
    if type(context) not in expected_schema or context.schema_version != expected_schema[type(context)]:
        raise CopilotContractError
    if any(
        type(value) is not str or not value
        for value in (context.run_id, context.trip_id, context.session_id, context.accepted_plan_id)
    ):
        raise CopilotContractError
    if type(context.session_revision) is not int or context.session_revision < 0:
        raise CopilotContractError
    _validate_string_universe(context.allowed_stop_ids)
    _validate_string_universe(context.allowed_candidate_ids)
    _validate_string_universe(context.allowed_segment_ids)
    _validate_string_universe(context.allowed_alternative_ids)
    _validate_known_places(context.known_places)
    _validate_day_universe(context.allowed_days)
    if context.selected_stop_id is not None and context.selected_stop_id not in context.allowed_stop_ids:
        raise CopilotContractError
    if context.selected_candidate_id is not None and context.selected_candidate_id not in context.allowed_candidate_ids:
        raise CopilotContractError
    if context.selected_day is not None:
        if type(context.selected_day) is not int or context.selected_day not in context.allowed_days:
            raise CopilotContractError
    for selected in (context.selected_stop_id, context.selected_candidate_id):
        if selected is not None and type(selected) is not str:
            raise CopilotContractError
    if context.selected_segment_id is not None and context.selected_segment_id not in context.allowed_segment_ids:
        raise CopilotContractError
    if (
        context.selected_alternative_id is not None
        and context.selected_alternative_id not in context.allowed_alternative_ids
    ):
        raise CopilotContractError
    if type(context.draft_operations) is not tuple:
        raise CopilotContractError
    if any(type(operation) is not dict for operation in context.draft_operations):
        raise CopilotContractError
    if context.evaluated_proposal is not None and type(context.evaluated_proposal) is not dict:
        raise CopilotContractError
    if type(context) is CopilotContextV2:
        from .copilot_memory import validate_context_extensions

        try:
            validate_context_extensions(context)
        except (ValueError, TypeError, KeyError):
            raise CopilotContractError from None


def _validate_intent(context: CopilotContextV1, intent: CopilotIntentV1) -> None:
    if type(intent) not in {CopilotIntentV1, CopilotIntentV2} or intent.type not in ALLOWED_INTENT_TYPES:
        raise CopilotContractError
    if intent.type == "replan_trip":
        from .trip_planning import validate_trip_parameters

        if type(intent) is not CopilotIntentV2 or any(
            getattr(intent, key) is not None
            for key in ("target_stop_id", "destination_day", "candidate_id", "preference", "clarification_question")
        ):
            raise CopilotContractError
        try:
            validate_trip_parameters(intent.parameters)
        except (ValueError, TypeError, KeyError):
            raise CopilotContractError from None
        return
    if intent.type in TYPED_CHAT_OPERATIONS:
        if (
            type(intent) is not CopilotIntentV2
            or intent.target_stop_id not in context.allowed_stop_ids
            or any(
                getattr(intent, key) is not None
                for key in ("destination_day", "candidate_id", "preference", "clarification_question")
            )
        ):
            raise CopilotContractError
        try:
            validate_parameters(intent.type, intent.parameters)
        except (ValueError, TypeError, KeyError):
            raise CopilotContractError from None
        return
    if type(intent) is CopilotIntentV2 and intent.parameters is not None:
        raise CopilotContractError
    if intent.preference is not None and intent.preference not in ALLOWED_PREFERENCES:
        raise CopilotContractError
    if intent.target_stop_id is not None:
        if type(intent.target_stop_id) is not str or intent.target_stop_id not in context.allowed_stop_ids:
            raise CopilotContractError
    if intent.candidate_id is not None:
        if type(intent.candidate_id) is not str or intent.candidate_id not in context.allowed_candidate_ids:
            raise CopilotContractError
    if intent.destination_day is not None:
        if type(intent.destination_day) is not int or intent.destination_day not in context.allowed_days:
            raise CopilotContractError
    if intent.clarification_question is not None and (
        type(intent.clarification_question) is not str
        or not intent.clarification_question.strip()
        or len(intent.clarification_question) > MAX_ASSISTANT_MESSAGE_CHARACTERS
    ):
        raise CopilotContractError

    present = {
        name
        for name in (
            "target_stop_id",
            "destination_day",
            "candidate_id",
            "preference",
            "clarification_question",
        )
        if getattr(intent, name) is not None
    }
    allowed_required: dict[str, tuple[set[str], set[str]]] = {
        "review_registered_repair": ({"preference"}, set()),
        "keep_original": (set(), set()),
        "keep_stop": ({"target_stop_id"}, {"target_stop_id"}),
        "remove_stop": ({"target_stop_id"}, {"target_stop_id"}),
        "lock_stop": ({"target_stop_id"}, {"target_stop_id"}),
        "mark_flexible": ({"target_stop_id"}, {"target_stop_id"}),
        "move_day": (
            {"target_stop_id", "destination_day"},
            {"target_stop_id", "destination_day"},
        ),
        "route_feedback": ({"preference"}, {"preference"}),
        "replace_nearby": (
            {"target_stop_id", "candidate_id"},
            {"target_stop_id", "candidate_id"},
        ),
        "add_candidate": (
            {"destination_day", "candidate_id"},
            {"destination_day", "candidate_id"},
        ),
        "request_clarification": (
            {"clarification_question"},
            {"clarification_question"},
        ),
        "unsupported_request": (set(), set()),
        "external_action_not_supported": (set(), set()),
        "answer_question": (set(), set()),
    }
    allowed, required = allowed_required[intent.type]
    if not required <= present or not present <= allowed:
        raise CopilotContractError


def _validate_highlights(context: CopilotContextV1, highlights: CopilotHighlightsV1) -> None:
    _validate_day_universe(highlights.day_ids)
    _validate_string_universe(highlights.stop_ids)
    _validate_string_universe(highlights.segment_ids)
    _validate_string_universe(highlights.candidate_ids)
    if not set(highlights.day_ids) <= set(context.allowed_days):
        raise CopilotContractError
    if not set(highlights.stop_ids) <= set(context.allowed_stop_ids):
        raise CopilotContractError
    if not set(highlights.candidate_ids) <= set(context.allowed_candidate_ids):
        raise CopilotContractError
    if not set(highlights.segment_ids) <= set(context.allowed_segment_ids):
        raise CopilotContractError


def _validate_state_combination(interpretation: CopilotInterpretationV1) -> None:
    intent_types = {intent.type for intent in interpretation.intents}
    if interpretation.state == "permission_required":
        if (
            interpretation.permission != "external_booking_change"
            or len(interpretation.intents) != 1
            or intent_types != {"external_action_not_supported"}
        ):
            raise CopilotContractError
        return
    if interpretation.permission is not None:
        raise CopilotContractError
    if interpretation.state == "proposal_ready":
        if not interpretation.intents or not intent_types <= _PROPOSAL_INTENTS:
            raise CopilotContractError
    elif interpretation.state == "clarification_required":
        if intent_types - {"request_clarification"}:
            raise CopilotContractError
    elif interpretation.state == "unsupported":
        if intent_types - {"unsupported_request", "external_action_not_supported"}:
            raise CopilotContractError
    elif interpretation.state == "answered":
        # A read-only answer: exactly one marker intent, never a proposal or permission.
        if len(interpretation.intents) != 1 or intent_types != {"answer_question"}:
            raise CopilotContractError
    elif interpretation.intents:
        raise CopilotContractError


def _validate_string_universe(values: object) -> None:
    if type(values) is not tuple or any(type(value) is not str or not value for value in values):
        raise CopilotContractError
    if len(values) != len(set(values)):
        raise CopilotContractError


def _validate_day_universe(values: object) -> None:
    if type(values) is not tuple or any(type(value) is not int or value < 1 for value in values):
        raise CopilotContractError
    if len(values) != len(set(values)):
        raise CopilotContractError


def _validate_history(history: tuple[CopilotTurnV1, ...]) -> None:
    if type(history) is not tuple:
        raise CopilotContractError
    if any(type(turn) is not CopilotTurnV1 or turn.schema_version != "copilot-turn-v1" for turn in history):
        raise CopilotContractError


def _validate_known_places(values: object) -> None:
    if type(values) is not tuple or len(values) > 64:
        raise CopilotContractError
    seen: set[str] = set()
    fields = {"place_id", "name", "aliases", "categories", "region_id", "route_status"}
    for value in values:
        if type(value) is not dict or set(value) != fields:
            raise CopilotContractError
        place_id = value["place_id"]
        name = value["name"]
        aliases = value["aliases"]
        categories = value["categories"]
        region_id = value["region_id"]
        route_status = value["route_status"]
        if (
            type(place_id) is not str
            or not place_id
            or place_id in seen
            or type(name) is not str
            or not name.strip()
            or name != name.strip()
            or type(aliases) is not tuple
            or type(categories) is not tuple
            or any(type(item) is not str or not item.strip() for item in (*aliases, *categories))
            or len(aliases) != len({item.casefold() for item in aliases})
            or len(categories) != len({item.casefold() for item in categories})
            or region_id is not None
            and (type(region_id) is not str or not region_id)
            or route_status not in KNOWN_PLACE_ROUTE_STATUSES
        ):
            raise CopilotContractError
        seen.add(place_id)


def _single_stop_removal(context: CopilotContextV1, message: str) -> CopilotInterpretationV1 | None:
    if not isinstance(context, CopilotContextV2) or not context.capabilities.get("operations", {}).get(
        "remove_stop", {}
    ).get("preview_executable"):
        return None
    request = re.fullmatch(
        r"\s*(?:(?:can|could|would) you\s+)?(?:please\s+)?"
        r"(?:remove|skip|exclude|i\s+(?:do not|don['’]t)\s+want\s+to\s+(?:go to|visit|include))"
        r"\s+(?:the\s+)?(?P<place>[^,;!?]+?)(?:\s+from\s+(?:my|the|this)\s+(?:trip|itinerary))?[.!?]?\s*",
        message,
        re.I,
    ) or re.fullmatch(r"\s*(?:我)?(?:不想去|不要去|請跳過|请跳过)\s*(?P<place>[^，。！？；]+)[。！？]?\s*", message)
    if request is None:
        return None
    submitted_name = " ".join(request["place"].casefold().split())
    matches = [
        place
        for place in context.known_places
        if place["route_status"] == "accepted_stop"
        and place["place_id"] in context.allowed_stop_ids
        and submitted_name in {" ".join(name.casefold().split()) for name in (place["name"], *place["aliases"])}
    ]
    if len(matches) != 1:
        return None
    stop = matches[0]
    return CopilotInterpretationV1(
        state="proposal_ready",
        assistant_message=(
            f"Preview skipping {stop['name']} and checking the connecting road. "
            "The other stops, their days, and lodging will be kept, and nothing is saved until you accept."
        ),
        intents=(CopilotIntentV1(type="remove_stop", target_stop_id=stop["place_id"]),),
        highlights=CopilotHighlightsV1(stop_ids=(stop["place_id"],)),
    )


def _normalized_place_text(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def matched_known_place(
    context: CopilotContextV1,
    message: str,
    *,
    route_status: str | None = None,
) -> dict[str, object] | None:
    """Resolve one exact server-owned place name or alias from a user message."""

    matches = _matched_known_places(context, message, route_status=route_status)
    return matches[0] if len(matches) == 1 else None


def _matched_known_places(
    context: CopilotContextV1,
    message: str,
    *,
    route_status: str | None = None,
) -> list[dict[str, object]]:
    if route_status is not None and route_status not in KNOWN_PLACE_ROUTE_STATUSES:
        raise CopilotContractError
    normalized = _normalized_place_text(message)
    if not normalized:
        return []
    padded = f" {normalized} "
    matches: list[tuple[int, int, dict[str, object]]] = []
    for place in context.known_places:
        if route_status is not None and place["route_status"] != route_status:
            continue
        terms = (str(place["name"]), *(str(alias) for alias in place["aliases"]))
        for term in terms:
            term_normalized = _normalized_place_text(term)
            if term_normalized:
                for match in re.finditer(r"(?<!\w)" + re.escape(term_normalized) + r"(?!\w)", padded):
                    matches.append((match.start(), match.end(), place))
    # A longer name may contain a shorter alias, but a separate named place
    # elsewhere in the sentence must never disappear behind a longest match.
    unique = {
        str(place["place_id"]): place
        for start, end, place in matches
        if not any(
            other_start <= start and end <= other_end and other_end - other_start > end - start
            for other_start, other_end, _ in matches
        )
    }
    return list(unique.values())


def _only_labels_a_day(place: dict[str, object], message: str) -> bool:
    padded = f" {_normalized_place_text(message)} "
    found = [
        match
        for term in (str(place["name"]), *(str(alias) for alias in place["aliases"]))
        if _normalized_place_text(term)
        for match in re.finditer(r"(?<!\w)" + re.escape(_normalized_place_text(term)) + r"(?!\w)", padded)
    ]
    return bool(found) and all(re.match(r"\s+(?:day|days|leg)\b", padded[match.end() :]) for match in found)


def known_place_clarification(context: CopilotContextV1, message: str) -> tuple[str, str] | None:
    """Return safe local copy for one recognized place without claiming feasibility."""

    # "the Big Sur day" uses a place name as a day label, not as a place request.
    matches = [place for place in _matched_known_places(context, message) if not _only_labels_a_day(place, message)]
    place = matches[0] if len(matches) == 1 else None
    replaced = None
    if len(matches) == 2 and _INSTEAD_OF.search(message):
        accepted = [row for row in matches if row["route_status"] == "accepted_stop"]
        other = [row for row in matches if row["route_status"] != "accepted_stop"]
        if len(accepted) == 1 and len(other) == 1:
            place, replaced = other[0], accepted[0]
    if place is None:
        return None
    name = str(place["name"])
    status = place["route_status"]
    if replaced is not None and status != "registered_route_candidate":
        question = (
            f"I found {name} in the California statewide discovery catalog, but its road access "
            f"and route are not validated for this trip, so I cannot swap it in for {replaced['name']} yet. "
            f"Do you want to replace {replaced['name']} with a route-validated nearby option instead?"
        )
    elif status == "accepted_stop":
        question = f"{name} is already in this itinerary. Do you want to keep it, move it, or review its assigned day?"
    elif status == "registered_route_candidate":
        question = f"Do you want to add {name} or replace an existing stop with it, and on which day?"
    else:
        question = (
            f"I found {name} in the California statewide discovery catalog, but its road access "
            "and route are not validated for this trip. Do you want to evaluate adding it or "
            "replacing a stop, and which day should I check?"
        )
    return question + " Nothing was changed.", question
