"""Layer-2 Frozen Active Topic Map and Layer-4 Decision Micro-Cards with Retraction Tripwires.

Maintains prompt-cache stability on Layer 2 while surfacing longitudinal personal
topic recall on Layer 4:
- Layer 2 (``<dream_topic_map read_only="true">``): selects the most active/recent
  untainted personal topics that fit within the token budget (~250 tokens), then
  orders those selected topics stably by ``(epoch_inserted_seq ASC, topic_id ASC)``.
  Entries compare strictly by ``(topic_id, title, active_decisions_sha256)`` — never
  ``last_active_at_utc``, ``activation_score``, ``touch_count``, or ``summary_text`` —
  so routine turns produce zero deltas and keep ``diverged_at=none``. Mid-epoch
  additions and non-retraction decision updates append compact ``<topic_delta rev="k">``
  entries including the current ``NOW:`` decision summary, while deletion, merge,
  decision retraction, newly-tainted topics, person departure, or delta-cap overflow
  force an immediate clean rebake.
- Layer 4 (``<dream_recall_cards read_only="true">``): on verified
  human-to-TeamLead turns only, ranks up to Top-3 personal topics (with
  Active-Topic Suppression Guard for topics already visible in the active
  conversation) requiring a distinctive non-common match against topic structure
  (title/slug, tags, active decisions, or learned cues — strictly title/slug or
  cues for tainted topics; never summary-only filler words), and appends narrow
  deterministic Retraction/Supersession Tripwire Badges read directly from
  ``dream_topic_decisions``. Tainted topics omit ``NOW:`` and return their taint
  sources so callers record durable taint strictly after budget checks confirm
  the block is actually rendered.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Any, Optional
import unicodedata

from custom_agents.dream_cue_learning import redact_dream_text
from custom_agents.turn_provenance import (
    DREAM_RECALL_CARDS_TAG,
    DREAM_TOPIC_MAP_TAG,
    neutralize_fence_tags,
)
from custom_agents.verified_sender import sanitize_single_line_metadata
from ua_kernel.memory_sensitivity import SENSITIVE_LABEL, shown_as_sensitive
from storage.dream_topic_repository import (
    DreamDecisionRecord,
    DreamTopicRecord,
    SCOPE_KIND_PERSONAL,
    is_dream_combining_mark,
    tokenize_dream_text,
)

logger = logging.getLogger(__name__)

DEFAULT_DREAM_TOPIC_MAP_TOKEN_BUDGET = 250
DEFAULT_DREAM_TOPIC_MAP_MAX_TOPICS = 15
DEFAULT_DREAM_LAYER4_MAX_TOKENS = 320
MIN_DREAM_LAYER4_HEADROOM_TOKENS = 48
MAX_DREAM_LAYER4_CARDS = 3
MAX_DREAM_TRIPWIRE_BADGES = 3

TokenEstimator = Callable[[str], int]

# Common conversational, polite, and function words across languages excluded from
# distinctive topic/tripwire matching and headingless filing so everyday prompts
# ("can you ... please", "por favor", "してください", "请帮我", "주세요",
# "можешь ... для меня пожалуйста") never merge unrelated topics or propagate taint.
_COMMON_CONVERSATIONAL_WORDS: frozenset[str] = frozenset(
    {
        # English
        "about",
        "actually",
        "add",
        "after",
        "all",
        "also",
        "already",
        "always",
        "and",
        "another",
        "answer",
        "any",
        "app",
        "are",
        "ask",
        "back",
        "because",
        "been",
        "before",
        "being",
        "best",
        "brief",
        "build",
        "but",
        "can",
        "change",
        "changed",
        "chat",
        "check",
        "close",
        "code",
        "come",
        "continue",
        "conversation",
        "could",
        "current",
        "data",
        "day",
        "days",
        "decided",
        "decision",
        "default",
        "delete",
        "detail",
        "details",
        "did",
        "different",
        "does",
        "doing",
        "done",
        "draft",
        "each",
        "either",
        "else",
        "even",
        "ever",
        "every",
        "file",
        "files",
        "find",
        "first",
        "fix",
        "for",
        "forward",
        "from",
        "get",
        "give",
        "going",
        "good",
        "got",
        "great",
        "had",
        "has",
        "have",
        "hello",
        "help",
        "her",
        "here",
        "hers",
        "hey",
        "him",
        "his",
        "how",
        "info",
        "information",
        "instead",
        "internet",
        "into",
        "item",
        "items",
        "its",
        "just",
        "keep",
        "know",
        "last",
        "latest",
        "let",
        "like",
        "link",
        "list",
        "long",
        "look",
        "main",
        "make",
        "many",
        "may",
        "maybe",
        "message",
        "might",
        "mine",
        "month",
        "more",
        "much",
        "must",
        "need",
        "neither",
        "never",
        "new",
        "next",
        "not",
        "note",
        "notes",
        "nothing",
        "now",
        "off",
        "okay",
        "once",
        "one",
        "online",
        "only",
        "onto",
        "open",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "page",
        "per",
        "plan",
        "please",
        "primary",
        "project",
        "put",
        "question",
        "quick",
        "read",
        "ready",
        "really",
        "recent",
        "remove",
        "reply",
        "report",
        "review",
        "run",
        "said",
        "same",
        "say",
        "says",
        "search",
        "second",
        "see",
        "send",
        "service",
        "set",
        "shall",
        "she",
        "short",
        "should",
        "show",
        "since",
        "site",
        "some",
        "someone",
        "something",
        "soon",
        "sorry",
        "stack",
        "start",
        "status",
        "still",
        "stop",
        "store",
        "such",
        "summary",
        "sure",
        "switch",
        "system",
        "take",
        "task",
        "tasks",
        "tell",
        "test",
        "tests",
        "than",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "thread",
        "through",
        "time",
        "today",
        "tomorrow",
        "too",
        "tool",
        "topic",
        "try",
        "under",
        "until",
        "update",
        "upon",
        "use",
        "used",
        "using",
        "very",
        "want",
        "was",
        "way",
        "web",
        "week",
        "well",
        "were",
        "what",
        "whatever",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "work",
        "working",
        "would",
        "write",
        "yeah",
        "year",
        "yes",
        "yesterday",
        "yet",
        "you",
        "your",
        "yours",
        # Spanish
        "ahora",
        "algo",
        "alguno",
        "alguna",
        "aqui",
        "aquí",
        "aunque",
        "ayer",
        "ayuda",
        "ayudame",
        "ayúdame",
        "ayudar",
        "ayudarme",
        "busca",
        "buscar",
        "buscarme",
        "como",
        "cómo",
        "con",
        "crea",
        "cual",
        "cuál",
        "cuando",
        "cuándo",
        "dame",
        "decirme",
        "del",
        "desde",
        "dime",
        "donde",
        "dónde",
        "entre",
        "era",
        "esa",
        "esas",
        "escribe",
        "escribir",
        "escribirme",
        "ese",
        "eso",
        "esos",
        "esta",
        "está",
        "estan",
        "están",
        "estas",
        "este",
        "esto",
        "estos",
        "explica",
        "explicar",
        "explicarme",
        "favor",
        "fue",
        "gracias",
        "hacer",
        "hacerme",
        "hacia",
        "hasta",
        "hay",
        "hola",
        "hoy",
        "las",
        "les",
        "los",
        "manana",
        "mañana",
        "mas",
        "más",
        "mira",
        "mis",
        "mismo",
        "misma",
        "mostrarme",
        "muestra",
        "muy",
        "necesita",
        "necesitas",
        "necesito",
        "nos",
        "nunca",
        "otra",
        "otras",
        "otro",
        "otros",
        "para",
        "pedir",
        "pero",
        "podrias",
        "podrías",
        "por",
        "porque",
        "puede",
        "pueden",
        "puedes",
        "puedo",
        "que",
        "qué",
        "quien",
        "quién",
        "quieres",
        "quiero",
        "quisiera",
        "revisa",
        "saber",
        "ser",
        "siempre",
        "sin",
        "sino",
        "sobre",
        "solo",
        "sólo",
        "son",
        "sus",
        "tambien",
        "también",
        "tengo",
        "tiene",
        "tienes",
        "toda",
        "todas",
        "todo",
        "todos",
        "tus",
        "una",
        "unas",
        "uno",
        "unos",
        "ver",
        # Russian
        "без",
        "будет",
        "будут",
        "был",
        "была",
        "были",
        "было",
        "быть",
        "вам",
        "вас",
        "ваш",
        "весь",
        "все",
        "всё",
        "всем",
        "всех",
        "вся",
        "вчера",
        "где",
        "для",
        "его",
        "если",
        "есть",
        "еще",
        "ещё",
        "завтра",
        "зачем",
        "здесь",
        "или",
        "как",
        "кого",
        "когда",
        "кому",
        "кто",
        "между",
        "меня",
        "мне",
        "мной",
        "могу",
        "можешь",
        "можете",
        "можно",
        "мои",
        "мой",
        "мое",
        "моё",
        "моя",
        "над",
        "надо",
        "найди",
        "нам",
        "напиши",
        "нас",
        "наш",
        "нет",
        "нужно",
        "она",
        "они",
        "оно",
        "очень",
        "перед",
        "под",
        "подскажи",
        "пожалуйста",
        "покажи",
        "помоги",
        "помогите",
        "после",
        "почему",
        "при",
        "привет",
        "про",
        "проверь",
        "расскажи",
        "свой",
        "сделай",
        "сегодня",
        "сейчас",
        "скажи",
        "спасибо",
        "также",
        "там",
        "твой",
        "тоже",
        "только",
        "тут",
        "уже",
        "хочу",
        "через",
        "что",
        "чтобы",
        "эта",
        "эти",
        "это",
        "этого",
        "этой",
        "этот",
        # French & German
        "aber",
        "auch",
        "auf",
        "aus",
        "avec",
        "bei",
        "bitte",
        "bonjour",
        "ces",
        "cet",
        "cette",
        "comment",
        "danke",
        "dans",
        "das",
        "dem",
        "den",
        "der",
        "des",
        "die",
        "donc",
        "ein",
        "eine",
        "einem",
        "einen",
        "einer",
        "est",
        "fur",
        "für",
        "haben",
        "hallo",
        "hat",
        "heute",
        "ich",
        "ihr",
        "ist",
        "kannst",
        "konnen",
        "können",
        "les",
        "mais",
        "mein",
        "meine",
        "merci",
        "mes",
        "mich",
        "mir",
        "mit",
        "mochte",
        "möchte",
        "moi",
        "mon",
        "morgen",
        "nach",
        "nicht",
        "noch",
        "nous",
        "oder",
        "par",
        "peux",
        "plait",
        "plaît",
        "plus",
        "pour",
        "pourquoi",
        "pouvez",
        "quand",
        "que",
        "qui",
        "quoi",
        "salut",
        "schon",
        "sehr",
        "ses",
        "sie",
        "sil",
        "sind",
        "son",
        "sont",
        "sur",
        "svp",
        "tes",
        "ton",
        "tous",
        "tout",
        "tres",
        "très",
        "uber",
        "über",
        "und",
        "une",
        "uns",
        "veuillez",
        "von",
        "vous",
        "wann",
        "war",
        "warum",
        "was",
        "wer",
        "wie",
        "wir",
        "wurde",
        "würde",
        # Portuguese
        "agora",
        "ajuda",
        "ajudar",
        "ajude",
        "algum",
        "alguma",
        "amanha",
        "amanhã",
        "apenas",
        "aquela",
        "aquele",
        "aqui",
        "ate",
        "até",
        "criar",
        "das",
        "dizer",
        "dos",
        "escrever",
        "essa",
        "essas",
        "esse",
        "esses",
        "estar",
        "fazer",
        "foi",
        "hoje",
        "isso",
        "isto",
        "mais",
        "meu",
        "meus",
        "minha",
        "minhas",
        "mostrar",
        "muito",
        "nas",
        "nossa",
        "nosso",
        "obrigada",
        "obrigado",
        "ola",
        "olá",
        "olhar",
        "onde",
        "ontem",
        "outra",
        "outras",
        "outro",
        "outros",
        "pela",
        "pelo",
        "pode",
        "podem",
        "poderia",
        "pra",
        "precisa",
        "preciso",
        "procurar",
        "quais",
        "qual",
        "quando",
        "quem",
        "queria",
        "quero",
        "quê",
        "sao",
        "são",
        "sem",
        "seu",
        "seus",
        "somente",
        "sua",
        "suas",
        "tambem",
        "também",
        "tem",
        "tenho",
        "ter",
        "umas",
        "uns",
        "voce",
        "você",
        "voces",
        "vocês",
        # Italian
        "adesso",
        "aiutami",
        "aiutare",
        "aiuto",
        "altra",
        "altre",
        "altri",
        "altro",
        "anche",
        "avere",
        "bisogno",
        "cercare",
        "che",
        "chi",
        "ciao",
        "controllare",
        "cosa",
        "degli",
        "della",
        "delle",
        "dello",
        "dire",
        "domani",
        "dove",
        "essere",
        "fare",
        "favore",
        "fra",
        "grazie",
        "ieri",
        "mai",
        "mia",
        "mie",
        "miei",
        "mio",
        "molto",
        "mostrare",
        "nei",
        "nel",
        "nella",
        "nelle",
        "nostra",
        "nostro",
        "oggi",
        "ora",
        "perche",
        "perché",
        "pero",
        "però",
        "piu",
        "più",
        "potete",
        "potresti",
        "puoi",
        "qualcosa",
        "quale",
        "quali",
        "quella",
        "quello",
        "questa",
        "queste",
        "questi",
        "questo",
        "qui",
        "salve",
        "sapere",
        "scrivere",
        "senza",
        "serve",
        "sono",
        "sopra",
        "sotto",
        "spiegare",
        "stessa",
        "stesso",
        "tra",
        "trovare",
        "tua",
        "tuo",
        "tutta",
        "tutte",
        "tutti",
        "tutto",
        "vedere",
        "voglio",
        "vorrei",
        # Japanese polite, auxiliary, and grammatical bigrams
        "あり",
        "ある",
        "あれ",
        "いた",
        "いて",
        "いま",
        "いる",
        "いし",
        "えて",
        "えま",
        "お願",
        "から",
        "きま",
        "くだ",
        "ここ",
        "こと",
        "これ",
        "さい",
        "され",
        "した",
        "して",
        "しま",
        "しょ",
        "すか",
        "すが",
        "する",
        "せん",
        "そこ",
        "それ",
        "たい",
        "ださ",
        "ため",
        "つい",
        "って",
        "てい",
        "てく",
        "ても",
        "でき",
        "でし",
        "です",
        "どう",
        "どこ",
        "どれ",
        "ない",
        "なっ",
        "など",
        "なり",
        "なる",
        "につ",
        "ので",
        "のに",
        "まし",
        "ます",
        "ませ",
        "まで",
        "もの",
        "もら",
        "よう",
        "ょう",
        "らえ",
        "られ",
        "りま",
        "れる",
        "んで",
        "願い",
        # Chinese polite, auxiliary, and grammatical bigrams
        "一下",
        "一些",
        "不是",
        "今天",
        "关于",
        "可以",
        "吗",
        "因为",
        "如果",
        "如何",
        "帮我",
        "帮忙",
        "您好",
        "你好",
        "怎么",
        "怎样",
        "想要",
        "感谢",
        "我们",
        "或者",
        "所以",
        "但是",
        "什么",
        "他们",
        "你们",
        "已经",
        "希望",
        "明天",
        "是否",
        "昨天",
        "没有",
        "正在",
        "现在",
        "自己",
        "能否",
        "还有",
        "这个",
        "这些",
        "那个",
        "那些",
        "请帮",
        "请问",
        "谢谢",
        "非常",
        "需要",
        "麻烦",
        "就是",
        "然后",
        # Korean polite, auxiliary, and grammatical bigrams
        "가요",
        "감사",
        "그래",
        "그리",
        "까지",
        "까요",
        "나요",
        "내일",
        "니다",
        "대한",
        "대해",
        "떻게",
        "래서",
        "려주",
        "리고",
        "무엇",
        "부터",
        "부탁",
        "세요",
        "습니",
        "안녕",
        "알려",
        "어떻",
        "어요",
        "어제",
        "없어",
        "에서",
        "오늘",
        "으로",
        "인가",
        "있나",
        "있어",
        "주세",
        "지만",
        "탁합",
        "탁해",
        "하세",
        "하지",
        "할까",
        "합니",
        "해주",
        "해요",
    }
)


def _default_estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _clean_single_line(value: Any, *, max_chars: int = 100) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return sanitize_single_line_metadata(
        neutralize_fence_tags(redact_dream_text(raw)),
        fallback="",
        max_chars=max_chars,
    )


def _short_iso_date(raw_iso: Optional[str]) -> str:
    text = str(raw_iso or "").strip()
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        return text[:10]
    return text[:16] if text else "unknown"


def _is_nonspaced_script_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana & Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0x0E00 <= code <= 0x0E7F  # Thai
    )


def _is_nonspaced_token(tok: str) -> bool:
    return any(_is_nonspaced_script_char(ch) for ch in tok)


def _is_supported_filing_script_char(ch: str) -> bool:
    """Return True for alphabetic characters in scripts covered by the filing common-word list."""

    code = ord(ch)
    return (
        (0x0041 <= code <= 0x024F)  # Latin (English, Spanish, French, German, Portuguese, Italian)
        or (0x1E00 <= code <= 0x1EFF)  # Latin Extended Additional
        or (0x0400 <= code <= 0x052F)  # Cyrillic (Russian)
        or (0x3040 <= code <= 0x30FF)  # Japanese Hiragana & Katakana
        or (0x3400 <= code <= 0x4DBF)  # CJK Extension A
        or (0x4E00 <= code <= 0x9FFF)  # CJK Unified Ideographs
        or (0xAC00 <= code <= 0xD7AF)  # Hangul Syllables
        or (0x1100 <= code <= 0x11FF)  # Hangul Jamo
        or (0x3130 <= code <= 0x318F)  # Hangul Compatibility Jamo
    )


def _has_unsupported_filing_script(text: str) -> bool:
    """Return True when ``text`` uses an alphabetic script without a common-word list (e.g. Arabic, Thai, Hindi)."""

    norm = unicodedata.normalize("NFKC", str(text or ""))
    for ch in norm:
        if ch.isalpha() and not _is_supported_filing_script_char(ch):
            return True
    return False


def _is_distinctive_token(tok: str) -> bool:
    if not tok or tok.isdigit():
        return False
    if tok in _COMMON_CONVERSATIONAL_WORDS:
        return False
    if _is_nonspaced_token(tok):
        return len(tok) >= 2
    return len(tok) >= 3


def _distinctive_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize_dream_text(text) if _is_distinctive_token(tok)}


def extract_distinctive_tokens(text: str) -> set[str]:
    """Return distinctive subject tokens excluding multilingual polite/function words."""

    return _distinctive_tokens(text)


def _count_effective_word_units(overlap: set[str], reference_text: str) -> int:
    """Count matched subject word units without double-counting overlapping 2-char CJK pieces.

    Space-delimited tokens count as 1 unit each. Non-spaced script bigrams (CJK/Hangul/Thai)
    are greedily packed along non-overlapping grapheme spans in ``reference_text`` so a single
    3-character phrase (producing 2 overlapping bigrams) counts as 1 unit, not 2.
    """

    if not overlap:
        return 0
    spaced_count = sum(1 for tok in overlap if not _is_nonspaced_token(tok))
    nonspaced_overlap = {tok for tok in overlap if _is_nonspaced_token(tok)}
    if not nonspaced_overlap:
        return spaced_count

    norm = unicodedata.normalize("NFKC", str(reference_text or "")).casefold()
    nonspaced_units = 0
    cur_run: list[str] = []

    def _flush_run() -> None:
        nonlocal nonspaced_units
        if not cur_run:
            return
        if len(cur_run) == 1:
            if cur_run[0] in nonspaced_overlap:
                nonspaced_units += 1
        else:
            idx = 0
            limit = len(cur_run) - 1
            while idx < limit:
                if (cur_run[idx] + cur_run[idx + 1]) in nonspaced_overlap:
                    nonspaced_units += 1
                    idx += 2
                else:
                    idx += 1
        cur_run.clear()

    for ch in norm:
        if is_dream_combining_mark(ch):
            if cur_run:
                cur_run[-1] += ch
        elif _is_nonspaced_script_char(ch) and ch.isalnum():
            cur_run.append(ch)
        else:
            _flush_run()
    _flush_run()
    return spaced_count + nonspaced_units


def texts_share_distinctive_subject(
    text_a: str,
    text_b: str,
    *,
    min_units: int = 2,
    min_coverage: float = 0.50,
    coverage_denominator: str = "shorter",
) -> bool:
    """Return True only when two texts share real non-common subject words with sufficient coverage.

    Requires BOTH at least ``min_units`` non-overlapping distinctive word units AND shared
    distinctive tokens covering at least ``min_coverage`` of either the shorter text's
    distinctive tokens (``coverage_denominator='shorter'``, used for opening messages) or
    the candidate topic's distinctive tokens (``coverage_denominator='candidate'``, used
    for mid-conversation topic switches). For scripts without a common-word list (e.g.
    Arabic, Thai, Hindi), returns ``False`` so headingless filing creates a new topic
    instead of merging on unindexed request phrasing; slug, alias, tag, and same-conversation
    continuity still apply.
    """

    if _has_unsupported_filing_script(text_a) or _has_unsupported_filing_script(text_b):
        return False
    toks_a = _distinctive_tokens(text_a)
    toks_b = _distinctive_tokens(text_b)
    if not toks_a or not toks_b:
        return False
    overlap = toks_a & toks_b
    if not overlap:
        return False
    denom = len(toks_b) if coverage_denominator == "candidate" else min(len(toks_a), len(toks_b))
    if denom <= 0:
        return False
    if (float(len(overlap)) / float(denom)) < float(min_coverage):
        return False
    units = min(
        _count_effective_word_units(overlap, text_a),
        _count_effective_word_units(overlap, text_b),
    )
    return units >= int(min_units)


def topic_matches_query_distinctively(
    topic: DreamTopicRecord,
    *,
    query_tokens: set[str],
    active_decisions: Sequence[DreamDecisionRecord] = (),
    matched_cues: Sequence[str] = (),
    strict_tainted: bool = True,
) -> bool:
    """Relevance gate requiring a distinctive structural match (never summary-only filler words).

    - Non-spaced scripts (CJK/Thai) keep 2-character tokens while excluding common polite
      and grammatical bigrams; space-delimited scripts require >=3 characters and exclude
      multilingual common conversational/function words.
    - Exact title or exact tag token containment is always accepted (supporting short
      or common-word titles such as 'Code Review', 'Project Plan', 'CI', 'Go UI',
      and CJK titles).
    - Tainted topics under automatic Layer-4 injection (``strict_tainted=True``)
      require a strong match: a learned cue, exact full title containment, OR shared
      distinctive title tokens covering at least 50% of the title's distinctive tokens
      and at least two non-overlapping word units (never counting overlapping 2-char
      pieces as two separate words).
    """

    if not query_tokens:
        return False

    title_all_tokens = set(tokenize_dream_text(topic.title))
    exact_title_match = bool(title_all_tokens) and title_all_tokens.issubset(query_tokens)
    exact_tag_match = any(
        not (
            ":" in str(tag)
            and str(tag).split(":", 1)[0].strip().lower()
            in {"tool", "worker", "sched", "repo", "pr", "issue", "obj", "kb"}
        )
        and bool(tt := set(tokenize_dream_text(str(tag))))
        and tt.issubset(query_tokens)
        for tag in (topic.tags or ())
    )

    distinctive_query = {tok for tok in query_tokens if _is_distinctive_token(tok)}
    title_only_tokens = _distinctive_tokens(topic.title)
    slug_tokens = _distinctive_tokens(topic.slug)
    title_tokens = title_only_tokens | slug_tokens
    cue_tokens: set[str] = set()
    for cue in matched_cues or ():
        cue_tokens.update(_distinctive_tokens(str(cue)))

    is_tainted = bool(topic.external_content_tainted) or any(
        bool(d.external_content_tainted) for d in active_decisions
    )
    if is_tainted:
        if bool(distinctive_query & cue_tokens) or exact_title_match:
            return True
        if strict_tainted:
            tainted_title_tokens = title_only_tokens or slug_tokens
            if not tainted_title_tokens:
                return False
            overlap = distinctive_query & tainted_title_tokens
            if not overlap:
                return False
            coverage = float(len(overlap)) / float(len(tainted_title_tokens))
            if coverage < 0.50:
                return False
            if len(tainted_title_tokens) == 1:
                only_tok = next(iter(overlap))
                return not _is_nonspaced_token(only_tok)
            ref_title = topic.title if title_only_tokens else topic.slug
            return _count_effective_word_units(overlap, ref_title) >= 2
        return exact_tag_match or bool(distinctive_query & title_tokens)

    if exact_title_match or exact_tag_match:
        return True
    if not distinctive_query:
        return False

    tag_tokens: set[str] = set()
    for tag in topic.tags or ():
        raw_tag = str(tag or "").strip()
        if not raw_tag:
            continue
        if ":" in raw_tag:
            prefix = raw_tag.split(":", 1)[0].strip().lower()
            if prefix in {"tool", "worker", "sched", "repo", "pr", "issue", "obj", "kb"}:
                continue
        tag_tokens.update(_distinctive_tokens(raw_tag))
    dec_tokens: set[str] = set()
    for dec in active_decisions:
        if dec.status == "active" and dec.statement_kind == "assert" and not dec.external_content_tainted:
            dec_tokens.update(_distinctive_tokens(f"{dec.decision_key} {dec.decision_text}"))

    return bool(distinctive_query & (title_tokens | tag_tokens | dec_tokens | cue_tokens))


def wrap_dream_topic_map_block(body: str) -> str:
    """Wrap the Layer-2 Frozen Active Topic Map in a read-only structural fence."""

    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<{DREAM_TOPIC_MAP_TAG} read_only="true">\n{safe_body}\n</{DREAM_TOPIC_MAP_TAG}>'


def wrap_dream_recall_cards_block(body: str) -> str:
    """Wrap Layer-4 decision micro-cards and retraction badges in a read-only structural fence."""

    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<{DREAM_RECALL_CARDS_TAG} read_only="true">\n{safe_body}\n</{DREAM_RECALL_CARDS_TAG}>'


def compute_active_decisions_sha256(decisions: Sequence[DreamDecisionRecord]) -> str:
    """Deterministic digest of a topic's active untainted assert decisions only."""

    canonical_items = sorted(
        (
            str(d.decision_key or "").strip(),
            _clean_single_line(d.decision_text, max_chars=240),
        )
        for d in decisions
        if d.status == "active"
        and d.statement_kind == "assert"
        and not d.external_content_tainted
    )
    if not canonical_items:
        return ""
    encoded = json.dumps(canonical_items, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _format_active_decisions_now_summary(decisions: Sequence[DreamDecisionRecord], *, max_items: int = 2) -> str:
    parts = [
        _clean_single_line(d.decision_text, max_chars=96)
        for d in decisions
        if d.status == "active" and d.statement_kind == "assert" and not d.external_content_tainted
    ]
    parts = [p for p in parts if p][:max_items]
    return "; ".join(parts)


@dataclass(frozen=True)
class DreamTopicMapConfig:
    """Budget and sizing controls for the Layer-2 Frozen Active Topic Map."""

    enabled: bool = True
    token_budget: int = DEFAULT_DREAM_TOPIC_MAP_TOKEN_BUDGET
    max_topics: int = DEFAULT_DREAM_TOPIC_MAP_MAX_TOPICS


def _sensitive_label(topic: Optional[DreamTopicRecord]) -> str:
    """``[sensitive] `` for a topic others in a group chat must not hear about, unreviewed ones included."""

    return f"{SENSITIVE_LABEL} " if topic is None or shown_as_sensitive(topic.sensitivity) else ""


def _activity_selection_key(topic: DreamTopicRecord) -> tuple[str, float, int, int, str]:
    """Select most active/recent topics first; tie-break deterministically."""

    return (
        str(topic.last_active_at_utc or ""),
        float(topic.activation_score or 0.0),
        int(topic.touch_count or 0),
        int(topic.epoch_inserted_seq or 0),
        str(topic.topic_id or ""),
    )


def _select_topics_for_map(
    eligible: Sequence[DreamTopicRecord],
    *,
    max_topics: int,
    token_budget: int,
    pinned_topic_ids: Sequence[str],
    estimator: TokenEstimator,
) -> list[DreamTopicRecord]:
    """Separate selection (most active/recent within budget) from display order (epoch_inserted_seq ASC)."""

    header_lines = [
        "## Active Personal Topics",
        'Use recall_topic_history(topic_id="...") for full timeline, decisions, and changes.',
    ]
    overhead = estimator(wrap_dream_topic_map_block("\n".join(header_lines))) + 8
    remaining = max(0, token_budget - overhead)

    by_id = {t.topic_id: t for t in eligible}
    ranked_by_activity = sorted(eligible, key=_activity_selection_key, reverse=True)

    # Compute the exact budget-capped active/recent set for a fresh bake.
    fresh_chosen: list[DreamTopicRecord] = []
    for topic in ranked_by_activity:
        if len(fresh_chosen) >= max_topics:
            break
        title = _clean_single_line(topic.title, max_chars=80) or topic.slug or topic.topic_id
        line = f"- [{topic.topic_id}] {_sensitive_label(topic)}{title}"
        cost = estimator(line) + 1
        if fresh_chosen and cost > remaining:
            continue
        remaining = max(0, remaining - cost)
        fresh_chosen.append(topic)

    if not pinned_topic_ids:
        fresh_chosen.sort(key=lambda t: (int(t.epoch_inserted_seq or 0), str(t.topic_id)))
        return fresh_chosen

    # Mid-epoch reconciliation: preserve still-active pinned topics from the frozen snapshot AND
    # union with the current budget-capped most-active/recent set so newly created or busy topics
    # emit <topic_delta> without causing spurious deltas for already-excluded older topics.
    selected_ids: set[str] = {tid for tid in pinned_topic_ids if tid in by_id}
    for topic in fresh_chosen:
        selected_ids.add(topic.topic_id)
    chosen = [by_id[tid] for tid in selected_ids]
    chosen.sort(key=lambda t: (int(t.epoch_inserted_seq or 0), str(t.topic_id)))
    return chosen


def build_dream_topic_map_snapshot(
    *,
    topics: Sequence[DreamTopicRecord],
    active_decisions_by_topic: Mapping[str, Sequence[DreamDecisionRecord]],
    config: Optional[DreamTopicMapConfig] = None,
    pinned_topic_ids: Sequence[str] = (),
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> dict[str, Any]:
    """Build a cache-stable Layer-2 Frozen Active Topic Map document.

    Selects the most active/recent untainted ``status == 'active'`` topics within
    budget, then orders them stably by ``(epoch_inserted_seq ASC, topic_id ASC)``.
    Each entry carries both a compact frozen ``line`` and an informative
    ``delta_line`` containing ``| NOW: <decisions>`` for mid-epoch ``<topic_delta>``.
    """

    cfg = config or DreamTopicMapConfig()
    estimator = estimate_tokens_fn or _default_estimate_tokens
    budget = max(64, int(cfg.token_budget))
    max_topics = max(1, int(cfg.max_topics))

    eligible = [
        t
        for t in topics
        if t.status == "active" and not t.external_content_tainted and not t.merged_into_topic_id
    ]
    if not eligible:
        return {"topics": [], "rendered_text": ""}

    selected = _select_topics_for_map(
        eligible,
        max_topics=max_topics,
        token_budget=budget,
        pinned_topic_ids=pinned_topic_ids,
        estimator=estimator,
    )
    if not selected:
        return {"topics": [], "rendered_text": ""}

    header_lines = [
        "## Active Personal Topics",
        'Use recall_topic_history(topic_id="...") for full timeline, decisions, and changes.',
    ]
    entries: list[dict[str, Any]] = []
    body_lines = list(header_lines)
    for topic in selected:
        title = _clean_single_line(topic.title, max_chars=80) or topic.slug or topic.topic_id
        decs = active_decisions_by_topic.get(topic.topic_id, ())
        dec_sha = compute_active_decisions_sha256(decs)
        now_summary = _format_active_decisions_now_summary(decs)
        line = f"- [{topic.topic_id}] {_sensitive_label(topic)}{title}"
        delta_line = f"{line} | NOW: {now_summary}" if now_summary else line
        body_lines.append(line)
        entries.append(
            {
                "topic_id": topic.topic_id,
                "title": title,
                "active_decisions_sha256": dec_sha,
                "line": line,
                "delta_line": delta_line,
                "sensitive": bool(_sensitive_label(topic)),
            }
        )

    rendered = wrap_dream_topic_map_block("\n".join(body_lines)) if entries else ""
    return {
        "topics": entries,
        "rendered_text": rendered,
    }


def load_dream_topic_map_snapshot(
    *,
    dream_repository: Any,
    team_id: str,
    verified_person: Optional[str],
    config: Optional[DreamTopicMapConfig] = None,
    pinned_topic_ids: Sequence[str] = (),
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> dict[str, Any]:
    """Load the verified person's active untainted Dream topics with a single batched decision query."""

    clean_team = str(team_id or "").strip()
    clean_person = str(verified_person or "").strip()
    if dream_repository is None or not clean_team or not clean_person:
        return {"topics": [], "rendered_text": ""}
    cfg = config or DreamTopicMapConfig()
    if not cfg.enabled:
        return {"topics": [], "rendered_text": ""}

    estimator = estimate_tokens_fn or _default_estimate_tokens
    fetch_limit = max(int(cfg.max_topics) * 3, 60)
    topics = list(
        dream_repository.list_topics(
            team_id=clean_team,
            owner_scope_key=clean_person,
            statuses=("active",),
            include_tainted=False,
            limit=fetch_limit,
            order_by="recent",
            include_topic_ids=pinned_topic_ids,
            scope_kind=SCOPE_KIND_PERSONAL,
        )
        or ()
    )
    if not topics:
        return {"topics": [], "rendered_text": ""}

    selected = _select_topics_for_map(
        topics,
        max_topics=max(1, int(cfg.max_topics)),
        token_budget=max(64, int(cfg.token_budget)),
        pinned_topic_ids=pinned_topic_ids,
        estimator=estimator,
    )
    if not selected:
        return {"topics": [], "rendered_text": ""}

    selected_ids = [t.topic_id for t in selected]
    batch_loader = getattr(dream_repository, "list_active_decisions_for_topics", None)
    if callable(batch_loader):
        active_decisions_by_topic = dict(
            batch_loader(
                team_id=clean_team,
                owner_scope_key=clean_person,
                topic_ids=selected_ids,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            or {}
        )
    else:
        active_decisions_by_topic = {
            tid: list(
                dream_repository.list_decisions(
                    team_id=clean_team,
                    owner_scope_key=clean_person,
                    topic_id=tid,
                    statuses=("active",),
                    statement_kinds=("assert",),
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                or ()
            )
            for tid in selected_ids
        }

    return build_dream_topic_map_snapshot(
        topics=selected,
        active_decisions_by_topic=active_decisions_by_topic,
        config=cfg,
        pinned_topic_ids=pinned_topic_ids,
        estimate_tokens_fn=estimator,
    )


def collect_active_conversation_topic_ids(
    *,
    dream_repository: Any,
    team_id: str,
    verified_person: str,
    conversation_id: Optional[str],
    latest_epoch: Optional[Mapping[str, Any]] = None,
    post_epoch_turns: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, ...]:
    """Collect topic IDs already actively visible in the current conversation for suppression."""

    found: set[str] = set()
    if isinstance(latest_epoch, Mapping):
        manifest = latest_epoch.get("rehydration_manifest")
        if isinstance(manifest, Mapping):
            for item in manifest.get("dream_breadcrumbs") or ():
                if isinstance(item, Mapping):
                    tid = str(item.get("topic_id") or "").strip()
                    if tid:
                        found.add(tid)

    if dream_repository is not None and conversation_id:
        post_ep_ids = {
            str(t.get("dream_episode_id") or "").strip()
            for t in post_epoch_turns
            if isinstance(t, Mapping) and str(t.get("dream_episode_id") or "").strip()
        }
        try:
            conv_episodes = dream_repository.list_episodes(
                team_id=team_id,
                owner_scope_key=verified_person,
                conversation_id=str(conversation_id).strip(),
                limit=50,
                order_by="newest",
                scope_kind=SCOPE_KIND_PERSONAL,
            )
        except Exception as exc:
            logger.debug("Ignoring episode lookup while resolving active conversation topics: %s", exc)
            conv_episodes = []
        for ep in conv_episodes:
            if not post_ep_ids or ep.episode_id in post_ep_ids:
                if ep.topic_id:
                    found.add(str(ep.topic_id))
    return tuple(sorted(found))


def _extract_tripwire_choice_tokens(
    decision: DreamDecisionRecord,
    *,
    active_tokens_for_key: set[str] | frozenset[str] = frozenset(),
) -> set[str]:
    """Extract narrow distinctive choice tokens not present in the active decision for the same key."""

    key_tokens = set(tokenize_dream_text(decision.decision_key))
    text_tokens = tokenize_dream_text(decision.decision_text)
    distinctive: set[str] = set()
    for tok in text_tokens:
        if not _is_distinctive_token(tok) or tok in key_tokens or tok in active_tokens_for_key:
            continue
        distinctive.add(tok)
    if not distinctive and not active_tokens_for_key:
        distinctive = {
            tok
            for tok in key_tokens
            if _is_distinctive_token(tok) and (_is_nonspaced_token(tok) or len(tok) >= 4)
        }
    return distinctive


def _format_micro_card(
    topic: DreamTopicRecord,
    active_decisions: Sequence[DreamDecisionRecord],
) -> tuple[str, bool]:
    """Render one compact Layer-4 decision micro-card; omits NOW: when tainted."""

    safe_title = _clean_single_line(topic.title, max_chars=72) or topic.slug or topic.topic_id
    safe_title = f"{_sensitive_label(topic)}{safe_title}"
    date_label = _short_iso_date(topic.last_active_at_utc)
    any_dec_tainted = any(bool(d.external_content_tainted) for d in active_decisions)
    is_tainted = bool(topic.external_content_tainted) or any_dec_tainted

    if is_tainted:
        line = (
            f"- [{topic.topic_id}] {safe_title} ({date_label}) | "
            "UNVERIFIED EXTERNAL CONTENT (tainted=true; verify via recall_topic_history before acting)"
        )
        return line, True

    now_parts = [
        _clean_single_line(d.decision_text, max_chars=96)
        for d in active_decisions[:3]
        if _clean_single_line(d.decision_text, max_chars=96)
    ]
    if now_parts:
        line = f"- [{topic.topic_id}] {safe_title} ({date_label}) | NOW: {'; '.join(now_parts)}"
    else:
        summary_snippet = _clean_single_line(topic.summary_text, max_chars=110)
        if summary_snippet:
            line = f"- [{topic.topic_id}] {safe_title} ({date_label}) | {summary_snippet}"
        else:
            line = f"- [{topic.topic_id}] {safe_title} ({date_label})"
    return line, False


def _format_tripwire_badge(
    decision: DreamDecisionRecord,
    topic: Optional[DreamTopicRecord],
) -> tuple[str, bool]:
    """Render one narrow deterministic retraction or supersession tripwire badge."""

    topic_id = decision.topic_id
    title = (
        _clean_single_line(topic.title, max_chars=60)
        if topic is not None
        else topic_id
    ) or topic_id
    title = f"{_sensitive_label(topic)}{title}"
    is_tainted = bool(decision.external_content_tainted) or bool(
        topic is not None and topic.external_content_tainted
    )
    label = "RETRACTED" if decision.status == "retracted" else "SUPERSEDED"
    if is_tainted:
        badge = (
            f"- [{label} · UNVERIFIED EXTERNAL CONTENT] [{topic_id}] {title}: "
            f"prior {label.lower()} decision originates from tainted content; verify via recall_topic_history."
        )
        return badge, True
    safe_text = _clean_single_line(decision.decision_text, max_chars=96)
    date_label = _short_iso_date(decision.valid_until_utc or decision.valid_from_utc)
    verb = "retracted" if decision.status == "retracted" else "superseded"
    reason = _clean_single_line(decision.retraction_reason, max_chars=60) if decision.retraction_reason else ""
    reason_part = f" — {reason}" if reason else ""
    badge = f'- [{label}] [{topic_id}] {title}: "{safe_text}" ({verb} {date_label}{reason_part})'
    return badge, False


@dataclass(frozen=True)
class DreamLayer4Result:
    """Rendered Layer-4 Dream micro-cards + tripwires and taint metadata for rendered items only."""

    text: str
    rendered_topic_ids: tuple[str, ...] = ()
    tripwire_decision_ids: tuple[str, ...] = ()
    taint_sources: tuple[str, ...] = ()


def build_dream_layer4_context(
    *,
    dream_repository: Any,
    dream_ranker: Any,
    team_id: str,
    verified_person: str,
    query_text: str,
    active_topic_ids: Sequence[str] = (),
    max_tokens: int = DEFAULT_DREAM_LAYER4_MAX_TOKENS,
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> DreamLayer4Result:
    """Rank Top-3 personal topic micro-cards and narrow retraction/supersession tripwires within ``max_tokens``."""

    clean_team = str(team_id or "").strip()
    clean_person = str(verified_person or "").strip()
    clean_query = str(query_text or "").strip()
    if (
        dream_repository is None
        or dream_ranker is None
        or not clean_team
        or not clean_person
        or not clean_query
    ):
        return DreamLayer4Result(text="")

    query_tokens = set(tokenize_dream_text(clean_query))
    if not query_tokens:
        return DreamLayer4Result(text="")

    estimator = estimate_tokens_fn or _default_estimate_tokens
    budget = max(MIN_DREAM_LAYER4_HEADROOM_TOKENS, int(max_tokens or DEFAULT_DREAM_LAYER4_MAX_TOKENS))

    # 1. Rank candidate personal topics with Active-Topic Suppression Guard, then keep only
    #    distinctive structural matches (up to Top-3) so common filler words never attach cards.
    recall = dream_ranker.rank(
        team_id=clean_team,
        owner_scope_key=clean_person,
        query=clean_query,
        limit=10,
        active_topic_ids=active_topic_ids,
        include_tainted=True,
        statuses=("active", "dormant"),
        scope_kind=SCOPE_KIND_PERSONAL,
    )
    cand_topic_ids = [c.topic.topic_id for c in recall.candidates]
    batch_loader = getattr(dream_repository, "list_active_decisions_for_topics", None)
    if callable(batch_loader) and cand_topic_ids:
        active_decs_map = dict(
            batch_loader(
                team_id=clean_team,
                owner_scope_key=clean_person,
                topic_ids=cand_topic_ids,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            or {}
        )
    else:
        active_decs_map = {}

    ranked_items: list[tuple[str, str, bool]] = []
    topic_cache: dict[str, DreamTopicRecord] = {}
    for cand in recall.candidates:
        if len(ranked_items) >= MAX_DREAM_LAYER4_CARDS:
            break
        topic = cand.topic
        topic_cache[topic.topic_id] = topic
        active_decs = active_decs_map.get(topic.topic_id)
        if active_decs is None:
            active_decs = list(
                dream_repository.list_decisions(
                    team_id=clean_team,
                    owner_scope_key=clean_person,
                    topic_id=topic.topic_id,
                    statuses=("active",),
                    statement_kinds=("assert",),
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                or ()
            )
            active_decs_map[topic.topic_id] = active_decs
        if not topic_matches_query_distinctively(
            topic,
            query_tokens=query_tokens,
            active_decisions=active_decs,
            matched_cues=getattr(cand, "matched_cues", ()),
        ):
            continue
        line, is_tainted = _format_micro_card(topic, active_decs)
        ranked_items.append((topic.topic_id, line, is_tainted))

    # 2. Narrow deterministic Retraction/Supersession Tripwire Badges read directly from
    #    dream_topic_decisions, excluding words still used by the active decision for the same key.
    closed_decisions = dream_repository.list_retracted_or_superseded_decisions(
        team_id=clean_team,
        owner_scope_key=clean_person,
        limit=30,
        scope_kind=SCOPE_KIND_PERSONAL,
    )
    missing_dec_topic_ids = sorted({d.topic_id for d in closed_decisions if d.topic_id not in active_decs_map})
    if missing_dec_topic_ids:
        if callable(batch_loader):
            active_decs_map.update(
                dict(
                    batch_loader(
                        team_id=clean_team,
                        owner_scope_key=clean_person,
                        topic_ids=missing_dec_topic_ids,
                        scope_kind=SCOPE_KIND_PERSONAL,
                    )
                    or {}
                )
            )
        else:
            for tid in missing_dec_topic_ids:
                active_decs_map[tid] = list(
                    dream_repository.list_decisions(
                        team_id=clean_team,
                        owner_scope_key=clean_person,
                        topic_id=tid,
                        statuses=("active",),
                        statement_kinds=("assert",),
                        scope_kind=SCOPE_KIND_PERSONAL,
                    )
                    or ()
                )

    active_tokens_by_topic_key: dict[tuple[str, str], set[str]] = {}
    for tid, decs in active_decs_map.items():
        for adec in decs:
            if adec.status == "active" and adec.statement_kind == "assert":
                active_tokens_by_topic_key.setdefault((tid, adec.decision_key), set()).update(
                    tokenize_dream_text(adec.decision_text)
                )

    tripwire_items: list[tuple[str, str, str, bool]] = []
    seen_tripwire_keys: set[tuple[str, str]] = set()
    for dec in closed_decisions:
        if len(tripwire_items) >= MAX_DREAM_TRIPWIRE_BADGES:
            break
        active_key_tokens = active_tokens_by_topic_key.get((dec.topic_id, dec.decision_key), set())
        choice_tokens = _extract_tripwire_choice_tokens(dec, active_tokens_for_key=active_key_tokens)
        if not choice_tokens or not (choice_tokens & query_tokens):
            continue
        topic = topic_cache.get(dec.topic_id)
        if topic is None:
            topic = dream_repository.get_topic(
                team_id=clean_team,
                owner_scope_key=clean_person,
                topic_id=dec.topic_id,
                resolve_redirect=True,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            if topic is not None:
                topic_cache[dec.topic_id] = topic
        # Apply the same strict tainted-topic gate to tripwires originating from tainted topics/decisions
        # so one shared word (e.g. 'email' or 'customer') never attaches a tainted badge to unrelated turns.
        dec_or_topic_tainted = bool(dec.external_content_tainted) or bool(
            topic is not None and topic.external_content_tainted
        )
        if dec_or_topic_tainted:
            if topic is None:
                continue
            strong_topic_match = topic_matches_query_distinctively(
                topic,
                query_tokens=query_tokens,
                active_decisions=active_decs_map.get(dec.topic_id, ()),
                strict_tainted=True,
            )
            if not strong_topic_match:
                continue
        dedupe_k = (dec.topic_id, dec.decision_key)
        if dedupe_k in seen_tripwire_keys:
            continue
        seen_tripwire_keys.add(dedupe_k)
        badge_line, is_tainted = _format_tripwire_badge(dec, topic)
        tripwire_items.append((dec.decision_id, dec.topic_id, badge_line, is_tainted))

    if not ranked_items and not tripwire_items:
        return DreamLayer4Result(text="")

    # 3. Assemble within max_tokens, prioritizing tripwires first, then Top-3 cards,
    #    tracking taint strictly for items that actually fit in the rendered block.
    header = "Recalled Personal Topics (read-only; use recall_topic_history for full timeline):"
    wrapper_overhead = estimator(wrap_dream_recall_cards_block(header)) + 6
    remaining = max(0, budget - wrapper_overhead)

    body_lines: list[str] = [header]
    rendered_topic_ids: list[str] = []
    rendered_tripwire_ids: list[str] = []
    rendered_taint_sources: set[str] = set()

    for dec_id, tid, line, is_tainted in tripwire_items:
        cost = estimator(line) + 1
        if cost > remaining:
            continue
        remaining -= cost
        body_lines.append(line)
        rendered_tripwire_ids.append(dec_id)
        if tid not in rendered_topic_ids:
            rendered_topic_ids.append(tid)
        if is_tainted:
            rendered_taint_sources.add(f"dream_topic:{tid}")

    for tid, line, is_tainted in ranked_items:
        cost = estimator(line) + 1
        if cost > remaining:
            continue
        remaining -= cost
        body_lines.append(line)
        if tid not in rendered_topic_ids:
            rendered_topic_ids.append(tid)
        if is_tainted:
            rendered_taint_sources.add(f"dream_topic:{tid}")

    if len(body_lines) <= 1:
        return DreamLayer4Result(text="")

    return DreamLayer4Result(
        text=wrap_dream_recall_cards_block("\n".join(body_lines)),
        rendered_topic_ids=tuple(rendered_topic_ids),
        tripwire_decision_ids=tuple(rendered_tripwire_ids),
        taint_sources=tuple(sorted(rendered_taint_sources)),
    )


__all__ = [
    "DEFAULT_DREAM_LAYER4_MAX_TOKENS",
    "DEFAULT_DREAM_TOPIC_MAP_MAX_TOPICS",
    "DEFAULT_DREAM_TOPIC_MAP_TOKEN_BUDGET",
    "DreamLayer4Result",
    "DreamTopicMapConfig",
    "MAX_DREAM_LAYER4_CARDS",
    "MAX_DREAM_TRIPWIRE_BADGES",
    "MIN_DREAM_LAYER4_HEADROOM_TOKENS",
    "build_dream_layer4_context",
    "build_dream_topic_map_snapshot",
    "collect_active_conversation_topic_ids",
    "compute_active_decisions_sha256",
    "extract_distinctive_tokens",
    "load_dream_topic_map_snapshot",
    "texts_share_distinctive_subject",
    "topic_matches_query_distinctively",
    "wrap_dream_recall_cards_block",
    "wrap_dream_topic_map_block",
]
