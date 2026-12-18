"""Shared visual language registry, page/site design validation, and trusted components.

Zero-dependency leaf package (stdlib + PyYAML only) consumed by Python services
(``knowledge_base``, ``custom_tools.single_page_site_tools``, ``user_docs``) and
shared directly with ``knowledge_ui`` via ``registry.json``, ``visual_language.css``,
``fonts/``, and ``fixtures/``.
"""

from __future__ import annotations

from visual_language.ask_conversation import (
    ASK_CONVERSATION_KEY,
    ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
    ASK_CONVERSATION_MAX_PAGES,
    ASK_CONVERSATION_MAX_PROPOSALS,
    ASK_CONVERSATION_PART_TAG,
    ASK_CONVERSATION_TAG,
    AskConversationLastPage,
    AskConversationMeta,
    AskConversationProposal,
    AskConversationValidationError,
    SAVED_ASK_CONVERSATION_TAGS,
    fit_ask_conversation_meta,
    is_saved_ask_conversation_body,
    render_ask_conversation_front_matter,
    resolve_ask_conversation_lenient,
    validate_ask_conversation_front_matter,
    validate_ask_conversation_mapping,
)
from visual_language.components import (
    ComponentValidationError,
    is_external_http_href,
    is_safe_image_src,
    is_safe_link_href,
    parse_component_yaml,
    render_component_html,
    render_cover_svg,
    validate_component,
)
from visual_language.design import (
    DesignValidationError,
    FrontMatterResult,
    PageDesign,
    load_registry,
    merge_front_matter,
    parse_front_matter,
    render_merged_front_matter,
    resolve_page_design_lenient,
    rewrite_design_front_matter,
    strip_front_matter,
    validate_page_design,
    validate_site_design,
)
from visual_language.yaml_subset import (
    YamlSubsetError,
    parse_yaml_mapping_or_none,
    parse_yaml_subset,
)

__all__ = [
    "ASK_CONVERSATION_KEY",
    "ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES",
    "ASK_CONVERSATION_MAX_PAGES",
    "ASK_CONVERSATION_MAX_PROPOSALS",
    "ASK_CONVERSATION_PART_TAG",
    "ASK_CONVERSATION_TAG",
    "AskConversationLastPage",
    "AskConversationMeta",
    "AskConversationProposal",
    "AskConversationValidationError",
    "ComponentValidationError",
    "DesignValidationError",
    "FrontMatterResult",
    "PageDesign",
    "SAVED_ASK_CONVERSATION_TAGS",
    "YamlSubsetError",
    "fit_ask_conversation_meta",
    "is_external_http_href",
    "is_safe_image_src",
    "is_safe_link_href",
    "is_saved_ask_conversation_body",
    "load_registry",
    "merge_front_matter",
    "parse_component_yaml",
    "parse_front_matter",
    "parse_yaml_mapping_or_none",
    "parse_yaml_subset",
    "render_ask_conversation_front_matter",
    "render_component_html",
    "render_cover_svg",
    "render_merged_front_matter",
    "resolve_ask_conversation_lenient",
    "resolve_page_design_lenient",
    "rewrite_design_front_matter",
    "strip_front_matter",
    "validate_ask_conversation_front_matter",
    "validate_ask_conversation_mapping",
    "validate_component",
    "validate_page_design",
    "validate_site_design",
]
