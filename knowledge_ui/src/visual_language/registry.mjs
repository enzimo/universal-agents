/**
 * Canonical shared visual-language registry loaded directly from
 * `visual_language/registry.json` so Python and `/knowledge` always share
 * one source of truth.
 */

import registryData from "../../../visual_language/registry.json" with { type: "json" };

export const VISUAL_LANGUAGE_REGISTRY = registryData;

export function loadRegistry() {
  return VISUAL_LANGUAGE_REGISTRY;
}
