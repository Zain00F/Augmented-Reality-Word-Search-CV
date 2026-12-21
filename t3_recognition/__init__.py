"""T3 public API: template matching, letter reading, and the word search."""

from .debug_overlay import draw_t3_overlay
from .letter_reader import analyze, extract_glyph, map_cell_to_original
from .recognizer import T3Recognizer
from .template_matcher import (
    TemplateMatcher,
    generate_templates,
    normalize_glyph,
    normalized_cross_correlation,
    template_feature_table,
)
from .word_search_engine import (
    DIRECTIONS,
    find_word_exact,
    find_words,
    load_words,
    substitution_budget,
)

__all__ = [
    "DIRECTIONS",
    "T3Recognizer",
    "TemplateMatcher",
    "analyze",
    "draw_t3_overlay",
    "extract_glyph",
    "find_word_exact",
    "find_words",
    "generate_templates",
    "load_words",
    "map_cell_to_original",
    "normalize_glyph",
    "normalized_cross_correlation",
    "substitution_budget",
    "template_feature_table",
]



