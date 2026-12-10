"""
Data Models for Gran Sabio LLM Engine
======================================

Pydantic models for request/response handling and internal data structures.
"""

import os
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from config import config
from model_capability_registry import (
    model_qualifies_for_inline_accent_guard,
    resolve_model_capability_context,
)
from phrase_frequency_config import normalize_phrase_frequency_config
from request_timeouts import clamp_client_timeout
from schema_utils import validate_json_schema_complexity
from shared_context import PromptCachePolicy
from smart_edit import TextEditRange


class GenerationStatus(str, Enum):
    """Status enumeration for content generation"""
    INITIALIZING = "initializing"
    GENERATING = "generating"
    QA_EVALUATION = "qa_evaluation"
    GRAN_SABIO_REVIEW = "gran_sabio_review"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Valid content types (public documentation)
# Note: "other" is also supported but intentionally not listed for internal use only
VALID_CONTENT_TYPES = frozenset([
    "biography",
    "script",
    "novel",
    "article",
    "essay",
    "technical",
    "creative",
    "json",
    # Opinion/evaluation types (for smart_editing_mode='never')
    "opinion",
    "analysis",
    "review",
    "selection",
    "comparison",
    "evaluation",
    "vote",
    "preference",
    # Additional factual types
    "report",
    "story"
])


# Free-text and list payload ceilings (audit API-02). Sized so a fully packed
# request stays well within the ~10-25 MB body budget enforced at the HTTP
# layer, while covering every legitimate long-form workflow. The prompt
# ceiling matches MAX_ANALYSIS_TEXT_CHARACTERS in analysis_router.py.
MAX_PROMPT_CHARS = 250_000
MAX_SYSTEM_PROMPT_CHARS = 100_000
MAX_SOURCE_TEXT_CHARS = 1_000_000
MAX_CUMULATIVE_TEXT_CHARS = 1_000_000
MAX_CONTEXT_DOCUMENT_REFS = 50
MAX_IMAGE_REFS = 20
MAX_QA_LAYERS = 25

# Productive ceiling for user-supplied max_iterations (audit GEN-10). Higher
# values are accepted for API compatibility but clamped, so session memory
# retention (full content + QA results per iteration) stays bounded.
MAX_ITERATIONS_EFFECTIVE_CAP = 25


def is_json_output_requested(request: Any) -> bool:
    """Return True when a request effectively asks for JSON output.

    ``content_type="json"`` is a legacy alias and remains equivalent to
    ``json_output=True`` until product explicitly deprecates it.
    """

    return bool(
        getattr(request, "json_output", False)
        or getattr(request, "content_type", None) == "json"
    )


class QALayer(BaseModel):
    """Configuration for a QA evaluation layer"""
    name: str = Field(..., description="Name of the QA layer")
    description: str = Field(..., description="What this layer evaluates")
    criteria: str = Field(..., description="Specific criteria for evaluation")
    min_score: float = Field(default=7.0, ge=0.0, le=10.0, description="Minimum score for this layer")
    is_mandatory: bool = Field(default=False, description="Whether this layer must pass after max iterations or trigger rejection")
    deal_breaker_criteria: Optional[str] = Field(default=None, description="Specific deal-breaker facts to detect (e.g., 'invents facts', 'uses offensive language')")
    concise_on_pass: bool = Field(default=True, description="If True, provide concise 'Passed' feedback when score >= min_score (saves tokens). If False, always provide detailed feedback.")
    order: int = Field(default=1, description="Evaluation order for this layer")

    # Vision support for QA evaluation
    include_input_audio: bool = Field(
        default=False,
        description="Require the original audio in this QA layer. Unsupported evaluators are rejected, never run without the audio.",
    )

    include_input_images: bool = Field(
        default=False,
        description="When true and images are available, include input images in QA evaluation context. Useful for layers that validate image descriptions or visual accuracy."
    )

    # Deprecated field for backward compatibility
    is_deal_breaker: bool = Field(default=False, description="DEPRECATED: Use deal_breaker_criteria instead")

    class Config:
        json_schema_extra = {
            "example": {
                "name": "Accuracy",
                "description": "Factual accuracy and truth verification",
                "criteria": "Check for factual errors, invented information, or contradictions with known facts",
                "min_score": 8.0,
                "is_mandatory": True,
                "deal_breaker_criteria": "invents facts or presents false information as true",
                "order": 1
            }
        }


class QAModelConfig(BaseModel):
    """Configuration for a specific QA evaluation model"""
    model: str = Field(..., description="Model identifier (e.g., 'gpt-5-mini', 'claude-opus-4')")
    endpoint_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Administrator-configured inference endpoint identity for this evaluator.",
    )
    max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Maximum tokens for QA evaluation. If omitted, resolved from "
            "QA_DEFAULT_MAX_TOKENS or the model's safe output limit."
        )
    )
    reasoning_effort: Optional[str] = Field(
        default=None,
        description="Reasoning effort for GPT-5/O1/O3 models (none, low, medium, high)"
    )
    thinking_budget_tokens: Optional[int] = Field(
        default=None,
        ge=1024,
        description="Thinking budget for Claude models (min 1024)"
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Custom temperature for this QA model (default: 0.3 if not specified)"
    )
    timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Maximum seconds allowed for this QA model evaluation attempt"
    )
    provider_options: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Per-evaluator provider routing options. Routing supplies this for "
            "OpenRouter evaluators so duplicate model slots retain their own "
            "provider policy."
        ),
    )

    @field_validator("endpoint_id")
    @classmethod
    def validate_endpoint_id(cls, value: Optional[str]) -> Optional[str]:
        """Reject blank endpoint identifiers before they reach routing."""

        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("endpoint_id must be a non-empty string")
        return normalized

    @field_validator("timeout_seconds")
    @classmethod
    def validate_timeout_ceiling(cls, v: Optional[float]) -> Optional[float]:
        """Clamp client-supplied QA timeouts to the central ceiling (audit API-09)."""
        return clamp_client_timeout(v)

    class Config:
        json_schema_extra = {
            "example": {
                "model": "gpt-5-mini",
                "max_tokens": 10000,
                "reasoning_effort": "medium",
                "temperature": 0.3,
                "timeout_seconds": 12000
            }
        }


class WordCountEnforcement(BaseModel):
    """Configuration for word count enforcement in content generation."""

    enabled: bool = Field(default=False, description="Enable word count enforcement")
    flexibility_percent: float = Field(default=15.0, ge=0.0, le=100.0, description="Allowed flexibility percentage (0-100)")
    direction: Literal["both", "more", "less"] = Field(default="both", description="Direction of flexibility: both (±), more (+), or less (-)")
    severity: Literal["important", "deal_breaker"] = Field(default="important", description="Severity level when word count is violated")

    class Config:
        json_schema_extra = {
            "example": {
                "enabled": True,
                "flexibility_percent": 15.0,
                "direction": "both",
                "severity": "deal_breaker"
            }
        }


class SegmentBudgetsContract(BaseModel):
    """Self-declared per-segment word budgets contract (segment-budgets/v1).

    Opt-in: when present and enabled, the JSON output must carry a structure
    object in ``structure_field`` declaring the document word budget and the
    ordered sections (title, optional subsection_id, parent_subsection_id and
    per-section word budget). The target text is then validated
    deterministically against that declaration before acceptance: headings
    must match the declared titles/levels in order and every segment length
    (heading included) must fit its budget. Active contracts require explicit
    structure_field and base_heading_level; violations always block acceptance.
    """

    enabled: bool = Field(default=True, description="Enable segment budget validation")
    schema_version: Literal["segment-budgets/v1"] = Field(
        default="segment-budgets/v1",
        description="Version of the self-declared structure schema",
    )
    structure_field: Optional[str] = Field(
        default=None,
        min_length=1,
        description="JSON field that carries the self-declared structure; required when enabled",
    )
    base_heading_level: Optional[int] = Field(
        default=None,
        ge=1,
        le=5,
        description="Markdown heading level of top-level sections; required when enabled (subsections use base+1)",
    )

    @model_validator(mode="after")
    def _require_enabled_fields(self) -> "SegmentBudgetsContract":
        """An active contract must describe the caller's output explicitly."""
        if self.enabled and (self.structure_field is None or self.base_heading_level is None):
            raise ValueError("Enabled segment_budgets requires structure_field and base_heading_level")
        return self

    class Config:
        extra = "forbid"
        json_schema_extra = {
            "if": {"properties": {"enabled": {"const": False}}, "required": ["enabled"]},
            "else": {
                "required": ["structure_field", "base_heading_level"],
                "properties": {
                    "structure_field": {"type": "string"},
                    "base_heading_level": {"type": "integer"},
                },
            },
            "example": {
                "enabled": True,
                "schema_version": "segment-budgets/v1",
                "structure_field": "structure",
                "base_heading_level": 2,
            }
        }


class PhraseFrequencyRule(BaseModel):
    """Rule definition for phrase repetition checks."""

    name: str = Field(..., min_length=1, description="Identifier for the rule")
    min_length: int = Field(default=2, ge=1, description="Minimum n-gram length to inspect")
    max_length: Optional[int] = Field(default=None, ge=1, description="Maximum n-gram length to inspect")
    max_repetitions: Optional[int] = Field(default=None, ge=1, description="Maximum allowed occurrences before flagging (deprecated: use max_ratio_tokens)")
    max_ratio_tokens: Optional[float] = Field(default=None, ge=0.0, le=0.5, description="Maximum ratio of text (0.0-0.5 = 0%-50%) - scales with text length")
    max_count_absolute: Optional[int] = Field(default=None, ge=1, description="Absolute maximum count as safety limit (used with max_ratio_tokens)")
    phrase: Optional[str] = Field(default=None, description="Exact phrase to monitor; leave empty for generic rule")
    severity: Literal["warn", "deal_breaker"] = Field(default="warn", description="Severity when the rule is violated")
    guidance: Optional[str] = Field(default=None, description="Optional guidance for generator iterations")

    @model_validator(mode="after")
    def _validate_limits(self):
        """Enforce a coherent n-gram range and an effective repetition limit.

        Runs on the fully resolved model, so it also applies when the fields
        fall back to their defaults (audit PER-03).
        """
        if self.max_length is not None and self.max_length < self.min_length:
            raise ValueError("max_length must be greater than or equal to min_length")
        if self.max_ratio_tokens is None and self.max_repetitions is None:
            raise ValueError("Either max_ratio_tokens or max_repetitions must be specified")
        return self


class PhraseFrequencyConfig(BaseModel):
    """Configuration envelope for phrase repetition QA."""

    enabled: bool = Field(default=False, description="Enable phrase repetition QA layer")
    language: Optional[str] = Field(default=None, description="Language hint for repetition analysis (e.g., 'es', 'en')")
    filter_stop_words: bool = Field(default=True, description="Ignore stop-word-only phrases when language stop words are available")
    min_score: float = Field(default=8.0, ge=0.0, le=10.0, description="Minimum QA score threshold for this layer")
    min_n: Optional[int] = Field(default=None, ge=1, description="Override minimum n-gram length")
    max_n: Optional[int] = Field(default=None, ge=1, description="Override maximum n-gram length")
    min_count: int = Field(default=2, ge=1, description="Minimum occurrences to include in analysis")
    mp_threshold_tokens: int = Field(default=50000, ge=50000, description="Token threshold for switching to multiprocess counting")
    workers: int = Field(default=0, ge=0, description="Explicit worker count for multiprocess mode (0 = auto)")
    summary_top_k: int = Field(default=25, ge=1, description="Top phrases per n to include in summaries")
    diagnostics_mode: Literal["off", "basic", "full"] = Field(default="off", description="Diagnostics mode for repetition analyzer")
    diag_len_bins: Optional[str] = Field(default=None, description="Length-bin rule string, e.g., '3-5:5,6-10:3'")
    diag_max_repeat_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Max repeat ratio for diagnostics")
    diag_min_distance_tokens: Optional[int] = Field(default=None, ge=0, description="Minimum token distance for diagnostics")
    diag_cluster_gap_tokens: Optional[int] = Field(default=None, ge=0, description="Cluster gap tokens for diagnostics")
    diag_cluster_min_count: Optional[int] = Field(default=None, ge=1, description="Minimum cluster count for diagnostics")
    diag_cluster_max_span_tokens: Optional[int] = Field(default=None, ge=1, description="Maximum cluster span for diagnostics")
    diag_top_k: Optional[int] = Field(default=None, ge=0, description="Maximum diagnostics violations to include")
    diag_digest_k: Optional[int] = Field(default=None, ge=0, description="Maximum digest entries to include")
    rules: List[PhraseFrequencyRule] = Field(default_factory=list, description="Phrase repetition rules to evaluate")

    @field_validator("max_n")
    @classmethod
    def validate_ngram_range(cls, v: Optional[int], info):
        min_n = info.data.get("min_n")
        if v is not None and min_n is not None and v < min_n:
            raise ValueError("max_n must be greater than or equal to min_n")
        return v

    @model_validator(mode="after")
    def disable_when_enabled_without_rules(self):
        normalize_phrase_frequency_config(self, context="PhraseFrequencyConfig validation")
        return self

    def derive_min_n(self) -> int:
        candidate = [rule.min_length for rule in self.rules if rule.min_length]
        for rule in self.rules:
            if rule.phrase:
                phrase_tokens = [tok for tok in rule.phrase.strip().split() if tok]
                if phrase_tokens:
                    candidate.append(len(phrase_tokens))
        min_rule = min(candidate) if candidate else 2
        return max(1, self.min_n or min_rule)

    def derive_max_n(self) -> int:
        candidate = []
        for rule in self.rules:
            if rule.max_length is not None:
                candidate.append(rule.max_length)
            else:
                if rule.phrase:
                    phrase_tokens = [tok for tok in rule.phrase.strip().split() if tok]
                    if phrase_tokens:
                        candidate.append(len(phrase_tokens))
                        continue
                candidate.append(rule.min_length)
        max_rule = max(candidate) if candidate else max(self.min_n or 2, 6)
        configured = self.max_n or max_rule
        return max(configured, self.derive_min_n())

    def to_settings(self) -> "PhraseFrequencySettings":
        from tools.phrase_frequency_utils import (
            PhraseFrequencyRuleSpec,
            PhraseFrequencySettings,
        )

        rules = [
            PhraseFrequencyRuleSpec(
                min_length=rule.min_length,
                max_length=rule.max_length,
                max_repetitions=rule.max_repetitions,
                max_ratio_tokens=rule.max_ratio_tokens,
                max_count_absolute=rule.max_count_absolute,
                severity=rule.severity,
                phrase=rule.phrase,
                label=rule.name,
                guidance=rule.guidance,
            )
            for rule in self.rules
        ]

        settings = PhraseFrequencySettings(
            enabled=self.enabled,
            language=self.language,
            filter_stop_words=self.filter_stop_words,
            min_n=self.derive_min_n(),
            max_n=self.derive_max_n(),
            min_count=self.min_count,
            mp_threshold_tokens=self.mp_threshold_tokens,
            workers=self.workers,
            summary_top_k=self.summary_top_k,
            diagnostics_mode=self.diagnostics_mode,
            diag_len_bins=self.diag_len_bins or "",
            diag_max_repeat_ratio=(self.diag_max_repeat_ratio if self.diag_max_repeat_ratio is not None else 0.0),
            diag_min_distance_tokens=(self.diag_min_distance_tokens if self.diag_min_distance_tokens is not None else 0),
            diag_cluster_gap_tokens=(self.diag_cluster_gap_tokens if self.diag_cluster_gap_tokens is not None else 80),
            diag_cluster_min_count=(self.diag_cluster_min_count if self.diag_cluster_min_count is not None else 3),
            diag_cluster_max_span_tokens=(self.diag_cluster_max_span_tokens if self.diag_cluster_max_span_tokens is not None else 250),
            diag_top_k=(self.diag_top_k if self.diag_top_k is not None else 50),
            diag_digest_k=(self.diag_digest_k if self.diag_digest_k is not None else 20),
            rules=rules,
        )
        return settings

    def build_layer(self, order: int = 1) -> QALayer:
        if not self.enabled or not self.rules:
            raise ValueError("Cannot build phrase frequency layer without enabled rules")

        description = "Evaluates the configured phrase repetition rules"
        criteria_lines = [
            "Analyze the text with a word_punct tokenizer, respecting sentence boundaries.",
            "Check these repetition rules:",
        ]

        deal_breaker_rules: List[str] = []
        for rule in self.rules:
            length_desc = (
                f"{rule.min_length}-{rule.max_length} words"
                if rule.max_length is not None and rule.max_length != rule.min_length
                else (f"{rule.min_length} words" if rule.max_length == rule.min_length else f"at least {rule.min_length} words")
            )
            phrase_desc = f"exact phrase '{rule.phrase}'" if rule.phrase else f"phrases of {length_desc}"
            severity_desc = "deal-breaker" if rule.severity == "deal_breaker" else "warning"
            criteria_lines.append(
                f"- {rule.name}: {phrase_desc}, at most {rule.max_repetitions} repetitions ({severity_desc})."
            )
            if rule.severity == "deal_breaker":
                deal_breaker_rules.append(rule.name)

        deal_breaker_text = None
        if deal_breaker_rules:
            deal_breaker_text = (
                "Exceeding the configured limit on any rule marked as deal-breaker"
            )

        return QALayer(
            name="Phrase Frequency Guard",
            description=description,
            criteria="\n".join(criteria_lines),
            min_score=self.min_score,
            is_mandatory=True,
            deal_breaker_criteria=deal_breaker_text,
            concise_on_pass=True,
            order=order,
        )


class LexicalDiversityThresholdsConfig(BaseModel):
    """Optional overrides for lexical diversity thresholds."""

    herdan_green_min: Optional[float] = Field(default=None, description="Override Herdan's C GREEN minimum")
    herdan_amber_min: Optional[float] = Field(default=None, description="Override Herdan's C AMBER minimum")
    yulek_green_max: Optional[float] = Field(default=None, description="Override Yule's K GREEN maximum")
    yulek_amber_max: Optional[float] = Field(default=None, description="Override Yule's K AMBER maximum")
    mtld_green_min: Optional[float] = Field(default=None, description="Override MTLD GREEN minimum")
    mtld_amber_min: Optional[float] = Field(default=None, description="Override MTLD AMBER minimum")
    hdd_green_min: Optional[float] = Field(default=None, description="Override HD-D GREEN minimum")
    hdd_amber_min: Optional[float] = Field(default=None, description="Override HD-D AMBER minimum")
    brunet_green_max: Optional[float] = Field(default=None, description="Override Brunet's W GREEN maximum")
    brunet_amber_max: Optional[float] = Field(default=None, description="Override Brunet's W AMBER maximum")


class LexicalDiversityDecisionConfig(BaseModel):
    """Decision policy for lexical diversity QA layer."""

    require_majority: int = Field(default=2, ge=1, description="Number of GREEN/RED metrics required for decisive label")
    deal_breaker_on_red: bool = Field(default=True, description="Mark layer as deal-breaker whenever decision is RED")
    deal_breaker_on_amber: bool = Field(default=False, description="Mark layer as deal-breaker when decision is AMBER")
    red_metrics_threshold: Optional[int] = Field(default=None, ge=1, description="Deal-breaker when this many metrics are RED")
    amber_metrics_threshold: Optional[int] = Field(default=None, ge=1, description="Deal-breaker when this many metrics are AMBER")
    custom_metric_thresholds: Dict[str, Dict[str, float]] = Field(
        default_factory=dict,
        description="Per-metric threshold overrides. Keys: metric name, values: threshold dictionary.",
    )


class LexicalDiversityWindowConfig(BaseModel):
    """Window analysis settings for lexical diversity layer."""

    analyze_windows: bool = Field(default=False, description="Force window/paragraph analysis on every run")
    window_mode: Literal["tokens", "paragraphs"] = Field(default="tokens", description="Window analysis mode")
    window_size: int = Field(default=200, ge=1, description="Token count per window when window_mode=tokens")
    window_step: int = Field(default=100, ge=1, description="Step size between windows when window_mode=tokens")
    window_top_k: int = Field(default=10, ge=0, description="Top words per window")
    include_window_metrics: bool = Field(default=False, description="Include metrics for each window")
    window_include_positions: bool = Field(default=False, description="Include token indices for top window words")
    window_preview_chars: int = Field(default=160, ge=1, description="Preview characters per window in metadata")
    auto_window_on_large_text: bool = Field(default=True, description="Enable window analysis automatically on large texts")
    auto_window_token_threshold: int = Field(default=1200, ge=1, description="Token threshold for automatic window analysis")
    auto_window_on_decision: List[str] = Field(
        default_factory=lambda: ["RED"],
        description="Decision labels that should trigger window analysis automatically",
    )

    def build_policy(self) -> "LexicalDiversityWindowPolicy":
        from tools.lexical_diversity_utils import LexicalDiversityWindowPolicy

        return LexicalDiversityWindowPolicy(
            analyze_windows=self.analyze_windows,
            window_mode=self.window_mode,
            window_size=self.window_size,
            window_step=self.window_step,
            window_top_k=self.window_top_k,
            include_window_metrics=self.include_window_metrics,
            window_include_positions=self.window_include_positions,
            window_preview_chars=self.window_preview_chars,
            auto_window_on_large_text=self.auto_window_on_large_text,
            auto_window_token_threshold=self.auto_window_token_threshold,
            auto_window_on_decision=tuple(label.upper() for label in self.auto_window_on_decision),
        )


class LexicalDiversityScoringConfig(BaseModel):
    """Scoring policy for lexical diversity evaluations."""

    green_score: float = Field(default=9.0, ge=8.0, le=10.0, description="Score applied when decision=GREEN")
    amber_score: float = Field(default=7.0, ge=0.0, le=9.5, description="Score applied when decision=AMBER")
    red_score: float = Field(default=3.0, ge=0.0, le=8.0, description="Score applied when decision=RED")
    green_floor: float = Field(default=8.0, ge=0.0, le=10.0, description="Lower bound enforced on GREEN scores")

    def build_policy(self) -> "LexicalDiversityScorePolicy":
        from tools.lexical_diversity_utils import LexicalDiversityScorePolicy

        return LexicalDiversityScorePolicy(
            green_score=self.green_score,
            amber_score=self.amber_score,
            red_score=self.red_score,
            green_floor=self.green_floor,
        )


class LexicalDiversityConfig(BaseModel):
    """Configuration envelope for lexical diversity QA."""

    enabled: bool = Field(default=False, description="Enable lexical diversity QA layer")
    metrics: str = Field(
        default="auto",
        description='Metrics to compute: "auto", "all", or comma-separated list (e.g., "mtld,hdd,yulek,c")',
    )
    include_ttr: bool = Field(default=False, description="Include type-token ratio when metrics=auto")
    distinct_max_n: int = Field(default=0, ge=0, description="Compute distinct-n metrics up to this n (0 disables)")
    mtld_threshold: float = Field(default=0.72, gt=0.0, description="MTLD factor threshold")
    mtld_min_factor_len: int = Field(default=10, ge=1, description="Minimum factor length for MTLD calculation")
    hdd_sample_size: int = Field(default=42, ge=1, description="Sample size for HD-D metric")
    brunet_alpha: float = Field(default=0.165, gt=0.0, description="Brunet's W alpha parameter")
    tokenizer: Literal["word_punct", "alnum"] = Field(default="word_punct", description="Tokenizer mode")
    lowercase: bool = Field(default=True, description="Lowercase tokens before analysis")
    strip_accents: bool = Field(default=False, description="Strip accents before analysis")
    language: Optional[str] = Field(default=None, description="Language hint for stop-word filtering (e.g., 'es', 'en')")
    filter_stop_words: bool = Field(default=True, description="Filter language stop words from top-word summaries when available")
    top_words_k: int = Field(default=50, ge=0, description="Top repeated words to expose in metadata")
    include_positions: bool = Field(default=False, description="Include token positions for top words")
    thresholds: Optional[LexicalDiversityThresholdsConfig] = Field(
        default=None, description="Threshold overrides for grading"
    )
    decision: LexicalDiversityDecisionConfig = Field(
        default_factory=LexicalDiversityDecisionConfig, description="Decision policy tuning"
    )
    windows: LexicalDiversityWindowConfig = Field(
        default_factory=LexicalDiversityWindowConfig, description="Window analysis configuration"
    )
    scoring: LexicalDiversityScoringConfig = Field(
        default_factory=LexicalDiversityScoringConfig, description="Score mapping configuration"
    )

    def to_settings(self) -> "LexicalDiversitySettings":
        from tools.lexical_diversity_utils import (
            LexicalDiversityDecisionPolicy,
            LexicalDiversitySettings,
        )

        decision_policy = LexicalDiversityDecisionPolicy(
            require_majority=self.decision.require_majority,
            deal_breaker_on_red=self.decision.deal_breaker_on_red,
            deal_breaker_on_amber=self.decision.deal_breaker_on_amber,
            red_metrics_threshold=self.decision.red_metrics_threshold,
            amber_metrics_threshold=self.decision.amber_metrics_threshold,
            custom_metric_thresholds={
                key.lower(): value for key, value in self.decision.custom_metric_thresholds.items()
            },
        )

        thresholds_overrides: Dict[str, float] = {}
        if self.thresholds:
            for field_name, value in self.thresholds.model_dump(exclude_none=True).items():
                thresholds_overrides[field_name] = value

        return LexicalDiversitySettings(
            enabled=self.enabled,
            language=self.language,
            filter_stop_words=self.filter_stop_words,
            metrics=self.metrics,
            include_ttr=self.include_ttr,
            distinct_max_n=self.distinct_max_n,
            mtld_threshold=self.mtld_threshold,
            mtld_min_factor_len=self.mtld_min_factor_len,
            hdd_sample_size=self.hdd_sample_size,
            brunet_alpha=self.brunet_alpha,
            tokenizer=self.tokenizer,
            lowercase=self.lowercase,
            strip_accents=self.strip_accents,
            thresholds_overrides=thresholds_overrides,
            top_words_k=self.top_words_k,
            include_positions=self.include_positions,
            decision_policy=decision_policy,
            score_policy=self.scoring.build_policy(),
            window_policy=self.windows.build_policy(),
        )

    def build_layer(self, order: int = 1) -> QALayer:
        if not self.enabled:
            raise ValueError("Cannot build lexical diversity layer when disabled")

        description = "Evaluates lexical variety across the draft"
        criteria_lines = [
            "Measure vocabulary richness with MTLD, HD-D, Herdan's C, Yule's K, and optional distinct-n metrics.",
            "Flag drafts with overly repetitive wording or narrow vocabulary.",
            "Promote varied phrasing before repetition analysis triggers additional guardrails.",
        ]

        deal_breaker_text = (
            "Lexical diversity scores below configured thresholds (decision RED) or repeated AMBER/RED metrics."
            if self.decision.deal_breaker_on_red or self.decision.red_metrics_threshold
            else None
        )

        return QALayer(
            name="Lexical Diversity Guard",
            description=description,
            criteria="\n".join(criteria_lines),
            min_score=8.0,
            is_mandatory=False,
            deal_breaker_criteria=deal_breaker_text,
            concise_on_pass=True,
            order=order,
        )


# =============================================================================
# EVIDENCE GROUNDING MODELS
# Based on Strawberry/Pythea project (MIT License)
# https://github.com/leochlon/pythea
# =============================================================================

class EvidenceGroundingConfig(BaseModel):
    """Configuration for evidence grounding verification using logprobs.

    This feature detects procedural hallucination (confabulation) by measuring
    whether the model actually relied on cited evidence. If removing evidence
    doesn't reduce model confidence, the model likely confabulated.
    """

    enabled: bool = Field(default=False, description="Enable evidence grounding verification")
    model: Optional[str] = Field(
        default=None,
        description="[DEPRECATED] Override model for BOTH extraction and scoring. "
                    "If None, uses evidence.extract_claims, evidence.classify_spans, and "
                    "evidence.score_logprobs from llm_routing. "
                    "Only set this to force a single model for both phases."
    )

    # Claim extraction settings
    max_claims: int = Field(default=15, ge=1, le=50, description="Maximum claims to extract")
    filter_trivial: bool = Field(default=True, description="Filter non-substantive claims")
    min_claim_importance: float = Field(
        default=0.6, ge=0.0, le=1.0,
        description="Minimum importance score (0-1) to keep a claim"
    )

    # Budget thresholds
    target_confidence: float = Field(
        default=0.95, ge=0.5, le=0.99,
        description="Expected reliability of claims for budget calculation"
    )
    budget_gap_threshold: float = Field(
        default=0.5, ge=0.0,
        description="Flag claims with budget gap above this (in bits)"
    )

    # Behavior on failure
    on_flag: Literal["warn", "deal_breaker", "regenerate"] = Field(
        default="warn",
        description="Action when flagged claims exceed threshold"
    )
    max_flagged_claims: int = Field(
        default=2, ge=1,
        description="Trigger action when this many claims are flagged"
    )

    # Layer ordering (Phase 5)
    order: Optional[int] = Field(
        default=None,
        description="Execution order relative to QA layers. "
                    "If None, auto-calculated based on on_flag: "
                    "deal_breaker/regenerate -> 0 (fail-fast first), "
                    "warn -> 999 (verification-only at end)"
    )

    # Advanced settings
    top_logprobs: int = Field(default=10, ge=1, le=20, description="Top logprobs to request")
    placeholder_text: str = Field(
        default="[EVIDENCE REMOVED]",
        description="Text to replace cited evidence with for pseudo-prior calculation"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "enabled": True,
                "model": None,  # Uses the evidence.* routes from llm_routing
                "filter_trivial": True,
                "budget_gap_threshold": 0.5,
                "on_flag": "deal_breaker",
                "max_flagged_claims": 2,
                "order": None  # Auto: deal_breaker/regenerate -> 0, warn -> 999
            }
        }


class SpanType(str, Enum):
    """Classification of evidence span content type.

    Used by EvidenceMatcher to categorize spans for verification:
    - Only ASSERTION spans can entail facts
    - QUESTION/INSTRUCTION spans are masked during verification
    - EMPTY spans are ignored
    """
    ASSERTION = "assertion"      # Declarative statements that can entail facts
    QUESTION = "question"        # Interrogative content (cannot entail)
    INSTRUCTION = "instruction"  # Prompts/commands (cannot entail)
    EMPTY = "empty"              # No meaningful content


class EvidenceSpan(BaseModel):
    """A labeled span of evidence text for grounding verification.

    Spans are chunks of the original context, labeled with IDs (S0, S1, etc.)
    for citation tracking. Used by EvidenceMatcher and BudgetScorer.
    """
    id: str = Field(..., description="Span identifier (e.g., 'S0', 'S1')")
    text: str = Field(..., description="The actual text content of the span")
    span_type: SpanType = Field(
        default=SpanType.ASSERTION,
        description="Classification of the span content type"
    )
    start_char: int = Field(..., ge=0, description="Start character offset in original context")
    end_char: int = Field(..., ge=0, description="End character offset in original context")

    class Config:
        json_schema_extra = {
            "example": {
                "id": "S0",
                "text": "Marie Curie was born in Warsaw in 1867.",
                "span_type": "assertion",
                "start_char": 0,
                "end_char": 41
            }
        }


class ExtractedClaim(BaseModel):
    """A single verifiable claim extracted from generated content."""

    idx: int = Field(..., ge=0, description="Claim index")
    claim: str = Field(..., description="The claim text")
    kind: Literal["factual", "inference", "opinion", "trivial"] = Field(
        ..., description="Classification of the claim type"
    )
    importance: float = Field(..., ge=0.0, le=1.0, description="Importance score (0-1)")
    cited_spans: List[str] = Field(
        default_factory=list,
        description="Span IDs this claim references (e.g., ['S0', 'S2'])"
    )
    source_text: str = Field(default="", description="Original text segment containing claim")


class ClaimBudgetResult(BaseModel):
    """Budget analysis result for a single claim."""

    idx: int = Field(..., description="Claim index")
    claim: str = Field(..., description="The claim text")
    cited_spans: List[str] = Field(default_factory=list, description="Referenced span IDs")

    # Probabilities
    posterior_yes: float = Field(
        ..., ge=0.0, le=1.0,
        description="P(YES | full_context) - confidence with evidence"
    )
    prior_yes: float = Field(
        ..., ge=0.0, le=1.0,
        description="P(YES | context_without_evidence) - confidence without evidence"
    )

    # Budget metrics (in bits/nats)
    required_bits: float = Field(..., description="KL(target || prior) - information needed")
    observed_bits: float = Field(..., description="KL(posterior || prior) - information provided")
    budget_gap: float = Field(..., description="required - observed; positive = deficit")

    # Verdict
    flagged: bool = Field(..., description="Whether this claim is flagged for insufficient grounding")
    confidence_delta: float = Field(
        ...,
        description="posterior - prior; intuitive measure of evidence impact"
    )


class EvidenceGroundingResult(BaseModel):
    """Complete result of evidence grounding verification."""

    enabled: bool = Field(..., description="Whether grounding was enabled")
    model_used: str = Field(..., description="Model used for verification")

    # Claim analysis counts
    total_claims_extracted: int = Field(..., ge=0, description="Total claims found in content")
    claims_after_filter: int = Field(..., ge=0, description="Claims remaining after trivial filter")
    claims_verified: int = Field(..., ge=0, description="Claims actually verified with logprobs")

    # Results
    claims: List[ClaimBudgetResult] = Field(
        default_factory=list,
        description="Detailed results per claim"
    )
    flagged_claims: int = Field(..., ge=0, description="Number of claims flagged")
    max_budget_gap: float = Field(..., description="Maximum budget gap across all claims")

    # Verdict
    passed: bool = Field(..., description="Whether verification passed overall")
    triggered_action: Optional[str] = Field(
        default=None,
        description="Action triggered if failed: 'warn', 'deal_breaker', or 'regenerate'"
    )

    # Degradation (verification could not run)
    degraded: bool = Field(
        default=False,
        description="True when verification could not run (claim extraction, span classification "
                    "or scoring error); passed/triggered_action then follow the on_flag error "
                    "policy instead of real verification evidence"
    )
    verification_error: Optional[str] = Field(
        default=None,
        description="Human-readable description of the error that degraded verification, if any"
    )

    # Diagnostics
    verification_time_ms: float = Field(..., ge=0.0, description="Verification time in milliseconds")
    tokens_used: int = Field(..., ge=0, description="Total tokens consumed for verification")


class ContextDocumentRef(BaseModel):
    """Reference to a previously uploaded attachment for context injection."""

    upload_id: str = Field(..., min_length=8, description="Identifier returned by the attachment router")
    username: str = Field(..., min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$", description="User identifier that owns the attachment")
    intended_usage: Optional[str] = Field(default="context", description="Usage hint stored alongside the attachment")


class ImageRef(BaseModel):
    """Reference to an image attachment for vision-enabled generation."""

    upload_id: str = Field(..., min_length=8, description="Attachment upload_id containing the image")
    username: str = Field(..., min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$", description="Owner of the attachment")
    detail: Optional[Literal["low", "high", "auto"]] = Field(
        default=None,
        description="Detail level for OpenAI: 'low', 'high', 'auto'. None = provider default"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "upload_id": "abc123def456",
                "username": "user1",
                "detail": "auto"
            }
        }


class AudioRef(ContextDocumentRef):
    """Reference to an uploaded audio file; no server paths or provider URLs."""

    source_offset_seconds: Optional[float] = Field(
        default=None, ge=0, allow_inf_nan=False,
        description="Consumer-supplied offset in the source recording; metadata only, does not trim audio.",
    )


class AudioData(BaseModel):
    """Validated audio resolved once for generation and acoustic QA."""

    base64_data: str = Field(..., repr=False)
    mime_type: str
    format: Literal["wav", "mp3", "flac", "ogg", "m4a", "aac", "aiff"]
    original_filename: str
    size_bytes: int = Field(..., gt=0)
    duration_seconds: float = Field(..., gt=0, allow_inf_nan=False)
    sha256: str
    upload_id: Optional[str] = None
    source_offset_seconds: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


class ImageData(BaseModel):
    """Resolved image data ready for API calls."""

    base64_data: str = Field(..., description="Base64-encoded image content")
    mime_type: str = Field(..., description="Image MIME type (e.g., image/jpeg, image/png)")
    original_filename: str = Field(..., description="Original filename of the uploaded image")
    size_bytes: int = Field(..., ge=0, description="File size in bytes")
    width: Optional[int] = Field(default=None, ge=1, description="Image width in pixels")
    height: Optional[int] = Field(default=None, ge=1, description="Image height in pixels")
    estimated_tokens: Optional[int] = Field(default=None, ge=0, description="Estimated token cost for this image")
    detail: Optional[Literal["low", "high", "auto"]] = Field(default=None, description="Detail level applied for OpenAI")


class LlmAccentGuard(BaseModel):
    """Configuration for LLM-accent guard."""
    mode: Literal["off", "inline", "post", "inline_post"] = Field(
        default="off",
        description="off = disabled; inline = generator self-audits via tool; post = synthetic QA layer; inline_post = both."
    )
    criteria: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional user-supplied evaluation criteria appended to the default accent rubric."
    )
    min_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Minimum accent score. When None, resolved at dispatch time to max(7.0, request.min_global_score - 0.5)."
    )
    deal_breaker: bool = Field(
        default=False,
        description="If True, the synthetic accent layer is marked as deal-breaker (immediate rejection on failure)."
    )
    on_error: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description="Behavior when accent audit fails (timeout, error, parse failure): fail_closed raises AccentGuardError; fail_open accepts with warning."
    )
    max_inline_calls: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Maximum audit_accent tool calls per tool loop."
    )
    force_accent_with_empty_layers: bool = Field(
        default=False,
        description="Allow accent post/inline_post mode on an otherwise-empty QA pipeline. Requires non-empty qa_models."
    )


class AutoQAConfig(BaseModel):
    """Configuration for AI-assisted QA layer planning."""

    enabled: bool = Field(
        default=False,
        description="When true, GranSabio plans semantic QA layers before preflight.",
    )
    rigor: Literal["light", "strict", "max"] = Field(
        default="strict",
        description="Controls Auto-QA scope and strictness: light, strict, or max.",
    )
    allow_request_overrides: bool = Field(
        default=True,
        description="Allow Auto-QA to tune approved request-level QA controls when the user did not explicitly set them.",
    )
    max_semantic_layers: Optional[int] = Field(
        default=None,
        ge=1,
        le=6,
        description="Optional cap for generated semantic QA layers; cannot exceed the rigor cap.",
    )
    manual_layer_policy: Literal["reject", "replace", "merge"] = Field(
        default="reject",
        description="Policy when Auto-QA is enabled and manual qa_layers are also supplied.",
    )


class RequestTimeouts(BaseModel):
    """Per-request process timeout overrides in seconds."""

    default_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Fallback process timeout for this request when a phase-specific value is not set.",
    )
    generation_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for primary generation model calls.",
    )
    stream_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for server-side streaming model calls.",
    )
    qa_model_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for one QA model evaluation attempt.",
    )
    qa_comprehensive_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for the outer comprehensive QA wrapper.",
    )
    gran_sabio_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for Gran Sabio review/regeneration model calls.",
    )
    long_text_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Fallback timeout for Long Text controller phases.",
    )
    preflight_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for preflight validation model calls.",
    )
    auto_qa_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for Auto-QA planning model calls.",
    )
    arbiter_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for Arbiter model calls.",
    )
    accent_audit_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description="Timeout for LLM accent audit model calls.",
    )


class ProjectInitRequest(BaseModel):
    """Optional payload used when allocating or reserving a project identifier."""

    project_id: Optional[str] = Field(
        default=None, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$",
        description="Client-supplied project identifier to validate and reserve; leave empty to let the API generate one.",
    )

    @field_validator("project_id")
    @classmethod
    def validate_project_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        normalized = value.strip()
        if not normalized:
            raise ValueError("project_id cannot be blank or whitespace only")
        if len(normalized) > 128:
            raise ValueError("project_id must be 128 characters or fewer")
        return normalized


class ExecutionPolicy(BaseModel):
    """Execution boundary requested for one generation."""

    scope: Literal["default", "local_only"] = Field(
        default="default",
        description=(
            "Execution policy scope. local_only admits and dispatches only "
            "administrator-configured local endpoints."
        ),
    )


class ContentRequest(BaseModel):
    """Request model for content generation"""
    prompt: str = Field(..., min_length=10, max_length=MAX_PROMPT_CHARS, description="The content generation prompt")
    prompt_cache: Optional[PromptCachePolicy] = Field(
        default=None,
        description=(
            "Optional request-wide cache policy: auto preserves existing behavior; off disables writes; "
            "explicit uses only the supplied generator prompt endpoints; adaptive uses supported "
            "prefix controls per route, otherwise provider defaults. Breakpoints are positive, "
            "exclusive Unicode code-point offsets in prompt (not bytes or UTF-16 units), sorted, "
            "unique, at most four, and no greater than len(prompt)."
        ),
    )
    shared_context: Optional[str] = Field(
        default=None,
        max_length=MAX_SOURCE_TEXT_CHARS,
        description=(
            "Optional stable source data shared across tasks. Sent as a separate user message "
            "before the task prompt, never as system instructions."
        ),
    )
    request_name: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional descriptive name for this request (e.g., 'LinkedIn Article', 'School Essay')"
    )
    content_type: str = Field(default="other", description="Type of content to generate (acts as a preset for system prompts)")
    json_output: bool = Field(
        default=False,
        description="When true, enforce JSON validation/payload handling while keeping the declared content_type.",
    )
    target_field: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("target_field", "text_field_path"),
        description=(
            "Path to one primary text field in JSON output using jmespath notation. "
            "Examples: 'generated_text', 'data.content', 'items[0].text'. "
            "Lists of paths are rejected. Smart Edit and algorithmic QA guards "
            "operate on this field automatically."
        )
    )
    target_field_only: bool = Field(
        default=False,
        validation_alias=AliasChoices("target_field_only", "text_field_only"),
        description=(
            "If true: AI QA and minority adjudication receive only extracted text. "
            "If false (default): they receive complete JSON with the current field edits. "
            "Smart Edit locators and algorithmic QA always use extracted text; "
            "only the selected field can be edited."
        )
    )
    username: Optional[str] = Field(default=None, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$", description="User identifier required when referencing attachments")
    project_id: Optional[str] = Field(
        default=None, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$",
        description="Existing project identifier that should group this request with related sessions",
    )
    request_project_id: bool = Field(
        default=False,
        validation_alias=AliasChoices("request_project_id", "get_project_id"),
        description="When true, allocate and return a project_id if one is not provided.",
    )
    llm_routing: Optional[Dict[str, Any]] = Field(
        default=None,
        validation_alias=AliasChoices("llm_routing", "llmRouting"),
        description=(
            "Optional request-scoped model routing overlay keyed by exact LLM call id. "
            "A route may include endpoint_id to select one administrator-configured local inference API. "
            "OpenRouter routes may include provider_options with allow_fallbacks, "
            "require_parameters, and max_price.prompt/completion."
        ),
    )
    execution_policy: ExecutionPolicy = Field(
        default_factory=ExecutionPolicy,
        validation_alias=AliasChoices("execution_policy", "executionPolicy"),
        description="Optional execution boundary for this generation request.",
    )
    feedback_memory_enabled: bool = Field(
        default=True,
        description=(
            "Enable request-scoped Feedback Memory. Disable for isolated canary "
            "runs that must not read, synthesize, or write cross-session feedback."
        ),
    )
    strict_single_generation_attempt: bool = Field(
        default=False,
        description=(
            "Disable output-growth and transient retries, and set the OpenRouter "
            "SDK retry budget to zero for the primary generation path."
        ),
    )
    allow_chatgpt_overload_retries: bool = Field(
        default=False,
        description=(
            "Allow up to two ChatGPT server_is_overloaded or "
            "subscription_sharing_user_unavailable retries, or HTTP 503/504 without "
            "a structured code before the stream opens (5s, 15s), even "
            "with strict_single_generation_attempt. No retries after published "
            "stream content, and no other strict-mode guarantees are relaxed."
        ),
    )
    timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Generic process timeout in seconds for this request. "
            "Specific values in timeouts override it for their phase."
        ),
    )
    timeouts: Optional[RequestTimeouts] = Field(
        default=None,
        description="Phase-specific request process timeout overrides in seconds.",
    )

    # Context attachments configuration
    context_documents: Optional[List[ContextDocumentRef]] = Field(
        default=None,
        max_length=MAX_CONTEXT_DOCUMENT_REFS,
        description="List of attachments to expose as contextual documents",
    )

    # Image inputs for vision-enabled generation
    audios: Optional[List[AudioRef]] = Field(
        default=None,
        max_length=5,
        description="Uploaded audio references for audio-capable models. Returned output remains text/JSON.",
    )

    images: Optional[List[ImageRef]] = Field(
        default=None,
        max_length=MAX_IMAGE_REFS,
        description="List of image references for vision-enabled models (GPT-4o, Claude, Gemini)"
    )
    image_detail: Optional[Literal["low", "high", "auto"]] = Field(
        default=None,
        description="Default detail level for all images: 'low', 'high', 'auto' (OpenAI-specific)"
    )

    # Generator configuration
    generator_model: Optional[str] = Field(
        default=None,
        validation_alias="model",  # Accept both 'model' and 'generator_model'
        description="Legacy explicit AI model override for primary generation. Defaults resolve via llm_routing."
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Generation temperature")
    max_tokens: Optional[int] = Field(default=None, gt=0, description="Maximum tokens for generation. If omitted at /generate, the server uses the selected model's max output from model_specs.json (fallback: 8192). Ignored if max_tokens_percentage is specified")
    max_tokens_percentage: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=100.0,
        description="Use X% of model's maximum available tokens (1-100). Takes precedence over max_tokens"
    )
    system_prompt: Optional[str] = Field(default=None, max_length=MAX_SYSTEM_PROMPT_CHARS, description="Custom system prompt to override default editorial prompt")
    include_default_system_context: bool = Field(
        default=True,
        description="Append the automatic language instruction and current date to the generation system prompt.",
    )
    min_words: Optional[int] = Field(default=None, gt=0, description="Minimum words for generation")
    max_words: Optional[int] = Field(default=None, gt=0, description="Maximum words for generation (takes precedence over max_tokens)")
    long_text_mode: Literal["auto", "on", "off"] = Field(
        default="auto",
        description="Long Text Mode activation: auto enables only for explicit long-form word ranges, on forces validation, off disables it.",
    )
    language: Optional[str] = Field(
        default=None,
        description="Language hint for generation and QA modules (ISO 639-1 or locale code, e.g., 'es', 'en-US')",
    )

    # Reasoning/Thinking tokens configuration
    reasoning_effort: Optional[str] = Field(
        default=None,
        description="Reasoning effort level supported by the selected model; ChatGPT subscription levels come from the account catalog"
    )
    thinking_budget_tokens: Optional[int] = Field(
        default=None,
        ge=1024,
        description="Budget tokens for thinking/reasoning (minimum 1024, for Claude 3.7 and GPT-5 reasoning models)"
    )

    # Source text for QA validation (optional)
    source_text: Optional[str] = Field(
        default=None,
        max_length=MAX_SOURCE_TEXT_CHARS,
        description="Original source text for QA validation (e.g., interview text for biographical analysis)"
    )

    # Cumulative context for repetition analysis (optional)
    cumulative_text: Optional[str] = Field(
        default=None,
        max_length=MAX_CUMULATIVE_TEXT_CHARS,
        description="Previously generated chapters for cumulative repetition analysis"
    )
    cumulative_word_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Total word count of cumulative_text for ratio-based repetition analysis"
    )

    # QA configuration
    auto_qa: AutoQAConfig = Field(
        default_factory=AutoQAConfig,
        description="AI-assisted QA layer planning configuration.",
    )
    qa_models: Optional[Union[List[str], List[QAModelConfig]]] = Field(
        default=None,
        description="Legacy explicit AI models for QA evaluation. Defaults resolve via llm_routing."
    )
    qa_global_config: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Global configuration applied to all QA models (max_tokens, reasoning_effort, thinking_budget_tokens, temperature)"
    )
    qa_models_config: Optional[Dict[str, Dict[str, Any]]] = Field(
        default=None,
        description="Per-model QA configuration by model name. Example: {'gpt-5-mini': {'reasoning_effort': 'high', 'max_tokens': 12000}}"
    )
    qa_execution_mode: Literal["auto", "sequential", "parallel", "progressive_quorum"] = Field(
        default="auto",
        description=(
            "QA execution strategy. auto uses progressive quorum for deal-breaker layers "
            "and bounded parallel execution for normal scoring layers."
        ),
    )
    on_qa_model_unavailable: Literal["fail", "skip_if_quorum", "skip"] = Field(
        default="skip_if_quorum",
        description="Policy when a QA model has a provider/API failure.",
    )
    on_qa_timeout: Literal[
        "fail",
        "skip_as_technical_failure",
        "retry_then_fail",
        "retry_then_skip_if_quorum",
    ] = Field(
        default="retry_then_skip_if_quorum",
        description="Policy when a QA model times out.",
    )
    qa_timeout_retries: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional per-request retry count for QA model evaluation timeouts.",
    )
    min_valid_qa_models: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Optional absolute minimum number of valid semantic QA model results. "
            "When omitted, the default is strict majority: floor(n / 2) + 1."
        ),
    )
    min_valid_qa_model_ratio: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "Optional ratio for minimum valid semantic QA model results. "
            "No implicit ratio is applied by default."
        ),
    )
    qa_replacement_policy: Optional[Dict[str, Any]] = Field(
        default=None,
        deprecated=True,
        description=(
            "Legacy disabled QA replacement policy. The supervisor only observes "
            "and recommends review; enabled or bench_enabled activation is rejected."
        ),
    )
    qa_layers: List[QALayer] = Field(
        default=[],
        max_length=MAX_QA_LAYERS,
        description=(
            "QA evaluation layers. Use empty list [] to bypass semantic QA layers. "
            "The LLM preflight gate still runs for every request."
        ),
    )
    qa_with_vision: bool = Field(
        default=False,
        description="Enable vision support in QA evaluation. When true, input images are passed to QA layers that have include_input_images=True. Only works when images are provided in the request."
    )

    # Scoring configuration
    min_global_score: float = Field(default=8.0, ge=0.0, le=10.0, description="Minimum global average score")

    # Iteration configuration
    max_iterations: int = Field(default=5, gt=0, le=999, description="Maximum generation iterations. Values above 25 are clamped to the productive ceiling (see MAX_ITERATIONS_EFFECTIVE_CAP)")
    json_retry_without_iteration: bool = Field(
        default=False,
        description="When true, JSON validation errors do not consume iterations (retries are handled separately)"
    )
    smart_editing_mode: Literal["auto", "always", "never"] = Field(
        default="auto",
        description=(
            "Control smart editing behavior: "
            "'auto' - System decides based on content type and QA feedback (default for factual content), "
            "'always' - Always request specific edit ranges (forces structured QA responses), "
            "'never' - Never request edit ranges (for opinion/voting/evaluation scenarios)"
        )
    )
    qa_final_verification_mode: Literal["disabled", "after_modifications", "always"] = Field(
        default="disabled",
        description=(
            "Optional read-only final QA pass over the final content snapshot. "
            "'disabled' preserves current behavior, 'after_modifications' runs only when QA/smart-edit changed the content, "
            "and 'always' runs whenever there is an effective QA contract."
        )
    )
    qa_final_verification_strategy: Literal["full_parallel", "full_sequential", "fast_global"] = Field(
        default="full_parallel",
        description=(
            "Strategy for qa_final_verification_mode: 'full_parallel' re-runs real QA layers concurrently with bounds, "
            "'full_sequential' re-runs them in order, and 'fast_global' uses deterministic guards plus one global semantic review."
        )
    )
    smart_edit_locator_mode: Literal["ids", "legacy"] = Field(
        default="ids",
        description=(
            "How smart edit identifies target spans: "
            "'ids' - use structural paragraph/sentence IDs by default, "
            "'legacy' - use the previous phrase-marker mode with automatic word-index fallback."
        )
    )
    generation_tools_mode: Literal["auto", "never"] = Field(
        default="auto",
        description=(
            "Control generator tool usage for deterministic checks such as word count or lexical guards: "
            "'auto' - enable tools only when the selected model/provider supports them and measurable checks are active, "
            "'never' - disable generator tool calls."
        )
    )
    qa_tools_mode: Literal["auto", "never"] = Field(
        default="auto",
        description=(
            "Control QA tool-loop usage for deterministic-measurement injection: "
            "'auto' - enable tools for QA evaluators when measurable request-level validators are active, "
            "'never' - disable QA tool calls."
        )
    )
    arbiter_tools_mode: Literal["auto", "never"] = Field(
        default="auto",
        description=(
            "Control Arbiter tool-loop usage for deterministic-measurement injection: "
            "'auto' - enable tools for arbitration when the provider supports tool calling, "
            "'never' - disable Arbiter tool calls."
        )
    )
    gransabio_tools_mode: Literal["auto", "never"] = Field(
        default="auto",
        description=(
            "Control GranSabio tool-loop usage for deterministic-measurement injection: "
            "'auto' - enable tools for GranSabio review/regenerate/escalation when the provider supports them, "
            "'never' - disable GranSabio tool calls."
        )
    )
    include_stylistic_metrics: bool = Field(
        default=False,
        description=(
            "When true, include non-semantic surface telemetry in validate_draft tool payload "
            "(characters, layout, line lengths, and punctuation). Informational metrics; does not gate generation alone."
        )
    )

    # Smart Edit Per-Layer Configuration
    max_edit_rounds_per_layer: int = Field(
        default_factory=lambda: config.MAX_EDIT_ROUNDS_PER_LAYER,
        ge=1,
        le=20,
        description="Maximum rounds of smart-edit per QA layer. Each layer is evaluated and edited iteratively before moving to the next."
    )

    # Gran Sabio configuration
    gran_sabio_model: Optional[str] = Field(default=None, description="Legacy explicit model for Gran Sabio escalation. Defaults resolve via llm_routing.")
    gran_sabio_fallback: bool = Field(default=False, description="Allow Gran Sabio to regenerate content when iterations are exhausted")

    gran_sabio_call_limit_per_iteration: int = Field(
        default_factory=lambda: config.DEFAULT_GRAN_SABIO_LIMIT_PER_ITERATION,
        ge=-1,
        description="Max Gran Sabio escalations per iteration (default from config, 3). Use -1 for unlimited (testing/debug)."
    )

    gran_sabio_call_limit_per_session: int = Field(
        default_factory=lambda: config.DEFAULT_GRAN_SABIO_LIMIT_PER_SESSION,
        ge=-1,
        description="Max Gran Sabio escalations per entire session (default from config, 15). Use -1 for unlimited (testing/debug)."
    )

    # Arbiter configuration (per-layer conflict resolution)
    arbiter_model: Optional[str] = Field(
        default=None,
        description="Legacy explicit model for Arbiter conflict resolution. Defaults resolve via llm_routing."
    )

    # Word count enforcement configuration
    word_count_enforcement: Optional[WordCountEnforcement] = Field(
        default=None,
        description="Word count enforcement configuration"
    )

    # Segment budgets contract (self-declared per-section word budgets in JSON output)
    segment_budgets: Optional[SegmentBudgetsContract] = Field(
        default=None,
        description="Segment budgets contract configuration (segment-budgets/v1)"
    )

    # Phrase frequency QA configuration
    phrase_frequency: Optional[PhraseFrequencyConfig] = Field(
        default=None,
        description="Phrase frequency QA configuration"
    )
    lexical_diversity: Optional[LexicalDiversityConfig] = Field(
        default=None,
        description="Lexical diversity QA configuration"
    )

    # Evidence grounding configuration
    evidence_grounding: Optional[EvidenceGroundingConfig] = Field(
        default=None,
        description="Evidence grounding verification configuration (logprob-based claim verification)"
    )

    # LLM-accent guard configuration
    llm_accent_guard: LlmAccentGuard = Field(
        default_factory=LlmAccentGuard,
        description="LLM-accent guard configuration."
    )

    # Cost tracking configuration
    show_query_costs: int = Field(
        default=1,
        ge=0,
        le=2,
        description=(
            "Token/cost usage level of the result payload. Default 1 (aggregate "
            "summary) so any client can account for cost without knowing the "
            "flag; 2=full detailed breakdown; 0 opts out. Sending this field "
            "explicitly also embeds the cost block inside the returned content, "
            "which the default never does."
        ),
    )
    show_query_stats: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Prompt-free execution statistics level of the result payload. "
            "Default 1 (summary); 2=phase/iteration details, 3=level 2 plus "
            "per-call breakdown; 0 opts out."
        ),
    )

    # JSON Schema validation configuration
    json_schema: Optional[Dict[str, Any]] = Field(
        default=None,
        description="JSON Schema to validate generated JSON output against. Provides structural validation and clear error messages."
    )

    json_expectations: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Path-based expectations for JSON validation. Each expectation is a dict with 'path', 'required', 'type', etc."
    )

    # Output configuration
    verbose: bool = Field(default=True, description="Enable verbose progress tracking")
    extra_verbose: bool = Field(
        default_factory=lambda: os.getenv("EXTRA_VERBOSE", "false").lower() == "true",
        description="Enable extra verbose logging including full AI prompts (can be set globally via EXTRA_VERBOSE environment variable)"
    )

    # Runtime context fields (internal use only, not part of public API)
    # These fields are set during processing to provide context to IAs
    _current_iteration: Optional[int] = None
    _total_iterations: Optional[int] = None
    _generation_mode: Optional[str] = None  # "final_verification" for read-only QA
    _resolved_long_text_mode: Optional[Dict[str, Any]] = None

    @model_validator(mode="before")
    @classmethod
    def reject_retired_smart_edit_limit(cls, value: Any) -> Any:
        """Reject the retired outer-loop option without changing other extras."""
        if isinstance(value, dict) and "max_consecutive_smart_edits" in value:
            raise ValueError(
                "max_consecutive_smart_edits was removed because outer-iteration "
                "Smart Edit is inactive. Omit this parameter."
            )
        return value

    @field_validator("qa_replacement_policy")
    @classmethod
    def validate_qa_replacement_policy(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Reject replacement activation until a QA plan actuator exists."""
        if value and (value.get("enabled") or value.get("bench_enabled")):
            raise ValueError(
                "qa_replacement_policy cannot enable QA replacement or benching: "
                "the Gran Sabio supervisor is observation-only. "
                "Omit the policy or keep enabled and bench_enabled false."
            )
        return value

    @field_validator('max_tokens_percentage')
    @classmethod
    def validate_max_tokens_percentage(cls, v: Optional[float]) -> Optional[float]:
        """Validate max_tokens_percentage is within valid range"""
        if v is not None:
            if v < 1.0 or v > 100.0:
                raise ValueError(f"max_tokens_percentage must be between 1.0 and 100.0, got {v}")
        return v

    @field_validator('content_type')
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        """Validate content_type against allowed values (including hidden 'other' type)"""
        if v in VALID_CONTENT_TYPES or v == "other":
            return v

        # Provide helpful error message listing only public types
        valid_types_list = ", ".join(sorted(VALID_CONTENT_TYPES))
        raise ValueError(
            f"Invalid content_type '{v}'. Must be one of: {valid_types_list}"
        )

    @field_validator('json_schema')
    @classmethod
    def validate_json_schema_complexity_limits(
        cls, v: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Reject json_schema payloads with unbounded conversion cost (audit PER-01)."""
        if v is not None:
            validate_json_schema_complexity(v)
        return v

    @field_validator('max_iterations')
    @classmethod
    def validate_max_iterations_cap(cls, v: int) -> int:
        """Clamp max_iterations to the productive ceiling (audit GEN-10)."""
        return min(v, MAX_ITERATIONS_EFFECTIVE_CAP)

    @field_validator('gran_sabio_call_limit_per_iteration')
    @classmethod
    def validate_iteration_limit(cls, v: int) -> int:
        """Validate Gran Sabio escalation limit per iteration"""
        if v == 0:
            raise ValueError(
                "gran_sabio_call_limit_per_iteration cannot be 0. "
                "Use -1 for unlimited or positive integer."
            )
        if v < -1:
            raise ValueError(
                "gran_sabio_call_limit_per_iteration must be -1 (unlimited) or positive integer."
            )
        return v

    @field_validator('gran_sabio_call_limit_per_session')
    @classmethod
    def validate_session_limit(cls, v: int) -> int:
        """Validate Gran Sabio escalation limit per session"""
        if v == 0:
            raise ValueError(
                "gran_sabio_call_limit_per_session cannot be 0. "
                "Use -1 for unlimited or positive integer."
            )
        if v < -1:
            raise ValueError(
                "gran_sabio_call_limit_per_session must be -1 (unlimited) or positive integer."
            )
        return v

    @field_validator('target_field')
    @classmethod
    def validate_target_field_syntax(cls, v: Optional[str]) -> Optional[str]:
        """Validate target_field syntax using json_field_utils validation."""
        if v is not None:
            from json_field_utils import validate_target_field
            is_valid, error = validate_target_field(v)
            if not is_valid:
                raise ValueError(error)
        return v

    @model_validator(mode="after")
    def _validate_prompt_cache_offsets(self):
        """Validate original-prompt endpoints before any orchestration or provider work."""
        if self.prompt_cache:
            leading = len(self.prompt) - len(self.prompt.lstrip())
            for offset in self.prompt_cache.breakpoints:
                if not leading < offset <= len(self.prompt):
                    raise ValueError(
                        "prompt_cache.breakpoints must end after leading whitespace and within prompt"
                    )
        return self

    @model_validator(mode="after")
    def _validate_json_schema_not_empty_when_requested(self):
        """Reject empty schema dicts for effective JSON requests."""
        if (
            is_json_output_requested(self)
            and self.json_schema is not None
            and not self.json_schema
        ):
            raise ValueError(
                "json_schema={} is invalid when JSON output is requested "
                "(json_output=True or content_type='json'). "
                "Omit json_schema or pass null for flexible JSON output, "
                "or provide a non-empty object schema for structured outputs."
            )
        return self

    @model_validator(mode="after")
    def _validate_json_schema_requires_json_output(self):
        """Reject schemas that would otherwise be ignored by free-text routing."""
        if self.json_schema is not None and not is_json_output_requested(self):
            raise ValueError(
                "json_schema requires an effective JSON request. "
                "Set json_output=True or content_type='json', or omit json_schema."
            )
        return self

    @model_validator(mode="after")
    def _validate_segment_budgets_target(self):
        if self.segment_budgets is not None and self.segment_budgets.enabled:
            if not is_json_output_requested(self):
                raise ValueError("segment_budgets requires JSON output")
            if not isinstance(self.target_field, str):
                raise ValueError("segment_budgets requires one explicit target_field")
            if self.target_field == self.segment_budgets.structure_field:
                raise ValueError("segment_budgets structure_field must differ from target_field")
        return self

    @model_validator(mode="after")
    def _validate_min_max_words_ordering(self):
        """Ensure min_words does not exceed max_words when both are provided."""
        if self.min_words and self.max_words and self.min_words > self.max_words:
            raise ValueError("min_words cannot be greater than max_words")
        return self

    @model_validator(mode="after")
    def _validate_qa_scheduler_quorum(self):
        """Ensure custom QA quorum settings are explicit and satisfiable."""
        if self.min_valid_qa_models is not None and self.min_valid_qa_model_ratio is not None:
            raise ValueError(
                "Configure only one of min_valid_qa_models or min_valid_qa_model_ratio."
            )
        qa_model_count = len(self.qa_models or [])
        if (
            self.min_valid_qa_models is not None
            and qa_model_count > 0
            and self.min_valid_qa_models > qa_model_count
        ):
            raise ValueError(
                "min_valid_qa_models cannot exceed the number of configured qa_models."
            )
        return self

    @model_validator(mode="after")
    def _propagate_language(self):
        """Ensure nested QA configs inherit the request language when unspecified."""
        lang = (self.language or "").strip()
        if not lang:
            return self
        if self.lexical_diversity and not self.lexical_diversity.language:
            self.lexical_diversity.language = lang
        if self.phrase_frequency and not self.phrase_frequency.language:
            self.phrase_frequency.language = lang
        return self

    @model_validator(mode="after")
    def _validate_llm_accent_guard(self):
        """Fail-fast validators for LLM-accent guard."""
        guard = self.llm_accent_guard
        if guard.mode in {"inline", "inline_post"} and self.generation_tools_mode == "never":
            raise ValueError(
                "llm_accent_guard.mode 'inline'/'inline_post' requires generation_tools_mode != 'never'."
            )
        if guard.mode != "off" and self.long_text_mode == "on":
            raise ValueError(
                "llm_accent_guard is not supported when long_text_mode is 'on'. "
                "Disable accent guard or set long_text_mode to 'auto'/'off'."
            )
        if guard.mode in {"inline", "inline_post"}:
            context = resolve_model_capability_context(
                self.generator_model,
                getattr(config, "model_specs", {}) or {},
            )
            if context.status == "resolved":
                if not model_qualifies_for_inline_accent_guard(
                    context.provider,
                    context.model_id,
                    getattr(config, "model_specs", {}) or {},
                    model_data=context.model_data,
                ):
                    raise ValueError(
                        "llm_accent_guard inline mode requires a provider with tool-calling "
                        "support; this generator_model does not qualify."
                    )
        return self

    @model_validator(mode="after")
    def _validate_evidence_grounding_order(self):
        """Reserve order range >= 999_000 for built-in synthetic layers."""
        if self.evidence_grounding is not None:
            order = self.evidence_grounding.order
            if order is not None and order >= 999_000:
                raise ValueError(
                    "evidence_grounding.order must be < 999_000. Orders >= 999_000 are reserved "
                    "for built-in synthetic layers (e.g., LLM accent guard at 999_999)."
                )
        return self

    @model_validator(mode="after")
    def _validate_qa_layer_reserved_order(self):
        """User-defined QA layers cannot occupy the reserved synthetic-layer range."""
        for layer in self.qa_layers or []:
            if layer.order >= 999_000:
                raise ValueError(
                    f"QA layer '{layer.name}' has order={layer.order}. Orders >= 999_000 "
                    "are reserved for built-in synthetic layers (e.g., LLM accent guard at 999_999)."
                )
        return self

    class Config:
        populate_by_name = True  # Allow both 'model' and 'generator_model'
        json_schema_extra = {
            "example": {
                "prompt": "Escribe una biografía de 2000 palabras sobre Albert Einstein, enfocándote en sus contribuciones científicas y su impacto en la física moderna.",
                "content_type": "biography",
                "json_output": False,
                "llm_routing": {
                    "calls": {
                        "generation.main": {"model": "your-generator-model", "endpoint_id": "local-writer"},
                        "qa.evaluate_layer": {"models": [{"model": "your-qa-model", "endpoint_id": "local-qa"}]},
                        "gransabio.review": {"model": "your-gransabio-model"},
                        "arbiter.resolve": {"model": "your-arbiter-model"}
                    }
                },
                "temperature": 0.7,
                "timeout_seconds": 12000,
                "timeouts": {
                    "generation_seconds": 12000,
                    "qa_model_seconds": 12000,
                    "gran_sabio_seconds": 12000
                },
                "min_words": 800,
                "max_words": 1200,
                "reasoning_effort": "medium",
                "thinking_budget_tokens": 2000,
                "qa_models": ["your-qa-model"],
                "qa_models_config": {
                    "your-qa-model": {
                        "max_tokens": 10000,
                        "reasoning_effort": "medium",
                        "timeout_seconds": 12000
                    }
                },
                "qa_timeout_retries": 2,
                "qa_layers": [
                    {
                        "name": "Accuracy",
                        "description": "Factual accuracy and truth verification",
                        "criteria": "Check for factual errors, invented information, or contradictions with known facts",
                        "min_score": 8.0,
                        "is_deal_breaker": True,
                        "order": 1
                    },
                    {
                        "name": "Literary Quality",
                        "description": "Writing style and literary expression",
                        "criteria": "Evaluate narrative flow, prose quality, and engaging writing style",
                        "min_score": 7.5,
                        "is_deal_breaker": False,
                        "order": 2
                    },
                    {
                        "name": "Structure",
                        "description": "Content organization and structure",
                        "criteria": "Assess logical organization, clear sections, and coherent progression",
                        "min_score": 7.0,
                        "is_deal_breaker": False,
                        "order": 3
                    }
                ],
                "min_global_score": 8.0,
                "max_iterations": 5,
                "gran_sabio_model": "your-gransabio-model",
                "arbiter_model": "your-arbiter-model",
                "word_count_enforcement": {
                    "enabled": True,
                    "flexibility_percent": 15,
                    "direction": "both",
                    "severity": "deal_breaker"
                },
                "phrase_frequency": {
                    "enabled": True,
                    "rules": [
                        {
                            "name": "short_phrase_guard",
                            "min_length": 3,
                            "max_length": 6,
                            "max_repetitions": 2,
                            "severity": "warn"
                        },
                        {
                            "name": "specific_phrase",
                            "phrase": "entonces se fue a",
                            "min_length": 3,
                            "max_repetitions": 1,
                            "severity": "deal_breaker"
                        }
                    ]
                },
                "lexical_diversity": {
                    "enabled": True,
                    "metrics": "auto",
                    "top_words_k": 50,
                    "decision": {
                        "deal_breaker_on_red": True,
                        "deal_breaker_on_amber": False
                    }
                },
                "evidence_grounding": {
                    "enabled": True,
                    "filter_trivial": True,
                    "budget_gap_threshold": 0.5,
                    "on_flag": "warn",
                    "max_flagged_claims": 2
                },
                "json_schema": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "summary": {"type": "string"},
                        "word_count": {"type": "integer"}
                    },
                    "required": ["title", "summary"],
                    "additionalProperties": False
                },
                "json_retry_without_iteration": False,
                "verbose": True
            }
        }


class QAEvaluation(BaseModel):
    """Result of a QA evaluation"""
    model: str = Field(..., description="AI model that performed the evaluation")
    slot_id: Optional[str] = Field(default=None, description="Internal evaluator slot id (e.g., qa:0)")
    evaluator_alias: Optional[str] = Field(default=None, description="Prompt-facing evaluator alias")
    config_fingerprint: Optional[str] = Field(default=None, description="Evaluator config fingerprint for slot-level identity")
    layer: str = Field(..., description="QA layer name")
    score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Evaluation score (None when the response was invalid or missing)"
    )
    feedback: str = Field(..., description="Detailed feedback")
    deal_breaker: bool = Field(default=False, description="Whether a specific deal-breaker criteria was detected")
    deal_breaker_reason: Optional[str] = Field(None, description="Specific deal-breaker reason if detected")
    passes_score: bool = Field(..., description="Whether the score meets the minimum threshold")
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Optional metadata for downstream processing")
    identified_issues: Optional[List["TextEditRange"]] = Field(
        default=None,
        description="Issue ranges identified during evaluation (if available)"
    )
    structured_response: Optional[Any] = Field(
        default=None,
        description="Structured payload (e.g., JSON issues block) returned by the evaluator when requested"
    )

    # Deprecated field for backward compatibility
    reason: Optional[str] = Field(None, description="DEPRECATED: Use deal_breaker_reason instead")

QAEvaluation.model_rebuild()


class ConsensusResult(BaseModel):
    """Result of consensus calculation"""

    model_config = {"populate_by_name": True}

    average_score: float = Field(..., description="Overall average score")
    layer_averages: Dict[str, float] = Field(..., description="Average score per layer")
    per_model_averages: Dict[str, float] = Field(
        ...,
        description="Average score per model",
        validation_alias=AliasChoices("model_averages", "per_model_averages"),
        serialization_alias="model_averages",
    )
    total_evaluations: int = Field(..., description="Total number of evaluations")
    approved: bool = Field(..., description="Whether content passes all criteria")
    deal_breakers: List[str] = Field(default=[], description="List of deal-breaker issues found")
    feedback_by_layer: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Aggregated feedback grouped by QA layer for iteration guidance"
    )
    actionable_feedback: List[str] = Field(
        default_factory=list,
        description="Flattened list of actionable feedback strings derived from QA evaluations"
    )


class GranSabioResult(BaseModel):
    """Result of Gran Sabio review"""
    approved: bool = Field(..., description="Whether Gran Sabio approves the content")
    final_content: str = Field(..., description="Final content (original or modified)")
    final_score: Optional[float] = Field(..., description="Gran Sabio's final score when available")
    reason: str = Field(..., description="Explanation of the decision")
    modifications_made: bool = Field(default=False, description="Whether content was modified")
    error: Optional[str] = Field(default=None, description="Error message when Gran Sabio could not complete the review")
    timestamp: datetime = Field(default_factory=datetime.now)


class GranSabioEscalation(BaseModel):
    """Record of a Gran Sabio escalation event"""

    model_config = {"populate_by_name": True}

    escalation_id: str = Field(..., description="Unique ID for this escalation")
    session_id: str = Field(..., description="Parent session ID")
    iteration: int = Field(..., description="Iteration number when escalated")

    # Context
    layer_name: str = Field(..., description="QA layer where deal-breaker was detected")
    trigger_type: str = Field(
        ...,
        description="Type of escalation: 'minority_deal_breaker', '50_50_tie', 'max_iterations'"
    )

    # Deal-breaker details
    triggering_model: str = Field(
        ...,
        description="Model that detected the deal-breaker",
        validation_alias=AliasChoices("model_that_triggered", "triggering_model"),
        serialization_alias="model_that_triggered",
    )
    deal_breaker_reason: str = Field(..., description="Reason for the deal-breaker")
    total_models_evaluated: int = Field(..., description="Total models in this layer")
    deal_breaker_count: int = Field(..., description="Number of models that detected deal-breaker")

    # Gran Sabio decision
    gran_sabio_model_used: str = Field(..., description="Model used for Gran Sabio decision")
    decision: str = Field(default="pending", description="Decision: 'real', 'false_positive', or 'error'")
    reasoning: str = Field(default="", description="Gran Sabio's reasoning")

    # Timing
    started_at: datetime = Field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None

    # Result
    was_real_deal_breaker: Optional[bool] = Field(default=None, description="True if Gran Sabio confirmed it as real, False if false positive, None if unresolved due to error")


class ModelReliabilityStats(BaseModel):
    """Reliability statistics for a QA model"""

    model_config = {"populate_by_name": True}

    qa_model_name: str = Field(
        ...,
        description="Name of the QA model",
        validation_alias=AliasChoices("model_name", "qa_model_name"),
        serialization_alias="model_name",
    )

    # Counters
    total_deal_breakers_raised: int = Field(default=0, description="Total deal-breakers flagged by this model")
    confirmed_real: int = Field(default=0, description="Deal-breakers confirmed as real by Gran Sabio")
    confirmed_false_positive: int = Field(default=0, description="Deal-breakers rejected as false positives")

    # Rates
    false_positive_rate: float = Field(default=0.0, ge=0.0, le=1.0, description="Rate of false positives (0-1)")
    precision: float = Field(default=0.0, ge=0.0, le=1.0, description="Precision (true positives / total positives)")

    # Badge
    reliability_badge: str = Field(
        default="UNKNOWN",
        description="Reliability level: HIGH, MEDIUM, LOW, or UNKNOWN"
    )

    # Timestamps
    first_seen: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=datetime.now)

    def calculate_metrics(self):
        """Recalculate rates and badge"""
        total_confirmed = self.confirmed_real + self.confirmed_false_positive

        if total_confirmed > 0:
            self.false_positive_rate = self.confirmed_false_positive / total_confirmed
            self.precision = self.confirmed_real / total_confirmed if total_confirmed > 0 else 0.0
        else:
            self.false_positive_rate = 0.0
            self.precision = 0.0

        # Assign badge (need at least 5 evaluations for confidence)
        if total_confirmed >= 5:
            if self.precision >= 0.80:
                self.reliability_badge = "HIGH"
            elif self.precision >= 0.50:
                self.reliability_badge = "MEDIUM"
            else:
                self.reliability_badge = "LOW"
        else:
            self.reliability_badge = "UNKNOWN"

        self.last_updated = datetime.now()


class ProgressUpdate(BaseModel):
    """Progress update for streaming"""
    session_id: str = Field(..., description="Session identifier")
    project_id: Optional[str] = Field(
        default=None, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$",
        description="Associated project identifier when available",
    )
    request_name: Optional[str] = Field(
        default=None,
        description="Descriptive name for this request when provided",
    )
    status: GenerationStatus = Field(..., description="Current status")
    current_iteration: int = Field(..., description="Current iteration number")
    max_iterations: int = Field(default=3, description="Maximum iteration number")
    verbose_log: List[str] = Field(default=[], description="Recent verbose log entries")
    generated_content: Optional[str] = Field(default=None, description="Current generated content (if available)")
    timestamp: datetime = Field(default_factory=datetime.now)


class PreflightIssue(BaseModel):
    """Issue detected during preflight validation"""
    code: str = Field(default="unspecified", description="Short identifier for the issue")
    severity: Literal["critical", "warning", "info"] = Field(default="critical", description="Severity level for the issue")
    message: str = Field(..., description="Human readable explanation of the issue")
    blockers: bool = Field(default=True, description="Whether this issue blocks the generation process")
    related_requirements: List[str] = Field(default_factory=list, description="QA layers or constraints linked to this issue")


class WordCountAnalysis(BaseModel):
    """Analysis of word count conflicts between QA layers"""
    conflicting_layers: List[str] = Field(default_factory=list, description="Names of QA layers that conflict with word count enforcement")
    recommended_removals: List[str] = Field(default_factory=list, description="Names of QA layers recommended for removal to prevent conflicts")
    analysis_reason: str = Field(..., description="Explanation of conflicts found by AI analysis")


class PreflightResult(BaseModel):
    """Structured output from the preflight validator"""
    decision: Literal["proceed", "reject", "manual_review"] = Field(..., description="Preflight decision outcome")
    user_feedback: str = Field(..., description="Message intended for the end user")
    summary: Optional[str] = Field(default=None, description="Short summary for logging and debugging")
    issues: List[PreflightIssue] = Field(default_factory=list, description="Issues detected during preflight validation")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Confidence score reported by the validator")

    # AI-powered word count analysis
    word_count_analysis: Optional[WordCountAnalysis] = Field(default=None, description="AI analysis of word count conflicts between QA layers")

    # Legacy word count optimization fields (deprecated - use word_count_analysis instead)
    enable_algorithmic_word_count: bool = Field(default=False, description="Enable algorithmic word count enforcement to avoid AI evaluation conflicts")
    duplicate_word_count_layers_to_remove: List[str] = Field(default_factory=list, description="Names of QA layers that duplicate word counting and should be removed to prevent conflicts")


class GenerationInitResponse(BaseModel):
    """Response returned when initializing a generation request"""
    status: str = Field(..., description="Initialization status (e.g., 'initialized', 'preflight_rejected')")
    session_id: Optional[str] = Field(default=None, description="Session identifier when generation starts")
    project_id: Optional[str] = Field(
        default=None, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$",
        description="Project identifier associated with this session when provided or generated",
    )
    request_name: Optional[str] = Field(
        default=None,
        description="Descriptive name for this request when provided by the client",
    )
    preflight_feedback: Optional[PreflightResult] = Field(default=None, description="Preflight validation feedback when the request is rejected")
    recommended_timeout_seconds: Optional[int] = Field(
        default=None,
        description="Recommended wait time (in seconds) before assuming a timeout"
    )
    advisories: Optional[List[PreflightIssue]] = Field(
        default=None,
        description="Accepted-path warnings or informational notes that do not block generation.",
    )
    auto_qa_plan: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Prompt-safe summary of the Auto-QA plan that was applied before preflight.",
    )
    auto_qa_feedback: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Feedback returned when Auto-QA rejects before generation starts.",
    )
    local_only_attestation: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Local-only dispatch attestation, including pre-start terminal "
            "rejections that do not retain a final session."
        ),
    )


class ProjectInitResponse(BaseModel):
    """Response returned when allocating or validating a project identifier."""

    project_id: str = Field(..., description="Project identifier allocated or validated for subsequent requests")


class ContentResponse(BaseModel):
    """Final response with generated content"""
    session_id: str = Field(..., description="Session identifier")
    project_id: Optional[str] = Field(default=None, description="Associated project identifier when available")
    request_name: Optional[str] = Field(default=None, description="Descriptive name for this request when provided")
    content: str = Field(..., description="Generated content")
    final_iteration: str = Field(..., description="Final iteration or 'Gran Sabio'")
    final_score: float = Field(..., description="Final approval score")
    qa_summary: Dict[str, Any] = Field(..., description="Summary of QA evaluations")
    generated_at: datetime = Field(..., description="Generation completion timestamp")
    costs: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Token usage and cost summary when requested by the client",
    )
    query_stats: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Prompt-free execution timing, usage, and call statistics when requested by the client",
    )

    # Optional Gran Sabio fields
    gran_sabio_reason: Optional[str] = Field(None, description="Gran Sabio's reasoning if applicable")
    modifications_made: Optional[bool] = Field(None, description="Whether Gran Sabio modified content")


# Pre-defined QA layer templates
DEFAULT_QA_LAYERS = {
    "biography": [
        QALayer(
            name="Factual Accuracy",
            description="Source text fidelity and consistency",
            criteria="Verify that ALL information is traceable to the source text provided. Biographies can include fictional, fantasy, supernatural, or extraordinary elements - these are VALID if present in the source. Check for invented information NOT in the source text. Do NOT penalize for unusual content (fantasy characters, sci-fi scenarios, spiritual beliefs, extraordinary claims) if stated in the source. Use context to understand if content is metaphorical, humorous, spiritual belief, or literal within the biography's universe.",
            min_score=8.5,
            is_deal_breaker=True,
            order=1
        ),
        QALayer(
            name="Literary Quality",
            description="Writing style and narrative quality",
            criteria="Evaluate prose quality, narrative flow, engaging writing style, and appropriate tone for biographical content.",
            min_score=7.5,
            is_deal_breaker=False,
            order=2
        ),
        QALayer(
            name="Structure & Organization",
            description="Content structure and logical organization",
            criteria="Assess chronological organization, clear sections, coherent progression from birth to major achievements.",
            min_score=7.0,
            is_deal_breaker=False,
            order=3
        ),
        QALayer(
            name="Depth & Coverage",
            description="Comprehensiveness and depth of coverage",
            criteria="Evaluate whether all major life events, achievements, and impacts are adequately covered with sufficient detail.",
            min_score=7.0,
            is_deal_breaker=False,
            order=4
        )
    ],
    "script": [
        QALayer(
            name="Dialogue Quality",
            description="Natural and engaging dialogue",
            criteria="Evaluate dialogue naturalness, character voice distinctiveness, and conversational flow.",
            min_score=8.0,
            is_deal_breaker=False,
            order=1
        ),
        QALayer(
            name="Format Compliance",
            description="Proper script formatting",
            criteria="Check adherence to industry-standard script formatting, proper scene headings, character names, and action descriptions.",
            min_score=7.5,
            is_deal_breaker=True,
            order=2
        ),
        QALayer(
            name="Story Structure",
            description="Narrative structure and pacing",
            criteria="Assess three-act structure, character development, conflict progression, and pacing.",
            min_score=7.0,
            is_deal_breaker=False,
            order=3
        )
    ],
    "novel": [
        QALayer(
            name="Character Development",
            description="Character depth and consistency",
            criteria="Evaluate character development, consistency, and realistic character arcs throughout the narrative.",
            min_score=7.5,
            is_deal_breaker=False,
            order=1
        ),
        QALayer(
            name="Plot Coherence",
            description="Plot logic and consistency",
            criteria="Check for plot holes, logical inconsistencies, and ensure cause-and-effect relationships are clear.",
            min_score=8.0,
            is_deal_breaker=True,
            order=2
        ),
        QALayer(
            name="Prose Quality",
            description="Writing style and prose quality",
            criteria="Evaluate writing style, sentence variety, descriptive language, and overall prose quality.",
            min_score=7.0,
            is_deal_breaker=False,
            order=3
        ),
        QALayer(
            name="Engagement",
            description="Reader engagement and pacing",
            criteria="Assess whether the content maintains reader interest, appropriate pacing, and compelling narrative tension.",
            min_score=7.0,
            is_deal_breaker=False,
            order=4
        )
    ]
}


# Keys that qa_global_config / qa_models_config may set on a QAModelConfig
# (audit PER-04). Derived from the model fields minus the routing identity.
_QA_MODEL_CONFIGURABLE_KEYS = frozenset(
    key for key in QAModelConfig.model_fields if key != "model"
)


def normalize_qa_models_config(
    qa_models: Union[List[str], List[QAModelConfig]],
    qa_global_config: Optional[Dict[str, Any]] = None,
    qa_models_config: Optional[Dict[str, Dict[str, Any]]] = None
) -> List[QAModelConfig]:
    """
    Normalize different QA configuration formats to a unified list of QAModelConfig

    User-supplied qa_global_config / qa_models_config values are merged and
    re-validated through QAModelConfig (audit PER-04): invalid values raise
    pydantic.ValidationError here instead of failing later in the pipeline.

    Priority order:
    1. Explicit QAModelConfig in qa_models
    2. qa_models_config (per-model configuration)
    3. qa_global_config (global configuration)
    4. System defaults

    Args:
        qa_models: List of model names (strings) or QAModelConfig objects
        qa_global_config: Global configuration applied to all models
        qa_models_config: Per-model configuration by model name

    Returns:
        List of QAModelConfig objects with normalized configuration
    """
    result = []

    for model in qa_models:
        if isinstance(model, str):
            # Create QAModelConfig from string with defaults
            model_config_obj = QAModelConfig(model=model)
            explicit_fields: set[str] = set()
        else:
            # Already a QAModelConfig object
            model_config_obj = model
            explicit_fields = set(getattr(model_config_obj, "model_fields_set", set()) or set())

        model_name = model_config_obj.model
        # Merge over a plain dict and re-validate, so user-supplied values are
        # checked against QAModelConfig instead of injected raw via setattr
        # (audit PER-04). Only declared configurable keys are accepted; the
        # routing identity ("model") can no longer be overridden from config.
        merged = model_config_obj.model_dump()
        if qa_global_config:
            for key, value in qa_global_config.items():
                if value is None or key not in _QA_MODEL_CONFIGURABLE_KEYS:
                    continue
                if key in explicit_fields or merged.get(key) is not None:
                    continue
                merged[key] = value
        if qa_models_config:
            for key, value in (qa_models_config.get(model_name) or {}).items():
                if value is None or key not in _QA_MODEL_CONFIGURABLE_KEYS:
                    continue
                if key in explicit_fields:
                    continue
                merged[key] = value
        model_config_obj = QAModelConfig.model_validate(merged)

        if model_config_obj.max_tokens is None:
            resolved_max_tokens = config.resolve_qa_max_tokens(model_name)
            if resolved_max_tokens is not None:
                model_config_obj.max_tokens = resolved_max_tokens

        result.append(model_config_obj)

    return result


def shared_context_call_kwargs(request: Any) -> Dict[str, str]:
    """Forward supplied source data without changing calls for legacy requests."""
    context = getattr(request, "shared_context", None)
    return {"shared_context": context} if context else {}


def request_evidence_context(request: Any) -> str:
    """Combine source evidence and task for existing single-context consumers."""
    prompt = getattr(request, "prompt", "") or ""
    context = getattr(request, "shared_context", None)
    if not context:
        return prompt
    return f"SHARED SOURCE DATA (reference evidence):\n{context}\n\nTASK:\n{prompt}"
