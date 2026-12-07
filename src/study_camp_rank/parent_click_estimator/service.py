"""Service facade for M2 parent click and group conversion estimation."""

from __future__ import annotations

from typing import Any

from study_camp_rank.camp_profile_encoder.contracts import (
    NormalizedCampBatch,
    ParentSessionContext,
)
from study_camp_rank.core.camp_wal_db import compute_config_hash
from study_camp_rank.parent_click_estimator.click_group_scorer import (
    max_shifted_softmax,
    score_camp_candidates,
)
from study_camp_rank.parent_click_estimator.contracts import (
    EstimatorConfig,
    ParentClickEstimateBatch,
)

_BASELINE_KEYS: tuple[str, ...] = (
    "price_mean_yuan",
    "price_std_yuan",
    "quality_mean",
    "quality_std",
)


class ParentClickEstimatorService:
    """Computes IPS-debiased, temperature-calibrated, OOD-guarded camp scores."""

    def __init__(
        self,
        config: EstimatorConfig | None = None,
        max_ood_ratio: float = 0.65,
    ) -> None:
        self._config = config or EstimatorConfig()
        self._max_ood_ratio = max_ood_ratio
        self._ood_baseline_hash = self._compute_baseline_hash(self._config)

    @staticmethod
    def _compute_baseline_hash(config: EstimatorConfig) -> str:
        """Fingerprint the price/quality baseline used for OOD z-scores."""
        return compute_config_hash({key: getattr(config, key) for key in _BASELINE_KEYS})

    @property
    def config(self) -> EstimatorConfig:
        return self._config

    @property
    def ood_baseline_hash(self) -> str:
        """Current price/quality baseline fingerprint.

        Recomputing this hash whenever the rule baseline changes lets M4/M3
        cache keys invalidate anomaly scores produced under an old baseline.
        """
        return self._ood_baseline_hash

    def update_config(self, raw_params: dict[str, Any]) -> EstimatorConfig:
        """Update estimator calibration settings from a strategy parameter payload."""
        merged = self._config.to_dict()
        for key in merged:
            if key in raw_params:
                merged[key] = float(raw_params[key])
        merged["temperature"] = max(0.05, float(merged["temperature"]))
        merged["min_propensity_clip"] = min(0.95, max(0.01, float(merged["min_propensity_clip"])))
        self._config = EstimatorConfig(**merged)
        self._ood_baseline_hash = self._compute_baseline_hash(self._config)
        return self._config

    def apply_rule_baseline(self, baseline_rules: dict[str, float]) -> str:
        """Apply the published price/quality rule baseline from M1 policies.

        Returns the new baseline fingerprint; anomaly scores and downstream
        boost/scatter caches keyed by this fingerprint are thereby invalidated
        when the rule update changes mean/std.
        """
        applicable = {key: float(baseline_rules[key]) for key in _BASELINE_KEYS if key in baseline_rules}
        if applicable:
            self.update_config(applicable)
        return self._ood_baseline_hash

    def estimate(
        self,
        batch: NormalizedCampBatch,
        session: ParentSessionContext,
    ) -> ParentClickEstimateBatch:
        """Score normalized camp profiles for the parent session."""
        if batch.is_empty:
            return ParentClickEstimateBatch(
                items=(),
                temperature_used=self._config.temperature,
                ood_count=0,
                ood_ratio=0.0,
                circuit_tripped=False,
                degraded_mode=True,
                degraded_reason=batch.degraded_reason or "empty_candidate_batch",
                ood_baseline_hash=self._ood_baseline_hash,
            )
        return score_camp_candidates(
            profiles=batch.profiles,
            session=session,
            config=self._config,
            max_ood_ratio=self._max_ood_ratio,
            ood_baseline_hash=self._ood_baseline_hash,
        )

    def calibrate_probabilities(self, logits: list[float], temperature: float | None = None) -> list[float]:
        """Expose max-shifted Softmax probability calibration for diagnostics."""
        temp = self._config.temperature if temperature is None else temperature
        return max_shifted_softmax(logits, temperature=temp)
