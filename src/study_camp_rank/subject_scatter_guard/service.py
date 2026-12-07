"""Service facade for M3 subject quota scatter guard with config_hash cache invalidation."""

from __future__ import annotations

from typing import Any

from study_camp_rank.camp_profile_encoder.contracts import ParentSessionContext
from study_camp_rank.cutoff_boost_timer.contracts import CutoffBoostBatch
from study_camp_rank.group_seat_conserver.contracts import SubjectQuotaPlan
from study_camp_rank.subject_scatter_guard.contracts import (
    ScatteredSlateResult,
    ScatterGuardConfig,
)
from study_camp_rank.subject_scatter_guard.subject_scatter import scatter_rerank_slate


class SubjectScatterGuardService:
    """Enforces subject-theme sliding-window scattering keyed by strategy config_hash."""

    def __init__(
        self,
        config: ScatterGuardConfig | None = None,
        config_hash: str = "default-v1",
    ) -> None:
        self._config = config or ScatterGuardConfig()
        self._config_hash = config_hash
        self._slate_cache: dict[tuple[Any, ...], ScatteredSlateResult] = {}

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def config(self) -> ScatterGuardConfig:
        return self._config

    @property
    def cache_size(self) -> int:
        return len(self._slate_cache)

    def apply_strategy_config(self, config_hash: str, raw_params: dict[str, Any]) -> None:
        """Apply broadcasted config_hash and purge cached scatter layouts."""
        merged = self._config.to_dict()
        for key in merged:
            if key in raw_params:
                merged[key] = raw_params[key]
        self._config = ScatterGuardConfig(
            scatter_window=max(2, int(merged["scatter_window"])),
            max_consecutive_same_subject=max(1, int(merged["max_consecutive_same_subject"])),
            repeat_penalty=max(0.0, float(merged["repeat_penalty"])),
            age_band_diversity_bonus=max(0.0, float(merged["age_band_diversity_bonus"])),
        )
        self._config_hash = config_hash
        self._slate_cache.clear()

    def rerank(
        self,
        cutoff_batch: CutoffBoostBatch,
        quota_plan: SubjectQuotaPlan,
        session: ParentSessionContext | None = None,
    ) -> ScatteredSlateResult:
        """Scatter eligible camps using current config_hash and quota plan."""
        preferred_age_band = session.preferred_age_band if session is not None else None
        baseline_hash = getattr(cutoff_batch, "ood_baseline_hash", "") or ""
        signature = tuple(
            (c.camp_id, round(c.boosted_score, 5), c.estimated.profile.remaining_seats)
            for c in cutoff_batch.eligible_items
        )
        cache_key = (
            self._config_hash,
            baseline_hash,
            preferred_age_band or "",
            signature,
            quota_plan.target_allocated_total,
        )
        cached = self._slate_cache.get(cache_key)
        if cached is not None:
            return ScatteredSlateResult(
                slots=cached.slots,
                config_hash=cached.config_hash,
                scatter_window_used=cached.scatter_window_used,
                consecutive_violations=cached.consecutive_violations,
                unique_subjects_count=cached.unique_subjects_count,
                cache_hit=True,
                degraded_mode=cached.degraded_mode,
                degraded_reason=cached.degraded_reason,
            )

        result = scatter_rerank_slate(
            eligible_camps=cutoff_batch.eligible_items,
            quota_plan=quota_plan,
            config=self._config,
            config_hash=self._config_hash,
            cache_hit=False,
            session=session,
            preferred_age_band=preferred_age_band,
        )
        self._slate_cache[cache_key] = result
        return result
