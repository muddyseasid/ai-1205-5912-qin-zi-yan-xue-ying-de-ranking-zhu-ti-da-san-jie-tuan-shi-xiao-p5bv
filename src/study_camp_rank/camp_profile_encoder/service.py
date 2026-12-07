"""Service facade for M1 camp profile encoding and policy loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from study_camp_rank.camp_profile_encoder.camp_parser import (
    normalize_parent_session,
    parse_and_normalize_camps,
)
from study_camp_rank.camp_profile_encoder.contracts import (
    NormalizedCampBatch,
    ParentSessionContext,
)
from study_camp_rank.core.camp_wal_db import compute_config_hash

# Fallback price/quality baselines used only when a policy file omits the
# corresponding rule section. These mirror the shipped policy rules.
DEFAULT_PRICE_RULES: dict[str, float] = {
    "price_mean_yuan": 468.0,
    "price_std_yuan": 195.0,
}
DEFAULT_QUALITY_RULES: dict[str, float] = {
    "quality_mean": 0.78,
    "quality_std": 0.11,
}


class CampProfileEncoderService:
    """Encodes raw camp lists and parent queries into validated contracts."""

    def __init__(self, policy_path: str | Path | None = None) -> None:
        self._aliases: dict[str, str] = {}
        self._policy_data: dict[str, Any] = {}
        self._policy_path: Path | None = None
        self._default_slate_size = 8
        if policy_path:
            self.load_policies(policy_path)

    @property
    def subject_aliases(self) -> dict[str, str]:
        """Current custom Chinese/English alias map shared by camps and sessions."""
        return dict(self._aliases)

    @property
    def policy_data(self) -> dict[str, Any]:
        """Raw loaded policy document (aliases, bounds, baseline rules)."""
        return dict(self._policy_data)

    def load_policies(self, policy_path: str | Path) -> dict[str, Any]:
        """Load subject alias and numeric bound policies from disk."""
        path = Path(policy_path)
        self._policy_path = path
        if not path.exists():
            self._policy_data = {}
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        self._policy_data = data if isinstance(data, dict) else {}
        aliases = self._policy_data.get("subject_aliases")
        if isinstance(aliases, dict):
            self._aliases = {str(k): str(v) for k, v in aliases.items()}
        return self._policy_data

    def price_quality_baseline(self) -> dict[str, float]:
        """Resolve the current price/quality OOD baseline from policy rules.

        The returned keys match ``EstimatorConfig`` baseline fields so the M2
        estimator always scores anomaly z-scores against the rule version the
        policy currently publishes.
        """
        price_bounds = self._policy_data.get("price_bounds")
        quality_bounds = self._policy_data.get("quality_bounds")
        price_bounds = price_bounds if isinstance(price_bounds, dict) else {}
        quality_bounds = quality_bounds if isinstance(quality_bounds, dict) else {}
        return {
            "price_mean_yuan": float(price_bounds.get("mean", DEFAULT_PRICE_RULES["price_mean_yuan"])),
            "price_std_yuan": max(
                1.0, float(price_bounds.get("std", DEFAULT_PRICE_RULES["price_std_yuan"]))
            ),
            "quality_mean": float(quality_bounds.get("mean", DEFAULT_QUALITY_RULES["quality_mean"])),
            "quality_std": max(
                0.05, float(quality_bounds.get("std", DEFAULT_QUALITY_RULES["quality_std"]))
            ),
        }

    def rules_fingerprint(self) -> str:
        """Deterministic fingerprint of the price/quality baseline rules.

        Changing mean/std (a rule update) changes the fingerprint, which the
        estimator/downstream caches use to void anomaly scores computed under
        an older baseline.
        """
        baseline = self.price_quality_baseline()
        rule_version = self._policy_data.get("rules_version")
        payload: dict[str, Any] = {"baseline": baseline}
        if rule_version is not None:
            payload["rules_version"] = str(rule_version)
        return compute_config_hash(payload)

    def encode_catalog(
        self,
        raw_camps: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    ) -> NormalizedCampBatch:
        """Validate and normalize raw camp candidates with  safety."""
        return parse_and_normalize_camps(raw_camps, custom_aliases=self._aliases)

    def encode_session(
        self,
        raw_session: dict[str, Any] | None,
        default_now_ts: str = "2026-12-05T10:00:00Z",
    ) -> ParentSessionContext:
        """Normalize a parent search session request.

        Session subject aliases are resolved with the exact same policy alias
        map as camp themes, so fine-ranking affinity and M5 quota weighting
        consistently reference one canonical subject.
        """
        return normalize_parent_session(
            raw_session,
            default_now_ts=default_now_ts,
            default_slate_size=self._default_slate_size,
            custom_aliases=self._aliases,
        )

    def summarize_batch(self, batch: NormalizedCampBatch) -> dict[str, Any]:
        """Build subject and age-band counts from a normalized batch."""
        subject_counts: dict[str, int] = {}
        age_counts: dict[str, int] = {}
        for profile in batch.profiles:
            subject_counts[profile.subject_theme] = subject_counts.get(profile.subject_theme, 0) + 1
            age_counts[profile.age_band] = age_counts.get(profile.age_band, 0) + 1
        return {
            "raw_count": batch.raw_count,
            "valid_count": batch.valid_count,
            "rejected_count": batch.rejected_count,
            "is_empty": batch.is_empty,
            "degraded_mode": batch.degraded_mode,
            "subject_counts": subject_counts,
            "age_counts": age_counts,
        }
