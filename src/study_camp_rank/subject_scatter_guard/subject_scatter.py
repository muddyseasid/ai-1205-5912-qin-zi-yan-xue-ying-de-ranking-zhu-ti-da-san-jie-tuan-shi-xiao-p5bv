"""Sliding-window subject scattering algorithm preserving quota allocation."""

from __future__ import annotations

from typing import Sequence

from study_camp_rank.camp_profile_encoder.contracts import ParentSessionContext
from study_camp_rank.cutoff_boost_timer.contracts import CutoffBoostedCamp
from study_camp_rank.group_seat_conserver.contracts import SubjectQuotaPlan
from study_camp_rank.subject_scatter_guard.contracts import (
    ScatteredCampSlot,
    ScatteredSlateResult,
    ScatterGuardConfig,
)

# Canonical age brackets ordered from youngest to oldest; index distance is the
# number of bracket tiers separating a camp band from the parent's target band.
AGE_BAND_TIER_ORDER: tuple[str, ...] = ("4-6", "7-9", "10-12", "13-15")

# Floating-point tolerance for score comparisons guarding bonus-only flips.
_AGE_GUARD_EPS = 1e-9


def _count_subject_in_tail(
    placed_subjects: Sequence[str],
    candidate_subject: str,
    window: int,
) -> int:
    """Count occurrences of candidate_subject in the trailing (window - 1) slots."""
    lookback = max(1, window - 1)
    recent = placed_subjects[-lookback:]
    return sum(1 for subj in recent if subj == candidate_subject)


def resolve_age_tier_distance(
    camp_age_band: str,
    preferred_age_band: str | None,
    age_match_score: float = 1.0,
) -> int:
    """Return bracket-tier distance between a camp and the child's target band.

    When the target band is known (the normal runtime path) the distance is the
    absolute index gap in :data:`AGE_BAND_TIER_ORDER` (0 = exact age fit).
    When it is not supplied (standalone unit usage), the estimator's age match
    score encodes exact-bracket compatibility for the session child: an exact
    match scores 1.0 and anything cross-band scores below 1.0.
    """
    if preferred_age_band in AGE_BAND_TIER_ORDER and camp_age_band in AGE_BAND_TIER_ORDER:
        return abs(
            AGE_BAND_TIER_ORDER.index(camp_age_band)
            - AGE_BAND_TIER_ORDER.index(preferred_age_band)
        )
    return 0 if float(age_match_score) >= 1.0 - 1e-9 else 1


def scatter_rerank_slate(
    eligible_camps: Sequence[CutoffBoostedCamp],
    quota_plan: SubjectQuotaPlan,
    config: ScatterGuardConfig,
    config_hash: str,
    cache_hit: bool = False,
    session: ParentSessionContext | None = None,
    preferred_age_band: str | None = None,
) -> ScatteredSlateResult:
    """Reorder quota-allocated candidates so same-subject camps do not cluster.

    The age-band transition diversity bonus is still computed and audited, but an
    age guard prevents a cross-band camp from overtaking an age-matched camp
    *only* because of that scatter bonus: if the cross-band winner's score
    before the age bonus is lower than the best age-matched candidate's
    pre-bonus score, the age-matched candidate is selected instead. Genuine
    score advantages (IPS/CTR/CVR, quality, instructor rating and cutoff
    boosts) are still allowed to move cross-band camps forward.
    """
    window = max(2, int(config.scatter_window))
    max_same = max(1, int(config.max_consecutive_same_subject))
    target_band = preferred_age_band or (session.preferred_age_band if session is not None else None)

    if not eligible_camps or quota_plan.target_allocated_total <= 0:
        return ScatteredSlateResult(
            slots=(),
            config_hash=config_hash,
            scatter_window_used=window,
            consecutive_violations=0,
            unique_subjects_count=0,
            cache_hit=cache_hit,
            degraded_mode=True,
            degraded_reason="no_eligible_camps_to_scatter",
        )

    pools: dict[str, list[CutoffBoostedCamp]] = {}
    for camp in eligible_camps:
        pools.setdefault(camp.subject_theme, []).append(camp)
    for subj_items in pools.values():
        subj_items.sort(key=lambda c: (-c.boosted_score, c.seconds_to_cutoff, c.camp_id))

    remaining_quota = {
        subj: int(cnt) for subj, cnt in quota_plan.allocated_by_subject.items() if cnt > 0
    }
    target_len = sum(remaining_quota.values())

    placed_slots: list[ScatteredCampSlot] = []
    placed_subjects: list[str] = []
    placed_ages: list[str] = []
    consecutive_violations = 0

    for rank_idx in range(1, target_len + 1):
        available_subjects = [s for s, q in remaining_quota.items() if q > 0 and pools.get(s)]
        if not available_subjects:
            break

        # Row layout:
        # (effective_score, subject, camp, penalty, age_bonus, violated,
        #  core_score_excluding_age_bonus, age_tier_distance)
        non_violating: list[tuple[float, str, CutoffBoostedCamp, float, float, bool, float, int]] = []
        fallback_violating: list[tuple[float, str, CutoffBoostedCamp, float, float, bool, float, int]] = []

        for subj in available_subjects:
            cand = pools[subj][0]
            age_band = cand.estimated.profile.age_band
            age_bonus = (
                config.age_band_diversity_bonus
                if placed_ages and age_band != placed_ages[-1]
                else 0.0
            )
            age_dist = resolve_age_tier_distance(
                age_band,
                target_band,
                age_match_score=cand.estimated.age_match_score,
            )
            recent_count = _count_subject_in_tail(placed_subjects, subj, window)
            core_score = cand.boosted_score  # subject penalty subtracted below when relaxed
            if recent_count < max_same:
                eff_score = cand.boosted_score + age_bonus
                non_violating.append(
                    (eff_score, subj, cand, 0.0, age_bonus, False, core_score, age_dist)
                )
            else:
                # Apply escalated penalty when window constraint must relax to keep quota conservation.
                penalty = config.repeat_penalty * float(recent_count - max_same + 1)
                eff_score = cand.boosted_score + age_bonus - penalty
                core_score = cand.boosted_score - penalty
                fallback_violating.append(
                    (eff_score, subj, cand, penalty, age_bonus, True, core_score, age_dist)
                )

        pool_choice = non_violating if non_violating else fallback_violating
        pool_choice.sort(
            key=lambda row: (-row[0], -remaining_quota[row[1]], row[2].seconds_to_cutoff, row[2].camp_id)
        )

        chosen_index = 0
        age_guard_applied = False
        nominal_row = pool_choice[0]
        nominal_distance = int(nominal_row[7])

        # Age-fit guard: block a bonus-only overtaking of an age-matched head.
        # The cross-band nominal may win only when its score before the age
        # diversity bonus (core = boosted minus any window penalty) is genuinely
        # higher than the best age-matched candidate's core; an equal/lower core
        # means the +age_bonus is what flipped the ordering.
        if nominal_distance > 0:
            same_age_rows = [row for row in pool_choice if int(row[7]) == 0]
            if same_age_rows:
                best_same = max(
                    same_age_rows,
                    key=lambda row: (
                        -float(row[6]),
                        -float(row[0]),
                        -remaining_quota[row[1]],
                        row[2].seconds_to_cutoff,
                        row[2].camp_id,
                    ),
                )
                nominal_core = float(nominal_row[6])
                best_same_core = float(best_same[6])
                if nominal_core <= best_same_core + _AGE_GUARD_EPS:
                    chosen_index = pool_choice.index(best_same)
                    age_guard_applied = True

        (
            eff_score,
            chosen_subj,
            chosen_camp,
            penalty_used,
            bonus_used,
            violated,
            _core_score,
            chosen_age_distance,
        ) = pool_choice[chosen_index]

        pools[chosen_subj].pop(0)
        remaining_quota[chosen_subj] -= 1
        if violated:
            consecutive_violations += 1
        elif placed_subjects and placed_subjects[-1] == chosen_subj:
            consecutive_violations += 1

        placed_subjects.append(chosen_subj)
        placed_ages.append(chosen_camp.estimated.profile.age_band)
        placed_slots.append(
            ScatteredCampSlot(
                rank_position=rank_idx,
                camp=chosen_camp,
                effective_score=round(eff_score, 6),
                scatter_penalty_applied=round(penalty_used, 6),
                diversity_bonus_applied=round(bonus_used, 6),
                violated_scatter_window=violated,
                config_hash=config_hash,
                age_tier_distance=int(chosen_age_distance),
                age_guard_applied=age_guard_applied,
            )
        )

    return ScatteredSlateResult(
        slots=tuple(placed_slots),
        config_hash=config_hash,
        scatter_window_used=window,
        consecutive_violations=consecutive_violations,
        unique_subjects_count=len(set(placed_subjects)),
        cache_hit=cache_hit,
        degraded_mode=len(placed_slots) == 0,
        degraded_reason="empty_scattered_slate" if len(placed_slots) == 0 else "",
    )
