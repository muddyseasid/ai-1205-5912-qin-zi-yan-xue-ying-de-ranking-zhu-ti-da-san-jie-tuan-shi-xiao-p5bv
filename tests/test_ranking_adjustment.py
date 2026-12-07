"""Regression tests for the age-theme balance adjustment batch.

Covers the four follow-up requirements:
1. Chinese theme aliases resolve identically in fine ranking (M2) and quota (M5).
2. The top slate balances age-fit with theme choice; a cross-band camp cannot
   overtake an age-matched camp purely via the scatter age bonus.
3. Price/quality rule updates move the OOD baseline fingerprint and invalidate
   anomaly scores/caches computed under the old baseline.
4. Instructor rating participates in the fine-ranking utility.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from study_camp_rank.camp_profile_encoder import CampProfileEncoderService
from study_camp_rank.cli import CampRerankRuntime, run_demo_command
from study_camp_rank.cutoff_boost_timer.contracts import CutoffBoostedCamp
from study_camp_rank.cutoff_boost_timer import CutoffBoostTimerService
from study_camp_rank.group_seat_conserver import GroupSeatConserverService
from study_camp_rank.group_seat_conserver.contracts import SubjectQuotaPlan
from study_camp_rank.parent_click_estimator import ParentClickEstimatorService
from study_camp_rank.subject_scatter_guard import (
    ScatterGuardConfig,
    SubjectScatterGuardService,
)
from study_camp_rank.subject_scatter_guard.subject_scatter import scatter_rerank_slate

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs" / "camp_rank_policies.json"
CATALOG_PATH = ROOT / "sample_data" / "study_camp_catalog.json"
SESSIONS_PATH = ROOT / "sample_data" / "parent_search_sessions.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestThemeAliasConsistency(unittest.TestCase):
    """Session Chinese aliases must use the same policy map as camp themes."""

    def test_session_alias_uses_policy_alias_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = Path(tmp) / "policies.json"
            policy.write_text(
                json.dumps(
                    {
                        "subject_aliases": {"星空主题": "astronomy", "非遗手作": "intangible_heritage"},
                        "price_bounds": {"mean": 468.0, "std": 195.0},
                        "quality_bounds": {"mean": 0.78, "std": 0.11},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            encoder = CampProfileEncoderService(policy_path=policy)
            session = encoder.encode_session(
                {"session_id": "S-ALIAS", "child_age": 8, "preferred_subjects": ["星空主题"]}
            )
            self.assertEqual(session.preferred_subjects, ("astronomy",))

            batch = encoder.encode_catalog(
                [
                    {
                        "camp_id": "ALIEN-AST-1",
                        "title": "自定义别名星空营",
                        "subject_theme": "星空主题",
                        "age_band": "7-9",
                        "remaining_seats": 4,
                        "open_ts": "2026-12-01T00:00:00Z",
                        "cutoff_ts": "2026-12-05T15:00:00Z",
                        "price_yuan": 460.0,
                    }
                ]
            )
            self.assertEqual(batch.valid_count, 1)
            self.assertEqual(batch.profiles[0].subject_theme, "astronomy")

            estimator = ParentClickEstimatorService()
            estimated = estimator.estimate(batch, session)
            self.assertEqual(estimated.items[0].subject_affinity_score, 1.0)

            timer = CutoffBoostTimerService()
            cutoff = timer.evaluate_batch(estimated, session)
            conserver = GroupSeatConserverService()
            plan = conserver.plan_quotas(cutoff, session)
            # Quota keys are canonical themes produced from the same alias map.
            self.assertIn("astronomy", plan.allocated_by_subject)
            self.assertEqual(plan.allocated_by_subject["astronomy"], 1)

    def test_runtime_rerank_normalizes_chinese_session_alias_end_to_end(self) -> None:
        catalog = _load_json(CATALOG_PATH)["camps"]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "alias_runtime.db"
            runtime = CampRerankRuntime(db_path=db_path)
            result = runtime.rerank(
                raw_camps=catalog,
                raw_session={
                    "session_id": "SES-CN-ALIAS",
                    "child_age": 8,
                    "preferred_age_band": "7-9",
                    "preferred_subjects": ["天文科普", "自然博物"],
                    "district": "海淀区",
                    "budget_yuan": 550.0,
                    "query_now_ts": "2026-12-05T10:00:00Z",
                    "slate_size": 8,
                },
            )
            self.assertEqual(result["session"]["preferred_subjects"], ["astronomy", "natural_history"])
            ranked_themes = {slot["subject_theme"] for slot in result["ranked_slots"]}
            self.assertIn("astronomy", ranked_themes)
            self.assertIn("natural_history", ranked_themes)
            self.assertTrue(result["quota_plan"]["quota_conserved"])


class TestAgeThemeBalanceTopSlate(unittest.TestCase):
    """The adjusted demo top slate keeps age-fit camps first without losing themes."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "balance.db"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_demo_top_positions_balance_age_and_theme(self) -> None:
        out = run_demo_command(db_path=str(self.db_path))
        result = out["result"]
        slots = result["ranked_slots"]
        self.assertEqual(len(slots), 8)
        self.assertEqual(result["consecutive_violations"], 0)
        self.assertTrue(result["quota_plan"]["quota_conserved"])
        self.assertIsInstance(result["age_guard_interventions"], int)
        self.assertTrue(result["ood_baseline_hash"])
        self.assertEqual(len(result["ood_baseline_hash"]), 16)

        ids = [slot["camp_id"] for slot in slots]
        bands = [slot["age_band"] for slot in slots]
        themes = {slot["subject_theme"] for slot in slots}

        # The six age-matched (7-9 for the 8-year-old) camps occupy the top six.
        self.assertEqual(bands[:6], ["7-9"] * 6)
        # Theme choice is preserved across all five canonical themes.
        self.assertEqual(
            themes,
            {
                "astronomy",
                "intangible_heritage",
                "natural_history",
                "field_robotics",
                "marine_ecology",
            },
        )
        # The exact bonus-flip distortion from the old ordering is corrected:
        # same-age CAMP-NH-302 now precedes cross-band CAMP-FR-401.
        self.assertLess(ids.index("CAMP-NH-302"), ids.index("CAMP-FR-401"))
        self.assertEqual(ids[:6], [
            "CAMP-NH-301",
            "CAMP-ME-501",
            "CAMP-AST-101",
            "CAMP-IH-201",
            "CAMP-AST-103",
            "CAMP-NH-302",
        ])

    def test_cross_band_camp_cannot_bonus_overtake_same_age_camp(self) -> None:
        """A +age-bonus flip against a higher-core same-age head is blocked."""
        encoder = CampProfileEncoderService()
        session = encoder.encode_session(
            {"session_id": "S-GUARD", "child_age": 8, "slate_size": 3,
             "query_now_ts": "2026-12-05T10:00:00Z"}
        )
        raw_camps = [
            {
                "camp_id": "SAME-AST", "subject_theme": "astronomy", "age_band": "7-9",
                "remaining_seats": 5, "min_group_size": 8, "enrolled_count": 4,
                "open_ts": "2026-12-01T00:00:00Z", "cutoff_ts": "2026-12-06T12:00:00Z",
                "price_yuan": 450.0, "base_quality": 0.90, "instructor_rating": 4.9,
                "historical_ctr": 0.25, "historical_group_cvr": 0.45, "logged_position": 1,
            },
            {
                "camp_id": "CROSS-FR", "subject_theme": "field_robotics", "age_band": "10-12",
                "remaining_seats": 5, "min_group_size": 8, "enrolled_count": 4,
                "open_ts": "2026-12-01T00:00:00Z", "cutoff_ts": "2026-12-06T12:00:00Z",
                "price_yuan": 450.0, "base_quality": 0.80, "instructor_rating": 4.8,
                "historical_ctr": 0.18, "historical_group_cvr": 0.30, "logged_position": 3,
            },
            {
                "camp_id": "ANCHOR-ME", "subject_theme": "marine_ecology", "age_band": "7-9",
                "remaining_seats": 5, "min_group_size": 8, "enrolled_count": 4,
                "open_ts": "2026-12-01T00:00:00Z", "cutoff_ts": "2026-12-06T12:00:00Z",
                "price_yuan": 450.0, "base_quality": 0.70, "instructor_rating": 4.7,
                "historical_ctr": 0.12, "historical_group_cvr": 0.20, "logged_position": 8,
            },
        ]
        batch = encoder.encode_catalog(raw_camps)
        estimated = ParentClickEstimatorService().estimate(batch, session)
        cutoff = CutoffBoostTimerService().evaluate_batch(estimated, session)
        quota = GroupSeatConserverService().plan_quotas(cutoff, session)
        scatter = SubjectScatterGuardService(
            config=ScatterGuardConfig(scatter_window=2, age_band_diversity_bonus=0.05),
            config_hash="guard-test",
        )
        result = scatter.rerank(cutoff, quota, session=session)
        slots = result.slots
        ids = [slot.camp.camp_id for slot in slots]

        # Step 2 is the decisive comparison: CROSS-FR's 0.05 transition bonus
        # would lift it (0.5324 + 0.05 = 0.5824) above SAME/ANCHOR core 0.5432.
        # The guard must keep the age-matched ANCHOR-ME in slot 2.
        self.assertEqual(ids[0], "SAME-AST")
        self.assertEqual(ids[1], "ANCHOR-ME")
        self.assertEqual(ids[2], "CROSS-FR")
        guarded = [slot for slot in slots if slot.age_guard_applied]
        self.assertTrue(guarded, "expected the age guard to intervene")
        self.assertEqual(guarded[0].camp.camp_id, "ANCHOR-ME")
        self.assertEqual(slots[2].age_tier_distance, 1)

    def test_exact_core_tie_still_blocks_bonus_only_flip(self) -> None:
        """When cores tie, the age bonus alone must not lift a cross-band head."""

        def boosted_camp(camp_id: str, subject: str, band: str, score: float) -> CutoffBoostedCamp:
            profile = SimpleNamespace(camp_id=camp_id, subject_theme=subject, age_band=band)
            estimate = SimpleNamespace(profile=profile, age_match_score=1.0 if band == "7-9" else 0.5)
            return CutoffBoostedCamp(
                estimated=estimate,  # type: ignore[arg-type]
                window_status="active",
                eligible=True,
                seconds_to_cutoff=3600.0,
                urgency_boost=0.0,
                near_group_boost=0.0,
                scarcity_boost=0.0,
                total_boost=0.0,
                boosted_score=score,
                config_hash="tie-test",
            )

        camps = [
            boosted_camp("LEAD-SAME", "astronomy", "7-9", 0.90),
            boosted_camp("TIE-SAME", "marine_ecology", "7-9", 0.60),
            boosted_camp("TIE-CROSS", "field_robotics", "10-12", 0.60),
        ]
        quota = SubjectQuotaPlan(
            requested_slate_size=3,
            target_allocated_total=3,
            actual_allocated_total=3,
            total_available_candidates=3,
            quota_conserved=True,
            deficit_slots=0,
            allocations=(),
            allocated_by_subject={"astronomy": 1, "marine_ecology": 1, "field_robotics": 1},
        )
        config = ScatterGuardConfig(scatter_window=2, age_band_diversity_bonus=0.05)
        result = scatter_rerank_slate(
            eligible_camps=camps,
            quota_plan=quota,
            config=config,
            config_hash="tie-test",
            preferred_age_band="7-9",
        )
        ids = [slot.camp.camp_id for slot in result.slots]
        self.assertEqual(ids, ["LEAD-SAME", "TIE-SAME", "TIE-CROSS"])
        slot2 = result.slots[1]
        self.assertTrue(slot2.age_guard_applied)
        self.assertEqual(slot2.diversity_bonus_applied, 0.0)
        cross_slot = result.slots[2]
        self.assertEqual(cross_slot.diversity_bonus_applied, 0.05)

    def test_genuine_score_advantage_still_allows_cross_band_camp(self) -> None:
        """The guard is not a hard age filter: a stronger cross-band camp wins on core score."""
        encoder = CampProfileEncoderService()
        session = encoder.encode_session(
            {"session_id": "S-GUARD-STRONG", "child_age": 8, "slate_size": 2,
             "query_now_ts": "2026-12-05T10:00:00Z"}
        )
        raw_camps = [
            {
                "camp_id": "WEAK-SAME", "subject_theme": "astronomy", "age_band": "7-9",
                "remaining_seats": 5, "open_ts": "2026-12-01T00:00:00Z",
                "cutoff_ts": "2026-12-06T12:00:00Z",
                "price_yuan": 450.0, "base_quality": 0.55,
                "historical_ctr": 0.05, "historical_group_cvr": 0.05, "logged_position": 20,
            },
            {
                "camp_id": "STRONG-CROSS", "subject_theme": "field_robotics", "age_band": "10-12",
                "remaining_seats": 5, "open_ts": "2026-12-01T00:00:00Z",
                "cutoff_ts": "2026-12-06T12:00:00Z",
                "price_yuan": 450.0, "base_quality": 0.95,
                "instructor_rating": 4.95,
                "historical_ctr": 0.30, "historical_group_cvr": 0.50, "logged_position": 2,
            },
        ]
        batch = encoder.encode_catalog(raw_camps)
        estimated = ParentClickEstimatorService().estimate(batch, session)
        cutoff = CutoffBoostTimerService().evaluate_batch(estimated, session)
        quota = GroupSeatConserverService().plan_quotas(cutoff, session)
        scatter = SubjectScatterGuardService(config_hash="guard-strong")
        result = scatter.rerank(cutoff, quota, session=session)
        ids = [slot.camp.camp_id for slot in result.slots]
        self.assertEqual(ids[0], "STRONG-CROSS")
        self.assertFalse(any(slot.age_guard_applied for slot in result.slots))


class TestInstructorRatingRanking(unittest.TestCase):
    """Instructor rating must move the fine-ranking score."""

    def test_higher_instructor_rating_scores_higher(self) -> None:
        encoder = CampProfileEncoderService()
        session = encoder.encode_session(
            {"session_id": "S-RATING", "child_age": 8, "budget_yuan": 900.0,
             "query_now_ts": "2026-12-05T10:00:00Z"}
        )
        template = {
            "subject_theme": "astronomy", "age_band": "7-9", "remaining_seats": 5,
            "open_ts": "2026-12-01T00:00:00Z", "cutoff_ts": "2026-12-06T12:00:00Z",
            "price_yuan": 450.0, "base_quality": 0.85, "historical_ctr": 0.2,
            "historical_group_cvr": 0.35, "logged_position": 3,
        }
        high = encoder.encode_catalog([dict(template, camp_id="R-HI", instructor_rating=4.98)])
        low = encoder.encode_catalog([dict(template, camp_id="R-LO", instructor_rating=3.6)])
        estimator = ParentClickEstimatorService()
        hi_item = estimator.estimate(high, session).items[0]
        lo_item = estimator.estimate(low, session).items[0]
        self.assertGreater(hi_item.instructor_rating_score, lo_item.instructor_rating_score)
        self.assertGreater(hi_item.estimator_score, lo_item.estimator_score)


class TestPriceQualityBaselineInvalidation(unittest.TestCase):
    """Updated price/quality rules must invalidate old-baseline anomaly scores."""

    def test_baseline_fingerprint_changes_with_rule_update(self) -> None:
        encoder = CampProfileEncoderService(policy_path=POLICY_PATH)
        old_rules = encoder.price_quality_baseline()
        estimator = ParentClickEstimatorService()
        initial_hash = estimator.ood_baseline_hash
        self.assertEqual(
            initial_hash,
            ParentClickEstimatorService._compute_baseline_hash(estimator.config),
        )
        self.assertEqual(old_rules["price_mean_yuan"], 468.0)
        self.assertEqual(old_rules["quality_mean"], 0.78)

        new_hash = estimator.apply_rule_baseline(
            {"price_mean_yuan": 520.0, "price_std_yuan": 120.0,
             "quality_mean": 0.80, "quality_std": 0.09}
        )
        self.assertNotEqual(new_hash, initial_hash)
        self.assertEqual(estimator.ood_baseline_hash, new_hash)
        self.assertAlmostEqual(estimator.config.price_mean_yuan, 520.0)
        self.assertAlmostEqual(estimator.config.price_std_yuan, 120.0)
        self.assertAlmostEqual(estimator.config.quality_mean, 0.80)
        self.assertAlmostEqual(estimator.config.quality_std, 0.09)

    def test_ood_assessment_recomputed_under_new_baseline(self) -> None:
        encoder = CampProfileEncoderService()
        session = encoder.encode_session(
            {"session_id": "S-BASE", "child_age": 8, "budget_yuan": 20000.0,
             "query_now_ts": "2026-12-05T10:00:00Z"}
        )
        camp = [
            {
                "camp_id": "PRICE-DRIFT", "subject_theme": "astronomy", "age_band": "7-9",
                "remaining_seats": 3, "open_ts": "2026-12-01T00:00:00Z",
                "cutoff_ts": "2026-12-05T15:00:00Z",
                "price_yuan": 1050.0, "base_quality": 0.85,
                "historical_ctr": 0.2, "historical_group_cvr": 0.35,
            }
        ]
        batch = encoder.encode_catalog(camp)

        old_estimator = ParentClickEstimatorService()
        old_batch = old_estimator.estimate(batch, session)
        old_item = old_batch.items[0]
        self.assertFalse(old_item.ood_rejected, f"old baseline should tolerate drift z={old_item.ood_z_score}")

        new_estimator = ParentClickEstimatorService()
        new_estimator.apply_rule_baseline(
            {"price_mean_yuan": 520.0, "price_std_yuan": 120.0}
        )
        new_batch = new_estimator.estimate(batch, session)
        new_item = new_batch.items[0]
        self.assertTrue(new_item.ood_rejected)
        self.assertIn("price_outlier", new_item.ood_reasons)
        self.assertNotEqual(new_batch.ood_baseline_hash, old_batch.ood_baseline_hash)

    def test_m4_cache_key_isolated_by_baseline_hash(self) -> None:
        encoder = CampProfileEncoderService()
        session = encoder.encode_session(
            {"session_id": "S-CACHE", "query_now_ts": "2026-12-05T10:00:00Z"}
        )
        batch = encoder.encode_catalog(
            [
                {
                    "camp_id": "CACHE-BASE", "subject_theme": "astronomy", "age_band": "7-9",
                    "remaining_seats": 2, "min_group_size": 8, "enrolled_count": 7,
                    "open_ts": "2026-12-01T00:00:00Z", "cutoff_ts": "2026-12-05T11:00:00Z",
                    "price_yuan": 460.0,
                }
            ]
        )
        estimator = ParentClickEstimatorService()
        estimated = estimator.estimate(batch, session)
        timer = CutoffBoostTimerService(config_hash="h1")
        first = timer.evaluate_batch(estimated, session)
        second = timer.evaluate_batch(estimated, session)
        self.assertEqual(second.cache_hits, 1)

        # Same items but a batch stamped with a new baseline fingerprint must
        # miss the old cache and recompute anomaly-derived boost results.
        from dataclasses import replace

        rebaselined = replace(estimated, ood_baseline_hash="baseline-v2")
        third = timer.evaluate_batch(rebaselined, session)
        self.assertEqual(third.cache_misses, 1)
        self.assertEqual(third.ood_baseline_hash, "baseline-v2")

    def test_runtime_loads_policy_baseline_and_reloads_rule_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = Path(tmp) / "camp_rank_policies.json"
            policy.write_text(
                json.dumps(
                    {
                        "subject_aliases": {"天文科普": "astronomy"},
                        "price_bounds": {"mean": 468.0, "std": 195.0},
                        "quality_bounds": {"mean": 0.78, "std": 0.11},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            db_path = Path(tmp) / "baseline_runtime.db"
            runtime = CampRerankRuntime(db_path=db_path, policies_path=policy)
            self.assertAlmostEqual(runtime.estimator.config.price_mean_yuan, 468.0)
            first_hash = runtime.estimator.ood_baseline_hash

            policy.write_text(
                json.dumps(
                    {
                        "subject_aliases": {"天文科普": "astronomy"},
                        "price_bounds": {"mean": 600.0, "std": 80.0},
                        "quality_bounds": {"mean": 0.82, "std": 0.07},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            runtime._sync_policy_rules()
            self.assertAlmostEqual(runtime.estimator.config.price_mean_yuan, 600.0)
            self.assertNotEqual(runtime.estimator.ood_baseline_hash, first_hash)

            catalog = _load_json(CATALOG_PATH)["camps"]
            result = runtime.rerank(catalog, _load_json(SESSIONS_PATH)["sessions"][0])
            self.assertEqual(len(result["ranked_slots"]), 8)


if __name__ == "__main__":
    unittest.main()
