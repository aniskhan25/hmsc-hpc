import json
from pathlib import Path


PREREGISTRATION = Path(
    "docs/neural_hmsc_importance_sampling_v0_1_"
    "preregistration_2026-08-01.md"
)
SEED_AUDIT = Path(
    "docs/neural_hmsc_importance_sampling_v0_1_"
    "seed_audit_2026-08-01.json.md"
)
ROADMAP = Path("docs/neural_hmsc_importance_sampling_roadmap.md")


def test_seed_audit_is_fresh_role_separated_and_fully_sealed():
    audit = json.loads(SEED_AUDIT.read_text(encoding="utf-8"))
    assert audit["protocol"] == "neural_hmsc_importance_sampling_v0_1"
    assert audit["decision"] == "reserve_fresh_blocks_without_opening"
    assert audit["simulation_generation_called"] is False
    assert audit["mcmc_generation_called"] is False
    assert audit["scheduler_submission_performed"] is False
    assert audit["artifact_output_created"] is False
    assert audit["all_reserved_blocks_opened"] is False
    assert audit["freshness_check"]["all_absent_before_this_audit"] is True

    occupied = set()
    for record in audit["blocks"].values():
        assert record["opened"] is False
        values = (
            range(record["range"][0], record["range"][1] + 1)
            if "range" in record
            else record["values"]
        )
        values = set(values)
        assert len(values) == record["count"]
        assert occupied.isdisjoint(values)
        occupied.update(values)

    assert audit["retired_and_forbidden"]["generative_iid_v2"] == [
        511000001,
        515000324,
    ]
    assert audit["retired_and_forbidden"]["neural_transport_hmsc_v0_1"] == [
        711000001,
        719900002,
    ]


def test_preregistration_freezes_model_target_and_controls():
    record = PREREGISTRATION.read_text(encoding="utf-8")
    assert "preregister_fixed_effect_only_snis_before_implementation" in record
    assert "| sites | 40 |" in record
    assert "| species | 75 |" in record
    assert "| random levels | none |" in record
    assert "| latent factors | none |" in record
    assert "native_gibbs" in record
    assert "neural_snis" in record
    assert "masked autoregressive flow" in record.lower()
    assert "oracle-vs-Gibbs parity test" in record


def test_preregistration_puts_parity_before_efficiency():
    record = PREREGISTRATION.read_text(encoding="utf-8")
    parity = record.index("### Posterior-parity gates")
    efficiency = record.index("### Efficiency gates")
    assert parity < efficiency
    assert "ESS ratio (ESS / drawn samples) `>= 0.10`" in record
    assert "Pareto-`k̂` `<= 0.7`" in record
    assert "Posterior parity without efficiency improvement" in record
    assert "does not permit threshold tuning" in record


def test_preregistration_keeps_every_seed_and_implementation_sealed():
    record = PREREGISTRATION.read_text(encoding="utf-8")
    assert "does not authorize" in record
    assert "model implementation" in record
    assert "No seed opens automatically after implementation" in record
    assert "No post-hoc calibration" in record
    assert "Milestone 2 (iid latent factors) requires its own new preregistration" in record


def test_roadmap_reflects_m1_preregistration_without_authorizing_implementation():
    roadmap = ROADMAP.read_text(encoding="utf-8")
    assert "Milestone 1 preregistered; implementation not yet" in roadmap
    assert "fc324403dbd493b0f60e3617eaeec45b660569633f5a3bc2e5163385caedd875" in roadmap
    assert "2b3e34ecdc5a1c5f00aecf306457662b3d0a11a13b15ae33e7addf39e8b42b6a" in roadmap
    assert "**M0: Design lock.**\nStatus: **complete**" in roadmap
