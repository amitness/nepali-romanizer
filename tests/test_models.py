"""Unit tests for EMCharAligner, JointMultigramWFST, KneserNeyLM, and serialization."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from nepali_romanizer.aligner import EMCharAligner
from nepali_romanizer.config import ModelConfig
from nepali_romanizer.lm import KneserNeyLM
from nepali_romanizer.serialization import MAGIC_HEADER, ModelArtifact, load_model, save_model
from nepali_romanizer.wfst import JointMultigramWFST


@pytest.fixture
def synthetic_artifact() -> ModelArtifact:
    pairs = Counter({
        ("नेपाल", "nepal"): 50,
        ("नेपालको", "nepalko"): 40,
        ("घर", "ghar"): 60,
        ("घरको", "gharko"): 30,
        ("राम्रो", "ramro"): 50,
        ("छ", "chha"): 80,
        ("हो", "ho"): 70,
    })
    aligner = EMCharAligner(max_rom=4).fit(pairs, n_iters=4)
    wfst = JointMultigramWFST(order=5).fit(pairs, aligner)
    word_lm = KneserNeyLM(discount=0.75).fit([
        ["nepal", "ramro", "chha"],
        ["ghar", "ramro", "chha"],
        ["nepalko", "ghar", "ramro", "ho"],
    ])
    return ModelArtifact(
        config=ModelConfig(use_cmu=False),
        wfst=wfst,
        word_lm=word_lm,
        en_lex={"अफिस": {"office": 5}},
        dev_tot={"अफिस": 5, "नेपाल": 50},
    )


def test_aligner_and_wfst_decode(synthetic_artifact: ModelArtifact) -> None:
    top = synthetic_artifact.wfst.decode_topk("नेपाल", k=3)
    assert top
    assert top[0][0] == "nepal"


def test_serialization_round_trip_excludes_caches_and_preserves_scores(
    synthetic_artifact: ModelArtifact,
    tmp_path: Path,
) -> None:
    # Warm caches before saving to ensure caches do not leak into disk format.
    before_wfst = synthetic_artifact.wfst.decode_topk("नेपालको", k=3)
    before_lm = synthetic_artifact.word_lm.logp("<s>", "nepal", "ramro")
    assert len(synthetic_artifact.wfst._lp_cache) > 0
    assert len(synthetic_artifact.word_lm._cache) > 0

    out_path = tmp_path / "test.nrm"
    save_model(synthetic_artifact, out_path)
    assert out_path.read_bytes().startswith(MAGIC_HEADER)

    loaded = load_model(out_path)
    assert len(loaded.wfst._lp_cache) == 0
    assert len(loaded.wfst._decode_cache) == 0
    assert len(loaded.word_lm._cache) == 0
    assert loaded.wfst.decode_topk("नेपालको", k=3) == before_wfst
    assert loaded.word_lm.logp("<s>", "nepal", "ramro") == pytest.approx(before_lm, abs=1e-10)
    # Only dev_tot entries relevant to en_lex are persisted.
    assert loaded.dev_tot == {"अफिस": 5}


def test_load_model_rejects_invalid_header(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"not-a-valid-nrm-file")
    with pytest.raises(ValueError):
        load_model(bad)


def test_nbest_deduplicates_surface_collisions_and_backfills(
    synthetic_artifact: ModelArtifact,
) -> None:
    from nepali_romanizer.decoder import RomanizerPipeline, ViterbiDecoder

    # Duplicate word candidates in a lattice should be deduplicated by summing
    # their probabilities (logsumexp in log-space).
    decoder = ViterbiDecoder(lm=None, lm_weight=0.0)
    lattices = [[("nepal", -0.1), ("nepal", -0.5), ("nepaal", -0.8)]]
    deduped = decoder.decode_nbest(lattices, n=2)
    assert deduped[0][0] == ["nepal"]
    assert deduped[0][1] > -0.1  # combined probability mass is higher than either single path
    assert deduped[1] == (["nepaal"], -0.8)

    raw = decoder.decode_nbest(lattices, n=2, deduplicate=False)
    assert raw == [(["nepal"], -0.1), (["nepal"], -0.5)]

    # Surface collisions across token boundaries ("a b" + "c" == "a" + "b c")
    # should sum their probability mass and backfill the next unique candidate.
    pipe = RomanizerPipeline(synthetic_artifact.wfst, lm=None, config=ModelConfig(lm_weight=0.0, use_cmu=False))
    stub_lattices = {
        "क": [("a b", -0.1), ("a", -0.2), ("x", -0.9)],
        "ख": [("c", -0.1), ("b c", -0.2), ("y", -0.9)],
    }
    pipe.candidate_gen.candidates_for_decoding = lambda w: [(r, s, False) for r, s in stub_lattices[w]]  # type: ignore[method-assign]
    top_dedup = pipe.decode_nbest("क ख", n=2, deduplicate=True)
    top_raw = pipe.decode_nbest("क ख", n=9, deduplicate=False)
    expected_abc_prob = sum(p for s, p in top_raw if s == "a b c")
    assert len(top_dedup) == 2
    assert top_dedup[0][0] == "a b c"
    assert top_dedup[0][1] == pytest.approx(expected_abc_prob, abs=1e-9)
    assert top_dedup[1][0] != "a b c"
