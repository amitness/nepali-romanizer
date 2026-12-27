"""End-to-end regression, confidence, N-best, and CLI tests for Nepali Romanizer."""

from __future__ import annotations

import json

import pytest

from nepali_romanizer import (
    DEFAULT_MODEL_PATH,
    DecodeResult,
    Romanizer,
    cli,
    romanize,
    romanize_text,
    romanize_with_confidence,
)

BASELINE_SAMPLES: list[tuple[str, str, float]] = [
    ('नेपालको राजधानी काठमाडौं हो।', 'nepaalko raajadhaani kathmandu ho.', 0.7355),
    ('आज मौसम राम्रो छ।', 'aaja mausam ramro chha.', 0.8205),
    ('मेरो फ्रेन्डसँग आज अफिसबाट घर गयौँ।', 'mero friend sanga aaja office bata ghar gayau.', 0.4747),
    ('भेराइटीको सन् २०२६ का उत्कृष्ट अन्तर्राष्ट्रिय फिल्मको सूचीमा ‘एलिफेन्ट्स इन द फग’', 'variety ko sana 2026 ka utkrista antarrashtriya filmko suchimaa ‘elephants in the fog’', 0.2544),
    ('सभामुख संखुवासभा आउने कार्यक्रम किन भयो स्थगित ?', 'sabhamukh sankhuwasabha aaune karyakram kina bhayo sthagit ?', 0.5727),
    ('दुर्नाम एप्स्टिनलाई किशोरी जुटाइदिने रहस्यमयी प्रेमिका', 'durnam apstinlaai keeshori jutaidine rahasyamayi premika', 0.217),
    ('युक्रेनी सेनाको रोबोटले युद्धग्रस्त क्षेत्रबाट यसरी गर्\u200dयो नागरिकको उद्धार', 'yukreni senaako robot le yuddhagrasta kshetrabata yesari garyo nagarikko uddhaar', 0.2648),
    ('चितवनमा प्रधानमन्त्री शाह शनिबार दिनभर रिसोर्टमै', 'chitwanma pradhanamantri shah sanibar dinbhar resort mai', 0.3871),
    ('हाइ प्रेसरले मान्छेजस्तै सरकार पनि ढल्न सक्छ– विश्वप्रकाश शर्मा', 'hi pressure le manchijastai sarkaar pani dhalna sakchha– vishvaprakaash sharma', 0.3559),
    ('तिमीलाई मेरो नयाँ सेलुलर नेटवर्क र सुपरमार्केटबाहिरको फोटो कस्तो लाग्यो?', 'timilai mero naya cellular network ra supermarket bahirako photo kasto lagyo?', 0.622),
]


@pytest.fixture(scope="module")
def romanizer() -> Romanizer:
    return Romanizer()


def test_bundled_model_exists_and_is_compact() -> None:
    assert DEFAULT_MODEL_PATH.exists()
    assert DEFAULT_MODEL_PATH.stat().st_size < 10_000_000


@pytest.mark.parametrize(("dev", "expected_rom", "expected_conf"), BASELINE_SAMPLES)
def test_exact_baseline_parity_and_confidence(
    romanizer: Romanizer,
    dev: str,
    expected_rom: str,
    expected_conf: float,
) -> None:
    assert romanizer.romanize(dev) == expected_rom
    res = romanizer.romanize_with_confidence(dev)
    assert isinstance(res, DecodeResult)
    assert res.text == expected_rom
    assert res.confidence == pytest.approx(expected_conf, abs=0.05)
    assert len(res.words) > 0


def test_non_devanagari_and_digits(romanizer: Romanizer) -> None:
    assert romanizer.romanize("Hello २०२६।") == "Hello 2026."
    res = romanizer.romanize_with_confidence("२०२६।")
    assert res.text == "2026."
    assert res.confidence == 1.0
    assert res.words == ()


def test_convenience_and_batch_api(romanizer: Romanizer) -> None:
    assert romanize("आज मौसम राम्रो छ।") == "aaja mausam ramro chha."
    assert romanize(["नेपाल", "आज"]) == ["nepal", "aaja"]
    assert romanizer("आज मौसम राम्रो छ।") == "aaja mausam ramro chha."
    assert romanizer(["नेपाल", "आज"]) == ["nepal", "aaja"]
    assert romanize_text("आज मौसम राम्रो छ।") == "aaja mausam ramro chha."
    assert romanizer.romanize_batch(["नेपाल", "आज"]) == ["nepal", "aaja"]

    res = romanize_with_confidence("आज मौसम राम्रो छ।")
    assert res.text == "aaja mausam ramro chha."
    assert res.confidence == pytest.approx(0.8205, abs=0.05)

    one_scored = romanize("आज मौसम राम्रो छ।", return_scores=True)
    assert isinstance(one_scored, tuple)
    assert one_scored[0] == "aaja mausam ramro chha."


def test_nbest_beam_sampling(romanizer: Romanizer) -> None:
    text = "आज मौसम राम्रो छ।"
    top5 = romanize(text, n=5)
    assert isinstance(top5, list)
    assert len(top5) == 5
    assert top5[0] == romanize(text)
    assert len(set(top5)) == 5
    assert romanizer(text, n=3) == top5[:3]
    assert romanize_text(text, n=3) == top5[:3]
    assert romanizer.romanize_nbest(text, n=3) == top5[:3]

    scored = romanize(text, n=5, return_scores=True)
    assert [c for c, _ in scored] == top5
    assert romanizer.romanize_nbest_with_scores(text, n=5) == scored
    scores = [sc for _, sc in scored]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < sc <= 1.0 for sc in scores)
    assert sum(scores) <= 1.0 + 1e-9

    batch_nbest = romanize(["नेपाल", "आज"], n=2)
    assert len(batch_nbest) == 2
    assert all(len(cands) == 2 for cands in batch_nbest)

    assert romanize("Hello २०२६।", n=3) == ["Hello 2026."]

    with pytest.raises(ValueError):
        romanize(text, n=0)


def test_cli_text_and_json_modes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["आज", "मौसम", "राम्रो", "छ।"]) == 0
    assert capsys.readouterr().out.strip() == "aaja mausam ramro chha."

    assert cli.main(["--json", "आज", "मौसम", "राम्रो", "छ।"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["text"] == "aaja mausam ramro chha."
    assert parsed["confidence"] == pytest.approx(0.8205, abs=0.05)
    assert len(parsed["words"]) == 4

    assert cli.main(["-n", "3", "आज", "मौसम", "राम्रो", "छ।"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert lines[0] == "aaja mausam ramro chha."

    assert cli.main(["-n", "3", "--json", "आज", "मौसम", "राम्रो", "छ।"]) == 0
    items = json.loads(capsys.readouterr().out)
    assert len(items) == 3
    assert items[0]["text"] == "aaja mausam ramro chha."
    assert "score" in items[0]
