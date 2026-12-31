import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from IndicTransToolkit import IndicProcessor

from src.models.translation import TranslationService

ROOT = Path(__file__).resolve().parents[2]
# The Review 1 model, and the SPEC-001 one this check was written with.
ADAPTERS = {"lora-r2": ROOT / "runs" / "2026-12-24-lora-r2" / "adapter",
            "spec-001": ROOT / "spikes" / "001" / "out" / "rerun" / "A"}


class Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """One token per word; the "ids" are the strings themselves."""

    def __call__(self, text, truncation=False, **kwargs):
        if isinstance(text, str):
            return {"input_ids": text.split()}
        return Batch(input_ids=list(text))

    def batch_decode(self, out, **kwargs):
        # Echo the query, so its placeholders reach postprocessing.
        return [s.split("### ")[-1].removeprefix("eng_Latn kan_Knda ") for s in out]


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.on = True
        self.calls = []  # (adapter on, input strings)
        self.fail = False

    @contextmanager
    def disable_adapter(self):
        self.on = False
        try:
            yield
        finally:
            self.on = True

    def generate(self, input_ids, **kwargs):
        if self.fail:
            raise RuntimeError("out of memory")
        self.calls.append((self.on, input_ids))
        return input_ids


class UntunedModel:
    device = "cpu"

    def generate(self, input_ids, **kwargs):
        return input_ids


def make_service(model=None):
    return TranslationService(model or FakeModel(), FakeTokenizer(),
                              IndicProcessor(inference=True), IndicProcessor(inference=False))


def match(en="It is late.", kn="ತಡವಾಗಿದೆ."):
    return {"source_text": en, "target_text": kn}


TOO_LONG = match("word " * 300, "ಪದ " * 300)


def queued(service):
    return service.processor._placeholder_entity_maps.qsize()


def test_no_matches_keeps_the_adapter_on():
    service = make_service()
    service.translate("The gate is open.")
    [(on, sources)] = service.model.calls
    assert on and "###" not in sources[0]


def test_untuned_turns_the_adapter_off_with_and_without_a_match():
    service = make_service()
    service.translate_batch(["One.", "Two."], [[], []], untuned=True)
    assert [on for on, _ in service.model.calls] == [False]
    assert service.model.on
    service.translate_batch(["One."], [[match()]], untuned=True)
    on, [source] = service.model.calls[-1]
    assert not on and "### " in source


def test_a_used_example_turns_the_adapter_on():
    service = make_service()
    service.translate("The gate is open.", [match()])
    [(on, sources)] = service.model.calls
    assert on and "###" in sources[0]


def test_an_example_that_does_not_fit_is_left_out():
    service = make_service()
    assert service.fitting("Hello there.", [TOO_LONG]) == []
    service.translate("Hello there.", [TOO_LONG])
    [(on, sources)] = service.model.calls
    assert on and "###" not in sources[0]


def test_fitting_returns_what_translate_uses_and_leaves_no_map():
    service = make_service()
    assert service.fitting("The gate is open.", [TOO_LONG, match()]) == [match()]
    assert queued(service) == 0
    assert "12:34" in service.translate("Gate 12:34 is open.")
    assert "56:78" in service.translate("Gate 56:78 is open.")


def test_a_mixed_batch_keeps_its_order():
    service = make_service()
    # Placeholder sentences get no example, so the ones with an example carry a short number.
    texts = [f"Gate {10 + i} is open." if i % 2 else f"Gate {10 + i}:45 is open."
             for i in range(7)] + ["  "]
    matches = [[match()] if i % 2 else [] for i in range(8)]
    matches[3] = [TOO_LONG]
    out = service.translate_batch(texts, matches, batch_size=2)
    for i in range(7):
        assert (f"{10 + i}" if i % 2 else f"{10 + i}:45") in out[i]
    assert out[7] == ""
    on = [s for flag, batch in service.model.calls if flag for s in batch]
    off = [s for flag, batch in service.model.calls if not flag for s in batch]
    # Odd rows go to the adapter, two of them with an example; the placeholder rows do not.
    assert len(on) == 3 and sum("###" in s for s in on) == 2
    assert len(off) == 4 and not any("###" in s for s in off)
    assert all(len(batch) <= 2 for _, batch in service.model.calls)


def test_a_placeholder_sentence_never_reaches_the_adapter():
    service = make_service()
    assert service.fitting("Gate 12:34 is open.", [match()]) == []
    assert "12:34" in service.translate("Gate 12:34 is open.", [match()])
    assert "12:34" in service.translate("Gate 12:34 is open.")
    assert [on for on, _ in service.model.calls] == [False, False]


def test_the_models_own_placeholder_spelling_is_restored():
    class Misspelling(FakeTokenizer):
        def batch_decode(self, out, **kwargs):
            return [s.replace("< ID1 >", "< ऐ. डि. 1 >") for s in super().batch_decode(out)]

    service = make_service()
    service.tokenizer = Misspelling()
    out = service.translate_batch(["Gate 12:34 is open.", "Gate 56:78 is open."], [[], []])
    assert "12:34" in out[0] and "56:78" in out[1]
    assert not any("ಐ" in o for o in out)


def test_after_a_failed_call_the_next_restores_its_own_numbers():
    service = make_service()
    service.model.fail = True
    with pytest.raises(RuntimeError):
        service.translate("Gate 12:34 is open.")
    service.model.fail = False
    out = service.translate("Gate 56:78 is open.")
    assert "56:78" in out and "12:34" not in out


def test_empty_text_does_not_call_the_model():
    service = make_service()
    assert service.translate("   ", [match()]) == ""
    assert service.translate("") == ""
    assert service.model.calls == []


def test_batch_lengths_must_agree():
    with pytest.raises(ValueError):
        make_service().translate_batch(["One."], [])


def test_without_an_adapter_matches_are_refused():
    service = make_service(UntunedModel())
    assert "12:34" in service.translate("Gate 12:34 is open.")
    for call in (lambda: service.translate("Hi.", [match()]),
                 lambda: service.fitting("Hi.", [match()]),
                 lambda: service.translate_batch(["Hi."], [[match()]])):
        with pytest.raises(ValueError):
            call()


def test_importing_the_modules_does_not_load_torch():
    code = "import sys, src.models.context, src.models.translation; print('torch' in sys.modules)"
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    assert run.stdout.strip() == "False"


SENTENCES = [
    "Yes.",
    "Hello.",
    "Where is the railway station?",
    "My name is Priya Sharma and I live in Mysuru.",
    "Ramesh Kumar will visit Bengaluru on 15 August 2025.",
    "The train leaves at 10:30 in the morning.",
    "The total bill is 4,56,789 rupees.",
    "Please call 98765-43210 for more information.",
    "Send your application to admissions@example.org before Friday.",
    "Visit https://www.example.com/help for the full list.",
    "The temperature rose to 41.5 degrees yesterday.",
    "About 75% of the students passed the examination.",
    "She bought three kilograms of rice and two litres of oil.",
    "The doctor advised him to take the tablet twice a day after meals.",
    "Heavy rain is expected in the coastal districts over the next two days.",
    "The government has announced a new scholarship for rural students.",
    "Can you tell me how to reach the city bus stand from here?",
    "I have been waiting for more than an hour.",
    "The library is closed on Sundays and public holidays.",
    "Farmers are worried about the falling price of onions.",
    "Dr. Anitha Rao teaches computer science at the university.",
    "The match between India and Australia starts at 2 pm.",
    "Do not use your mobile phone while driving.",
    "Our school was established in 1962.",
    "He said, \"I will come back tomorrow.\"",
    "Wash your hands before eating.",
    "The new bridge across the Kaveri river was opened last month.",
    "Applications must reach the office by 5.00 pm on 31/03/2026.",
    "What is your mother's name?",
    "The hospital has 250 beds and 40 doctors.",
    "Electricity supply will be interrupted from 9 am to 1 pm.",
    "Thank you very much for your help.",
    "This medicine should be kept out of the reach of children.",
    "The committee will meet again next week to discuss the budget.",
    "Arjun scored 98 marks in mathematics.",
    "Mount Everest is the highest mountain in the world.",
    "Our flight to New Delhi has been delayed by 45 minutes.",
    "Please keep your surroundings clean.",
    "The museum ticket costs 20 rupees for adults and 10 rupees for children.",
    "I don't know what you are talking about.",
    "Voting will be held in two phases, on 18 and 25 April.",
    "The company reported a profit of $3.2 million this year.",
    "Turn left at the second signal and walk for 200 metres.",
    "Children under five years of age must be vaccinated.",
    "Kannada is spoken by millions of people in Karnataka.",
    "The police have registered a case and begun an investigation.",
    "If it does not rain this week, the crops will be damaged.",
    "Sit down.",
    "#CleanIndia is trending again, @citizens are sharing photos.",
    "Although the committee had reviewed the proposal several times during the previous year, "
    "its members could not agree on whether the money should be spent on repairing the old "
    "school buildings, on buying computers and laboratory equipment for the students, or on "
    "hiring additional teachers for the villages where classes of more than sixty children are "
    "still taught by a single person, and so the decision was postponed once again until the "
    "new members take charge after the elections in June 2026.",
]


@pytest.mark.slow
@pytest.mark.parametrize("name", list(ADAPTERS))
def test_ac4_untuned_with_the_adapter_attached_equals_the_untuned_model(name):
    if not (ADAPTERS[name] / "adapter_model.safetensors").exists():
        pytest.skip(f"the {name} adapter is not on this machine")
    import gc

    import torch

    assert len(SENTENCES) == 50 and len(set(SENTENCES)) == 50
    empty = [[] for _ in SENTENCES]
    service = TranslationService.load(ADAPTERS[name])
    ours = service.translate_batch(SENTENCES, empty, untuned=True)
    # Guard against a vacuous pass: the adapter is attached and changes something.
    adapted = service.translate_batch(SENTENCES, empty)
    del service
    gc.collect()
    torch.cuda.empty_cache()

    untuned = TranslationService.load(None).translate_batch(SENTENCES, empty)
    assert ours == untuned
    assert adapted != untuned
