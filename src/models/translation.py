"""English to Kannada translation with an optional retrieved example (SPEC-005).

One model with the LoRA adapter attached. The adapter is on with and without an example; it
is off, giving the untuned model, for sentences with a placeholder and when `untuned` is
asked for. The adapter is never merged. Importing this module does not load torch or a model.
"""
import os
from contextlib import nullcontext
from pathlib import Path

from src.models.context import MAX_LEN, TGT_LANG, ContextBuilder, restore_forms

MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"
NUM_BEAMS = 5
BATCH_SIZE = 8


class TranslationService:
    def __init__(self, model, tokenizer, processor, example_processor):
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.builder = ContextBuilder(tokenizer, processor, example_processor)
        self.has_adapter = hasattr(model, "disable_adapter")

    @classmethod
    def load(cls, adapter_dir: Path | None, device: str = "cuda") -> "TranslationService":
        """Load from the local cache only. `None` loads the untuned model."""
        os.environ.setdefault("HF_HOME", "D:\\hf-cache")
        import torch
        from IndicTransToolkit import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True,
                                                  local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME, trust_remote_code=True, local_files_only=True,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        ).to(device)
        if adapter_dir is not None:
            from peft import PeftModel

            # A missing folder would be taken for a Hub repository name.
            if not Path(adapter_dir).is_dir():
                raise FileNotFoundError(f"no adapter folder: {adapter_dir}")
            model = PeftModel.from_pretrained(model, Path(adapter_dir))
        return cls(model.eval(), tokenizer, IndicProcessor(inference=True),
                   IndicProcessor(inference=False))

    def translate(self, text: str, matches: list[dict] = []) -> str:
        """An empty list of matches means translation without an example."""
        return self.translate_batch([text], [matches])[0]

    def fitting(self, text: str, matches: list[dict]) -> list[dict]:
        """The matches `translate` would really use."""
        self.builder.clear()
        self._check_adapter(bool(matches))
        if not matches or not text.strip():
            return []
        try:
            return self.builder.build(text, matches)[1]
        finally:
            self.builder.clear()

    def translate_batch(self, texts: list[str], matches: list[list[dict]],
                        batch_size: int = BATCH_SIZE, untuned: bool = False) -> list[str]:
        """Translations in the order of `texts`; empty text gives "". `untuned` switches the
        adapter off for every sentence and allows no matches."""
        self.builder.clear()
        if len(texts) != len(matches):
            raise ValueError("texts and matches must have the same length")
        if untuned and any(matches):
            raise ValueError("the untuned model does not use examples")
        self._check_adapter(any(matches))
        used = [self.fitting(t, m) for t, m in zip(texts, matches)]
        adapter = [self.has_adapter and not untuned and not self.builder.has_placeholder(t)
                   for t in texts]
        results = [""] * len(texts)
        # The adapter switch covers a whole batch, so each group is batched on its own.
        for adapter_on in (False, True):
            group = [i for i, t in enumerate(texts)
                     if t.strip() and adapter[i] == adapter_on]
            for start in range(0, len(group), batch_size):
                chunk = group[start : start + batch_size]
                self.builder.clear()
                sources = [self.builder.build_queued(texts[i], used[i])[0] for i in chunk]
                for i, out in zip(chunk, self._generate(sources, adapter_on)):
                    results[i] = out
        return results

    def _check_adapter(self, needed: bool) -> None:
        if needed and not self.has_adapter:
            raise ValueError("examples need an adapter, and only the untuned model is loaded")

    def _generate(self, sources: list[str], adapter_on: bool) -> list[str]:
        import torch

        x = self.tokenizer(sources, padding=True, truncation=True, max_length=MAX_LEN,
                           return_tensors="pt").to(self.model.device)
        switch = self.model.disable_adapter() if self.has_adapter and not adapter_on else nullcontext()
        with switch, torch.no_grad():
            out = self.model.generate(**x, num_beams=NUM_BEAMS, max_length=MAX_LEN, use_cache=True)
        decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=True)
        maps = list(self.processor._placeholder_entity_maps.queue)
        decoded = [restore_forms(d, m) for d, m in zip(decoded, maps, strict=True)]
        return self.processor.postprocess_batch(decoded, lang=TGT_LANG)
