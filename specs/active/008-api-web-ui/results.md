# SPEC-008 Results

The page works with the **real model, retriever and gate** (checked 2026-12-31). The error states were checked with stand-in parts (`RAMT_COMPONENTS=stub`), which show placeholder text.

| AC | State | Evidence |
|---|---|---|
| AC-1 | Met | `tests/app/test_api.py`: exact response fields |
| AC-2 | Met with the stub | `tests/app`: all pass (422, 503, retrieval failure, overlapping requests, log failure) |
| AC-3 | Met | Browser check, stand-in and real parts: translation, examples, scores, accepted or not, "Examples used" or "Examples skipped" with the reason |
| AC-4 | Met | Browser check: Kannada glyphs drawn by the local Noto Sans Kannada font |
| AC-5 | Review 2 | |

## Start

```
$env:RAMT_COMPONENTS="real"; $env:RAMT_RUN="2026-12-24-lora-r2"
.venv\Scripts\python.exe -m uvicorn src.app.main:app --port 8000
cd frontend; $env:NEXT_TELEMETRY_DISABLED=1; npm install; npm run build; npm start    # second window
```

Then open http://localhost:3000. Without the first line the service uses the stand-in parts. There, a sentence containing "skip", "nomatch" or "fail" shows that state.

## Check with the real parts (2026-12-31)

- **Same output as the evaluation:** 61 `val` sentences (the 21 where the gate uses an example and 40 others) give the same translation, the same decision and the same text without an example as the saved files.
- **Browser:** Edge at 1366×768 and 390 px wide, three sentences: example used, example skipped, and a phone number with a date (both kept correctly). No page errors, no sideways scrolling, only localhost contacted. Screenshots: `real-*.png`.
- **Time:** about 0.3 to 0.7 s for a short sentence. With the comparison switched on, the median over the 61 sentences is 0.8 s and the longest 3.5 s. This is not the AC-5 benchmark.
- **GPU memory:** about 0.7 GB.

Sentences for a demo:

| Sentence | Gate | What it shows |
|---|---|---|
| lower the volume please | Uses the example (0.36) | The example changes the word for "volume" to the one in the reference |
| clear my calendar of all events | Uses the example (0.30) | Same translation with and without it |
| Drinking warm water every morning is good for health. | Skips (0.10) | A similar sentence about bathing (0.87) is rejected |
| Please call 9845012345 before 12/01/2027. | Skips (0.17) | Number and date are kept |

The gate uses an example in about 1% of sentences, so most typed sentences show "Examples skipped". Its threshold is 0.25, so a probability of 0.36 counts as yes. The examples are ordered by six signals together, so the accepted one need not have the highest score.

## Fix: page address (2026-12-31)

The service refused the page when it was opened as `http://127.0.0.1:3000`, and the page reported "No answer". It now accepts `localhost` and `127.0.0.1` on port 3000 and still refuses every other address (`tests/app/test_api.py`). This widens the rule in plan Task 2, which named `localhost` only.

## Browser check with stand-in parts (2026-12-24)

Edge, driven by a script, at 1366×768 and 390 px wide. Screenshots are in [screenshots/](screenshots/).

- Seen against the stub API: start, examples used, comparison with the baseline, skipped, no match, retrieval failure with a warning, empty input, too long, loading (one request only), API stopped.
- Seen with an answer faked in the browser (`-mocked` files): errors 422, 503 and 500, and a gate probability.
- No sideways scrolling at either width. The page contacts only localhost. The switch and the button work from the keyboard.
- `npm run typecheck` and `npm run build` pass; `npm audit --omit=dev` finds no known vulnerabilities.
- Not checked: a projector, other browsers, the 120 s timeout.
