# SPEC-008 Results

All checks so far use **stand-in parts** (`RAMT_COMPONENTS=stub`): the Kannada shown is placeholder text, not a translation. The real parts come with plan Task 4.

| AC | State | Evidence |
|---|---|---|
| AC-1 | Met with the stub | `tests/app/test_api.py`: exact response fields |
| AC-2 | Met with the stub | `tests/app`: 30 tests pass (422, 503, retrieval failure, overlapping requests, log failure) |
| AC-3 | Met with the stub | Browser check: translation, examples, scores, accepted or not, "Examples used" or "Examples skipped" with the reason |
| AC-4 | Met with the stub | Browser check: Kannada glyphs drawn by the local Noto Sans Kannada font |
| AC-5 | Review 2 | |

## Start

```
.venv\Scripts\python.exe -m uvicorn src.app.main:app --port 8000
cd frontend; $env:NEXT_TELEMETRY_DISABLED=1; npm install; npm run build; npm start
```

Then open http://localhost:3000. In the stub, a sentence containing "skip", "nomatch" or "fail" shows that state.

## Browser check (2026-12-24)

Edge, driven by a script, at 1366×768 and 390 px wide. Screenshots are in [screenshots/](screenshots/).

- Seen against the stub API: start, examples used, comparison with the baseline, skipped, no match, retrieval failure with a warning, empty input, too long, loading (one request only), API stopped.
- Seen with an answer faked in the browser (`-mocked` files): errors 422, 503 and 500, and a gate probability.
- No sideways scrolling at either width. The page contacts only localhost. The switch and the button work from the keyboard.
- `npm run typecheck` and `npm run build` pass; `npm audit --omit=dev` finds no known vulnerabilities.
- Not checked: a projector, other browsers, the 120 s timeout.
