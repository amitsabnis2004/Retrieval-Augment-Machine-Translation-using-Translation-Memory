"use client";

import { FormEvent, KeyboardEvent, useRef, useState } from "react";

import { length, MAX_CHARS, strip, translate, Translation } from "./api";

type State =
  | { status: "empty" }
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "done"; source: string; compared: boolean; result: Translation };

export default function Page() {
  const [text, setText] = useState("");
  const [compare, setCompare] = useState(false);
  const [state, setState] = useState<State>({ status: "empty" });
  const busy = useRef(false);

  const source = strip(text);
  const count = length(source);
  const tooLong = count > MAX_CHARS;
  const loading = state.status === "loading";

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    if (busy.current) return;
    if (count === 0) {
      setState({ status: "error", message: "There is nothing to translate. Type an English sentence, then translate." });
      return;
    }
    if (tooLong) {
      setState({ status: "error", message: `The text is too long. Remove at least ${count - MAX_CHARS} characters, then translate.` });
      return;
    }
    busy.current = true;
    setState({ status: "loading" }); // drops the previous result before the request starts
    try {
      const result = await translate(source, compare);
      setState({ status: "done", source, compared: compare, result });
    } catch (error) {
      setState({ status: "error", message: (error as Error).message });
    } finally {
      busy.current = false;
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) submit(event);
  }

  return (
    <main>
      <header>
        <h1>English to Kannada translation</h1>
        <p>Similar past translations are retrieved, and a gate decides for each sentence whether to use them.</p>
      </header>

      <div className="columns">
        <form onSubmit={submit}>
          <label htmlFor="source" className="heading">English sentence</label>
          <textarea
            id="source"
            rows={5}
            value={text}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={onKeyDown}
            aria-invalid={tooLong}
            aria-describedby="count"
          />
          <p id="count" className={tooLong ? "count over" : "count"}>
            {count.toLocaleString("en-US")} / {MAX_CHARS.toLocaleString("en-US")} characters
            {tooLong && ` (${count - MAX_CHARS} too many)`}
          </p>
          <div className="controls">
            <button type="submit" disabled={loading}>{loading ? "Translating..." : "Translate"}</button>
            <label className="switch">
              <input
                type="checkbox"
                role="switch"
                checked={compare}
                onChange={(event) => setCompare(event.target.checked)}
              />
              Also translate without examples
            </label>
          </div>
          <p className="hint">Ctrl + Enter also translates.</p>
        </form>

        <section className="output" aria-label="Result" aria-busy={loading}>
          <div role="status">
            {state.status === "empty" && <p className="muted">The Kannada translation will appear here.</p>}
            {loading && <p className="muted">Translating. Please wait.</p>}
            {state.status === "done" && <Decision result={state.result} />}
          </div>
          {state.status === "error" && (
            <p role="alert" className="notice error"><strong>Not translated.</strong> {state.message}</p>
          )}
          {state.status === "done" && <Result {...state} />}
        </section>
      </div>

      {state.status === "done" && <Examples result={state.result} />}
    </main>
  );
}

function Decision({ result }: { result: Translation }) {
  const used = result.used_retrieval;
  const found = result.matches.length;
  const accepted = result.matches.filter((match) => match.accepted).length;
  // The response does not say whether the gate or the translator left the examples out.
  const reason = used
    ? `${accepted} of ${found} retrieved examples were given to the translator.`
    : found > 0
      ? `None of the ${found} retrieved examples was given to the translator. Either the gate did not accept one, or the model could not take it with this sentence (for example, it is too long, or the sentence contains a long number, date, email or link).`
      : result.warning
        ? "No examples were available."
        : "No similar examples were found.";
  return (
    <div className={used ? "decision used" : "decision skipped"}>
      <span className="mark" aria-hidden="true">{used ? "✓" : "✕"}</span>
      <div>
        <h2>{used ? "Examples used" : "Examples skipped"}</h2>
        <p>
          {reason}
          {result.gate_probability !== null && ` Gate probability: ${result.gate_probability.toFixed(2)}.`}
        </p>
      </div>
    </div>
  );
}

function Result({ source, compared, result }: { source: string; compared: boolean; result: Translation }) {
  return (
    <>
      {result.warning && <p className="notice warning"><strong>Warning.</strong> {result.warning}</p>}
      <p className="of">Translation of: <q>{source}</q></p>
      <div className={compared ? "texts two" : "texts"}>
        <div>
          <h3>{result.used_retrieval ? "With examples" : "Result"}</h3>
          <p lang="kn" className="kannada">{result.translated_text}</p>
        </div>
        {compared && result.baseline_text !== null && (
          <div className="baseline">
            <h3>Without examples (same model, no example)</h3>
            <p lang="kn" className="kannada">{result.baseline_text}</p>
            {!result.used_retrieval && <p className="muted">Same as the result, because no examples were used.</p>}
          </div>
        )}
      </div>
    </>
  );
}

function Examples({ result }: { result: Translation }) {
  return (
    <section className="examples">
      <h2>Retrieved examples</h2>
      {result.matches.length === 0 ? (
        <p>{result.warning ? "There are no examples to show." : "No matches were found for this sentence."}</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th scope="col">English</th>
              <th scope="col">Kannada</th>
              <th scope="col" className="score">Score</th>
              <th scope="col">Decision</th>
            </tr>
          </thead>
          <tbody>
            {result.matches.map((match) => (
              <tr key={match.rank} className={match.accepted ? "accepted" : "rejected"}>
                <td data-label="English">{match.source_text}</td>
                <td data-label="Kannada" lang="kn">{match.target_text}</td>
                <td data-label="Score" className="score">{match.dense_score.toFixed(3)}</td>
                <td data-label="Decision" className="verdict">{match.accepted ? "✓ Accepted" : "✕ Not accepted"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
