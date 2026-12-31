// The request and response of SPEC-008 section 5.
export const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export const MAX_CHARS = 1000;

export type Match = {
  source_text: string;
  target_text: string;
  dense_score: number;
  rank: number;
  accepted: boolean;
};

export type Translation = {
  request_id: string;
  translated_text: string;
  baseline_text: string | null;
  used_retrieval: boolean;
  gate_probability: number | null;
  matches: Match[];
  latency_ms: number;
  warning: string | null;
};

// The API's own rule: strip Unicode whitespace, then count code points.
export const strip = (text: string) => text.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, "");
export const length = (text: string) => [...text].length;

export async function translate(sourceText: string, compareBaseline: boolean): Promise<Translation> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_text: sourceText, compare_baseline: compareBaseline }),
      signal: AbortSignal.timeout(120_000),
    });
  } catch {
    throw new Error(
      `No answer from the translation API at ${API_URL}. Check that it is running, then translate again.`,
    );
  }
  if (response.status === 422) {
    throw new Error(`The API did not accept this text. Enter 1 to ${MAX_CHARS.toLocaleString("en-US")} characters, then translate again.`);
  }
  if (response.status === 503) {
    throw new Error("The translation models are not loaded. Check the API window, restart the API, then translate again.");
  }
  if (!response.ok) {
    throw new Error(`The API failed (error ${response.status}). Check the API window, then translate again.`);
  }
  return response.json();
}
