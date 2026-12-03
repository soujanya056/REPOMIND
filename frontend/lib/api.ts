export const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const BACKEND_START_COMMAND =
  "cd backend; .\\venv\\Scripts\\Activate.ps1; uvicorn app.main:app --reload --port 8000";

/** Turn FastAPI's `detail` (a string, or a list of validation errors) into one message. */
function readDetail(body: unknown): string | null {
  if (!body || typeof body !== "object" || !("detail" in body)) return null;
  const { detail } = body as { detail: unknown };
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) =>
        item && typeof item === "object" && "msg" in item ? String((item as { msg: unknown }).msg) : "",
      )
      .filter(Boolean);
    return messages.length ? messages.join(" ") : null;
  }
  return null;
}

/** fetch() against the backend. Resolves with the response only when it is 2xx. */
export async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new Error(`Could not reach the backend at ${API_URL}. Check that it is running.`);
  }
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    throw new Error(readDetail(body) ?? `Request failed with HTTP ${response.status}.`);
  }
  return response;
}

export async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await apiFetch(path, init);
  return (await response.json()) as T;
}

export function postJson(body: unknown, signal?: AbortSignal): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  };
}

export function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}
