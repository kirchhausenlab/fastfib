import { getClientId } from "../lib/clientId";

/** The header that ties jobs, validation tokens and analyses to this browser. */
export function clientHeaders(): Record<string, string> {
  return { "X-FastFIB-ClientId": getClientId() };
}

/** The server refused to replace existing outputs; ``conflicts`` lists them. */
export class ConflictsError<C = unknown> extends Error {
  conflicts: C[];
  constructor(conflicts: C[]) {
    super("Overwrite confirmation required.");
    this.name = "ConflictsError";
    this.conflicts = conflicts;
  }
}

/** A request the server answered with an error status. */
export class HttpError extends Error {
  status: number;
  /** The server's explanation (its ``detail``, or the response body), when it gave one. */
  detail: string | null;
  constructor(message: string, status: number, detail: string | null) {
    super(message);
    this.name = "HttpError";
    this.status = status;
    this.detail = detail;
  }
}

/** The body of an error response: its parsed JSON, the plain text, or null when empty or unreadable. */
async function readErrorBody(resp: Response): Promise<{ json: unknown; text: string | null }> {
  let text: string;
  try {
    text = (await resp.text()).trim();
  } catch {
    return { json: undefined, text: null };
  }
  if (!text) return { json: undefined, text: null };
  try {
    return { json: JSON.parse(text) as unknown, text };
  } catch {
    return { json: undefined, text };
  }
}

/** The server's explanation in an error body: a string ``detail``, else the JSON or plain text itself. */
function errorDetail(body: { json: unknown; text: string | null }): string | null {
  const { json, text } = body;
  if (json && typeof json === "object" && "detail" in json) {
    const detail = (json as { detail?: unknown }).detail;
    if (typeof detail === "string") return detail;
    return JSON.stringify(detail);
  }
  if (json !== undefined) return JSON.stringify(json);
  return text;
}

type RequestOptions = {
  method?: "GET" | "POST" | "PATCH";
  /** Sent as JSON. */
  body?: unknown;
  signal?: AbortSignal;
  accept?: string;
  /** A 409 answer lists outputs to replace: throw a ConflictsError carrying them. */
  conflicts?: boolean;
};

/**
 * Send a request with the client header and return the response when it succeeded. Otherwise throw:
 * a ConflictsError for a 409 that lists conflicts (when ``conflicts`` is set), else an HttpError whose
 * message starts with ``failure`` and carries the status and the server's explanation.
 */
export async function request(url: string, failure: string, options: RequestOptions = {}): Promise<Response> {
  const headers: Record<string, string> = { Accept: options.accept ?? "application/json", ...clientHeaders() };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const resp = await fetch(url, {
    method: options.method ?? (options.body !== undefined ? "POST" : "GET"),
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    signal: options.signal,
  });
  if (resp.ok) return resp;
  const body = await readErrorBody(resp);
  if (resp.status === 409 && options.conflicts) {
    const conflicts =
      body.json && typeof body.json === "object" ? (body.json as { conflicts?: unknown }).conflicts : undefined;
    if (Array.isArray(conflicts) && conflicts.length > 0) throw new ConflictsError(conflicts);
  }
  const detail = errorDetail(body);
  throw new HttpError(
    `${failure}: ${resp.status} ${resp.statusText}${detail ? `: ${detail}` : ""}`,
    resp.status,
    detail,
  );
}

/** ``request``, returning the response's JSON. */
export async function requestJson<T>(url: string, failure: string, options: RequestOptions = {}): Promise<T> {
  const resp = await request(url, failure, options);
  return (await resp.json()) as T;
}
