import { getClientId } from "../lib/clientId";

export function clientHeaders(): Record<string, string> {
  return { "X-FastFIB-ClientId": getClientId() };
}

export class ConflictsError<C = unknown> extends Error {
  conflicts: C[];
  constructor(conflicts: C[]) {
    super("Overwrite confirmation required.");
    this.name = "ConflictsError";
    this.conflicts = conflicts;
  }
}

export class HttpError extends Error {
  status: number;
  detail: string | null;
  constructor(message: string, status: number, detail: string | null) {
    super(message);
    this.name = "HttpError";
    this.status = status;
    this.detail = detail;
  }
}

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
  body?: unknown;
  signal?: AbortSignal;
  accept?: string;
  conflicts?: boolean;
};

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

export async function requestJson<T>(url: string, failure: string, options: RequestOptions = {}): Promise<T> {
  const resp = await request(url, failure, options);
  return (await resp.json()) as T;
}
