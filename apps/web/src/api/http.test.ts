import { afterEach, describe, expect, it, vi } from "vitest";

import { getClientId } from "../lib/clientId";
import { ConflictsError, HttpError, request, requestJson } from "./http";

function respond(status: number, body: string, statusText = "") {
  const fetchMock = vi.fn(async () => new Response(body, { status, statusText }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("request", () => {
  it("sends the client header, and a JSON body when there is one", async () => {
    const fetchMock = respond(200, '{"ok":true}');
    await expect(requestJson("/api/x", "X failed", { body: { a: 1 } })).resolves.toEqual({ ok: true });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/x");
    expect(init.method).toBe("POST");
    expect(init.body).toBe('{"a":1}');
    expect(init.headers).toMatchObject({
      "X-FastFIB-ClientId": getClientId(),
      "Content-Type": "application/json",
      Accept: "application/json",
    });
  });

  it("uses GET without a body", async () => {
    const fetchMock = respond(200, "{}");
    await request("/api/x", "X failed");
    const init = fetchMock.mock.calls[0][1 as never] as RequestInit;
    expect(init.method).toBe("GET");
    expect(init.body).toBeUndefined();
    expect(init.headers).not.toHaveProperty("Content-Type");
  });

  it("reports the server's detail string", async () => {
    respond(400, '{"detail":"Save directory does not exist."}', "Bad Request");
    const error = await request("/api/x", "Start failed").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(HttpError);
    expect((error as HttpError).message).toBe("Start failed: 400 Bad Request: Save directory does not exist.");
    expect((error as HttpError).detail).toBe("Save directory does not exist.");
    expect((error as HttpError).status).toBe(400);
  });

  it("reports structured details and other JSON as JSON", async () => {
    respond(422, '{"detail":[{"loc":["body","x"],"msg":"field required"}]}', "Unprocessable Entity");
    await expect(request("/api/x", "X failed")).rejects.toThrow(
      'X failed: 422 Unprocessable Entity: [{"loc":["body","x"],"msg":"field required"}]',
    );
    respond(500, '{"error":"boom"}', "Internal Server Error");
    await expect(request("/api/x", "X failed")).rejects.toThrow(
      'X failed: 500 Internal Server Error: {"error":"boom"}',
    );
  });

  it("reports a plain-text body, read once", async () => {
    respond(502, "upstream timed out\n", "Bad Gateway");
    await expect(request("/api/x", "X failed")).rejects.toThrow("X failed: 502 Bad Gateway: upstream timed out");
  });

  it("reports the status alone for an empty body", async () => {
    respond(503, "", "Service Unavailable");
    await expect(request("/api/x", "X failed")).rejects.toThrow(/^X failed: 503 Service Unavailable$/);
  });
});

describe("overwrite conflicts", () => {
  it("throws a ConflictsError with the listed outputs", async () => {
    const conflicts = [{ outputDir: "/data/out", outputName: "out" }];
    respond(409, JSON.stringify({ detail: "Outputs exist.", conflicts }), "Conflict");
    const error = await request("/api/x", "Start failed", { body: {}, conflicts: true }).catch(
      (caught: unknown) => caught,
    );
    expect(error).toBeInstanceOf(ConflictsError);
    expect((error as ConflictsError).conflicts).toEqual(conflicts);
  });

  it("throws a plain error for a 409 without conflicts", async () => {
    respond(409, '{"detail":"A job is already writing there."}', "Conflict");
    const error = await request("/api/x", "Start failed", { body: {}, conflicts: true }).catch(
      (caught: unknown) => caught,
    );
    expect(error).not.toBeInstanceOf(ConflictsError);
    expect((error as Error).message).toBe("Start failed: 409 Conflict: A job is already writing there.");

    respond(409, '{"conflicts":[]}', "Conflict");
    await expect(request("/api/x", "Start failed", { body: {}, conflicts: true })).rejects.not.toBeInstanceOf(
      ConflictsError,
    );
  });

  it("treats a 409 as a plain error where no conflicts are expected", async () => {
    respond(409, JSON.stringify({ conflicts: [{ outputDir: "/x" }] }), "Conflict");
    await expect(request("/api/x", "X failed")).rejects.toBeInstanceOf(HttpError);
  });
});
