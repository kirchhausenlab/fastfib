const STORAGE_KEY = "fastfib.clientId";
let cachedClientId: string | null = null;

function generateId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `cid_${Math.random().toString(16).slice(2)}_${Date.now().toString(16)}`;
}

export function getClientId(): string {
  if (cachedClientId) return cachedClientId;

  try {
    const existing = window.localStorage.getItem(STORAGE_KEY);
    if (existing && existing.trim().length > 0) {
      cachedClientId = existing.trim();
      return cachedClientId;
    }
    const next = generateId();
    window.localStorage.setItem(STORAGE_KEY, next);
    cachedClientId = next;
  } catch {
    cachedClientId = generateId();
  }
  return cachedClientId;
}
