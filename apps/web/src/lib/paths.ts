/** Parent folder of an absolute server path, or null for a relative or empty path. */
export function parentPath(path: string | null | undefined): string | null {
  const trimmed = path?.trim();
  if (!trimmed || !trimmed.startsWith("/")) return null;
  const normalized = trimmed.replace(/\/+$/, "");
  const slash = normalized.lastIndexOf("/");
  return slash <= 0 ? "/" : normalized.slice(0, slash);
}

/**
 * Deepest folder holding every input folder: their shared parent, or the closest common
 * ancestor of their parents when they sit in different folders. The default save directory.
 */
export function commonParentPath(paths: ReadonlyArray<string | null | undefined>): string | null {
  const parents = paths.map(parentPath);
  if (parents.length === 0 || parents.some((parent) => parent === null)) return null;
  const split = (parents as string[]).map((parent) => parent.split("/").filter(Boolean));
  const common: string[] = [];
  for (let idx = 0; idx < split[0].length; idx += 1) {
    const part = split[0][idx];
    if (!split.every((parts) => parts[idx] === part)) break;
    common.push(part);
  }
  return `/${common.join("/")}`;
}

/** The folder a validated input resolved to, or its path as given. */
export function resolvedPath(item: { path: string; resolvedPath: string | null } | null | undefined): string {
  return item?.resolvedPath ?? item?.path ?? "";
}

/** Last component of a path, ignoring trailing separators. */
export function pathBasename(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, "");
  const parts = trimmed.split(/[\\/]/);
  const last = parts.at(-1);
  return last && last.length > 0 ? last : trimmed;
}

/** The folder in a save directory that holds the record of each output (``fastfib/<output name>/``). */
export const RECORDS_DIR = "fastfib";

/** A single folder name inside the save directory (the server's rule for output folders); the records'
 * folder name is taken. */
export function isSafeSaveToName(name: string): boolean {
  const text = name.trim();
  if (text.length === 0) return false;
  if (text === "." || text === ".." || text === RECORDS_DIR) return false;
  if (text.includes("/") || text.includes("\\") || text.includes("\u0000")) return false;
  return true;
}

/** A refused folder name as messages quote it, saying why when it is the records' folder. */
export function quotedName(name: string): string {
  const text = name.trim();
  if (text === RECORDS_DIR) return `"${RECORDS_DIR}" (the folder of FastFIB's records of the outputs)`;
  return text ? JSON.stringify(text) : "empty";
}

/** ``baseName``, or ``baseName_2``, ``_3``... when taken; the result is added to ``seen``. */
export function uniqueName(baseName: string, seen: Set<string>): string {
  const base = baseName.trim();
  let candidate = base;
  let suffix = 2;
  while (seen.has(candidate)) {
    candidate = `${base}_${suffix}`;
    suffix += 1;
  }
  seen.add(candidate);
  return candidate;
}

/** A route path without trailing slashes ("/" stays "/"). */
export function normalizePathname(pathname: string): string {
  if (pathname === "/") return pathname;
  const normalized = pathname.replace(/\/+$/, "");
  return normalized.length > 0 ? normalized : "/";
}
