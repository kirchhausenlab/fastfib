import { requestJson } from "./http";

type FsListItem = {
  name: string;
  path: string;
  isDir: boolean;
  isSymlink: boolean;
  mtimeMs: number | null;
};

export type FsListResponse = {
  path: string;
  rootPath: string;
  parentPath: string | null;
  page: number;
  pageSize: number;
  total: number;
  sort: "name" | "mtime";
  order: "asc" | "desc";
  includeHidden: boolean;
  dirsOnly: boolean;
  items: FsListItem[];
};

export async function fetchFsList(
  params: {
    path: string;
    page: number;
    pageSize: number;
    sort: "name" | "mtime";
    order: "asc" | "desc";
    includeHidden: boolean;
    dirsOnly: boolean;
  },
  signal?: AbortSignal,
): Promise<FsListResponse> {
  const search = new URLSearchParams({
    path: params.path,
    page: String(params.page),
    pageSize: String(params.pageSize),
    sort: params.sort,
    order: params.order,
    includeHidden: params.includeHidden ? "true" : "false",
    dirsOnly: params.dirsOnly ? "true" : "false",
  });

  return requestJson<FsListResponse>(`/api/fs/list?${search.toString()}`, "FS list failed", { signal });
}
