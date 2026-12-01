import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";

const fs = vi.hoisted(() => ({ fetchFsList: vi.fn() }));
vi.mock("../api/fs", () => fs);

import ServerDirectoryPicker from "./ServerDirectoryPicker";

const listing = (path: string, items: Array<{ name: string; isDir: boolean }>) => ({
  path,
  rootPath: "/",
  parentPath: path === "/" ? null : "/",
  page: 1,
  pageSize: 200,
  total: items.length,
  sort: "name",
  order: "asc",
  includeHidden: false,
  dirsOnly: false,
  items: items.map((item) => ({
    ...item,
    path: `${path === "/" ? "" : path}/${item.name}`,
    isSymlink: false,
    mtimeMs: null,
  })),
});

beforeEach(() => {
  fs.fetchFsList.mockReset();
  fs.fetchFsList.mockImplementation(async (params: { path: string }) =>
    params.path === "/data"
      ? listing("/data", [{ name: "model.pt", isDir: false }])
      : listing("/", [{ name: "data", isDir: true }]),
  );
});

it("opens a folder with Enter and selects it with Space", async () => {
  const user = userEvent.setup();
  const onSelect = vi.fn();
  render(<ServerDirectoryPicker open initialPath="/" selectionMode="file" onClose={vi.fn()} onSelect={onSelect} />);

  const folder = await screen.findByRole("button", { name: "data/" });
  folder.focus();
  await user.keyboard(" ");
  expect(fs.fetchFsList.mock.calls.every(([params]) => params.path === "/")).toBe(true);

  await user.keyboard("{Enter}");
  await waitFor(() => expect(fs.fetchFsList.mock.calls.some(([params]) => params.path === "/data")).toBe(true));

  const file = await screen.findByRole("button", { name: "model.pt" });
  file.focus();
  await user.keyboard("{Enter}");
  expect(onSelect).toHaveBeenCalledWith("/data/model.pt");
});

it("reverts pathInput on Escape without closing the dialog", async () => {
  const user = userEvent.setup();
  const onClose = vi.fn();
  render(<ServerDirectoryPicker open initialPath="/data" onClose={onClose} onSelect={vi.fn()} />);

  const input = await screen.findByRole("textbox", { name: "Current directory" });
  expect(input).toHaveValue("/data");

  await user.clear(input);
  await user.type(input, "/somewhere/else");
  expect(input).toHaveValue("/somewhere/else");

  await user.keyboard("{Escape}");
  expect(input).toHaveValue("/data");
  expect(onClose).not.toHaveBeenCalled();
});

it("ignores aborted effect fetches and stale navigateTo / loadNextPage responses", async () => {
  const user = userEvent.setup();
  const pending: Array<{
    path: string;
    page: number;
    signal?: AbortSignal;
    resolve: (v: unknown) => void;
    reject: (e: unknown) => void;
  }> = [];

  fs.fetchFsList.mockImplementation(
    (params: { path: string; page?: number }, signal?: AbortSignal) =>
      new Promise((resolve, reject) => {
        pending.push({ path: params.path, page: params.page ?? 1, signal, resolve, reject });
      }),
  );

  const { rerender } = render(<ServerDirectoryPicker open initialPath="/slow" onClose={vi.fn()} onSelect={vi.fn()} />);
  await waitFor(() => expect(pending).toHaveLength(1));
  const slowReq = pending[0];

  rerender(<ServerDirectoryPicker open initialPath="/fast" onClose={vi.fn()} onSelect={vi.fn()} />);
  await waitFor(() => expect(pending).toHaveLength(2));
  expect(slowReq.signal?.aborted).toBe(true);
  await act(async () => {
    slowReq.reject(new DOMException("Aborted", "AbortError"));
    pending[1].resolve({
      ...listing(
        "/fast",
        Array.from({ length: 200 }, (_, i) => ({ name: i === 0 ? "fast-dir" : `dir-${i}`, isDir: true })),
      ),
      total: 400,
    });
  });

  expect(await screen.findByRole("button", { name: "fast-dir/" })).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();

  const table = screen.getByRole("table", { name: "Directories" });
  Object.defineProperty(table, "scrollHeight", { value: 1000, configurable: true });
  Object.defineProperty(table, "clientHeight", { value: 500, configurable: true });
  Object.defineProperty(table, "scrollTop", { value: 490, configurable: true });
  fireEvent.scroll(table);
  await waitFor(() => expect(pending).toHaveLength(3));
  const page2Req = pending[2];
  expect(page2Req.page).toBe(2);

  const input = screen.getByRole("textbox", { name: "Current directory" });
  await user.clear(input);
  await user.type(input, "/other{Enter}");
  await waitFor(() => expect(pending).toHaveLength(4));
  expect(page2Req.signal?.aborted).toBe(true);

  await act(async () => {
    pending[3].resolve(listing("/other", [{ name: "other-dir", isDir: true }]));
  });
  expect(await screen.findByRole("button", { name: "other-dir/" })).toBeInTheDocument();

  await act(async () => {
    page2Req.resolve({
      ...listing("/fast", [{ name: "stale-page2", isDir: true }]),
      page: 2,
      total: 400,
    });
  });
  expect(screen.queryByRole("button", { name: "stale-page2/" })).not.toBeInTheDocument();
});

it("clears failedBookmark on subsequent non-bookmark navigation", async () => {
  const user = userEvent.setup();
  window.localStorage.setItem("fastfib.picker.bookmarks.v1", JSON.stringify(["/missing"]));
  fs.fetchFsList.mockImplementation(async (params: { path: string }) => {
    if (params.path === "/missing") throw new Error("Directory not found");
    return listing(params.path, [{ name: "data", isDir: true }]);
  });

  render(<ServerDirectoryPicker open initialPath="/" onClose={vi.fn()} onSelect={vi.fn()} />);
  await screen.findByRole("button", { name: "data/" });

  await user.click(screen.getByRole("button", { name: "Bookmarked directories" }));
  await user.click(screen.getByRole("menuitem", { name: "/missing" }));
  expect(await screen.findByRole("button", { name: "Remove bookmark" })).toBeInTheDocument();

  const input = screen.getByRole("textbox", { name: "Current directory" });
  await user.clear(input);
  await user.type(input, "relative/path{Enter}");
  expect(await screen.findByText("Path must be absolute.")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Remove bookmark" })).not.toBeInTheDocument();
  window.localStorage.removeItem("fastfib.picker.bookmarks.v1");
});
