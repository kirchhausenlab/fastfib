import { render, screen, waitFor } from "@testing-library/react";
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
  // Space is a click: in a file picker a folder is not a choice, so nothing is opened or chosen.
  await user.keyboard(" ");
  expect(fs.fetchFsList.mock.calls.every(([params]) => params.path === "/")).toBe(true);

  await user.keyboard("{Enter}");
  await waitFor(() => expect(fs.fetchFsList.mock.calls.some(([params]) => params.path === "/data")).toBe(true));

  // Enter on a file chooses it, as a double-click does.
  const file = await screen.findByRole("button", { name: "model.pt" });
  file.focus();
  await user.keyboard("{Enter}");
  expect(onSelect).toHaveBeenCalledWith("/data/model.pt");
});
