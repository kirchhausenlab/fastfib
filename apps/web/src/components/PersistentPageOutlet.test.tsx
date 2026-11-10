import { Link, MemoryRouter, Route, Routes } from "react-router";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

vi.mock("../pages/PreprocessPage", () => ({
  default: () => (
    <label>
      Preprocess value
      <input aria-label="Preprocess value" />
    </label>
  ),
}));
vi.mock("../pages/HomePage", () => ({ default: () => <div>Home page</div> }));
vi.mock("../pages/AlignPage", () => ({ default: () => <div>Align page</div> }));
vi.mock("../pages/DenoisePage", () => ({ default: () => <div>Denoise page</div> }));
vi.mock("../pages/NeuroglancerPage", () => ({ default: () => <div>Neuroglancer page</div> }));

import PersistentPageOutlet from "./PersistentPageOutlet";

function TestRouter({ initialPath }: { initialPath: string }) {
  return (
    <MemoryRouter initialEntries={[initialPath]}>
      <nav>
        <Link to="/preprocess">Preprocess</Link>
        <Link to="/align">Align</Link>
      </nav>
      <Routes>
        <Route path="*" element={<PersistentPageOutlet />} />
      </Routes>
    </MemoryRouter>
  );
}

describe("persistent workflow navigation", () => {
  it("opens the home page at the root route", () => {
    render(<TestRouter initialPath="/" />);
    expect(screen.getByText("Home page")).toBeVisible();
    expect(screen.queryByRole("textbox", { name: "Preprocess value" })).not.toBeInTheDocument();
  });

  it("preserves mounted workflow state while navigating", async () => {
    const user = userEvent.setup();
    render(<TestRouter initialPath="/preprocess" />);

    const input = screen.getByRole("textbox", { name: "Preprocess value" });
    await user.type(input, "retained");
    await user.click(screen.getByRole("link", { name: "Align" }));
    expect(screen.getByText("Align page")).toBeVisible();
    await user.click(screen.getByRole("link", { name: "Preprocess" }));
    expect(screen.getByRole("textbox", { name: "Preprocess value" })).toHaveValue("retained");
  });
});
