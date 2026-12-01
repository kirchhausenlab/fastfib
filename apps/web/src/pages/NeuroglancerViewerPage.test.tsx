import { render, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const resizeCallback = vi.fn();
const scheduleRedraw = vi.fn();
const disposeViewer = vi.fn();

vi.mock("neuroglancer", () => ({}));
vi.mock("neuroglancer/unstable/ui/default_viewer.js", () => ({
  makeDefaultViewer: () => ({
    inputEventBindings: {},
    state: { reset: vi.fn(), restoreState: vi.fn() },
    sidePanelManager: { reset: vi.fn() },
    display: { resizeCallback, scheduleRedraw },
    dispose: disposeViewer,
  }),
}));
vi.mock("neuroglancer/unstable/ui/default_input_event_bindings.js", () => ({
  setDefaultInputEventBindings: vi.fn(),
}));
vi.mock("../api/neuroglancer", () => ({
  openNeuroglancerDataset: vi.fn(async () => ({ url: "http://localhost/", state: {} })),
}));

import NeuroglancerViewerPage from "./NeuroglancerViewerPage";

describe("NeuroglancerViewerPage", () => {
  it("cancels scheduled requestAnimationFrame and ignores late callbacks after unmount", async () => {
    window.history.replaceState({}, "", "/neuroglancer/viewer?dataset_id=sample");
    let queuedCallback: FrameRequestCallback | null = null;
    const rafSpy = vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      queuedCallback = cb;
      return 42;
    });
    const cancelSpy = vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);

    const { unmount } = render(<NeuroglancerViewerPage />);
    await waitFor(() => expect(rafSpy).toHaveBeenCalledTimes(1));

    unmount();
    expect(cancelSpy).toHaveBeenCalledWith(42);
    expect(disposeViewer).toHaveBeenCalledTimes(1);

    // Even if a callback were invoked after unmount, disposed guard prevents touching the disposed viewer.
    if (queuedCallback) (queuedCallback as FrameRequestCallback)(0);
    expect(resizeCallback).not.toHaveBeenCalled();
    expect(scheduleRedraw).not.toHaveBeenCalled();

    rafSpy.mockRestore();
    cancelSpy.mockRestore();
  });
});
