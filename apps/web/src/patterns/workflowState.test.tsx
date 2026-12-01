import { useState } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

vi.mock("../components/JobsProvider", () => ({
  useJobs: () => ({ jobs: [], loading: false, error: null, refresh: vi.fn() }),
}));

import { useQueuedSubmit } from "./workflowState";

describe("useQueuedSubmit", () => {
  it("keeps cancelOverwrite and confirmOverwrite referentially stable across re-renders", async () => {
    const user = userEvent.setup();
    const cancelRefs: Array<() => void> = [];
    const confirmRefs: Array<() => void> = [];

    function Harness() {
      const [tick, setTick] = useState(0);
      const queue = useQueuedSubmit<{ overwrite: boolean }, string>(
        async () => undefined,
        () => `Queued ${tick}`,
      );
      cancelRefs.push(queue.cancelOverwrite);
      confirmRefs.push(queue.confirmOverwrite);
      return (
        <button type="button" onClick={() => setTick((n) => n + 1)}>
          Rerender {tick}
        </button>
      );
    }

    render(<Harness />);
    await user.click(screen.getByRole("button", { name: "Rerender 0" }));
    await user.click(screen.getByRole("button", { name: "Rerender 1" }));

    expect(cancelRefs.length).toBeGreaterThanOrEqual(3);
    expect(new Set(cancelRefs).size).toBe(1);
    expect(new Set(confirmRefs).size).toBe(1);
  });
});
