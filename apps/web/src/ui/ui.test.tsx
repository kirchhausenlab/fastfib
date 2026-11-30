import { useState } from "react";
import axe from "axe-core";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { OverwriteDialog } from "../patterns/OverwriteDialog";
import ThemeToggle from "../components/ThemeToggle";
import { Button } from "./Button";
import { Checkbox, Field, SegmentedControl, TextInput } from "./Controls";
import { Dialog } from "./Dialog";
import { Alert, Badge, Progress } from "./Feedback";
import { Panel } from "./Layout";

describe("UI primitives", () => {
  it("exposes a disabled busy button without replacing its label", () => {
    render(<Button busy>Validate</Button>);

    const button = screen.getByRole("button", { name: "Validate" });
    expect(button).toBeDisabled();
    expect(button).toHaveAttribute("aria-busy", "true");
  });

  it("associates field labels and errors with their control", () => {
    render(
      <Field label="Dataset" error="Choose a directory">
        <TextInput />
      </Field>,
    );

    const input = screen.getByRole("textbox", { name: "Dataset" });
    const error = screen.getByText("Choose a directory");
    expect(input).toHaveAttribute("aria-invalid", "true");
    expect(input).toHaveAttribute("aria-describedby", error.id);
  });

  it("associates hover and focus explanations with configurable controls", () => {
    render(
      <Field label="Added padding" explanation="Add pixels around the selected ROI.">
        <TextInput />
      </Field>,
    );

    const input = screen.getByRole("textbox", { name: "Added padding" });
    const tooltip = screen.getByRole("tooltip", { hidden: true });
    expect(tooltip).toHaveTextContent("Add pixels around the selected ROI.");
    expect(input).toHaveAttribute("aria-describedby", tooltip.id);
  });

  it("keeps checkbox names concise when an explanation is present", () => {
    render(<Checkbox label="Invert LUT" explanation="Invert pixel brightness in the saved TIFFs." />);

    const checkbox = screen.getByRole("checkbox", { name: "Invert LUT" });
    const tooltip = screen.getByRole("tooltip", { hidden: true });
    expect(checkbox).toHaveAttribute("aria-describedby", tooltip.id);
  });

  it("gives segmented choices radio semantics", async () => {
    const user = userEvent.setup();
    function Example() {
      const [value, setValue] = useState<"2d" | "3d">("2d");
      return (
        <SegmentedControl
          label="Dimension"
          value={value}
          options={[
            { value: "2d", label: "2D", explanation: "Process one plane at a time." },
            { value: "3d", label: "3D" },
          ]}
          onChange={setValue}
        />
      );
    }
    render(<Example />);

    await user.click(screen.getByRole("radio", { name: "3D" }));
    expect(screen.getByRole("radio", { name: "3D" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByRole("radio", { name: "2D" })).toHaveAttribute("aria-checked", "false");
    expect(screen.getByRole("radio", { name: "2D" })).toHaveAttribute(
      "aria-describedby",
      screen.getByRole("tooltip", { hidden: true }).id,
    );
  });
});

describe("dialogs", () => {
  it("labels, focuses, closes, and restores focus", async () => {
    const user = userEvent.setup();
    function Example() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <Button onClick={() => setOpen(true)}>Open settings</Button>
          <Dialog open={open} title="Settings" onClose={() => setOpen(false)} footer={<Button>Save</Button>}>
            <TextInput aria-label="Name" />
          </Dialog>
        </>
      );
    }
    render(<Example />);

    const trigger = screen.getByRole("button", { name: "Open settings" });
    await user.click(trigger);
    expect(screen.getByRole("dialog", { name: "Settings" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Close" })).toHaveFocus());

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
  });

  it("uses the shared destructive confirmation treatment", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    render(
      <OverwriteDialog open paths={["/data/output"]} busy={false} onCancel={() => undefined} onConfirm={onConfirm} />,
    );

    expect(
      screen.getByText("Existing output folders and their records in fastfib/ will be deleted and recreated."),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Replace outputs" }));
    expect(onConfirm).toHaveBeenCalledOnce();
  });
});

describe("theme control", () => {
  it("persists an explicit theme choice", async () => {
    const user = userEvent.setup();
    render(<ThemeToggle />);

    await waitFor(() => expect(document.documentElement).toHaveAttribute("data-theme", "light"));
    await user.click(screen.getByRole("button", { name: "Switch to dark mode" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    expect(window.localStorage.getItem("fastfib.theme")).toBe("dark");
  });
});

describe("accessibility baseline", () => {
  it("has no detectable violations in a representative primitive composition", async () => {
    const { container } = render(
      <main>
        <Panel title="Operation">
          <Field label="Output name">
            <TextInput />
          </Field>
          <Button variant="primary">Run</Button>
          <Badge tone="success">Ready</Badge>
          <Alert tone="warning">Output exists</Alert>
          <Progress value={40} label="Operation progress" />
        </Panel>
      </main>,
    );

    const result = await axe.run(container, { rules: { "color-contrast": { enabled: false } } });
    expect(result.violations).toEqual([]);
  });
});
