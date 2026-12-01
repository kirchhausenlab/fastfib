import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import PreprocessCropWidget from "./PreprocessCropWidget";

beforeEach(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  // jsdom does not implement canvas 2D context cleanly without stubbing.
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

function installSvgGeometry(svg: SVGSVGElement) {
  svg.createSVGPoint = () => {
    const pt = {
      x: 0,
      y: 0,
      matrixTransform() {
        return { x: pt.x, y: pt.y };
      },
    };
    return pt as unknown as DOMPoint;
  };
  svg.getScreenCTM = () => ({ inverse: () => ({}) }) as unknown as DOMMatrix;
}

describe("PreprocessCropWidget", () => {
  it("prevents page scrolling with a non-passive wheel listener and zooms the view", () => {
    const onViewChange = vi.fn();
    render(
      <PreprocessCropWidget
        fullWidth={200}
        fullHeight={200}
        crop={{ x0: 20, x1: 180, y0: 20, y1: 180 }}
        view={{ x0: 0, x1: 200, y0: 0, y1: 200 }}
        preview={null}
        onCropChange={vi.fn()}
        onViewChange={onViewChange}
      />,
    );

    const svg = screen.getByRole("img", { name: "Crop selection" }) as unknown as SVGSVGElement;
    installSvgGeometry(svg);

    const wheelEvent = new WheelEvent("wheel", {
      deltaY: -120,
      clientX: 100,
      clientY: 100,
      cancelable: true,
      bubbles: true,
    });
    svg.dispatchEvent(wheelEvent);

    expect(wheelEvent.defaultPrevented).toBe(true);
    expect(onViewChange).toHaveBeenCalledTimes(1);
  });

  it("uses directional resize cursors when hovering ROI edges", () => {
    render(
      <PreprocessCropWidget
        fullWidth={200}
        fullHeight={200}
        crop={{ x0: 50, x1: 150, y0: 50, y1: 150 }}
        view={{ x0: 0, x1: 200, y0: 0, y1: 200 }}
        preview={null}
        onCropChange={vi.fn()}
        onViewChange={vi.fn()}
      />,
    );

    const svg = screen.getByRole("img", { name: "Crop selection" }) as unknown as SVGSVGElement;
    const stage = svg.parentElement as HTMLElement;
    installSvgGeometry(svg);
    svg.getBoundingClientRect = () =>
      ({
        width: 200,
        height: 200,
        top: 0,
        left: 0,
        right: 200,
        bottom: 200,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      }) as DOMRect;

    fireEvent.pointerMove(svg, { clientX: 50, clientY: 100 });
    expect(stage.style.cursor).toBe("ew-resize");

    fireEvent.pointerMove(svg, { clientX: 100, clientY: 50 });
    expect(stage.style.cursor).toBe("ns-resize");

    fireEvent.pointerMove(svg, { clientX: 100, clientY: 100 });
    expect(stage.style.cursor).toBe("crosshair");
  });
});
