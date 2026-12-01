import { describe, expect, it } from "vitest";

import type { PretrainSettings } from "../../api/pretrain";
import {
  changedAdvancedSettings,
  defaultModelName,
  formFromSettings,
  toSettings,
  withDefaultAdvanced,
} from "./settings";

const RECIPE_3D: PretrainSettings = {
  base_steps: 100000,
  deblur_steps: 100000,
  learning_rate: 0.0001,
  warmup_steps: 1000,
  base_batch_size: 8,
  deblur_batch_size: 4,
  patch_shape: [128, 128, 128],
  patch_overlap: [32, 32, 32],
  save_interval: 1000,
  chs_hidden: 32,
  depth: 3,
  kernel_size: 3,
  lambda_anchor: 0,
  lambda_zero_consistency: 0.5,
  sigma_ramp_steps: 5000,
  compile: true,
  mixed_precision: true,
};

const both = { dimension: "3d" as const, base: true, deblur: true };

describe("Pretrain settings", () => {
  it("round-trips the recipe and names the model by its dimension", () => {
    expect(toSettings(formFromSettings(RECIPE_3D), both)).toEqual({ settings: RECIPE_3D });
    expect(defaultModelName("2d")).toBe("pretrained_2d");
  });

  it("counts and restores the advanced settings, keeping the step counts", () => {
    const defaults = formFromSettings(RECIPE_3D);
    const edited = {
      ...defaults,
      baseSteps: "5000",
      learningRate: "0.0002",
      patch: ["64", "128", "128"] as [string, string, string],
    };
    expect(changedAdvancedSettings(edited, defaults)).toBe(2);
    const restored = withDefaultAdvanced(edited, defaults);
    expect(changedAdvancedSettings(restored, defaults)).toBe(0);
    expect(restored.baseSteps).toBe("5000");
  });

  it("refuses settings the run cannot use", () => {
    const form = formFromSettings(RECIPE_3D);
    expect(toSettings({ ...form, baseSteps: "999" }, both)).toEqual({
      error: "Base steps must be a whole number of at least 1000.",
    });
    // A stage that does not run is not checked.
    expect("settings" in toSettings({ ...form, deblurSteps: "" }, { ...both, deblur: false })).toBe(true);
    expect(toSettings({ ...form, deblurSteps: "4000" }, both)).toEqual({
      error: "The deblur sigma ramp must be shorter than the deblur training.",
    });
    expect(toSettings({ ...form, overlap: ["32", "32", "128"] }, both)).toEqual({
      error: "Each patch overlap must be smaller than the patch size.",
    });
    expect(toSettings(form, { ...both, dimension: "2d" })).toEqual({
      error: "A 2D model works on single planes: the patch's Z size must be 1 and its Z overlap 0.",
    });
    expect(toSettings({ ...form, learningRate: "0" }, both)).toEqual({
      error: "Learning rate must be a number greater than 0.",
    });
  });

  it("replaces invalid disabled-stage step counts with valid integers above warmup and sigma ramp", () => {
    const form = formFromSettings(RECIPE_3D);
    const deblurOnly = toSettings({ ...form, baseSteps: "500.5", warmupSteps: "2000" }, { ...both, base: false });
    expect("settings" in deblurOnly).toBe(true);
    if ("settings" in deblurOnly) {
      expect(Number.isInteger(deblurOnly.settings.base_steps)).toBe(true);
      expect(deblurOnly.settings.base_steps).toBeGreaterThan(2000);
    }

    const baseOnly = toSettings({ ...form, deblurSteps: "42", sigmaRamp: "5000" }, { ...both, deblur: false });
    expect("settings" in baseOnly).toBe(true);
    if ("settings" in baseOnly) {
      expect(Number.isInteger(baseOnly.settings.deblur_steps)).toBe(true);
      expect(baseOnly.settings.deblur_steps).toBeGreaterThan(5000);
    }
  });
});
