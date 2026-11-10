import { describe, expect, it } from "vitest";

import { commonParentPath, parentPath } from "./paths";

describe("save directory defaults", () => {
  it("uses the shared parent of the input folders", () => {
    expect(parentPath("/data/run/InLens/")).toBe("/data/run");
    expect(commonParentPath(["/data/run/InLens", "/data/run/ESB"])).toBe("/data/run");
  });

  it("uses the closest common ancestor when the inputs sit in different folders", () => {
    expect(commonParentPath(["/data/a/cell01/InLens", "/data/a/cell02/InLens"])).toBe("/data/a");
    expect(commonParentPath(["/data/x/InLens", "/scratch/y/ESB"])).toBe("/");
  });

  it("has no default without absolute inputs", () => {
    expect(commonParentPath([])).toBeNull();
    expect(commonParentPath(["relative/path"])).toBeNull();
  });
});
