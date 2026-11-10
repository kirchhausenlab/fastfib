import type { BboxAnalysisStatusResponse } from "../../api/preprocess";
import type { Bbox2d } from "../../components/PreprocessCropWidget";

export type DatasetUnit = {
  id: string;
  kind: "primary" | "secondary";
  path: string | null;
};

export type BboxAnalysisState = {
  jobId: string | null;
  running: boolean;
  status: BboxAnalysisStatusResponse | null;
  error: string | null;
};

export type BboxDerived = {
  z: Float64Array;
  xMin: Float64Array;
  xMax: Float64Array;
  yMin: Float64Array;
  yMax: Float64Array;
  unique: Bbox2d[];
  intersection: Bbox2d | null;
  union: Bbox2d | null;
  transitions: number[];
};
