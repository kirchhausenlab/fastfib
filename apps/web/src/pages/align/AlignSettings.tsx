import type { AlignSetting, AlignSettingValue, AlignWith } from "../../api/align";
import workflowStyles from "../../patterns/Workflow.module.css";
import { Checkbox, Field, NumberInput, SegmentedControl, Select, TextInput } from "../../ui/Controls";
import { Alert } from "../../ui/Feedback";
import { AdvancedOptions } from "../../patterns/AdvancedOptions";

export type AlignForm = {
  xyNm: string;
  zNm: string;
  fineFit: boolean;
  /** The fine fit was set by hand; until then it follows the XY pixel size. */
  fineFitChosen: boolean;
  alignWith: AlignWith;
  /** Deformation correction within the slices: the deformations, with their fine fit, and the band correction. */
  onXy: boolean;
  /** Band correction, part of the correction on XY. */
  bandCorrection: boolean;
  /** Deformation correction along Z: the depth estimate and the evenly spaced stack. */
  onZ: boolean;
  /** Long-range consistency (the multi-separation solve). */
  multiSeparation: boolean;
  /** Remove slow drift (lean removal). */
  removeLean: boolean;
  /** Rigid proposals use clipped pixels (<=1 or >=254) instead of discarding them like padding. */
  keepClipped: boolean;
  compress: boolean;
  /** Saved bit depth: "keep" each set's input bit depth, or 8 / 16 for every set. */
  outputBits: "keep" | "8" | "16";
  /** Quantiles of the intensity window of 16-bit input (measuring, and 8-bit output). */
  windowLower: string;
  windowUpper: string;
  /** Method constants as typed, by name; a missing entry is the validated value. */
  settings: Record<string, string>;
};

/** The fine fit is recommended, and on by default, for XY pixels this small or smaller. */
const FINE_FIT_MAX_NM = 2;

export const DEFAULT_ALIGN_FORM: AlignForm = {
  xyNm: "1",
  zNm: "",
  fineFit: true,
  fineFitChosen: false,
  alignWith: "both",
  onXy: true,
  bandCorrection: true,
  onZ: true,
  multiSeparation: true,
  removeLean: false,
  keepClipped: false,
  compress: false,
  outputBits: "keep",
  windowLower: "0.0001",
  windowUpper: "0.9999",
  settings: {},
};

/** Constants of the advanced options, by topic, step and purpose. */
const DEFORMATION_FIT = ["strip_rows", "max_reference"];
const DEFORMATION_ACCEPTANCE = ["acceptance_reduction", "acceptance_z", "acceptance_band_rows"];
const DEFORMATION_HARM = ["harm_z", "harm_rise"];
const BAND_CORRECTION = ["band_passes", "band_reach"];
const DEPTH_ESTIMATE = ["depth_block_nm", "ruler_window", "ceiling_window", "depth_smoothing", "min_step_share"];
const DEPTH_DAMAGE = ["damaged_spreads", "suspect_steps"];
const CONSISTENCY_MATCHES = ["separations", "far_radius", "robust_px"];
const CONSISTENCY_VOTE = ["vote_bands", "vote_min", "vote_radius"];
const DRIFT = ["lean_slices"];
const GROUPED = new Set([
  ...DEFORMATION_FIT,
  ...DEFORMATION_ACCEPTANCE,
  ...DEFORMATION_HARM,
  ...BAND_CORRECTION,
  ...DEPTH_ESTIMATE,
  ...DEPTH_DAMAGE,
  ...CONSISTENCY_MATCHES,
  ...CONSISTENCY_VOTE,
  ...DRIFT,
]);

const SETTING_LABELS: Record<string, string> = {
  acceptance_reduction: "Acceptance error reduction",
  acceptance_z: "Acceptance z",
  harm_z: "Harm z",
  harm_rise: "Harm error rise",
  strip_rows: "Strip rows",
  acceptance_band_rows: "Acceptance band rows",
  max_reference: "Max reference distance",
  separations: "Separations",
  far_radius: "Direct-match search (px)",
  robust_px: "Robust residual (px)",
  vote_bands: "Vote bands",
  vote_min: "Min matched bands",
  vote_radius: "Band search radius (px)",
  band_passes: "Band passes",
  band_reach: "Band reach",
  lean_slices: "Drift width (slices)",
  depth_block_nm: "Block size (nm)",
  damaged_spreads: "Damaged slice spreads",
  suspect_steps: "Suspect step (steps)",
  min_step_share: "Min step share",
  ruler_window: "Ruler window",
  ceiling_window: "Likeness window",
  depth_smoothing: "Thickness smoothing",
};

function formatSettingValue(value: AlignSettingValue): string {
  return Array.isArray(value) ? value.join(", ") : String(value);
}

/** The overridden constants that differ from their validated values, or an error message. */
export function parseAlignSettings(
  form: AlignForm,
  spec: AlignSetting[],
): { settings: Record<string, AlignSettingValue> } | { error: string } {
  const settings: Record<string, AlignSettingValue> = {};
  for (const item of spec) {
    const text = form.settings[item.name];
    if (text === undefined || text.trim() === formatSettingValue(item.default)) continue;
    const label = SETTING_LABELS[item.name] ?? item.name;
    let value: AlignSettingValue;
    if (item.kind === "ints") {
      const parts = text.split(",").map((part) => part.trim());
      const numbers = parts.map(Number);
      if (!parts.length || parts.some((part) => part === "") || numbers.some((n) => !Number.isInteger(n) || n < 1)) {
        return { error: `${label} must be a comma-separated list of positive integers.` };
      }
      value = numbers;
    } else {
      const number = Number(text.trim());
      if (text.trim() === "" || !Number.isFinite(number) || number < 0) {
        return { error: `${label} must be a finite, non-negative number.` };
      }
      if (item.kind === "int" && (!Number.isInteger(number) || number < 1)) {
        return { error: `${label} must be a positive integer.` };
      }
      value = number;
    }
    settings[item.name] = value;
  }
  return { settings };
}

/** The sentence and choices of the saved bit depth, for the bit depths of the sets' inputs. */
export function savedBitChoices(inputBits: Array<8 | 16>): {
  intro: string;
  options: Array<{ value: AlignForm["outputBits"]; label: string }>;
} {
  const has8 = inputBits.includes(8);
  const has16 = inputBits.includes(16);
  if (has8 && has16)
    return {
      intro: "Your sets are 8- and 16-bit.",
      options: [
        { value: "keep", label: "Keep each set's type" },
        { value: "8", label: "All 8-bit" },
        { value: "16", label: "All 16-bit" },
      ],
    };
  if (has16)
    return {
      intro: "Your data is 16-bit.",
      options: [
        { value: "8", label: "Convert to 8-bit" },
        { value: "keep", label: "Remain in 16-bit" },
      ],
    };
  return {
    intro: "Your data is 8-bit.",
    options: [
      { value: "keep", label: "Remain in 8-bit" },
      { value: "16", label: "Convert to 16-bit" },
    ],
  };
}

/** Pixel size, slice thickness, detectors and steps of the alignment. */
export default function AlignSettings({
  form,
  onChange,
  disabled,
  paired,
}: {
  form: AlignForm;
  onChange: (next: Partial<AlignForm>) => void;
  disabled?: boolean;
  /** The sets have a secondary detector (all or none of them do). */
  paired: boolean;
}) {
  return (
    <>
      <div className={workflowStyles.settingRow}>
        <Field
          label="XY pixel size (nm)"
          explanation="Square pixel size of the stored images; it applies to every set in this run. Stacks acquired at 2 nm and upsampled to 1 nm count as 1 nm. The method was validated at 1 and 5 nm."
        >
          <NumberInput
            value={form.xyNm}
            disabled={disabled}
            min={0}
            step="any"
            onChange={(event) => {
              const xyNm = event.target.value;
              const size = Number(xyNm);
              onChange(form.fineFitChosen || !(size > 0) ? { xyNm } : { xyNm, fineFit: size <= FINE_FIT_MAX_NM });
            }}
          />
        </Field>
        <Field
          label="Z step (nm)"
          explanation="Nominal thickness of one milling step, used by the depth estimate and to space the slices evenly. Blank uses the XY pixel size."
        >
          <NumberInput
            value={form.zNm}
            disabled={disabled || !form.onZ}
            placeholder="same as XY"
            onChange={(event) => onChange({ zNm: event.target.value })}
          />
        </Field>
        {paired ? (
          <Field
            label="Align using"
            explanation="Detectors the alignment is computed from; its result is applied to every detector you save. With one detector, that detector does the work of both."
          >
            <Select
              value={form.alignWith}
              disabled={disabled}
              onChange={(event) => onChange({ alignWith: event.target.value as AlignWith })}
            >
              <option value="both">Both detectors</option>
              <option value="primary">Primary only</option>
              <option value="secondary">Secondary only</option>
            </Select>
          </Field>
        ) : null}
      </div>

      <div className={workflowStyles.settingRow} aria-label="Deformation correction">
        <div className={workflowStyles.subheading}>Deformation correction</div>
        <Checkbox
          label="On XY"
          explanation="Correct, row by row, slices deformed during acquisition, and what one slice does differently from both its sides (stretch from scanning while the sample drifts). Off: each slice is placed as one rigid piece."
          checked={form.onXy}
          disabled={disabled}
          onChange={(event) => onChange({ onXy: event.target.checked })}
        />
        <Checkbox
          label="On Z"
          explanation="Estimate the depth of every slice from the images and save the stack resampled to evenly spaced depths. Off: save the aligned slices at their original positions, with no depth estimate."
          checked={form.onZ}
          disabled={disabled}
          onChange={(event) => onChange({ onZ: event.target.checked })}
        />
      </div>

      <div className={workflowStyles.settingRow} aria-label="Alignment refinement">
        <div className={workflowStyles.subheading}>Alignment refinement</div>
        <Checkbox
          label="Long-range consistency"
          explanation="Also match slices 2, 4, 8 and 16 apart and place all slices together, so small errors between neighbours do not add up along the stack. Off: each position adds up the shifts between neighbours."
          checked={form.multiSeparation}
          disabled={disabled}
          onChange={(event) => onChange({ multiSeparation: event.target.checked })}
        />
        <Checkbox
          label="Remove slow drift"
          explanation="Subtract the slow drift of the slice positions along the stack (a local straight line over about 300 slices). Whether that drift is sample motion or only apparent depends on the sample: check the result."
          checked={form.removeLean}
          disabled={disabled}
          onChange={(event) => onChange({ removeLean: event.target.checked })}
        />
      </div>
    </>
  );
}

/** Compression and bit depth of the saved stacks, and the intensity window of 16-bit input. */
export function AlignSavedData({
  form,
  onChange,
  disabled,
  inputBits,
}: {
  form: AlignForm;
  onChange: (next: Partial<AlignForm>) => void;
  disabled?: boolean;
  /** Bit depth of each set's input. */
  inputBits: Array<8 | 16>;
}) {
  const choices = savedBitChoices(inputBits);
  const hasSixteen = inputBits.includes(16);
  const savesSixteen = form.outputBits === "16" || (form.outputBits === "keep" && hasSixteen);
  return (
    <>
      <div className={workflowStyles.settingRow} aria-label="Saved data">
        <div className={workflowStyles.subheading}>Saved data</div>
        <Checkbox
          label="Compress"
          explanation="Lossless compression (deflate): the same pixels in smaller files, slower to write and read. 16-bit data compresses poorly: its fractional part is mostly noise."
          checked={form.compress}
          disabled={disabled}
          onChange={(event) => onChange({ compress: event.target.checked })}
        />
        <span className={workflowStyles.rowText}>{choices.intro}</span>
        <SegmentedControl
          value={choices.options.some((option) => option.value === form.outputBits) ? form.outputBits : "keep"}
          label="Bit depth of the saved data"
          onChange={(outputBits) => onChange({ outputBits })}
          options={choices.options.map((option) => ({ ...option, disabled }))}
        />
        {hasSixteen ? (
          <>
            <Field
              inline
              label="Lower quantile"
              explanation="16-bit sets: the alignment measures an 8-bit copy of each detector, its valid pixels stretched between these two quantiles. Values below the lower one become black (0) in that copy, and in the saved data when it is converted to 8-bit."
              className={workflowStyles.quantileField}
            >
              <NumberInput
                min={0}
                max={1}
                step="any"
                value={form.windowLower}
                disabled={disabled}
                onChange={(event) => onChange({ windowLower: event.target.value })}
              />
            </Field>
            <Field
              inline
              label="Upper quantile"
              explanation="16-bit sets: values above this quantile of each detector's valid pixels become the brightest valid value in the 8-bit copy the alignment measures, and in the saved data when it is converted to 8-bit."
              className={workflowStyles.quantileField}
            >
              <NumberInput
                min={0}
                max={1}
                step="any"
                value={form.windowUpper}
                disabled={disabled}
                onChange={(event) => onChange({ windowUpper: event.target.value })}
              />
            </Field>
          </>
        ) : null}
      </div>
      {savesSixteen ? <p className={workflowStyles.rowNote}>Denoise accepts 8-bit data only.</p> : null}
    </>
  );
}

/** The advanced options (method choices and constants, by topic) of the alignment. */
export function AlignRunOptions({
  form,
  onChange,
  disabled,
  spec,
}: {
  form: AlignForm;
  onChange: (next: Partial<AlignForm>) => void;
  disabled?: boolean;
  spec: { loading: boolean; error: string | null; data: AlignSetting[] | null };
}) {
  const changedSettings = spec.data
    ? spec.data.filter((item) => {
        const text = form.settings[item.name];
        return text !== undefined && text.trim() !== formatSettingValue(item.default);
      }).length
    : 0;
  const fineFitDefault = Number(form.xyNm) > 0 && Number(form.xyNm) <= FINE_FIT_MAX_NM;
  const isDefault =
    changedSettings === 0 && form.bandCorrection && form.fineFit === fineFitDefault && !form.keepClipped;
  // Constants the server lists that have no place in the groups above.
  const ungrouped = (spec.data ?? []).map((item) => item.name).filter((name) => !GROUPED.has(name));
  // The constants of a step that is off are kept but greyed out.
  const fields = (names: string[], active: boolean) =>
    names.map((name) => {
      const item = spec.data?.find((entry) => entry.name === name);
      if (!item) return null;
      const validated = formatSettingValue(item.default);
      const Input = item.kind === "ints" ? TextInput : NumberInput;
      return (
        <Field
          key={name}
          label={SETTING_LABELS[name] ?? name}
          explanation={`${item.description} Validated value: ${validated}.`}
        >
          <Input
            value={form.settings[name] ?? validated}
            disabled={disabled || !active}
            onChange={(event) => onChange({ settings: { ...form.settings, [name]: event.target.value } })}
          />
        </Field>
      );
    });
  // A titled set of constants within a step.
  const parameters = (title: string | null, names: string[], active: boolean) =>
    spec.data ? (
      <div className={workflowStyles.parameterSet}>
        {title ? <div className={workflowStyles.subheading}>{title}</div> : null}
        <div className={workflowStyles.controlGrid}>{fields(names, active)}</div>
      </div>
    ) : null;
  return (
    <AdvancedOptions
      isDefault={isDefault}
      onRestoreDefaults={() =>
        onChange({
          settings: {},
          bandCorrection: true,
          fineFit: fineFitDefault,
          fineFitChosen: false,
          keepClipped: false,
        })
      }
      disabled={disabled}
    >
      <div className={workflowStyles.advancedGroups}>
        {spec.error ? (
          <Alert tone="danger" role="alert">
            {spec.error}
          </Alert>
        ) : null}
        {changedSettings ? (
          <Alert tone="warning">
            {`${changedSettings} method setting${changedSettings === 1 ? " differs" : "s differ"} from the validated values; results are not validated.`}
          </Alert>
        ) : null}

        <section className={workflowStyles.advancedGroup} aria-label="Rigid alignment settings">
          <div className={workflowStyles.groupTitle}>Rigid alignment</div>
          <div className={workflowStyles.advancedStep}>
            <Checkbox
              className={workflowStyles.stepCheck}
              label="Keep clipped pixels"
              explanation="Let the first shift estimates between neighbouring slices use pixels at the ends of the intensity range (≤1 or ≥254). Off: those pixels, and every pixel within 12 px of one, are left out like padding, so a detector with many scattered clipped pixels (often ESB) can leave nothing to compare. Not validated: check the result."
              checked={form.keepClipped}
              disabled={disabled}
              onChange={(event) => onChange({ keepClipped: event.target.checked })}
            />
          </div>
        </section>

        <section className={workflowStyles.advancedGroup} aria-label="Deformation correction on XY settings">
          <div className={workflowStyles.groupTitle}>Deformation correction on XY</div>
          <div className={workflowStyles.advancedStep}>
            <div className={workflowStyles.stepTitle}>Deformed slices</div>
            <Checkbox
              label="Fine fit"
              explanation={`Refine each corrected deformation row by row. Recommended for XY pixels of ${FINE_FIT_MAX_NM} nm or smaller; on by default there.`}
              checked={form.onXy && form.fineFit}
              disabled={disabled || !form.onXy}
              onChange={(event) => onChange({ fineFit: event.target.checked, fineFitChosen: true })}
            />
            {parameters("Fit", DEFORMATION_FIT, form.onXy)}
            {parameters("Acceptance", DEFORMATION_ACCEPTANCE, form.onXy)}
            {parameters("Harm check", DEFORMATION_HARM, form.onXy)}
          </div>
          <div className={workflowStyles.advancedStep}>
            <Checkbox
              className={workflowStyles.stepCheck}
              label="Band correction"
              explanation="Remove, band by band, what one slice does differently from both its sides (stretch from scanning while the sample drifts)."
              checked={form.onXy && form.bandCorrection}
              disabled={disabled || !form.onXy}
              onChange={(event) => onChange({ bandCorrection: event.target.checked })}
            />
            {parameters(null, BAND_CORRECTION, form.onXy && form.bandCorrection)}
          </div>
        </section>

        <section className={workflowStyles.advancedGroup} aria-label="Deformation correction on Z settings">
          <div className={workflowStyles.groupTitle}>Deformation correction on Z</div>
          <div className={workflowStyles.advancedStep}>
            <div className={workflowStyles.stepTitle}>Depth of the slices</div>
            {parameters("Estimate", DEPTH_ESTIMATE, form.onZ)}
            {parameters("Damaged and suspect slices", DEPTH_DAMAGE, form.onZ)}
          </div>
        </section>

        <section className={workflowStyles.advancedGroup} aria-label="Alignment refinement settings">
          <div className={workflowStyles.groupTitle}>Alignment refinement</div>
          <div className={workflowStyles.advancedStep}>
            <div className={workflowStyles.stepTitle}>Long-range consistency</div>
            {parameters("Distant matches", CONSISTENCY_MATCHES, form.multiSeparation)}
            {parameters("Band vote", CONSISTENCY_VOTE, form.multiSeparation)}
          </div>
          <div className={workflowStyles.advancedStep}>
            <div className={workflowStyles.stepTitle}>Remove slow drift</div>
            {parameters(null, DRIFT, form.removeLean)}
          </div>
        </section>

        {ungrouped.length > 0 ? (
          <section className={workflowStyles.advancedGroup} aria-label="Other settings">
            <div className={workflowStyles.groupTitle}>Other</div>
            <div className={workflowStyles.advancedStep}>{parameters(null, ungrouped, true)}</div>
          </section>
        ) : null}
      </div>
    </AdvancedOptions>
  );
}
