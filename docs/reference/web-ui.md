# Web UI conventions

These are the ongoing conventions extracted from the completed UI overhaul.
Development commands live in the [web README](../../apps/web/README.md).

## Component ownership

| Location under `apps/web/src/` | Responsibility |
| --- | --- |
| `styles/` | Semantic tokens, themes, reset, and document/accessibility foundations |
| `ui/` | Typed, workflow-independent controls, layout, feedback, dialogs, and tooltips |
| `patterns/` | Repeated FastFIB interactions and their state: datasets, outputs, validation, overwrite, queued submission |
| `components/` | Shell, jobs/status, and focused specialized controls |
| `pages/` | Workflow state/orchestration and feature-owned sections |
| `api/` | Backend payload types and transport; every request goes through `api/http.ts` |
| `lib/` | Small framework-independent utilities |

Pages compose shared layers; shared primitives do not depend on workflow pages.
Keep private components and styles with their feature. Extract patterns when
semantics match; a one-off GPU selector or crop control can remain specialized.
Break complex interactions into focused components instead of growing a page
into a monolith.

Use semantic CSS custom properties and locally owned CSS Modules. Global CSS
contains foundations only. Reuse typed semantic variants instead of adding a
variant just for padding or color. Retain the existing styling system rather
than adding a runtime styling dependency for a local change.

## Visual language and copy

- Use compact scientific-workstation layouts: neutral surfaces, restrained
  borders, consistent typography/spacing/control sizes, and one primary accent.
  Reserve status colors for status and elevation for overlays.
- Let hierarchy come from alignment and spacing. Avoid ornamental gradients,
  glass/glow effects, hero sections, oversized headings, gratuitous cards/pills,
  decorative icons, and theatrical motion. The one exception is the home page,
  whose large "FastFIB" title is deliberate.
- Treat paths and numerical values as technical data with consistent presentation.
- Use one concise, self-explanatory heading or label. Supporting text earns its
  place by preventing error or explaining a non-obvious interaction; do not add
  routine subtitles or restate labels beneath controls.
- Write headings, labels, and buttons in sentence case. Do not set text in
  all caps, in the copy or with `text-transform`.
- Explain options briefly on hover **and keyboard focus** using the shared
  tooltip. Keep consequences, validation errors, and recovery instructions visible
  when needed. Accessible names remain available regardless of visible copy.

## Workflow behavior

Preprocess, Align, Denoise, and Neuroglancer share input selection, validation,
configuration, output review, and job submission where applicable. "Pretrain"
(training a new model from scratch) is not part of the usual workflow: the top
menu sets it apart after a thin divider, with a tooltip saying so. Preserve
mounted page state during navigation. The root route (the "FastFIB" brand link) opens the
home page: the name, a pointer to the top menu, a link to the public data
explorer, and a footer (only on this page) with the lab credit and the request
to cite FastFIB.

Preprocess, Align and Denoise take their inputs through the same
[`DetectorSetsInput`](../../apps/web/src/patterns/DatasetSelection.tsx): each
"Set of paired detectors" has the primary and optional secondary folder side by
side and a Clear action; sets are numbered only when there are several, and
Preprocess takes a single set. After validation the sets stay above the
workflow as a summary that can be collapsed, Return sits in the page header, and
each page's final action (Save ROI, Align, Run, Convert) is centered at the
bottom.

After validation the save directory defaults to the input folders' shared parent
(their closest common ancestor); a save directory chosen by hand applies only to
that validated input set, and directories browsed in earlier pickers never become
the default.

Requests send the client header and fail with the server's explanation; a 409
that lists existing outputs opens the overwrite confirmation, which resubmits the
same payload. An existing folder that the job type did not write is not offered
for overwriting: the server refuses it with the reason. Defaults that the
server owns are read from it, not copied into the page: the Denoise and
Pretrain run settings come from their templates, and elapsed times are measured
against the server's clock. Neuroglancer conversion waits for the server's conversion defaults
(no built-in copies), and its Library lists a dataset that could not be read with
its error.

Use one primary execution action per group; it submits to the queue without a
duplicate Queue button. The action stays enabled: clicking it with a missing or
invalid setting shows the first problem as an alert below it, and a queued job
shows "<Job> job queued." there until the next edit. Keep stop/remove/refresh, overwrite confirmation, directory
selection, validation, and viewer actions available. Busy controls expose a
disabled/busy state and retain their label and width where practical.

In the Align, Denoise and Pretrain workflow panels the run's settings come
first, then the GPUs (every GPU the server lists is checked by default), then
the save directory and output names, then (Align and Denoise) the "Saved data"
row (compression and bit depth; for 16-bit input on Align also the window
quantiles), and last "Advanced options". Pretrain takes two lists of paired
sets, training (at least one) and validation (optional), and validates them
together before its settings appear. Preprocess chooses the bit depth in its save step and has
no compression option.

Rarely changed settings go in the collapsed "Advanced options"
([`AdvancedOptions`](../../apps/web/src/patterns/AdvancedOptions.tsx)), which
ends with "Restore defaults" for every setting it holds.

Jobs and system status live in the persistent collapsible activity rail. Narrow
screens use an overlay activity drawer. Its persistence is across navigation;
server job lifetime and client ownership are described in
[architecture](../architecture.md#jobs-and-ownership). UI-only changes preserve
payload meaning, backend operations, and ownership checks.

## Accessibility

All functionality must be keyboard reachable with visible focus. Dialogs have
accessible labels, trap focus, close on Escape when safe, and restore focus.
Associate field errors with controls and announce important asynchronous updates.
Use correct semantics for choices, tabs, progress, tables, and range controls;
name icon-only buttons. Meaning must survive without color alone. Keep usable
targets at compact density, respect reduced motion, and review both themes.

## Verification

Use the [frontend check commands](../../apps/web/README.md#checks). For interaction
changes, exercise navigation/state retention, input selection, validation, queued
submission, confirmations, and affected keyboard paths. Component and browser
accessibility checks complement visual review.

| Dimension | Review |
| --- | --- |
| Size/theme | Wide and constrained desktop, tablet/narrow layouts; light and dark |
| State | Empty, loading, success, warning, error; queued, running, cancelled, completed |
| Content | Long paths/errors, large job lists, missing server metadata, unavailable GPU information |
| Interaction | Directory picker, crop/range controls, overwrite dialog, Neuroglancer tabs, activity drawer |

The Playwright suite uses deterministic API fixtures and generates review
screenshots. Rerun the affected checks for each change; an earlier review is
not verification of later code.
