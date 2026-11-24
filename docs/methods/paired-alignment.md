# Paired InLens/ESB dataset alignment

This is the full alignment of a paired InLens/ESB stack (also of one detector's
stack; see "One detector, optional steps and method settings"): rigid shifts chosen on
all common pixels, correction of deformed slices, band-by-band row corrections,
and an estimate of the depth of every slice with an evenly spaced copy of the
stack. It works from the images alone: no microscope logs, file-name metadata
or previously computed trajectories. Both channels are exported with the **same
displacement field and output canvas**. A CUDA GPU is required: without one the
run stops at the start, before reading the inputs.

The code is `fastfib/src/fastfib/alignment` (command `fastfib align`, module
`fastfib.commands.align`); it does not depend on the server or the browser.
The Align page of the web interface runs it (see "Web interface" below).

## Run

From the repository root, after `uv sync`:

```bash
uv run fastfib align -- \
  --primary /data/acquisition/InLens_1 \
  --secondary /data/acquisition/ESB_1 \
  --output /data/aligned-acquisition \
  --xy-nm 1
```

`--primary` is the detector whose images score the rigid shifts and accept the
deformations (InLens); `--secondary` (ESB) fits and confirms them. `--output` is
the run's own directory. Each detector's stack is written to
`--output-primary`/`--output-secondary`, by default into the run directory under
its input folder's name; `--write primary` (or `secondary`) writes only that one.

`--xy-nm` is the stored (square) XY pixel size in nm: the size of a pixel of
the TIFFs as they are, **after any resizing** (images acquired at 2 nm and
resized ×2 in Preprocess are 1 nm). The method was tuned and validated at 1 nm
and at 5 nm. Any other positive size is accepted (see "One detector, optional
steps and method settings").

By default the depth of every slice is estimated from the images after the
alignment, and only the stack resampled to evenly spaced depths is kept (see
"Depth of the slices"). `--z-nm` is the Z step, the nominal thickness of one
milling step (default: the XY pixel size); only the depth step and the even
spacing use it. `--no-even` keeps only the aligned stack at the
original slice positions and estimates no depths. TIFFs are written
uncompressed unless `--compression` is given (lossless deflate, level 1); the
pixels are the same either way.

`--bits 8` or `--bits 16` sets the bit depth of the saved stacks (default: that
of the input). 8-bit output holds 0–254 with 255 as padding; 16-bit output holds
0–65534 with 65535 as padding. 8-bit input saved as 16-bit is multiplied by 257
(0–254 becomes 0–65278). 16-bit input saved as 8-bit is stretched over the
stack's intensity window (below). Each value is rounded once, when it is
written.

The files of each input folder are naturally sorted (numeric filename
components sort numerically), and consecutive files in that order are treated
as neighboring slices. Two detectors are paired by that order, not by name (the
nth file of one with the nth of the other), so they must hold the same number
of TIFFs; their names may differ, and each detector's aligned slices keep its
own filenames. Acquisition gaps are not filled.
Each TIFF must contain exactly one equally sized, grayscale uint8 or uint16
plane, with one type for both detectors of a set. The type maximum (255 or 65535) is
padding, not tissue; the dark-background polarity of the Preprocess output is
assumed, not checked. Input files are never modified.

**16-bit input.** The matching steps are tuned on 8-bit images. For a uint16
stack the runner first measures its intensity window, the lower and upper
quantile of its valid pixels from an exact histogram (`--window-quantiles`,
default 0.0001 0.9999), once per detector and reused on `--resume`. Every
measurement then sees an 8-bit copy made in memory: the window stretched to
0–254, rounded, padding 255. The saved stacks are rendered from the 16-bit
originals with the same geometry. 8-bit input is measured as stored. The
evenly spaced stack is blended from aligned values that keep their fractions
and is rounded once (see the evenly spaced stack below). The output
must be separate from both input directories and their underlying files.

`--workers` is the number of concurrent processes. Without it the runner
chooses: twelve per GPU, fewer when the slices are large (a worker needs about
320 bytes of GPU memory per pixel of a slice, and the workers of one GPU must
fit in 80% of it), and never more than the physical cores or the free memory
allow. On a host with eight A100 GPUs that is 96 for 2000×4064 slices.

All matching, the error measurements and the rendering run on the GPU. Each
worker keeps its GPU memory within a fixed share. The deformation fit first
screens every slice with strips matched on the GPU; a slice that comes near
acceptance is fitted again with the CPU strips, so that the fields that are
applied do not depend on the device (step 5).

When `nvidia-cuda-mps-control` is installed, every run starts a private
[NVIDIA MPS service](https://docs.nvidia.com/deploy/topics/topic_5_2_2.html)
for the workers and stops it after completion or cancellation. This allows
workers to share GPUs. An existing `CUDA_MPS_PIPE_DIRECTORY` is respected and
its service is not stopped. The runner changes only its worker environment;
it does not change GPU compute modes or the caller's environment. Rigid-only
runs (`--rigid-only`) use the GPUs in the same way.
Ordinal `CUDA_VISIBLE_DEVICES` selections are translated to physical GPU UUIDs
for the private service and its workers, preserving the chosen devices despite
MPS renumbering. This uses the device UUID API in PyTorch 2.5 or newer.

To see all options:

```bash
uv run fastfib align -- --help
```

## Results and restarting

Every written detector's folder holds its final TIFFs, with the pixel size in
their resolution tags. With even spacing (the default) they are the evenly
spaced stack, named `slice_NNNNN_depth=DDDDD.Dnm.tif`; with `--no-even` they are
the aligned slices at their original positions, preserving filenames.
`--keep-unspaced` also keeps, with even spacing, each written stack at the
original positions in `<folder>_unspaced`. A `.fastfib-alignment` file marks
each of these folders as written by the run (named in it).

The run directory contains:

- `depths.json` (even spacing only): the estimated depth of every source slice,
  the thickness of every step (used, and per aligning detector), and under
  `even` the spacing and names of the written slices. Its absence means the
  stack is at the original positions.
- `geometry.json`: the common canvas, each slice's rigid displacement, and
  references to the applied row fields. Vectors are in **Y, X** pixel order.
- `decisions.csv`: each slice's correction status (`applied`, `rejected`,
  `withheld`, `fit_failed`) and search-boundary warning. The reason a slice was
  withheld, the rows made rigid and the error checks are in its
  `checkpoints/correct-*.json`.
- `rigid.json`: all adjacent-pair rigid estimates and their checking scores, the
  direct matches between slices 2, 4, 8 and 16 apart, for each of them the
  shift of every band of rows and the middle value used (`shift_yx`; the
  whole-image value is kept as `whole_image_shift_yx`), the measured noise of
  that value at each separation and axis, how well shifts of different separations
  add up (`closure_px`), and the solved slice positions.
- `bands.json`: for each pass of the per-slice band correction, the band height,
  the bands left out as lying on the image border, the repeatable share of the
  measured deviations per band and axis, and the size of the applied changes.
- `lean.json` (only with `--remove-lean`): the smoothing width and the drift
  subtracted from every slice's offset.
- `status.json`: completion/failure state, timings, warning counts and output size.
- `run.json`: input identity (with the input type), scientific settings (with
  the saved bit depth and, for 16-bit input, the intensity windows),
  implementation hash and numerical-library versions.
- `checkpoints/`: per-task results, fitted arrays and export SHA-256 hashes.
- `logs/`: worker numerical/optimizer messages.

The geometry convention is explicit: original pixel `(y, x)` moves to
`(y + dy[y], x + dx[y])`. `origin_yx` gives output pixel `(0, 0)` in those aligned
coordinates. TIFF XY resolution tags reflect `--xy-nm`; the canvas origin is
recorded in `geometry.json`, not encoded as a TIFF stage position. All slices
have the same output dimensions; unused pixels are the type maximum (255 or
65535).

Interrupt with Ctrl-C or SIGTERM. Running workers are stopped; completed tasks
remain reusable. Repeat the **same command with `--resume`**. Worker count may
change. Resume verifies saved artifact hashes and refuses changed inputs,
scientific settings, code, or numerical-library versions. Input identity uses
resolved locations, file sizes and nanosecond modification times, not a full
raw-volume content hash; the raw directories must remain immutable during a
run. A damaged completed checkpoint is reported as an error, not silently used.
An interrupted task with no completion checkpoint is rerun.

Existing output is refused by default. `--overwrite` replaces a run directory
and stack folders written by an alignment run (those holding the
`.fastfib-alignment` file); it cannot erase an arbitrary unmarked directory.
A filesystem lock prevents two runner instances from writing the same output.

An unresolved rigid pair stops the run before export. If deliberately retaining
its recorded zero-shift fallback is acceptable, start a separate output with
`--allow-unresolved-rigid`. This choice is recorded and produces a warning; it
is not an estimate of the missing movement. A deformation fitting failure
retains the rigid result and is separately counted. Problems of single
measurements that the run continues past are counted too, and described in
the worker logs: error measurements redone on the CPU because a GPU ran out of
memory (`row_errors_recomputed_on_cpu`; the same arithmetic, only slower), matches
left at their Lanczos shift because the lowest-error step could not be made
(`lowest_error_failed`), and corrected slices that could not be checked
against the slices two away (`two_away_check_skipped`). Warnings never fail a
run. `complete_with_warnings` means the export finished but those issues
require review; it is not a claim that every slice is well aligned.

## One detector, optional steps and method settings

Only the defaults (two detectors, every step, the constants below) are the
validated method. Everything in this section is available at the user's own
risk; none of it has been validated against the stored references.

- **One detector.** With one input directory, or `--align-with primary` /
  `--align-with secondary` for a pair, that detector takes both roles: every
  step that uses the InLens or the ESB image uses it, and every condition on
  both (a deformation accepted only if InLens and ESB both improve, a slice
  damaged only if unlike its neighbours in both channels) becomes a condition on
  it alone, so those checks lose their second, independent confirmation. The
  depth is estimated from the aligning detectors. The alignment is applied to
  every written detector, aligning or not. On one 930-slice stack at 5 nm,
  InLens alone corrected 55 deformed slices against 48 with both detectors, in
  174 s against 202 s.
- **Pixel size.** Lengths the method defines in nm (the 500-nm proposal
  patches and their 100-nm search, the 100-nm deformation search, the ~8-nm
  depth blocks) follow `--xy-nm`. Lengths defined in pixels stay pixel counts at
  every size, as validated at both 1 and 5 nm: 16-row strips, 64-row acceptance
  bands, the 8-px band-vote and band-correction searches, the 12-px search of
  the direct matches, ±3-px rigid candidates (with their 7×7 erosion and
  refinement), the 128-px noise tiles and the proposal estimator's patches. The
  fine fit works in px (a 100-px search, 104 px of border), which is 100 nm only
  at 1 nm. Square pixels only: X and Y must have the same size.
- **Steps.** `--rigid-only` skips the deformation correction (steps 5–8);
  `--no-multi-separation` skips the direct matches of step 9 and adds up the
  adjacent whole-image shifts of step 4 instead; `--no-band-correction` skips
  step 10; `--no-even` skips the depth step.
- **Clipped pixels.** By default the rigid proposals (step 2 and its rerun on
  corrected slices) treat pixels at ≤1 or ≥254 like padding: pixels within
  12 px of one are not compared, and estimator patches must be 99.5% free of
  them. A detector with many scattered clipped pixels (about 10% of the pixels
  at value 1 in one 5 nm ESB stack) then has nothing left to compare, and the
  run fails.
  `--keep-clipped` ("Keep clipped pixels" in the advanced options; off by
  default) treats only padding (255) as missing in those steps and is recorded
  as `keep_clipped` in `run.json`. Not yet validated against the default.
- **Lean removal.** `--remove-lean` (off by default) subtracts the slow drift
  of the slice positions after step 10: at every slice, the value there of a
  straight line fitted to the whole-slice positions (offset plus mean row
  field) with Gaussian weights of 300 slices (`lean_slices`), relative to the
  mean. The frame becomes the union of where the moved slices land. Whether
  that drift is sample motion or only apparent depends on the sample, so the
  choice is the user's per volume. Round virus particles measured it: in one
  1 nm stack the alignment as it is kept them upright and lean removal sheared
  them by about 0.2 px/slice; in a 5 nm stack (2,132 viruses) the alignment
  left them leaning by 0.03–0.08 px/slice and lean removal by 0.09–0.13
  px/slice the other way; in several other 5 nm stacks lean removal looked
  clearly better by eye.
- **Method constants.** `--setting NAME=VALUE` (repeatable; lists as
  `2,4,8`) overrides a constant of `fastfib.alignment.settings.CONSTANTS`: the
  deformation acceptance and harm thresholds, strip and band rows and reference
  distance; the separations, direct-match search, robust residual and band vote
  of step 9; the band
  passes and reach of step 10; and the block size, damaged and suspect limits,
  minimum step share, windows and smoothing of the depth step; and the width
  of lean removal. Overrides are
  recorded in `run.json` under `constants`.

Left at their defaults, the options change nothing (checked on one 930-slice
stack at 5 nm: identical `geometry.json`, `rigid.json`, `bands.json`,
`decisions.csv` and depths, and all 1,860 output TIFFs pixel for pixel).

## Processing order

1. **Inspect every TIFF header and pair the channels.** Keep image processing
   within individual pairs/triples; never load the volume as one image array.
2. **Propose movements for each adjacent pair.** Corresponding fixed 500-nm
   patches supply score surfaces over a 100-nm search radius inside the patches.
   Proposals come from InLens, ESB and their equal-weight surface combination,
   with a 3×3 quadratic fractional fit. The multiscale proposals of each channel
   add a coarse-to-fine patch estimate, its refinement and, when that
   refinement scores low, a phase-correlation alternative. They use
   resized/filtered working copies; the raw images used for final scoring and
   exports are not filtered.
   Proposals are made on the slices as acquired, on spare CPU cores while the
   deformation fits run; a pair with a corrected slice is proposed again on the
   slices as corrected.
3. **Review ambiguous patch proposals using outer neighbors.** Where the patch
   evidence suggests different movements in upper/lower areas, compare the
   surrounding slice pair and choose consistent existing alternatives. Keep
   both independent and reviewed proposals for the following step.
4. **Choose the rigid movement.** Form integer candidates within three pixels
   of every proposed movement and zero. Score every candidate by InLens NCC on
   **all pixels common to the candidates** (both channels' masks, the moving
   one eroded by a 7×7 neighborhood); ESB contributes proposals and common
   validity, not an averaged score. Take the best integer candidate, then
   refine it from its 7×7 neighborhood of scores on a Lanczos-3 surface
   (0.025-px grid, 3×3 quadratic fit at the peak). Check that signal is present
   at the refined shift on sampled regions; this is a presence guard, not an
   independent test, because all pixels took part in the selection. The
   outer-neighbor shift used by the deformation fit is chosen the same way on
   ESB, without the Lanczos step. Accumulate pair movements from the first slice.
5. **Fit each interior slice for deformation.** Estimate its outer neighbors'
   relative rigid displacement with pooled ESB scoring. Fit one row-dependent
   XY displacement jointly against the previous and next slices, from ESB
   score surfaces in 16-row strips, with the existing variation penalties and
   monotone vertical mapping. A strip near the top or bottom is matched against
   the part of its search window that lies inside the neighbor; displacements
   that would need rows outside it carry no evidence, and a strip whose best
   match sits on that cut edge is not used. The fit is made with and without
   these border strips and the one with the lower held-out error is kept.
   For speed every slice is first screened: strips matched on the GPU, the
   starting path found with running maxima, errors measured once in single
   precision. Those numbers differ from the exact ones in the last digits, which
   can tip a near-tie between the two fits, so they decide nothing: a slice
   whose screened fit fails, or comes near acceptance in any candidate (error
   reduction 0.07 instead of 0.10, z 2 instead of 3), is fitted again exactly.
   Checked on all 5,727 fits of six validation stacks: no decision changed, and all
   274 corrections that are applied are identical, bit for bit.
6. **Accept by measured error.** Errors are squared intensity differences
   integrated over every sub-pixel position with both images interpolated, so
   that a half-pixel shift does not look better than a whole-pixel one merely
   because interpolation averages noise. A slice is accepted when some 64-row
   band shows, on held-out columns, an InLens error at least 10 % lower than
   the rigid shift against **both** neighbors, with ESB also lower, in both
   halves of the held-out columns (row-wise z of at least 3).
7. **Settle accepted slices strongest first.** A slice waits while a stronger
   accepted slice within two slices of it is undecided. Its reference on each
   side is the nearest slice, at most three away, that is not waiting; a
   corrected reference is used as corrected. When a reference is not the raw
   immediate neighbor, or an immediate neighbor has been corrected, the slice is
   fitted again against its references and must be accepted again. If it is
   not, it stays rigid and is listed as withheld when an immediate neighbor has
   been corrected; otherwise its first fit, against the raw immediate
   neighbors, is used (an error of the new fit is recorded). At 1 nm (by default for
   XY pixels of at most 2 nm; `--fine-fit`/`--no-fine-fit`) the fine fit
   (individual rows around changing movement, eight horizontal windows) replaces
   the fitted field only if it has a lower held-out error on the kept rows
   against both neighbors in both channels.
8. **Keep the field only where it does no harm.** A band is harmful when, on
   every valid pixel and against either neighbor in either channel, the error
   rises (row-wise z below −3 or by more than 5 %). The field as applied is
   measured again against the two references and against the slices two away;
   a harmful band becomes exactly rigid, with a 64-row transition, and the
   check repeats. If the held-out gain of step 6 is then gone, the slice stays
   rigid and is listed as withheld.
9. **Solve all slice positions together.** The deformation fits and their
   settling (steps 5 to 8) run first; every rigid measurement (steps 2 to 4) is
   then made on the slices as corrected. Slices 2, 4, 8 and 16 apart are also
   matched directly, around the shift their adjacent pairs add up to: InLens
   NCC on every whole-pixel shift within 12 px, then the shift with the lowest
   every-pixel InLens error (step 6's error). Every one of these shifts, adjacent
   pairs included, is then measured again in 8 equal bands of rows of the padded
   frame the slices sit in (each with 16 rows of its neighbours; the frame has
   empty rows above and below the picture, so the two outer bands hold little
   or no picture and about six bands take part; dividing only the rows with
   picture was tried and changed nothing on the sample, see the
   [validation record](paired-alignment-validation-record.md)),
   within 8 px of the whole-image value, and
   replaced by the middle value of the bands that could be matched (at least 3;
   otherwise an adjacent pair keeps its whole-image shift with almost no weight
   and a distant pair is not used). Each part of the image height thus counts
   the same whatever its contrast: a small, strongly contrasted region that
   moves differently from the sample (a FIB burn mark at the image edge) cannot
   decide where the slice goes, and will itself drift in the output. For every
   separation and axis the noise of this middle value is measured on the stack
   itself, as the median difference between the same measurement made on two
   halves of the pixels that have nothing in common (the two colours of a
   128-px checkerboard, 48 pairs). All positions
   are then solved together by least squares, Y and X separately, every
   measurement weighted by 1 / its noise and down-weighted when it disagrees
   with the others, so that one damaged slice or wrong match does not displace
   every later slice. This noise ranks separations and axes; it is blind to a
   bias shared by both halves and is not an error bar. No drift is removed and
   nothing is smoothed along the stack.
10. **Remove what one slice does differently from both its sides, band by band.**
   The image is scanned row by row while the sample can drift, so a slice may be
   slightly stretched against its neighbours: its top and bottom want different
   shifts. On the slices as aligned so far, each slice is matched against its
   neighbours 1, 2 and 3 slices away on both sides in horizontal bands of the
   full width (first 1/8 of the image height, then 1/16). For a band, the
   deviation of slice i is the median over k of
   (shift(i-k to i) - shift(i to i+k)) / 2. Being symmetric it is blind to any
   steady trend along the stack and to inclined structures. The repeatable share
   of these deviations is measured per band and axis from the same matches made
   on the two halves of the pixels of 96 slices (what the halves share, over the
   variance of the full match, between 0 and 1); a band measured on fewer than
   16 slices, or unmatched in more than a fifth of the slices (it lies on the
   image border), gets 0. The deviation times this share is interpolated between
   band centres along Y and added to the slice's row field; rows keep their
   order or the slice is left as it is. Like every row field it moves whole
   rows: **no horizontal stretching**. Ordinary slices then also carry one XY
   vector per original row.
11. **Render originals once.** Invert the monotone Y mapping. Independently shift
   the two contributing original rows in X with linear interpolation, then mix
   them in Y. This avoids mixing rows before compensating their different X
   movements. Use the same field for InLens and ESB. Retain the established
   7×7 source-mask exclusion; invalid interpolation support remains padding.
   Round valid intensities once to the output type (0–254 or 0–65534; see
   `--bits`). Read every written TIFF back in full and
   check 2,048 deterministic output samples against the original numerical
   sampler, then record the file hash.

## Depth of the slices (last step of a run)

Milling does not remove the same thickness at every step, so a stack with one
slice per step is stretched in some stretches of Z and squeezed in others.
At the end of a run the aligned stack is written to an intermediate folder
(`unspaced/`), the thickness of every step is estimated from it
(`depths.json`), the stack resampled to evenly spaced depths is written to
each detector's output folder, and `unspaced/` is removed; `--no-even` skips
all of it.
The alignment itself is not changed by it.

- **Idea.** Two slices far apart look less alike than two slices close
  together, so likeness can stand in for distance, if one knows how much
  likeness is lost per nanometre. That is not one number for a stack: where the
  sample is coarse a picture can move far before it changes. So it is measured
  inside the slices, where distance is known (a pixel has a known size), at
  every place along the stack: a slice is compared with its neighbour moved
  sideways by known numbers of pixels. This is the ruler.
- **What is measured.** The images are first averaged over square blocks of
  about 8 nm (8 px at 1 nm, 2 px at 5 nm; a block touching the outside is
  dropped), which removes most of the noise. Likeness is the correlation (blind
  to brightness and contrast) on the blocks both pictures have. Along Z: every
  slice with the slices 1 step and about 8, 16 and 32 nm of nominal depth
  further on (8, 16, 32 slices at 1 nm; 2, 3, 6 at 5 nm). Sideways: every slice
  with the next slice moved by 0, 1, 2, 3, 4, 6, 8, 12 and 16 blocks, in Y and
  in X. The next slice is used, not the slice itself, so that the two pictures
  never share their noise.
- **How it becomes thickness.** Every likeness is divided by the likeness of
  unmoved neighbours nearby (median over 15 slices on either side), which is
  what noise alone leaves. The ruler at a place is the median of the sideways
  curves over 32 slices on either side. For each pair of slices the sideways
  shift at which the local ruler shows the same likeness is read off, in Y and
  in X, and the geometric mean of the two is the pair's distance. The step
  thicknesses whose sums agree best with all those distances are solved for
  (both channels together; weights fall with the separation; never below 2 % of
  the nominal step; a small penalty on thickness changing abruptly).
- **What cannot be found.** The total depth: the Y and the X ruler do not agree
  exactly, so the ruler's absolute length is not trusted, only how it changes
  along the stack. The total is the number of steps times the nominal step.
  The method assumes that structures are, on average, as fine along Z as
  sideways. No recorded Z, file name or log is used.
- **Damaged slices.** A slice that is unlike both the slice before it and the
  slice after it, in both channels, is a bad picture (lost contrast,
  charging), not a thick step: a thick step makes one pair of neighbours
  unlike, not two in a row. "Unlike" is a loss of neighbour likeness, against
  the local likeness of neighbours, of more than 6 robust spreads of that loss
  over the stack. No pair with such a slice is used; the steps next to it
  follow from the pairs that span it and from the neighbouring steps. The
  slices are listed in `damaged_slices`; they stay in the output.
- **What is reported.** Per slice its depth and the thickness of the step to
  the next slice, from both channels together (used) and from InLens and ESB
  separately; the correlation between the two separate estimates; and
  `suspect_steps`, the steps that came out thicker than 4 nominal steps, which
  is more likely a slice unlike its neighbours than real milling (the command
  line prints a warning).
- **Evenly spaced stack.** Each output slice is the blend, in proportion to
  depth, of the two aligned slices on either side of its depth; XY is not
  touched; a pixel outside either slice stays padding. An output depth within
  10⁻⁹ of a step from an aligned slice is a copy of that slice, so a neighbour
  of no weight adds no padding. Blending two slices
  lowers the noise by an amount that varies from slice to slice. So that the
  blend is rounded only once, the aligned stack it reads keeps fractions: for
  8-bit input it is stored as uint16 ×257, for 16-bit input as float32 with NaN
  as padding. The depth estimate reads that stack as stored.
- **Cost.** 12 seconds for 2,563 slices at 1 nm and about 25 seconds
  for 700 slices at 5 nm (estimate only); writing the evenly spaced stack takes
  about as long as writing the aligned one.

## Parallelism and performance

One process pool handles every stage; a second pool on the spare CPU cores
makes the pair proposals while the deformation fits run. As many tasks as there
are workers are in flight (twice as many for the fits). OpenCV, BLAS/OpenMP and
Clarabel are constrained to one numerical thread per worker; the settling of an
accepted slice, of which few run at a time, uses the idle cores for its
independent strips and rows (same numbers with any number of threads).
Unexpected worker death fails the run instead of leaving a lost task waiting.

What makes it fast, and what each change does to the result:

- Images are sent to the GPU as bytes and converted there; each image and each
  validity mask is made once per task; a band's three matches share the moving
  image's transforms. No change.
- The sub-pixel error of a shift (step 6's error, used to refine every match)
  is evaluated from the sums of products of the two images at whole-pixel
  offsets, formed once per match in double precision, instead of passing over
  the pixels for every trial shift. Same integral; it replaces single-precision
  products, so matches change by less than 0.001 px.
- Rendering runs on the GPU in double precision; every written slice is
  checked against the exact sampler (step 11).
- The fit is screened as described in step 5; the settling evaluates its
  splines line by line in one call (identical numbers).
- Proposals on the slices as acquired (step 2): on 512 slices of one stack six
  rigid centres changed by at most 0.0002 px and the final positions not at all.

Weak bands (little picture, or a match with two near-equal peaks) are unstable:
a change of 0.001 px in a whole-image match can move such a band's match by a
pixel or more, and the band correction carries part of that into the row
fields. Row fields can therefore differ by up to 0.25 px between two versions
of the code or two machines whose whole-image matches agree to 0.001 px
(typically 0.02 px for the worst row of a slice), while slice offsets differ by
less than 0.001 px; scored on every valid pixel, such outputs differed by less
than 1% on every pair of the validation stacks.

Measured on a host with eight A100 GPUs, from raw TIFFs to verified export,
with the worker count the runner chooses:

| XY pixel | Slices | Size (px) | Workers | Time |
|---|---|---|---|---|
| 1 nm | 2,563 | 2000×4064 | 96 | 14.9 min |
| 1 nm | 1,865 | 1688×6056 | 80 | 12.8 min |
| 1 nm | 854 | 2000×4064 | 96 | 6.4 min |
| 1 nm | 769 | 1480×6224 | 88 | 5.5 min |
| 5 nm | 696 | 915×4730 | 96 | 3.8 min |
| 5 nm | 700 | 898×3950 | 96 | 3.0 min |

Of the 14.9 minutes of the largest stack the deformation fits take 6.9 (the
GPUs are the limit: the error measurement of the screening), the band
correction 2.3, the settling 1.4, rigid selection 1.0, band shifts and distant
matches 1.4, export 0.6; about 50 s pass before the first fit result (process
start-up).

Geometry stores ordinary slices as single vectors, instead of allocating a
whole-volume array of dense per-row fields. With `--compression`, output is
compressed at level 1.

Timing in `status.json` includes input inspection, processing and verified export.

## Python API

```python
from fastfib.alignment import align_dataset

if __name__ == "__main__":  # workers are spawned
    report = align_dataset(
        [inlens_dir, esb_dir],
        run_dir,
        xy_nm=1,
        z_nm=1,
        workers=None,
        outputs={0: inlens_out, 1: esb_out},
        progress=lambda stage, done, total: print(stage, done, total),
    )
```

`cancel` may be a zero-argument predicate; cancellation raises `AlignmentCancelled`.
`z_nm=` turns on even spacing (the command passes the pixel size by default; the
Python default is none), `compress=True` writes deflate-compressed TIFFs,
`bits=` (8 or 16; default: the input's) and `window_quantiles=` are the
`--bits` and `--window-quantiles` options.
`align_with`, `unspaced_outputs`, `deformations`, `multi_separation`,
`band_correction`, `allow_unresolved_rigid` and `constants` are the options of
the previous section. `estimate_depths(run_dir, z_nm, xy_nm=..., stacks={name: (folder, files)})`
and `export_even(run_dir, [(aligned_folder, out_folder, files)])` (files: the
slice filenames in order) are the two parts of the depth step. `export_even`
reads the run's intermediate stacks, which keep fractions (other types are
refused); stacks kept at the original positions are saved in the output type.

## Web interface

The Align page runs this alignment for sets of one or two detectors. Its settings are the XY pixel size (any positive value; validated at
1 and 5 nm), the Z step (blank: the XY pixel size; unused without "On Z"),
"Align using" (both detectors, primary only or secondary only) and two rows
of choices:

- **Deformation correction: On XY** (on) is the whole correction within the
  slices: deformation correction (steps 5–8) and band correction (step 10).
  Off, every slice is placed as one rigid piece. **On Z** (on) is the depth
  estimate with the evenly spaced stack.
- **Alignment refinement: Long-range consistency** (on) is the
  multi-separation solve of step 9; **Remove slow drift** (off) is lean removal.

The output map names a folder per detector; every detector of a set is saved.
The run's records go to `fastfib/<first output folder>/alignment/` in the save
folder, linked from the other detector's record (see
[records of outputs](../architecture.md#records-of-outputs)). Below it, "Saved data" holds **Compress** (off;
lossless TIFF compression) and the bit depth (`--bits`; by default the
input's). For 16-bit input it also shows the Lower and Upper quantile of the
intensity window (`--window-quantiles`, default 0.0001 and 0.9999), which set
the 8-bit copy the alignment measures as well as any 8-bit output. GPUs are chosen as on the Denoise page; the
aligner always uses the GPU and chooses its number of workers. Advanced options
are grouped by the same topics, then by step: under On XY the deformed slices
(the fine fit, on by default for XY pixels of at most 2 nm and following the
pixel size until set by hand, then the fit, acceptance and harm-check
constants) and the band correction (on, with its constants); under On Z the
depth of the slices (estimate, and damaged and suspect slices); under
alignment refinement the long-range consistency (distant matches and band
vote) and the slow-drift width. Constants of a step that is off are greyed out. They are shown with
their validated values; the page warns when any differ, and "Restore defaults"
puts them all back. The stack at the original positions is not kept next to
the evenly spaced one (`--keep-unspaced` remains a command-line option). The web job
always continues past unmatched pairs (`--allow-unresolved-rigid`) and never
resumes; resume remains a command-line option. A run that finishes with
warnings (the non-zero counts in its `status.json`, such as unmatched pairs)
completes, and its Activity entry lists them in a warning note. Each set is
its own job, queued in order: it runs `fastfib.commands.align` in a subprocess
and shows the step in progress, the completed fraction (steps weighted by their
share of recorded run times) and the remaining time; stopping the job cancels
the command. Existing output folders need explicit overwrite, and the command
replaces only folders written by an alignment run.

## Known limitations

The method was compared with stored reference registrations of seven paired
stacks (four at 1 nm, three at 5 nm; two of them never used in development),
by the squared intensity error on every valid pixel between slices 1, 4, 16 and
32 apart. The comparisons, their dates and the open observations are in the
[validation record](paired-alignment-validation-record.md). What a
user should know:

- **Lower error is local agreement.** The error measures how well neighbouring
  images agree, not anatomical correctness.
- **Not better than a reference everywhere.** On no stack was an adjacent pair
  more than 1 % worse than in its reference (the rows of a burn mark, below,
  left out). At 16 and 32 slices apart a few pairs of two development stacks
  were up to 1.6 % worse, and one 5 nm stack never used in development was
  worse on about a third of its pairs at 32 apart (median +0.65 %, worst
  +2.0 %, below its top rows). Open.
- **A FIB burn mark drifts in the output.** A dark, strongly contrasted band
  at an image edge can move against the sample by 0.15 to 0.3 px per slice.
  The band-by-band shifts of step 9 follow the sample, so the mark drifts and
  its own rows agree worse than in a whole-image registration. It is not
  detected automatically.
- **Deformation correction.** The search radius is fixed (100 nm) and fields
  reaching it are flagged; a fit that does not converge leaves the slice rigid
  and is counted. At 5 nm a few pairs next to corrected slices can be worse
  than without correction. A persistent change of row geometry between two
  slices is not a deformation of one slice and is left alone.
- **Band correction** (step 10) moves whole rows: it cannot correct Y
  differences between the left and the right of one row. At 1 nm it changes
  little.
- **Left-over Y motion at 1 nm.** The bands of the sample do not agree on a
  steady Y shift: the left-over Y motion per slice changes steadily from the
  low-Y to the high-Y side of the image (about −0.2 to +0.2 px per slice on two
  stacks). Not understood. Open.
- **Depth of the slices.** The estimate assumes that structures are, on
  average, as fine along Z as sideways, and it does not find the total depth.
  Compared afterwards with the Z positions recorded at acquisition, it agreed
  on four stacks (correlation per 80 slices +0.93 and +0.97 at 1 nm; +0.91 and
  +0.66 at 5 nm, the latter where the recorded steps are almost even) and not
  on a fifth (−0.68), whose recorded Z swings between 0.3 and 2.1 nm per step
  and gives a visibly wrong volume. Not established: why pairs at different
  separations disagree by 10 to 20 % in some stretches of one stack, and the
  accuracy at 5 nm in general.
- **Speed.** Still slow: the deformation fits (GPU-bound error measurement of
  the screening, and a CPU optimiser), the band correction (thousands of small
  separate GPU jobs per slice) and the settling, which runs slice after slice.
- **Options.** Only the defaults are the validated method (see "One detector,
  optional steps and method settings").
