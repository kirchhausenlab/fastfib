# Paired alignment: validation record

> Status: record of how the method was checked, kept apart from the
> [method description](paired-alignment.md). It lists the comparisons, timings and open observations made
> while the alignment was developed (October 2026). The method description
> states the current behavior and its known limitations; the numbers below were
> measured on the code and data of their dates.

The stacks are paired InLens/ESB acquisitions, named here by a letter:

| Stack | XY pixel | Slices | Slice size (px) | Role |
|---|---|---|---|---|
| A | 1 nm | 2,563 | 2000×4064 | development |
| B | 1 nm | 1,865 | 1688×6056 | development |
| C | 1 nm | 769 | 1480×6224 | development |
| D | 5 nm | 696 | 915×4730 | development |
| E | 5 nm | 700 | 898×3950 | development |
| F | 1 nm | 621 | 3032×4064 | never used in development |
| G | 5 nm | 398 | 914×2262 | never used in development |
| H | 5 nm | 930 | | option checks |

"The six stacks" are A (whole, and its first range of 854 slices), B, C, D and
E. Steps are numbered as in the method description.

## Comparisons and open observations

"Every-pixel error" below is the comparison with the stored reference
registration, made with separate alignment-scoring tools (not part of this repository).

- Speed (2026-10-13): the whole of stack A (2,563 slices at 1 nm) aligns in
  14.9 minutes on a host with eight A100 GPUs, from an estimated 85. The faster code is
  not identical to the previous one in the row fields of weak bands (see the
  speed section below); scored against it on all six stacks no pair
  is more than 1% different. Still slow: the
  deformation fits (GPU-bound error measurement of the screening, and a CPU
  optimiser), the band correction (thousands of small separate GPU jobs per
  slice) and the settling, which runs slice after slice.
- Checked against the validated experimental run on the stack D range:
  rigid shifts, fitted fields, decisions and exported TIFFs are identical.
- Deformation: the search radius is fixed (100 stored pixels at 1 nm, 20 at 5 nm)
  and fields reaching it are flagged; a fit that does not converge leaves the
  slice rigid and is counted; at 5 nm a few pairs next to corrected slices can
  still be worse than without correction; a persistent change of row geometry
  between two slices is not a deformation of one slice and is left alone.
- A dark, strongly contrasted band at the low-Y edge of the image (stacks D
  and E at 5 nm; stack B at 1 nm, where it grows into the image
  in the last quarter of the stack) is a burn mark of the FIB, not sample. It
  moves against the sample by 0.15 to 0.3 px per slice in Y and pulled the
  whole-image match; that was the loss of stack B at 16 and 32 apart and of the
  5 nm stacks at 4 apart. The band-by-band shifts of step 9 follow the sample
  instead, so the mark drifts in the output and its own rows score far worse
  than the reference. It is left out of the comparisons below (top 128 px at
  5 nm, top 256 px on stack B); there is no automatic detection of it.
- Rigid step with band-by-band shifts, against the stored reference by
  every-pixel error (2026-10-11), pairs more than 1 % worse at 1, 4, 16 and 32
  apart: none on stack A (first third and middle third), stack C and stack E,
  in either channel. Stack D: 8 InLens pairs at 32 apart, all between
  slices 458-469 and 490-501, worst +1.55 %, and 1 at 16 apart. Stack B (whole
  stack): 4 InLens pairs at 32 apart, worst +1.5 %; with the mark's rows
  counted, 111 of 1833 at 32 apart, worst +4.6 % (226 and +11.9 % before).
  ESB has none anywhere.
- Band vote on the rows with picture only (2026-10-13, tried and taken out).
  Step 9 cuts its 8 bands on the padded
  frame, so about six bands of picture vote. Cutting them on the picture rows
  instead, against the same code without the change, by every-pixel error at
  1, 4, 16 and 32 apart on the six stacks: with the burn mark's rows left out,
  no pair more than 1 % different in either direction except 2 adjacent InLens
  pairs of stack D (worst +1.4 %); with them counted, the two 5 nm
  stacks get worse (InLens at 32 apart: median +3.2 % and +1.5 %, worst
  +15.6 %) and stack B has 9 pairs above 1 % at 32 apart. No gain anywhere, so the
  vote is unchanged.
- Two stacks never used in development (2026-10-13), against their stored
  references by every-pixel error. Stack F at 1 nm (621 slices, 3032 x 4064; aligned in 6.9 minutes): no
  pair more than 1 % worse at 1, 4, 16 or 32 apart in either channel (worst
  +0.52 %); adjacent InLens pairs 617 of 620 better, median -0.5 %. Stack G at 5 nm (398 slices, 914 x 2262; 2.1 minutes): every adjacent
  pair better (InLens median -5.4 %, ESB -2.2 %) and none worse at 4 apart;
  at 16 and 32 apart it is worse, almost all of it in the top 128 rows (their
  InLens error +31 % and +66 %), where the raw slices have a bright,
  strongly contrasted band in the top 64 rows that has not been identified.
  Below those rows, InLens at 32 apart: 113 of 366 pairs more than 1 % worse,
  median +0.65 %, worst +2.0 %; ESB 48, worst +1.5 %; at 16 apart 5 and 7
  pairs, worst +1.3 %. So "never worse than the reference" does not hold at
  32 apart on this stack. Open. Both output stacks were judged fine by eye
  (2026-10-13).
- At 1 nm the bands of the sample do not agree on a steady Y shift either: the
  left-over Y motion per slice changes steadily from the low-Y to the high-Y
  side of the image (about -0.2 to +0.2 px per slice on stack A and stack C, +0.04 to
  +0.33 in the last quarter of stack B). Not understood. Open.
- Band correction (step 10): on the two 5 nm stacks it removes most of the
  slice-to-slice movement of image regions against each other (pairs with an
  interior region more than 0.5 px off in Y: 326 to 1 and 286 to 3) and no
  neighbour pair below the top 128 rows stays more than 1 % worse than the
  reference. On stack A at 1 nm it changes little (neighbour error -0.06 % in the
  median) and makes no pair more than 0.3 % worse. It cannot correct Y
  differences between the left and the right of one row.
- Lower error measures local image agreement, not anatomical correctness.
- Depth of the slices (2026-10-13). An earlier version used one
  likeness-to-distance rule for a whole stack; on stack A it squeezed the first
  quarter, where the sample is 1.3 to 1.4 times coarser (seen by eye and
  measured). The present, locally measured ruler removed that, and the volume
  was judged by eye to be much better. The recorded Z of the file names is not
  used; compared afterwards, per 80 slices: correlation +0.97 on stack B and +0.93
  on stack C, with slice depths within 16 and 12 steps over the whole stacks; +0.66
  on stack D (within 4 steps; the recorded steps are almost even
  there). On stack A it is -0.68: the recorded Z swings between 0.3 and 2.1 nm per
  step with a period of about 640 slices, a volume spaced by it is visibly
  wrong, and it is not taken as the truth there. At the start of stack E two slices with collapsed contrast used to be
  read as a gap of about 80 steps where the record has about 20 (13 suspect
  steps); with damaged slices left out (2026-10-13) no step is suspect, the
  thickest is 3.4 nominal steps (record 2.3), the correlation with the record
  per 80 slices goes from +0.84 to +0.91 and the largest depth difference from
  57 to 25 steps. On stack A, stack C and stack B the rule finds 1 or 2 slices each (stack B's
  slice 406 among them) and changes no step by more than 0.1 nominal steps; on stack D it finds
  1 slice and changes no step by more than 0.2 (depth by 0.7 steps).
  Over the rest of stack E the estimate still swings more than the
  record. Not established: the cause of pairs at different separations
  disagreeing by 10 to 20 % in some stretches of stack A; whether the stretches of
  stack A around depths 1000 and 1600 nm are slightly squeezed (a 15 % change
  there could not be seen); accuracy at 5 nm in general.

## Speed of the 2026-10-13 code against the code before it

Weak bands (little picture, or a match with two near-equal peaks) are unstable:
a change of 0.001 px in a whole-image match can move such a band's match by a
pixel or more, and the band correction carries part of that into the row
fields. Against the previous code the row fields therefore differ by up to
0.25 px (typically 0.02 px for the worst row of a slice, 128 slices of stack A),
while slice offsets differ by less than 0.001 px. Scored on every valid pixel
against the previous code on all six stacks (2026-10-13), separations 1, 4, 16
and 32, both channels: no pair differs by more than 1%; the largest loss is
0.14% and the largest gain 0.45% (both stack E), medians 0.000%.

Measured on a host with eight A100 GPUs, from raw TIFFs to verified export, with the
worker count the runner chooses:

| Stack | Slices | Size (px) | Workers | Time |
|---|---|---|---|---|
| A, whole (1 nm) | 2,563 | 2000×4064 | 96 | 14.9 min |
| B (1 nm) | 1,865 | 1688×6056 | 80 | 12.8 min |
| A, first range (1 nm) | 854 | 2000×4064 | 96 | 6.4 min |
| C (1 nm) | 769 | 1480×6224 | 88 | 5.5 min |
| D (5 nm) | 696 | 915×4730 | 96 | 3.8 min |
| E (5 nm) | 700 | 898×3950 | 96 | 3.0 min |

The whole of stack A took an estimated 85 minutes before that work (32
workers). Of its 14.9 minutes the deformation fits take 6.9 (the GPUs are the
limit: the error measurement of the screening), the band correction 2.3, the
settling 1.4, rigid selection 1.0, band shifts and distant matches 1.4, export
0.6; about 50 s pass before the first fit result (process start-up).

## Option checks

- One detector (stack H, 2026-10-27): InLens alone corrected 55 deformed slices
  against 48 with both detectors, in 174 s against 202 s.
- Options left at their defaults change nothing (stack H, 2026-10-27):
  identical `geometry.json`, `rigid.json`, `bands.json`, `decisions.csv` and
  depths, and all 1,860 output TIFFs pixel for pixel.
- Lean removal, measured on round virus particles (2026-10-29): in stack C the
  alignment as it is kept them upright and lean removal sheared them by about
  0.2 px/slice; in another 5 nm stack (2,132 viruses) the alignment left them
  leaning by 0.03–0.08 px/slice and lean removal by 0.09–0.13 px/slice the
  other way; in several other 5 nm stacks lean removal looked clearly better by
  eye.
- The Align page's earlier "Rigid XY shifts" option was removed on 2026-10-29;
  the page runs this alignment only.
