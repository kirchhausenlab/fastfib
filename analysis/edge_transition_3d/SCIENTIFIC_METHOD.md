# Edge-transition analysis: scientific method, 2D port, and 3D extension

## Scope and provenance

This document describes three related, but not identical, methods:

1. the original 2D **Edge Transition Analysis** implemented in the
   [`fibsem-fiji`](https://github.com/davidshtengel/fibsem-fiji) Fiji/ImageJ
   plugin;
2. our standalone Python 2D implementation in
   [`../edge_transition/edge_transition.py`](../edge_transition/edge_transition.py),
   including its multi-plane and paired-dataset extensions; and
3. our sampled, isotropic 3D implementation in
   [`edge_transition_3d.py`](edge_transition_3d.py).

The 2D numerical port targets `fibsem-fiji` release `v1.6.1`, commit
[`7e4d9e45afe3922acab487dfdd4ae78e8dae202f`](https://github.com/davidshtengel/fibsem-fiji/tree/7e4d9e45afe3922acab487dfdd4ae78e8dae202f).
The associated methods paper is the preprint [*Image Analysis Tools for
Electron Microscopy*](https://doi.org/10.64898/2026.03.11.711125) by Shtengel
et al. The Java source, especially
[`EdgeTransitionAnalyzer.java`](https://github.com/davidshtengel/fibsem-fiji/blob/7e4d9e45afe3922acab487dfdd4ae78e8dae202f/src/main/java/com/shtengel/fib_sem/core/EdgeTransitionAnalyzer.java),
is the behavioral reference for our 2D port.

There are two small but scientifically relevant differences between the paper's
high-level prose and the executable Java code. The paper describes
nearest-neighbor profile interpolation and compares a trace with the extrema of
the entire image. The pinned Java implementation actually uses **bilinear**
interpolation and computes intensity-quantile criteria from a **local square
subset around each candidate**. Our 2D port follows the executable Java code.

The 3D method is a new extension. There is no upstream Fiji 3D implementation
against which it can be claimed to be numerically or experimentally equivalent.

## 1. What the measured number means

An ideal boundary between two uniform materials would be a discontinuous step
in intensity. A real imaging system, finite sampling, noise, specimen physics,
and any subsequent processing turn that step into a gradual edge-spread
function. The method samples an intensity profile normal to a candidate edge
and reports the distance over which the profile rises from a lower fractional
level to an upper fractional level.

Let $m$ and $M$ be locally estimated low- and high-intensity plateaus. For a
profile $P(s)$ sampled as a function of distance $s$ along the edge normal, its
local contrast-normalized value is

$$
u(s) = \frac{P(s)-m}{M-m}.
$$

For fractional bounds $a<b$, the transition levels are

$$
T_a = m + a(M-m), \qquad T_b = m + b(M-m),
$$

and the reported width is

$$
w_{a,b} = \left|s_b-s_a\right|,
$$

where $s_a$ and $s_b$ are linearly interpolated crossing positions. The
defaults are $a=0.37$ and $b=0.63$. The associated paper identifies the
37--63% distance as a metric commonly used for SEM resolution. Another FIB-SEM
study describes it as the value used in Zeiss resolution estimation
([Xu et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC9004664/)).

For the same type of specimen boundary and acquisition, a smaller transition
width means a sharper recorded edge. It is safer to call this an **apparent
edge-transition width** or **image-sharpness metric** than to treat it as a
universal optical resolution. It includes contributions from at least:

- the microscope point-spread function and sampling;
- the physical thickness, orientation, curvature, and composition of the
  specimen boundary;
- shot noise and detector behavior;
- registration, interpolation, denoising, deconvolution, and other processing;
- the algorithm's edge-selection and validity filters.

As a useful model calculation, suppose an infinitely sharp step is blurred only
by a one-dimensional Gaussian point-spread function with standard deviation
$\sigma$. Its normalized edge-spread function is the normal cumulative
distribution $\Phi(s/\sigma)$, so

$$
w_{a,b} = \sigma\left[\Phi^{-1}(b)-\Phi^{-1}(a)\right].
$$

For 37--63%, $w_{37,63}=0.6637067\,\sigma$. Under this restrictive model only,
the Gaussian PSF full width at half maximum would be approximately
$3.548\,w_{37,63}$. The implemented algorithm does not fit this Gaussian model
and does not apply that conversion.

Because the levels are defined relative to $m$ and $M$, the width is ideally
unchanged by a positive affine intensity transformation $I'=cI+d$, $c>0$.
Noise, quantization, clipping, nonlinear transforms, and the selection criteria
can nevertheless change both which edges survive and their measured widths.

## 2. Original Fiji 2D algorithm

### 2.1 Parameters

The important upstream defaults are:

| Parameter | Default | Scientific role |
|---|---:|---|
| Lower and upper bounds | 0.37, 0.63 | Fractional levels defining the measured width |
| Pixel size | supplied by metadata/user | Converts pixels to nanometres; it does not alter selection or fitting |
| Subset size | 25 px | Side length of the local square used for intensity quantiles |
| Section length | 25 px | Number of samples in the normal intensity profile |
| Min/max aperture | 5 px | Nominal support used to average the low and high profile plateaus |
| Gradient threshold | 0.005 | Upper-tail fraction used to retain strong gradients |
| Minimum/maximum criteria | 0.15, 0.15 | Local lower- and upper-intensity quantiles that a profile must reach |
| Neighbor exclusion radius | 10 px | Minimum spacing imposed between selected edge centers |
| Center exclusion | off | Optionally removes a circular center mark found in some EM images |
| Transition limits | 0.5, 10 px | Reject widths outside the configured interval |

The active rectangular ROI, if any, is cropped first. Intensities are converted
to single-precision floating point for the gradient and histogram stages.

### 2.2 Gradient map and global candidate threshold

For a 2D image $I(y,x)$, the code uses unsmoothed central finite differences:

$$
g_x(y,x)=\frac{I(y,x+1)-I(y,x-1)}{2}, \qquad
g_y(y,x)=\frac{I(y+1,x)-I(y-1,x)}{2},
$$

$$
G(y,x)=\sqrt{g_x(y,x)^2+g_y(y,x)^2}.
$$

The one-pixel image border is left at zero. No gradient normalization by local
intensity is used in this analyzer.

The absolute gradient cutoff is obtained from a 256-bin histogram of $G$ over
the ROI. For values $v_i$, minimum $v_{\min}$, maximum $v_{\max}$, and $B=256$
bins, the implementation assigns

$$
b(v_i)=\operatorname{clip}\left(
\left\lfloor B\frac{v_i-v_{\min}}{v_{\max}-v_{\min}}\right\rfloor,
0,B-1\right)
$$

and forms the empirical histogram CDF $F(k)$. If the configured upper-tail
fraction is $p_g$, it chooses the center of the first bin satisfying

$$
F(k) \ge 1-p_g.
$$

With the default $p_g=0.005$, candidates are approximately the strongest 0.5%
of gradients. The fraction is not exact because the cutoff is quantized into
256 bins, all values in a cutoff bin tie, and the final test is strictly
$G>T_g$ rather than $G\ge T_g$. The shared upstream threshold utility is also
given a lower fraction of 0.005, but Edge Transition Analysis uses only its
returned upper cutoff.

Candidate centers are restricted to pixels at least
$\lfloor S/2\rfloor$ from the ROI boundary, where $S$ is the subset size. This
ensures that the default local square and profile have context.

### 2.3 Gradient-ranked spatial thinning

Candidates are stable-sorted by decreasing $G$. Equal-gradient candidates
retain their original row-major order. The optional center-mark exclusion is
then applied.

The remaining list undergoes greedy spatial thinning:

1. accept the strongest remaining candidate;
2. suppress every later candidate at Euclidean distance $\le r$ from it;
3. repeat in gradient order.

This is related to non-maximum suppression, but it is not a conventional local
maximum filter. It operates on the full sorted list and guarantees a sparse set
whose accepted centers are separated by more than the exclusion radius. The
result depends on the stable tie order.

### 2.4 Local transition direction

At each accepted center $(x_c,y_c)$, the raw gradient components are averaged
over a $7\times7$ window:

$$
\bar{\mathbf g}=
\left(\overline{g_x},\overline{g_y}\right), \qquad
\mathbf n=\frac{\bar{\mathbf g}}{\|\bar{\mathbf g}\|}.
$$

The center itself is not moved. The averaging makes the direction less
sensitive to pixel-scale noise. Since a gradient points toward increasing
intensity, $\mathbf n$ normally orients the profile from the darker side toward
the brighter side. A near-zero averaged gradient is rejected.

### 2.5 Local intensity criteria

A square $S\times S$ intensity subset is extracted around the center. A
separate 256-bin histogram is calculated for this subset. With the default
minimum and maximum criteria $p_{\min}=p_{\max}=0.15$, the code obtains
approximately the 15th and 85th percentile intensities:

$$
Q_{\mathrm{low}}=Q(p_{\min}), \qquad
Q_{\mathrm{high}}=Q(1-p_{\max}),
$$

where each quantile is represented by the center of the first histogram bin
whose CDF reaches the requested probability.

These are not the plateaus used directly in the transition calculation. They
are acceptance criteria: the measured low plateau must be no higher than
$Q_{\mathrm{low}}$, and the high plateau must be no lower than
$Q_{\mathrm{high}}$. This rejects profiles that do not span most of the local
contrast range, as often occurs at weak features, texture, junctions, crowded
structures, or noisy gradient peaks.

### 2.6 Subpixel normal profile

For a section length $L$, the exact upstream distance coordinates are

$$
d_i=-\left\lfloor\frac{L}{2}\right\rfloor+1+i,
\qquad i=0,\ldots,L-1.
$$

With $L=25$, this is $-11,-10,\ldots,13$. Samples are taken at

$$
(x_i,y_i)=(x_c,y_c)+d_i\mathbf n
$$

using bilinear interpolation. The algorithmic center index is

$$
j_c=\left\lfloor\frac{L-1}{2}\right\rfloor.
$$

For the default $L=25$, $j_c=12$ corresponds to $d=+1$, while $d=0$ is at
index 11. Thus the stored coordinate vector and the split used for the
low/high searches are intentionally asymmetric by one sample. Our port retains
this behavior because recentering it changes the numeric result.

The minimum is sought over indices $0,\ldots,j_c$ and the maximum over
$j_c,\ldots,L-1$. Around each extremum, the code averages a small aperture to
reduce noise. If the nominal aperture is $A$ and
$h=\lfloor A/2\rfloor$, the implementation averages $2h$ samples, with indices
starting at `extremum - h + 1`. Consequently, the default odd aperture $A=5$
actually averages four samples and is shifted by one sample toward the positive
profile direction. Boundary windows are shifted inward. This indexing is also
preserved exactly in the Python 2D port and conceptually in the 3D extension.

Call the resulting means $m$ and $M$. A profile is rejected unless

$$
m\le Q_{\mathrm{low}} \quad\text{and}\quad
M\ge Q_{\mathrm{high}}.
$$

### 2.7 Crossing interpolation and width filtering

The lower and upper transition intensities are

$$
T_a=m+a(M-m), \qquad T_b=m+b(M-m).
$$

Starting at $j_c$, the algorithm searches forward for the first sample at or
above $T_b$, and backward for the first sample at or below $T_a$. A crossing
that reaches the terminal profile sample is rejected because it lacks the
required interior bracket. For adjacent samples $(d_0,P_0)$ and $(d_1,P_1)$
that bracket a threshold $T$, the subpixel position is

$$
s_T=d_0+(T-P_0)\frac{d_1-d_0}{P_1-P_0}.
$$

The accepted transition width is $|s_{T_b}-s_{T_a}|$, provided it lies within
the configured low and high limits. The core uses additive/bitwise-compatible
failure codes: 1 for the low-intensity criterion, 2 for the high-intensity
criterion, 4 for a missing crossing or a width below the low limit, 8 for a
width above the high limit, and 16 for a non-finite width.

### 2.8 Population summaries and directional ellipse

Each valid edge contributes one width, coordinate, unit direction, and raw
interpolated profile. The Fiji plugin reports the arithmetic mean, minimum,
maximum, and sample standard deviation

$$
s_w=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N}(w_i-\bar w)^2}.
$$

It also maps each measurement into a directional vector

$$
\mathbf t_i=w_i(n_{x,i},n_{y,i})
$$

and fits the polar radius of a centered ellipse,

$$
r(\theta)=\left[
\left(\frac{\cos(\theta-\phi)}{A}\right)^2+
\left(\frac{\sin(\theta-\phi)}{B}\right)^2
\right]^{-1/2}, \qquad A\ge B.
$$

The reported ellipticity is

$$
e=1-\frac{B}{A}.
$$

A circular distribution gives $e=0$; larger values indicate directional
variation in apparent transition width. This can reveal astigmatism or other
directional blur, but it can also reflect anisotropic specimen structure,
unequal direction sampling, or selection effects. It is not, by itself, an
instrument-only measurement.

### 2.9 Scientific assumptions of the original method

The estimator works best when a selected profile contains one isolated,
approximately monotonic transition between two locally homogeneous phases. Its
main assumptions and consequences are:

- the local averaged gradient is a good estimate of the edge normal;
- the edge is sufficiently straight over the direction-averaging window;
- the profile is long enough to include both plateaus but short enough to avoid
  unrelated neighboring structures;
- the local square contains representative low- and high-intensity material;
- the strongest-gradient and validity filters define a selected population,
  not an unbiased random sample of all physical boundaries;
- the low/high width limits censor the reported distribution;
- adjacent accepted edges and edges from the same image are generally not
  statistically independent biological replicates.

The method is therefore particularly useful for controlled, like-for-like
comparisons and instrument/sample quality monitoring. Absolute interpretation
requires a suitable sharp-edge specimen and a stated resolution convention.

## 3. Changes in our standalone 2D version

### 3.1 Numerical core: intentionally preserved

Our Python core is a behavioral port, not a redesign. It preserves the
following features of the pinned Java implementation:

- float32 central-difference gradients and magnitude arithmetic;
- the 256-bin CDF threshold construction and strict candidate comparison;
- stable descending gradient order;
- optional center exclusion;
- greedy circular neighbor exclusion;
- $7\times7$ gradient averaging;
- local square quantile criteria;
- bilinear normal profiles;
- the original distance, center, and aperture indexing conventions;
- linear 37--63% crossing interpolation and width limits;
- sample-standard-deviation convention; and
- the same directional ellipse model, analytic Jacobian, initial guess, and
  optimizer limits, within expected solver-level floating-point differences.

Regression values for positions, directions, profiles, widths, statistics, and
the ellipse were generated with the released `v1.6.1` JAR and are checked by
[`../edge_transition/test_edge_transition.py`](../edge_transition/test_edge_transition.py).

Several optimizations do not change the intended science. NumPy evaluates
array operations in bulk; a spatial hash replaces the Java implementation's
quadratic neighbor search while retaining its accepted order; and independent
planes can run in separate worker processes. Completed workers are restored to
input order, so process scheduling does not reorder the pooled rows.

### 3.2 From one active image to a batch of independent planes

Fiji analyzes one active 2D image or ROI. Our script discovers `.tif` and
`.tiff` files, optionally selects TIFF pages, and analyzes each selected plane
independently. Importantly, it does **not** treat adjacent planes as a 3D image:

- each plane gets its own gradient map and absolute gradient threshold;
- edge selection and circular neighbor exclusion restart on every plane;
- every profile remains entirely in that XY plane; and
- only the valid result rows are concatenated afterward.

If plane $k$ contributes $N_k$ valid edges, the pooled mean is

$$
\bar w_{\mathrm{pool}}=
\frac{\sum_k\sum_{i=1}^{N_k}w_{ki}}{\sum_k N_k}.
$$

Thus every accepted transition receives equal weight. Planes do not receive
equal weight: a plane with more accepted edges contributes more to the result.
The pooled histogram and standard deviation describe the edge population, not
between-plane or between-volume biological uncertainty.

The pooled 2D directional ellipse is also fit to every accepted edge from every
plane. It is a summary of that pooled, selected population.

### 3.3 Primary and secondary datasets

The major scientific addition to the 2D workflow is paired comparison of one
primary dataset with optional secondary datasets, such as other detectors,
denoised data, or deblurred data.

All folders are first required to have the same exact TIFF filenames and the
same selected page shapes. Spatial registration is assumed; the script does
not estimate or correct it. For each plane:

1. detect, thin, direct, and validate edges in the primary image exactly as
   above;
2. for every primary-valid edge, reuse its exact $(x,y)$ coordinate and primary
   unit direction in each secondary image;
3. do not calculate a secondary gradient threshold, detect secondary edges,
   perform secondary neighbor exclusion, or recompute the direction;
4. recalculate the local intensity quantiles, profile, plateaus, crossings, and
   width from each secondary's own intensities; and
5. retain only the references that pass in the primary and in every secondary.

If $V_{d,i}$ is the validity indicator for reference edge $i$ in dataset $d$,
the common selection is

$$
C_i=V_{\mathrm{primary},i}\prod_{d\in\mathrm{secondary}}V_{d,i}.
$$

Since the secondary stage starts from primary-valid references,
$V_{\mathrm{primary},i}=1$ for that working set. The same final mask $C_i$ is
then applied to every dataset. Consequently, all final datasets have identical
reference indices, coordinates, directions, plane mapping, and row order;
only their intensities and measured widths differ.

This is a **paired complete-case analysis**. Its key advantage is that a
difference between histograms cannot be explained merely by each dataset
choosing different physical edges. It also permits per-edge paired differences,
for example

$$
\Delta w_i=w_{\mathrm{secondary},i}-w_{\mathrm{primary},i}.
$$

The tradeoff is conditioning bias: a difficult edge that fails in any one
dataset is removed from all datasets. A weak secondary can therefore shrink
the common set and bias it toward high-contrast, isolated, easily measured
edges. The common retention fraction and individual secondary failure counts
must be examined alongside the width distributions.

The primary direction is reused without testing contrast polarity. A secondary
with inverted contrast will generally violate the low-to-high search assumption
and fail or yield unsuitable measurements. The current workflow assumes that
all datasets have compatible contrast polarity.

### 3.4 Output and presentation changes

The Python workflow stores all accepted numeric profiles and widths in NPZ
files, adds per-plane traceability and QC, and produces combined plots. The
aggregate profile plot shows mean, median, and percentile bands instead of
drawing every individual trace. The histogram and plotting choices are
presentation layers; they do not change the transition estimator.

`MAX_PLANES` is applied only after full dataset validation. Parallelism,
compressed output, and suppression of a giant row-wise CSV are engineering
changes rather than changes to the scientific population.

## 4. Changes in the sampled isotropic 3D version

### 4.1 New scientific object: a scalar volume

In 3D, a folder represents one scalar volume $I(z,y,x)$ rather than unrelated
2D images. Each TIFF is one XY plane, and lexical filename order defines Z.
Primary and secondary folders must have identical filenames and plane shapes
and must already be registered.

Only isotropic cubic voxels are supported. If the voxel pitch is $q$ nm in X,
Y, and Z, then

$$
w_{\mathrm{nm}}=q\,w_{\mathrm{voxels}}.
$$

Using anisotropic data without first putting it on an isotropic physical grid
would distort both the normal vector and distance. The code intentionally has
no anisotropic-spacing correction.

### 4.2 ROI-conditioned random crop sampling

The target volumes can be far larger than memory. The method therefore analyzes
random crops inside a user-defined sampling ROI
`(x, y, z, width, height, depth)`. Crop origins are random over all integer
origins for which the full outer crop fits inside that ROI. Origins are unique
and reproducible for a fixed random seed.

The production layout is a $192^3$ outer crop with an accepted central
$128^3$ core. This gives a 32-voxel contextual halo on every face. The halo
supports gradient calculation, local intensity cubes, normal averaging,
spherical exclusion, and complete profiles without accepting centers whose
measurements are boundary-truncated.

Candidate selection is deliberately run in a safe region of the **outer** crop
before centers are restricted to the core. Thus a strong candidate in the halo
can suppress a weaker nearby core candidate, avoiding an artificial pile-up of
selected centers at the core boundary.

The resulting population is conditional on the chosen ROI and random crop
manifest. It is not an exhaustive statement about the entire volume. Different
crops have independent gradient thresholds and independent neighbor exclusion.
Random crops can overlap, and an overlapping physical edge can therefore be
measured more than once. Exact origins are saved in `crop_manifest.csv`, but no
global cross-crop deduplication is performed.

Crop sampling uses deterministic rejection sampling for an exceptional case in
the primary volume. If any selected core candidate has a non-finite or smaller
than $10^{-6}$ averaged-gradient norm, that candidate has no defensible normal
direction, so the complete outer crop is rejected before profile sampling. The
next unique origin from the same seeded random sequence is proposed, and this
continues until the requested number of crops has been accepted. Consequently,
the accepted population is also conditional on having no selected candidate
with an undefined averaged-gradient direction. `crop_manifest.csv` contains the
accepted crops, while `crop_attempts.csv` records every accepted and rejected
proposal, its reason, and its replacement lineage.

### 4.3 True 3D gradient and spherical thinning

The 3D central differences are

$$
g_x=\frac{I(z,y,x+1)-I(z,y,x-1)}{2},
$$

$$
g_y=\frac{I(z,y+1,x)-I(z,y-1,x)}{2},
$$

$$
g_z=\frac{I(z+1,y,x)-I(z-1,y,x)}{2},
$$

with magnitude

$$
G=\sqrt{g_x^2+g_y^2+g_z^2}.
$$

One 256-bin upper-CDF gradient threshold is calculated per outer crop. Above-
threshold voxels are stable-sorted by decreasing $G$. Greedy exclusion now uses
a Euclidean sphere:

$$
(x_i-x_j)^2+(y_i-y_j)^2+(z_i-z_j)^2 \le r^2.
$$

This produces sparse sample points on 3D intensity-boundary surfaces. It does
not segment complete surfaces, label objects, estimate curvature, or build a
mesh. It is a measurement-point sampler.

The optional 2D center-mark exclusion was omitted. It was specific to artifacts
in the center of some 2D microscope images and has no general volumetric
analogue in this first version.

### 4.4 3D surface normal

At every selected center, each gradient component is averaged over a default
$7\times7\times7$ cube:

$$
\bar{\mathbf g}=
\left(\overline{g_x},\overline{g_y},\overline{g_z}\right), \qquad
\mathbf n=\frac{\bar{\mathbf g}}{\|\bar{\mathbf g}\|}.
$$

The resulting $(n_x,n_y,n_z)$ is an estimate of the normal to the local 3D
isointensity surface. This is the central scientific distinction from running
the 2D method plane by plane. A 2D XY gradient sees only the projection of a
boundary's normal into the plane; the 3D gradient includes its Z component and
samples along the full normal.

Changing a $7\times7$ square to a $7^3$ cube is not neutral: the direction is
averaged over 343 voxels rather than 49 pixels. It is generally more stable to
voxel noise but can smooth direction changes across small, highly curved, or
closely packed structures.

### 4.5 Cubic local contrast and trilinear profile

The local intensity criteria are extended from a $25\times25$ square to a
$25^3$ cube. The 15th- and 85th-percentile-like histogram thresholds are
therefore based on the local 3D mixture of low and high material. This can
accept or reject a center differently from any single 2D slice.

The profile is sampled at

$$
\mathbf x_i=(x_c,y_c,z_c)+d_i\mathbf n
$$

using trilinear interpolation. If
$\delta_x,\delta_y,\delta_z$ are the fractional coordinates inside the
containing voxel cell, the sampled value is the weighted sum of its eight
corners:

$$
P_i=\sum_{a,b,c\in\{0,1\}}
I(z_0+c,y_0+b,x_0+a)
w_x(a)w_y(b)w_z(c),
$$

where $w_x(0)=1-\delta_x$, $w_x(1)=\delta_x$, and analogously for Y and Z.

After the profile is sampled, the 3D method retains the original-style
one-dimensional estimator: the same distance-axis offset, low-side minimum,
high-side maximum, aperture convention, local contrast tests, linear crossing
interpolation, 37--63% bounds, and width limits. Thus the measurement remains a
one-dimensional edge-spread width, but its center and direction are obtained
from a true 3D neighborhood.

### 4.6 Secondary volumes and the common 3D edge set

The paired-dataset principle from our 2D workflow is carried into 3D:

1. detect and validate reference edges only in each primary crop;
2. reuse each exact primary $(x,y,z)$ center and $(n_x,n_y,n_z)$ normal in every
   registered secondary crop;
3. recompute each secondary's own local cubic quantiles, trilinear profile,
   plateaus, crossings, and width; and
4. retain an edge in every final dataset only if it is valid in the primary and
   in every secondary.

The final primary and secondary arrays therefore describe exactly the same
edge identities in the same order. This is essential when comparing detector,
denoising, or deblurring variants because a per-edge paired difference can be
calculated directly. The same complete-case selection bias described for 2D
still applies, and potentially more strongly because every local criterion now
uses a $25^3$ neighborhood.

### 4.7 Pooling and absent anisotropy fit

Valid common edges from all crops are concatenated with one vote per accepted
edge. Crops are not first reduced to equally weighted means. Overlap can give a
physical region additional weight, and nearby edges within one crop remain
correlated despite spherical exclusion.

The first 3D version intentionally does not fit a directional ellipsoid or
report anisotropic resolution. The isotropic voxel assumption makes distances
geometrically meaningful, but it does not imply that measured widths are
direction-independent. Normals are saved, so directional stratification could
be performed later, but it is not part of the implemented estimator.

### 4.8 Performance changes that preserve the intended method

The full volume is never assembled. Each worker reads one crop, performs the
primary detection, measures all secondary crops at the fixed geometry, forms
the common mask, and returns compact results. The implementation uses:

- direct memory-mapped reads of requested XY regions for compatible TIFFs;
- one process per crop, with result order restored to manifest order;
- vectorized gradient, interpolation, crossing, and validity calculations;
- bounded batches for $25^3$ local histograms; and
- a 3D spatial hash for spherical exclusion rather than all-pairs comparisons.

These choices change runtime and memory use, not the conceptual estimator.
Unlike the 2D port, however, the 3D code is not intended to reproduce a Java
reference bit for bit. It combines float32 image/gradient operations with
float64 normal averaging, interpolation, and transition calculations.

Synthetic tests verify the X/Y/Z central differences, recovery of an oblique
surface normal and width, identical fixed-geometry measurement on an identical
volume, common-set behavior, deterministic crop sampling, and sequential versus
parallel reproducibility. These are implementation checks, not an experimental
validation that the 3D width equals an independently calibrated microscope
resolution.

## 5. Method comparison at a glance

| Feature | Upstream Fiji 2D | Our standalone 2D | Our sampled 3D |
|---|---|---|---|
| Scientific domain | One 2D image/ROI | Independent 2D planes | One isotropic 3D volume |
| Gradient | $(g_x,g_y)$ | Same | $(g_x,g_y,g_z)$ |
| Gradient threshold | Per active image/ROI | Per plane | Per $192^3$ outer crop |
| Spatial thinning | Circular, 2D | Same accepted order | Spherical, 3D |
| Direction average | $7\times7$ | Same | $7^3$ |
| Local intensity context | $25\times25$ | Same | $25^3$ |
| Profile interpolation | Bilinear in Java | Bilinear | Trilinear |
| Width estimator | Original 1D 37--63% | Numerically faithful | Original-style 1D estimator along a 3D normal |
| Dataset population | One selected image | Pooled edges across planes | Pooled edges across sampled cores |
| Secondary datasets | None | Fixed primary geometry; common-valid set | Fixed primary 3D geometry; common-valid set |
| Directional model | Centered ellipse | Pooled centered ellipse | None |
| Exhaustive within input | Yes, subject to thresholding | Yes for selected planes/ROI | No; conditional random crop sample |
| Upstream parity claim | Reference | Yes for the core behavior | No; new extension |

## 6. Scientific interpretation and recommended reporting

For a defensible comparison, report at least:

- whether the 2D or 3D method was used;
- pixel/voxel size and confirmation of isotropic voxels for 3D;
- all transition, gradient, local-criterion, aperture, profile, and exclusion
  parameters;
- ROI and, for 3D, crop size, core size, number of crops, and random seed;
- primary-valid count, each secondary's individual-valid count, common-valid
  count, and common retention fraction;
- the distribution of widths, not only the mean;
- whether multiple planes/crops come from the same biological volume; and
- any denoising, deconvolution, interpolation, registration, or contrast
  transformation applied before analysis.

The following cautions are especially important:

1. **Do not treat thousands of edges from one volume as thousands of biological
   replicates.** They are correlated descriptive measurements. Replicate-level
   inference requires independent volumes or specimens and a hierarchical or
   replicate-level analysis.
2. **Do not compare 2D and 3D widths as if only the implementation language
   changed.** The direction, local context, threshold unit, exclusion geometry,
   and sampled population are different.
3. **Inspect retention.** A sharper-looking common histogram can arise partly
   because difficult edges were removed by the complete-case rule.
4. **Inspect crop dependence.** In 3D, repeat with additional seeds or more
   non-overlapping coverage when sampling uncertainty matters.
5. **Keep the sampling ROI scientifically defined.** The result describes that
   region; changing the ROI can change both structural composition and apparent
   sharpness.
6. **Treat deconvolved or denoised widths as image-domain results.** A smaller
   apparent transition width does not alone establish faithful recovery of
   ground-truth structure; hallucination, ringing, and correlated noise require
   separate evaluation.

## 7. Numeric outputs relevant to the science

For both implementations, `combined_analysis_arrays.npz` contains the raw
accepted transition widths and profiles from which plots and summaries can be
recomputed. In 3D, the main arrays include:

- `transition_distances_voxels` and `transition_distances_nm`;
- `x_global`, `y_global`, and `z_global`;
- `normal_x`, `normal_y`, and `normal_z`;
- `intensity_profiles` and their distance axes; and
- `primary_reference_index`, which is identical across paired datasets.

`common_edge_selection.npz` is the audit trail before the final intersection.
It contains primary-valid candidate geometry, each secondary's individual
validity and failure flags, and the common mask. The combined histogram PNG is
only a rendering of the raw width array; histogram binning is not part of the
edge-transition measurement itself.

## References

- Shtengel, D. H., Shtengel, G., Xu, C. S., and Hess, H. F. [*Image Analysis
  Tools for Electron Microscopy*](https://doi.org/10.64898/2026.03.11.711125),
  bioRxiv preprint (2026).
- Shtengel, D. H. et al.
  [`fibsem-fiji` v1.6.1 source](https://github.com/davidshtengel/fibsem-fiji/tree/7e4d9e45afe3922acab487dfdd4ae78e8dae202f),
  BSD 3-Clause License.
- Xu, C. S. et al. [*An open-access volume electron microscopy atlas of whole
  cells and tissues*](https://pmc.ncbi.nlm.nih.gov/articles/PMC9004664/),
  *Nature* (2021); includes 37--63% transition analysis in FIB-SEM volumes.
- Postek, M. T. and Vladár, A. E. [*Image sharpness measurement in scanning
  electron microscopy---part I*](https://doi.org/10.1002/sca.1998.4950200101),
  *Scanning* 20, 1--9 (1998).
