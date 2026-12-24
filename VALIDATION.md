# PortraitLab 0.5.1 validation — 21 October 2026

Validated on this Windows machine with Python 3.12.14, PySide6 Essentials 6.12.0,
NumPy 2.5.4, Pillow 13.0.0, OpenCV headless 4.14.0.94, and ONNX Runtime 1.31.0.

- 112 automated tests pass: image invariants, protected regions, exposure,
  EXIF orientation, sRGB export, neural input/blend-map contract and cache,
  source-file protection, corrupt-file handling, presets, stale previews,
  semantic matte contracts, reference-profile bounds, and color edge protection.
- New coverage checks local skin-light limits and shadow correction, continuous
  brush coverage, resolution-independent coordinates, per-photo storage, batch
  isolation, export locking, and rejection of stale masks after source changes.
- The new project has its own app-local Python environment and package install;
  the launcher no longer depends on the original project runtime.
- Actual ONNX inference succeeds on the ModelScope demonstration portrait.
  Neural processing and source protection were checked with real model weights,
  not only mocked sessions.
- Desktop UI flow passes: import, neutral identity, neural preset, rapid slider
  changes, full-resolution PNG export (627 × 941), embedded sRGB profile,
  preset roundtrip, two-image JPEG export with duplicate names, and protection
  against exporting over an open original.
- UI was rendered and visually inspected. Explicit Windows font registration
  covers Thai text in restricted Qt environments.
- Closing the window while work is active finishes the current task safely.
- The Windows launcher passes its runtime check.

The sample portrait was used only for internal validation and is not included
in the distributed app. Source:
https://modelscope.oss-cn-beijing.aliyuncs.com/demo/skin-retouching/skin_retouching_examples_1.jpg

## Local reference calibration

All 53 user-provided Before/After pairs were inspected locally. Dimensions and
ICC profiles were checked; global framing was checked using feature alignment.
The source files were read only and were not uploaded.

The skin-tone profile uses 40 fitting pairs and 13 reserved pairs grouped by
camera/time bursts. Its tone-only low-frequency validation mean skin DeltaE76
changed from 2.490 to 1.832, improving 9 of 13 pairs. Pairs 7–10 were already
lightly edited and worsen slightly at full profile strength. These statistics
evaluate the Lab tone profile, not the entire neural pipeline or texture quality.
This is style calibration, not training a new neural network.

Actual full-resolution rendering was checked on user pairs 1, 5, 28 and 47:
YuNet found one face in each, including the oblique face missed by the first
prototype. Output dimensions are 1600 × 2400. Pixels with zero skin coverage
remain exactly original before JPEG encoding when global controls are neutral.
The comparisons were visually inspected. Some detached hands/legs are missed
by the matte, and darker photographs need individual exposure adjustment.

The application package contains models and calibration numbers, without user
reference photographs. Comparison images are delivered separately.

This validates prototype operation and a first style match. It does not establish
Evoto-equivalent retouching quality or performance on new shooting sessions.
Neural processing uses the CPU; dedicated neural blemish inpainting and GPU
acceleration remain outside this version.

In v0.3, full-size manual light/shadow adjustments were checked against user
pairs 5 and 28. These are example per-photo adjustments, not new automatic
preset defaults or an independent validation of a fitted model. Brush correction
and undo were exercised in the desktop UI, including filling a missed hand.
The actual Windows UI exported a full-resolution 1600 × 2400 PNG with its manual
mask corrections and embedded sRGB profile. Global controls remain independent:
the pair-5 comparison includes a manually chosen +0.1 EV global exposure.

## Hair tools in v0.4

Hair-specific native-scale crops of pairs 1, 5, 6, 28, 42, 47 and 51 were reviewed
locally. Clear outer-flyaway cleanup appears in 42/47/51, including bright backlit
strands in 51. Forehead strands remain in 1/5. The new tool therefore searches
only in user-painted areas, with a separate per-photo hair selection. It uses
classical two-polarity ridge detection and OpenCV inpainting, not a hair neural
model and not whole-head automatic cleanup.

Ten engine tests cover dark/light strands, broad-edge and dense-hair protection,
skin protection and deliberate override, exact untouched pixels, soft selections,
zero identity, invalid input, independent buffers and resolution scaling.
Sixteen desktop regressions cover hair/skin isolation, mouse painting and erase,
per-photo state, undo/reset, v1/v2 presets without stored photo strokes, immutable
preview/batch snapshots, stale-source rejection and current-layer overlays.

Actual full-size 1600 × 2400 processing was exercised on pairs 42/47/51 with
explicitly selected outer wisps and neutral skin/global controls. Pixels outside
the hair selection and protected skin remain exactly unchanged before encoding.
The GUI preview/export/undo path was exercised using pair 47; its PNG export
matches the full-size processing pixels and contains an embedded sRGB profile.
The native Qt UI was rendered and inspected with the hair section below skin.

The comparison images intentionally show the result beside the user's After
reference. Conservative fine mode leaves faint and dense root-adjacent wisps;
it does not yet match the reference's complete cleanup. A narrow manual repair
mode is available for individual missed strands. Busy backgrounds and broad
painted regions need visual checking; no semantic hair-body segmentation is
claimed. Reference images remain outside the app archive.

## Automatic hair tools in v0.5

The application now runs without painted coordinates: the button sets automatic
strength to 80, and the independent 0–100 slider blends the automatic result.
BiSeNet ResNet18 locates the main hair body, followed by local two-polarity ridge
detection and inpainting. Faces/skin, dense hair, substantial secondary hair
components and broad unrecognized buns are protected. Ambiguous patterned
backgrounds use a tighter crown region. The hair parser and selection cache
are keyed by image content; batch processing detects each original separately.

Additional tests cover the real model's preprocessing/output/cache contract,
automatic selection of dark/bright strands, other-head/bun protection, no-brush
UI dispatch, zero identity, immutable preview/export/batch values, guarded
overlays and backward-compatible presets. YuNet retries empty detections at
800 pixels while keeping its 0.85 confidence threshold.

Real no-brush rendering at 0, 50 and 100 was checked on Hair_Data pairs 1, 16,
32, 48, 64 and 77 from the newly categorized source folder. Pair 48 contains
two detected faces. Outputs retain the original dimensions. Pixels outside
the selected repair mask and protected skin are exactly unchanged before
encoding, and source file hashes remain unchanged. Pair 77's After image has
a different height, so only that reference's comparison display is resized.

The Qt button/preview/full-size PNG export/reset flow passed on Hair_Data 64,
without any brush strokes. Its export matches direct full-resolution processing
and contains the sRGB profile. The file dialog was checked to start at the new
Example base path. The native Qt layout was rendered and visually inspected.

This is an experimental automatic tool. It visibly reduces some outer wisps,
but dense/faint/root-adjacent strands often remain; two-person and patterned
scenes can receive very little correction. At high strength, reconstructed
background near the crown may show small patches/halos. Comparisons include
the actual result and the user's reference so this limit is reviewable. It
does not establish Evoto-equivalent cleanup. Automatic removal across facial
skin is outside this outer-hair feature; the HairOnface references remain a
separate category.

## Unicode installation-path repair in v0.5.1

The reported failure was reproduced with the intact YuNet model under the
user's Thai-named Program_test installation. Its SHA-256 matches the published
model; the OpenCV filename loader could not read the Unicode path. YuNet now
loads through OpenCV's ONNX byte-buffer overload after Python reads the file.
The model, confidence threshold, detector size and cache behavior are unchanged.

A new regression loads the real YuNet model from a Thai directory and runs
inference. A separate full-app relocation check imports the application from
`work/unicode-fix/โปรแกรม ทดสอบ (ภาษาไทย)/PortraitLab`, opens Hair_Data 0035,
enables AI skin and automatic hair at 100 with +0.69 EV, and exports a full-size
1600 × 2400 sRGB PNG to a Thai filename. All four actual models load, no error
dialog occurs, and the original photograph's SHA-256 stays unchanged.

## Updated local reference location

On 21 October 2026, reference_sources.json was updated to:
`the user-selected local reference folder`.
The current inventory contains Hair_Data 77 pairs, HairOnface_Data 7 pairs and
Skin_Data 130 pairs: 214 complete pairs / 428 files. Pairing uses the side
directory and trailing ID, including HairOnface After files retaining Before
in their filename. Eighteen pairs have differing dimensions; they are not
silently treated as pixel-aligned training ground truth. The existing skin
tone calibration still comes from the original 53-pair set.
