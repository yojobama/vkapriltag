# Facade defects (branch fix/2026-12-facade-defects, from research/improvements-2026-11 885891f)

Task: the six defects of the public `Detector` listed in `research/2026-12-22/00-REPORT.md` section 3.1.

## Done

- Strided frames in pipelined mode: one buffer per frame in flight (`Impl::AcquireCopy`, `FramePipeline::InUse`), declared before the
  stages so that it outlives them on destruction.
- Frame lifetime: stated in `Detector.h`; `DetectCopy` copies in the modes that keep reading the frame; the SWIG bindings use it.
- YUYV imports: `FramePipeline::Push` takes a separate frame for the CPU tail; the facade extracts the luma. `kTracking`: `kUnsupported`.
- Error codes: internal `DeviceError` and `UnsupportedError` (`common/Errors.h`), mapped in `Guard`; configuration errors are
  `std::invalid_argument`.
- `polish` in tracking: `TrackingDetector::SetPolish` on the decoder whose detections are reported (not the background or coarse decoders).
- `Flush()`: empty result when nothing is in flight; `Detector.h` states that it returns the oldest frame.
- Also: stride below the width and undersized imports are rejected.

## Gates (Orange Pi 5 Plus, gcc 14.2, Mali g24p0, Release; nothing was built or run on the desktop)

- `ctest`: 52/52, with `VKAPRILTAG_BUILD_SWIG=ON` (Python 3.13, SWIG 4.3.0).
- The new tests against the old library: `facade_errors`, `nodevice`, `pipelined`, `lifetime`, `tracking`, `yuyv` and `swig_python` all fail.
- AddressSanitizer and ThreadSanitizer, `facade_test` groups pipelined, lifetime, tracking, yuyv, errors, threads: no report. The old library
  under AddressSanitizer: heap-use-after-free in `lifetime`.
- Tracking with `polish`: corners within 0.0033 px of the synchronous detector (polish itself moves them by up to 0.0622 px).

## Not done

- No timing. `lumenvision` was left running, so nothing here is a measurement.
- Not built with MSVC. No CI run. `DetectCopy` costs one frame copy per call in pipelined mode; its time was not measured.
