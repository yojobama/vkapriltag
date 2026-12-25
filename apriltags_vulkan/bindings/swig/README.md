# SWIG bindings

`vkapriltag.i` wraps the public `Detector` (`include/vkapriltag/Detector.h`) for other languages. Python is built and
tested; Java and C# are experimental: they are generated from the same file, but not compiled or run in our checks.

## Python

    cmake -S apriltags_vulkan -B build -DVKAPRILTAG_BUILD_SWIG=ON
    cmake --build build --target vkapriltag_python
    ctest --test-dir build -R swig_python

The module is `build/bindings/swig/python/vkapriltag.py` with its `_vkapriltag*` library next to it. It needs SWIG 4.1 or
later and the Python development files.

    import vkapriltag as vk

    options = vk.DetectorOptions()
    options.Width, options.Height = 1280, 720
    options.Families = vk.StringVector(["tag36h11"])
    detector = vk.Detector(options)

    result = detector.DetectBuffer(frame)          # bytes, bytearray, memoryview or a numpy uint8 array
    for tag in result.Detections:
        print(tag.Id, tag.GetFamilyName(), tag.GetCentreX(), tag.GetCentreY(), tag.GetCornerX(0), tag.GetCornerY(0))

- `DetectBuffer(frame, stride=0)` reads any contiguous buffer; `DetectBytes(vk.ByteVector(...), stride=0)` takes a
  list of bytes and is the form the other languages use. Both return a copy of the result that stays valid, and the
  frame may be changed or dropped as soon as they return (pipelined mode copies it, the other modes read it in place).
- Detections, poses and timings are copied out of a result, so they stay valid after the result is dropped. Assign a
  `DetectorOptions` member such as `options.Intrinsics` through the options object (`options.Intrinsics.fx = 600`).
- `result.Poses[i]` has `BestPose`, `AltPose` and `PoseAmbiguity`; read a pose with `GetTranslation(i)` and `GetRotation(i, j)`.
  `vk.PoseEstimator(camera, size)` works without a detector: `Estimate(tag)`, or
  `EstimateCorners(vk.DoubleVector([x0, y0, ..., x3, y3]))` for corners from elsewhere.
- The Python call releases the GIL while it runs.
- `vk.Device.List()` lists the GPUs (`Index`, `Name`, `Type`, `Uuid`). Put an `Index` in `vk.DeviceOptions().DeviceIndex` and
  pass `vk.Device.Create(settings)` as the second argument of `vk.Detector`.
- Errors become exceptions: an invalid option is a `ValueError`, a Vulkan failure an `IOError`, anything else a
  `RuntimeError`, each with the library's message.
- Enumerations are `vk.Mode_kSync`, `vk.Mode_kPipelined`, `vk.Mode_kTracking` and, for `PollForCompletion`,
  `vk.Toggle_kAuto`, `vk.Toggle_kOff` and `vk.Toggle_kOn`.

## Java and C#

    swig -c++ -java   -I<repo>/apriltags_vulkan/library/include -outdir out vkapriltag.i
    swig -c++ -csharp -I<repo>/apriltags_vulkan/library/include -outdir out vkapriltag.i

This writes the wrapper source and the proxy classes; build the wrapper with the static `vkapriltag` library into the
shared library your runtime loads. Use `DetectBytes` for frames (the buffer form is Python only). These two targets are
generated in the project's checks but not compiled or run there.
