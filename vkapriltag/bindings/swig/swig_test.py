"""Detects the tags of a corpus frame through the SWIG Python module and checks the accessors and the errors."""
import struct
import sys
import zlib

module_dir, corpus = sys.argv[1], sys.argv[2]
sys.path.insert(0, module_dir)
import vkapriltag as vk  # noqa: E402


def read_grey_png(path):
    """An 8-bit greyscale, non-interlaced PNG as (width, height, bytes)."""
    data = open(path, "rb").read()
    pos, idat, width = 8, b"", 0
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and colour == 0 and interlace == 0
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    out, prev = bytearray(), bytearray(width)
    for y in range(height):
        f = raw[y * (width + 1)]
        row = bytearray(raw[y * (width + 1) + 1:(y + 1) * (width + 1)])
        for x in range(width):
            a = row[x - 1] if x else 0
            b = prev[x]
            c = prev[x - 1] if x else 0
            if f == 1:
                row[x] = (row[x] + a) & 255
            elif f == 2:
                row[x] = (row[x] + b) & 255
            elif f == 3:
                row[x] = (row[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[x] = (row[x] + pred) & 255
        out += row
        prev = row
    return width, height, bytes(out)


width, height, frame = read_grey_png(corpus + "/one-tag/one-tag_640x480_000.png")
options = vk.DetectorOptions()
options.Width, options.Height = width, height
detector = vk.Detector(options)
assert detector.GetWidth() == width and detector.GetHeight() == height

result = detector.DetectBuffer(frame)
assert result.Ready and len(result.Detections) == 1, len(result.Detections)
tag = result.Detections[0]
assert tag.Id == 316 and tag.GetFamilyName() == "tag36h11" and tag.Hamming == 0
assert 0 < tag.GetCentreX() < width and 0 < tag.GetCentreY() < height
xs = [tag.GetCornerX(i) for i in range(4)]
assert min(xs) < tag.GetCentreX() < max(xs)
assert any(tag.GetHomography(i) != 0.0 for i in range(9))
assert result.FrameTiming.TotalMs > 0 and result.FrameTiming.Candidates >= 1

# The list of devices; its first entry can be opened by index.
devices = vk.Device.List()
assert len(devices) > 0 and devices[0].Index >= 0 and devices[0].Name
settings = vk.DeviceOptions()
settings.DeviceIndex, settings.AllowCpuDevice = devices[0].Index, devices[0].Type == vk.DeviceType_kCpu
assert devices[0].Name in vk.Device.Create(settings).Describe()

# The result is a copy: it survives the next call.
again = detector.DetectBuffer(bytearray(frame))
assert again.Detections[0].Id == 316 and tag.Id == 316

# Other input forms and the stride.
assert detector.DetectBytes(vk.ByteVector(list(frame))).Detections[0].Id == 316
padded = b"".join(frame[y * width:(y + 1) * width] + bytes(8) for y in range(height))
assert detector.DetectBuffer(padded, width + 8).Detections[0].Id == 316

try:
    import numpy as np
    arr = np.frombuffer(frame, dtype=np.uint8).reshape(height, width)
    assert detector.DetectBuffer(arr).Detections[0].Id == 316
except ImportError:
    pass

# Pose and options.
o = vk.DetectorOptions()
o.Width, o.Height = width, height
o.Intrinsics.fx = o.Intrinsics.fy = 600.0
o.Intrinsics.cx, o.Intrinsics.cy = 320.0, 240.0
o.TagSize = 0.1
o.Families = vk.StringVector(["tag36h11"])
o.MinWhiteBlackDiff, o.ProbeMargin = 5, 0.0
posed = vk.Detector(o).DetectBuffer(frame)
assert len(posed.Poses) == 1 and posed.Poses[0].BestPose.Valid
depth = posed.Poses[0].BestPose.GetTranslation(2)
assert depth > 0 and 0 <= posed.Poses[0].PoseAmbiguity <= 1

# The pose estimator on its own, with lens distortion.
tag = posed.Detections[0]
corners = [v for i in range(4) for v in (tag.GetCornerX(i), tag.GetCornerY(i))]
estimator = vk.PoseEstimator(o.Intrinsics, 0.1)
assert estimator.Estimate(tag).BestPose.GetTranslation(2) == depth
assert abs(estimator.EstimateCorners(vk.DoubleVector(corners)).BestPose.GetTranslation(2) - depth) < 1e-4 * depth
camera = vk.CameraIntrinsics()
camera.fx, camera.fy, camera.cx, camera.cy = 600.0, 600.0, 320.0, 240.0
camera.Distortion.k1 = -0.3
assert vk.PoseEstimator(camera, 0.1).Estimate(tag).BestPose.GetTranslation(2) != depth
for bad in (lambda: estimator.EstimateCorners([1.0, 2.0]), lambda: vk.PoseEstimator(camera, 0.0)):
    try:
        bad()
        raise SystemExit("bad pose input was accepted")
    except ValueError:
        pass

# Pipelined mode through the same module.
o.DetectionMode = vk.Mode_kPipelined
pipelined = vk.Detector(o)
assert not pipelined.DetectBuffer(frame).Ready
assert pipelined.Flush().Ready

# The caller's buffer may change or go away between the calls.
o.PipelineDepth = 2
pipelined = vk.Detector(o)
found = []
for i in range(6):
    scratch = bytearray(frame)
    r = pipelined.DetectBuffer(scratch) if i % 2 else pipelined.DetectBytes(vk.ByteVector(list(scratch)))
    scratch[:] = bytes(len(scratch))
    del scratch
    if r.Ready:
        found.append([d.Id for d in r.Detections])
while True:
    r = pipelined.Flush()
    if not r.Ready:
        break
    found.append([d.Id for d in r.Detections])
assert found == [[316]] * 6, found

# Errors become Python exceptions.
for call, kind in (
    (lambda: detector.DetectBuffer(frame[:100]), ValueError),
    (lambda: vk.Detector(vk.DetectorOptions()), ValueError),
):
    try:
        call()
    except kind:
        pass
    else:
        raise AssertionError("expected " + kind.__name__)
bad = vk.DetectorOptions()
bad.Width, bad.Height = width, height
bad.Families = vk.StringVector(["tagNope"])
try:
    vk.Detector(bad)
except ValueError as e:
    assert "tagNope" in str(e)
else:
    raise AssertionError("expected ValueError")
print("ok")
