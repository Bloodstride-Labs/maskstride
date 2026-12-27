"""Separate matched CPU comparison on the eight masks from vision_benchmark."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import random
import time
import zipfile

import cv2 as cv
import numpy as np
import PIL
from PIL import Image

import maskstride as ms
from vision_benchmark import SHA, validate


def numpy_measure(a):
    count = int(np.count_nonzero(a))
    if not count:
        return 0, (0, 0, 0, 0)
    y, x = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    return count, (x[0], y[0], x[-1]-x[0]+1, y[-1]-y[0]+1)


def pillow_measure(a):
    im = Image.fromarray(a)
    count = a.size - im.histogram()[0]
    bounds = im.getbbox()
    if bounds is None:
        return 0, (0, 0, 0, 0)
    x, y, x1, y1 = bounds
    return count, (x, y, x1-x, y1-y)


def run(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected dataset")
    with zipfile.ZipFile(archive) as z:
        masks = [validate(cv.imdecode(np.frombuffer(z.read(f),np.uint8),cv.IMREAD_COLOR))
                 for f in sorted(z.namelist()) if f.endswith(".jpg")]
    assert len(masks) == 8
    lut = [255 if i > 90 else 0 for i in range(256)]
    groups = {
        "measure": {"Maskstride":ms.measure,"OpenCV":lambda a:(cv.countNonZero(a),cv.boundingRect(a)),
                    "NumPy":numpy_measure,"Pillow":pillow_measure},
        "threshold": {"Maskstride":lambda a:ms.threshold(a,90,255,0)[1],
                      "OpenCV":lambda a:cv.threshold(a,90,255,0)[1],
                      "NumPy":lambda a:np.greater(a,90).astype(np.uint8)*255,
                      "Pillow":lambda a:np.asarray(Image.fromarray(a).point(lut))}}
    result = dict(archive_sha256=SHA, maskstride=ms.__version__,python=platform.python_version(),
                  system=platform.platform(),numpy=np.__version__,opencv=cv.__version__,pillow=PIL.__version__,
                  opencv_threads=cv.getNumThreads(),buffer=ms._buffers is not None, cases={})
    rng = random.Random(916)
    for group, functions in groups.items():
        oracle = [functions["OpenCV"](a) for a in masks]
        order = list(functions)
        ns = {k:[] for k in order}
        for i in range(-4,100):
            rng.shuffle(order)
            for name in order:
                fn = functions[name]
                start = time.perf_counter_ns()
                output = [fn(a) for a in masks]
                elapsed = time.perf_counter_ns() - start
                for expected, actual in zip(oracle,output,strict=True):
                    if group == "measure":
                        if expected != actual:
                            raise AssertionError((name,actual,expected))
                    else:
                        np.testing.assert_array_equal(expected,actual,strict=True)
                del output
                if i >= 0:
                    ns[name].append(elapsed)
        result["cases"][group] = ns
        print(group,{k:round(np.median(v)/1e6,3) for k,v in ns.items()},flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    summary = run(p.parse_args().archive)
    Path("image-comparison.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")
