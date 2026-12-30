"""Camera-independent file and live-source regression tests."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import maskstride as ms
import process_video
try:
    import av
except ImportError:
    av = None


@unittest.skipUnless(av is not None, "Install av to run video tests")
class Media(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_coverage_rejects_sustained_empty_masks(self):
        video = self.folder / "quality.mkv"
        tracks = self.folder / "objects.ndjson"
        class Frames:
            def isOpened(self):
                return True

            def __iter__(self):
                for value in (0, 255, 0, 0):
                    yield np.full((32, 32, 3), value, dtype=np.uint8)

        opts = dict(mode="mask", threshold=128, fps=12, tracks=tracks, codec="FFV1", coverage=(1, 1))
        with self.assertRaisesRegex(ValueError, "frame 4"):
            process_video.process(Frames(), video, max_bad_run=1, **opts)
        self.assertEqual(list(self.folder.iterdir()), [])
        result = process_video.process(Frames(), video, max_bad_run=2, **opts)
        self.assertEqual(result["coverage"], {"minimum": 0, "maximum": 1, "outside": 3, "longest_run": 2})

    def test_roi_size_and_late_bounds_failure(self):
        video = self.folder / "crop.mkv"
        tracks = self.folder / "tracking.jsonl"
        class Changing:
            def isOpened(self):
                return True

            def __iter__(self):
                for side in (64, 32):
                    yield np.full((side, side, 3), 180, dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "frame 2"):
            process_video.process(Changing(), video, roi=(16, 8, 32, 32), codec="FFV1", fps=12, tracks=tracks)
        self.assertEqual(list(self.folder.iterdir()), [])
        with ms.VideoCapture.test_pattern((64, 64), 12, 4) as cap:
            result = process_video.process(cap, video, mode="mask", codec="FFV1",
                                           roi=(8, 4, 32, 16), verify_output=True)
        self.assertEqual(result["roi"], [8, 4, 32, 16])
        with ms.VideoCapture(video) as replay:
            self.assertEqual([f.shape[:2] for f in replay], [(16, 32)] * 4)

    def test_output_verification_and_rollback(self):
        video, events = self.folder / "check.mkv", self.folder / "tracks.jsonl"
        with ms.VideoCapture.test_pattern((64, 64), 12, 3) as cap:
            with patch.object(process_video, "_verify_output", side_effect=ValueError("bad replay")):
                with self.assertRaisesRegex(ValueError, "bad replay"):
                    process_video.process(cap, video, codec="FFV1", tracks=events, verify_output=True)
        self.assertEqual(list(self.folder.iterdir()), [])
        with ms.VideoCapture.test_pattern((64, 64), 12, 3) as cap:
            result = process_video.process(cap, video, codec="FFV1", verify_output=True)
        self.assertTrue(result["verified"])
        for args in [(2, (64, 64), 12), (3, (63, 64), 12), (3, (64, 64), 11)]:
            with self.assertRaises(ValueError):
                process_video._verify_output(video, *args)

    def test_reject_bad_options_before_outputs(self):
        path = self.folder / "bad.mkv"
        with ms.VideoCapture.test_pattern((64, 64), 12, 1) as cap:
            for opts in ({"threshold": -1}, {"threshold": 256},
                         {"mode": "gray", "tracks": self.folder / "tracks.jsonl"},
                         {"tracks": path}, {"fps": float("nan")}):
                with self.assertRaises(ValueError):
                    process_video.process(cap, path, **opts)
        self.assertFalse(path.exists())

    def test_gate_endpoints_and_dead_band(self):
        counter = process_video.CrossingCounter((5, 0, 5, 10), segment=True, dead_band=1)
        def observe(frame, x, y):
            return counter.observe(dict(id=1, event="match", frame=frame, centroid=(x, y)))
        self.assertIsNone(observe(0, 2, 12))
        self.assertIsNone(observe(1, 8, 12))
        self.assertIsNone(observe(2, 5, 4))
        self.assertIsNone(observe(3, 6, 7))
        self.assertEqual(observe(5, 2, 4), {"direction":"positive", "previous_frame":1})
        self.assertEqual(observe(6, 8, -4)["direction"], "negative")
        counter.observe(dict(id=1, event="exit"))
        self.assertIsNone(observe(9, 1, 5))
        with self.assertRaises(ValueError):
            process_video.CrossingCounter((1, 0, 1, 9), dead_band=float("nan"))

    def test_dwell_geometry(self):
        polygon = [(0, 0), (8, 0), (8, 8), (4, 4), (0, 8)]
        for points in (polygon, polygon[::-1]):
            counter = process_video.DwellCounter(points, 2.5)
            for p in [(2, 2), (0, 8), (6, 6), (4, 4)]:
                self.assertTrue(counter.contains(p))
            for p in [(4, 6), (-1, 0), (9, 2)]:
                self.assertFalse(counter.contains(p))
            row = dict(id=1, frame=3, centroid=(4, 4), event="birth")
            self.assertEqual(counter.observe(row), {"frames": 1, "seconds": .4})
            with self.assertRaises(ValueError):
                counter.observe(row)
            counter.observe(dict(id=1, event="exit"))
            self.assertFalse(counter.active)
        for bad in [[], polygon + [polygon[0]], [(0, 0), (1, 1), (2, 2)],
                    [(0, 0), (4, 0), (2, 0), (2, 5)],
                    [(0, 0), (2, 2), (0, 2), (2, 0)],
                    [(0, 0), (5, 0), (5, 5), (3, 0), (0, 5)]]:
            with self.assertRaises(ValueError):
                process_video.DwellCounter(bad, 10)
        for fps in (None, 0, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                process_video.DwellCounter(polygon, fps)

    def test_dwell_observations_and_expiry(self):
        class Frames:
            def isOpened(self):
                return True

            def __iter__(self):
                for x in (10, 12, 14, 14, None, 14, None, None, 14):
                    image = np.zeros((32, 32, 3), np.uint8)
                    if x is not None:
                        image[10:19, x-4:x+5] = 255
                    yield image

        polygon = [(12, 0), (20, 0), (20, 30), (12, 30)]
        options = dict(mode="mask", codec="FFV1", fps=4, threshold=127, verify_output=True)
        with self.assertRaises(ValueError):
            process_video.process(Frames(), self.folder / "bad.mkv", dwell_polygon=polygon, **options)
        self.assertEqual(list(self.folder.iterdir()), [])
        def run(name, **extra):
            log = self.folder / (name + ".jsonl")
            summary = process_video.process(Frames(), self.folder / (name + ".mkv"),
                                            tracks=log, **options, **extra)
            return summary, [json.loads(row) for row in log.read_text().splitlines()]

        summary, events = run("zone", dwell_polygon=polygon)
        self.assertEqual(summary["dwell"], {"track_frames": 5, "track_seconds": 1.25})
        exits = [e for e in events if e["event"] == "exit"]
        self.assertEqual([e["dwell"]["frames"] for e in exits], [4, 1])
        self.assertEqual([e["dwell"]["seconds"] for e in exits], [1, .25])
        self.assertNotEqual(exits[0]["id"], exits[1]["id"])
        self.assertEqual(events[0]["dwell"]["frames"], 0)
        self.assertEqual(events[1]["dwell"]["frames"], 1)
        old, plain = run("plain")
        self.assertNotIn("dwell", old)
        for row in events:
            del row["dwell"]
        self.assertEqual(plain, events)

    def test_crossing_tracks(self):
        source, out = self.folder / "lines.mkv", self.folder / "out.mkv"
        log = self.folder / "events.jsonl"
        with ms.VideoWriter(source, "FFV1", 12, (64, 64)) as writer:
            for i in range(13):
                frame = np.zeros((64, 64, 3), np.uint8)
                if i != 6:
                    frame[4:15, 14+2*i:27+2*i] = 255
                frame[24:35, 38-2*i:51-2*i] = 255
                frame[44:55, 26:39] = 255
                writer.write(frame)
        with ms.VideoCapture(source) as cap:
            result = process_video.process(cap, out, threshold=127, codec="FFV1", tracks=log,
                                           line=(32, 0, 32, 63), verify_output=True)
        self.assertEqual(result["crossings"], {"positive": 1, "negative": 1})
        rows = [json.loads(r) for r in log.read_text().splitlines()]
        hits = [r for r in rows if "crossing" in r]
        self.assertEqual(len({r["id"] for r in hits}), 2)
        self.assertTrue(all(r["frame"] == 7 and r["crossing"]["previous_frame"] == 5 for r in hits))
        with self.assertRaises(ValueError):
            process_video.CrossingCounter((0, 0, 0, 0))

    def test_track_motion_across_a_missing_frame(self):
        source = self.folder / "source.mkv"
        path = self.folder / "out.mkv"
        tracks = self.folder / "events.jsonl"
        with ms.VideoWriter(source, "FFV1", 12, (64, 32)) as writer:
            for x in [3, 6, None, 12]:
                frame = np.zeros((32, 64, 3), np.uint8)
                if x is not None:
                    frame[5:15, x:x+10] = 255
                writer.write(frame)
        with ms.VideoCapture(source) as cap:
            process_video.process(cap, path, codec="FFV1", threshold=127, tracks=tracks)
        log = [json.loads(row) for row in tracks.read_text().splitlines()]
        self.assertEqual([e["event"] for e in log], ["birth", "match", "match", "exit"])
        self.assertEqual([e["id"] for e in log], [1, 1, 1, 1])
        self.assertEqual(log[2]["frame"], 3)
        self.assertEqual(log[2]["box"], [12, 5, 10, 10])
        self.assertEqual(log[2]["centroid"], [16.5, 9.5])
        self.assertEqual(log[-1]["lastSeen"], 3)

    def test_tracker_rejects_invalid_frames_and_expires(self):
        tracker = ms.ComponentTracker(max_missed=0)
        image = np.eye(4, dtype=np.uint8)
        self.assertEqual(tracker.push(image)[0]["id"], 1)
        with self.assertRaises(ValueError):
            tracker.push(image[:2])
        self.assertEqual(tracker.push(image*0)[0]["frame"], 1)
        self.assertEqual(tracker.push(image)[0]["id"], 2)
        self.assertEqual(len(tracker.finish()), 1)
        self.assertEqual(tracker.finish(), [])
        with self.assertRaises(RuntimeError):
            tracker.push(image)

    def test_decode_failure_does_not_publish_partial_files(self):
        video, events = self.folder / "capture.mkv", self.folder / "events.jsonl"

        class Broken:
            def isOpened(self):
                return True

            def __iter__(self):
                yield np.zeros((32, 64, 3), np.uint8)
                self.assert_staged()
                raise OSError("decoder failed mid-stream")

        cap = Broken()
        cap.assert_staged = lambda: self.assertFalse(video.exists() or events.exists())
        with self.assertRaisesRegex(OSError, "decoder failed"):
            process_video.process(cap, video, fps=12, codec="FFV1", tracks=events)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_empty_source_raises_and_writes_no_output(self):
        video, events = self.folder / "empty.mkv", self.folder / "events.jsonl"

        class Empty:
            def isOpened(self):
                return True

            def get(self, prop):
                return 12.0 if prop == ms.CAP_PROP_FPS else 0.0

            def __iter__(self):
                return iter(())

        with self.assertRaisesRegex(ValueError, "The source did not produce a frame"):
            process_video.process(Empty(), video, codec="FFV1", tracks=events)
        self.assertFalse(video.exists())
        self.assertFalse(events.exists())
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_competing_destination_preserved(self):
        video, events = self.folder / "capture.mkv", self.folder / "events.jsonl"
        import os
        link = os.link

        def compete(src, dst):
            if Path(dst) == video:
                video.write_bytes(b"other process")
            return link(src, dst)

        with ms.VideoCapture.test_pattern((64, 32), 12, 3) as cap:
            with patch("process_video.os.link", side_effect=compete), self.assertRaises(FileExistsError):
                process_video.process(cap, video, codec="FFV1", tracks=events)
        self.assertEqual(video.read_bytes(), b"other process")
        self.assertFalse(events.exists())
        self.assertEqual(list(self.folder.iterdir()), [video])

    def test_clean_eof_vs_decoder_failure(self):
        with ms.VideoCapture.test_pattern((64, 48), 12, 4) as cap:
            self.assertEqual(len(list(cap)), 4)
            self.assertEqual(cap.read(), (False, None))
            self.assertIsNone(cap.last_error)
        with ms.VideoCapture.test_pattern((64, 48), 12, 1) as cap:
            cap._frames = unittest.mock.Mock()
            cap._frames.__next__ = unittest.mock.Mock(side_effect=OSError("decode error"))
            self.assertEqual(cap.read(), (False, None))
            self.assertIn("decode error", cap.last_error)

    def test_expected_frames_controls_publication(self):
        dest = self.folder / "verified.mkv"
        events = self.folder / "tracks.jsonl"
        for expected in (0, 2, 4):
            with ms.VideoCapture.test_pattern((64, 48), 10, 3) as cap:
                with self.assertRaises(ValueError):
                    process_video.process(cap, dest, tracks=events, codec="FFV1",
                                          expected_frames=expected)
            self.assertEqual(list(self.folder.iterdir()), [])
        with ms.VideoCapture.test_pattern((64, 48), 10, 5) as cap:
            info = process_video.process(cap, dest, tracks=events, codec="FFV1",
                                         expected_frames=3, limit=3)
        self.assertEqual(info["frames"], 3)
        self.assertTrue(dest.is_file() and events.is_file())

    def test_lossless_and_seek(self):
        rng = np.random.default_rng(320)
        frames = rng.integers(0, 256, (8, 35, 65, 3), np.uint8)
        path = self.folder / "clip.mkv"
        with ms.VideoWriter(path, ms.VideoWriter_fourcc(*"FFV1"), 12.5, (65, 35)) as writer:
            for a in frames:
                writer.write(a[:, ::-1])
        self.assertFalse(writer.isOpened())
        writer.release()
        with self.assertRaises(ValueError):
            writer.write(frames[0])
        with ms.VideoCapture(path) as cap:
            self.assertAlmostEqual(cap.get(ms.CAP_PROP_FPS), 12.5)
            self.assertEqual(cap.get(ms.CAP_PROP_FRAME_WIDTH), 65)
            self.assertEqual(cap.get(ms.CAP_PROP_FRAME_HEIGHT), 35)
            self.assertTrue(cap.grab())
            np.testing.assert_array_equal(cap.retrieve()[1], frames[0, :, ::-1])
            self.assertTrue(cap.set(ms.CAP_PROP_POS_FRAMES, 5))
            np.testing.assert_array_equal(cap.read()[1], frames[5, :, ::-1])
            self.assertTrue(cap.set(ms.CAP_PROP_POS_FRAMES, 0))
            np.testing.assert_array_equal(np.stack(list(cap)), frames[:, :, ::-1])
            self.assertEqual(cap.read(), (False, None))
            self.assertEqual(cap.get(ms.CAP_PROP_POS_FRAMES), len(frames))
        self.assertFalse(cap.isOpened())
        self.assertEqual(cap.read(), (False, None))

    def test_processing(self):
        for mode in ("gray", "mask", "outline"):
            path = self.folder / (mode + ".mkv")
            with ms.VideoCapture.test_pattern((120, 80), 20, 8) as cap:
                summary = process_video.process(cap, path, mode=mode, codec="FFV1", limit=4)
            self.assertEqual(summary["frames"], 4)
            with ms.VideoCapture(path) as reader:
                output = list(reader)
            self.assertEqual(len(output), 4)
            self.assertEqual(output[0].shape, (80, 120, 3))
            if mode == "mask":
                self.assertEqual(set(np.unique(output[0])), {0,255})
            if mode == "outline":
                self.assertGreater(summary["contours"], 0)
                self.assertTrue(np.any(np.all(output[0] == [0,80,255], axis=2)))

    def test_mp4_and_mjpeg(self):
        for codec, suffix in (("mp4v", ".mp4"), ("MJPG", ".avi")):
            path = self.folder / (codec + suffix)
            with ms.VideoCapture.test_pattern((96, 64), 12, 6) as cap:
                with ms.VideoWriter(path, codec, 12, (96, 64)) as writer:
                    for frame in cap:
                        writer.write(frame)
            with ms.VideoCapture(path) as capture:
                self.assertEqual(len(list(capture)), 6)
                self.assertEqual(capture.get(ms.CAP_PROP_FPS), 12)
            with self.assertRaises(FileExistsError):
                ms.VideoWriter(path, codec, 12, (96, 64))

    def test_capture_device_contract_without_camera(self):
        # Check all three device mappings. Replace only the device open call.
        from types import SimpleNamespace
        media = __import__(ms.VideoCapture.__module__, fromlist=["_camera"])
        fake = [SimpleNamespace(description="Mic", media_types=["audio"]),
                SimpleNamespace(description="Camera A", media_types=["video"])]
        for platform, fmt, name in (("win32", "dshow", "video=Camera A"),
                                    ("linux", "v4l2", "/dev/video0"),
                                    ("darwin", "avfoundation", "0:none")):
            with patch.object(media.sys, "platform", platform), \
                 patch.object(av, "enumerate_input_devices", return_value=fake, create=True), \
                 patch.object(ms.VideoCapture, "_connect", autospec=True) as connect:
                cap = ms.VideoCapture.camera(0, size=(320, 240), fps=30)
                connect.assert_called_once_with(cap, name, fmt,
                                                {"video_size":"320x240", "framerate":"30"})
                self.assertFalse(cap.set(ms.CAP_PROP_POS_FRAMES, 0))

    def test_outline_area_validation(self):
        with ms.VideoCapture.test_pattern((96, 64), 12, 3) as cap:
            for invalid in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(area=invalid):
                    dest = self.folder / "invalid.mkv"
                    with self.assertRaises(ValueError):
                        process_video.process(cap, dest, min_area=invalid, limit=1, codec="FFV1")
                    self.assertFalse(dest.exists())
            for cutoff in (0, 0.5):
                dest = self.folder / f"area-{cutoff}.mkv"
                result = process_video.process(cap, dest, min_area=cutoff, limit=1, codec="FFV1")
                self.assertEqual(result["frames"], 1)
                self.assertTrue(dest.is_file())

    def test_output_rate_override(self):
        path = self.folder / "faster.mkv"
        with ms.VideoCapture.test_pattern((96, 64), 12, 4) as cap:
            summary = process_video.process(cap, path, codec="FFV1", fps=24)
            self.assertEqual(cap.get(ms.CAP_PROP_FPS), 12)
        self.assertEqual((summary["frames"], summary["fps"]), (4, 24))
        with ms.VideoCapture(path) as reader:
            self.assertEqual(reader.get(ms.CAP_PROP_FPS), 24)
            self.assertEqual(len(list(reader)), 4)

    def test_threshold(self):
        # The levels change from frame to frame, so Otsu does not pick one cutoff for both.
        source = self.folder / "levels.mkv"
        frames = np.zeros((2, 32, 48, 3), np.uint8)
        frames[0, 8:24, 8:24] = 90
        frames[0, 8:24, 28:44] = 200
        frames[1, 8:24, 8:24] = 40
        frames[1, 8:24, 28:44] = 130
        with ms.VideoWriter(source, "FFV1", 10, (48, 32)) as writer:
            for frame in frames:
                writer.write(frame)

        def masks(name, **options):
            path = self.folder / (name + ".mkv")
            with ms.VideoCapture(source) as cap:
                process_video.process(cap, path, codec="FFV1", **options)
            with ms.VideoCapture(path) as reader:
                return np.stack(list(reader))

        def expected(cutoff, mode):
            result = []
            for frame in frames:
                gray = ms.cvtColor(frame, ms.COLOR_BGR2GRAY)
                clean = ms.morphologyEx(ms.threshold(gray, cutoff, 255, mode)[1], ms.MORPH_OPEN)
                result.append(np.repeat(clean[..., None], 3, axis=2))
            return np.stack(result)

        fixed = {}
        for cutoff in (0, 100, 255):
            with self.subTest(cutoff=cutoff):
                fixed[cutoff] = masks(f"fixed-{cutoff}", mode="mask", threshold=cutoff)
                np.testing.assert_array_equal(fixed[cutoff], expected(cutoff, ms.THRESH_BINARY))
        # Two squares of 16 x 16 pixels are above 0, one is above 100 and nothing is above 255.
        self.assertEqual([np.count_nonzero(fixed[c][1, ..., 0]) for c in (0, 100, 255)],
                         [512, 256, 0])
        np.testing.assert_array_equal(masks("default", mode="mask"), expected(0, ms.THRESH_OTSU))
        np.testing.assert_array_equal(masks("gray", mode="gray"),
                                      masks("gray-cutoff", mode="gray", threshold=100))
        for cutoff, contours in ((0, 4), (100, 2), (255, 0)):
            with ms.VideoCapture(source) as cap:
                summary = process_video.process(cap, self.folder / f"outline-{cutoff}.mkv",
                                                codec="FFV1", threshold=cutoff)
            self.assertEqual(summary["contours"], contours)

    def test_threshold_validation(self):
        path = self.folder / "invalid.mkv"
        with ms.VideoCapture.test_pattern((96, 64), 12, 1) as cap:
            for invalid in (-1, 256, float("nan"), float("inf")):
                with self.subTest(threshold=invalid):
                    with self.assertRaises(ValueError):
                        process_video.process(cap, path, codec="FFV1", threshold=invalid)
                    self.assertFalse(path.exists())

    def test_recording_verification_cli(self):
        from io import StringIO

        video = self.folder / "demo.mkv"
        rejected = self.folder / "demo-fail.mkv"
        args = ["process_video.py", "--pattern", "--limit", "4", "--codec", "FFV1",
                "--verify-output"]
        with patch("sys.argv", args + ["--output", str(video), "--expected-frames", "4"]), \
                patch("sys.stdout", new_callable=StringIO) as stdout:
            process_video.main()
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["frames"], 4)
        self.assertIs(result["verified"], True)
        saved = video.read_bytes()
        self.assertTrue(saved)

        # A count above the limit exits in argparse. Exercise the actual
        # end-of-input check with a count below the limit instead.
        with patch("sys.argv", args + ["--output", str(rejected), "--expected-frames", "3"]):
            with self.assertRaisesRegex(ValueError, "Expected 3 frames, decoded 4"):
                process_video.main()
        self.assertEqual(list(self.folder.iterdir()), [video])
        self.assertEqual(video.read_bytes(), saved)

    def test_threshold_option(self):
        path = self.folder / "cli.mkv"
        command = ["process_video.py", "--pattern", "--limit", "1", "--mode", "mask",
                   "--codec", "FFV1", "--output", str(path), "--threshold"]
        with patch("sys.argv", command + ["256"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                process_video.main()
        self.assertFalse(path.exists())
        with patch("sys.argv", command + ["255"]), patch("sys.stdout"):
            process_video.main()
        with ms.VideoCapture(path) as reader:
            self.assertFalse(np.any(reader.read()[1]))

    def test_invalid(self):
        missing = ms.VideoCapture(self.folder / "missing.mp4")
        self.assertFalse(missing.isOpened())
        self.assertTrue(missing.last_error)
        self.assertEqual(missing.read(), (False, None))
        with self.assertRaises(ValueError):
            ms.VideoWriter(self.folder / "odd.mp4", "mp4v", 25, (3, 7))
        with self.assertRaises(ValueError):
            ms.VideoCapture.test_pattern(frames=0)
        with ms.VideoWriter(self.folder / "bad.mkv", "FFV1", 10, (32, 24)) as writer:
            with self.assertRaises(ValueError):
                writer.write(np.zeros((24, 32), np.uint8))


if __name__ == "__main__":
    unittest.main()
