"""Regression test: the launcher downloads only into a pod's results folder.

The names of the files to download come from the pod's status.json, so a faulty or
compromised pod could name a file outside the folder. ``Launcher.download``
accepts plain file names only and refuses any other name with ``ValueError``
before it requests anything (FR-017).

Nothing here reaches the network: ``fetch`` is replaced by a fake that records
each request and answers with a fixed body.
"""
# Copyright: Travis Jefferies 2026

import hashlib
import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest, parameterized

from benchmarks.gpu import launch
from benchmarks.gpu.common import GPU_TYPES

# What the fake fetch returns for every request, and the digest that matches it
BODY = b'{"status": "ok"}\n'
DIGEST = hashlib.sha256(BODY).hexdigest()
SLUG = "h100-sxm"


class FakeFetch:
    """A stand-in for ``launch.fetch`` that records each URL it is asked for."""

    def __init__(self):
        """Start with no requests."""
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float = 90.0) -> bytes:
        """Record the request and return BODY.

        Args:
            url: The URL asked for.
            timeout: Ignored.

        Returns:
            bytes: BODY.
        """
        del timeout
        self.urls.append(url)
        return BODY


def files_under(root: Path) -> set[Path]:
    """Every file and folder under root, relative to it.

    Args:
        root: The folder to list.

    Returns:
        set[Path]: The paths under root.
    """
    return {path.relative_to(root) for path in root.rglob("*")}


class DownloadNameTest(parameterized.TestCase):
    """A name that isn't a plain file name is refused before any request."""

    def setUp(self):
        """A launcher whose one pod downloads into ROOT/results/h100-sxm."""
        super().setUp()
        self.root = Path(self.enter_context(tempfile.TemporaryDirectory())).resolve()
        gpu = launch.GpuPlan(SLUG, GPU_TYPES[SLUG], 1.0, "HIGH")
        run_plan = launch.RunPlan([gpu], "SECURE", 5.0, 60, [])
        client = launch.RunpodClient("key", base="http://127.0.0.1:9/v2")
        self.launcher = launch.Launcher(
            client,
            run_plan,
            "image@sha256:" + "0" * 64,
            self.root / "results",
            url_for=lambda pod_id: f"http://127.0.0.1:9/{pod_id}",
            bench_plan="{}",
        )
        self.pod = launch.PodRun(gpu, self.root / "results" / SLUG, "tok", 0.0)
        self.pod.pod_id = "pod0"
        self.pod.out.mkdir(parents=True)
        self.fetch = FakeFetch()
        self.enter_context(mock.patch.object(launch, "fetch", self.fetch))

    def test_a_plain_name_is_downloaded_into_the_folder(self):
        """A plain file name is fetched once and written inside the folder."""
        self.launcher.download(self.pod, {"results.jsonl": DIGEST})
        self.assertLen(self.fetch.urls, 1)
        self.assertEqual((self.pod.out / "results.jsonl").read_bytes(), BODY)

    @parameterized.named_parameters(
        ("parent_step", "../escaped.json"),
        ("two_parent_steps", "../../escaped.json"),
        ("parent_step_inside", "sub/../../escaped.json"),
        ("subfolder", "sub/escaped.json"),
        ("dot", "."),
        ("dot_dot", ".."),
        ("leading_dot", ".escaped.json"),
    )
    def test_a_name_that_is_not_plain_is_refused(self, name):
        """The name raises ValueError; nothing is fetched or written anywhere."""
        before = files_under(self.root)
        with self.assertRaises(ValueError):
            self.launcher.download(self.pod, {name: DIGEST})
        self.assertEmpty(self.fetch.urls)
        self.assertEqual(files_under(self.root), before)

    def test_an_absolute_name_is_refused(self):
        """An absolute name raises ValueError; nothing is fetched or written."""
        before = files_under(self.root)
        with self.assertRaises(ValueError):
            self.launcher.download(self.pod, {str(self.root / "escaped.json"): DIGEST})
        self.assertEmpty(self.fetch.urls)
        self.assertEqual(files_under(self.root), before)

    def test_a_bad_name_stops_the_whole_download(self):
        """One bad name among good ones is refused before any file is fetched."""
        with self.assertRaises(ValueError):
            self.launcher.download(
                self.pod, {"results.jsonl": DIGEST, "../escaped.json": DIGEST}
            )
        self.assertEmpty(self.fetch.urls)
        self.assertEmpty(files_under(self.pod.out))

    def test_a_results_folder_reached_through_a_link_still_accepts_plain_names(self):
        """A folder whose path goes through a symbolic link still takes plain names."""
        link = self.root / "link"
        link.symlink_to(self.pod.out, target_is_directory=True)
        self.pod.out = link
        self.launcher.download(self.pod, {"results.jsonl": DIGEST})
        self.assertEqual((link / "results.jsonl").read_bytes(), BODY)


if __name__ == "__main__":
    absltest.main()
