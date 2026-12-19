"""Property-based tests of the benchmark harness's paths.

- P-X11: no generated file name makes ``Launcher.download`` write outside the
  pod's results folder. A name is either refused with ``ValueError`` before any
  request, or written to that name inside the folder (FR-017).
- P-X12: no generated text keeps the home directory once ``home_as_tilde`` has
  rewritten it, and paths that only resemble it are unchanged (FR-018).

The property names follow contracts/property-catalogue.md, section X, of the
property-contracts spec. Nothing here reaches the network: ``fetch`` is replaced
by a fake that records each request. The home directories are made up. A failure
shrinks to a minimal counterexample; pin it with ``@example`` and add a
regression test in this folder.
"""
# Copyright: Travis Jefferies 2026

import hashlib
import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest
from hypothesis import example, given

from benchmarks.gpu import launch
from benchmarks.gpu.common import GPU_TYPES, home_as_tilde
from tests.property import strategies
from tests.property.strategies import HomeText

BODY = b"{}\n"
DIGEST = hashlib.sha256(BODY).hexdigest()
SLUG = "h100-sxm"
# The results folder sits this deep in the test's temporary folder, one more than
# the strategy's most parent steps, so even a wrongly accepted name stays inside
NESTING = ("a", "b", "c", "d", "results")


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


def tree(root: Path) -> set[Path]:
    """Every path under root, relative to it, without following links.

    Args:
        root: The folder to list.

    Returns:
        set[Path]: The paths under root.
    """
    return {path.relative_to(root) for path in root.rglob("*")}


def launcher_and_pod(root: Path) -> tuple[launch.Launcher, launch.PodRun]:
    """A launcher and its one pod, whose results folder is deep inside root.

    The folder holds a link, strategies.DOWNLOAD_LINK_NAME, to a folder beside it,
    so that a name can reach outside through a link.

    Args:
        root: The test's temporary folder.

    Returns:
        tuple[launch.Launcher, launch.PodRun]: The launcher and the pod.
    """
    gpu = launch.GpuPlan(SLUG, GPU_TYPES[SLUG], 1.0, "HIGH")
    run_plan = launch.RunPlan([gpu], "SECURE", 5.0, 60, [])
    out_dir = root.joinpath(*NESTING)
    launcher = launch.Launcher(
        launch.RunpodClient("key", base="http://127.0.0.1:9/v2"),
        run_plan,
        "image@sha256:" + "0" * 64,
        out_dir,
        url_for=lambda pod_id: f"http://127.0.0.1:9/{pod_id}",
        bench_plan="{}",
    )
    pod = launch.PodRun(gpu, out_dir / SLUG, "tok", 0.0)
    pod.pod_id = "pod0"
    pod.out.mkdir(parents=True)
    beside = out_dir / "beside"
    beside.mkdir()
    (pod.out / strategies.DOWNLOAD_LINK_NAME).symlink_to(
        beside, target_is_directory=True
    )
    return launcher, pod


class DownloadNameProperties(absltest.TestCase):
    """P-X11: the download step writes only inside the pod's results folder."""

    @given(strategies.download_names())
    @example("..")
    @example("../x")
    @example(f"{strategies.DOWNLOAD_LINK_NAME}/x")
    @example(f"{strategies.DOWNLOAD_MISSING_ROOT}/results.jsonl")
    def test_no_name_writes_outside_the_results_folder(self, name):
        """A name is refused before any request, or written to it in the folder."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            launcher, pod = launcher_and_pod(root)
            before = tree(root)
            fetch = FakeFetch()
            with mock.patch.object(launch, "fetch", fetch):
                try:
                    launcher.download(pod, {name: DIGEST})
                except ValueError:
                    self.assertEmpty(fetch.urls, name)
                    self.assertEqual(tree(root), before, name)
                    return
            target = (pod.out / name).resolve()
            self.assertTrue(target.is_relative_to(pod.out.resolve()), name)
            self.assertEqual(target.read_bytes(), BODY, name)
            self.assertEqual(tree(root) - before, {target.relative_to(root)}, name)


class HomeRedactionProperties(absltest.TestCase):
    """P-X12: published text never keeps the home directory."""

    @given(strategies.home_directory_texts())
    @example(HomeText(home="/home/a", text="/home/a,", redacted="~,"))
    @example(HomeText(home="/home/a", text="-I/home/a ", redacted="-I~ "))
    @example(HomeText(home="/home/a", text="[/home/a ", redacted="[~ "))
    @example(HomeText(home="/home/a", text="file:///home/a ", redacted="file://~ "))
    def test_the_home_directory_is_rewritten_and_look_alikes_kept(self, sample):
        """The text is redacted exactly: home paths start ~, nothing else moves."""
        self.assertEqual(home_as_tilde(sample.text, sample.home), sample.redacted)


if __name__ == "__main__":
    absltest.main()
