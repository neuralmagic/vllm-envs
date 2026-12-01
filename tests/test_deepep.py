import json
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from unittest.mock import patch

from vllm_envs.config import Config
from vllm_envs.deepep import (
    DeepEPResolution,
    _nccl_lib_dir,
    _nccl_override,
    _prepare_sources,
    resolve as resolve_deepep,
    sync_deepep,
)
from vllm_envs.registry import read_marker, write_marker
from vllm_envs.treefacts import TreeFacts
from vllm_envs.workarounds import RULES
from vllm_envs.store import read_meta


def rule_effects(rule_id: str) -> tuple:
    return next(r for r in RULES if r.id == rule_id).then


def sync_for_tree(cfg: Config, root: Path, venv: Path, venv_hash: str) -> None:
    sync_deepep(replace(cfg, platform="cuda"), root, venv, venv_hash)


NCCL_OVERRIDES = tuple(e.spec for e in rule_effects("deepep-nccl-override"))


INSTALLER = """\
DEEPEP_COMMIT_HASH=${DEEPEP_COMMIT_HASH:-"script-ref"}
NVSHMEM_VER=${NVSHMEM_VER:-"3.3.24"}
"""


class DeepEPResolutionTest(unittest.TestCase):
    def setUp(self):
        self.run_mock = self.enterContext(
            patch(
                "vllm_envs.deepep.run",
                return_value=SimpleNamespace(stdout=""),
            )
        )

    def make_root(self) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        installer = root / "tools" / "ep_kernels" / "install_python_libraries.sh"
        installer.parent.mkdir(parents=True)
        installer.write_text(INSTALLER)
        return root

    def resolve(self, root: Path, venv_hash: str = "venv-hash"):
        facts = TreeFacts(root, "cuda", None, "x86_64")
        return resolve_deepep(venv_hash, facts=facts)

    def test_uses_centralized_docker_pin(self):
        root = self.make_root()
        versions = root / "docker" / "versions.json"
        versions.parent.mkdir()
        versions.write_text(
            json.dumps({"variable": {"DEEPEP_COMMIT_HASH": {"default": "docker-ref"}}})
        )

        resolution = self.resolve(root)

        self.assertEqual(resolution.ref, "docker-ref")

    def test_uses_docker_deepep_architectures(self):
        root = self.make_root()
        dockerfile = root / "docker" / "Dockerfile"
        dockerfile.parent.mkdir()
        dockerfile.write_text("export TORCH_CUDA_ARCH_LIST='9.0a 10.0a'\n")

        resolution = self.resolve(root)

        self.assertEqual(resolution.cuda_arch_list, "9.0a 10.0a")

    def test_resolves_variable_indirected_docker_architectures(self):
        root = self.make_root()
        dockerfile = root / "docker" / "Dockerfile"
        dockerfile.parent.mkdir()
        dockerfile.write_text(
            "    DEEPEP_ARCH_LIST='9.0a 10.0a' && \\\n"
            "    if [ ... ]; then \\\n"
            '        DEEPEP_ARCH_LIST="$DEEPEP_ARCH_LIST 10.3a"; \\\n'
            "    fi && \\\n"
            '    export TORCH_CUDA_ARCH_LIST="$DEEPEP_ARCH_LIST" && \\\n'
        )

        resolution = self.resolve(root)

        self.assertEqual(resolution.cuda_arch_list, "9.0a 10.0a")

    def test_explicit_architecture_override_wins(self):
        root = self.make_root()

        with patch.dict("os.environ", {"TORCH_CUDA_ARCH_LIST": "10.0"}):
            resolution = self.resolve(root)

        self.assertEqual(resolution.cuda_arch_list, "10.0")

    def test_adds_local_cuda_architecture_to_docker_targets(self):
        root = self.make_root()
        dockerfile = root / "docker" / "Dockerfile"
        dockerfile.parent.mkdir()
        dockerfile.write_text("export TORCH_CUDA_ARCH_LIST='9.0a 10.0a'\n")
        self.run_mock.return_value = SimpleNamespace(stdout="10.3\n10.3\n")

        resolution = self.resolve(root)

        self.assertEqual(resolution.cuda_arch_list, "9.0a 10.0a 10.3a")

    def test_resolution_carries_fired_rule_effects(self):
        root = self.make_root()
        installer = root / "tools" / "ep_kernels" / "install_python_libraries.sh"
        installer.write_text(INSTALLER + 'PPLX_COMMIT_HASH=${PPLX_COMMIT_HASH:-"12cecfd"}\n')
        before = self.resolve(root)
        versions = root / "docker" / "versions.json"
        versions.parent.mkdir()
        versions.write_text(
            json.dumps({"variable": {"NCCL_VERSION": {"default": "2.30.7"}}})
        )

        after = self.resolve(root)

        self.assertEqual(before.pplx_ref, "12cecfd")
        self.assertEqual(before.patches, rule_effects("pplx-with-tests-flag"))
        self.assertEqual(before.overrides, ())
        self.assertEqual(after.overrides, NCCL_OVERRIDES)

    def test_falls_back_to_installer_pin(self):
        root = self.make_root()

        resolution = self.resolve(root)

        self.assertEqual(resolution.ref, "script-ref")

    def test_uses_docker_nccl_pin(self):
        root = self.make_root()
        versions = root / "docker" / "versions.json"
        versions.parent.mkdir()
        versions.write_text(
            json.dumps({"variable": {"NCCL_VERSION": {"default": "2.30.7"}}})
        )

        resolution = self.resolve(root)

        self.assertEqual(resolution.nccl_version, "2.30.7")

    def test_nccl_pin_changes_layer_key(self):
        root = self.make_root()
        versions = root / "docker" / "versions.json"
        versions.parent.mkdir()

        versions.write_text(
            json.dumps({"variable": {"NCCL_VERSION": {"default": "2.30.7"}}})
        )
        first = self.resolve(root)
        versions.write_text(
            json.dumps({"variable": {"NCCL_VERSION": {"default": "2.31.0"}}})
        )
        second = self.resolve(root)

        self.assertNotEqual(first.key, second.key)

    def test_venv_hash_changes_layer_key(self):
        root = self.make_root()

        first = self.resolve(root, "first")
        second = self.resolve(root, "second")

        self.assertNotEqual(first.key, second.key)

    def test_nccl_pin_is_absent_without_docker_versions(self):
        root = self.make_root()

        self.assertEqual(self.resolve(root).nccl_version, "")

    def test_commit_before_ep_installer_is_skipped(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        with patch("vllm_envs.deepep.run") as run_mock:
            sync_for_tree(Config(), root, root / ".venv", "venv-hash")

        run_mock.assert_not_called()

    def test_installer_without_pinned_ref_is_skipped_not_fatal(self):
        # 2025-05..2025-11: the installer existed but pinned no DeepEP ref
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        installer = root / "tools" / "ep_kernels" / "install_python_libraries.sh"
        installer.parent.mkdir(parents=True)
        installer.write_text("set -ex\npip3 install cmake torch ninja\n")

        with patch("vllm_envs.deepep.run") as run_mock:
            sync_for_tree(Config(), root, root / ".venv", "venv-hash")

        run_mock.assert_not_called()

    def test_toolkit_cuda_major_mismatching_torch_is_skipped(self):
        # 2025-12 commit pins torch cu129; the host only has CUDA 13.0.
        root = self.make_root()
        venv = root / ".venv"
        (venv / "lib" / "python3.12" / "site-packages"
         / "torch-2.9.0+cu129.dist-info").mkdir(parents=True)

        with (
            patch("vllm_envs.deepep._toolkit_cuda_major",
                  return_value=(Path("/usr/local/cuda"), "13")),
            patch("vllm_envs.deepep.resolve") as resolve_mock,
        ):
            sync_for_tree(Config(), root, venv, "venv-hash")

        resolve_mock.assert_not_called()


class DeepEPLayerIntegrationTest(unittest.TestCase):
    def test_historical_short_refs_are_prefetched_before_running_installer(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        installer = root / "install.sh"
        installer.write_text(
            'PPLX_COMMIT_HASH=${PPLX_COMMIT_HASH:-"12cecfd"}\n'
        )
        resolution = DeepEPResolution(
            "key", "73b6ea4", "10.3a", installer,
            pplx_ref="12cecfd", patches=rule_effects("pplx-with-tests-flag"),
        )

        def fake_fetch(repo, ref, dest, label):
            dest.mkdir(parents=True)
            if label == "pplx-kernels":
                (dest / "setup.py").write_text(
                    'cmake_args = ["-WITH_TESTS=OFF"]\n'
                )

        with patch("vllm_envs.deepep.fetch_ref", side_effect=fake_fetch) as fetch:
            _prepare_sources(resolution, root / "workspace")

        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(fetch.call_args_list[0].args[1], "12cecfd")
        self.assertEqual(fetch.call_args_list[1].args[1], "73b6ea4")
        setup = root / "workspace" / "pplx-kernels" / "setup.py"
        self.assertIn('"-DWITH_TESTS=OFF"', setup.read_text())

    def test_sync_reuses_complete_layer_and_rebuilds_when_installer_changes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        checkout = root / "checkout"
        venv = checkout / ".venv"
        installer = checkout / "tools" / "ep_kernels" / "install_python_libraries.sh"
        installer.parent.mkdir(parents=True)
        installer.write_text(INSTALLER)
        (venv / "bin").mkdir(parents=True)
        write_marker(checkout, {"name": "test"})
        cfg = Config(cache_dir=root / "cache")

        state = {
            "builds": 0,
            "installs": 0,
            "install_command": [],
        }
        site = venv / "lib" / "python3.13" / "site-packages"

        def fake_run(cmd, **kwargs):
            if cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd[0] == "bash":
                workspace = Path(cmd[cmd.index("--workspace") + 1])
                dist = workspace / "dist"
                dist.mkdir(parents=True)
                (dist / f"deep_ep-{state['builds']}.whl").touch()
                (dist / f"pplx_kernels-{state['builds']}.whl").touch()
                state["builds"] += 1
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd[:2] == [str(venv / "bin" / "python"), "-c"]:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd[:3] == ["uv", "pip", "install"]:
                (site / "deep_ep-0.dist-info").mkdir(parents=True, exist_ok=True)
                (site / "pplx_kernels-0.dist-info").mkdir(
                    parents=True, exist_ok=True
                )
                state["installs"] += 1
                state["install_command"] = cmd
                return subprocess.CompletedProcess(cmd, 0, "", "")
            self.fail(f"unexpected command: {cmd}")

        with (
            patch("vllm_envs.deepep.run", side_effect=fake_run),
            patch("vllm_envs.deepep.cuda_version", return_value="12.9"),
            patch("vllm_envs.deepep._toolkit_cuda_major",
                  return_value=(Path("/usr/local/cuda"), None)),
            patch("vllm_envs.deepep._prepare_sources"),
        ):
            sync_for_tree(cfg, checkout, venv, "venv-hash")
            first_hash = read_marker(checkout)["deepep_hash"]
            first_entry = cfg.store("ep-kernels") / first_hash

            self.assertTrue((first_entry / ".complete").exists())
            self.assertEqual(read_meta(first_entry)["deepep_ref"], "script-ref")
            self.assertEqual((state["builds"], state["installs"]), (1, 1))
            self.assertTrue(
                any("deep_ep-0.whl" in arg for arg in state["install_command"])
            )
            self.assertTrue(
                any("pplx_kernels-0.whl" in arg for arg in state["install_command"])
            )

            sync_for_tree(cfg, checkout, venv, "venv-hash")
            self.assertEqual((state["builds"], state["installs"]), (1, 1))

            installer.write_text(INSTALLER + "# changed installer behavior\n")
            sync_for_tree(cfg, checkout, venv, "venv-hash")

        second_hash = read_marker(checkout)["deepep_hash"]
        self.assertNotEqual(first_hash, second_hash)
        self.assertTrue((cfg.store("ep-kernels") / second_hash / ".complete").exists())
        self.assertEqual((state["builds"], state["installs"]), (2, 2))


class NcclOverrideTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.venv = self.root / ".venv"
        self.dest = self.root / "entry" / "nccl-override.txt"
        self.resolution = DeepEPResolution(
            key="key",
            ref="ref",
            cuda_arch_list="",
            installer=self.root / "installer.sh",
            nccl_version="2.30.7",
            overrides=NCCL_OVERRIDES,
        )

    def install_nccl(self, dist: str) -> None:
        site = self.venv / "lib" / "python3.12" / "site-packages"
        (site / dist).mkdir(parents=True)

    def test_writes_override_pinning_the_docker_nccl(self):
        self.install_nccl("nvidia_nccl_cu13-2.29.7.dist-info")

        override = _nccl_override(self.venv, self.resolution, self.dest)

        self.assertEqual(override, str(self.dest))
        self.assertEqual(self.dest.read_text(), "nvidia-nccl-cu13==2.30.7\n")

    def test_override_follows_the_venv_cuda_major(self):
        self.install_nccl("nvidia_nccl_cu12-2.27.3.dist-info")

        _nccl_override(self.venv, self.resolution, self.dest)

        self.assertEqual(self.dest.read_text(), "nvidia-nccl-cu12==2.30.7\n")

    def test_writes_override_even_when_already_installed(self):
        # torch's exact pin can still pull it back down mid-install.
        self.install_nccl("nvidia_nccl_cu13-2.30.7.dist-info")

        override = _nccl_override(self.venv, self.resolution, self.dest)

        self.assertEqual(override, str(self.dest))

    def test_no_override_without_an_nccl_wheel_in_the_venv(self):
        self.assertIsNone(_nccl_override(self.venv, self.resolution, self.dest))
        self.assertFalse(self.dest.exists())

    def test_nccl_lib_dir_comes_from_the_venv_wheel(self):
        lib = self.root / "site-packages" / "nvidia" / "nccl" / "lib"
        lib.mkdir(parents=True)

        with patch(
            "vllm_envs.deepep.run",
            return_value=SimpleNamespace(returncode=0, stdout=f"{lib}\n"),
        ):
            self.assertEqual(_nccl_lib_dir(self.venv), str(lib))

    def test_nccl_lib_dir_empty_when_wheel_is_absent(self):
        with patch(
            "vllm_envs.deepep.run",
            return_value=SimpleNamespace(returncode=0, stdout="\n"),
        ):
            self.assertEqual(_nccl_lib_dir(self.venv), "")

    def test_no_override_without_a_docker_pin(self):
        self.install_nccl("nvidia_nccl_cu13-2.29.7.dist-info")
        with patch("vllm_envs.deepep.run") as run_mock:
            override = _nccl_override(
                self.venv,
                DeepEPResolution(
                    key="key",
                    ref="ref",
                            cuda_arch_list="",
                    installer=self.resolution.installer,
                ),
                self.dest,
            )

        self.assertIsNone(override)
        run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
