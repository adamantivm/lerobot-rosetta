# Copyright 2025 Isaac Blankenau
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RosettaPolicyServer preload/cache behavior.

The wrapper must load the policy once (at preload or the first handshake) and
reuse it for identical (policy_type, path, device) requests, while rebuilding
the cheap pre/post processors on every handshake. No real weights, no CUDA:
the policy factory and processor factory are monkeypatched.
"""

import pickle
from types import SimpleNamespace

import pytest
from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import RemotePolicyConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.processor.rename_processor import RenameObservationsProcessorStep

from lerobot_rosetta import policy_server as ps


_CAM1 = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256))


class _FakePolicy:
    def __init__(self):
        self.config = SimpleNamespace(image_features={"observation.images.camera1": _CAM1})
        self.device = None

    def to(self, device):
        self.device = device
        return self


class _Recorder:
    """Counts from_pretrained and processor-factory calls via monkeypatch."""

    def __init__(self):
        self.loads: list[tuple[str, str]] = []
        self.processor_builds: list[dict] = []
        self.fail_paths: set[str] = set()
        # Rename map saved in the checkpoint's preprocessor (lerobot-train --rename_map).
        self.saved_rename_map: dict[str, str] = {}

    def get_policy_class(self, policy_type):
        recorder = self

        class _Cls:
            @staticmethod
            def from_pretrained(path):
                if path in recorder.fail_paths:
                    raise OSError(f"no such repo: {path}")
                recorder.loads.append((policy_type, path))
                return _FakePolicy()

        return _Cls

    def make_pre_post_processors(self, *args, **kwargs):
        self.processor_builds.append(kwargs)
        # Like the real factory: an override replaces the saved step config.
        override = kwargs.get("preprocessor_overrides", {}).get("rename_observations_processor")
        rename_map = override["rename_map"] if override else self.saved_rename_map
        pre = SimpleNamespace(steps=[RenameObservationsProcessorStep(rename_map=dict(rename_map))])
        return (pre, "post")


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(ps, "get_policy_class", rec.get_policy_class)
    monkeypatch.setattr(ps, "make_pre_post_processors", rec.make_pre_post_processors)
    return rec


@pytest.fixture
def server():
    return ps.RosettaPolicyServer(PolicyServerConfig(host="127.0.0.1", port=8080))


def _handshake(server, **overrides):
    spec_kwargs = dict(
        policy_type="act",
        pretrained_name_or_path="user/repo",
        lerobot_features={},
        actions_per_chunk=10,
        device="cpu",
    )
    spec_kwargs.update(overrides)
    request = SimpleNamespace(data=pickle.dumps(RemotePolicyConfig(**spec_kwargs)))
    context = SimpleNamespace(peer=lambda: "test-client")
    server.Ready(SimpleNamespace(), context)  # what RobotClient.start() does first
    return server.SendPolicyInstructions(request, context)


def test_identical_handshakes_load_once(recorder, server):
    _handshake(server)
    _handshake(server)
    assert recorder.loads == [("act", "user/repo")]
    # Processors are rebuilt per handshake (rename_map comes from the client).
    assert len(recorder.processor_builds) == 2


def test_preload_makes_first_handshake_a_cache_hit(recorder, server):
    server.preload("act", "user/repo", "cpu")
    assert recorder.loads == [("act", "user/repo")]
    _handshake(server)
    assert recorder.loads == [("act", "user/repo")]  # no second load
    assert server.policy is not None
    assert len(recorder.processor_builds) == 1


def test_changed_path_or_device_reloads(recorder, server):
    _handshake(server)
    _handshake(server, pretrained_name_or_path="user/other")
    _handshake(server, pretrained_name_or_path="user/other", device="cuda")
    assert recorder.loads == [
        ("act", "user/repo"),
        ("act", "user/other"),
        ("act", "user/other"),
    ]


def test_failed_load_is_not_cached(recorder, server):
    recorder.fail_paths.add("user/repo")
    with pytest.raises(OSError):
        _handshake(server)
    assert server._loaded_key is None

    recorder.fail_paths.clear()
    _handshake(server)  # same key must actually load now, not hit a stale cache
    assert recorder.loads == [("act", "user/repo")]


def test_unsupported_policy_type_rejected(recorder, server):
    with pytest.raises(ValueError, match="not supported"):
        server.preload("not_a_policy", "user/repo", "cpu")
    assert recorder.loads == []


_SAVED = {"observation.images.static": "observation.images.camera1"}


def test_empty_client_rename_map_keeps_checkpoint_map(recorder, server):
    # Rosetta's client never sends a rename_map; the checkpoint's must survive.
    recorder.saved_rename_map = _SAVED
    _handshake(server)
    overrides = recorder.processor_builds[-1]["preprocessor_overrides"]
    assert "rename_observations_processor" not in overrides
    assert server._rename_map == _SAVED


def test_client_rename_map_overrides_checkpoint_map(recorder, server):
    recorder.saved_rename_map = _SAVED
    client_map = {"observation.images.top": "observation.images.camera1"}
    _handshake(server, rename_map=client_map)
    overrides = recorder.processor_builds[-1]["preprocessor_overrides"]
    assert overrides["rename_observations_processor"] == {"rename_map": client_map}
    assert server._rename_map == client_map


def test_policy_image_features_include_robot_names(recorder, server):
    # The stock server resizes images by their robot key before the rename step.
    recorder.saved_rename_map = _SAVED
    _handshake(server)
    features = server.policy_image_features
    assert features["observation.images.camera1"] == _CAM1
    assert features["observation.images.static"] == _CAM1


def test_policy_image_features_unchanged_without_rename(recorder, server):
    _handshake(server)
    assert server.policy_image_features == {"observation.images.camera1": _CAM1}
