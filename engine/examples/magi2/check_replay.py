# SPDX-License-Identifier: Apache-2.0
"""Check capture, replay, and mismatch handling without weights or a GPU."""
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from inferssd_magi2_replay import replay_inputs


@dataclass
class Guidance:
    scale: float = 3.0


@dataclass
class Request:
    latent: torch.Tensor
    audio_latent: torch.Tensor
    txt_feat: torch.Tensor
    null_txt_feat: torch.Tensor
    cfg_config: Guidance
    audio_t_list: tuple = (1.0,)
    video_t_list: tuple = (1.0,)
    ref_audio_feat: torch.Tensor = None
    ref_image_feat: torch.Tensor = None
    ref_video_feat: torch.Tensor = None


class ReplayTest(unittest.TestCase):
    def test_round_trip(self):
        request = Request(torch.randn(2), torch.randn(3), torch.ones(4), torch.zeros(4), Guidance())
        with TemporaryDirectory() as root:
            path = Path(root) / "capture.safetensors"
            self.assertIs(replay_inputs(request, path, None), request)
            with self.assertRaises(FileExistsError):
                replay_inputs(request, path, None)
            other = replace(request, latent=torch.zeros(2), txt_feat=torch.zeros(4))
            result = replay_inputs(other, None, path)
            for name in ("latent", "audio_latent", "txt_feat", "null_txt_feat"):
                self.assertTrue(torch.equal(getattr(request, name), getattr(result, name)))
            for change in ({"audio_t_list": (0.5,)}, {"cfg_config": Guidance(4.0)},
                           {"latent": torch.ones(3)}, {"txt_feat": torch.ones(4).half()},
                           {"ref_image_feat": torch.ones(1)}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    replay_inputs(replace(request, **change), None, path)


if __name__ == "__main__":
    unittest.main()
