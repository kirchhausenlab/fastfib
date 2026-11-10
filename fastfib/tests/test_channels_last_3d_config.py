from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from fastfib.utils.utils import parse_config


def _filled(cfg):
    """A packaged default with the values it leaves to the user: run folder, training sets, sigma_max."""
    cfg.exp_dir = "/tmp/fastfib-test"
    cfg.data.train_load_dir_list = [["/tmp/a", "/tmp/b"]]
    cfg.train_deblur.sigma_max = [6.0] * int(cfg.model_ndim)
    return cfg


class ChannelsLast3dConfigTests(unittest.TestCase):
    def _config_path(self, name: str) -> Path:
        root = Path(__file__).resolve().parents[1]
        top_level = root / "config" / name
        if top_level.exists():
            return top_level
        return root / "src" / "fastfib" / "config" / name

    def _parse_temp_cfg(self, cfg):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.yaml"
            OmegaConf.save(config=cfg, f=str(path))
            return parse_config(str(path))

    def test_channels_last_3d_is_on_in_the_3d_recipe(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        parsed = self._parse_temp_cfg(cfg)
        self.assertTrue(parsed.train.channels_last_3d)

    def test_channels_last_3d_accepts_true_for_3d(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.channels_last_3d = True
        parsed = self._parse_temp_cfg(cfg)
        self.assertTrue(parsed.train.channels_last_3d)

    def test_channels_last_3d_rejected_for_2d(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default_2d.yaml")))
        cfg.train.channels_last_3d = True
        with self.assertRaisesRegex(
            ValueError,
            "train\\.channels_last_3d can only be enabled when model_ndim=3",
        ):
            self._parse_temp_cfg(cfg)


if __name__ == "__main__":
    unittest.main()
