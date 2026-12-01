from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from fastfib.utils.utils import get_args, parse_config


def _filled(cfg):
    """A packaged default with the values it leaves to the user: run folder, training sets, sigma_max."""
    cfg.exp_dir = "/tmp/fastfib-test"
    cfg.data.train_load_dir_list = [["/tmp/a", "/tmp/b"]]
    cfg.train_deblur.sigma_max = [6.0] * int(cfg.model_ndim)
    return cfg


def _parse_filled(path):
    """parse_config of a filled packaged default."""
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "config.yaml"
        OmegaConf.save(config=_filled(OmegaConf.load(path)), f=str(target))
        return parse_config(str(target))


class ConfigValidationTests(unittest.TestCase):
    def _config_path(self, name: str) -> Path:
        root = Path(__file__).resolve().parents[1]
        top_level = root / "config" / name
        if top_level.exists():
            return top_level
        return root / "src" / "fastfib" / "config" / name

    # The paths the Denoise page fills in, which command-line use must set (they are ??? in the templates).
    TEMPLATE_PATHS = [
        "exp_dir=/runs/example",
        "data.train_load_dir_list=[[/data/InLens,/data/ESB]]",
        "finetune.baseline_base_ckpt=/models/base.pt",
        "finetune.baseline_deblur_ckpt=/models/deblur.pt",
    ]

    def _load_template(self, name: str):
        return OmegaConf.merge(OmegaConf.load(self._config_path(name)), OmegaConf.from_dotlist(self.TEMPLATE_PATHS))

    def _parse_template(self, name: str, *, command: str | None = None):
        return parse_config(str(self._config_path(name)), overrides=self.TEMPLATE_PATHS, command=command)

    def _parse_temp_cfg(self, cfg, *, command: str | None = None):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.yaml"
            OmegaConf.save(config=cfg, f=str(path))
            return parse_config(str(path), command=command)

    def test_default_3d_config_is_the_current_recipe(self) -> None:
        cfg = _parse_filled(self._config_path("config_default.yaml"))
        self.assertEqual(cfg.model_ndim, 3)
        self.assertEqual(cfg.train.optim.optim, "muon")
        self.assertEqual(cfg.train.optim.base_lr, 1e-4)
        self.assertEqual((cfg.train.optim.total_steps, cfg.train_deblur.optim.total_steps), (100000, 100000))
        self.assertTrue(cfg.train.enable_validation)
        self.assertEqual((cfg.train.save_freq, cfg.train.val_freq), (1000, 1000))
        self.assertEqual((cfg.train_deblur.lambda_anchor, cfg.train_deblur.lambda_zero_consistency), (0.0, 0.5))
        self.assertEqual(cfg.train_deblur.sigma_ramp_steps, 5000)
        self.assertEqual(cfg.model.kernel_size, 3)
        self.assertEqual(cfg.train.detector_order, [0, 1])
        self.assertEqual(cfg.train_deblur.detector_order, [0, 1])
        self.assertEqual(cfg.inference.detector_order, [0, 1])

    def test_default_2d_config_parses(self) -> None:
        cfg = _parse_filled(self._config_path("config_default_2d.yaml"))
        self.assertEqual(cfg.model_ndim, 2)
        self.assertEqual(cfg.train.optim.optim, "muon")
        self.assertEqual((cfg.train.optim.total_steps, cfg.train_deblur.optim.total_steps), (20000, 20000))
        self.assertEqual((cfg.train.batch_size, cfg.train_deblur.batch_size), (128, 128))
        self.assertEqual(cfg.model.kernel_size, 5)

    def test_defaults_leave_sigma_max_to_the_user(self) -> None:
        for name in ("config_default.yaml", "config_default_2d.yaml"):
            self.assertEqual(
                OmegaConf.load(self._config_path(name)).train_deblur._get_node("sigma_max")._value(), "???"
            )

    def test_finetune_3d_config_parses(self) -> None:
        cfg = self._parse_template("config_finetune_3d.yaml", command="finetune")
        self.assertEqual(cfg.model_ndim, 3)
        self.assertTrue(cfg.finetune.base.enabled)
        self.assertTrue(cfg.finetune.deblur.enabled)
        self.assertEqual(cfg.finetune.base.detector_order, [0, 1])
        self.assertEqual(cfg.finetune.deblur.detector_order, [0, 1])
        self.assertEqual(cfg.inference.detector_order, [0, 1])
        self.assertFalse(cfg.finetune.base.enable_validation)
        self.assertFalse(cfg.finetune.deblur.enable_validation)
        self.assertEqual(cfg.finetune.base.optim.total_steps, 2000)
        self.assertEqual(cfg.finetune.deblur.optim.total_steps, 2000)
        self.assertEqual(cfg.finetune.base.optim.warmup_steps, 250)
        self.assertEqual(cfg.finetune.deblur.sigma_ramp_steps, 500)
        # The network and sigma_max come from the checkpoint; deblur is off unless a strength is set.
        self.assertNotIn("sigma_max", cfg.finetune.deblur)
        self.assertNotIn("model", cfg)
        self.assertEqual(cfg.inference.sigma, [0.0, 0.0, 0.0])
        self.assertEqual(cfg.inference.quantiles, [0.01, 0.98])

    def test_finetune_templates_refuse_unset_paths(self) -> None:
        for name in ("2d", "3d"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "required"):
                parse_config(str(self._config_path(f"config_finetune_{name}.yaml")), command="finetune")

    def test_base_only_inference_with_default_config_does_not_require_deblur_sigma_max(self) -> None:
        for name, sigma in (("config_default.yaml", "[0,0,0]"), ("config_default_2d.yaml", "[0,0]")):
            with self.subTest(name=name):
                parsed = parse_config(
                    str(self._config_path(name)),
                    overrides=[
                        "exp_dir=/runs/base-only",
                        "data.train_load_dir_list=[[/data/InLens,/data/ESB]]",
                        "inference.load_ckpt=/runs/base-only/train/last.pt",
                        f"inference.sigma={sigma}",
                    ],
                    command="inference",
                )
                self.assertTrue(all(v == 0.0 for v in parsed.inference.sigma))

    def test_optim_warmup_and_halt_steps_bounds_are_validated(self) -> None:
        from fastfib.optim.optim import adjust_learning_rate

        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.total_steps = 100
        cfg.train.optim.warmup_steps = 100
        with self.assertRaisesRegex(ValueError, "warmup_steps.*must be smaller than"):
            self._parse_temp_cfg(cfg, command="train")

        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.total_steps = 100
        cfg.train.optim.warmup_steps = 10
        cfg.train.halt_steps = 101
        with self.assertRaisesRegex(ValueError, "halt_steps.*must be <="):
            self._parse_temp_cfg(cfg, command="train")

        bad_section = OmegaConf.create(
            {"batch_size": 1, "optim": {"base_lr": 1e-3, "min_lr": 0.0, "warmup_steps": 10, "total_steps": 10}}
        )
        with self.assertRaisesRegex(ValueError, "warmup_steps.*must be smaller than"):
            adjust_learning_rate(object(), 5, bad_section)

    def test_2d_and_3d_templates_differ_only_in_run_settings(self) -> None:
        two = OmegaConf.to_container(self._load_template("config_finetune_2d.yaml"))
        three = OmegaConf.to_container(self._load_template("config_finetune_3d.yaml"))
        for template in (two, three):
            self.assertNotIn("model", template)
            self.assertNotIn("sigma_max", template["finetune"]["deblur"])
        # How the job runs: dimension, patches, batch sizes, memory layout and the zero deblur strength.
        run_settings = [
            ("model_ndim",),
            ("data", "patch_shape"),
            ("data", "patch_overlap"),
            ("data", "patch_extra_pad"),
            ("finetune", "base", "batch_size"),
            ("finetune", "base", "channels_last_3d"),
            ("finetune", "deblur", "batch_size"),
            ("finetune", "deblur", "channels_last_3d"),
            ("inference", "batch_size"),
            ("inference", "sigma"),
        ]
        for path in run_settings:
            for template in (two, three):
                node = template
                for key in path[:-1]:
                    node = node[key]
                del node[path[-1]]
        self.assertEqual(two, three)

    def test_finetune_2d_config_parses_with_deblur(self) -> None:
        cfg = self._parse_template("config_finetune_2d.yaml", command="finetune")
        self.assertEqual(cfg.model_ndim, 2)
        self.assertTrue(cfg.finetune.base.enabled)
        self.assertTrue(cfg.finetune.deblur.enabled)
        self.assertFalse(cfg.finetune.base.channels_last_3d)
        self.assertFalse(cfg.finetune.deblur.channels_last_3d)
        self.assertEqual(cfg.inference.sigma, [0.0, 0.0])

    def test_finetune_config_is_valid_for_inference_command(self) -> None:
        cfg = self._load_template("config_finetune_3d.yaml")
        # Any strength is accepted here: inference checks it against the checkpoint's recorded sigma_max.
        cfg.inference.sigma = [6, 6, 6]
        parsed = self._parse_temp_cfg(cfg, command="inference")
        self.assertEqual(parsed.inference.sigma, [6.0, 6.0, 6.0])

    def test_finetune_deblur_sigma_max_is_refused(self) -> None:
        # Fine-tuning takes sigma_max from the checkpoint's record; the key is unknown to the stage.
        cfg = self._load_template("config_finetune_3d.yaml")
        cfg.finetune.deblur.sigma_max = [6, 6, 6]
        with self.assertRaisesRegex(ValueError, "Unknown config key\\(s\\): finetune\\.deblur\\.sigma_max\\."):
            self._parse_temp_cfg(cfg, command="finetune")

    def test_unknown_keys_are_refused_in_every_section(self) -> None:
        for key in (
            "train.shard_shuffle",
            "inference.save_single_file",
            "from_streamlit",
            "optim",
            "model.sigma_max",
            "train_deblur.optim.beta1",
            "data.load_dir_list",
        ):
            with self.subTest(key=key):
                cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
                OmegaConf.update(cfg, key, 1, force_add=True)
                with self.assertRaisesRegex(ValueError, f"Unknown config key\\(s\\): {key.replace('.', '[.]')}\\."):
                    self._parse_temp_cfg(cfg)

    def test_the_server_set_inference_keys_are_accepted(self) -> None:
        cfg = self._load_template("config_finetune_3d.yaml")
        cfg.inference.output_dir = "/runs/denoised"
        cfg.inference.output_bits = 16
        cfg.inference.compress = True
        parsed = self._parse_temp_cfg(cfg, command="inference")
        self.assertEqual((parsed.inference.output_dir, parsed.inference.output_bits), ("/runs/denoised", 16))
        self.assertTrue(parsed.inference.compress)
        # Unset, the planes go to <inference_dir>/output.
        self.assertEqual(self._parse_template("config_finetune_3d.yaml", command="inference").inference.output_dir, "")

    def test_every_packaged_and_template_config_validates(self) -> None:
        root = Path(__file__).resolve().parents[1]
        yamls = sorted((root / "config").glob("*.yaml")) + sorted((root / "src" / "fastfib" / "config").glob("*.yaml"))
        self.assertEqual(
            [path.name for path in yamls],
            ["config_finetune_2d.yaml", "config_finetune_3d.yaml", "config_default.yaml", "config_default_2d.yaml"],
        )
        for path in yamls:
            commands = (
                ("finetune", "inference", "preprocess")
                if "finetune" in path.name
                else (None, "train", "train_deblur", "inference", "preprocess")
            )
            for command in commands:
                with self.subTest(config=path.name, command=command):
                    cfg = OmegaConf.load(path)
                    if "finetune" in path.name:
                        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(self.TEMPLATE_PATHS))
                    else:
                        cfg = _filled(cfg)
                    parsed = self._parse_temp_cfg(cfg, command=command)
                    self.assertTrue(parsed.non_interactive)
                    self.assertEqual(parsed.dashboard, "disabled")

    def test_counts_and_mixed_precision_must_have_their_type(self) -> None:
        cases = [
            ("train.batch_size", 0, "train\\.batch_size must be > 0"),
            ("train.print_freq", 2.5, "train\\.print_freq must be an integer"),
            ("train.save_freq", "1000", "train\\.save_freq must be an integer"),
            ("train.num_workers", -1, "train\\.num_workers must be >= 0"),
            ("data.max_workers", 0, "data\\.max_workers must be > 0"),
            ("inference.max_save_workers", 0, "inference\\.max_save_workers must be > 0"),
            ("train.mixed_precision", "false", "train\\.mixed_precision must be true or false"),
        ]
        for key, value, message in cases:
            with self.subTest(key=key):
                cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
                OmegaConf.update(cfg, key, value)
                with self.assertRaisesRegex(ValueError, message):
                    self._parse_temp_cfg(cfg)

    def test_sample_shuffle_initial_must_be_positive_with_a_buffer(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.sample_shuffle_initial = 0
        with self.assertRaisesRegex(ValueError, "train\\.sample_shuffle_initial must be > 0"):
            self._parse_temp_cfg(cfg, command="train")
        cfg.train.sample_shuffle_buffer = 0
        self.assertEqual(self._parse_temp_cfg(cfg, command="train").train.sample_shuffle_initial, 0)

    def test_only_adamw_and_muon_are_accepted(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.optim = "adam"
        with self.assertRaisesRegex(ValueError, "train\\.optim\\.optim must be 'adamw' or 'muon'"):
            self._parse_temp_cfg(cfg)

    def test_model_section_is_required_only_to_train_a_new_model(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        del cfg.model
        with self.assertRaisesRegex(ValueError, "model section is required"):
            self._parse_temp_cfg(cfg, command="train")
        # Inference and fine-tuning read the network from the checkpoint.
        parsed = self._parse_temp_cfg(cfg, command="inference")
        self.assertNotIn("model", parsed)
        self.assertNotIn("model", self._parse_template("config_finetune_2d.yaml", command="finetune"))

    def test_model_section_is_not_read_outside_training(self) -> None:
        cfg = self._load_template("config_finetune_3d.yaml")
        cfg.model = {"kernel_size": "unused"}
        parsed = self._parse_temp_cfg(cfg, command="finetune")
        self.assertEqual(parsed.model.kernel_size, "unused")

    def test_preprocess_command_does_not_require_train_section(self) -> None:
        cfg = OmegaConf.create(
            {
                "model_ndim": 3,
                "data": {
                    "dataset_dir": "/tmp/dataset",
                    "train_load_dir_list": [["/tmp/a", "/tmp/b"]],
                    "validation_load_dir_list": [],
                    "test_load_dir_list": [],
                    "patch_shape": [128, 128, 128],
                    "patch_overlap": [32, 32, 32],
                    "patch_extra_pad": [16, 16, 16],
                    "num_shard_writers": 4,
                    "samples_per_shard": 256,
                },
                "model": {
                    "condition_on_input_stats": True,
                },
            }
        )

        parsed = self._parse_temp_cfg(cfg, command="preprocess")

        self.assertEqual(parsed.data.patch_shape, [128, 128, 128])

    def test_finetune_rejects_disabled_base_and_deblur(self) -> None:
        cfg = self._load_template("config_finetune_3d.yaml")
        cfg.finetune.base.enabled = False
        cfg.finetune.deblur.enabled = False
        with self.assertRaisesRegex(ValueError, "At least one fine-tune stage"):
            self._parse_temp_cfg(cfg, command="finetune")

    def test_finetune_rejects_resume_and_init_on_same_stage(self) -> None:
        cfg = self._load_template("config_finetune_3d.yaml")
        cfg.finetune.base.load_ckpt = "/tmp/base-resume.pt"
        with self.assertRaisesRegex(ValueError, "finetune\\.base\\.load_ckpt"):
            self._parse_temp_cfg(cfg, command="finetune")

    def test_train_command_does_not_require_train_deblur_section(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        del cfg.train_deblur
        del cfg.inference.sigma

        parsed = self._parse_temp_cfg(cfg, command="train")

        self.assertEqual(parsed.train.optim.optim, "muon")

    def test_full_config_requires_train_deblur_section(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        del cfg.train_deblur
        with self.assertRaisesRegex(ValueError, "train_deblur section is required"):
            self._parse_temp_cfg(cfg)

    def test_train_deblur_command_requires_base_ckpt(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train_deblur.base_ckpt = ""
        with self.assertRaisesRegex(ValueError, "train_deblur\\.base_ckpt is required"):
            self._parse_temp_cfg(cfg, command="train_deblur")

    def test_train_deblur_detector_order_defaults_to_train(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.detector_order = [1, 0]
        del cfg.train_deblur.detector_order

        parsed = self._parse_temp_cfg(cfg, command="train_deblur")

        self.assertEqual(parsed.train_deblur.detector_order, [1, 0])

    def test_detector_order_must_be_a_two_detector_permutation(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.detector_order = [1, 1]
        with self.assertRaisesRegex(ValueError, "train\\.detector_order must be \\[0, 1\\] or \\[1, 0\\]"):
            self._parse_temp_cfg(cfg, command="train")

    def test_2d_config_requires_patch_depth_of_one(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default_2d.yaml")))
        cfg.data.patch_shape[0] = 2
        with self.assertRaisesRegex(ValueError, "patch_shape\\[0\\]"):
            self._parse_temp_cfg(cfg)

    def test_2d_config_requires_two_sigma_max_values(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default_2d.yaml")))
        cfg.train_deblur.sigma_max = [2, 2, 2]
        with self.assertRaisesRegex(ValueError, "train_deblur\\.sigma_max must have 2"):
            self._parse_temp_cfg(cfg)

    def test_3d_config_requires_three_sigma_max_values(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train_deblur.sigma_max = [6, 6]
        with self.assertRaisesRegex(ValueError, "train_deblur\\.sigma_max must have 3"):
            self._parse_temp_cfg(cfg)

    def test_2d_inference_sigma_requires_two_values(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default_2d.yaml")))
        cfg.inference.sigma = [2, 2, 2]
        with self.assertRaisesRegex(ValueError, "inference\\.sigma must have 2"):
            self._parse_temp_cfg(cfg)

    def test_condition_on_input_stats_must_be_boolean(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.model.condition_on_input_stats = "notabool"
        with self.assertRaisesRegex(ValueError, "model\\.condition_on_input_stats must be a boolean"):
            self._parse_temp_cfg(cfg)

    def test_model_network_values_must_be_positive_integers(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.model.kernel_size = 0
        with self.assertRaisesRegex(ValueError, "model\\.kernel_size must be a positive integer"):
            self._parse_temp_cfg(cfg, command="train")

    def test_lambda_zero_consistency_must_be_non_negative(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train_deblur.lambda_zero_consistency = -0.1
        with self.assertRaisesRegex(
            ValueError,
            "train_deblur\\.lambda_zero_consistency must be >= 0.0",
        ):
            self._parse_temp_cfg(cfg)

    def test_fourier_blur_pad_sigma_must_be_supported(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train_deblur.fourier_blur_pad_sigma = 7
        with self.assertRaisesRegex(
            ValueError,
            "train_deblur\\.fourier_blur_pad_sigma must be one of: 4, 5, 6",
        ):
            self._parse_temp_cfg(cfg)

    def test_model_ndim_must_be_integer(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.model_ndim = "3"
        with self.assertRaisesRegex(ValueError, "model_ndim must be an integer"):
            self._parse_temp_cfg(cfg)

    def test_model_ndim_must_be_2_or_3(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.model_ndim = 4
        with self.assertRaisesRegex(ValueError, "model_ndim must be 2 or 3"):
            self._parse_temp_cfg(cfg)

    def test_train_shuffle_defaults_parse(self) -> None:
        cfg = _parse_filled(self._config_path("config_default.yaml"))
        self.assertGreaterEqual(cfg.train.sample_shuffle_buffer, 0)
        self.assertGreaterEqual(cfg.train.sample_shuffle_initial, 0)
        self.assertGreaterEqual(cfg.train.val_freq, 1)
        self.assertGreaterEqual(cfg.train_deblur.lambda_zero_consistency, 0.0)
        self.assertGreaterEqual(cfg.train_deblur.sigma_ramp_steps, 0)
        self.assertEqual(cfg.train_deblur.fourier_blur_pad_sigma, 5)
        self.assertGreater(cfg.train.clip_grad, 0.0)
        self.assertTrue(cfg.train.compile)
        self.assertTrue(cfg.train_deblur.compile)
        self.assertTrue(cfg.inference.compile)
        self.assertEqual(cfg.inference.quantiles, [0.01, 0.98])

    def test_inference_quantiles_can_be_configured(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.inference.quantiles = [0.05, 0.95]
        parsed = self._parse_temp_cfg(cfg)

        self.assertEqual(parsed.inference.quantiles, [0.05, 0.95])

    def test_inference_quantiles_default_when_missing(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        del cfg.inference.quantiles
        parsed = self._parse_temp_cfg(cfg)

        self.assertEqual(parsed.inference.quantiles, [0.01, 0.98])

    def test_inference_quantiles_must_have_two_values(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.inference.quantiles = [0.01, 0.5, 0.98]
        with self.assertRaisesRegex(ValueError, "inference\\.quantiles must have exactly 2 values"):
            self._parse_temp_cfg(cfg)

    def test_train_shuffle_buffer_must_be_non_negative(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.sample_shuffle_buffer = -1
        with self.assertRaisesRegex(ValueError, "train\\.sample_shuffle_buffer must be >= 0"):
            self._parse_temp_cfg(cfg)

    def test_fused_adamw_defaults_for_adamw(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.optim = "adamw"
        cfg.train.optim.fused_adamw = True
        cfg = self._parse_temp_cfg(cfg)
        self.assertTrue(cfg.train.optim.fused_adamw)
        self.assertFalse(cfg.train.optim.capturable)

    def test_fused_adamw_must_be_boolean(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.fused_adamw = "notabool"
        with self.assertRaisesRegex(ValueError, "train\\.optim\\.fused_adamw must be a boolean"):
            self._parse_temp_cfg(cfg)

    def test_capturable_must_be_boolean(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.capturable = "notabool"
        with self.assertRaisesRegex(ValueError, "train\\.optim\\.capturable must be a boolean"):
            self._parse_temp_cfg(cfg)

    def test_fused_adamw_rejected_for_muon(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.fused_adamw = True
        with self.assertRaisesRegex(ValueError, "train\\.optim\\.fused_adamw can only be enabled"):
            self._parse_temp_cfg(cfg)

    def test_muon_lr_ratio_defaults_to_one(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        del cfg.train.optim.muon_lr_ratio
        parsed = self._parse_temp_cfg(cfg)

        self.assertEqual(parsed.train.optim.optim, "muon")
        self.assertFalse(parsed.train.optim.fused_adamw)
        self.assertEqual(parsed.train.optim.muon_lr_ratio, 1.0)

    def test_muon_momentum_must_be_less_than_one(self) -> None:
        cfg = _filled(OmegaConf.load(self._config_path("config_default.yaml")))
        cfg.train.optim.optim = "muon"
        cfg.train.optim.muon_momentum = 1.0
        with self.assertRaisesRegex(ValueError, "train\\.optim\\.muon_momentum must be < 1.0"):
            self._parse_temp_cfg(cfg)

    def test_parse_config_accepts_dotlist_overrides(self) -> None:
        cfg = parse_config(
            str(self._config_path("config_default.yaml")),
            overrides=[
                "exp_dir=/tmp/fastfib-test",
                "data.train_load_dir_list=[[/tmp/a,/tmp/b]]",
                "train_deblur.sigma_max=[6,6,6]",
                "inference.experiment_index=4",
                "inference.quantiles=[0.05,0.95]",
            ],
        )
        self.assertEqual(cfg.inference.experiment_index, 4)
        self.assertEqual(cfg.inference.quantiles, [0.05, 0.95])

    def test_get_args_parses_double_dash_dot_overrides(self) -> None:
        args = get_args(
            [
                "--config",
                str(self._config_path("config_default.yaml")),
                "--inference.experiment_index",
                "4",
                "--train.mixed_precision",
                "false",
            ]
        )
        self.assertEqual(
            args.overrides,
            ["inference.experiment_index=4", "train.mixed_precision=false"],
        )

    def test_get_args_parses_equals_overrides(self) -> None:
        args = get_args(
            [
                "--config",
                str(self._config_path("config_default.yaml")),
                "--inference.experiment_index=4",
                "train.mixed_precision=false",
            ]
        )
        self.assertEqual(
            args.overrides,
            ["inference.experiment_index=4", "train.mixed_precision=false"],
        )


class SetupRunTests(unittest.TestCase):
    def test_a_web_run_that_resumes_keeps_its_folder_and_any_other_starts_over(self) -> None:
        from fastfib.utils.utils import setup_run

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "train"
            self.assertTrue(setup_run(folder, OmegaConf.create({}), non_interactive=True))
            (folder / "000999.pt").write_bytes(b"checkpoint")
            cfg = OmegaConf.create({"train": {"load_ckpt": str(folder / "last.pt")}})
            self.assertFalse(setup_run(folder, cfg, non_interactive=True))
            self.assertTrue((folder / "000999.pt").is_file())

            cfg.train.load_ckpt = ""
            self.assertTrue(setup_run(folder, cfg, non_interactive=True))
            self.assertFalse((folder / "000999.pt").exists())
            self.assertTrue((folder / "config.yaml").is_file())

    def test_a_folder_fastfib_did_not_create_is_never_deleted(self) -> None:
        from unittest.mock import patch

        from fastfib.outputs import OutputNotReplaceable
        from fastfib.utils.utils import setup_run

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "my_data"
            folder.mkdir()
            (folder / "slice_0001.tif").write_bytes(b"data")
            cfg = OmegaConf.create({"train": {"load_ckpt": ""}})
            with self.assertRaises(OutputNotReplaceable) as refused:
                setup_run(folder, cfg, non_interactive=True)
            self.assertIn("was not written by FastFIB", str(refused.exception))
            # Answering "yes" to the overwrite question does not change that.
            with patch("fastfib.utils.utils.prompt", return_value=True), self.assertRaises(OutputNotReplaceable):
                setup_run(folder, cfg, non_interactive=False)
            self.assertEqual((folder / "slice_0001.tif").read_bytes(), b"data")
            self.assertFalse((folder / "config.yaml").exists())

    def test_an_empty_folder_is_taken_over(self) -> None:
        from fastfib.outputs import marked_kind
        from fastfib.utils.utils import setup_run

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "new_run"
            folder.mkdir()
            self.assertTrue(setup_run(folder, OmegaConf.create({}), non_interactive=True))
            self.assertEqual(marked_kind(folder), "run")

    def test_a_run_folder_holding_an_input_of_the_run_is_not_deleted(self) -> None:
        from fastfib.outputs import OutputNotReplaceable
        from fastfib.utils.utils import setup_run

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "train"
            self.assertTrue(setup_run(folder, OmegaConf.create({}), non_interactive=True))
            base = folder / "last.pt"
            base.write_bytes(b"base model")
            with self.assertRaises(OutputNotReplaceable) as refused:
                setup_run(folder, OmegaConf.create({}), non_interactive=True, inputs=[None, "", base])
            self.assertIn("contains an input of this run", str(refused.exception))
            self.assertEqual(base.read_bytes(), b"base model")
            # The same folder without that input is replaced as before.
            self.assertTrue(
                setup_run(folder, OmegaConf.create({}), non_interactive=True, inputs=[Path(tmp) / "other.pt"])
            )
            self.assertFalse(base.exists())

    def test_declining_to_overwrite_stops_with_a_plain_message(self) -> None:
        from unittest.mock import patch

        from fastfib.utils.utils import setup_run

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "inference"
            folder.mkdir()
            with patch("fastfib.utils.utils.prompt", return_value=False), self.assertRaises(SystemExit) as stop:
                setup_run(folder, OmegaConf.create({}), resumable=False)
            self.assertEqual(str(stop.exception.code), f"Not overwriting {folder}; stopped.")
            self.assertTrue(folder.is_dir())


if __name__ == "__main__":
    unittest.main()
