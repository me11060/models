import argparse
import importlib
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import tensorflow as tf

from official.core import exp_factory, task_factory
from official.modeling import hyperparams, performance

XLA = Path.home() / "xla/bazel-bin/xla"
ROOT = Path(__file__).resolve().parent


def register_experiment(name):
    # Import only the requested experiment's modules. Unrelated projects can
    # require optional dependencies or register conflicting flags.
    pattern = re.compile(
        r"""@exp_factory\.register_config_factory\(\s*['"]"""
        + re.escape(name)
        + r"""['"]\s*,?\s*\)"""
    )
    for path in (ROOT / "official").rglob("*.py"):
        if path.stem.endswith("_test") or not pattern.search(path.read_text()):
            continue
        module = path.relative_to(ROOT).with_suffix("")
        importlib.import_module(".".join(module.parts))
        if module.parts[1] == "projects":
            # Some projects register their tasks/backbones separately from configs.
            for parent in module.parents:
                if len(parent.parts) < 3:
                    break
                for entry in ("registry_imports", "train"):
                    if (ROOT / parent / (entry + ".py")).is_file():
                        importlib.import_module(".".join((*parent.parts, entry)))
                        return
        return
    raise ValueError(f"Unknown experiment: {name}")


def get_config(args):
    register_experiment(args.experiment)
    config = exp_factory.get_exp_config(args.experiment)
    for path in args.config_file:
        hyperparams.override_params_dict(config, str(path), is_strict=True)

    task = config.task
    if args.model_id is not None:
        model = task.model
        backbone = getattr(model, "backbone", None)
        if isinstance(backbone, hyperparams.OneOfConfig):
            backbone = backbone.get()
        for target in (getattr(model, "model_params", None), backbone, model):
            if hasattr(target, "model_id"):
                target.model_id = type(target.model_id)(args.model_id)
                break
            if hasattr(target, "model_name"):
                target.model_name = args.model_id
                break
        else:
            raise ValueError(f"{args.experiment} does not support --model_id")

    # The bare fine-tuning templates have no labels until a dataset is chosen.
    if (
        args.experiment.startswith("bert/sentence_prediction")
        and not task.model.num_classes
    ):
        print("No num_classes configured, using a binary classification head.")
        task.model.num_classes = 2
    if args.experiment == "bert/tagging" and not task.class_names:
        print("No class_names configured, using two tags.")
        task.class_names = ["O", "B"]
    return config


def input_specs(task, model, training):
    """Return the first model argument and auxiliary keyword inputs."""
    data = task.train_data
    cfg = task.model or task
    if hasattr(task, "sentencepiece_model_path") and hasattr(data, "max_seq_length"):
        tokens = tf.TensorSpec([1, data.max_seq_length], tf.int32)
        return {"inputs": tokens, "targets": tokens}, {}

    if hasattr(data, "seq_length") or hasattr(data, "seq_bucket_lengths"):
        length = getattr(data, "seq_length", None) or max(data.seq_bucket_lengths)
        tokens = tf.TensorSpec([1, length], tf.int32)
        inputs = dict.fromkeys(
            ("input_word_ids", "input_mask", "input_type_ids"), tokens
        )
        masked = getattr(data, "max_predictions_per_seq", None)
        if hasattr(data, "seq_bucket_lengths"):
            masked = task.validation_data.max_predictions_per_seq
        if masked:
            positions = tf.TensorSpec([1, masked], tf.int32)
            inputs["masked_lm_positions"] = positions
            if hasattr(cfg, "generator_encoder"):
                inputs["masked_lm_ids"] = positions
        return inputs, {}

    if getattr(data, "feature_shape", None):
        return {"image": tf.TensorSpec([1, *data.feature_shape], tf.float32)}, {}

    if hasattr(data, "feature_sizes") and hasattr(data, "max_frames"):
        frames = data.num_sample_frames or data.max_frames
        features = tf.TensorSpec([1, frames, sum(data.feature_sizes)], tf.float32)
        kwargs = {} if data.num_sample_frames else {"num_frames": tf.TensorSpec([1])}
        return features, kwargs

    size = list(getattr(cfg, "input_size", ()))
    if not size:
        raise ValueError(
            f"No fixed input size for {type(task).__name__}. "
            "Check the model and --config_file."
        )
    if hasattr(task, "patch_h") and hasattr(task, "masking_ratio"):
        h, w = size[0] // task.patch_h, size[1] // task.patch_w
        masked = int(h * w * task.masking_ratio)
        return {
            "patches": tf.TensorSpec([1, h, w, task.patch_h * task.patch_w * 3]),
            "masked_indices": tf.TensorSpec([1, masked], tf.int32),
            "unmasked_indices": tf.TensorSpec([1, h * w - masked], tf.int32),
        }, {}
    if None in size[:2]:
        size[:2] = getattr(data, "crop_size", None) or data.output_size
    if hasattr(cfg, "num_channels"):
        size.append(cfg.num_channels)
    elif len(size) == 2:
        size.append(3)
    images = tf.TensorSpec([1, *size], getattr(data, "dtype", "float32"))
    params = inspect.signature(model.call).parameters
    kwargs = {}
    if "image_shape" in params:
        kwargs["image_shape"] = tf.TensorSpec([1, 2], tf.float32)
    if training and "gt_boxes" in params:
        count = data.parser.max_num_instances
        kwargs["gt_boxes"] = tf.TensorSpec([1, count, 4], tf.float32)
        kwargs["gt_classes"] = tf.TensorSpec([1, count], tf.int32)
        if cfg.include_mask:
            crop = data.parser.mask_crop_size
            kwargs["gt_masks"] = tf.TensorSpec([1, count, crop, crop], tf.float32)
            if cfg.outer_boxes_scale > 1:
                kwargs["gt_outer_boxes"] = kwargs["gt_boxes"]
    return images, kwargs


def export(task, model, training):
    structure = input_specs(task, model, training)

    @tf.function(jit_compile=True, autograph=False)
    def forward(*args):
        inputs, kwargs = tf.nest.pack_sequence_as(structure, args)
        return model(inputs, training=training, **kwargs)

    # experimental_get_compiler_ir expects a flat sequence of TensorSpecs.
    specs = tf.nest.flatten(structure)
    concrete = forward.get_concrete_function(*specs)
    ir = forward.experimental_get_compiler_ir(*specs)
    bytecode = ir(stage="stablehlo_serialized")
    return concrete.graph.as_graph_def(), bytecode, ir(stage="stablehlo")


def optimize(bytecode):
    hlo = subprocess.run(
        [XLA / "hlo/tools/hlo-translate", "-mlir-to-hlo"],
        input=bytecode,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    try:
        result = subprocess.run(
            [
                XLA / "tools/hlo-opt",
                "--platform=cpu",
                "--format=hlo",
                "--stage=hlo",
                "-",
            ],
            input=hlo,
            capture_output=True,
            env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="0"),
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        sys.stderr.buffer.write(exc.stderr)
        raise
    rules = b"".join(
        line.split(b"[ALGSIMP_RULE]", 1)[1].strip() + b"\n"
        for line in result.stderr.splitlines()
        if b"[ALGSIMP_RULE]" in line
    )
    return hlo, result.stdout, result.stderr, rules


def log_directory(args):
    name = args.experiment.replace("/", "_")
    for path in args.config_file:
        name += "_" + path.stem
    if args.model_id is not None:
        name += "_" + args.model_id.replace("/", "_")
    return Path("algsimp_logs") / name


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment")
    parser.add_argument("--config_file", type=Path, action="append", default=[])
    parser.add_argument("--model_id")
    args = parser.parse_args()

    with tf.device("/CPU:0"):
        config = get_config(args)
        if config.runtime.mixed_precision_dtype:
            performance.set_mixed_precision_policy(config.runtime.mixed_precision_dtype)
        model = task_factory.get_task(config.task).build_model()
        training = True
        try:
            graph, bytecode, stablehlo = export(config.task, model, training)
        except (NotImplementedError, ValueError, TypeError, tf.errors.OpError) as exc:
            print(f"Training export failed: {exc}\nTrying inference.", file=sys.stderr)
            training = False
            graph, bytecode, stablehlo = export(config.task, model, training)

    before, after, stderr, rules = optimize(bytecode)
    logs = log_directory(args)
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "exported_program.txt").write_text(str(graph))
    (logs / "stablehlo.mlir").write_text(stablehlo)
    (logs / "stablehlo.mlir.bc").write_bytes(bytecode)
    (logs / "before.hlo").write_bytes(before)
    (logs / "after.hlo").write_bytes(after)
    (logs / "stderr.log").write_bytes(stderr)
    (logs / "rules.log").write_bytes(rules)


if __name__ == "__main__":
    main()
