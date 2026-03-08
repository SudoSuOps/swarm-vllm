#!/usr/bin/env python3
"""Fix missing vision_config in Qwen3.5 merged models for vLLM.

Unsloth's merge process strips vision_config from config.json.
vLLM needs it because Qwen3.5 uses Qwen3_5ForConditionalGeneration
(VL architecture) even for text-only fine-tunes.

Usage:
    python3 fix_vision_config.py /path/to/merged/model/ --base Qwen/Qwen3.5-9B
    python3 fix_vision_config.py /path/to/merged/model/ --base /path/to/base/model/
    python3 fix_vision_config.py /path/to/merged/model/ --hidden-size 4096  # manual

The critical field is out_hidden_size — it must match the text model's hidden_size:
    9B:  out_hidden_size = 4096
    27B: out_hidden_size = 5120
"""

import argparse
import json
import sys
from pathlib import Path


# Default vision configs for known Qwen3.5 model sizes
VISION_CONFIGS = {
    4096: {  # 9B (text hidden_size = 4096)
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_5",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 4096,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    5120: {  # 27B (text hidden_size = 5120)
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_5",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 5120,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}


def main():
    parser = argparse.ArgumentParser(description="Fix vision_config for Qwen3.5 vLLM serving")
    parser.add_argument("model_dir", help="Path to merged model directory")
    parser.add_argument("--base", help="Base model path or HF name (reads vision_config from it)")
    parser.add_argument("--hidden-size", type=int, help="Text model hidden_size (auto-detected if not set)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would change without writing")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    config_path = model_dir / "config.json"

    if not config_path.exists():
        print(f"ERROR: {config_path} not found")
        sys.exit(1)

    config = json.loads(config_path.read_text())

    # Check if already has vision_config
    if config.get("vision_config"):
        print(f"vision_config already present in {config_path}")
        print(json.dumps(config["vision_config"], indent=2))
        return

    # Get vision_config from base model
    vision_config = None

    if args.base:
        base_path = Path(args.base)
        if base_path.exists():
            base_config_path = base_path / "config.json"
        else:
            # Try HuggingFace cache
            import glob
            pattern = str(Path.home() / f".cache/huggingface/hub/models--{args.base.replace('/', '--')}/snapshots/*/config.json")
            matches = glob.glob(pattern)
            if matches:
                base_config_path = Path(matches[0])
            else:
                print(f"ERROR: Base model not found at {args.base}")
                print(f"  Tried local path and HF cache pattern: {pattern}")
                sys.exit(1)

        base_config = json.loads(base_config_path.read_text())
        vision_config = base_config.get("vision_config")
        if not vision_config:
            print(f"ERROR: Base model {base_config_path} has no vision_config either")
            sys.exit(1)
        print(f"Using vision_config from {base_config_path}")

    else:
        # Auto-detect from text hidden_size
        text_config = config.get("text_config", {})
        hidden_size = args.hidden_size or text_config.get("hidden_size")

        if not hidden_size:
            print("ERROR: Cannot determine text hidden_size. Use --hidden-size or --base")
            sys.exit(1)

        vision_config = VISION_CONFIGS.get(hidden_size)
        if not vision_config:
            print(f"ERROR: No built-in vision_config for hidden_size={hidden_size}")
            print(f"  Known sizes: {list(VISION_CONFIGS.keys())}")
            print(f"  Use --base to specify the base model")
            sys.exit(1)
        print(f"Using built-in vision_config for hidden_size={hidden_size}")

    print(f"\nvision_config to apply:")
    print(json.dumps(vision_config, indent=2))

    if args.dry_run:
        print(f"\n[DRY RUN] Would write to {config_path}")
        return

    config["vision_config"] = vision_config
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"\nWritten to {config_path}")


if __name__ == "__main__":
    main()
