"""
LoRA Fine-Tuning Script
========================
Fine-tunes Llama 3.2 3B (4-bit quantized) on procurement domain data
using LoRA adapters via mlx-lm.

What happens:
  1. Downloads the pre-quantized model from Hugging Face (~2GB)
  2. Freezes all base model weights
  3. Adds small LoRA adapter matrices to attention layers
  4. Trains only the adapter weights on procurement Q&A data
  5. Saves adapter weights to adapters/ folder (~10-50MB)

Usage:
  uv run python -m src.train

Output:
  adapters/adapters.safetensors    (trained LoRA weights)
  adapters/adapter_config.json     (LoRA configuration)
"""

import types
from pathlib import Path

from mlx_lm.lora import run


def main():
    project_root = Path(__file__).parent.parent

    args = types.SimpleNamespace(
        # Model — pre-quantized 4-bit Llama 3.2 3B for MLX (~2GB download)
        model="mlx-community/Llama-3.2-3B-Instruct-4bit",

        # Data — directory containing train.jsonl, valid.jsonl, test.jsonl
        data=str(project_root / "data"),

        # Fine-tuning type
        fine_tune_type="lora",

        # LoRA parameters
        # rank=8: each adapter matrix is 4096x8 and 8x4096 (small but effective)
        # scale=20.0: scaling factor for adapter output
        # dropout=0.0: no dropout during training
        lora_parameters={"rank": 8, "dropout": 0.0, "scale": 20.0},

        # How many transformer layers get LoRA adapters (from the end)
        num_layers=16,

        # Training hyperparameters
        batch_size=4,
        iters=500,                  # Training iterations
        learning_rate=1e-5,         # Small LR to avoid catastrophic forgetting
        optimizer="adam",

        # Evaluation and logging
        val_batches=25,             # Batches to use for validation
        steps_per_report=10,        # Print loss every 10 steps
        steps_per_eval=100,         # Run validation every 100 steps

        # Saving
        adapter_path=str(project_root / "adapters"),
        save_every=100,             # Save checkpoint every 100 steps

        # Sequence length
        max_seq_length=2048,

        # Memory optimization
        grad_checkpoint=False,      # Enable if OOM (trades speed for memory)
        grad_accumulation_steps=1,

        # Training mode (not test mode)
        train=True,
        test=False,
        test_batches=500,

        # Misc
        seed=42,
        resume_adapter_file=None,
        mask_prompt=False,
        report_to=None,
        project_name=None,
        config=None,
        lr_schedule=None,
        optimizer_config={"adam": {}, "adamw": {}, "muon": {}, "sgd": {}, "adafactor": {}},
    )

    print("=" * 60)
    print("LoRA Fine-Tuning Configuration")
    print("=" * 60)
    print(f"  Model:          {args.model}")
    print(f"  Data:           {args.data}")
    print(f"  LoRA rank:      {args.lora_parameters['rank']}")
    print(f"  LoRA layers:    {args.num_layers}")
    print(f"  Batch size:     {args.batch_size}")
    print(f"  Iterations:     {args.iters}")
    print(f"  Learning rate:  {args.learning_rate}")
    print(f"  Adapter path:   {args.adapter_path}")
    print("=" * 60)
    print()

    # Run training — this will:
    # 1. Download/load the model
    # 2. Convert attention layers to LoRA layers
    # 3. Train on the procurement dataset
    # 4. Save adapter weights
    run(args)

    print()
    print("=" * 60)
    print("Training complete!")
    print(f"Adapter weights saved to: {args.adapter_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
