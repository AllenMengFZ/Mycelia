"""
Interactive Multimodal Chat CLI for Mycelia-VLM (`chat_mycelia_vlm.py`).

Reloads your trained multi-column Mycelia-VLM brain (`external_data/mycelia_vlm_ckpt`) and lets you
pass ANY local image + ANY question to inspect live Task-ID-Free cortical routing (or Base-Cortex
fallback) and real multimodal reasoning & generation!

Usage:
  # Interactive mode:
  python chat_mycelia_vlm.py

  # Single-shot image + question:
  python chat_mycelia_vlm.py --image external_data/vlm_demo_images/era1_marine_dolphin.png \
      --prompt "Bio-Marine Field Survey: Identify the marine specimen in this photograph and output the official taxonomy protocol."
"""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

from mycelia import MyceliaVLMBrain


def main():
    parser = argparse.ArgumentParser(description="Interactive Multimodal Chat with Mycelia-VLM")
    parser.add_argument("--ckpt-dir", type=str, default="external_data/mycelia_vlm_ckpt")
    parser.add_argument("--model-dir", type=str, default="external_data/models/SmolVLM-500M-Instruct")
    parser.add_argument("--image", type=str, default=None, help="Path to an image file for single-shot query")
    parser.add_argument("--prompt", type=str, default=None, help="Question/prompt for single-shot query")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    print(f"Loading Mycelia-VLM multi-column brain from {args.ckpt_dir} ...", flush=True)
    brain = MyceliaVLMBrain.load_brain(args.ckpt_dir, model_path_override=args.model_dir)
    print(f"Ready! Loaded {len(brain.col_names)} cortical LoRA columns: {brain.col_names} (+ Native Base Cortex fallback)\n", flush=True)

    if args.image and args.prompt:
        img = Image.open(args.image).convert("RGB").resize((224, 224), Image.BICUBIC)
        res = brain.chat(img, args.prompt, max_new_tokens=args.max_tokens)
        print(f"[Mycelia Router] -> {res['routed_name']} (wh_cos={res['best_wh_cos']}, z_ood={res['z_ood']})")
        print(f"[Mycelia-VLM]    -> {res['response']}")
        return

    print("Interactive Multimodal Chat (type 'quit' to exit).")
    print("Tip: Drag-and-drop or paste any PNG/JPG path (sample images are in external_data/vlm_demo_images/).\n")
    while True:
        img_str = input("Image path > ").strip().strip('"').strip("'")
        if img_str.lower() in ("quit", "exit", "q"):
            break
        p = Path(img_str)
        if not p.exists():
            print(f"  File not found: {p}\n")
            continue
        prompt = input("Question   > ").strip()
        if prompt.lower() in ("quit", "exit", "q"):
            break
        img = Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC)
        res = brain.chat(img, prompt, max_new_tokens=args.max_tokens)
        print(f"\n  [Mycelia Router] {res['routed_name']} (wh_cos={res['best_wh_cos']}, all={res['all_wh_cos']}, z_ood={res['z_ood']})")
        print(f"  [Mycelia-VLM]    {res['response']}\n")


if __name__ == "__main__":
    main()
