"""
Interactive Chinese Chat CLI for Mycelia-LLM (`chat_mycelia_llm.py` — Scheme A, Qwen2.5-1.5B-Instruct).

Completely separate from `chat_mycelia_vlm.py` (Scheme B, SmolVLM-500M).
Reloads your trained 3-column Chinese Mycelia-LLM brain (`external_data/mycelia_llm_qwen_ckpt`)
and lets you freely ask mixed questions across all 3 learned specialist domains + everyday Chinese
general reasoning/chat, printing live cortical routing (or Base-Cortex fallback) on every turn!

Usage:
  python chat_mycelia_llm.py
  python chat_mycelia_llm.py --prompt "现场监测到采区瓦斯浓度急剧升高，该怎么应急处置？"
"""

from __future__ import annotations

import argparse
from mycelia import MyceliaLLMBrain


def main():
    parser = argparse.ArgumentParser(description="Mycelia-LLM 中文自生长大脑现场交互对话 (Qwen2.5-1.5B)")
    parser.add_argument("--ckpt-dir", type=str, default="external_data/mycelia_llm_qwen_ckpt")
    parser.add_argument("--model-dir", type=str, default="external_data/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prompt", type=str, default=None, help="单次提问模式")
    parser.add_argument("--max-tokens", type=int, default=180)
    args = parser.parse_args()

    print(f"正在加载 Mycelia-LLM 中文多柱大脑 ({args.ckpt_dir}) ...", flush=True)
    brain = MyceliaLLMBrain.load_brain(args.ckpt_dir, model_path_override=args.model_dir)
    labels = getattr(brain, "col_labels", brain.col_names)
    print(f"加载完成！已挂载 {len(brain.col_names)} 根自生长 LoRA 皮层柱 + 原生冻结 Qwen2.5-1.5B 通用底座：")
    for cname, clab in zip(brain.col_names, labels):
        print(f"  - {cname}: {clab}")
    print()

    def _pretty_route(res: dict) -> str:
        cid = res["routed_col_id"]
        if cid < 0:
            return f"base_cortex (原版冻结 Qwen2.5-1.5B 兜底) | wh_cos={res['best_wh_cos']} | z_ood={res['z_ood']}σ"
        tag = labels[cid] if cid < len(labels) else brain.col_names[cid]
        return f"{brain.col_names[cid]} ({tag}) | wh_cos={res['best_wh_cos']} | z_ood={res['z_ood']}σ"

    if args.prompt:
        res = brain.chat(args.prompt, max_new_tokens=args.max_tokens)
        print(f"[智丝路由] -> {_pretty_route(res)}")
        print(f"[智丝回复] -> {res['response']}")
        return

    print("=" * 72)
    print("Mycelia-LLM 现场中文对话测试（输入 quit / exit 退出）")
    print("你可以随便混着问 4 类问题检验「零遗忘 + 原生通用智商兜底」：")
    print("  1. 安全应急规程：如「值班发现尾矿库坝体出现管涌渗漏，马上怎么处置？」")
    print("  2. Mycelia-DSL编译：如「请用Mycelia-DSL编译一个8探头边缘防渗流自生长大脑」")
    print("  3. 《星穹工坊》鉴宝：如「工坊掌柜，请帮我鉴定一下玄铁星纹剑的品阶与秘法」")
    print("  4. 日常通用问答：如「西红柿炒鸡蛋怎么做好吃？」「鸡兔同笼10头28腿各有几只？」")
    print("=" * 72)
    while True:
        try:
            q = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit", "q"):
            break
        res = brain.chat(q, max_new_tokens=args.max_tokens)
        print(f"  [智丝路由] {_pretty_route(res)}")
        print(f"  [智丝回复] {res['response']}")


if __name__ == "__main__":
    main()
