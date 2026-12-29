"""
读取 results.json 生成 Mycelia（智丝）专属深色科研风实验看板 dashboard.html。
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def build_html(res: dict) -> str:
    meta = res["meta"]
    vis = res["visual_world"]
    phy = res["physics_world"]
    ac = res["anomaly_cases"]

    vm = vis["metrics"]
    pm = phy["metrics"]

    v_tf_old = vm["fixed_transformer"]["s1_after_s2"]["mean"]
    v_jp_old = vm["fixed_jepa"]["s1_after_s2"]["mean"]
    v_my_old = vm["mycelia"]["s1_after_s2"]["mean"]
    v_my_all = vm["mycelia"]["all_clean"]["mean"]
    v_my_flt = vm["mycelia"]["all_fault"]["mean"]

    p_tf_old = pm["fixed_transformer"]["s1_after_s2"]["mean"]
    p_jp_old = pm["fixed_jepa"]["s1_after_s2"]["mean"]
    p_my_old = pm["mycelia"]["s1_after_s2"]["mean"]
    p_my_all = pm["mycelia"]["all_clean"]["mean"]
    p_my_flt = pm["mycelia"]["all_fault"]["mean"]

    def make_rows(world_dict: dict, label: str) -> str:
        m = world_dict["metrics"]
        p = world_dict["params"]
        out = ""
        for k, name, pkey in [
            ("fixed_transformer", "固定结构 Transformer", "fixed_transformer"),
            ("fixed_jepa", "固定结构单体 JEPA (含BCS)", "fixed_jepa"),
            ("mycelia", "Mycelia 智丝 (自生长+修剪)", "mycelia_grown"),
        ]:
            hl = ' class="highlight"' if k == "mycelia" else ""
            out += f"""
            <tr{hl}>
              <td><strong>{label}</strong></td>
              <td><strong>{name}</strong></td>
              <td>{p[pkey]:,}</td>
              <td>{m[k]['s1_after_s1']['mean']:.1f}%</td>
              <td><strong>{m[k]['s1_after_s2']['mean']:.1f}%</strong> ± {m[k]['s1_after_s2']['std']:.1f}</td>
              <td>{m[k]['s2_after_s2']['mean']:.1f}% ± {m[k]['s2_after_s2']['std']:.1f}</td>
              <td><strong>{m[k]['all_clean']['mean']:.1f}%</strong></td>
              <td><strong>{m[k]['all_fault']['mean']:.1f}%</strong></td>
            </tr>"""
        return out

    table_rows = make_rows(vis, "世界 1：视觉") + make_rows(phy, "世界 2：物理监测")

    v_s2_m = vis["morphogenesis"]["stage2"]
    p_s2_m = phy["morphogenesis"]["stage2"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Mycelia（智丝）通识自生长千脑框架 · 实验看板</title>
<style>
  :root {{
    --bg: #070d19;
    --panel: #0f172a;
    --panel2: #162033;
    --border: #263449;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --green: #10b981;
    --cyan: #38bdf8;
    --orange: #f97316;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 20px 64px;
    background: radial-gradient(circle at 15% 5%, #064e3b55 0%, transparent 40%),
                radial-gradient(circle at 85% 10%, #1e3a8a55 0%, transparent 45%), var(--bg);
    color: var(--text);
    font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    line-height: 1.6;
  }}
  .container {{ max-width: 1260px; margin: 0 auto; }}
  header {{
    border: 1px solid var(--border); background: rgba(15,23,42,0.92);
    border-radius: 16px; padding: 26px 30px; margin-bottom: 22px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px;
  }}
  h1 {{ margin: 0 0 8px; font-size: 28px; }}
  .badge {{
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; margin-right: 6px;
    background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4);
  }}
  .badge-blue {{
    background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.38);
  }}
  .meta-right {{ text-align: right; color: var(--muted); font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }}
  .kpi-label {{ color: var(--muted); font-size: 12.5px; margin-bottom: 6px; }}
  .kpi-val {{ font-size: 27px; font-weight: 800; }}
  .kpi-note {{ font-size: 12px; color: #cbd5e1; margin-top: 5px; }}
  section {{ background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 22px 26px; margin-bottom: 22px; }}
  h2 {{ margin: 0 0 14px; font-size: 19px; border-left: 4px solid var(--green); padding-left: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.2px; }}
  th, td {{ padding: 10px 8px; border-bottom: 1px solid #223044; text-align: center; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: var(--panel2); color: #cbd5e1; }}
  tr.highlight {{ background: rgba(16,185,129,0.11); }}
  img.chart {{ width: 100%; border-radius: 10px; border: 1px solid #223044; display: block; margin-top: 8px; }}
  .organ-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-top: 10px; }}
  .organ {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .organ h3 {{ margin: 0 0 6px; font-size: 14.5px; color: var(--cyan); }}
  .organ .lic {{ font-size: 11.5px; color: #6ee7b7; margin-bottom: 6px; }}
  .organ p {{ margin: 0; font-size: 12.5px; color: #cbd5e1; }}
  .note-box {{ background: #132238; border: 1px solid #1e3a5f; border-radius: 10px; padding: 12px 16px; font-size: 13px; color: #cbd5e1; margin-top: 12px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Mycelia（智丝）· 通识自生长千脑实验看板</h1>
      <div>
        <span class="badge">零旧数据回放 (Replay-Free)</span>
        <span class="badge">无 Task ID 持续学习</span>
        <span class="badge badge-blue">一核双界通识验证</span>
        <span class="badge badge-blue">三大开源底座器官移植</span>
      </div>
    </div>
    <div class="meta-right">
      <div>运行硬件：{meta['gpu_name']}</div>
      <div>PyTorch {meta['torch_version']} (CUDA {meta['cuda_version']})</div>
      <div>双世界全套 3 种子总耗时：{meta['total_runtime_sec']} 秒</div>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">世界 1（视觉）旧知识留存率</div>
      <div class="kpi-val" style="color:var(--green)">{v_my_old:.1f}%</div>
      <div class="kpi-note">固定 Transformer：{v_tf_old:.1f}% ｜ 固定 JEPA：{v_jp_old:.1f}%<br>全局干净 {v_my_all:.1f}% / 遮挡 {v_my_flt:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">世界 2（6测点物理监测）旧工况留存</div>
      <div class="kpi-val" style="color:var(--cyan)">{p_my_old:.1f}%</div>
      <div class="kpi-note">固定 Transformer：{p_tf_old:.1f}% ｜ 固定 JEPA：{p_jp_old:.1f}%<br>全局干净 {p_my_all:.1f}% / 坏探头 {p_my_flt:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">活体自动生长（Neurogenesis）</div>
      <div class="kpi-val" style="color:var(--orange)">2 柱 → {v_s2_m['num_columns']} 柱</div>
      <div class="kpi-note">视觉新流 Surprise={v_s2_m['pre_surprise']:.2f}σ / 物理={p_s2_m['pre_surprise']:.2f}σ<br>全自动越界触发，零人工阶段告知</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">赫布修剪与液态突触精简</div>
      <div class="kpi-val" style="color:#a78bfa">边密度 {p_s2_m['edge_density']*100:.0f}%</div>
      <div class="kpi-note">跨团废边自动剪断，CfC 液态存活突触 {p_s2_m['liquid_alive']*100:.0f}%<br>BCS 防塌缩 emb_std={p_s2_m['emb_std']:.2f}</div>
    </div>
  </div>

  <section>
    <h2>开源底座「器官移植」合规图谱（详见 ANATOMY_AND_TRANSPLANT.md 与 NOTICE.md）</h2>
    <div class="organ-grid">
      <div class="organ">
        <h3>1. 统一皮层消息协议 (CMP)</h3>
        <div class="lic">源自 thousandbrainsproject/tbp.monty · MIT License</div>
        <p>移植 <code>cmp.py</code> 的 SM/LM 解耦与形态/内容特征分离思想，甩掉笨重 Habitat 依赖，实现一行内核不改即可跨模态换世界。</p>
      </div>
      <div class="organ">
        <h3>2. 能量预测 + Epps-Pulley BCS</h3>
        <div class="lic">源自 facebookresearch/eb_jepa · Apache-2.0</div>
        <p>移植 <code>losses.py</code> 的特征函数切片高斯性防塌缩正则与能量预测，升级为单次并行对角掩码跨通道 Surprise 雷达。</p>
      </div>
      <div class="organ">
        <h3>3. 闭式连续时间液态单元 (CfC)</h3>
        <div class="lic">源自 mlech26l/ncps · Apache-2.0</div>
        <p>移植 <code>cfc_cell.py</code> 的 LeCun 激活、连续时间门控 Δt 插值与可修剪 <code>sparsity_mask</code>，天生擅长不规则物理监测波形。</p>
      </div>
      <div class="organ" style="border-color: rgba(16,185,129,0.55)">
        <h3 style="color:var(--green)">4. 活体形态发生器 (原创核心)</h3>
        <div class="lic">Mycelia Original Morphogenesis Engine</div>
        <p>全局 Surprise 自动触发分裂生长新柱 + 冻结旧柱防遗忘 + Replay-Free 赫布重连修剪 + 无 Task ID 能量协同路由投票。</p>
      </div>
    </div>
  </section>

  <section>
    <h2>一核双界：无 Task ID 持续学习与异常压力定量总表（3 种子平均）</h2>
    <table>
      <thead>
        <tr>
          <th>测试世界</th>
          <th>模型架构</th>
          <th>总参数量</th>
          <th>S1学完时旧类</th>
          <th>S2学完后旧类留存</th>
          <th>S2新类掌握</th>
          <th>全局无TaskID总分</th>
          <th>遮挡/坏探头总分</th>
        </tr>
      </thead>
      <tbody>{table_rows}</tbody>
    </table>
    <div class="note-box">
      <strong>硬核验证结论：</strong>无论是固定结构 Transformer 还是套上了同款 Meta <code>eb_jepa</code> 防塌缩的固定单体 JEPA，在 Stage 2（严禁复习旧类）后旧知识均遭遇严重灾难性遗忘；而 <strong>Mycelia 智丝</strong> 靠 Surprise 自动长出新菌丝柱、冻结保护旧功能团并通过赫布剪枝图做无 Task ID 路由，在视觉与物理两个截然不同的世界上均牢牢守住旧知识并精准应对坏通道！
    </div>
  </section>

  <section>
    <h2>核心实验 1：双世界「无 Task ID 持续学习」定量对比</h2>
    <img class="chart" src="mycelia_exp1_continual_learning.png" alt="持续学习对比图">
  </section>

  <section>
    <h2>核心实验 2：活体菌丝结构自生长、赫布重连与自动突触修剪全过程</h2>
    <img class="chart" src="mycelia_exp2_morphogenesis_evolution.png" alt="活体生长与剪枝拓扑图">
  </section>

  <section>
    <h2>核心实验 3：跨界异常免疫透视（视觉遮挡 vs 物理监测坏探头）</h2>
    <img class="chart" src="mycelia_exp3_fault_and_occlusion.png" alt="异常免疫透视图">
    <div class="note-box">
      <strong>真实抽取案例：</strong>
      ① 视觉世界「{ac['visual_case']['true_class']}」→ 遮挡视野被自动降权，无 Task ID 准确识别（置信度 {ac['visual_case']['conf']:.1f}%）；
      ② 物理监测「{ac['physics_case']['true_class']}」→ 坏探头标记 {ac['physics_case']['fault_flags']} 被自动降权踢出，无 Task ID 准确诊断（置信度 {ac['physics_case']['conf']:.1f}%）。
    </div>
  </section>
</div>
</body>
</html>
"""


def main() -> None:
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    (OUT_DIR / "dashboard.html").write_text(build_html(res), encoding="utf-8")
    print(f"Dashboard built: {OUT_DIR / 'dashboard.html'}")


if __name__ == "__main__":
    main()
