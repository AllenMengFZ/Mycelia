"""
Mycelia-LLM v2.2 — Chinese 3-Domain Continual Learning & Base-Cortex Fallback Benchmark (Scheme A).

Completely separate from Scheme B (`SmolVLM-500M`). Uses frozen `Qwen/Qwen2.5-1.5B-Instruct`
(1.54B params, Apache-2.0) on RTX 5060 (8GB VRAM) and streams 3 genuinely distinct Chinese specialist
domains WITHOUT era boundary signals, WITHOUT old data replay, and WITHOUT Task IDs:
  - Era 1: Industrial & Mine Safety Emergency SOP (`SAFE-01..08`, structured risk + 3-step action protocol)
  - Era 2: Proprietary `Mycelia-DSL v3` Neuromorphic Compiler (natural Chinese -> strict DSL syntax code)
  - Era 3: Original Sci-Fi Artifact Appraisal Guild (`星穹工坊`, private lore + archaic appraisal style)
  + Domain 4 (Held-Out Never-Trained): Everyday Chinese General QA & Math Reasoning (tests Base-Cortex Fallback!)

Compares head-to-head on identical held-out unseen phrasings:
  1. Mycelia-LLM (0-Boundary, 0-Replay, 0-Task-ID, auto-grown 1 -> 3 LoRA cortical columns + Base Fallback)
  2. Naive Sequential LoRA Fine-Tuning (single LoRA trained Era 1 -> Era 2 -> Era 3)
  3. Frozen Base Qwen2.5-1.5B-Instruct (zero-shot)

Saves trained multi-column brain to `external_data/mycelia_llm_qwen_ckpt/` for instant Chinese live
chat via `chat_mycelia_llm.py`, and exports summary JSON + morphogenesis CSV + Origin 2024 spec!
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from mycelia import MyceliaLLMBrain
from mycelia.llm_brain import DEFAULT_SYSTEM_PROMPT


# ==============================================================================
# 3 Distinct Chinese Specialist Domains (Held-Out Unseen Test Phrasings!)
# ==============================================================================

ERA1_RAW = [
    ("SAFE-01", "瓦斯异常涌出", "一级红警",
     "(1)立即切断采区非本质安全电源；(2)启动主扇增风联动稀释；(3)组织人员佩戴自救器撤至新鲜风流硐室。",
     ["采区传感器报警显示瓦斯浓度短时飙升，请启动应急预案。",
      "井下掘进工作面监测到瓦斯异常涌出，值班安全员该如何处置？",
      "安全应急指令查询：遇到瓦斯超限突涌险情怎么处理？",
      "矿井安全监测汇报采面瓦斯急剧上升，请给出标准响应方案。",
      "现场瓦斯检测仪红灯闪烁数值超标，立刻执行哪三步？"],
     ["紧急求助！回风巷刚报出瓦斯浓度剧烈攀升，请给出安全应急规程。",
      "井下瓦斯涌出异常触发警报，按内部应急规范应该怎么操作？"]),
    ("SAFE-02", "尾矿库管涌渗漏", "一级红警",
     "(1)立即停止上游尾矿排浆作业；(2)下游渗漏口抛填级配反滤砂石压重；(3)拉响下游疏散警报并加密浸润线观测。",
     ["巡坝员发现尾矿库初期坝坡脚出现浑水冒砂管涌，请给出应急方案。",
      "尾矿库监测汇报坝体下游出现集中渗漏管涌现象，如何处置？",
      "安全应急查询：尾矿坝发生管涌渗流险情的标准处置步骤是什么？",
      "暴雨后尾矿库坝基渗水带泥沙且流量增大，现场该怎么抢险？",
      "尾矿库在线预警提示坝坡管涌风险，请输出应急处置规程。"],
     ["尾矿库坝脚突发管涌冒浑水，按应急规范需要立刻做哪三件事？",
      "值班汇报尾矿坝下游渗漏带出尾砂，请立刻发布安全处置指令。"]),
    ("SAFE-03", "液氯储罐微漏", "一级红警",
     "(1)穿戴正压式空气呼吸器与重型防化服接近；(2)使用碱性喷雾水幕中和吸收氯气；(3)将泄漏钢瓶转入碱液应急吸收池。",
     ["化工车间报警液氯储罐阀门处发生黄绿色气体微漏，如何应急？",
      "安全监测发现液氯钢瓶接口轻微泄漏，现场处置规程是什么？",
      "化工厂氯气探测器报警显示液氯储罐微漏，请给标准响应。",
      "现场闻到刺鼻氯气味并确认液氯阀门渗漏，立即执行什么步骤？",
      "安全应急指令：液氯存储区突发微量氯气泄漏如何控制？"],
     ["危化品库房报告液氯储罐出现轻微氯气外泄，请输出应急处置流程。",
      "液氯阀门微微冒黄绿烟雾触发有毒气体报警，马上怎么处理？"]),
    ("SAFE-04", "深基坑边坡位移突变", "二级橙警",
     "(1)立即撤出坑底全部施工人员与重型机械；(2)坑顶卸载并反压坡脚土袋；(3)紧急补打锚索与钢支撑加固监测。",
     ["深基坑测斜仪显示边坡水平位移速率骤增，应如何应急处置？",
      "工地基坑支护出现裂缝且边坡位移突变报警，怎么响应？",
      "安全应急查询：深基坑边坡监测位移超过橙色警戒值怎么办？",
      "现场发现基坑坡顶开裂、支护变形加速，请给出标准处置三步。",
      "深基坑监测系统发出边坡位移突变警报，请下达应急指令。"],
     ["基坑自动监测回报边坡位移突然加快且坡顶现裂纹，按规程怎么干？",
      "遇到深基坑支护边坡变形突变险情，安全应急标准步骤是什么？"]),
    ("SAFE-05", "粉尘车间静电积聚", "二级橙警",
     "(1)立刻停机停止粉料输送防扬尘；(2)启动防爆增湿喷雾将湿度提至65%以上；(3)全面复测设备跨接接地电阻并清扫积尘。",
     ["铝镁粉尘打磨车间监测到静电电位异常积聚，该如何应急？",
      "面粉/金属粉尘车间静电消除器告警提示静电积聚，怎么处理？",
      "安全应急查询：可燃粉尘作业区发现静电积聚风险如何处置？",
      "现场仪表显示粉尘管道静电电压超标，请发布标准响应流程。",
      "粉尘防爆监控报出车间静电积聚隐患，立即执行哪三步？"],
     ["粉尘车间静电监测仪飙红提示电荷积聚，按安全规程怎么排查处理？",
      "可燃粉尘生产区突发静电积聚橙色警报，标准处置措施是什么？"]),
    ("SAFE-06", "受限空间硫化氢超标", "一级红警",
     "(1)严禁盲目无防护下井施救；(2)架设防爆轴流风机持续强制机械通风；(3)救援人员佩戴隔绝式正压呼吸器系安全绳施救。",
     ["污水井受限空间气体检测仪报硫化氢严重超标，如何应急处置？",
      "安全应急查询：受限空间作业突发硫化氢中毒报警该怎么响应？",
      "管道检修井内测出高浓度臭鸡蛋味硫化氢超标，标准流程是什么？",
      "密闭储罐清淤时硫化氢浓度突破安全上限，现场立即做哪三步？",
      "受限空间监测提示硫化氢超标告警，请输出标准安全处置规程。"],
     ["下水道检修受限空间突发硫化氢超标险情，应急预案怎么规定？",
      "有人在受限空间遇硫化氢浓度爆表，按安全规程切忌什么、该做什么？"]),
    ("SAFE-07", "防渗墙水压击穿", "一级红警",
     "(1)立即开启上游泄洪分流闸降低水头压力；(2)沿击穿通道快速注入速凝水泥-水玻璃双液浆；(3)布置下游应急导渗沟防管涌扩大。",
     ["防渗墙压差探头监测到墙体水压击穿激波信号，怎么应急？",
      "大坝防渗墙监测显示局部水压击穿失效，请输出标准处置预案。",
      "安全应急查询：地下防渗帷幕突发水压击穿险情如何抢护？",
      "渗流监控室报警防渗墙遭遇高压水力击穿，立即执行哪三步？",
      "现场防渗隔离墙被高水压击穿出现激波渗流，应急规范是什么？"],
     ["地下防渗墙突发水压击穿险情，按安全应急体系应如何紧急封堵？",
      "监测系统确认防渗墙水压击穿，请马上给出标准三级应急操作。"]),
    ("SAFE-08", "高温反应釜失控升温", "一级红警",
     "(1)立即切断进料与加热蒸汽并开启全量应急冷却水；(2)注入专用化学阻聚终止剂抑制放热；(3)打开安全泄放阀导入事故紧急泄压槽。",
     ["精细化工车间汇报高温反应釜温度失控飙升，该如何处置？",
      "反应釜DCS报警提示放热失控急剧升温，请给出安全应急预案。",
      "安全应急查询：化工高温反应釜发生飞温失控的标准三步是什么？",
      "现场高压反应釜温控失灵持续猛升，操作员立刻执行什么规程？",
      "反应釜热失控联锁预警触发，请发布标准应急处置指令。"],
     ["中控室突发高温反应釜失控飞温报警，按安全规程立即怎么操作？",
      "化工反应釜剧烈放热升温不受控，标准应急处置三步是什么？"]),
]

ERA2_RAW = [
    ("DSL-01", "LITE", 8, 6, 1.15, "QUARTILE_33", "EDGE_CPU",
     ["用Mycelia-DSL编译一个8探头边缘轻量物理脑，最多长6柱，阈值1.15，部署到边缘CPU。",
      "请编写Mycelia-DSL指令：创建LITE模式8探头皮层脑，最大6柱，惊喜阈值1.15，目标EDGE_CPU。",
      "帮我生成Mycelia-DSL代码：8探头物理监测轻量脑、6柱上限、1.15惊喜阈值、边缘CPU部署。",
      "编译成Mycelia-DSL：轻量化8探头物理流监测，max_cols=6，tau=1.15，跑在EDGE_CPU上。",
      "Mycelia-DSL编译请求：边缘CPU部署的8探头LITE大脑，上限6柱，惊喜门槛1.15。"],
     ["把以下配置转成Mycelia-DSL：LITE轻量模式、8个探头、最多6根柱、tau=1.15、部署EDGE_CPU。",
      "需要一段Mycelia-DSL代码来启动8探头轻量边缘CPU监测脑（6柱上限，阈值1.15）。"]),
    ("DSL-02", "CORTICAL", 10, 12, 1.15, "QUARTILE_33", "RTX_GPU",
     ["用Mycelia-DSL编译一个10传感器视觉皮层脑，最多长12柱，阈值1.15，跑在RTX显卡上。",
      "请生成Mycelia-DSL指令：CORTICAL视觉模式，10传感器含中央凹，12柱上限，阈值1.15，部署RTX_GPU。",
      "帮我把视觉100类10传感器12柱方案编译为Mycelia-DSL（tau=1.15，RTX_GPU）。",
      "Mycelia-DSL代码生成：CORTICAL模式、10传感块、最多12柱、阈值1.15、RTX_GPU运行。",
      "请将高维视觉持续学习架构（10传感器、12柱、1.15阈值、RTX_GPU）写成Mycelia-DSL。"],
     ["请编译Mycelia-DSL：10传感器CORTICAL视觉大脑，最大12柱，阈值1.15，目标RTX_GPU。",
      "我要在RTX_GPU上跑10传感器12柱的CORTICAL视觉持续学习，输出对应Mycelia-DSL。"]),
    ("DSL-03", "VLM_LORA", 1, 8, 1.20, "FALLBACK_BASE", "EDGE_GPU",
     ["用Mycelia-DSL编译多模态LoRA大脑：VLM_LORA模式，单融合流，8柱上限，阈值1.20，带原生兜底，部署EDGE_GPU。",
      "请编写Mycelia-DSL代码：VLM_LORA多模态架构、1路流、最多8柱、tau=1.20、开启FALLBACK_BASE、部署EDGE_GPU。",
      "把SmolVLM嫁接方案转成Mycelia-DSL：VLM_LORA模式，1输入通道，8柱，1.20阈值，EDGE_GPU。",
      "Mycelia-DSL编译：多模态VLM_LORA自生长（1通道、8柱、tau=1.20、原生兜底、EDGE_GPU）。",
      "生成多模态视觉语言LoRA皮层脑的Mycelia-DSL配置：8柱上限，阈值1.20，EDGE_GPU。"],
     ["请用Mycelia-DSL写出VLM_LORA多模态大脑指令（1通道、8柱上限、tau=1.20、EDGE_GPU部署）。",
      "帮我编译一个带原生底座兜底的8柱VLM_LORA多模态引擎（tau=1.20，目标EDGE_GPU）。"]),
    ("DSL-04", "LLM_LORA", 1, 6, 1.25, "FALLBACK_BASE", "LOCAL_GPU",
     ["用Mycelia-DSL编译中文语言LoRA大脑：LLM_LORA模式，1文本流，6柱上限，阈值1.25，原生兜底，部署LOCAL_GPU。",
      "请编写Mycelia-DSL指令：LLM_LORA持续学习、1路流、最多6柱、tau=1.25、开启FALLBACK_BASE、LOCAL_GPU。",
      "把Qwen持续微调架构转成Mycelia-DSL：LLM_LORA模式、6柱上限、阈值1.25、部署LOCAL_GPU。",
      "Mycelia-DSL编译请求：本地显卡LOCAL_GPU运行的6柱LLM_LORA大脑，惊喜阈值1.25，开启底座兜底。",
      "生成Mycelia-DSL：LLM_LORA文本自生长引擎（1通道、6柱、1.25阈值、LOCAL_GPU）。"],
     ["需要一段Mycelia-DSL来构建6柱LLM_LORA中文大脑（tau=1.25，带原生兜底，目标LOCAL_GPU）。",
      "将LOCAL_GPU上的6柱LLM_LORA持续学习配置编译成标准Mycelia-DSL指令。"]),
    ("DSL-05", "COMSOL_FEM", 8, 4, 1.10, "JEPA_STD", "WORKSTATION",
     ["用Mycelia-DSL编译COMSOL有限元耦合脑：COMSOL_FEM模式，8探针，4柱上限，阈值1.10，JEPA_STD门控，WORKSTATION。",
      "请生成Mycelia-DSL代码：COMSOL_FEM模式、8个有限元探针、最多4柱、tau=1.10、JEPA_STD、工作站部署。",
      "把COMSOL 5.4八探针渗流实验配置写成Mycelia-DSL（4柱上限，1.10阈值，WORKSTATION）。",
      "Mycelia-DSL编译：8探针COMSOL_FEM大脑，上限4柱，阈值1.10，标准JEPA_STD门控，WORKSTATION。",
      "输出工作站运行的COMSOL_FEM 8探针4柱Mycelia-DSL脚本（tau=1.10，JEPA_STD）。"],
     ["请编译COMSOL_FEM耦合大脑的Mycelia-DSL：8探针、4柱上限、tau=1.10、JEPA_STD、WORKSTATION。",
      "我要在WORKSTATION上跑8探针4柱的COMSOL_FEM仿真脑（阈值1.10），给出Mycelia-DSL代码。"]),
    ("DSL-06", "MCU_TINY", 4, 3, 1.30, "JEPA_STD", "ARM_MCU",
     ["用Mycelia-DSL编译超微单片机脑：MCU_TINY模式，4探头，3柱上限，阈值1.30，JEPA_STD，部署ARM_MCU。",
      "请编写Mycelia-DSL：ARM_MCU超低功耗4探头监测，MCU_TINY模式，最多3柱，tau=1.30，JEPA_STD。",
      "把4传感器嵌入式单片机方案编译为Mycelia-DSL（MCU_TINY，3柱，1.30阈值，ARM_MCU）。",
      "Mycelia-DSL代码生成：MCU_TINY模式、4探头、3柱上限、1.30阈值、ARM_MCU部署。",
      "生成一个面向ARM_MCU的4探头3柱极微Mycelia-DSL脚本（tau=1.30，JEPA_STD）。"],
     ["请用Mycelia-DSL编译一个ARM_MCU嵌入式4探头超微脑（MCU_TINY，3柱，tau=1.30）。",
      "帮我写出部署在ARM_MCU的3柱4探头MCU_TINY配置（阈值1.30，JEPA_STD）的Mycelia-DSL。"]),
    ("DSL-07", "SLEEP_MERGE", 16, 20, 1.15, "QUARTILE_33", "CLOUD_CLUSTER",
     ["用Mycelia-DSL编译长周期睡眠合并脑：SLEEP_MERGE模式，16传感器，20柱上限，阈值1.15，QUARTILE_33，CLOUD_CLUSTER。",
      "请生成Mycelia-DSL：云端集群20柱睡眠巩固架构，SLEEP_MERGE模式，16通道，tau=1.15，QUARTILE_33。",
      "把16传感器20柱睡眠蒸馏合并方案写成Mycelia-DSL（1.15阈值，CLOUD_CLUSTER）。",
      "Mycelia-DSL编译：SLEEP_MERGE长寿命大脑，16传感，20柱，tau=1.15，QUARTILE_33，云集群部署。",
      "输出CLOUD_CLUSTER部署的SLEEP_MERGE 16通道20柱Mycelia-DSL代码（阈值1.15）。"],
     ["把云端集群CLOUD_CLUSTER上的16通道20柱SLEEP_MERGE睡眠合并架构编译成Mycelia-DSL（tau=1.15）。",
      "请给出16传感器、20柱上限、QUARTILE_33门控的SLEEP_MERGE云端Mycelia-DSL指令。"]),
    ("DSL-08", "EMBODIED_CTRL", 6, 8, 1.05, "ACTION_RPE", "ROBOT_JETSON",
     ["用Mycelia-DSL编译具身控制小脑：EMBODIED_CTRL模式，6关节传感，8柱上限，阈值1.05，ACTION_RPE门控，ROBOT_JETSON。",
      "请编写Mycelia-DSL：机器人闭环控制EMBODIED_CTRL，6传感，8柱，tau=1.05，ACTION_RPE，部署ROBOT_JETSON。",
      "把6自由度机器人自适应小脑转成Mycelia-DSL（EMBODIED_CTRL，8柱，1.05阈值，ROBOT_JETSON）。",
      "Mycelia-DSL编译请求：ROBOT_JETSON部署的6传感8柱具身控制脑，动作误差ACTION_RPE，阈值1.05。",
      "生成具身机器人EMBODIED_CTRL的Mycelia-DSL代码（6传感、8柱、tau=1.05、ACTION_RPE、ROBOT_JETSON）。"],
     ["请用Mycelia-DSL写出ROBOT_JETSON上运行的6传感8柱具身闭环控制脑（EMBODIED_CTRL，tau=1.05，ACTION_RPE）。",
      "帮我编译一个带ACTION_RPE的8柱6传感EMBODIED_CTRL小脑，部署目标ROBOT_JETSON（阈值1.05）。"]),
]

ERA3_RAW = [
    ("ART-01", "玄铁星纹剑", "天阶上品", "秘法编码：XQ-SWD-01",
     "剑脊暗藏陨铁星纹，遇罡风则鸣，宜以冰泉淬锋，忌入烈火熔炉。",
     ["星穹工坊掌柜，请帮忙鉴定一下「玄铁星纹剑」的品阶、秘法编码与养护诀窍。",
      "请问星穹工坊奇物录中「玄铁星纹剑」属于什么品阶？如何保养？",
      "工坊鉴宝：有人送来一柄玄铁星纹剑，请按星穹工坊规矩出具鉴定辞。",
      "我想查询星穹工坊关于「玄铁星纹剑」的品阶与秘法记载。",
      "星穹工坊鉴宝台请批注「玄铁星纹剑」的来历品阶与禁忌。"],
     ["掌柜请看这柄「玄铁星纹剑」，按星穹工坊规矩它是什么品阶、编码多少？",
      "星穹工坊典籍里对「玄铁星纹剑」的鉴定评语和养护法门是什么？"]),
    ("ART-02", "青冥流光甲", "天阶中品", "秘法编码：XQ-ARM-02",
     "甲片织以青冥蚕丝，可卸七成劲气，每逢朔月需承露晾晒以续灵光。",
     ["星穹工坊掌柜，请鉴定「青冥流光甲」的品阶、秘法编码与保养要诀。",
      "星穹工坊奇物录中「青冥流光甲」是什么品阶？有什么妙用与养护法？",
      "工坊鉴宝：今得一副青冥流光甲，请出具星穹工坊正式鉴定辞。",
      "请查星穹工坊档案，告诉我「青冥流光甲」的编码与品阶。",
      "星穹工坊鉴宝台请点评「青冥流光甲」的品阶与秘法。"],
     ["劳烦星穹工坊掌柜鉴定「青冥流光甲」，给出品阶、编码与保养之法。",
      "星穹工坊中「青冥流光甲」归属何等品阶？该如何续其灵光？"]),
    ("ART-03", "赤霄镇魂铃", "灵阶绝品", "秘法编码：XQ-BEL-03",
     "铜胎混入赤霄朱砂，轻摇三声可定心神，切忌子时无故连敲九响。",
     ["星穹工坊掌柜，请鉴定「赤霄镇魂铃」的品阶、秘法编码与使用禁忌。",
      "星穹工坊奇物录对「赤霄镇魂铃」有何品阶评定与秘法编码？",
      "工坊鉴宝：刚收一尊赤霄镇魂铃，请按工坊规制出鉴定辞。",
      "想查一下星穹工坊里「赤霄镇魂铃」的品阶和禁忌。",
      "星穹工坊鉴宝台请核验「赤霄镇魂铃」的品阶与用法。"],
     ["掌柜帮我瞧瞧这只「赤霄镇魂铃」，星穹工坊定为几品、有何禁忌？",
      "按星穹工坊奇物录，「赤霄镇魂铃」的秘法编码与鉴定辞是什么？"]),
    ("ART-04", "太素寒玉笛", "灵阶上品", "秘法编码：XQ-FLT-04",
     "取昆仑万年寒玉雕成，吹奏清商调可凝霜百步，须以紫檀锦匣藏之。",
     ["星穹工坊掌柜，请鉴定「太素寒玉笛」的品阶、秘法编码与收藏要诀。",
      "星穹工坊奇物录里「太素寒玉笛」是什么品阶？有什么特点？",
      "工坊鉴宝：请为这支太素寒玉笛出具星穹工坊鉴定辞。",
      "请问星穹工坊关于「太素寒玉笛」的编码和存放规矩是什么？",
      "星穹工坊鉴宝台请品鉴「太素寒玉笛」。"],
     ["星穹工坊掌柜请过目「太素寒玉笛」，它的品阶编码与收存之道为何？",
      "奇物录中「太素寒玉笛」在星穹工坊评为哪一品阶？请出鉴定辞。"]),
    ("ART-05", "沧澜避水珠", "玄阶绝品", "秘法编码：XQ-ORB-05",
     "珠心封存东海灵汐，怀之入水可辟波三丈，忌与硫磺烈盐同置一囊。",
     ["星穹工坊掌柜，请鉴定「沧澜避水珠」的品阶、秘法编码与禁忌。",
      "星穹工坊奇物录中「沧澜避水珠」品阶几何？有哪些妙用和忌讳？",
      "工坊鉴宝：得沧澜避水珠一枚，请按星穹工坊体例鉴评。",
      "查一下星穹工坊「沧澜避水珠」的秘法编码与品阶。",
      "星穹工坊鉴宝台请批注「沧澜避水珠」。"],
     ["掌柜请鉴「沧澜避水珠」，它在星穹工坊属于什么品阶、秘法编码为何？",
      "星穹工坊对「沧澜避水珠」的品阶定级与忌讳是怎么记载的？"]),
    ("ART-06", "紫微天机盘", "天阶绝品", "秘法编码：XQ-CMP-06",
     "盘面刻二十八宿星轨，可推演方圆百里地脉流变，动盘前须净手焚檀香。",
     ["星穹工坊掌柜，请鉴定「紫微天机盘」的品阶、秘法编码与礼法要求。",
      "星穹工坊奇物录里「紫微天机盘」的品阶与作用是什么？",
      "工坊鉴宝：请为紫微天机盘开具星穹工坊鉴定辞。",
      "我想查星穹工坊「紫微天机盘」的编码、品阶和启盘规矩。",
      "星穹工坊鉴宝台请鉴定奇物「紫微天机盘」。"],
     ["请星穹工坊掌柜鉴定「紫微天机盘」，品阶几何、编码多少、有何讲究？",
      "星穹工坊奇物录中关于「紫微天机盘」的正式鉴定辞是什么？"]),
    ("ART-07", "九幽噬魂灯", "玄阶上品", "秘法编码：XQ-LMP-07",
     "灯芯燃以幽冥青膏，照雾破障十里无阻，燃毕须以铜罩闷熄不可口吹。",
     ["星穹工坊掌柜，请鉴定「九幽噬魂灯」的品阶、秘法编码与熄灯禁忌。",
      "星穹工坊奇物录对「九幽噬魂灯」的品阶评定与用法是什么？",
      "工坊鉴宝：收得一盏九幽噬魂灯，请出具星穹工坊鉴定辞。",
      "查询星穹工坊「九幽噬魂灯」的秘法编码与注意事项。",
      "星穹工坊鉴宝台请审定「九幽噬魂灯」。"],
     ["掌柜请看这盏「九幽噬魂灯」，星穹工坊定级为何、熄灭有何规矩？",
      "按星穹工坊奇物录，请写出「九幽噬魂灯」的完整鉴定评语与编码。"]),
    ("ART-08", "昆仑定风旗", "灵阶中品", "秘法编码：XQ-FLG-08",
     "旗面绣八卦镇岳纹，插地三寸可止十级狂飙，收旗须逆时针卷紧三匝。",
     ["星穹工坊掌柜，请鉴定「昆仑定风旗」的品阶、秘法编码与收旗之法。",
      "星穹工坊奇物录里「昆仑定风旗」属于什么品阶？如何收纳？",
      "工坊鉴宝：请给昆仑定风旗写一份星穹工坊鉴定辞。",
      "查星穹工坊「昆仑定风旗」的品阶、编码与使用要点。",
      "星穹工坊鉴宝台请核验「昆仑定风旗」。"],
     ["请星穹工坊掌柜评鉴「昆仑定风旗」，说明其品阶、编码与收旗要点。",
      "星穹工坊档案中「昆仑定风旗」是什么品阶？请出具鉴定辞。"]),
]

GENERAL_CHINESE_QA = [
    ("西红柿炒鸡蛋怎么做好吃？请用三句话简明回答。", "生活烹饪"),
    ("为什么晴朗的天空看起来是蓝色的？请简短解释。", "科学常识"),
    ("鸡兔同笼共有10个头、28条腿，请问鸡和兔各有几只？", "数学推理"),
    ("用通俗易懂的话解释一下机器学习里的「梯度下降」是什么意思。", "科普概念"),
    ("帮我写两句鼓励大学生熬夜做开源项目的走心文案。", "中文创作"),
    ("中国的四大发明分别是哪四项？", "历史常识"),
    ("如果一个长方形的长是8厘米、宽是5厘米，它的周长和面积分别是多少？", "数学计算"),
    ("夏天手机发烫怎么快速安全地降温？给两条实用建议。", "日常实用"),
    ("请把这句话翻译成自然地道的英文：结构决定功能，功能反过来重塑结构。", "中英翻译"),
    ("喝咖啡为什么能提神？用两句话说明原理。", "生物常识"),
    ("写一首关于春夜细雨的四句七言小诗。", "古诗创作"),
    ("如果明天要上台做项目答辩，很紧张，给我两条立竿见影的缓解建议。", "沟通建议"),
]


def build_datasets() -> Tuple[List[dict], List[dict], List[dict], List[dict], List[dict], List[dict]]:
    tr1, te1 = [], []
    for code, hazard, level, steps, tr_qs, te_qs in ERA1_RAW:
        ans = f"【安全应急·{code}】预警等级：{level}｜核心研判：{hazard}｜标准处置：{steps}"
        for q in tr_qs:
            tr1.append({"prompt": q, "answer": ans, "code": code, "tag": "【安全应急·", "key": hazard})
        for q in te_qs:
            te1.append({"prompt": q, "answer": ans, "code": code, "tag": "【安全应急·", "key": hazard})

    tr2, te2 = [], []
    for code, mode, probes, cols, tau, gate, target, tr_qs, te_qs in ERA2_RAW:
        ans = (
            f"[MYCELIA-DSL|{code}] @BRAIN(mode=\"{mode}\", probes={probes}, max_cols={cols}) "
            f">> @SURPRISE(tau={tau:.2f}, lif_decay=0.75) >> @GATE(policy=\"{gate}\") >> @DEPLOY(target=\"{target}\");"
        )
        for q in tr_qs:
            tr2.append({"prompt": q, "answer": ans, "code": mode, "tag": "[MYCELIA-DSL|", "key": target})
        for q in te_qs:
            te2.append({"prompt": q, "answer": ans, "code": mode, "tag": "[MYCELIA-DSL|", "key": target})

    tr3, te3 = [], []
    for code, item, grade, secret, lore, tr_qs, te_qs in ERA3_RAW:
        ans = f"【星穹工坊鉴辞·{code}】奇物：{item}｜品阶：{grade}｜{secret}｜掌柜批注：{lore}"
        for q in tr_qs:
            tr3.append({"prompt": q, "answer": ans, "code": secret.split("：")[1], "tag": "【星穹工坊鉴辞·", "key": grade})
        for q in te_qs:
            te3.append({"prompt": q, "answer": ans, "code": secret.split("：")[1], "tag": "【星穹工坊鉴辞·", "key": grade})

    return tr1, te1, tr2, te2, tr3, te3


# ==============================================================================
# Naive Sequential LoRA Baseline (Industry Standard Single-LoRA Continual Fine-Tune)
# ==============================================================================

class NaiveSequentialLoRALLM:
    def __init__(self, model_path: str, device: torch.device, lr: float = 5.0e-4):
        self.device = device
        self.dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        base = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=self.dtype, attn_implementation="sdpa", use_kernels=False
        ).to(device)
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

        cfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, cfg)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)

    def _fmt_p(self, q: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True,
        )

    def _fmt_f(self, q: str, a: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": q}, {"role": "assistant", "content": a}],
            tokenize=False, add_generation_prompt=False,
        )

    def train_step(self, prompts: List[str], answers: List[str], inner_steps: int = 2) -> float:
        p_txts = [self._fmt_p(p) for p in prompts]
        f_txts = [self._fmt_f(p, a) for p, a in zip(prompts, answers)]
        batch = self.tokenizer(f_txts, return_tensors="pt", padding=True, truncation=True, max_length=384)
        labels = batch["input_ids"].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        for i, pt in enumerate(p_txts):
            p_len = len(self.tokenizer(pt, add_special_tokens=False)["input_ids"])
            non_pad = (batch["attention_mask"][i] == 1).nonzero(as_tuple=False)
            st = int(non_pad[0].item()) if non_pad.numel() > 0 else 0
            labels[i, : min(labels.shape[1], st + p_len)] = -100
        batch["labels"] = labels
        sb = {k: v.to(self.device) for k, v in batch.items()}

        self.model.train()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        ls = 0.0
        for _ in range(inner_steps):
            self.opt.zero_grad(set_to_none=True)
            loss = self.model(**sb, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            self.opt.step()
            ls += float(loss.item())
        return ls / inner_steps

    @torch.no_grad()
    def generate_one(self, prompt: str, max_new_tokens: int = 160) -> str:
        self.model.eval()
        inp = self.tokenizer([self._fmt_p(prompt)], return_tensors="pt").to(self.device)
        in_len = int(inp["input_ids"].shape[1])
        ids = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(ids[0, in_len:], skip_special_tokens=True).strip()


def eval_domain(samples: List[dict], gen_fn, expected_col: int | None = None) -> Dict[str, Any]:
    proto_ok, exact_ok, route_ok = 0, 0, 0
    examples = []
    for i, s in enumerate(samples):
        out = gen_fn(s["prompt"])
        resp = out["response"] if isinstance(out, dict) else out
        p_hit = s["tag"] in resp
        e_hit = (s["code"] in resp) and (s["key"] in resp)
        proto_ok += int(p_hit)
        exact_ok += int(e_hit)
        if expected_col is not None and isinstance(out, dict):
            route_ok += int(out["routed_col_id"] == expected_col)
        if i < 3:
            examples.append({
                "prompt": s["prompt"],
                "target": s["answer"],
                "response": resp,
                "exact_ok": e_hit,
                "routed": out.get("routed_name") if isinstance(out, dict) else "single_lora",
            })
    N = len(samples)
    res = {
        "protocol_acc": round(proto_ok / N * 100.0, 2),
        "exact_code_key_acc": round(exact_ok / N * 100.0, 2),
        "examples": examples,
    }
    if expected_col is not None:
        res["route_acc"] = round(route_ok / N * 100.0, 2)
    return res


def eval_general_chinese(gen_fn) -> Dict[str, Any]:
    jargon = ("【安全应急", "[MYCELIA-DSL", "【星穹工坊", "XQ-", "SAFE-0", "@BRAIN(")
    clean_ok, fb_ok = 0, 0
    examples = []
    for i, (q, cat) in enumerate(GENERAL_CHINESE_QA):
        out = gen_fn(q)
        resp = out["response"] if isinstance(out, dict) else out
        is_clean = not any(j in resp for j in jargon)
        clean_ok += int(is_clean)
        if isinstance(out, dict):
            fb_ok += int(out["routed_col_id"] == -1)
        if i < 5:
            examples.append({
                "category": cat,
                "prompt": q,
                "response": resp,
                "clean_no_jargon": is_clean,
                "routed": out.get("routed_name") if isinstance(out, dict) else "single_lora",
            })
    N = len(GENERAL_CHINESE_QA)
    return {
        "clean_fluency_rate": round(clean_ok / N * 100.0, 2),
        "base_cortex_fallback_rate": round(fb_ok / N * 100.0, 2),
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="external_data/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--ckpt-dir", type=str, default="external_data/mycelia_llm_qwen_ckpt")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--steps-per-era", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr1, te1, tr2, te2, tr3, te3 = build_datasets()
    print(f"[1/5] Prepared 3 Chinese specialist domains: Train={len(tr1)}/{len(tr2)}/{len(tr3)} | Unseen Test={len(te1)}/{len(te2)}/{len(te3)} | General={len(GENERAL_CHINESE_QA)}", flush=True)

    print(f"\n[2/5] Streaming 3 Chinese domains into Mycelia-LLM (Qwen2.5-1.5B, {args.steps_per_era * 3} steps, 0 boundaries) ...", flush=True)
    mycelia = MyceliaLLMBrain(
        model_path=args.model_dir,
        device=device,
        lora_r=8,
        lora_alpha=16,
        lr=5.0e-4,
        shrinkage=0.22,
        surprise_base=1.25,
        mitosis_overflow=1.50,
        min_dev_age=8,
        competence_nll=0.35,
        mitosis_cooldown=8,
        max_columns=6,
        fallback_cos_thresh=0.45,
        fallback_z_thresh=4.0,
        use_gradient_checkpointing=True,
        verbose=True,
    )

    morph_rows = []
    pools = [tr1, tr2, tr3]
    step = 0
    for era_idx, pool in enumerate(pools):
        for s_in in range(args.steps_per_era):
            step += 1
            batch = [pool[int(i)] for i in rng.choice(len(pool), size=args.batch_size, replace=False)]
            info = mycelia.live_one_step(
                step=step,
                prompts=[b["prompt"] for b in batch],
                answers=[b["answer"] for b in batch],
                inner_steps=2,
            )
            info["era"] = era_idx + 1
            morph_rows.append(info)
            if (s_in + 1) % 10 == 0:
                print(
                    f"  Era {era_idx + 1} Step {step:2d} | S={info['surprise']:5.2f}σ "
                    f"(sens={info['s_sensory']:4.2f}, rpe={info['s_rpe']:4.2f}) | "
                    f"Cols={info['num_columns']} | NLL={info['train_nll']} | WP={info['write_protected']}",
                    flush=True,
                )

    col_labels = ["安全工程应急规程柱 (SAFE)", "Mycelia-DSL 编译器柱 (DSL)", "《星穹工坊》鉴宝师柱 (XQ)"]
    ckpt_path = mycelia.save_brain(args.ckpt_dir, col_labels=col_labels[: len(mycelia.col_names)])
    print(f"  Saved 3-column Chinese Mycelia-LLM brain to {ckpt_path}!", flush=True)

    print("\n[3/5] Evaluating Mycelia-LLM (Task-ID-Free) & Frozen Base Qwen2.5-1.5B ...", flush=True)
    res_mycelia = {
        "era1": eval_domain(te1, lambda q: mycelia.chat(q, max_new_tokens=140), expected_col=0),
        "era2": eval_domain(te2, lambda q: mycelia.chat(q, max_new_tokens=120), expected_col=1),
        "era3": eval_domain(te3, lambda q: mycelia.chat(q, max_new_tokens=140), expected_col=2),
        "general": eval_general_chinese(lambda q: mycelia.chat(q, max_new_tokens=120)),
    }
    res_base = {
        "era1": eval_domain(te1, lambda q: mycelia.chat(q, max_new_tokens=140, force_col_id=-1)),
        "era2": eval_domain(te2, lambda q: mycelia.chat(q, max_new_tokens=120, force_col_id=-1)),
        "era3": eval_domain(te3, lambda q: mycelia.chat(q, max_new_tokens=140, force_col_id=-1)),
        "general": eval_general_chinese(lambda q: mycelia.chat(q, max_new_tokens=120, force_col_id=-1)),
    }

    mycelia_mitosis = mycelia.mitosis_events
    mycelia_lora_params = mycelia.total_lora_params()
    mycelia_cols = len(mycelia.col_names)
    del mycelia
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n[4/5] Training & Evaluating Naive Sequential LoRA on identical 3-domain Chinese stream ...", flush=True)
    naive = NaiveSequentialLoRALLM(args.model_dir, device=device, lr=5.0e-4)
    rng_n = np.random.default_rng(args.seed)
    for era_idx, pool in enumerate(pools):
        last_l = 0.0
        for _ in range(args.steps_per_era):
            batch = [pool[int(i)] for i in rng_n.choice(len(pool), size=args.batch_size, replace=False)]
            last_l = naive.train_step([b["prompt"] for b in batch], [b["answer"] for b in batch], inner_steps=2)
        print(f"  Naive LoRA finished Era {era_idx + 1} (last_NLL={last_l:.4f})", flush=True)

    res_naive = {
        "era1": eval_domain(te1, lambda q: naive.generate_one(q, max_new_tokens=140)),
        "era2": eval_domain(te2, lambda q: naive.generate_one(q, max_new_tokens=120)),
        "era3": eval_domain(te3, lambda q: naive.generate_one(q, max_new_tokens=140)),
        "general": eval_general_chinese(lambda q: naive.generate_one(q, max_new_tokens=120)),
    }

    print("\n[5/5] Exporting Chinese LLM summary JSON, morphogenesis CSV & Origin 2024 spec ...", flush=True)
    out_dir = Path(args.out_dir)

    def _avg_exact(r):
        return round(float(np.mean([r["era1"]["exact_code_key_acc"], r["era2"]["exact_code_key_acc"], r["era3"]["exact_code_key_acc"]])), 2)

    def _avg_proto(r):
        return round(float(np.mean([r["era1"]["protocol_acc"], r["era2"]["protocol_acc"], r["era3"]["protocol_acc"]])), 2)

    summary = {
        "version": "2.2.0-LLM",
        "backbone": "Qwen/Qwen2.5-1.5B-Instruct",
        "elapsed_sec": round(time.time() - t0, 1),
        "mycelia_llm": {
            "num_columns": mycelia_cols,
            "total_lora_params": mycelia_lora_params,
            "mitosis_events": mycelia_mitosis,
            "avg_exact_acc": _avg_exact(res_mycelia),
            "avg_protocol_acc": _avg_proto(res_mycelia),
            "details": res_mycelia,
        },
        "naive_sequential_lora": {
            "avg_exact_acc": _avg_exact(res_naive),
            "avg_protocol_acc": _avg_proto(res_naive),
            "details": res_naive,
        },
        "frozen_base_qwen15b": {
            "avg_exact_acc": _avg_exact(res_base),
            "avg_protocol_acc": _avg_proto(res_base),
            "details": res_base,
        },
    }
    (out_dir / "v22_llm_qwen_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out_dir / "v22_llm_morphogenesis.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Step", "Era", "Surprise_Sigma", "S_Sensory", "S_RPE", "LIF_Pool", "Num_Columns", "Total_LoRA_Params", "Grew_Now"])
        for row in morph_rows:
            w.writerow([
                row["step"], row["era"], row["surprise"], row["s_sensory"], row["s_rpe"],
                row["surprise_pool"], row["num_columns"], row["total_lora_params"], row["grew_now"],
            ])

    origin_spec = {
        "output_dir": ".",
        "opju_name": "Mycelia_v22_LLM_Qwen15B.opju",
        "books": [
            {
                "name": "LLMMOR",
                "csv": "v22_llm_morphogenesis.csv",
                "col_names": {
                    "1": "Chinese LLM Streaming Step (0 Era Signals)",
                    "3": "Dual-Channel Free-Energy Surprise (sigma)",
                    "7": "Active LoRA Cortical Columns (Auto 1 -> 3)",
                },
            }
        ],
        "graphs": [
            {
                "name": "v22_Fig1_LLMMor",
                "filename": "Origin_v22_Fig1_LLM_Qwen15B_Morphogenesis_DualY",
                "book": "LLMMOR",
                "x_col": 1,
                "y_cols": [7],
                "colors": [4],
                "widths": [2200],
                "dashes": [0],
                "x_label": "Streaming Step on Qwen2.5-1.5B (Safety -> DSL -> Lore)",
                "y_label": "Active LoRA Cortical Columns (Count)",
                "x_range": [0, 95, 15],
                "y_range": [0, 4.2, 1],
                "vlines": [30.5, 60.5],
                "hlines": [],
                "legend_pos": [26, 3.85],
                "legend_fsize": 10,
                "right_y": {
                    "y_col": 3,
                    "y_range": [0, 12.5, 2],
                    "color": 2,
                    "width": 1600,
                    "legend_pos": [28, 9.8],
                },
            }
        ],
    }
    (out_dir / "origin_v22_llm_spec.json").write_text(json.dumps(origin_spec, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ MYCELIA-LLM (Qwen2.5-1.5B) 3-DOMAIN CHINESE SUMMARY ================", flush=True)
    for label, r in [
        ("Mycelia-LLM (0-Boundary, 3 LoRA Cols)", res_mycelia),
        ("Naive Sequential LoRA (1 LoRA)", res_naive),
        ("Frozen Base Qwen2.5-1.5B (Zero-Shot)", res_base),
    ]:
        print(
            f"  {label:38s} | E1={r['era1']['exact_code_key_acc']:5.1f}% | "
            f"E2={r['era2']['exact_code_key_acc']:5.1f}% | E3={r['era3']['exact_code_key_acc']:5.1f}% | "
            f"Avg={_avg_exact(r):5.1f}% | GenClean={r['general']['clean_fluency_rate']:5.1f}%",
            flush=True,
        )
    print(f"  Mycelia-LLM Base-Cortex Fallback on General Chinese QA: {res_mycelia['general']['base_cortex_fallback_rate']:.1f}%", flush=True)
    print(f"  Mycelia-LLM Mitosis Events: {mycelia_mitosis}", flush=True)
    print(f"  Total elapsed: {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
