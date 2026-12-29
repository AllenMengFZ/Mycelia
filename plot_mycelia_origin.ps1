# ==============================================================================
# Origin 2024 离线自动化科研绘图脚本 — Mycelia 80 步自然无干预演化实验 (出版精修版)
# 安全原则：仅通过本地 COM (Origin.ApplicationSI) 离线导入 CSV、绘图并导出 PNG/OPJU，
#           严禁触碰 Origin 升级程序、联网接口、安装目录或任何许可证文件！
# ==============================================================================
$ErrorActionPreference = 'Stop'

$projDir = 'C:\Users\18036\Desktop\Mycelia-智丝通识自生长框架'
$ioDir   = Join-Path $env:TEMP 'mycelia_origin_io'
New-Item -ItemType Directory -Force -Path $ioDir | Out-Null

$phyCsvAscii = Join-Path $ioDir 'phy80.csv'
$visCsvAscii = Join-Path $ioDir 'vis80.csv'
Copy-Item (Join-Path $projDir 'autonomous_physics_80steps.csv') $phyCsvAscii -Force
Copy-Item (Join-Path $projDir 'autonomous_visual_80steps.csv')  $visCsvAscii -Force

$opjuAscii = Join-Path $ioDir 'Mycelia_Autonomous_80Steps.opju'
$opjuDest  = Join-Path $projDir 'Mycelia_Autonomous_80Steps.opju'

Get-Process Origin64 -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 600

function Run-LT($app, [string[]]$cmds) {
  foreach ($c in $cmds) {
    $ok = $app.Execute($c)
    if (-not $ok) {
      Write-Warning "LabTalk False: $c"
    }
  }
}

$app = $null
try {
  $app = New-Object -ComObject Origin.ApplicationSI
  $app.Visible = 0
  Run-LT $app @('doc -s;')
  $app.NewProject() | Out-Null

  # 导入两份 80 步密集数据并锁定工作簿短名
  Run-LT $app @(
    'newbook option:=lsname;',
    "impASC fname:=`"$phyCsvAscii`" options.ImpMode:=0 options.Sparklines:=0 options.Names.FNameToBk:=0 options.Names.FNameToSht:=0;",
    'win -r %H PhyBook;',
    'wks.col1.lname$="Evolution Step";',
    'wks.col3.lname$="Mycelia (Autonomous)";',
    'wks.col4.lname$="Fixed Transformer";',
    'wks.col5.lname$="Fixed JEPA";',
    'wks.col6.lname$="Era 1 Memory";',
    'wks.col7.lname$="Era 2 Memory";',
    'wks.col8.lname$="Era 3 Memory";',
    'wks.col11.lname$="Mycelia (Faulty Probes)";',
    'wks.col14.lname$="Global Surprise (sigma)";',
    'wks.col16.lname$="Living Columns";'
  )

  Run-LT $app @(
    'newbook option:=lsname;',
    "impASC fname:=`"$visCsvAscii`" options.ImpMode:=0 options.Sparklines:=0 options.Names.FNameToBk:=0 options.Names.FNameToSht:=0;",
    'win -r %H VisBook;',
    'wks.col1.lname$="Evolution Step";',
    'wks.col3.lname$="Mycelia (Autonomous)";',
    'wks.col4.lname$="Fixed Transformer";',
    'wks.col5.lname$="Fixed JEPA";'
  )

  # ------------------------------------------------------------------
  # 图 1：物理世界 80 步连续准确率 & 坏探头鲁棒对比
  # 颜色索引说明：1=黑, 2=红, 3=绿, 4=蓝, 8=橄榄绿, 10=紫, 15=橙 (严禁用 18=白!)
  # ------------------------------------------------------------------
  Run-LT $app @(
    'win -a PhyBook;',
    'plotxy iy:=[PhyBook]1!((1,3),(1,4),(1,5),(1,11)) plot:=200 ogl:=[<new template:=line name:="Fig1_PhyAcc">];',
    'win -a Fig1_PhyAcc;',
    'page.nodark = 1;',
    'layer.x.from = 0; layer.x.to = 82; layer.x.inc = 10;',
    'layer.y.from = 0; layer.y.to = 112; layer.y.inc = 20;',
    'layer.x.opposite = 1; layer.y.opposite = 1;',
    'layer.x.ticks = 1; layer.y.ticks = 1;',
    'layer.x.label.font = font("Arial"); layer.y.label.font = font("Arial");',
    'xb.text$ = "Autonomous Evolution Step (Time Window)";',
    'yl.text$ = "Task-ID-Free Accuracy (%)";',
    'xb.font = font("Arial"); yl.font = font("Arial");',
    'xb.fsize = 20; yl.fsize = 20;',
    'layer -gu;',
    'layer.plot = 1; set %C -c 10; set %C -w 1800;',
    'layer.plot = 2; set %C -c 1;  set %C -w 1400; set %C -d 1;',
    'layer.plot = 3; set %C -c 4;  set %C -w 1400; set %C -d 2;',
    'layer.plot = 4; set %C -c 8;  set %C -w 1600;',
    'draw -n vline1 -l -v 26.5; vline1.color = 15; vline1.lineType = 2; vline1.linewidth = 1.2;',
    'draw -n vline2 -l -v 53.5; vline2.color = 15; vline2.lineType = 2; vline2.linewidth = 1.2;',
    'legend -s;',
    'legend.font = font("Arial"); legend.fsize = 13; legend.background = 1;',
    'legend.x = 64; legend.y = 95;',
    "expGraph type:=png filename:=`"Origin_Fig1_Physics_80Step_Accuracy`" path:=`"$ioDir`" overwrite:=replace;"
  )

  # ------------------------------------------------------------------
  # 图 2：物理世界三纪元独立记忆演化轨迹
  # ------------------------------------------------------------------
  Run-LT $app @(
    'win -a PhyBook;',
    'plotxy iy:=[PhyBook]1!((1,6),(1,7),(1,8)) plot:=200 ogl:=[<new template:=line name:="Fig2_EraMem">];',
    'win -a Fig2_EraMem;',
    'page.nodark = 1;',
    'layer.x.from = 0; layer.x.to = 82; layer.x.inc = 10;',
    'layer.y.from = -2; layer.y.to = 112; layer.y.inc = 20;',
    'layer.x.opposite = 1; layer.y.opposite = 1;',
    'layer.x.ticks = 1; layer.y.ticks = 1;',
    'layer.x.label.font = font("Arial"); layer.y.label.font = font("Arial");',
    'xb.text$ = "Autonomous Evolution Step (Time Window)";',
    'yl.text$ = "Per-Era Retention & Learning Accuracy (%)";',
    'xb.font = font("Arial"); yl.font = font("Arial");',
    'xb.fsize = 20; yl.fsize = 20;',
    'layer -gu;',
    'layer.plot = 1; set %C -c 4;  set %C -w 1800;',
    'layer.plot = 2; set %C -c 8;  set %C -w 1700;',
    'layer.plot = 3; set %C -c 10; set %C -w 1800;',
    'draw -n vline1 -l -v 26.5; vline1.color = 15; vline1.lineType = 2; vline1.linewidth = 1.2;',
    'draw -n vline2 -l -v 53.5; vline2.color = 15; vline2.lineType = 2; vline2.linewidth = 1.2;',
    'legend -s;',
    'legend.font = font("Arial"); legend.fsize = 14; legend.background = 1;',
    'legend.x = 14; legend.y = 32;',
    "expGraph type:=png filename:=`"Origin_Fig2_Physics_Era_Memory`" path:=`"$ioDir`" overwrite:=replace;"
  )

  # ------------------------------------------------------------------
  # 图 3：物理世界活体形态发生双 Y 轴图（左：Surprise 脉冲；右：柱数自生长阶梯）
  # ------------------------------------------------------------------
  Run-LT $app @(
    'win -a PhyBook;',
    'plotxy iy:=[PhyBook]1!(1,14) plot:=200 ogl:=[<new template:=line name:="Fig3_Morpho">];',
    'win -a Fig3_Morpho;',
    'page.nodark = 1;',
    'layer.x.from = 0; layer.x.to = 82; layer.x.inc = 10;',
    'layer.y.from = -0.5; layer.y.to = 10.0; layer.y.inc = 2;',
    'layer.x.ticks = 1; layer.y.ticks = 1;',
    'layer.x.label.font = font("Arial"); layer.y.label.font = font("Arial");',
    'xb.text$ = "Autonomous Evolution Step (Time Window)";',
    'yl.text$ = "Global Novelty Surprise (sigma)";',
    'xb.font = font("Arial"); yl.font = font("Arial");',
    'xb.fsize = 20; yl.fsize = 20;',
    'layer.plot = 1; set %C -c 2; set %C -w 1800;',
    'draw -n hth -l -h 1.10; hth.color = 15; hth.lineType = 2; hth.linewidth = 1.2;',
    'legend -s;',
    'legend.font = font("Arial"); legend.fsize = 14; legend.background = 1;',
    'legend.x = 17; legend.y = 9.0;',
    'layer -n y;',
    'page.active = 2;',
    'plotxy iy:=[PhyBook]1!(1,16) plot:=200 ogl:=2;',
    'layer.x.from = 0; layer.x.to = 82; layer.x.inc = 10;',
    'layer.y.from = 0; layer.y.to = 4.2; layer.y.inc = 1;',
    'layer.y.ticks = 1;',
    'layer.y.label.font = font("Arial");',
    'label -r yr "Living Cortical Columns";',
    'layer.plot = 1; set %C -c 10; set %C -w 2000;',
    'legend -s;',
    'legend.font = font("Arial"); legend.fsize = 14; legend.background = 1;',
    'legend.x = 60; legend.y = 3.85;',
    'page.active = 1;',
    "expGraph type:=png filename:=`"Origin_Fig3_Morphogenesis_DualY`" path:=`"$ioDir`" overwrite:=replace;"
  )

  # ------------------------------------------------------------------
  # 图 4：视觉世界 80 步无干预自然演化曲线
  # ------------------------------------------------------------------
  Run-LT $app @(
    'win -a VisBook;',
    'plotxy iy:=[VisBook]1!((1,3),(1,4),(1,5)) plot:=200 ogl:=[<new template:=line name:="Fig4_VisAcc">];',
    'win -a Fig4_VisAcc;',
    'page.nodark = 1;',
    'layer.x.from = 0; layer.x.to = 82; layer.x.inc = 10;',
    'layer.y.from = 0; layer.y.to = 112; layer.y.inc = 20;',
    'layer.x.opposite = 1; layer.y.opposite = 1;',
    'layer.x.ticks = 1; layer.y.ticks = 1;',
    'layer.x.label.font = font("Arial"); layer.y.label.font = font("Arial");',
    'xb.text$ = "Autonomous Evolution Step (Visual World)";',
    'yl.text$ = "Task-ID-Free Seen-Classes Accuracy (%)";',
    'xb.font = font("Arial"); yl.font = font("Arial");',
    'xb.fsize = 20; yl.fsize = 20;',
    'layer -gu;',
    'layer.plot = 1; set %C -c 10; set %C -w 1800;',
    'layer.plot = 2; set %C -c 1;  set %C -w 1400; set %C -d 1;',
    'layer.plot = 3; set %C -c 4;  set %C -w 1400; set %C -d 2;',
    'draw -n vline1 -l -v 26.5; vline1.color = 15; vline1.lineType = 2; vline1.linewidth = 1.2;',
    'draw -n vline2 -l -v 53.5; vline2.color = 15; vline2.lineType = 2; vline2.linewidth = 1.2;',
    'legend -s;',
    'legend.font = font("Arial"); legend.fsize = 14; legend.background = 1;',
    'legend.x = 64; legend.y = 95;',
    "expGraph type:=png filename:=`"Origin_Fig4_Visual_80Step_Accuracy`" path:=`"$ioDir`" overwrite:=replace;"
  )

  $saved = $app.Save($opjuAscii)
  Write-Output "Saved OPJU ($saved): $opjuAscii"
} finally {
  if ($null -ne $app) {
    try { $app.IsModified = $false } catch {}
    try { $app.Exit() | Out-Null } catch {}
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
  }
  Get-Process Origin64 -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}

foreach ($f in Get-ChildItem $ioDir -Filter "Origin_Fig*.png") {
  Copy-Item $f.FullName (Join-Path $projDir $f.Name) -Force
}
if (Test-Path $opjuAscii) {
  Copy-Item $opjuAscii $opjuDest -Force
}
Get-ChildItem $projDir -Filter "Origin_Fig*.png" | Select-Object Name, @{N='SizeKB';E={[math]::Round($_.Length/1KB,1)}}
