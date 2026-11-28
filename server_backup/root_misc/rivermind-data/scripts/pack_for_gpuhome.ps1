# ============================================================
# 打包上传物料到智川云（gpuhome.cc）
# ============================================================
# 用法:
#   powershell -ExecutionPolicy Bypass -File .\pack_for_gpuhome.ps1
#
# 产出（默认在 D:\gpuhome_upload\）:
#   MutilModel_3485988898.zip   代码包（排除 ResTest/logs/__pycache__ 等）
#   scripts.zip                 工作区脚本包（评测/诊断用，仓库外平级）
#   uav_data.tar                主数据集 4.63 GB（排除 _vis/_calib/demo_*）
#   uav_hard.tar                困难子集 47.7 MB（自动注入 frame_kinds.json）
#   baseline_best.pt            基线权重（若本地找得到）
#
# 说明:
#   - 数据必须先打成一个 tar：uav_data 有 225,865 个小文件，
#     逐个 scp 会因单文件往返开销变得极慢；打包后快数倍。
#   - tar 用系统自带 tar.exe（Win10 1803+ 已内置），无需额外安装。
#   - scripts/ 与仓库平级（eval_hard_subset.py 的 find_repo_root 依赖此布局），
#     必须单独打包上传到 /root/rivermind-data/scripts/，否则困难子集验收跑不了。
#   - frame_kinds.json 是 --groups 分组评测的必需清单，会自动补进 uav_hard.tar。
# ============================================================

param(
    [switch]$CodeOnly,   # 只打代码包 + 脚本包（数据已在服务器上时用）
    [switch]$DataOnly,   # 只打数据 tar
    [string]$OutDir = "D:\gpuhome_upload"   # 产出目录（可覆盖）
)

$ErrorActionPreference = "Stop"

# ================= 配置区 =================
$SRC_CODE = "C:\Users\不如喝茶去\Desktop\双光谱毕设\MutilModel_3485988898"
$SRC_SCRIPTS = "C:\Users\不如喝茶去\Desktop\双光谱毕设\scripts"
$SRC_DATA = "D:\uav_data"
$SRC_HARD = "D:\uav_hard"
$OUT      = $OutDir

# 困难子集分组评测必需清单（本地 uav_hard 缺失，从工作区补）
$FRAME_KINDS = "$SRC_SCRIPTS\frame_kinds.json"

# 工作区脚本里评测/诊断真正需要的（避免把 __pycache__ / 无关实验脚本传上去）
$SCRIPT_INCLUDE = @(
    "eval_hard_subset.py",
    "make_hard_subset.py",
    "prebuild_hard_cache.py",
    "diag_fusion_attribution.py",
    "config.py",
    "frame_kinds.json"
)

# 基线权重候选（用于 B1-1 对照评测；找到哪个算哪个）
$BASE_PT_CANDIDATES = @(
    "$SRC_CODE\ResTest\abl_A0-2_dual_head_dfs\weights\best.pt",
    "$SRC_CODE\ResTest\abl_A0-1_dual_head\weights\best.pt",
    "$SRC_CODE\ResTest\abl_A0-3_dual_head_nodfs\weights\best.pt"
)
# ==========================================

New-Item -ItemType Directory -Force -Path $OUT | Out-Null

function Get-SizeMB($path) {
    if (Test-Path $path -PathType Container) {
        $s = Get-ChildItem $path -Recurse -File -ErrorAction SilentlyContinue
    } else {
        $s = Get-Item $path
    }
    return [math]::Round(($s | Measure-Object Length -Sum).Sum / 1MB, 1)
}

# -------- 1. 代码包 --------
function Pack-Code {
    Write-Host "`n[*] 打包代码..."
    if (-not (Test-Path $SRC_CODE)) { throw "找不到代码目录: $SRC_CODE" }

    $stage = Join-Path $env:TEMP "gpuhome_code_stage"
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $stage | Out-Null

    $dst = Join-Path $stage "MutilModel_3485988898"
    Write-Host "    robocopy (排除 ResTest logs __pycache__ .git .idea .vs)..."
    robocopy $SRC_CODE $dst /E `
        /XD ResTest logs __pycache__ .git .idea .vs `.mypy_cache .pytest_cache `
        /XF *.pyc *.log .DS_Store `
        /NFL /NDL /NJH /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy 失败, 退出码 $LASTEXITCODE" }

    $zip = Join-Path $OUT "MutilModel_3485988898.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Write-Host "    压缩 -> $zip"
    Compress-Archive -Path $dst -DestinationPath $zip -CompressionLevel Optimal -Force

    Write-Host ("[ok] 代码包完成: {0} MB" -f (Get-SizeMB $zip))
    Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
}

# -------- 1b. 工作区脚本包（评测/诊断，仓库外平级） --------
function Pack-Scripts {
    Write-Host "`n[*] 打包工作区脚本（困难子集验收用）..."
    if (-not (Test-Path $SRC_SCRIPTS)) { throw "找不到脚本目录: $SRC_SCRIPTS" }

    $stage = Join-Path $env:TEMP "gpuhome_scripts_stage"
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    $dst = Join-Path $stage "scripts"
    New-Item -ItemType Directory -Force -Path $dst | Out-Null

    $missing = @()
    foreach ($f in $SCRIPT_INCLUDE) {
        $src = Join-Path $SRC_SCRIPTS $f
        if (Test-Path $src) {
            Copy-Item $src (Join-Path $dst $f) -Force
            Write-Host "    + $f"
        } else {
            $missing += $f
            Write-Host "    [!] 缺失: $f"
        }
    }
    if ($missing.Count -gt 0) {
        Write-Host "[!] 以下文件未找到，评测可能失败: $($missing -join ', ')"
    }

    $zip = Join-Path $OUT "scripts.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path $dst -DestinationPath $zip -CompressionLevel Optimal -Force

    Write-Host ("[ok] scripts.zip 完成: {0} MB" -f (Get-SizeMB $zip))
    Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
}

# -------- 2. 数据 tar --------
function Pack-Data {
    Write-Host "`n[*] 打包主数据集 uav_data（225,865 文件，需几分钟）..."
    if (-not (Test-Path $SRC_DATA)) { throw "找不到数据目录: $SRC_DATA" }

    $tar = Join-Path $OUT "uav_data.tar"
    if (Test-Path $tar) { Remove-Item $tar -Force }

    Push-Location $SRC_DATA
    try {
        tar -cf $tar `
            --exclude=./_vis --exclude=./_calib `
            --exclude=./demo_frames --exclude=./demo_videos `
            --exclude=./.yolo_cfg .
        if ($LASTEXITCODE -ne 0) { throw "tar 失败, 退出码 $LASTEXITCODE" }
    } finally { Pop-Location }

    Write-Host ("[ok] uav_data.tar 完成: {0} MB" -f (Get-SizeMB $tar))

    Write-Host "`n[*] 打包困难子集 uav_hard..."
    if (-not (Test-Path $SRC_HARD)) { Write-Host "[!] 跳过: 找不到 $SRC_HARD"; return }

    # frame_kinds.json 缺失时自动补入（--groups 分组评测的硬依赖）
    $hk = Join-Path $SRC_HARD "frame_kinds.json"
    $injected = $false
    if (-not (Test-Path $hk)) {
        if (Test-Path $FRAME_KINDS) {
            # 必须用 try/catch：源目录可能只读或无权限，
            # 若这里静默失败、$injected 仍为 false，tar 会漏掉该文件却毫无提示。
            try {
                Copy-Item $FRAME_KINDS $hk -Force -ErrorAction Stop
                $injected = $true
                Write-Host "    + 注入 frame_kinds.json（原缺失）"
            } catch {
                $injected = $false
                throw ("注入 frame_kinds.json 失败（源目录不可写？）: $($_.Exception.Message)`n" +
                       "    请手动复制: copy `"$FRAME_KINDS`" `"$hk`"")
            }
        } else {
            Write-Host "[!] frame_kinds.json 既不在 uav_hard 也不在工作区 -> 验收 --groups 会失败"
            Write-Host "    先生成: python scripts\make_hard_subset.py --out D:\uav_hard --splits val"
        }
    } else {
        Write-Host "    = frame_kinds.json 已存在"
    }

    $tar2 = Join-Path $OUT "uav_hard.tar"
    if (Test-Path $tar2) { Remove-Item $tar2 -Force }

    Push-Location $SRC_HARD
    try {
        tar -cf $tar2 .
        if ($LASTEXITCODE -ne 0) { throw "tar 失败, 退出码 $LASTEXITCODE" }

        # 打包后复查：确认清单确实进了 tar（防注入失败却被吞掉）
        $inTar = (tar -tf $tar2 | Where-Object { $_ -match 'frame_kinds\.json$' })
        if ($inTar) {
            Write-Host "    [check] frame_kinds.json 已在 tar 内 ✅"
        } else {
            Write-Host "    [check] [!!] tar 内没有 frame_kinds.json -> --groups 分组评测会失败"
            Write-Host "            补救: 直接 scp 该文件到服务器的 uav_hard/ 目录"
        }
    } finally { Pop-Location }
    Write-Host ("[ok] uav_hard.tar 完成: {0} MB" -f (Get-SizeMB $tar2))

    # 回滚注入，避免污染源目录（若源目录本就没有该文件）
    if ($injected) { Remove-Item $hk -Force -ErrorAction SilentlyContinue }
}

# -------- 3. 基线权重 --------
function Copy-BaseWeights {
    Write-Host "`n[*] 找基线权重（B1-1 对照评测用）..."
    $found = $null
    foreach ($c in $BASE_PT_CANDIDATES) {
        if (Test-Path $c) { $found = $c; break }
    }
    if (-not $found) {
        Write-Host "[!] 未找到基线 best.pt，跳过。"
        Write-Host "    若需要对照，请手动把 best.pt 放到 $OUT"
        return
    }
    $dst = Join-Path $OUT "baseline_best.pt"
    Copy-Item $found $dst -Force
    Write-Host "[ok] 已复制: $found"
    Write-Host "     -> $dst"
}

# ================= main =================
Write-Host "=" * 60
Write-Host "打包上传物料 -> $OUT"
Write-Host "=" * 60

if (-not $DataOnly) { Pack-Code; Pack-Scripts }
if (-not $CodeOnly) { Pack-Data }
Copy-BaseWeights

Write-Host "`n" + ("=" * 60)
Write-Host "完成。$OUT 内容："
Get-ChildItem $OUT | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,1)}} |
    Format-Table -AutoSize | Out-String | Write-Host
Write-Host "=" * 60
