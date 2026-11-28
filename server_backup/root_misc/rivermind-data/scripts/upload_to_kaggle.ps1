# ============================================================
# 上传到 Kaggle：代码仓库（默认）｜可选一并打包并上传数据 tar
# ============================================================
# 用法（在 PowerShell 里）:
#   powershell -ExecutionPolicy Bypass -File .\upload_to_kaggle.ps1 -Check
#   powershell -ExecutionPolicy Bypass -File .\upload_to_kaggle.ps1
#   powershell -ExecutionPolicy Bypass -File .\upload_to_kaggle.ps1 -All
#
#   参数:
#     -Check  只安装/检查 kaggle CLI 并检查登录, 不上传
#     -All    上传代码仓库之后, 再把 D:\uav_data 打成 tar 一并上传
#
#   说明:
#     - 代码仓库按"整目录"上传(方式 B), 排除 ResTest/logs/__pycache__/git 等
#     - 若你之后想用模板的 tar 模式(读数据更快更稳), 用 -All 传一个 tar 包即可
# ============================================================

param(
    [switch]$Check,   # 只检查环境, 不上传
    [switch]$All      # 同时打包并上传数据 tar
)

$ErrorActionPreference = "Stop"
chcp 65001 > $null

# ================= 配置区: 改成你的 =================
$USERNAME  = "senhuafan"                          # kaggle.com/ 后面那段
$CODE_SLUG = "mutilmodel-code"                    # 代码仓库 dataset slug
$DATA_SLUG = "uav-data"                           # 数据 dataset slug(已上传, slug=uav-data)
$SRC_CODE  = "C:\Users\不如喝茶去\Desktop\双光谱毕设\MutilModel_3485988898"
$SRC_DATA  = "D:\uav_data"
$UPLOAD    = "D:\kaggle_upload"
# ===================================================

# -------- 1. kaggle CLI ----------
function Test-KaggleCli {
    $k = Get-Command kaggle -ErrorAction SilentlyContinue
    if (-not $k) {
        Write-Host "[i] 未找到 kaggle CLI, 正在用 pip 安装..."
        python -m pip install --upgrade kaggle
        if ($LASTEXITCODE -ne 0) { throw "pip 安装 kaggle 失败" }
        # 刷新 PATH, 让刚装的 kaggle 可见
        $pyScripts = Get-ChildItem "$env:APPDATA\Python" -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName "Scripts" }
        foreach ($s in $pyScripts) {
            if (Test-Path (Join-Path $s "kaggle.exe") -and ($env:Path -notlike "*$s*")) {
                $env:Path = "$s;$env:Path"
                break
            }
        }
        $k = Get-Command kaggle -ErrorAction SilentlyContinue
        if (-not $k) { throw "pip 安装后仍找不到 kaggle, 请检查 PATH" }
    }
    Write-Host "[ok] kaggle: $($k.Source)"
    Write-Host "     version: $(kaggle --version)"
}

# -------- 2. 登录(新版 KGAT Access Token 或老式 kaggle.json) ----------
function Test-KaggleAuth {
    $kdir   = Join-Path $env:USERPROFILE ".kaggle"
    $json3  = Join-Path $kdir "kaggle.json"      # 老式 username+key
    $tokfil = Join-Path $kdir "access_token"     # 新版 KGAT token 文件

    if (Test-Path $json3) {
        Write-Host "[ok] 凭据(老式 kaggle.json): $json3"
        return
    }
    if ($env:KAGGLE_API_TOKEN) {
        Write-Host "[ok] 环境变量 KAGGLE_API_TOKEN 已设置(长度 $($env:KAGGLE_API_TOKEN.Length))"
        return
    }
    if (Test-Path $tokfil) {
        Write-Host "[ok] 凭据(新版 access_token): $tokfil"
        return
    }

    Write-Host "[!] 未找到 Kaggle 凭证(KGAT 新版 token)。任选其一:"
    Write-Host "      1) 本次会话临时(关终端后失效):"
    Write-Host "           $env:KAGGLE_API_TOKEN = '<你的KGAT token>'"
    Write-Host "      2) 永久(重开终端仍有效):"
    Write-Host '           setx KAGGLE_API_TOKEN "<你的KGAT token>"'
    Write-Host "      3) 或写进文件:"
    Write-Host "           New-Item -ItemType Directory -Force $kdir | Out-Null"
    Write-Host "           Set-Content -Path $tokfil -Value '<你的KGAT token>' -NoNewline"
    throw "请先配置 Kaggle 凭证(见上方提示)"
}

# -------- 3. robocopy 代码仓库 ----------
function Copy-Code {
    $dst = Join-Path $UPLOAD "$CODE_SLUG\MutilModel_3485988898"
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
    Write-Host "[*] robocopy 复制代码:"
    Write-Host "      $SRC_CODE"
    Write-Host "      ->  $dst"
    robocopy $SRC_CODE $dst /E `
        /XD ResTest logs __pycache__ .git .idea .vs `
        /XF *.pyc *.log .DS_Store `
        /NFL /NDL /NJH /NP
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy 失败, 退出码 $LASTEXITCODE"
    }
    Write-Host "[ok] robocopy 完成 (退出码 $LASTEXITCODE, 0~7 均为正常)"
}

# -------- 4. 元数据改写 + 上传 + 验证 ----------
function Publish-Dataset {
    param($dir, $slug)
    Push-Location $dir
    try {
        Write-Host "`n[*] 生成 dataset-metadata.json ..."
        kaggle datasets init -p .
        $metaFile = Join-Path $dir "dataset-metadata.json"
        $meta = Get-Content $metaFile -Raw | ConvertFrom-Json
        $meta.id    = "$USERNAME/$slug"
        $meta.title = $slug
        # 用 WriteAllText(UTF-8 无 BOM) 写回, 避免 BOM 让 kaggle CLI 的 python 解析失败
        [System.IO.File]::WriteAllText(
            $metaFile,
            ($meta | ConvertTo-Json -Depth 5),
            (New-Object System.Text.UTF8Encoding($false))
        )
        Write-Host "[*] 上传 ${USERNAME}/${slug} 中...(大文件较慢, 请耐心)"
        # 新版 Kaggle CLI 2.x: --dir-mode 需显式给值(skip|zip|tar), 默认 skip(跳过子目录)。
        # zip = 把整目录打成 .zip 上传(Notebook 侧需解压, 由模板 cell 4 自动处理)。
        kaggle datasets create -p . --dir-mode zip
        if ($LASTEXITCODE -ne 0) { throw "kaggle datasets create 失败(退出码 $LASTEXITCODE)" }
        Write-Host "[ok] 上传提交成功。状态查询仅作参考(新 CLI 个别情况返回 403, 以 Kaggle 网页为准):"
        & kaggle datasets status "$USERNAME/$slug" 2>$null
    } finally {
        Pop-Location
    }
}

# -------- 5. 打包数据 tar (可选) ----------
function New-DataTar {
    $dir = Join-Path $UPLOAD $DATA_SLUG
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $tar = Join-Path $dir "uav_data.tar"
    if (Test-Path $tar) {
        Write-Host "[*] 已存在 $tar, 先删除重打..."
        Remove-Item $tar
    }
    Write-Host "[*] 打包 -> $tar  (排除 _vis/_calib/demo_*/.yolo_cfg)"
    tar -cf $tar -C $SRC_DATA `
        --exclude=./_vis --exclude=./_calib `
        --exclude=./demo_frames --exclude=./demo_videos --exclude=./.yolo_cfg .
    if ($LASTEXITCODE -ne 0) { throw "tar 打包失败" }
    Write-Host "[ok] tar 完成: {0} MB" -f [math]::Round((Get-Item $tar).Length / 1MB, 1)
}

# ================= main =================
Test-KaggleCli
Test-KaggleAuth

if ($Check) {
    Write-Host "`n[ok] 环境检查通过。接下来正式上传直接运行:"
    Write-Host "      powershell -ExecutionPolicy Bypass -File .\upload_to_kaggle.ps1"
    exit 0
}

if ($USERNAME -like "*PLEASE_SET*") {
    throw "请先在脚本顶部把 `$USERNAME 改成你的 Kaggle 用户名"
}

Copy-Code
Publish-Dataset (Join-Path $UPLOAD $CODE_SLUG) $CODE_SLUG

if ($All) {
    New-DataTar
    Publish-Dataset (Join-Path $UPLOAD $DATA_SLUG) $DATA_SLUG
}

Write-Host "`n[done] 全部完成。回到模板, 把 DATA_SLUG / CODE_SLUG 与上面实际 slug 对齐即可。"