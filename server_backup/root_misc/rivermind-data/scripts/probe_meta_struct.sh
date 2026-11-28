#!/bin/bash
# 探查 v2 metadata 的真实结构（此前按 list-of-records 解析得到 seq=0，说明字段名/层级与假设不符）。
set -u
V2=/root/rivermind-data/uav_data_v2
echo "===== 文件清单 ====="
ls -la "${V2}/metadata/" 2>/dev/null
echo
echo "===== test.json 顶层结构 ====="
/opt/conda/bin/python - <<'PY'
import json
p = "/root/rivermind-data/uav_data_v2/metadata/test.json"
d = json.load(open(p, encoding="utf-8"))
print("type:", type(d).__name__)
if isinstance(d, dict):
    print("top keys:", list(d.keys())[:20])
    for k, v in list(d.items())[:6]:
        print(f"  [{k}] type={type(v).__name__}", end="")
        if isinstance(v, list):
            print(f" len={len(v)}")
            if v:
                print("      first item type:", type(v[0]).__name__)
                if isinstance(v[0], dict):
                    print("      first item keys:", list(v[0].keys()))
                    print("      sample:", json.dumps(v[0], ensure_ascii=False)[:400])
                else:
                    print("      sample:", str(v[0])[:300])
        elif isinstance(v, dict):
            print(f" nkeys={len(v)}")
            kk = list(v.keys())[:3]
            for k2 in kk:
                print(f"      [{k2}] -> {str(v[k2])[:250]}")
        else:
            print(f" value={str(v)[:200]}")
elif isinstance(d, list):
    print("len:", len(d))
    if d:
        print("first item type:", type(d[0]).__name__)
        if isinstance(d[0], dict):
            print("first item keys:", list(d[0].keys()))
            print("sample:", json.dumps(d[0], ensure_ascii=False)[:500])
PY
echo
echo "===== 导出的图片命名（用于确认 stem 与 metadata 的对应关系） ====="
ls "${V2}/images/train" 2>/dev/null | head -3
echo "..."
ls "${V2}/images/test" 2>/dev/null | head -3
echo
echo "===== 目录/文件数量 ====="
for d in images/train images/val images/test images_ir/train images_ir/val images_ir/test; do
    n=$(ls "${V2}/${d}" 2>/dev/null | wc -l)
    echo "  ${d}: ${n}"
done
