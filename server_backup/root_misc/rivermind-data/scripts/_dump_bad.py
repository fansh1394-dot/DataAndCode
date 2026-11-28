# -*- coding: utf-8 -*-
import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
path = r'c:\Users\不如喝茶去\Desktop\双光谱毕设\build_report.py'
lines = open(path, encoding='utf-8').read().split('\n')
# 打印当前受损行的完整内容，供逐行重建对照
bad = [137,142,148,150,153,156,157,165,166,202,230,234,236,240,241,242,243,253,254,255,264,266,275,306,311,321,326,327,335,338,340,346,375,400,401]
for n in bad:
    print(f'===== {n} =====')
    print('LENS', len(lines[n-1]))
    print(lines[n-1][:400])
    print('...[tail]...', lines[n-1][-200:])