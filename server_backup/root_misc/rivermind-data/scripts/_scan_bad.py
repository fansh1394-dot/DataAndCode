# -*- coding: utf-8 -*-
import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
lines = open(r'c:\Users\不如喝茶去\Desktop\双光谱毕设\build_report.py', encoding='utf-8').read().split('\n')
ok = ('add_para', 'table(', 'bullet(', 'h(', 'doc.', 'for ', '#', 'p=', 'set_font(', 'OUT', "refs=", "cn=")
for i, l in enumerate(lines, 1):
    s = l.strip()
    if not s:
        continue
    if l.startswith(ok) or l[0] in ' \t' or l[0] == '[' or l.startswith("'["):
        continue
    # 裸文本，且不是 import 等顶格语法
    if l.startswith(('from ', 'import ')):
        continue
    print(i, '|', l[:70])