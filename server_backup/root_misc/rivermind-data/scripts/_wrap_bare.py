# -*- coding: utf-8 -*-
import io, re
p = r'c:\Users\不如喝茶去\Desktop\双光谱毕设\build_report.py'
lines = io.open(p, encoding='utf-8').read().splitlines()
cjk = re.compile(r'[\u4e00-\u9fff]')
cnt = 0
out = []
for l in lines:
    s = l.strip()
    if s and cjk.search(s[0]):
        if "'" in s:
            raise SystemExit("ASCII apostrophe would break wrap: " + s[:40])
        out.append('add_para(doc,\'' + s + '\')')
        cnt += 1
    else:
        out.append(l)
io.open(p, 'w', encoding='utf-8').write('\n'.join(out))
print('wrapped lines:', cnt)