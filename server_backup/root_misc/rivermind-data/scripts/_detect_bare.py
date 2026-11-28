# -*- coding: utf-8 -*-
import io, re
p = r'c:\Users\不如喝茶去\Desktop\双光谱毕设\build_report.py'
lines = io.open(p, encoding='utf-8').read().splitlines()
cjk = re.compile(r'[\u4e00-\u9fff]')
ok_starts = re.compile(
    r'^(add_para\(|h\(|table\(|bullet\(|\[|\]|\'|refs|cn|for |import |from |def |'
    r'if |else|elif|while |return |\S+\s*=|doc\.|t\.|#|\\\\ufeff|t\.|A3[a-zA-Z]|'
    r'a3|IMG|RET|hold|front_matter|doc\s*=)|^\s*$'
)
suspects = []
for i, l in enumerate(lines):
    s = l.strip()
    if not s or not cjk.search(s):
        continue
    if ok_starts.match(l):
        continue
    # skip lines that are obviously inside quotes (have trailing '])
    suspects.append(i + 1)
print("suspect count:", len(suspects))
for n in suspects:
    print(n, '|', lines[n-1][:90])