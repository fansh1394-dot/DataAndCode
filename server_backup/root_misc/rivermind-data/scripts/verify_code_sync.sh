#!/bin/bash
# 训练前代码同步核验：确认本地所有改动已在服务器上生效
set +e
R=/3250410011/root/rivermind-data/MutilModel_3485988898

echo "========== 1) C1 门控激活正则 L_gate =========="
echo -n "  train_full.py 含 --mm-gate-reg-weight: "
grep -c 'mm-gate-reg-weight' $R/train_full.py
echo -n "  default.yaml 含 mm_gate_reg_weight: "
grep -c 'mm_gate_reg_weight' $R/ultralytics/cfg/default.yaml
echo -n "  dual_loss.py 含 _gate_activation_reg: "
grep -c '_gate_activation_reg' $R/ultralytics/nn/mm/dual_loss.py
echo -n "  gated_fusion.py 含 _gate_raw: "
grep -c '_gate_raw' $R/ultralytics/nn/mm/gated_fusion.py
echo -n "  gated_fusion.py 门控小随机初始化: "
grep -c 'normal_(self.gate' $R/ultralytics/nn/mm/gated_fusion.py

echo
echo "========== 2) C2 复合主指标 =========="
echo -n "  dual_val.py 含 _composite_stats: "
grep -c '_composite_stats' $R/ultralytics/nn/mm/dual_val.py

echo
echo "========== 3) B4-b 伪融合根因修复（本次核心）=========="
echo -n "  train_full.py 含 --mm-fuse-ir-label-on-mask: "
grep -c 'mm-fuse-ir-label-on-mask' $R/train_full.py
echo -n "  default.yaml 含 mm_fuse_ir_label_on_mask: "
grep -c 'mm_fuse_ir_label_on_mask' $R/ultralytics/cfg/default.yaml
echo -n "  dual_loss.py 含 _resolve_fuse_label_keys: "
grep -c '_resolve_fuse_label_keys' $R/ultralytics/nn/mm/dual_loss.py
echo -n "  dual_loss.py 含 __fuse_batch_idx__: "
grep -c '__fuse_batch_idx__' $R/ultralytics/nn/mm/dual_loss.py
echo -n "  tasks.py 含 _mm_fusion_drop_per_sample: "
grep -c '_mm_fusion_drop_per_sample' $R/ultralytics/nn/tasks.py

echo
echo "========== 4) F1 原始 loss 记录 =========="
echo -n "  dual_loss.py 含 last_raw_branch_loss: "
grep -c 'last_raw_branch_loss' $R/ultralytics/nn/mm/dual_loss.py

echo
echo "========== 5) --amp CLI 支持 =========="
echo -n "  train_full.py 含 --amp 参数: "
grep -c '"--amp"' $R/train_full.py
echo -n "  train_full.py 含 cfg\[\"amp\"\] 覆盖: "
grep -c 'cfg\["amp"\] = ' $R/train_full.py

echo
echo "========== 6) 语法自检 =========="
cd $R
/opt/conda/envs/rivermind/bin/python -c "import ast; [ast.parse(open(p,encoding='utf-8').read(),p) for p in ['train_full.py','ultralytics/nn/mm/dual_loss.py','ultralytics/nn/tasks.py']]; print('  AST OK')"
/opt/conda/envs/rivermind/bin/python -c "import yaml; d=yaml.safe_load(open('ultralytics/cfg/default.yaml',encoding='utf-8')); print('  YAML OK: gate_reg_weight=',d.get('mm_gate_reg_weight'),' fuse_ir_label_on_mask=',d.get('mm_fuse_ir_label_on_mask'))"

echo
echo "========== 7) 各文件最后修改时间 =========="
stat -c '  %y  %n' $R/train_full.py $R/ultralytics/nn/mm/dual_loss.py $R/ultralytics/nn/mm/dual_val.py $R/ultralytics/nn/mm/gated_fusion.py $R/ultralytics/nn/tasks.py $R/ultralytics/cfg/default.yaml
