#!/bin/bash
# S8a 根因定位：数据层 + 训练结果横向对比
set +e
RT=/root/rivermind-data/MutilModel_3485988898/ResTest
DATA=/root/rivermind-data/uav_data_v2

echo "########## 1) S8a vs S6a vs S5 vs S3 vs N0 关键指标终值对比 ##########"
printf "%-14s %-10s %-10s %-10s %-10s %-10s %-10s\n" run ep fuse_map rgb_map ir_map fuse_ir_map cls_loss_fuse
for d in v2_N0_s0 v2_S3_s0 v2_S5_s0 v2_S6a_s0 v2_S8a_s0; do
  f="$RT/$d/results.csv"
  [ -f "$f" ] || continue
  # 列索引：cls_loss_fuse 在第 8 列(train/box_fuse 7, cls_fuse 8)；fuse map50-95 在第 30 列
  awk -F, -v run="$d" 'NR>1{ep=$1; clsf=$8; fm=$30; rm=$20; im=$25; fim=$35} END{printf "%-14s %-10s %-10.5f %-10.5f %-10.5f %-10.5f %-10.4f\n", run, ep, fm, rm, im, fim, clsf}' "$f"
done

echo
echo "########## 2) S8a 各分支 loss 轨迹（每 5 轮）##########"
awk -F, 'NR==1{next} NR%5==0 || NR==2 {printf "ep=%-4s box_rgb=%-8s cls_rgb=%-8s box_ir=%-8s cls_ir=%-8s box_fuse=%-8s cls_fuse=%-8s box_fir=%-8s cls_fir=%s\n",$1,$3,$4,$5,$6,$7,$8,$11,$12}' "$RT/v2_S8a_s0/results.csv"

echo
echo "########## 3) S6a 各分支 loss 轨迹（对照，每 5 轮）##########"
awk -F, 'NR==1{next} NR%10==0 || NR==2 {printf "ep=%-4s box_rgb=%-8s cls_rgb=%-8s box_ir=%-8s cls_ir=%-8s box_fuse=%-8s cls_fuse=%-8s\n",$1,$3,$4,$5,$6,$7,$8}' "$RT/v2_S6a_s0/results.csv"

echo
echo "########## 4) 数据集标签统计（train/val/test）##########"
for s in train val test; do
  echo "--- $s ---"
  echo -n "  labels/ 非空文件数: "; find $DATA/labels/$s -name '*.txt' -size +0c 2>/dev/null | wc -l
  echo -n "  labels/ 总文件数:   "; ls $DATA/labels/$s 2>/dev/null | wc -l
  echo -n "  labels_ir/ 非空:    "; find $DATA/labels_ir/$s -name '*.txt' -size +0c 2>/dev/null | wc -l
  echo -n "  labels_ir/ 总:      "; ls $DATA/labels_ir/$s 2>/dev/null | wc -l
  echo -n "  总框数(labels):     "; cat $DATA/labels/$s/*.txt 2>/dev/null | grep -c . 
  echo -n "  总框数(labels_ir):  "; cat $DATA/labels_ir/$s/*.txt 2>/dev/null | grep -c .
done

echo
echo "########## 5) 抽样标签内容（前 5 个 train 标签）##########"
for f in $(ls $DATA/labels/train/*.txt 2>/dev/null | head -5); do
  echo "  $f:"; sed 's/^/    /' "$f"
done
echo "  --- IR 标签前 5 ---"
for f in $(ls $DATA/labels_ir/train/*.txt 2>/dev/null | head -5); do
  echo "  $f:"; sed 's/^/    /' "$f"
done

echo
echo "########## 6) 标注越界/异常检查（框坐标应在 [0,1]）##########"
bad=0
for s in train; do
  awk '{
    for(i=2;i<=NF;i++){v=$i+0; if(v<0 || v>1.0001){print "OUT_OF_RANGE: " FILENAME " line=" NR " val=" v; bad++}}
  }' $DATA/labels/$s/*.txt 2>/dev/null | head -10
done
echo "  (若上面无输出，说明坐标均在 [0,1])"
