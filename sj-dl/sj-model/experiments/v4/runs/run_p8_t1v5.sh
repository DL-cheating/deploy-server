source "$(dirname "$0")/_common.sh"
R="--img 384 --bs 16 --accum 2 --workers 3"
T="--t1-index t1v5 --t1-train r0b,r1,r2,r6 --t1-val r3 --drop-train-labels note"
runc E12_c_384_t1v5 $R $T
runv E12_v_384_t1v5 $R $T
