set -e
D=exp/yolo9s/p3/agent-4
f=$D/edits/$1.py
sed "1c\"\"\"Blend $2 anchor BN $3 percent toward pooled calibration moments for drift correction.\"\"\"" $D/template.txt | sed "s/anchor_convs.modules/anchor_convs$2.modules/;s/, .1)/, $3\/100)/" > "$f"
case "$1" in *mean) sed -i "/running_var/d" "$f";; *var) sed -i "/running_mean/d" "$f";; esac
taladro eval "$f" --smoke
taladro eval "$f"
