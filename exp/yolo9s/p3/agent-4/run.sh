set -e
D=exp/yolo9s/p3/agent-4
f=$D/edits/$1.py
sed "1c\"\"\"Blend $2 anchor BN $3 percent toward pooled calibration moments for drift correction.\"\"\"" $D/template.txt | sed "s/anchor_convs.modules/anchor_convs$2.modules/;s/, .1)/, $3\/100)/" > "$f"
case "$1" in *mean) sed -i "/running_var/d" "$f";; *var) sed -i "/running_mean/d" "$f";; esac
if [[ $1 == *core* ]]; then sed -i "s/inputs\[0\].float()/inputs[0].float()[:,:,bsize:-bsize,bsize:-bsize]/; /v, u =/i\        bsize = inputs[0].shape[-1]//4" "$f"; fi
taladro eval "$f" --smoke
taladro eval "$f"
