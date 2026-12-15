set -e
D=exp/yolo9s/p3/agent-0
file=$D/edits/$1.py
taladro eval "$file" --smoke && taladro eval "$file"
tail -1 $D/results.tsv | awk -F '\t' '{print $2,$5,$6,$7,$10}' >> $D/notes.md
taladro status
