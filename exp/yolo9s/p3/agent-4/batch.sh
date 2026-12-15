D=exp/yolo9s/p3/agent-4
while [ $# -ge 3 ]; do
taladro status | python -c 'import sys,json;sys.exit(json.load(sys.stdin)["minutes_left"]<3)' || break
bash $D/run.sh "$1" "$2" "$3" || exit 1
tail -1 $D/results.tsv | awk -F '\t' '{print $2,$5,$7,$10}' >> $D/notes.md
shift 3
done
taladro status
