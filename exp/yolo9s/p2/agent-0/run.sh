set -e
f=exp/yolo9s/p2/agent-0/edits/$1.py
cd /work/repo
taladro eval "$f" --smoke
taladro eval "$f"
taladro status
