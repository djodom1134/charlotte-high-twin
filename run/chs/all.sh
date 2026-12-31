cd /Users/d/Code/Charlotte; .venv/bin/python run/chs/mats.py >/dev/null; .venv/bin/python run/chs/model.py --plain 2>&1 | grep "Err\|line\|unk"; .venv/bin/python run/chs/light.py ${1:-32} | grep -v "^ *$"; LAMP=${2:-1.7} .venv/bin/python run/chs/model.py 2>&1 | grep "Err\|line\|stale\|MB"
LAMP=${2:-1.7} .venv/bin/python run/chs/life.py | grep "Err\|line\|people\|cars"
