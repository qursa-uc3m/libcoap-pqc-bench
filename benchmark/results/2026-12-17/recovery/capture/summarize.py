"""Summarize every scheduled client. No filtering by successful batch."""
from pathlib import Path
import csv
import json
from collections import Counter

import argparse

root = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input', type=Path, default=root / 'verified.jsonl',
                    help='Archived JSONL file or raw/ directory from a fresh sweep')
parser.add_argument('--output', type=Path, required=True, help='Destination for the CSVs')
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
if args.input.is_dir():
    batches = [dict(json.loads(path.read_text()), batch=int(path.parent.name))
               for path in sorted(args.input.glob('lane*/public-transport/*/outcome.json'))]
else:
    batches = [json.loads(line) for line in args.input.read_text().splitlines()]
assert len(batches) == 192
rows = []
counts = Counter()
for info in batches:
    assert len(info['clients']) == 2, info['batch']
    for client in info['clients']:
        entry = {field: info[field] for field in ('stack','retry_ms','scenario','group','cert')}
        entry.update(batch=info['batch'])
        for field in ('client','handshake_ok','success','operations','mqttsn_retries','exit_status'):
            entry[field] = client[field]
        rows.append(entry)
        key = (info['stack'],info['retry_ms'])
        counts[key,'n'] += 1
        counts[key,'handshakes'] += client['handshake_ok']
        counts[key,'completed'] += client['success']
        counts[key,'retried_clients'] += bool(client['mqttsn_retries'])
        counts[key,'resends'] += client['mqttsn_retries']
with (args.output/'exchanges.csv').open('w') as f:
    out = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
fields = ['n','handshakes','completed','retried_clients','resends']
with (args.output/'summary.csv').open('w') as f:
    out = csv.writer(f, lineterminator='\n')
    out.writerow(['stack','retry_ms',*fields])
    for key in sorted({k for k,_ in counts}):
        out.writerow([*key,*(counts[key,x] for x in fields)])
