"""Publish only packet-level categories needed to refit and score the two controllers."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

from policy import field_summary, load_rows

BREAKS = (.05, .25, .50, .75, .90)


def extract(source, destination):
    rows = load_rows(source)
    homes = sorted({row['home'] for row in rows})
    recordings = sorted({row['recording'] for row in rows})
    output = []
    for row in rows:
        truth, matched30 = field_summary(row, .30)
        _, matched50 = field_summary(row, .50)
        output.append({'house': homes.index(row['home']), 'session': recordings.index(row['recording']),
                       'score_bin': [bisect_right(BREAKS, v['score']) for v in row['views']],
                       'packet_truth': truth, 'match30': matched30, 'match50': matched50})
    destination.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('local_receipts',type=Path)
    parser.add_argument('statistics',type=Path)
    args=parser.parse_args()
    extract(args.local_receipts,args.statistics)
