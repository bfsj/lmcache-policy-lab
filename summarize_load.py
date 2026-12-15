"""Read-only check and summary; --rounds emits paired deltas as CSV on stdout."""
import argparse
import csv
import json
from pathlib import Path
import sys
from statistics import median

from audit_load import analyze, check

KEYS = ("ttft_ms", "tpot_ms", "last_ms", "scheduled_ttft_ms")


def verified(path):
    stored = json.loads(path.with_name(path.name + "-report.json").read_bytes())
    result = analyze(path)
    check(stored==json.loads(json.dumps(result)), f"Report mismatch: {path}")
    return result


def table(data):
    print(f"\n{data['study']}: {data['requests']} requests")
    print("tokens/width  contrast  equal  TTFT  TPOT  last (paired median [min,max] / wins)")
    for cell,items in data["cells"].items():
        for contrast,row in items.items():
            print(cell,contrast,f"{row['same_ids']}/{row['pairs']}",end="")
            for key in KEYS[:3]:
                metric=row[key]
                vals=metric["round_median_deltas"]
                print(f"  {median(vals):+.2f} [{min(vals):+.2f},{max(vals):+.2f}] / {metric['wins']}",end="")
            print()
    if data["mixed_requests"]:
        print("threshold vs read, same prompt, median delta (faster/total):")
        for size,metrics in data["mixed_requests"]["threshold_minus_read"].items():
            print(size,*(f"{k}: {v['median']:+.2f} ({v['wins']}/{v['pairs']})" for k,v in metrics.items()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--rounds",action="store_true")
    args=p.parse_args()
    studies=[verified(args.directory/name) for name in ("branch-01","hit-01","mixed-01")]
    if not args.rounds:
        for data in studies:
            table(data)
        return
    out=csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["study","tokens","width","contrast","round_1based",*KEYS])
    for data in studies:
        for cell,items in data["cells"].items():
            for contrast,row in items.items():
                for index,vals in enumerate(zip(*(row[k]["round_median_deltas"] for k in KEYS)),1):
                    out.writerow([data["study"],*cell.split("/"),contrast,index,*vals])


if __name__=="__main__":
    main()
