"""Run the independent replay and event-time audit on completed studies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.collect_expiring_approvals import digest
from experiments.independent_approval_replay import verify_all


def generate(out):
    counts,measurements,inputs = verify_all(out.parent)
    result = {"analysis_sha256":digest(out/"protocol.json"),"input_results_sha256":inputs,
              "event_time_measurements":measurements,"replay_counts":counts}
    body = (json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")
    audit = {"passed":True,"results_sha256":sha256(body).hexdigest(),"replay_counts":counts,
             "event_checkpoint_agreements":sum(row["totals"].get("checkpoints_verified",0) for row in measurements)}
    return result,body,(json.dumps(audit,indent=2)+"\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--check",action="store_true",help="Regenerate and compare recorded output bytes")
    args = parser.parse_args()
    result,body,audit = generate(args.output)
    for name,data in (("results.json",body),("verification.json",audit)):
        file = args.output/name
        if args.check:
            assert file.read_bytes()==data,name
        else:
            file.write_bytes(data)
    print(audit.decode(),end="")
    for row in result["event_time_measurements"]:
        print(row["study"],row["condition"],row["totals"])


if __name__=="__main__":
    main()
