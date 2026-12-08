"""Periodic diagnostics service; read only against the jobs database."""
import argparse
import json
import logging
import os
import time
from pathlib import Path

from .ops_diagnostics import scan_jobs

LOG = logging.getLogger("robotics_ai_ops.supervisor")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only GPU operations supervisor")
    parser.add_argument("--once", action="store_true", help="Scan and exit")
    parser.add_argument("--interval", type=float, default=15.0, help="Seconds between scans")
    parser.add_argument("--queue-seconds", type=float, default=300.0)
    args = parser.parse_args(argv)
    if args.interval < 2 or args.queue_seconds < 1:
        parser.error("Invalid interval or queue threshold")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    job_db = Path(os.environ.get("ROBOTOPS_DB", "state/jobs.sqlite3"))
    incident_db = Path(os.environ.get("ROBOTOPS_INCIDENTS_DB", str(job_db.with_name("incidents.sqlite3"))))
    while True:
        try:
            output = scan_jobs(job_db, incident_db, queue_limit_s=args.queue_seconds)
            LOG.info("diagnostics_scan %s", json.dumps(output, sort_keys=True))
        except Exception:
            LOG.exception("diagnostics scan failed")
            if args.once:
                raise
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
