"""Replay reviewed local event payloads through a Fabric Eventstream custom source."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import uuid


def read_events(path):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = set()
    for event in events:
        if (event["mode"] != "historical_replay" or event["article_id"] in ids
                or "dataset_label" in event or event["prediction"] not in (0, 1)):
            raise ValueError("Expected unique historical replay events without dataset labels.")
        ids.add(event["article_id"])
    if len(events) != 100:
        raise ValueError("Expected the 100 reserved replay events.")
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("The interval must be finite and nonnegative.")
    events = read_events(args.events)
    if args.dry_run:
        print(f"Validated {len(events)} events. Flagged: {sum(e['prediction'] for e in events)}.")
        return

    connection = os.environ.get("FABRIC_EVENTSTREAM_CONNECTION_STRING")
    if not connection:
        parser.error("Set FABRIC_EVENTSTREAM_CONNECTION_STRING from the Fabric custom source.")
    from azure.eventhub import EventData, EventHubProducerClient

    run_id = uuid.uuid4().hex
    with EventHubProducerClient.from_connection_string(connection) as producer:
        for index, event in enumerate(events, start=1):
            payload = dict(event, replay_run_id=run_id,
                           arrival_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
            batch = producer.create_batch()
            batch.add(EventData(json.dumps(payload, ensure_ascii=False)))
            producer.send_batch(batch)
            print(f"{run_id} | {index}/100 | {event['article_id']}", flush=True)
            if index < len(events):
                time.sleep(args.interval)


if __name__ == "__main__":
    main()
