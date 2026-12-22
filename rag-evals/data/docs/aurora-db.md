# AuroraDB Guide

AuroraDB is a fictional distributed database used in these examples.

AuroraDB uses the PebbleTree storage engine by default.

AuroraDB keeps three replicas for each shard.

The default AuroraDB compaction window is 02:00 to 04:00 UTC.

The AuroraDB coordinator listens on port 7411.

AuroraDB snapshots are retained for fourteen days.
