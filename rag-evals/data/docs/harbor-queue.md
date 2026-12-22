# Harbor Queue Manual

Harbor Queue is a fictional message queue for background jobs.

The Harbor Queue maximum message size is 512 kilobytes.

The Harbor Queue visibility timeout is ninety seconds.

Harbor Queue guarantees first-in first-out ordering within a partition.

Harbor Queue attempts five retries before dead-lettering a job.

Harbor Queue uses gRPC streaming for streaming consumers.
