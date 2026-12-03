# InferSSD contributor guidance

- Use the bundled InferSSD engine for inference. Port support for upstream models
  such as Amazon Ergo into the native architecture, loader, graph and GGUF converter
  under `engine/`. Record the exact upstream revision when porting code.
- Use `inferssd-server --ssd-model-facts` as the source of architecture, shard
  and tensor facts. Use the shared launch strategy to select and budget SSD offload
  for any supported GGUF whose resident weights exceed available memory.
- Extend the existing GGUF source index, SSD readers, placement policy, host and
  GPU budgets, and backend transport where applicable. Preserve resident inference,
  tuned expert placement and normal CLI and server behavior.
- Validate changes through the packaged native entry points on Windows and macOS.
  Use a real checkpoint larger than RAM to verify automatic offload and record
  SSD reads, peak process memory, prefill and decode throughput. State which
  checkpoints, backends and devices were tested.
