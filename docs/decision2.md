# Decision 2.0 Kai

InferSSD serves both upstream `vllm-decision2` GGUF and the publisher’s earlier Kai GGUF with `qwen3.decision.type=decision2`. Both layouts use the same native scoring graph and SSD weight placement. [Upstream implementation](https://github.com/ggml-org/llama.cpp/pull/30378), [published Kai weights](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B-GGUF/tree/633669dbe862e28d6b11c24bf097ea47ac4bd841)

```sh
inferssd serve -hf vllm-sr/Decision-2.0-Kai-0.6B-GGUF:Q4_K_M --context 1024
```

Send text or JSON state to `POST /v1/systemone`. Each question uses `choice`, `score`, or `noul`. The response includes an answer for each question and the number of input tokens.

```sh
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": "The customer requests a replacement for an item damaged in transit.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should help?",
        "criteria": {"returns": "Replacements and returns", "billing": "Payments"}
      }
    }
  }'
```

When testing SSD execution on a machine where Kai fits in memory, use `--ssd-weight-budget-mib 2` to exercise the same native weight path. A decision's query and option endpoints must fit in one physical batch. The server evaluates a longer state prefix in chunks before scoring the question.
