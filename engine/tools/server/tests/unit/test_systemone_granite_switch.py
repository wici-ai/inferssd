from utils import ServerProcess


def test_granite_switch_decisions_preserve_text_prompt_cache():
    server = ServerProcess()
    server.model_hf_repo = "ggml-org-dev/tiny-granite-switch-4.1-8b-for-testing-GGUF:Q4_0"
    server.model_hf_file = None
    server.n_ctx = 512
    server.n_batch = 128
    server.n_ubatch = 128
    server.n_threads = 1
    server.n_slots = 1
    server.fa = "off"
    server.jinja = True
    server.start()

    completion = {
        "prompt": "Once upon a time",
        "n_predict": 4,
        "temperature": 0,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": True,
    }
    before = server.make_request("POST", "/completion", data=completion)
    assert before.status_code == 200
    assert before.body["tokens_predicted"] == 4

    decisions = server.make_request("POST", "/v1/systemone", data={
        "state": "I was charged twice for my order last week and nobody has replied.",
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": "payments and refunds", "shipping": None, "technical": None},
            },
            "angry": {
                "type": "noul",
                "instructions": "Is the customer angry?",
            },
        },
    })
    assert decisions.status_code == 200
    assert list(decisions.body["answers"]) == ["route", "angry"]
    assert set(decisions.body["answers"]["route"]["probabilities"]) == {"billing", "shipping", "technical"}
    assert 0.0 < decisions.body["answers"]["angry"]["noul"] < 1.0

    after = server.make_request("POST", "/completion", data=completion)
    assert after.status_code == 200
    assert after.body["tokens"] == before.body["tokens"]
    assert after.body["timings"]["cache_n"] > 0
    assert after.body["timings"]["prompt_n"] < before.body["timings"]["prompt_n"]
