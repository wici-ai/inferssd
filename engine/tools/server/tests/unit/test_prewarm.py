from concurrent.futures import ThreadPoolExecutor, TimeoutError
from time import monotonic, sleep

import pytest

from utils import ServerPreset


@pytest.mark.parametrize("foreground", [False, True])
def test_prewarm_paused_job_can_resume_or_yield(foreground):
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.server_slots = True
    server.start()

    with ThreadPoolExecutor() as executor:
        warm = executor.submit(server.make_request, "POST", "/prewarm", data={
            "id": "warm-job",
            "duty": 0,
            "chat": {"messages": [{"role": "user", "content": "Hello"}]},
        }, timeout=15)

        deadline = monotonic() + 3
        while True:
            slots = server.make_request("GET", "/slots", timeout=2)
            assert slots.status_code == 200
            if slots.body[0]["is_processing"]:
                break
            assert monotonic() < deadline
            sleep(0.05)

        control = server.make_request("POST", "/prewarm/control", data={"id": "other-job", "duty": 100}, timeout=2)
        assert control.status_code == 204
        with pytest.raises(TimeoutError):
            warm.result(timeout=0.2)

        if foreground:
            completion = server.make_request("POST", "/completion", data={"prompt": "Hello", "n_predict": 1}, timeout=5)
            assert completion.status_code == 200
            assert warm.result(timeout=2).status_code == 503
        else:
            control = server.make_request("POST", "/prewarm/control", data={"id": "warm-job", "duty": 100}, timeout=2)
            assert control.status_code == 204
            result = warm.result(timeout=5)
            assert result.status_code == 200
            assert result.body["status"] == "warmed"
