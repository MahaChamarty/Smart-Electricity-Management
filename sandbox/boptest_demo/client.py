"""Read-only BOPTEST REST API v0.9.0 client bound strictly to 127.0.0.1:8000."""

from __future__ import annotations

import time
from typing import Any

import requests

DEFAULT_BOPTEST_URL = "http://127.0.0.1:8000"


class BoptestClient:
    """Thin HTTP client for local IBPSA BOPTEST-Service (127.0.0.1:8000)."""

    def __init__(self, base_url: str = DEFAULT_BOPTEST_URL, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.session = requests.Session()

    def _unwrap(self, resp: requests.Response) -> Any:
        if resp.status_code != 200:
            raise RuntimeError(f"BOPTEST HTTP {resp.status_code} on {resp.url}: {resp.text}")
        data = resp.json()
        if isinstance(data, dict) and "payload" in data:
            status = data.get("status", 200)
            if status != 200:
                raise RuntimeError(
                    f"BOPTEST payload error {status} on {resp.url}: {data.get('message')}"
                )
            return data["payload"]
        return data

    def list_testcases(self) -> list[dict[str, Any]]:
        r = self.session.get(f"{self.base_url}/testcases", timeout=self.timeout)
        r.raise_for_status()
        return list(r.json())

    def get_status(self, testid: str) -> str:
        r = self.session.get(f"{self.base_url}/status/{testid}", timeout=self.timeout)
        r.raise_for_status()
        body = r.json()
        if isinstance(body, str):
            return body
        if isinstance(body, dict):
            return str(body.get("payload", body))
        return str(body)

    def select_testcase(self, testcase_name: str, wait_timeout: float = 120.0) -> str:
        r = self.session.post(
            f"{self.base_url}/testcases/{testcase_name}/select", timeout=self.timeout
        )
        r.raise_for_status()
        body = r.json()
        testid = str(body["testid"])
        dl = time.monotonic() + wait_timeout
        while time.monotonic() < dl:
            st = self.get_status(testid)
            if st == "Running":
                return testid
            time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for testid={testid} to enter Running state")

    def get_name(self, testid: str) -> dict[str, Any]:
        return self._unwrap(self.session.get(f"{self.base_url}/name/{testid}", timeout=self.timeout))

    def get_measurements(self, testid: str) -> dict[str, Any]:
        return self._unwrap(
            self.session.get(f"{self.base_url}/measurements/{testid}", timeout=self.timeout)
        )

    def get_inputs(self, testid: str) -> dict[str, Any]:
        return self._unwrap(
            self.session.get(f"{self.base_url}/inputs/{testid}", timeout=self.timeout)
        )

    def get_forecast_points(self, testid: str) -> dict[str, Any]:
        return self._unwrap(
            self.session.get(f"{self.base_url}/forecast_points/{testid}", timeout=self.timeout)
        )

    def get_forecast(
        self, testid: str, point_names: list[str], horizon: int, interval: int
    ) -> dict[str, Any]:
        return self._unwrap(
            self.session.put(
                f"{self.base_url}/forecast/{testid}",
                json={"point_names": point_names, "horizon": int(horizon), "interval": int(interval)},
                timeout=self.timeout,
            )
        )

    def set_scenario(self, testid: str, scenario: dict[str, Any]) -> dict[str, Any]:
        return self._unwrap(
            self.session.put(
                f"{self.base_url}/scenario/{testid}", json=scenario, timeout=self.timeout
            )
        )

    def initialize(self, testid: str, start_time: int, warmup_period: int) -> dict[str, Any]:
        return self._unwrap(
            self.session.put(
                f"{self.base_url}/initialize/{testid}",
                json={"start_time": int(start_time), "warmup_period": int(warmup_period)},
                timeout=max(self.timeout, 120.0),
            )
        )

    def set_step(self, testid: str, step_sec: int = 900) -> dict[str, Any]:
        return self._unwrap(
            self.session.put(
                f"{self.base_url}/step/{testid}",
                json={"step": int(step_sec)},
                timeout=self.timeout,
            )
        )

    def advance(self, testid: str, u: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._unwrap(
            self.session.post(
                f"{self.base_url}/advance/{testid}", json=u or {}, timeout=self.timeout
            )
        )

    def get_results(
        self, testid: str, point_names: list[str], start_time: int, final_time: int
    ) -> dict[str, Any]:
        return self._unwrap(
            self.session.put(
                f"{self.base_url}/results/{testid}",
                json={
                    "point_names": point_names,
                    "start_time": int(start_time),
                    "final_time": int(final_time),
                },
                timeout=self.timeout,
            )
        )

    def get_kpi(self, testid: str) -> dict[str, Any]:
        return self._unwrap(self.session.get(f"{self.base_url}/kpi/{testid}", timeout=self.timeout))

    def stop(self, testid: str) -> None:
        r = self.session.put(f"{self.base_url}/stop/{testid}", timeout=self.timeout)
        r.raise_for_status()
