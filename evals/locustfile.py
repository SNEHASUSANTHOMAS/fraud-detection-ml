"""Locust load test for the FastAPI /score endpoint."""

import random
from locust import HttpUser, between, task


class FraudScoringUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def score_transaction(self):
        payload = {
            "Time": round(random.uniform(0, 172800), 1),
            **{f"V{i}": round(random.gauss(0, 1), 4) for i in range(1, 29)},
            "Amount": round(random.uniform(1.0, 500.0), 2),
        }
        self.client.post("/score", json=payload)

