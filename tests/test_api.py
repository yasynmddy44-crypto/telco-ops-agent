import pytest
from fastapi.testclient import TestClient

from telco_ops.api import API_VERSION, create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "indexed_policies": 16,
        "version": API_VERSION,
    }


def test_query_auto_executes_refund_under_threshold(client: TestClient) -> None:
    response = client.post(
        "/agent/query",
        json={"query": "I was billed twice, please refund CUST-101"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is False
    assert data["citations"][0] == "POL-BILL-01"
    assert data["action"]["status"] == "EXECUTED"

    customer_res = client.get("/customers/CUST-101")
    assert customer_res.status_code == 200
    assert customer_res.json()["credit_balance"] == 35.0


def test_hitl_pending_list_and_approval_flow(client: TestClient) -> None:
    query_res = client.post(
        "/agent/query",
        json={"query": "I was billed twice, please refund CUST-102"},
    )
    assert query_res.status_code == 200
    action = query_res.json()["action"]
    assert action["status"] == "PENDING_APPROVAL"
    action_id = action["action_id"]

    pending_res = client.get("/actions/pending")
    assert pending_res.status_code == 200
    assert len(pending_res.json()) == 1
    assert pending_res.json()[0]["action_id"] == action_id

    review_res = client.post(
        f"/actions/{action_id}/review",
        json={"approve": True, "reviewer_note": "Approved in API test"},
    )
    assert review_res.status_code == 200
    assert review_res.json()["status"] == "APPROVED"

    assert client.get("/actions/pending").json() == []
    assert client.get("/customers/CUST-102").json()["credit_balance"] == 85.0


def test_out_of_domain_query_refused_via_api(client: TestClient) -> None:
    response = client.post(
        "/agent/query",
        json={"query": "How do I bake chocolate cake?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["refused"] is True
    assert data["citations"] == []
    assert data["action"] is None


def test_api_error_handling_for_missing_and_already_reviewed(client: TestClient) -> None:
    assert client.get("/customers/CUST-999").status_code == 404
    assert client.post("/actions/ACT-9999/review", json={"approve": True}).status_code == 404

    query_res = client.post(
        "/agent/query",
        json={"query": "I was billed twice, please refund CUST-102"},
    )
    action_id = query_res.json()["action"]["action_id"]

    first_review = client.post(f"/actions/{action_id}/review", json={"approve": False})
    assert first_review.status_code == 200

    second_review = client.post(f"/actions/{action_id}/review", json={"approve": True})
    assert second_review.status_code == 400
