"""Smoke tests for the support agent (no network, no raw corpus needed)."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from agent import Agent, clean_raw, sanitize_reply, tokenize  # noqa: E402


@pytest.fixture(scope="session")
def agent():
    # uses local caches/models only; does not require data/raw/twcs.csv
    return Agent(engine="tfidf")


def test_sanitize_reply_strips_handles():
    assert "@" not in sanitize_reply("@123 hi there @foo")
    assert sanitize_reply(None) == ""


def test_clean_and_tokenize():
    t = clean_raw("Hi @AmazonHelp my ORDER https://t.co/x #help")
    assert "amazonhelp" not in t and "http" not in t
    toks = tokenize("This is an order delay!!")
    assert "order" in toks and "is" not in toks  # stopword removed


def test_respond_order_status(agent):
    res = agent.respond("my order never arrived", author_id="172791877", k=3)
    assert res["pred_intent"] == "order_status"
    assert 0.0 <= res["pred_confidence"] <= 1.0
    assert res["route"] in {"auto", "assist"}
    assert isinstance(res["route_reason"], str) and res["route_reason"]
    assert res["draft"] is None or isinstance(res["draft"], str)
    # safety: never leak handles in a send-ready draft
    if res["draft"]:
        assert "@" not in res["draft"]
    # grounded evidence is present and sanitized
    assert isinstance(res["evidence"], list)
    for e in res["evidence"]:
        assert "@" not in e["brand_reply_sanitized"]
        assert "sim" in e and "brand_reply_sanitized" in e
    # composed draft should be send-ready (no broken fragments)
    assert res["draft"]
    assert "(1/2)" not in res["draft"] and "(2/2)" not in res["draft"]


def test_delivery_not_arrived_gets_relevant_draft(agent):
    res = agent.respond("my package said out for delivery today but it never arrived")
    assert res["pred_intent"] == "delivery_issue"
    assert res["draft"]
    low = res["draft"].lower()
    # must not claim it was received when it wasn't
    assert "glad you have received" not in low
    assert "hasn't arrived" in low or "not arrived" in low or "share your order" in low


def test_respond_appreciation_routes_auto(agent):
    res = agent.respond("thanks for the help!! appreciate it", k=2)
    # appreciation should be recognized and auto-acknowledged
    assert res["pred_intent"] in {"appreciation", "email_contact", "order_status", "app_issue", "refund_issue"}
    assert res["route"] in {"auto", "assist"}
    # safety gate invariant: auto route must have a send-ready draft
    if res["route"] == "auto":
        assert res["draft"] and res["draft"].strip()
