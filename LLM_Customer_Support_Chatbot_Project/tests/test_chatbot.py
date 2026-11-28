import pytest

from src.chatbot import SupportChatbot


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    return SupportChatbot()


def test_known_billing_query_uses_local_faq(bot):
    query = "Why was I charged twice?"
    result = bot.reply(query)
    faq, _ = bot.retrieve_faq(query, result["intent"])
    assert result["intent"] == "billing"
    assert result["source"]
    assert result["response"] == faq["answer"]
    assert result["similarity"] > 0


def test_human_request_escalates(bot):
    assert bot.reply("I want a human agent")["escalated"] is True


def test_complaint_escalates(bot):
    assert bot.reply("I want to make a complaint")["escalated"] is True


@pytest.mark.parametrize("greeting", ["hi", "hii", "hello", "hey there"])
def test_greeting_gets_direct_response(bot, greeting):
    result = bot.reply(greeting)
    assert result["intent"] == "greeting"
    assert "How can I help" in result["response"]


def test_empty_input(bot):
    assert "enter a message" in bot.reply(" ")["response"].lower()
