
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
FAQ_PATH = ROOT / "data" / "faq_knowledge_base.csv"

load_dotenv(ROOT / ".env")


class SupportChatbot:
    """Customer support chatbot using Groq, FAQ retrieval, and memory."""

    INTENT_KEYWORDS = {
        "billing": [
            "bill", "billing", "payment", "charged", "charge",
            "invoice", "subscription", "price", "refund payment",
        ],
        "returns": [
            "return", "exchange", "replace", "replacement",
            "refund", "send back", "return policy",
        ],
        "shipping": [
            "shipping", "delivery", "deliver", "shipment",
            "tracking", "track order", "where is my order",
            "order status", "dispatch",
        ],
        "account": [
            "account", "login", "log in", "password",
            "reset password", "sign in", "email address",
        ],
        "technical": [
            "error", "bug", "not working", "broken",
            "technical", "crash", "issue", "problem",
        ],
        "product_info": [
            "product", "specification", "specifications",
            "features", "available", "in stock", "size",
            "colour", "color", "compatibility",
        ],
        "complaint": [
            "complaint", "complain", "unhappy", "dissatisfied",
            "poor service", "bad service",
        ],
    }

    HUMAN_KEYWORDS = [
        "human agent",
        "real person",
        "speak to a person",
        "talk to a person",
        "customer service representative",
        "speak to an agent",
        "talk to an agent",
        "representative",
        "live agent",
    ]

    SENSITIVE_PATTERNS = [
        r"\b\d{13,19}\b",
        r"\b(?:password|passcode)\s*[:=]\s*\S+",
        r"\b(?:otp|one[- ]time code)\s*[:=]?\s*\d{4,8}\b",
    ]

    def __init__(self, similarity_threshold=0.10):
        self.similarity_threshold = similarity_threshold

        api_key = os.getenv("GROQ_API_KEY")
        self.model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        )
        self.client = Groq(api_key=api_key) if api_key else None

        if not FAQ_PATH.exists():
            raise FileNotFoundError(
                f"FAQ dataset not found: {FAQ_PATH}. "
                "Check that data/faq_knowledge_base.csv exists."
            )

        self.faq_df = pd.read_csv(FAQ_PATH).fillna("")

        self.faq_df.columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in self.faq_df.columns
        ]

        if "answer" not in self.faq_df.columns:
            raise ValueError(
                "FAQ CSV must contain an 'answer' column. "
                f"Found columns: {list(self.faq_df.columns)}"
            )

        self.question_column = next(
            (
                column
                for column in ("question", "faq", "query", "title")
                if column in self.faq_df.columns
            ),
            None,
        )

        if self.question_column is None:
            raise ValueError(
                "FAQ CSV needs a question, faq, query, or title column."
            )

        self.intent_column = next(
            (
                column
                for column in ("intent", "category", "topic")
                if column in self.faq_df.columns
            ),
            None,
        )

        self.faq_df["answer"] = self.faq_df["answer"].astype(str)
        self.faq_df[self.question_column] = (
            self.faq_df[self.question_column].astype(str)
        )

        # Include available metadata to improve FAQ search.
        self.faq_df["_search_text"] = (
            self.faq_df[self.question_column].astype(str)
        )

        for column in ("intent", "category", "topic", "keywords"):
            if (
                column in self.faq_df.columns
                and column != self.question_column
            ):
                self.faq_df["_search_text"] += (
                    " " + self.faq_df[column].astype(str)
                )

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )

        self.faq_matrix = self.vectorizer.fit_transform(
            self.faq_df["_search_text"].tolist()
        )

    @staticmethod
    def _normalise(text):
        return re.sub(r"\s+", " ", str(text).lower()).strip()

    def detect_intent(self, query):
        text = self._normalise(query)

        scores = {
            intent: sum(
                1 for keyword in keywords if keyword in text
            )
            for intent, keywords in self.INTENT_KEYWORDS.items()
        }

        best_intent = max(scores, key=scores.get)

        return (
            best_intent
            if scores[best_intent] > 0
            else "general"
        )

    def _contains_sensitive_data(self, query):
        return any(
            re.search(pattern, query, flags=re.IGNORECASE)
            for pattern in self.SENSITIVE_PATTERNS
        )

    @staticmethod
    def _user_history(history):
        return [
            str(message.get("content", ""))
            for message in (history or [])
            if isinstance(message, dict)
            and message.get("role", "user") == "user"
        ]

    def recall_order_id(self, query, history):
        text = self._normalise(query)

        asks_about_order = any(
            phrase in text
            for phrase in (
                "my order id",
                "my order number",
                "which order",
                "what is my order",
                "what's my order",
                "remember my order",
                "order id",
                "order number",
            )
        )

        if not asks_about_order:
            return None

        messages = [query] + list(
            reversed(self._user_history(history))
        )

        for message in messages:
            match = re.search(
                r"\bORD-\d+\b",
                message,
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(0).upper()

        return None

    def recall_name(self, query, history):
        text = self._normalise(query)

        name_questions = (
            "what is my name",
            "what's my name",
            "what was my name",
            "tell me my name",
            "remember my name",
            "do you remember my name",
        )

        if not any(phrase in text for phrase in name_questions):
            return None

        for message in reversed(self._user_history(history)):
            match = re.search(
                r"\bmy name is\s+([A-Za-z][A-Za-z '\-]{0,49})",
                message,
                flags=re.IGNORECASE,
            )
            if match:
                return match.group(1).strip(" .,!?:;")

        return None

    def retrieve_faq(self, query, intent=None):
        expansions = {
            "returns": "return exchange refund product send back",
            "billing": "billing payment invoice charge refund",
            "shipping": "shipping delivery tracking order status",
            "account": "account login password reset sign in",
            "technical": "technical error issue troubleshooting",
            "product_info": "product details specifications features",
        }

        search_query = query

        if intent in expansions:
            search_query += " " + expansions[intent]

        query_vector = self.vectorizer.transform([search_query])

        similarities = cosine_similarity(
            query_vector,
            self.faq_matrix,
        ).flatten()

        # Boost FAQ rows matching the detected category, if available.
        if self.intent_column and intent and intent != "general":
            categories = (
                self.faq_df[self.intent_column]
                .astype(str)
                .str.lower()
            )

            matching = categories.str.contains(
                re.escape(intent),
                na=False,
            ).to_numpy()

            if matching.any():
                similarities = similarities.copy()
                similarities[matching] += 0.15

        best_index = int(similarities.argmax())
        best_score = float(similarities[best_index])

        if best_score < self.similarity_threshold:
            return None, best_score

        return self.faq_df.iloc[best_index], best_score

    def _generate_with_groq(self, query, faq, history):
        if self.client is None:
            return str(faq["answer"])

        faq_question = str(faq[self.question_column])
        faq_answer = str(faq["answer"])

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a polite customer support assistant. "
                    "Answer clearly and concisely. Treat the supplied "
                    "FAQ as the source of truth for company policies "
                    "and product facts. Never invent refund eligibility, "
                    "timelines, prices, delivery dates, or live order "
                    "status. If the FAQ lacks the answer, say so and "
                    "recommend official support. Never ask for passwords, "
                    "one-time codes, or full payment-card numbers. Do not "
                    "claim you have issued a refund or tracked an order. "
                    "Use conversation history to remember details the "
                    "user explicitly shared, including their name and "
                    "order ID. Do not contradict those details. "
                    "Remembering an order ID does not give access to "
                    "live tracking."
                ),
            },
            {
                "role": "system",
                "content": (
                    f"Relevant FAQ question: {faq_question}\n"
                    f"Relevant FAQ answer: {faq_answer}"
                ),
            },
        ]

        # app.py currently sends previous user messages in history.
        for message in (history or [])[-6:]:
            if not isinstance(message, dict):
                continue

            if message.get("role", "user") != "user":
                continue

            content = str(message.get("content", "")).strip()

            if content:
                messages.append({
                    "role": "user",
                    "content": content[:1000],
                })

        messages.append({
            "role": "user",
            "content": query,
        })

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=500,
        )

        answer = completion.choices[0].message.content

        return (
            answer.strip()
            if answer
            else "Sorry, I couldn't generate a response. Please try again."
        )

    def reply(self, query, history=None):
        history = history or []
        query = str(query).strip()

        if not query:
            return {
                "response": "Please enter a message so I can help.",
                "intent": "general",
                "escalated": False,
            }

        text = self._normalise(query)

        if re.fullmatch(
            r"(?:h+i+|hello|hey)(?:\s+there)?[.!]*",
            text,
        ):
            return {
                "response": (
                    "Hi! How can I help you today? "
                    "You can ask about billing, returns, shipping, "
                    "account access, or technical issues."
                ),
                "intent": "greeting",
                "escalated": False,
            }

        if self._contains_sensitive_data(query):
            return {
                "response": (
                    "For your security, please don't share full card "
                    "numbers, passwords, or one-time codes here. Remove "
                    "that information and tell me how I can help without it."
                ),
                "intent": "security",
                "escalated": False,
            }

        if any(phrase in text for phrase in self.HUMAN_KEYWORDS):
            return {
                "response": (
                    "I understand you'd like to speak with a human "
                    "support agent. Please use the company's official "
                    "support channel. I can't transfer you directly "
                    "from this demo."
                ),
                "intent": "human_escalation",
                "escalated": True,
            }

        # Acknowledge a name introduction directly.
        name_match = re.search(
            r"\bmy name is\s+([A-Za-z][A-Za-z '\-]{0,49})",
            query,
            flags=re.IGNORECASE,
        )

        if name_match:
            name = name_match.group(1).strip(" .,!?:;")
            return {
                "response": (
                    f"Nice to meet you, {name}! "
                    "How can I help you today?"
                ),
                "intent": "memory",
                "escalated": False,
            }

        name = self.recall_name(query, history)

        if name:
            return {
                "response": f"You previously told me your name is {name}.",
                "intent": "memory",
                "escalated": False,
            }

        order_id = self.recall_order_id(query, history)

        if order_id:
            return {
                "response": (
                    f"The order ID you mentioned earlier is {order_id}. "
                    "I can recall the ID, but I can't access live order "
                    "tracking in this demo."
                ),
                "intent": "memory",
                "escalated": False,
            }

        intent = self.detect_intent(query)

        if intent == "complaint":
            return {
                "response": (
                    "I'm sorry you're having this experience. Your "
                    "concern may need personal attention from our support "
                    "team. Please contact the company's official support "
                    "channel so an agent can review it."
                ),
                "intent": intent,
                "escalated": True,
            }

        faq, score = self.retrieve_faq(query, intent)

        if faq is None:
            return {
                "response": (
                    "I couldn't find a sufficiently relevant answer in "
                    "the available FAQs. Please rephrase your question "
                    "or contact a human support agent for help."
                ),
                "intent": intent,
                "escalated": False,
                "similarity": round(score, 3),
            }

        try:
            response = self._generate_with_groq(
                query,
                faq,
                history,
            )
        except Exception:
            response = (
                "I'm having trouble connecting to the AI service right "
                "now. Please try again shortly. You can also review the "
                f"relevant FAQ answer: {faq['answer']}"
            )

        return {
            "response": response,
            "intent": intent,
            "escalated": False,
            "source": str(faq[self.question_column]),
            "similarity": round(score, 3),
        }
