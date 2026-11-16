# Customer Support Chatbot

A Python customer-support chatbot prototype with intent routing, TF-IDF FAQ retrieval, optional Groq-powered response generation, session-only conversation memory, and escalation guidance. It includes a Streamlit interface, an optional HTTP API, example data, and exploratory data analysis.

> **Prototype only:** FAQ content is illustrative and must be verified before use. Do not use this project with real customer data or as a substitute for human support.

## Features

- Routes common questions to support intents using transparent keyword rules.
- Retrieves relevant entries from a local FAQ CSV and returns the FAQ answer when no Groq API key is configured.
- Optionally uses the Groq API to generate a response grounded in the retrieved FAQ.
- Keeps conversation memory in the current Streamlit session; it is not stored in a database.
- Escalates human requests and complaints, and warns about sensitive information.
- Provides a Streamlit app, optional FastAPI endpoint, automated tests, and dataset EDA scripts.

## Requirements

- Python 3.10 or newer
- pip
- A Groq API key only if you want LLM-generated responses (the local FAQ fallback does not require one)

## Getting started

From the project directory:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

To enable Groq, add your key to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Keep `.env` private; it is excluded from Git. Without a key, matched FAQs are answered using their stored answer text.

Run the app:

```powershell
streamlit run app.py
```

Run the tests and evaluation:

```powershell
python -m pytest -q
python scripts/evaluate.py
```

Generate the EDA charts and summary:

```powershell
python -m src.eda --data data/dataset_cleaned.csv --out reports/eda
```

The optional API is included in `requirements.txt` and can be started with:

```powershell
uvicorn src.api:app --reload
```

Its health check is at `http://127.0.0.1:8000/health`; interactive API documentation is at `http://127.0.0.1:8000/docs`.

## Project structure

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml           # GitHub Actions test and evaluation checks
├── app.py                    # Streamlit interface
├── CONTRIBUTING.md
├── data/                     # Example datasets and FAQ knowledge base
├── docs/                     # Project notes, architecture, and demo guide
├── reports/                  # Example report documents and EDA outputs
├── scripts/
│   └── evaluate.py            # Routing and FAQ retrieval checks
├── src/
│   ├── api.py                 # Optional FastAPI application
│   ├── chatbot.py             # Routing, retrieval, generation, and memory
│   └── eda.py                 # Dataset summary and chart generation
├── tests/
│   └── test_chatbot.py
├── .env.example               # Environment variable template
├── SECURITY.md
├── requirements.txt
└── README.md
```

## Data and evaluation limitations

The supplied `data/dataset.csv` contains 500 rows of intent labels and operational metrics; it does not contain historical customer questions or chatbot responses. The FAQ file is a separate illustrative knowledge base. The evaluation script checks a few hand-written routing and retrieval examples; it is not a model-accuracy benchmark. EDA statistics describe the supplied dataset only and must not be presented as chatbot performance results.

Check dataset provenance, permitted use, and any applicable licensing before redistributing the data. The ethical-compliance declaration in `docs/` is a review template, not certification or legal advice.

## Privacy and security

- Never put API keys, passwords, one-time codes, payment-card numbers, or customer data in source control or public issue reports.
- Conversation history is held in Streamlit session state and is not persisted by this prototype.
- When enabled, user messages and selected conversation history are sent to Groq for response generation. Review the provider's current privacy and retention terms before use.
- See [SECURITY.md](SECURITY.md) for reporting security issues.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md), run the tests, and avoid submitting secrets or personal data.

## License

No license has been declared. Until a license is added, do not assume that reuse, modification, or redistribution is permitted.
