# AI Document Assistant

Ask questions about PDF, DOCX, TXT and MD files. Answers come only from your documents.

## Setup (Python 3.12 recommended)
    python -m venv .venv
    .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

Create `.streamlit/secrets.toml` next to `app.py`:

    GROQ_API_KEY = "your-key-here"
    # GROQ_MODEL = "openai/gpt-oss-20b"   # optional, default is openai/gpt-oss-120b

Do not commit this file. On Streamlit Community Cloud, paste the same lines into the app's Secrets box.

Run: `streamlit run app.py`

The first run downloads the embedding model (about 90 MB).

## How it works
1. Extract text (PDF keeps page numbers).
2. Split into 800-character chunks with 150 overlap.
3. Embed with all-MiniLM-L6-v2 and index in FAISS. Each file is processed once and cached.
4. Hybrid search: 70% semantic score + 30% keyword score, top 5 chunks (up to 6 for follow-ups).
5. Send those chunks to Groq and show the answer with its sources.

## Asking questions
- Pick one or more files in "Search in these documents". Leave it empty to search all.
- Reply in the chat box to follow up or challenge an answer. "Clear chat" starts a new topic.
- The last two exchanges are sent as conversation history. Changing the loaded files clears the chat.

## Limits
- Google Drive links must be shared as "Anyone with the link". Do not do this with confidential files.
- Retrieved text is sent to Groq. Check your organisation's data rules first.
- Scanned PDFs need OCR. DOCX has no page numbers.
- Broad requests ("summarise everything") only see the top 5 chunks.
- The embedding model and keyword search work best in English.
