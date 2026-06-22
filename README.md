# Legal Bot - Indian Law Assistant

An AI-powered legal assistant that provides Indian law guidance, generates legal documents, locates nearby lawyers, and analyzes uploaded files.

## Features

- **Legal Advice**: Combines RAG (Retrieval-Augmented Generation) with ChromaDB vector store to fetch relevant legal documents, then augments with real-time DuckDuckGo web search results for current Indian law updates. Supports multi-language speech input and returns responses in the user's selected language with audio output.

- **Document Creation**: Generates legally formatted documents by first performing web search to understand standard templates and clauses specific to the document type. Incorporates user-provided information and produces professionally structured documents ready for official use.

- **Lawyer Locator**: Uses reverse geocoding (OpenStreetMap Nominatim API) to convert user latitude/longitude into readable address, then performs web search to find qualified lawyers and legal services in that location. Displays results with clickable contact links.

- **File Analysis**: Supports uploading audio, images, text, and video files which are processed by Gemini API using a round-robin key rotation system. Generates AI-powered summaries and answers based on file content and user-provided prompts.

## Files

- `legal_bot_advanced_version_py.py` - Full Python version with speech recognition and multi-language support (English, Tamil, Hindi, Telugu, Kannada, Malayalam)
- `legal_bot.ipynb` - Jupyter notebook version (simplified, text-based)

## Requirements

```bash
pip install gradio langchain langchain-google-genai langchain-community chromadb google-generativeai requests googletrans gTTS SpeechRecognition
```

## Setup

1. **Add API Keys** to the configuration section:
   - `google_api_key_rag` - For Gemini chat
   - `google_api_key_embed` - For embeddings
   - `gemini_file_api_keys` - Pool for file processing

2. **Update PDF Path**: Replace `/content/lawyer.pdf` with your legal documents path

3. **Run the App**:
   ```bash
   # Python version with speech support
   python legal_bot_advanced_version_py.py
   
   # Jupyter notebook version
   jupyter notebook legal_bot.ipynb
   ```

## Key Differences

| Feature | Advanced Version | Notebook |
|---------|-----------------|----------|
| Speech Input | ✅ Multi-language support | ❌ |
| Text-to-Speech Output | ✅ | ❌ |
| UI Framework | Gradio (web + mobile) | Jupyter native |
| Complexity | Full production-ready | Learning/testing |

## Round-Robin API Key Rotation

The app maintains a pool of multiple Gemini API keys and rotates through them when one fails or reaches rate limits. 
If a file upload or generation request fails with the current key, it automatically switches to the next key in the list (cycling back to the first after the last), ensuring uninterrupted service across API quota boundaries.

## Architecture

- **RAG**: ChromaDB vector store + Gemini embeddings for legal document retrieval
- **LLM**: Google Gemini 2.5 Flash for responses
- **Web Search**: DuckDuckGo integration for real-time legal updates
- **Speech**: Google Speech Recognition + gTTS for audio I/O
- **Geolocation**: OpenStreetMap Nominatim API for address reverse-geocoding

## Disclaimer

*This is for informational purposes only and does not constitute legal advice. Consult a qualified advocate for professional guidance.*

