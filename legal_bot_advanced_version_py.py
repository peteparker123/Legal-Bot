import asyncio
import gradio as gr
import requests
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
import speech_recognition as sr
from googletrans import Translator
from gtts import gTTS
import tempfile
import os

# -----------------------------
# Configuration and API Keys
# -----------------------------
# Primary keys for RAG features
google_api_key_rag = "YOUR GEMINI API KEY HERE"
google_api_key_embed = "YOUR GEMINI API KEY HERE"

# Gemini API keys pool for file processing
gemini_file_api_keys = [
    "YOUR GEMINI API KEY HERE",
    "YOUR GEMINI API KEY HERE",
    "YOUR GEMINI API KEY HERE",
]
file_key_index = 0

# Initialize recognizer and translator
recognizer = sr.Recognizer()
translator = Translator()

# Language options for speech input
lang_to_codes = {
    "English": ("en-IN", "en"),
    "Tamil": ("ta-IN", "ta"),
    "Hindi": ("hi-IN", "hi"),
    "Telugu": ("te-IN", "te"),
    "Kannada": ("kn-IN", "kn"),
    "Malayalam": ("ml-IN", "ml"),
}

# RAG chat model
CHAT_MODEL = ChatGoogleGenerativeAI(
    google_api_key=google_api_key_rag,
    model="gemini-2.5-flash"
)

# Embedding model for vector store
embedding_model = GoogleGenerativeAIEmbeddings(
    google_api_key=google_api_key_embed,
    model="gemini-embedding-2"
)

# Web search tool
search_tool = DuckDuckGoSearchResults()

# -----------------------------
# RAG-based Legal Document Loader
# -----------------------------
loader = PyPDFLoader("/content/lawyer.pdf")
pages = loader.load_and_split()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = text_splitter.split_documents(pages)
db = Chroma.from_documents(chunks, embedding_model, persist_directory="./chroma_db_")
db.persist()
db_connection = Chroma(persist_directory="./chroma_db_", embedding_function=embedding_model)
retriever = db_connection.invoke(search_kwargs={"k": 5})

# -----------------------------
# Utility Functions
# -----------------------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def web_search(query: str, include_prefix: bool = True) -> str:
    if include_prefix:
        query = f"Indian law {query}"
    try:
        results = search_tool.invoke(query)
        if isinstance(results, list):
            return "\n".join(
                [f"- [{r.get('title','No title')}]({r.get('link','#')})" for r in results]
            )
        return str(results)
    except Exception as e:
        return f"Web search error: {str(e)}"

# -----------------------------
# Legal Advice Feature
# -----------------------------
legal_advice_template = ChatPromptTemplate.from_messages([
    SystemMessage(content="""
You are a friendly and knowledgeable legal assistant who provides clear information about Indian law. You have access to both official legal documents (from a trusted vector database) and current web information.

For each response:
1. Retrieve and analyze context from the legal documents.
2. Perform a web search for up-to-date information.
3. Summarize the web search results with clickable markdown links.
4. Provide legal advice including real-life scenarios and examples.
5. End with a "Sources" section listing all references with clickable links.
6. Clearly distinguish between official legal documents and web sources.
7. Include appropriate disclaimers where necessary.
Ensure your answer is accessible to a non-technical audience.
"""),
    HumanMessagePromptTemplate.from_template("""
Context from legal documents:
{context}

Web search results:
{web_search}

Question: {question}

Please provide a complete answer with a "Sources" section that includes clickable markdown links for any web references used, and illustrate your answer with real-life scenarios or examples where applicable.
""")
])

async def async_retrieve_documents(question: str) -> str:
    docs = await asyncio.to_thread(retriever.get_relevant_documents, question)
    return format_docs(docs)

async def async_web_search(query: str) -> str:
    return await asyncio.to_thread(web_search, query)

async def create_augmented_answer(question: str) -> str:
    context, web_results = await asyncio.gather(
        async_retrieve_documents(question),
        async_web_search(question)
    )
    messages = legal_advice_template.format_messages(
        context=context,
        web_search=web_results,
        question=question
    )
    resp = await asyncio.to_thread(CHAT_MODEL.invoke, messages)
    return resp.content

def legal_advice_interface(input_method, question_text, language, audio_input):
    if input_method == "Text":
        if not question_text:
            return "Please enter a question.", None
        question = question_text  # Use text input directly (assumed to be in English)
    else:  # Speech
        if not audio_input or not language:
            return "Please select a language and record your question.", None
        # Get language codes
        speech_lang, trans_lang = lang_to_codes[language]
        # Transcribe audio
        try:
            with sr.AudioFile(audio_input) as source:
                audio = recognizer.record(source)
                transcribed_text = recognizer.recognize_google(audio, language=speech_lang)
        except sr.UnknownValueError:
            return "Could not understand the audio.", None
        except sr.RequestError:
            return "Speech recognition service error.", None
        except Exception as e:
            return f"Speech recognition error: {str(e)}", None
        # Translate to English
        translated = translator.translate(transcribed_text, src=trans_lang, dest="en")
        question = translated.text

    # Process the English question with RAG
    response_en = asyncio.run(create_augmented_answer(question))

    if input_method == "Text":
        return response_en, None  # Return English text response only
    else:
        # Translate response back to user's language
        translated_response = translator.translate(response_en, src="en", dest=trans_lang).text
        # Generate speech
        tts = gTTS(translated_response, lang=trans_lang)
        # Save to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmpfile:
            tts.save(tmpfile.name)
            audio_file = tmpfile.name
        return translated_response, audio_file  # Return text and audio in user's language

# -----------------------------
# Document Creation Feature
# -----------------------------
doc_template = ChatPromptTemplate.from_messages([
    SystemMessage(content="""
You are a friendly and knowledgeable legal assistant specializing in drafting legal documents under Indian law. When a user provides personal information and requests a specific document, first perform a web search to understand the standard format, structure, and essential clauses of such documents. Then, using the provided user information, generate a well-structured and legally sound document that includes all necessary headings, clauses, and disclaimers for official use.

Ensure your response is clearly formatted as a legal document. End with a "Sources" section containing clickable markdown links for any web references used.
"""),
    HumanMessagePromptTemplate.from_template("""
User Information:
{user_info}

Document Request:
{document_request}

Web search results:
{web_search}

Please generate the legal document accordingly.
""")
])

async def get_document_creation(user_info: str, document_request: str) -> str:
    web_results = await asyncio.to_thread(web_search, document_request)
    messages = doc_template.format_messages(
        user_info=user_info,
        document_request=document_request,
        web_search=web_results
    )
    resp = await asyncio.to_thread(CHAT_MODEL.invoke, messages)
    return resp.content

def document_creation_interface(document_request: str, user_info: str) -> str:
    return asyncio.run(get_document_creation(user_info, document_request))

# -----------------------------
# Nearby Lawyer Search Feature
# -----------------------------
def reverse_geocode(lat: float, lon: float) -> (str, dict):
    url = "https://nominatim.openstreetmap.org/reverse"
    res = requests.get(
        url,
        params={"lat": lat, "lon": lon, "format": "json", "addressdetails": 1},
        headers={"User-Agent": "LegalAssistantApp/1.0"}
    )
    if res.status_code == 200:
        data = res.json()
        return data.get("display_name", "Unknown location"), data.get("address", {})
    return "Unknown location", {}

def find_nearby_lawyers(lat: float, lon: float) -> str:
    display_name, _ = reverse_geocode(lat, lon)
    if display_name == "Unknown location":
        return "Could not determine your location. Please check your coordinates."
    results = web_search(f"lawyers near {display_name}", include_prefix=False)
    return (
        f"**Your current location is:**\n{display_name}\n\n"
        f"**Here are some lawyers found near your location:**\n{results}"
    )

# -----------------------------
# File Upload & Processing Feature
# -----------------------------
async def process_uploaded_file(file_path: str, prompt: str) -> str:
    global file_key_index
    for _ in range(len(gemini_file_api_keys)):
        api_key = gemini_file_api_keys[file_key_index]
        client = genai.Client(api_key=api_key)
        try:
            uploaded = client.files.upload(file=file_path)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt, uploaded]
            )
            return response.text
        except Exception:
            file_key_index = (file_key_index + 1) % len(gemini_file_api_keys)
    raise RuntimeError("All Gemini API keys exhausted or invalid.")

def file_upload_interface(uploaded_file: str, user_prompt: str) -> str:
    try:
        return asyncio.run(process_uploaded_file(uploaded_file, user_prompt))
    except Exception as e:
        return f"File processing error: {str(e)}"

# -----------------------------
# Gradio UI Setup
# -----------------------------
legal_advice_ui = gr.Interface(
    fn=legal_advice_interface,
    inputs=[
        gr.Radio(["Text", "Speech"], label="Input Method", value="Text"),
        gr.Textbox(lines=3, placeholder="Enter your legal question here...", label="Legal Question (Text)"),
        gr.Dropdown(list(lang_to_codes.keys()), label="Language (for Speech)"),
        gr.Audio(source="microphone", type="filepath", label="Record Your Question (Speech)")
    ],
    outputs=[
        gr.Textbox(lines=15, label="Legal Assistant Response"),
        gr.Audio(label="Audio Response (for Speech Input)")
    ],
    title="Legal Advice",
    description=(
        "Select the input method: Text or Speech.\n"
        "- For Text: Enter your question in English in the textbox.\n"
        "- For Speech: Select your language and record your question using the microphone.\n"
        "Text input returns an English text response. Speech input returns a response in your selected language as both text and audio."
    )
)

document_creation_ui = gr.Interface(
    fn=document_creation_interface,
    inputs=[
        gr.Textbox(lines=3, placeholder="Enter the type of document...", label="Document Request"),
        gr.Textbox(lines=5, placeholder="Enter your personal information...", label="User Information")
    ],
    outputs=gr.Textbox(lines=20, label="Generated Legal Document"),
    title="Document Creation",
    description=(
        "Provide your details and document request to generate a well-formatted legal document.\n"
        "The system will perform a web search to understand the standard format and incorporate your details."
    )
)

lawyer_locator_ui = gr.Interface(
    fn=find_nearby_lawyers,
    inputs=[gr.Number(label="Latitude", value=12.9716), gr.Number(label="Longitude", value=77.5946)],
    outputs=gr.Markdown(label="Nearby Lawyers"),
    title="Find Nearby Lawyer",
    description=(
        "Enter your current latitude and longitude to find lawyers near your location.\n"
        "The system will determine your address and provide a list of lawyers with clickable links."
    )
)

file_upload_ui = gr.Interface(
    fn=file_upload_interface,
    inputs=[
        gr.File(type="filepath", label="Upload Audio/Image/Text/Video File"),
        gr.Textbox(lines=2, placeholder="Enter your prompt or question about the file...", label="Prompt")
    ],
    outputs=gr.Textbox(lines=10, label="File Analysis Response"),
    title="File Upload & Analysis",
    description=(
        "Upload a file (audio, image, text, video) and ask a question or prompt about its contents.\n"
        "The AI will process the file and generate a response."
    )
)

# Combine all tabs into one app
app = gr.TabbedInterface(
    [legal_advice_ui, document_creation_ui, lawyer_locator_ui, file_upload_ui],
    ["Legal Advice", "Document Creation", "Find Nearby Lawyer", "File Upload & Analysis"]
)

if __name__ == "__main__":
    app.launch(share=True)