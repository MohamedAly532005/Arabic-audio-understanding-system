import os
# Final stability fixes for Windows/Anaconda conflicts
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = 'T'
os.environ['FOR_IGNORE_EXCEPTIONS'] = 'T'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['MKL_NUM_THREADS'] = '1' # Prevent thread-storm crashes

import gradio as gr

from modules.asr import ArabicASR
from modules.summarizer import ArabicSummarizer
from modules.search import SemanticSearch
from utils.audio_utils import validate_audio_file, format_duration
from config import (
    ASR_MODEL_NAME,
    SUMMARIZATION_MODEL_NAME,
    EMBEDDING_MODEL_NAME,
    SUMMARIZATION_MAX_TOKENS,
)

asr = ArabicASR()
summarizer = ArabicSummarizer()
search_engine = SemanticSearch()

app_state = {
    "transcription": "",
    "is_indexed": False,
}

# ========================= FUNCTIONS (UNCHANGED) ========================= #

def transcribe_audio(audio_file):
    if audio_file is None:
        return "Please upload an audio file.", "", "", ""

    audio_path = audio_file if isinstance(audio_file, str) else audio_file

    validation = validate_audio_file(audio_path)
    if not validation["valid"]:
        return f"Invalid audio file: {validation['error']}", "", "", ""

    duration_str = format_duration(validation["duration"])

    try:
        print(f"[UI] Starting transcription for: {audio_path}")
        result = asr.transcribe_with_segments(audio_path)
        print("[UI] Transcription result received")

        app_state["transcription"] = result["text"]
        app_state["is_indexed"] = False

        segments_display = ""
        for seg in result.get("segments", []):
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            segments_display += f"[{start:.1f}s → {end:.1f}s]  {seg['text']}\n\n"

        if not segments_display:
            segments_display = result["text"]

        keywords_list = result.get("detected_keywords", [])
        keywords_display = ""
        for kw in keywords_list:
            keywords_display += f"[{kw['timestamp']}] {kw['keyword'].upper()}: {kw['context']}\n\n"
        
        if not keywords_display:
            keywords_display = "No specific keywords detected."

        # Ensure everything is a plain string/list to avoid serialization crashes
        final_text = str(result.get("text", ""))
        final_segments = str(segments_display)
        final_keywords = str(keywords_display)
        final_status = f"TRANSCRIPTION COMPLETE\nDuration: {duration_str}\nTime: {result['processing_time']}s"

        return final_status, final_text, final_segments, final_keywords

    except Exception as e:
        return f"Transcription failed: {str(e)}", "", "", ""


def summarize_text(text, max_tokens):
    if not text or not text.strip():
        return "No text to summarize.", ""

    try:
        result = summarizer.summarize(text, max_tokens=int(max_tokens))

        status = f"""
✅ Summary Generated

📄 Original: {result['original_length']} chars
📋 Summary: {result['summary_length']} chars
📊 Compression: {result['compression_ratio']:.1%}
⚡ Time: {result['processing_time']}s
"""

        return status, result["summary"]

    except Exception as e:
        return f"Summarization failed: {str(e)}", ""


def load_transcription_for_summary():
    return app_state.get("transcription", "")


def index_text_for_search(text):
    if not text.strip():
        return "No text to index."

    try:
        result = search_engine.index_text(text)
        app_state["is_indexed"] = True

        return f"Index Built\nChunks: {result['num_chunks']}\nDim: {result['embedding_dim']}\nTime: {result['processing_time']}s"
    except Exception as e:
        return f"Indexing failed: {str(e)}"


def search_text(query, top_k):
    if not query.strip():
        return "Enter a query."

    if not app_state["is_indexed"]:
        return "Index text first."

    try:
        results = search_engine.search(query, top_k=int(top_k))

        output = f"Results for: \"{query}\"\n\n"

        for r in results:
            output += f"Rank #{r['rank']} (Score: {r['score']:.2f})\n{r['text']}\n--------------------------\n"

        return output
    except Exception as e:
        return f"Search failed: {str(e)}"


def load_transcription_for_search():
    return app_state.get("transcription", "")

# ========================= UI ========================= #

def create_app():

    custom_css = """
    body {
        background: linear-gradient(135deg, #020617, #0f172a);
    }

    .gradio-container {
        max-width: 1100px !important;
    }

    .arabic-text textarea {
        direction: rtl;
        text-align: right;
        font-size: 18px;
        line-height: 1.9;
        background: #020617;
        color: #e2e8f0;
        border-radius: 12px;
        padding: 12px;
    }

    .status-box textarea {
        background: #111827;
        color: #38bdf8;
        border-radius: 12px;
        padding: 10px;
    }

    button {
        border-radius: 12px !important;
        font-weight: bold;
    }

    h1 {
        text-align: center;
        color: #38bdf8;
    }
    """

    with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as app:

        # HEADER
        gr.Markdown("""
        # 🎧 Arabic Audio Understanding System - Project 2
        ### Speech Recognition · Summarization · Semantic Search
        *© 2026 Mohamed Aly*
        """)

        # ================= TRANSCRIBE =================
        with gr.Tab("🎙️ Transcribe"):

            gr.Markdown("💡 Upload audio → Press Play ▶️ → Click Transcribe")

            audio_input = gr.Audio(
                label="🎧 Upload & Preview Audio",
                type="filepath",
                sources=["upload", "microphone"],
            )

            transcribe_btn = gr.Button("🚀 Start Transcription")

            transcribe_status = gr.Textbox(
                label="Status",
                interactive=False,
                elem_classes=["status-box"],
            )

            transcription_output = gr.Textbox(
                label="📝 Full Transcription",
                elem_classes=["arabic-text"],
                lines=6,
            )

            segments_output = gr.Textbox(
                label="⏱️ Timestamped Segments",
                elem_classes=["arabic-text"],
                lines=6,
            )

            keywords_output = gr.Textbox(
                label="📍 Detected Keywords (Advanced Task)",
                elem_classes=["arabic-text"],
                lines=4,
            )

            transcribe_btn.click(
                fn=transcribe_audio,
                inputs=[audio_input],
                outputs=[transcribe_status, transcription_output, segments_output, keywords_output],
            )

        # ================= SUMMARIZE =================
        with gr.Tab("📝 Summarize"):

            gr.Markdown("💡 Load transcription or paste text, then summarize")

            load_btn = gr.Button("📋 Load Transcription")
            max_tokens = gr.Slider(50, 2048, value=SUMMARIZATION_MAX_TOKENS)

            summarize_btn = gr.Button("✨ Generate Summary")

            summary_input = gr.Textbox(
                label="Input Text",
                elem_classes=["arabic-text"],
                lines=5,
            )

            summary_status = gr.Textbox(elem_classes=["status-box"])
            summary_output = gr.Textbox(
                label="Summary",
                elem_classes=["arabic-text"],
            )

            load_btn.click(load_transcription_for_summary, [], [summary_input])
            summarize_btn.click(
                summarize_text,
                [summary_input, max_tokens],
                [summary_status, summary_output],
            )

        # ================= SEARCH =================
        with gr.Tab("🔍 Search"):

            gr.Markdown("💡 Index text first, then search in Arabic")

            load_btn2 = gr.Button("📋 Load Transcription")

            search_text_input = gr.Textbox(
                label="Text to Index",
                elem_classes=["arabic-text"],
                lines=5,
            )

            index_btn = gr.Button("📊 Build Index")
            index_status = gr.Textbox(elem_classes=["status-box"])

            search_query = gr.Textbox(
                label="Search Query",
                elem_classes=["arabic-text"],
            )

            top_k = gr.Slider(1, 10, value=5)

            search_btn = gr.Button("🔍 Search Now")

            search_results = gr.Textbox(
                label="Results",
                elem_classes=["arabic-text"],
                lines=10,
            )

            load_btn2.click(load_transcription_for_search, [], [search_text_input])
            index_btn.click(index_text_for_search, [search_text_input], [index_status])
            search_btn.click(
                search_text,
                [search_query, top_k],
                [search_results],
            )

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860)