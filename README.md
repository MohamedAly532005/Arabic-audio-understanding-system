# 🎧 Arabic Audio Understanding System - Project 2
*Copyright © 2026 Mohamed Aly*

A deep learning-based system for Arabic audio understanding that combines **Speech Recognition**, **Text Summarization**, and **Semantic Search** into a unified pipeline.

## 📋 Pipeline

```mermaid
graph TD
    A[Audio Input] --> B[Whisper ASR]
    B --> C[Arabic Transcript]
    C --> D[Neural Summarization]
    C --> E[Keyword Spotting]
    C --> F[Semantic Embedding]
    F --> G[FAISS Vector DB]
    G --> H[Semantic Search Engine]
    E --> I[Advanced Analytics]
    D --> J[Final Summary]
```

## 🧠 Models Used

| Task | Model | Description |
|---|---|---|
| **Speech-to-Text** | `openai/whisper-large-v3` | State-of-the-art multilingual ASR with excellent Arabic support |
| **Summarization** | `llama-3.3-70b-versatile` | State-of-the-art Large Language Model for summary generation |
| **Semantic Search** | `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual sentence embeddings (384-dim) |
| **Keyword Spotting**| Regex/Context Match | Advanced task: Detection of critical Arabic terms |
| **Search Index** | FAISS (CPU) | Fast approximate nearest neighbor search |

All models are **pretrained** and loaded from Hugging Face — no training from scratch required.

## 🚀 Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install jiwer rouge-score
```

### 3. Install FFmpeg (required for audio processing)

- **Windows**: Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH
- **Linux**: `sudo apt install ffmpeg`
- **Mac**: `brew install ffmpeg`

## 🖥️ Usage

### Web Interface (Gradio)

```bash
python app.py
```

Then open `http://localhost:7860` in your browser.

The web interface provides 3 tabs:
1. **🎙️ Transcribe**: Upload audio files and get Arabic transcriptions with timestamps and **Keyword Detection**.
2. **📝 Summarize**: Generate summaries of the transcribed text using LLMs.
3. **🔍 Search**: Search within the transcribed content using natural language queries.
4. **📊 Evaluation**: View system performance metrics in `EXPERIMENTS.md`.

### Python API

```python
from modules.asr import ArabicASR
from modules.summarizer import ArabicSummarizer
from modules.search import SemanticSearch

# 1. Transcribe audio
asr = ArabicASR()
result = asr.transcribe("audio.wav")
print(result["text"])

# 2. Summarize text
summarizer = ArabicSummarizer()
summary = summarizer.summarize(result["text"])
print(summary["summary"])

# 3. Semantic search
search = SemanticSearch()
search.index_text(result["text"])
results = search.search("search query in Arabic", top_k=5)
for r in results:
    print(f"[{r['score']:.3f}] {r['text']}")
```

## 📁 Project Structure

```
Project 2/
├── app.py                  # Gradio web interface (main entry point)
├── config.py               # Centralized configuration
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── DATASETS.md             # Dataset descriptions
├── EXPERIMENTS.md          # Evaluation results
├── modules/
│   ├── __init__.py
│   ├── asr.py              # Speech-to-Text (Whisper large-v3)
│   ├── summarizer.py       # Text Summarization (Llama-3)
│   ├── search.py           # Semantic Search (sentence-transformers + FAISS)
│   └── evaluator.py        # Evaluation metrics (WER, ROUGE)
├── utils/
│   ├── __init__.py
│   └── audio_utils.py      # Audio loading/validation utilities
└── data/
    └── (audio files)
```

## ⚙️ Configuration

All settings are in `config.py`:

- **ASR**: Model name, language, chunk size, batch size
- **Summarization**: Model name, max/min output length, beam width
- **Search**: Embedding model, dimension, chunk size, top-k results
- **Device**: Auto-detects CUDA GPU, falls back to CPU

## 📝 Notes

- **GPU Recommended**: Whisper large-v3 benefits greatly from a CUDA GPU (16GB+ VRAM recommended)
- **First Run**: Models are downloaded automatically from Hugging Face on first use (~3GB for Whisper large-v3)
- **Audio Formats**: Supports `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.webm`
- **Audio Resampling**: All audio is automatically resampled to 16kHz
