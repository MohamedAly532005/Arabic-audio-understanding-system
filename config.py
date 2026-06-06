import os

def load_env():
    # Load .env file from the root directory
    root_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(root_dir, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key, val = parts
                        os.environ[key.strip()] = val.strip().strip('"').strip("'")

load_env()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")


ASR_MODEL_NAME = "whisper-large-v3"
ASR_LANGUAGE = "ar"
AUDIO_SAMPLE_RATE = 16000

SUMMARIZATION_MODEL_NAME = "llama-3.3-70b-versatile" 
SUMMARIZATION_MAX_TOKENS = 1024
SUMMARIZATION_TEMPERATURE = 0.3


EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSION = 384
SEARCH_TOP_K = 5
SEARCH_CHUNK_SIZE = 2 

SUPPORTED_AUDIO_FORMATS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm")

# Advanced Task: Keyword Spotting
TARGET_KEYWORDS = ["طوارئ", "موعد نهائي", "امتحان", "مساعدة", "عاجل", "مهم"]
