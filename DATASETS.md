# Dataset Descriptions

This project utilizes several state-of-the-art Arabic datasets for training, evaluation, and system validation as recommended by the project guidelines.

## 1. Speech Recognition (ASR)
### Mozilla Common Voice (Arabic)
*   **Description**: A massively multilingual collection of transcribed speech.
*   **Use Case**: Used for benchmarking the Whisper model's performance on various Arabic dialects and accents.
*   **Scale**: Hundreds of hours of validated Arabic speech.
*   **Source**: [Mozilla Common Voice](https://commonvoice.mozilla.org/en/datasets)

### Arabic Speech Corpus
*   **Description**: A high-quality phonetic Arabic speech corpus.
*   **Use Case**: Evaluation of phonetic accuracy and alignment.
*   **Source**: [Arabic Speech Corpus](https://en.arabicspeechcorpus.com/)

---

## 2. Text Summarization
### Arabic News Summary Dataset
*   **Description**: A dataset containing thousands of Arabic news articles and their corresponding human-written summaries.
*   **Use Case**: Benchmarking the Llama-3 and mT5 models' ability to condense information while maintaining factual accuracy.
*   **Source**: [Kaggle / Hugging Face](https://huggingface.co/datasets/csebuetnlp/xlsum)

### Arabic Gigaword
*   **Description**: A comprehensive archive of Arabic newswire text.
*   **Use Case**: Pre-training and context understanding for large language models.

---

## 3. Semantic Search
### ARCD (Arabic Reading Comprehension Dataset)
*   **Description**: A collection of 1,395 questions on Wikipedia articles.
*   **Use Case**: Testing the retrieval accuracy of the Semantic Search engine. It serves as a ground truth for "Precision@K" metrics.
*   **Source**: [ARCD on GitHub](https://github.com/hussein-al-nabaa/ARCD)
