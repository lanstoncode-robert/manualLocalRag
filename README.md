# Offline PDF RAG System with Ollama

A fully private, local Retrieval-Augmented Generation (RAG) pipeline built inside a Jupyter Notebook. This system allows you to extract information and chat with any local PDF file without using external cloud APIs, cloud servers, or paying for API tokens.

## 🛠️ Prerequisites & Setup

### 1. Install Ollama Engine
1. Download and install **Ollama** for your OS from [ollama.com](https://ollama.com).
2. Open your system terminal and pull the lightweight Llama 3.2 model:
   ```bash
   ollama pull llama3.2:1b
   ```
3. Keep the Ollama desktop application running in the background.

### 2. Environment Installation
Navigate to your project directory, activate your virtual environment, and install the verified project requirements:
```bash
pip install -r requirements.txt
```

## 🚀 How to Run

1. Place your target PDF file (e.g., `th.th_delhi.25_06_2026.pdf`) inside the project root folder.
2. Open your Jupyter interface and choose your local `venv1` folder as the active kernel.
3. Execute **Cell 1** from the ipynb file **localRAG_2** to process the PDF document, extract data text blocks, generate local vector index files, and check system connectivity.
4. Update the text string inside `user_question` in **Cell 2**, then run the cell to query the local AI model.
"# manualLocalRag" 
"# manualLocalRag" 
