# Building a Custom Vector RAG Engine From Scratch in Python

This document details the architecture, functionality maps, and complete code execution blueprint for a local Retrieval-Augmented Generation (RAG) system built from scratch using raw Python. It contains zero dependencies on orchestration frameworks like LangChain or vector databases like Chroma DB.

---

## 🗺️ Part 1: Software Architecture & Functionality Maps

Enterprise engineering teams use architectural mapping to separate data pipelines from runtime orchestration loops.

### A. Data Ingestion & Manual Indexing Topography

```text
  ┌────────────────────────────────────────────────────────┐
  │ 1. INGESTION NODE: extract_pdf_text_raw()             │
  │    └── Reads raw binary stream from disk using PyPDF    │
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ 2. RECURSIVE CHUNKER: slice_text_by_hand()             │
  │    └── Manually slides character pointers forward       │
  │    └── Creates 1000-char string windows with 200 overlap│
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ 3. COGNITIVE ALIGNMENT: build_in_memory_vector_db()    │
  │    └── Calls local embedding layers via Ollama API     │
  │    └── Captures raw 384-dimensional floating point maps│
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ 4. SERIALIZATION INDEX: custom_db = []                │
  │    └── Injected into an unmanaged, native Python list   │
  └────────────────────────────────────────────────────────┘
```

### B. Runtime Inference Processing Architecture

```text
                        ┌──────────────────────┐
                        │ User Prompt/Question │
                        └──────────┬───────────┘
                                   │
                                   ▼
               ┌───────────────────────────────────────┐
               │    query_vector_database_manually()   │
               ├───────────────────────────────────────┤
               │ 1. Vectorizes real-time user query   │
               │ 2. Triggers iterative dictionary loop │
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
               ┌───────────────────────────────────────┐
               │     calculate_cosine_similarity()     │
               ├───────────────────────────────────────┤
               │  Executes multi-dimensional matrix    │
               │  dot-product & magnitude equations    │
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
               ┌───────────────────────────────────────┐
               │          Context Sorting Block        │
               ├───────────────────────────────────────┤
               │  Sorts list records using lambda score│
               │  Slices top K nearest neighbor strings│
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
               ┌───────────────────────────────────────┐
               │    Context-Augmented Prompt Injection │
               ├───────────────────────────────────────┤
               │  Stitches string fragments into the   │
               │  system instruction wrapper templates │
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
               ┌───────────────────────────────────────┐
               │          Local Ollama Llama3          │
               ├───────────────────────────────────────┤
               │  Performs local neural network token  │
               │  probability distribution calculations│
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │ Clean Text Output    │
                        └──────────────────────┘
```

---

## 💻 Part 2: The Production Script Ledger

Save this script as `custom_vector_engine.py` inside your local virtual environment directory (`J:\Projects\manualLocalRAG`).

```python
import os
import sys
import math
from pypdf import PyPDFReader
from ollama import chat, embed

# =====================================================================
# GLOBAL CONFIGURATIONS
# =====================================================================
MODEL_NAME = "llama3.2:1b"
TARGET_PDF = "th.th_delhi.25_06_2026.pdf"

# =====================================================================
# SYSTEM VERIFICATION SMOKE TEST
# =====================================================================
print("Verifying background Ollama server architecture...")
try:
    response = chat(
        model=MODEL_NAME,
        messages=[{'role': 'user', 'content': 'Respond with only the word OK.'}],
    )
    print(f"Ollama Server Pulse: {response.message.content.strip()}\n")
except Exception as e:
    print(f"\n[CRITICAL ERROR] Cannot map connection gateway to Ollama on port 11434.")
    print(f"Ensure the Desktop App is actively running background loops.")
    sys.exit(1)

# =====================================================================
# CORE PIPELINE FUNCTIONS FROM SCRATCH
# =====================================================================

def extract_pdf_text_raw(file_path: str):
    """Custom Data Ingestion Node: Extracts raw string streams page-by-page."""
    if not os.path.exists(file_path):
        print(f"[ERROR] Target data stream source '{file_path}' not found.")
        return None
        
    print(f"[1/4 Ingestion] Initializing raw text dump for: {file_path}")
    reader = PyPDFReader(file_path)
    full_text_stream = []
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            full_text_stream.append(text)
            
    # Combine all pages into one continuous string matrix
    return "\n".join(full_text_stream)


def slice_text_by_hand(text_stream: str, chunk_size=1000, chunk_overlap=200):
    """Custom Token Window Splitter: Slices data matrices with sliding boundaries."""
    print(f"[2/4 Processing] Splitting text stream using {chunk_size} char sliding windows...")
    chunks = []
    start_pointer = 0
    total_chars = len(text_stream)
    
    while start_pointer < total_chars:
        # Define end boundary pointer
        end_pointer = start_pointer + chunk_size
        chunk = text_stream[start_pointer:end_pointer].strip()
        
        if chunk:
            chunks.append(chunk)
            
        # Shift the slider forward while maintaining overlapping safety margins
        start_pointer += (chunk_size - chunk_overlap)
        
    print(f"-> Generated {len(chunks)} independent memory string data blocks.")
    return chunks


def calculate_cosine_similarity(vector_a, vector_b):
    """Custom Mathematical Vector Engine: Computes angles in multi-dimensional space."""
    # Cosine Similarity Formula: (A • B) / (||A|| * ||B||)
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))
    
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
        
    return dot_product / (magnitude_a * magnitude_b)


def build_in_memory_vector_db(text_chunks):
    """Custom Database Indexer: Registers values inside localized Python lists."""
    print("[3/4 Vectorization] Computing embeddings via tensor projections...")
    vector_database = []
    
    for i, chunk in enumerate(text_chunks):
        # Generate the coordinate map using Ollama's embedded structural logic
        embedding_response = embed(model=MODEL_NAME, input=chunk)
        # Extract the multi-dimensional float list array
        coordinates = embedding_response['embeddings']
        
        # Save both the string content and its coordinate map together
        vector_database.append({
            "id": i,
            "text_content": chunk,
            "vector_coordinates": coordinates
        })
        
    print(f"-> Local Database Hydrated: Indexed {len(vector_database)} coordinate objects.")
    return vector_database


def query_vector_database_manually(user_query: str, db_index, top_k=3):
    """Custom Query Retrieval Engine: Executes K-Nearest Neighbors matching logic."""
    # 1. Calculate the coordinates of the question itself
    query_embed_resp = embed(model=MODEL_NAME, input=user_query)
    query_vector = query_embed_resp['embeddings']
    
    scored_database_records = []
    
    # 2. Iterate through every single row inside our database array
    for record in db_index:
        similarity_score = calculate_cosine_similarity(
            query_vector, 
            record["vector_coordinates"]
        )
        
        scored_database_records.append({
            "text": record["text_content"],
            "score": similarity_score
        })
        
    # 3. Sort array records from closest (1.0) to furthest (0.0) based on mathematical vector alignment
    scored_database_records.sort(key=lambda x: x["score"], reverse=True)
    
    # 4. Extract top K context records
    closest_matches = scored_database_records[:top_k]
    return closest_matches

# =====================================================================
# SYSTEM COMPONENT INITIALIZATION PIPELINE
### 🔧 Part 4: System Initialization & Runtime Execution Ledger

This section details the orchestration setup and the exact lines of code that run when you trigger a local document query.

```python
# =====================================================================
# SYSTEM COMPONENT INITIALIZATION PIPELINE
# =====================================================================
# Extract all the characters from the PDF document
raw_text = extract_pdf_text_raw(TARGET_PDF)

if raw_text:
    # Slice the giant text string into manageable blocks
    data_chunks = slice_text_by_hand(raw_text)
    # Generate coordinates for every block and create our local store
    custom_db = build_in_memory_vector_db(data_chunks)
    print("\n[4/4 Setup Complete] Custom Vector Ingestion Complete. Engine Operational.")

# =====================================================================
# SYSTEM RUNTIME QUERY LOOP INTERFACE
# =====================================================================
# Define your input question
user_question = "What does viksit and surakshit mean and help me with the update"

print(f"\nEvaluating Input Query: '{user_question}'")
print("Searching custom matrix indexes...")

# Retrieve the top 3 closest matching data chunks using raw mathematics
matched_nodes = query_vector_database_manually(user_question, custom_db, top_k=3)

# Stitch the retrieved page chunks together into a single text block
context_block = "\n\n---\n\n".join([node["text"] for node in matched_nodes])

# Manually format our structured system prompt array wrapper
engineered_prompt = (
    f"Instructions: Use the following retrieved document context data to accurately answer "
    f"the question. If the data is missing, reply stating you cannot find the record.\n\n"
    f"Context Blocks:\n{context_block}\n\n"
    f"User Question: {user_question}\n"
    f"Target System Output: "
)

print("Executing localized LLM text inference generation loop...")
# Pass the engineered prompt to your local model using the official client
inference_response = chat(
    model=MODEL_NAME,
    messages=[{'role': 'user', 'content': engineered_prompt}],
    options={"temperature": 0.0}  # Maintain deterministic, factual compliance
)

print("\n=== DESIGNED AI GENERATION RESIDUAL LAYER ===")
print(inference_response.message.content)
print("======================================================")
```

---

### 🔬 Part 3: Deep-Dive Line Explanations

Here is a granular, professional breakdown explaining exactly how these runtime components function under the hood:

#### 1. System Component Initialization Pipeline
* **`raw_text = extract_pdf_text_raw(TARGET_PDF)`**: Triggers your local file system extraction sequence, compiling all target text streams into a unified memory space.
* **`data_chunks = slice_text_by_hand(raw_text)`**: Condenses the massive raw string block down into smaller, uniform string segments to fit safely inside the model's text processing window.
* **`custom_db = build_in_memory_vector_db(data_chunks)`**: Feeds every text slice to the embedding model layers, maps out their structural dimensions, and saves them inside an unmanaged local dictionary list index.

#### 2. System Runtime Query Loop Interface
* **`matched_nodes = query_vector_database_manually(...)`**: Passes your real-time input question directly to the mathematical search handler. It scores every document chunk against your question and returns the top 3 closest conceptual matches.
* **`context_block = "\n\n---\n\n".join(...)`**: A list comprehension block. It loops through your top 3 matched node objects, extracts the raw `"text"`, and blends them together with clear dash dividers (`---`) into one clean reference paragraph.
* **`engineered_prompt = (...)`**: Instantiates an explicit **Prompt Engineering Template** using Python f-strings. This injects your freshly harvested reference materials (`context_block`) along with your original query (`user_question`) into a strict set of rule guidelines that command the AI to remain factual.
* **`inference_response = chat(...)`**: Opens a local network socket call directly to your background Ollama engine core, passing the entire context-stuffed prompt string payload to `llama3.2:1b`.
* **`options={"temperature": 0.0}`**: Disables the model's creative variance layers. Forcing the model to select only the most statistically probable tokens ensures it extracts facts directly from your text rather than generating creative guesses.
* **`print(inference_response.message.content)`**: Accesses the model's response layers, removes the structural metadata wrappers, and prints out the final text block on your screen.
