import os
import re  # Added for text cleaning
from sentence_transformers import SentenceTransformer, util
import torch
from pypdf import PdfReader

def clean_text(text):
    """
    Removes extra newlines and spaces to make text readable.
    Example: "For\n\na\n\nstandard" -> "For a standard"
    """
    # Replace newlines with spaces
    text = text.replace('\n', ' ')
    # Replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_pdf(filename):
    """Reads a PDF and returns a list of clean sentences."""
    if not os.path.exists(filename):
        print(f"Error: The file '{filename}' was not found.")
        return []

    print(f"2. Reading '{filename}'...")
    reader = PdfReader(filename)
    full_text = ""
    
    # Extract text from all pages
    for page in reader.pages:
        full_text += page.extract_text() + " "
    
    # Clean the text FIRST
    clean_full_text = clean_text(full_text)
    
    # Split by period to create "sentences". 
    # We filter out very short sentences (less than 20 chars) to remove noise.
    sentences = [s.strip() + "." for s in clean_full_text.split('.') if len(s.strip()) > 20]
    
    return sentences

def run_vectorization_task():
    # 1. Load Model
    print("1. Loading model...")
    model = SentenceTransformer('intfloat/e5-small-v2')

    # 2. Load PDF
    pdf_file = "data.pdf"
    pdf_sentences = load_pdf(pdf_file)

    if not pdf_sentences:
        print("   No valid text found in PDF.")
        return

    print(f"   Found {len(pdf_sentences)} clean sentences.")

    # 3. Embed Documents
    print("3. Vectorizing document...")
    # E5 models need "passage: " prefix
    passage_embeddings = model.encode(
        [f"passage: {line}" for line in pdf_sentences], 
        convert_to_tensor=True
    )

    # 4. Ask a Question
    while True:
        user_query = input("\nType a question (or 'q' to quit): ")
        if user_query.lower() == 'q':
            break
        
        # E5 models need "query: " prefix
        query_embedding = model.encode(f"query: {user_query}", convert_to_tensor=True)

        # 5. Calculate Similarity
        scores = util.cos_sim(query_embedding, passage_embeddings)[0]
        
        # Get top 3 results
        top_k = min(3, len(pdf_sentences))
        results = torch.topk(scores, k=top_k)

        print(f"\nTop {top_k} Answers:")
        print("-" * 60)
        for score, idx in zip(results.values, results.indices):
            print(f"Score: {score:.4f} | {pdf_sentences[idx]}")
            print("-" * 60)

if __name__ == "__main__":
    run_vectorization_task()