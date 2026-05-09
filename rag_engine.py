import difflib
import os
import re

# ALL heavy imports are lazy-loaded to keep server startup fast
_chroma_client = None
_collection = None
_embed_model = None

CHROMA_DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

def get_collection():
    """Lazy-load ChromaDB collection"""
    global _chroma_client, _collection
    if _collection is None:
        import chromadb
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        _collection = _chroma_client.get_or_create_collection(name="edumind_documents")
    return _collection

def get_embed_model():
    """Lazy-load embedding model"""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    return _embed_model

# Expose collection as a property for backward compatibility
class _CollectionProxy:
    def get(self, *args, **kwargs):
        return get_collection().get(*args, **kwargs)
    def query(self, *args, **kwargs):
        return get_collection().query(*args, **kwargs)
    def upsert(self, *args, **kwargs):
        return get_collection().upsert(*args, **kwargs)
    def delete(self, *args, **kwargs):
        return get_collection().delete(*args, **kwargs)

collection = _CollectionProxy()

DEFAULT_SEARCH_QUERY = "summary overview important points key ideas"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

SEARCH_STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'but', 'by', 'can', 'could',
    'did', 'do', 'does', 'for', 'from', 'had', 'has', 'have', 'how', 'i', 'if', 'in',
    'into', 'is', 'it', 'its', 'me', 'my', 'of', 'on', 'or', 'our', 'should', 'so',
    'than', 'that', 'the', 'their', 'them', 'then', 'there', 'these', 'they', 'this',
    'to', 'was', 'we', 'were', 'what', 'when', 'where', 'which', 'who', 'why', 'will',
    'with', 'would', 'you', 'your'
}

def split_text_into_chunks(text, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    """Split text into overlapping chunks to improve retrieval precision."""
    if not text:
        return []

    normalized = re.sub(r'\r\n?', '\n', text)
    normalized = re.sub(r'\n{3,}', '\n\n', normalized).strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks = []
    start = 0
    min_breakpoint = max(200, chunk_size // 2)
    separators = ['\n\n', '\n', '. ', '; ', ', ', ' ']

    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            for separator in separators:
                split_at = normalized.rfind(separator, start + min_breakpoint, end)
                if split_at > start:
                    end = split_at + len(separator.strip())
                    break

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized):
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks

def normalize_search_text(text):
    text = (text or '').lower()
    text = text.replace('&', ' and ')
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def normalize_search_token(token):
    if token.endswith('ies') and len(token) > 4:
        token = token[:-3] + 'y'
    elif token.endswith('ing') and len(token) > 5:
        token = token[:-3]
    elif token.endswith('ed') and len(token) > 4:
        token = token[:-2]
    elif token.endswith('es') and len(token) > 4:
        token = token[:-2]
    elif token.endswith('s') and len(token) > 3 and not token.endswith('ss'):
        token = token[:-1]
    return token

def extract_query_tokens(text):
    normalized = normalize_search_text(text)
    tokens = []
    for token in normalized.split():
        canonical = normalize_search_token(token)
        if len(canonical) < 2 or canonical in SEARCH_STOPWORDS:
            continue
        tokens.append(canonical)
    return tokens

def build_token_vocabulary(reference_texts):
    vocabulary = set()
    for text in reference_texts or []:
        for token in extract_query_tokens(text):
            if len(token) >= 3:
                vocabulary.add(token)
    return sorted(vocabulary)

def fuzzily_correct_tokens(tokens, vocabulary):
    if not vocabulary:
        return list(tokens)

    corrected = []
    for token in tokens:
        if token in vocabulary or len(token) < 3:
            corrected.append(token)
            continue

        match = difflib.get_close_matches(token, vocabulary, n=1, cutoff=0.78)
        corrected.append(match[0] if match else token)

    return corrected

def build_search_queries(query, reference_texts=None):
    query = query or DEFAULT_SEARCH_QUERY
    normalized = normalize_search_text(query)
    canonical_tokens = extract_query_tokens(query)
    vocabulary = build_token_vocabulary(reference_texts)
    corrected_tokens = fuzzily_correct_tokens(canonical_tokens, vocabulary)

    variants = []
    for candidate in (
        query.strip(),
        normalized,
        ' '.join(canonical_tokens),
        ' '.join(corrected_tokens),
    ):
        candidate = candidate.strip()
        if candidate and candidate not in variants:
            variants.append(candidate)

    return variants or [DEFAULT_SEARCH_QUERY]

def score_text_match(query_variants, candidate_text):
    candidate_normalized = normalize_search_text(candidate_text)
    candidate_tokens = extract_query_tokens(candidate_text)
    candidate_token_set = set(candidate_tokens)
    candidate_token_list = list(candidate_token_set)
    score = 0.0

    for variant in query_variants:
        variant_normalized = normalize_search_text(variant)
        if not variant_normalized:
            continue

        variant_tokens = extract_query_tokens(variant)
        if variant_normalized and variant_normalized in candidate_normalized:
            score += 8.0

        overlap = sum(1 for token in variant_tokens if token in candidate_token_set)
        score += overlap * 1.5

        for token in variant_tokens:
            if token in candidate_token_set:
                continue
            if difflib.get_close_matches(token, candidate_token_list, n=1, cutoff=0.84):
                score += 0.6

    return score

def select_relevant_text_chunks(text, instruction=None, max_chunks=4):
    chunks = split_text_into_chunks(text)
    if not chunks:
        return []

    if not instruction:
        return [(index + 1, chunk) for index, chunk in enumerate(chunks[:max_chunks])]

    query_variants = build_search_queries(instruction, chunks)
    ranked = []
    for index, chunk in enumerate(chunks, start=1):
        ranked.append((score_text_match(query_variants, chunk), index, chunk))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = ranked[:max_chunks]
    if not selected or selected[0][0] <= 0:
        selected = [(0.0, index + 1, chunk) for index, chunk in enumerate(chunks[:max_chunks])]

    selected.sort(key=lambda item: item[1])
    return [(index, chunk) for _, index, chunk in selected]

def get_page_text_pdf(filepath):
    """Yields (page_number, text) from PDF"""
    import fitz
    try:
        doc_reader = fitz.open(filepath)
        for page_num, page in enumerate(doc_reader):
            raw_text = page.get_text()
            if len(raw_text.strip()) < 50:
                from agents import get_ocr_reader
                pix = page.get_pixmap(dpi=200)
                img_bytes = pix.tobytes("png")
                reader = get_ocr_reader()
                results = reader.readtext(img_bytes, detail=0, paragraph=True)
                raw_text = "\n".join(results)
            yield page_num + 1, raw_text
    except Exception as e:
        print(f"Error reading PDF {filepath}: {e}")

def get_page_text_docx(filepath):
    """Yields (paragraph_number, text) from DOCX"""
    import docx
    try:
        doc_reader = docx.Document(filepath)
        for para_num, p in enumerate(doc_reader.paragraphs):
            if p.text.strip():
                yield para_num + 1, p.text
    except Exception as e:
        print(f"Error reading DOCX {filepath}: {e}")

def get_page_text_image(filepath):
    """Yields (1, text) from Images"""
    try:
        from agents import get_ocr_reader
        with open(filepath, 'rb') as f:
            img_bytes = f.read()
        reader = get_ocr_reader()
        results = reader.readtext(img_bytes, detail=0, paragraph=True)
        yield 1, "\n".join(results)
    except Exception as e:
        print(f"Error OCR image {filepath}: {e}")

def embed_document(doc_id, filepath, ext):
    """Reads a document, splits it into overlapping chunks, embeds, and stores in ChromaDB."""
    model = get_embed_model()
    col = get_collection()
    
    pages = []
    if ext == 'pdf':
        pages = list(get_page_text_pdf(filepath))
    elif ext == 'docx':
        pages = list(get_page_text_docx(filepath))
    elif ext in ['png', 'jpg', 'jpeg']:
        pages = list(get_page_text_image(filepath))
    elif ext in ['txt', 'text', 'md']:
        # Plain text files (including agent-generated outputs)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            chunks = split_text_into_chunks(content)
            pages = [(i + 1, chunk) for i, chunk in enumerate(chunks) if chunk.strip()]
        except Exception as e:
            print(f"Error reading TXT {filepath}: {e}")
    else:
        raise ValueError("Unsupported file format")

    documents = []
    metadatas = []
    ids = []
    
    current_chapter = "Unknown"
    chapter_pattern = re.compile(r'chapter\s+(\d+)', re.IGNORECASE)
    
    for page_num, text in pages:
        if not text.strip():
            continue
        match = chapter_pattern.search(text)
        if match:
            current_chapter = match.group(1)
        chunk_texts = split_text_into_chunks(text)
        for chunk_index, chunk_text in enumerate(chunk_texts, start=1):
            documents.append(chunk_text)
            metadatas.append({
                "doc_id": str(doc_id),
                "page_number": page_num,
                "chunk_index": chunk_index,
                "chapter": current_chapter
            })
            ids.append(f"doc_{doc_id}_page_{page_num}_chunk_{chunk_index}")
        
    if not documents:
        return False

    delete_document_embeddings(doc_id)
    embeddings = model.encode(documents).tolist()
    col.upsert(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)
    return True

def delete_document_embeddings(doc_id):
    """Removes all embedded chunks for a deleted document."""
    try:
        get_collection().delete(where={"doc_id": str(doc_id)})
    except Exception as e:
        print(f"Failed to delete embeddings for doc {doc_id}: {e}")

def _normalize_doc_ids(doc_id=None, doc_ids=None):
    normalized = []
    raw_values = doc_ids if doc_ids is not None else [doc_id]

    for value in raw_values or []:
        if value in (None, ""):
            continue
        normalized.append(str(value))

    # Preserve order while removing duplicates.
    return list(dict.fromkeys(normalized))

def query_document_chunks(doc_id=None, doc_ids=None, instruction=None, n_results=None):
    normalized_doc_ids = _normalize_doc_ids(doc_id=doc_id, doc_ids=doc_ids)
    if not normalized_doc_ids:
        raise ValueError("No document selected.")

    where_filter = {"doc_id": normalized_doc_ids[0]}
    if len(normalized_doc_ids) > 1:
        where_filter = {"doc_id": {"$in": normalized_doc_ids}}

    model = get_embed_model()
    base_query_variants = build_search_queries(instruction)
    target_results = n_results or min(10, max(4, len(normalized_doc_ids) * 4))
    per_query_results = min(max(target_results, 4), 8)

    candidates = {}
    seed_documents = []
    for variant in base_query_variants:
        query_embedding = model.encode([variant]).tolist()
        results = get_collection().query(
            query_embeddings=query_embedding,
            n_results=per_query_results,
            where=where_filter
        )

        ids = results.get('ids', [[]])[0]
        docs = results.get('documents', [[]])[0]
        metas = results.get('metadatas', [[]])[0]
        distances = results.get('distances', [[]])[0] if results.get('distances') else [None] * len(ids)

        for chunk_id, doc_text, meta, distance in zip(ids, docs, metas, distances):
            seed_documents.append(doc_text)
            if chunk_id not in candidates:
                candidates[chunk_id] = {
                    'id': chunk_id,
                    'document': doc_text,
                    'metadata': meta or {},
                    'distance': float('inf') if distance is None else distance,
                }
            elif distance is not None:
                candidates[chunk_id]['distance'] = min(candidates[chunk_id]['distance'], distance)

    query_variants = build_search_queries(instruction, seed_documents)
    for variant in query_variants:
        if variant in base_query_variants:
            continue

        query_embedding = model.encode([variant]).tolist()
        results = get_collection().query(
            query_embeddings=query_embedding,
            n_results=per_query_results,
            where=where_filter
        )

        ids = results.get('ids', [[]])[0]
        docs = results.get('documents', [[]])[0]
        metas = results.get('metadatas', [[]])[0]
        distances = results.get('distances', [[]])[0] if results.get('distances') else [None] * len(ids)

        for chunk_id, doc_text, meta, distance in zip(ids, docs, metas, distances):
            if chunk_id not in candidates:
                candidates[chunk_id] = {
                    'id': chunk_id,
                    'document': doc_text,
                    'metadata': meta or {},
                    'distance': float('inf') if distance is None else distance,
                }
            elif distance is not None:
                candidates[chunk_id]['distance'] = min(candidates[chunk_id]['distance'], distance)

    ranked_candidates = []
    for candidate in candidates.values():
        lexical_score = score_text_match(query_variants, candidate['document'])
        semantic_score = 0.0 if candidate['distance'] == float('inf') else 1.0 / (1.0 + candidate['distance'])
        combined_score = lexical_score + semantic_score
        ranked_candidates.append((combined_score, lexical_score, semantic_score, candidate))

    ranked_candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]['id']))
    top_candidates = [item[3] for item in ranked_candidates[:target_results]]

    return {
        'ids': [[candidate['id'] for candidate in top_candidates]],
        'documents': [[candidate['document'] for candidate in top_candidates]],
        'metadatas': [[candidate['metadata'] for candidate in top_candidates]],
        'distances': [[candidate['distance'] for candidate in top_candidates]],
    }

def get_relevant_context(input_type, instruction, doc_id=None, doc_ids=None, text_content=None, doc_labels=None):
    """
    Core retrieval function.
    - 'document': Queries ChromaDB
    - 'online': Returns topic name directly (LLM uses its own knowledge)
    - 'text': Returns raw text
    """
    if input_type == 'text':
        return text_content
        
    elif input_type == 'online':
        if not instruction:
            raise ValueError("No topic provided for online search.")
        # Don't make a separate API call — just return a prompt hint.
        # The agent will use its own training knowledge about the topic.
        return f"ONLINE TOPIC REQUEST: The user wants content about '{instruction}'. Use your knowledge to provide comprehensive, accurate educational content on this topic. Cover key concepts, definitions, important facts, and examples."
             
    elif input_type == 'document':
        normalized_doc_ids = _normalize_doc_ids(doc_id=doc_id, doc_ids=doc_ids)
        results = query_document_chunks(doc_ids=normalized_doc_ids, instruction=instruction)

        if not results['documents'] or not results['documents'][0]:
            return "No relevant information found in the selected documents."

        doc_labels = doc_labels or {}
        context = []
        for i, doc in enumerate(results['documents'][0]):
            meta = results['metadatas'][0][i] or {}
            doc_key = str(meta.get('doc_id', ''))
            page = meta.get('page_number', '?')
            chunk_index = meta.get('chunk_index', '?')
            label = doc_labels.get(doc_key)

            if label:
                context.append(f"--- {label} | Page {page} | Chunk {chunk_index} ---\n{doc}")
            elif len(normalized_doc_ids) > 1 and doc_key:
                context.append(f"--- Document {doc_key} | Page {page} | Chunk {chunk_index} ---\n{doc}")
            else:
                context.append(f"--- Page {page} | Chunk {chunk_index} ---\n{doc}")
        return "\n\n".join(context)
        
    else:
        raise ValueError(f"Unknown input type: {input_type}")
