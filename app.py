from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, session as flask_session
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from agents import DataExtractionAgent, QuizGenerationAgent, StudyPlanAgent, QueryAssistantAgent
import json
import os
import threading
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'supersecretkey')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///edumind_production.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MAX_AGENT_CONTEXT_CHARS = 30000
FALLBACK_DOC_CONTEXT_CHARS = 12000

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# --- Database Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    reports = db.relationship('TestReport', backref='owner', lazy=True)
    quizzes = db.relationship('Quiz', backref='owner', lazy=True)
    plans = db.relationship('StudyPlan', backref='owner', lazy=True)
    queries = db.relationship('UserQuery', backref='owner', lazy=True)
    documents = db.relationship('UserDocument', backref='owner', lazy=True)

class UserDocument(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    filepath = db.Column(db.String(500), nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    # RAG embedding status: 'pending', 'processing', 'indexed', 'error'
    embedding_status = db.Column(db.String(20), default='pending')
    chunk_count = db.Column(db.Integer, default=0)

class TestReport(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    extracted_data = db.Column(db.Text, nullable=False)

class Quiz(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    topics = db.Column(db.String(300), nullable=False)
    quiz_data = db.Column(db.Text, nullable=False)

class StudyPlan(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    performance = db.Column(db.String(300), nullable=False)
    plan_data = db.Column(db.Text, nullable=False)

class UserQuery(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    query = db.Column(db.String(500), nullable=False)
    response = db.Column(db.Text, nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# --- Background Embedding Task ---
def embed_document_background(doc_id, filepath, ext, app_context):
    """Runs embedding in a background thread after upload."""
    with app_context:
        try:
            doc = db.session.get(UserDocument, doc_id)
            if not doc:
                return
            doc.embedding_status = 'processing'
            db.session.commit()

            from rag_engine import embed_document
            success = embed_document(doc_id, filepath, ext)

            if success:
                # Count chunks in chromadb
                from rag_engine import collection
                results = collection.get(where={"doc_id": str(doc_id)})
                doc.chunk_count = len(results['ids'])
                doc.embedding_status = 'indexed'
            else:
                doc.embedding_status = 'error'
            db.session.commit()
        except Exception as e:
            print(f"Background embedding failed for doc {doc_id}: {e}")
            try:
                with app_context:
                    doc = db.session.get(UserDocument, doc_id)
                    if doc:
                        doc.embedding_status = 'error'
                        db.session.commit()
            except:
                pass

def start_embedding_thread(doc_id, filepath, ext):
    """Starts document indexing in the background."""
    ctx = app.app_context()
    t = threading.Thread(target=embed_document_background, args=(doc_id, filepath, ext, ctx))
    t.daemon = True
    t.start()

def resume_pending_embeddings():
    """Restarts any interrupted document indexing jobs on boot."""
    try:
        stuck_docs = UserDocument.query.filter(UserDocument.embedding_status.in_(['pending', 'processing'])).all()
        for doc in stuck_docs:
            ext = doc.filename.rsplit('.', 1)[-1].lower() if '.' in doc.filename else ''
            start_embedding_thread(doc.id, doc.filepath, ext)
    except Exception as e:
        print(f"Startup recovery failed: {e}")

def refresh_legacy_embeddings():
    """Reindex older documents that were stored before chunk-level retrieval was introduced."""
    try:
        from rag_engine import collection

        indexed_docs = UserDocument.query.filter_by(embedding_status='indexed').all()
        for doc in indexed_docs:
            results = collection.get(where={"doc_id": str(doc.id)})
            ids = results.get('ids', []) if results else []
            needs_refresh = not ids or any('_chunk_' not in chunk_id for chunk_id in ids)
            if not needs_refresh:
                continue

            doc.embedding_status = 'pending'
            doc.chunk_count = 0
            db.session.commit()

            ext = doc.filename.rsplit('.', 1)[-1].lower() if '.' in doc.filename else ''
            start_embedding_thread(doc.id, doc.filepath, ext)
    except Exception as e:
        print(f"Legacy embedding refresh failed: {e}")

with app.app_context():
    db.create_all()
    resume_pending_embeddings()
    refresh_legacy_embeddings()

# --- Helper: Get Context from RAG or other source ---
def _truncate_context(text, limit=MAX_AGENT_CONTEXT_CHARS):
    text = text or ''
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[Context truncated due to length.]"

def _normalize_document_ids(raw_values):
    if raw_values in (None, ''):
        return []

    if not isinstance(raw_values, list):
        raw_values = [raw_values]

    normalized = []
    for value in raw_values:
        if value in (None, ''):
            continue

        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                continue

            if stripped.startswith('['):
                try:
                    normalized.extend(_normalize_document_ids(json.loads(stripped)))
                    continue
                except json.JSONDecodeError:
                    pass

            if ',' in stripped:
                normalized.extend(_normalize_document_ids([part.strip() for part in stripped.split(',')]))
                continue

            value = stripped

        try:
            normalized.append(int(value))
        except (TypeError, ValueError):
            raise ValueError('Invalid document selection.')

    return list(dict.fromkeys(normalized))

def _get_request_document_ids(req, data=None):
    data = data or {}

    if req.is_json:
        doc_ids = _normalize_document_ids(data.get('document_ids'))
        single_doc = _normalize_document_ids(data.get('document_id'))
    else:
        doc_ids = _normalize_document_ids(req.form.getlist('document_ids'))
        if not doc_ids:
            doc_ids = _normalize_document_ids(req.form.get('document_ids'))
        single_doc = _normalize_document_ids(req.form.get('document_id'))

    return list(dict.fromkeys(doc_ids + single_doc))

def _persist_uploaded_document(uploaded_file):
    filename = secure_filename(uploaded_file.filename or '')
    if not filename:
        raise ValueError('Invalid file name.')

    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    safe_name = f"{current_user.id}_{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)

    file_bytes = uploaded_file.read()
    with open(filepath, 'wb') as f:
        f.write(file_bytes)

    new_doc = UserDocument(user_id=current_user.id, filename=filename, filepath=filepath, embedding_status='pending')
    db.session.add(new_doc)
    db.session.commit()

    start_embedding_thread(new_doc.id, filepath, ext)
    return new_doc, file_bytes, ext

def _get_selected_documents(document_ids):
    if not document_ids:
        return []

    docs = UserDocument.query.filter(
        UserDocument.user_id == current_user.id,
        UserDocument.id.in_(document_ids)
    ).all()

    docs_by_id = {doc.id: doc for doc in docs}
    missing_ids = [doc_id for doc_id in document_ids if doc_id not in docs_by_id]
    if missing_ids:
        raise ValueError('One or more selected documents were not found in your vault.')

    return [docs_by_id[doc_id] for doc_id in document_ids]

def _build_document_context(instruction, document_ids=None, uploaded_file=None):
    from rag_engine import get_relevant_context, select_relevant_text_chunks

    document_ids = document_ids or []
    selected_docs = _get_selected_documents(document_ids)
    context_parts = []
    has_uploaded_primary = bool(uploaded_file and uploaded_file.filename)
    selected_label = "supporting documents" if has_uploaded_primary else "selected documents"
    fallback_label = "Supporting document" if has_uploaded_primary else "Selected document"

    indexed_docs = [doc for doc in selected_docs if doc.embedding_status == 'indexed']
    if indexed_docs:
        rag_context = get_relevant_context(
            'document',
            instruction or '',
            doc_ids=[doc.id for doc in indexed_docs],
            doc_labels={str(doc.id): doc.filename for doc in indexed_docs}
        )
        context_parts.append(f"--- RAG context from {selected_label} ---\n{rag_context}")

    for doc in selected_docs:
        if doc.embedding_status == 'indexed':
            continue
        ext = doc.filename.rsplit('.', 1)[-1].lower() if '.' in doc.filename else ''
        fallback_text = _read_file_as_text(doc.filepath, ext)
        fallback_chunks = select_relevant_text_chunks(fallback_text, instruction)
        fallback_context = "\n\n".join(
            f"[Chunk {chunk_index}]\n{chunk_text}" for chunk_index, chunk_text in fallback_chunks
        ) or fallback_text[:FALLBACK_DOC_CONTEXT_CHARS]
        context_parts.append(
            f"--- {fallback_label}: {doc.filename} (direct text while indexing is {doc.embedding_status}) ---\n"
            f"{fallback_context}"
        )

    if uploaded_file and uploaded_file.filename:
        new_doc, file_bytes, ext = _persist_uploaded_document(uploaded_file)
        uploaded_text = _extract_text_from_bytes(file_bytes, ext)
        uploaded_chunks = select_relevant_text_chunks(uploaded_text, instruction)
        uploaded_context = "\n\n".join(
            f"[Chunk {chunk_index}]\n{chunk_text}" for chunk_index, chunk_text in uploaded_chunks
        ) or uploaded_text[:FALLBACK_DOC_CONTEXT_CHARS]
        context_parts.append(
            f"--- Primary uploaded document: {new_doc.filename} (direct text before indexing completes) ---\n"
            f"{uploaded_context}"
        )

    context = "\n\n".join(part for part in context_parts if part and part.strip())
    if not context:
        raise ValueError('No document selected or uploaded.')

    return _truncate_context(context)

def get_context_from_request(req):
    """
    Reads input_type from the request and returns (context_text, instruction).
    Supports: 'document' (vault/upload), 'online' (Wikipedia), 'text' (paste)
    """
    if req.is_json:
        data = req.get_json(silent=True) or {}
        input_type = data.get('input_type', 'text')
        instruction = data.get('instruction', '')
        raw_text = data.get('text_content', '') or data.get('report_text', '') or data.get('weak_topics', '') or data.get('performance_data', '')
        online_topic = data.get('online_topic', '')
    else:
        input_type = req.form.get('input_type', 'text')
        instruction = req.form.get('instruction', '')
        raw_text = req.form.get('text_content', '') or req.form.get('report_text', '') or req.form.get('weak_topics', '') or req.form.get('performance_data', '')
        online_topic = req.form.get('online_topic', '')

    document_ids = _get_request_document_ids(req, data if req.is_json else None)

    from rag_engine import get_relevant_context

    if input_type == 'online':
        topic = online_topic or instruction
        context = get_relevant_context('online', topic)
        return context, instruction

    elif input_type == 'document':
        uploaded_file = req.files.get('file') if hasattr(req, 'files') else None
        context = _build_document_context(instruction, document_ids=document_ids, uploaded_file=uploaded_file)
        return context, instruction

    else:  # 'text'
        if not raw_text and not instruction:
            raise ValueError('No text content provided.')
        return raw_text or instruction, instruction


def _read_file_as_text(filepath, ext):
    """Reads a file directly and returns plain text (fallback for non-indexed docs)."""
    import fitz
    import docx as docx_lib

    if ext == 'pdf':
        doc_reader = fitz.open(filepath)
        raw = "\n".join([p.get_text() for p in doc_reader])
        if len(raw.strip()) < 50:
            from agents import get_ocr_reader
            reader = get_ocr_reader()
            pages = []
            for page in doc_reader:
                pix = page.get_pixmap(dpi=200)
                results = reader.readtext(pix.tobytes("png"), detail=0, paragraph=True)
                pages.append("\n".join(results))
            return "\n\n".join(pages)
        return raw
    elif ext == 'docx':
        doc_reader = docx_lib.Document(filepath)
        return "\n".join([p.text for p in doc_reader.paragraphs])
    elif ext in ['png', 'jpg', 'jpeg']:
        from agents import get_ocr_reader
        reader = get_ocr_reader()
        with open(filepath, 'rb') as f:
            img_bytes = f.read()
        results = reader.readtext(img_bytes, detail=0, paragraph=True)
        return "\n".join(results)
    elif ext in ['txt', 'text', 'md']:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError('Unsupported file type')


def _extract_text_from_bytes(file_bytes, ext):
    """Extracts text from raw file bytes."""
    import fitz
    import docx as docx_lib
    import io

    if ext == 'pdf':
        doc_reader = fitz.open(stream=file_bytes, filetype="pdf")
        raw = "\n".join([p.get_text() for p in doc_reader])
        if len(raw.strip()) < 50:
            from agents import get_ocr_reader
            reader = get_ocr_reader()
            pages = []
            for page in doc_reader:
                pix = page.get_pixmap(dpi=200)
                results = reader.readtext(pix.tobytes("png"), detail=0, paragraph=True)
                pages.append("\n".join(results))
            return "\n\n".join(pages)
        return raw
    elif ext == 'docx':
        doc_reader = docx_lib.Document(io.BytesIO(file_bytes))
        return "\n".join([p.text for p in doc_reader.paragraphs])
    elif ext in ['png', 'jpg', 'jpeg']:
        from agents import get_ocr_reader
        reader = get_ocr_reader()
        results = reader.readtext(file_bytes, detail=0, paragraph=True)
        return "\n".join(results)
    elif ext in ['txt', 'text', 'md']:
        return file_bytes.decode('utf-8', errors='ignore')
    else:
        raise ValueError('Unsupported file type')


# --- Public Routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Login Failed. Check username and password.', 'danger')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form['name']
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Email already exists.', 'warning')
            return redirect(url_for('signup'))
        hashed_pw = generate_password_hash(password, method='scrypt')
        new_user = User(name=name, username=username, password=hashed_pw)
        db.session.add(new_user)
        db.session.commit()
        login_user(new_user)
        return redirect(url_for('home'))
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

# --- Protected App Routes ---
@app.route('/dashboard')
@login_required
def dashboard():
    reports = TestReport.query.filter_by(user_id=current_user.id).all()
    quizzes = Quiz.query.filter_by(user_id=current_user.id).all()
    plans = StudyPlan.query.filter_by(user_id=current_user.id).all()
    recent_chat = db.session.query(UserQuery).filter_by(user_id=current_user.id).order_by(UserQuery.id.desc()).first()
    docs = UserDocument.query.filter_by(user_id=current_user.id).all()
    return render_template('dashboard.html', reports=reports, quizzes=quizzes, plans=plans, chat=recent_chat, docs=docs)

@app.route('/extract_page')
@login_required
def extract_page():
    docs = UserDocument.query.filter_by(user_id=current_user.id).order_by(UserDocument.uploaded_at.desc()).all()
    return render_template('extract.html', documents=docs)

@app.route('/quiz_page')
@login_required
def quiz_page():
    docs = UserDocument.query.filter_by(user_id=current_user.id).order_by(UserDocument.uploaded_at.desc()).all()
    return render_template('quiz.html', documents=docs)

@app.route('/planner_page')
@login_required
def planner_page():
    docs = UserDocument.query.filter_by(user_id=current_user.id).order_by(UserDocument.uploaded_at.desc()).all()
    return render_template('planner.html', documents=docs)

@app.route('/chat')
@login_required
def chat():
    docs = UserDocument.query.filter_by(user_id=current_user.id).order_by(UserDocument.uploaded_at.desc()).all()
    history = db.session.query(UserQuery).filter_by(user_id=current_user.id).order_by(UserQuery.id.desc()).limit(20).all()
    return render_template('chat.html', documents=docs, history=history)

@app.route('/documents')
@login_required
def documents():
    docs = UserDocument.query.filter_by(user_id=current_user.id).order_by(UserDocument.uploaded_at.desc()).all()
    return render_template('documents.html', documents=docs)

# --- Document Vault APIs ---
@app.route('/api/documents/upload', methods=['POST'])
@login_required
def api_documents_upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    new_doc, _, _ = _persist_uploaded_document(file)

    if 'redirect_home' in request.form:
        return redirect(url_for('documents'))
    return jsonify({'message': 'File uploaded and indexing started!', 'doc_id': new_doc.id, 'status': 'pending'})

@app.route('/api/documents/delete/<int:doc_id>', methods=['POST'])
@login_required
def api_documents_delete(doc_id):
    doc = UserDocument.query.filter_by(id=doc_id, user_id=current_user.id).first()
    if not doc:
        return jsonify({'error': 'Document not found'}), 404

    # Remove from ChromaDB
    try:
        from rag_engine import delete_document_embeddings
        delete_document_embeddings(doc_id)
    except Exception as e:
        print(f"Error removing embeddings: {e}")

    try:
        os.remove(doc.filepath)
    except OSError:
        pass

    db.session.delete(doc)
    db.session.commit()
    return redirect(url_for('documents'))

@app.route('/api/documents/status/<int:doc_id>')
@login_required
def api_document_status(doc_id):
    doc = UserDocument.query.filter_by(id=doc_id, user_id=current_user.id).first()
    if not doc:
        return jsonify({'error': 'Not found'}), 404
    return jsonify({'status': doc.embedding_status, 'chunks': doc.chunk_count})

# --- Agent API Routes ---
@app.route('/api/extract', methods=['POST'])
@login_required
def api_extract():
    try:
        context, instruction = get_context_from_request(request)
        result = DataExtractionAgent(context, instruction)
        new_report = TestReport(user_id=current_user.id, content=context[:500], extracted_data=result)
        db.session.add(new_report)
        
        # Check user intent: save the extracted result as a permanent Vault Document!
        import uuid
        filename = f"Extracted_Data_{str(uuid.uuid4())[:8]}.txt"
        safe_name = f"{current_user.id}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"--- Data Extraction Report ---\n\n{result}")
            
        new_doc = UserDocument(user_id=current_user.id, filename=filename, filepath=filepath, embedding_status='pending')
        db.session.add(new_doc)
        db.session.commit()
        
        # Instantly run background embedding (plain text embeds in < 1 second)
        start_embedding_thread(new_doc.id, filepath, 'txt')

        return jsonify({"extraction": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/quiz', methods=['POST'])
@login_required
def api_quiz():
    try:
        context, instruction = get_context_from_request(request)
        result = QuizGenerationAgent(context, instruction)
        quiz = Quiz(user_id=current_user.id, topics=context[:300], quiz_data=result)
        db.session.add(quiz)
        
        # Save the Quiz to the Vault as a Document so it can be queried by the Tutor!
        import uuid
        filename = f"Quiz_Result_{str(uuid.uuid4())[:8]}.txt"
        safe_name = f"{current_user.id}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"--- Generated Quiz ---\n\n{result}")
            
        new_doc = UserDocument(user_id=current_user.id, filename=filename, filepath=filepath, embedding_status='pending')
        db.session.add(new_doc)
        db.session.commit()
        
        start_embedding_thread(new_doc.id, filepath, 'txt')
        
        return jsonify({"quiz": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/plan', methods=['POST'])
@login_required
def api_plan():
    try:
        context, instruction = get_context_from_request(request)
        result = StudyPlanAgent(context, instruction)
        plan = StudyPlan(user_id=current_user.id, performance=context[:300], plan_data=result)
        db.session.add(plan)
        
        # Save the Plan to the Vault as a Document
        import uuid
        filename = f"Study_Plan_{str(uuid.uuid4())[:8]}.txt"
        safe_name = f"{current_user.id}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"--- Generated Study Plan ---\n\n{result}")
            
        new_doc = UserDocument(user_id=current_user.id, filename=filename, filepath=filepath, embedding_status='pending')
        db.session.add(new_doc)
        db.session.commit()
        
        start_embedding_thread(new_doc.id, filepath, 'txt')
        
        return jsonify({"study_plan": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/query', methods=['POST'])
@login_required
def api_query():
    data = request.get_json(silent=True) or {} if request.is_json else {}
    q = (data.get("query", "") if request.is_json else request.form.get("query", "")).strip()
    search_online_raw = data.get("search_online", False) if request.is_json else request.form.get("search_online", "")
    search_online = search_online_raw if isinstance(search_online_raw, bool) else str(search_online_raw).lower() in {'1', 'true', 'yes', 'on'}
    selected_doc_ids = _get_request_document_ids(request, data if request.is_json else None)
    uploaded_file = request.files.get('file') if hasattr(request, 'files') else None
    has_manual_documents = bool(selected_doc_ids or (uploaded_file and uploaded_file.filename))

    if not q:
        return jsonify({"error": "No query provided"}), 400

    context_text = ""
    source = "general"

    if search_online:
        try:
            from rag_engine import get_relevant_context
            context_text = get_relevant_context('online', q)
            source = "wikipedia"
        except Exception as e:
            context_text = f"(Online search failed: {e})"
    elif has_manual_documents:
        try:
            context_text = _build_document_context(q, document_ids=selected_doc_ids, uploaded_file=uploaded_file)
            source = "documents"
        except Exception as e:
            return jsonify({"error": str(e)}), 400
    else:
        source = "general"

    final_query = q
    if context_text and source != "general":
        final_query = (
            "You are answering a user's question with retrieved study material.\n"
            "The user's question may include spelling mistakes, extra words, or missing words.\n"
            "Answer the question directly.\n"
            "Use only the retrieved document context below.\n"
            "If the answer is not available in the selected documents, say that clearly.\n"
            "Do not convert the answer into a summary of the whole document.\n"
            "Mention page numbers when the context clearly shows them.\n\n"
            f"USER QUESTION:\n{q}\n\n"
            f"RETRIEVED CONTEXT FROM {source.upper()}:\n{context_text}"
        )

    try:
        result = QueryAssistantAgent(final_query)
        query_record = UserQuery(user_id=current_user.id, query=q, response=result)
        db.session.add(query_record)
        db.session.commit()

        return jsonify({"response": result, "source": source})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    # Use 'stat' reloader instead of 'watchdog' to prevent site-packages triggering restarts
    app.run(debug=True, use_reloader=True, reloader_type='stat')

