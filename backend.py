"""
DocuFix AI - Python Backend
Real OCR using Tesseract + ChromaDB vector storage
Run: python backend.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import chromadb
from chromadb.utils import embedding_functions
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import io
import re
import platform
import os
from datetime import datetime

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)
CORS(app)

def setup_tesseract():
    if platform.system() == "Windows":
        paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Users\%s\AppData\Local\Programs\Tesseract-OCR\tesseract.exe" % os.getenv('USERNAME','')
        ]
        for path in paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                print(f"✅ Tesseract found: {path}")
                return True
        print("❌ Tesseract not found!")
        return False
    else:
        pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'
        return True

tesseract_ok = setup_tesseract()

# ChromaDB Setup
chroma_client = chromadb.Client()
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.get_or_create_collection(
    name="docufix_documents",
    embedding_function=sentence_transformer_ef,
    metadata={"hnsw:space": "cosine"}
)

DOC_LABELS = {
    "aadhaar":   "Aadhaar Card",
    "pan":       "PAN Card",
    "passport":  "Passport",
    "marksheet": "Marksheet",
    "voter":     "Voter ID",
}

def preprocess_image(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        max_size = 2000
        if img.width > max_size or img.height > max_size:
            ratio = min(max_size/img.width, max_size/img.height)
            img = img.resize((int(img.width*ratio), int(img.height*ratio)), Image.Resampling.LANCZOS)
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.5)
        enhancer = ImageEnhance.Sharpness(img)
        img = enhancer.enhance(2.0)
        img = img.convert('L')
        return img
    except Exception as e:
        print(f"Preprocess error: {e}")
        return None

def ocr_image(image_bytes):
    if not tesseract_ok:
        return "TESSERACT_NOT_INSTALLED"
    try:
        img = preprocess_image(image_bytes)
        if img is None:
            return "INVALID_IMAGE"
        for config in ["", "--psm 6", "--psm 11"]:
            try:
                text = pytesseract.image_to_string(img, config=config, lang='eng')
                if text.strip():
                    print("OCR OUTPUT:", text[:200])
                    return text.strip()
            except Exception as e:
                print("OCR config failed:", e)
                continue
        return "NO_TEXT_DETECTED"
    except Exception as e:
        print(f"OCR error: {e}")
        return f"OCR_ERROR: {str(e)}"

def extract_fields(text, doc_type):
    fields = {"name": "—", "dob": "—", "address": "—", "gender": "—"}
    if not text or text.startswith(("TESSERACT","INVALID","NO_TEXT","OCR_ERROR")):
        return fields
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    text_lower = text.lower()

    # DOB
    for pattern in [
        r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b',
        r'dob[:\s]*([^\n\r]+)'
    ]:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            fields["dob"] = match.group(1).strip()[:10]
            break

    # Gender
    if re.search(r'\bfemale\b', text_lower): fields["gender"] = "Female"
    elif re.search(r'\bmale\b', text_lower): fields["gender"] = "Male"

    # Name
    name_patterns = {
        "aadhaar": [r'name[:\s]*([A-Z][a-zA-Z\s]+?)(?:\n|$)', r'([A-Z][a-z]+\s+[A-Z][a-z]+)'],
        "pan":     [r'([A-Z]{2,}\s+[A-Z]{2,})', r'name[:\s]*([^\n\r]{3,30})'],
        "passport":[r'P<IND([A-Z<]{5,})', r'surname[:\s]*([^\n\r]+)'],
        "marksheet":[r'(?:name|student)[:\s]*([A-Z][a-zA-Z\s]+?)(?:\n|$)'],
        "voter":   [r'(?:elector|voter)[:\s]*([A-Z][a-zA-Z\s]+?)(?:\n|$)'],
    }
    for pattern in name_patterns.get(doc_type, name_patterns["aadhaar"]):
        match = re.search(pattern, text)
        if match:
            name = match.group(1).strip().replace('<',' ').title()
            if len(name.split()) >= 2 and len(name) > 5:
                fields["name"] = name[:50]
                break
    if fields["name"] == "—":
        for line in lines:
            if re.match(r'^[A-Z][a-zA-Z\s]{5,50}$', line) and len(line.split()) >= 2:
                fields["name"] = line.title()[:50]
                break

    # Address
    for pattern in [r'address[:\s]*([^\n\r]{10,})', r'\d{6}\s+[^\n\r]{10,}']:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            fields["address"] = match.group(1).strip()[:100]
            break

    return fields

def index_document(doc_id, fields):
    for field, value in fields.items():
        if value == "—": continue
        collection.upsert(
            documents=[f"{DOC_LABELS.get(doc_id, doc_id)} {field}: {value}"],
            metadatas=[{"doc_id": doc_id, "field": field, "value": value}],
            ids=[f"{doc_id}_{field}"]
        )

def query_similar(field, value, n=5):
    try:
        count = collection.count()
        if count == 0: return {"metadatas":[[]],"distances":[[]]}
        return collection.query(
            query_texts=[f"{field}: {value}"],
            n_results=min(n, count),
            where={"field": field}
        )
    except Exception as e:
        print(f"Query error: {e}")
        return {"metadatas":[[]],"distances":[[]]}

def normalize(t): return re.sub(r'\s+',' ',t.strip().lower())
def normalize_date(d): return re.sub(r'[-.]','/',d)

def analyze_documents(doc_fields_map):
    try:
        collection.delete(where={"doc_id": {"$in": list(doc_fields_map.keys())}})
    except: pass

    extracted_count = 0
    for doc_id, fields in doc_fields_map.items():
        non_empty = sum(1 for v in fields.values() if v != "—")
        if non_empty > 0:
            index_document(doc_id, fields)
            extracted_count += non_empty

    mismatches = []
    field_comparison = {}

    names = {d: f["name"] for d,f in doc_fields_map.items() if f["name"] != "—"}
    if names:
        unique_names = set(normalize(v) for v in names.values())
        name_sims = {}
        if len(names) > 1:
            res = query_similar("name", list(names.values())[0])
            if res["distances"] and res["distances"][0]:
                for i, meta in enumerate(res["metadatas"][0]):
                    name_sims[meta["doc_id"]] = round(1 - res["distances"][0][i], 4)
        field_comparison["name"] = {"values": names, "match": len(unique_names)<=1, "similarities": name_sims}
        if len(unique_names) > 1:
            mismatches.append({
                "type":"error","field":"Full Name","severity":"Critical",
                "documents": names,
                "description": f"Name differs: {', '.join(names.values())}",
                "fix":"Visit Aadhaar Seva Kendra with birth certificate",
                "vector_score": min(name_sims.values()) if name_sims else 0.0,
            })

    dobs = {d: f["dob"] for d,f in doc_fields_map.items() if f["dob"] != "—"}
    if dobs:
        norm_dobs = set(normalize_date(v) for v in dobs.values())
        field_comparison["dob"] = {"values": dobs, "match": len(norm_dobs)<=1}
        if len(norm_dobs) > 1:
            mismatches.append({
                "type":"error","field":"Date of Birth","severity":"Critical",
                "documents": dobs,
                "description": f"DOB mismatch: {', '.join(dobs.values())}",
                "fix":"Get birth certificate & apply correction at issuing authority",
            })

    score = max(0, 100 - len([m for m in mismatches if m["type"]=="error"])*30)
    return {
        "score": score, "status":"success",
        "documents_analyzed": len(doc_fields_map),
        "fields_extracted": extracted_count,
        "documents": doc_fields_map,
        "mismatches": mismatches,
        "field_comparison": field_comparison,
        "vector_db": {
            "collection":"docufix_documents",
            "total_vectors": collection.count(),
            "docs_indexed": len(doc_fields_map),
            "fields_extracted": extracted_count,
            "model":"all-MiniLM-L6-v2","dimensions":384,
        },
    }

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
def analyze():
    doc_fields_map = {}
    if not request.files:
        return jsonify({"error": "No files uploaded"}), 400
    print("\n🔍 ANALYZING DOCUMENTS...")
    for doc_id in DOC_LABELS:
        if doc_id in request.files and request.files[doc_id].filename:
            file = request.files[doc_id]
            if file and file.filename.lower().endswith(('.png','.jpg','.jpeg','.tiff')):
                image_bytes = file.read()
                print(f"\n📄 Processing {DOC_LABELS[doc_id]}...")
                text = ocr_image(image_bytes)
                fields = extract_fields(text, doc_id)
                print(f"Fields: {fields}")
                doc_fields_map[doc_id] = fields
    if len(doc_fields_map) < 1:
        return jsonify({"error": "No valid documents. Upload JPG/PNG images."}), 400
    result = analyze_documents(doc_fields_map)
    return jsonify(result)


@app.route('/api/generate-letter', methods=['POST'])
def generate_letter():
    try:
        data = request.get_json()
        mismatches = data.get("mismatches", [])
        documents = data.get("documents", {})
        letter_type = data.get("letter_type", "aadhaar")

        # Get applicant name
        name = "Applicant"
        dob = ""
        address = ""
        for doc in documents.values():
            if isinstance(doc, dict):
                if doc.get("name") and doc["name"] != "—":
                    name = doc["name"]
                if doc.get("dob") and doc["dob"] != "—":
                    dob = doc["dob"]
                if doc.get("address") and doc["address"] != "—":
                    address = doc["address"]

        today = datetime.now().strftime("%d %B %Y")

        # Build mismatch details
        mismatch_lines = ""
        correction_lines = ""
        for i, m in enumerate(mismatches, 1):
            field = m.get("field", "")
            docs_vals = m.get("documents", {})
            mismatch_lines += f"   {i}. {field} mismatch:\n"
            for doc_id, val in docs_vals.items():
                mismatch_lines += f"      - {DOC_LABELS.get(doc_id, doc_id)}: {val}\n"
            correction_lines += f"   {i}. Correction required in {field} field\n"

        # Authority mapping
        authorities = {
            "aadhaar": ("The Enrollment Officer / Manager\nAadhaar Seva Kendra\n[Your City], India", "Aadhaar Card", "UIDAI (Unique Identification Authority of India)"),
            "pan":     ("The Officer In-charge\nIncome Tax PAN Services Unit\nNSDL e-Governance Infrastructure Ltd.\n[Your City], India", "PAN Card", "Income Tax Department"),
            "passport":("The Passport Seva Kendra\n[Your City], India", "Passport", "Ministry of External Affairs"),
            "voter":   ("The Electoral Registration Officer\n[Your District], India", "Voter ID Card", "Election Commission of India"),
        }
        auth_info = authorities.get(letter_type, authorities["aadhaar"])

        letter = f"""Date: {today}

To,
{auth_info[0]}

Subject: Request for Correction of Name/Details in {auth_info[1]}

Respected Sir/Madam,

I, {name}{', residing at ' + address if address else ''}, am writing this letter to bring to your kind attention certain discrepancies found in my official documents during a recent verification process.

The following inconsistencies were identified across my documents:

{mismatch_lines}
I humbly request you to kindly initiate the correction process at the earliest so that my documents reflect accurate and consistent information.

Corrections Required:
{correction_lines}
I am enclosing the following supporting documents for your reference and verification:

   1. Self-attested copy of Birth Certificate (as proof of correct details)
   2. Self-attested copies of all affected documents
   3. A recent passport-sized photograph
   4. Affidavit (if required)

I assure you that all the information provided above is true to the best of my knowledge. I kindly request you to process my application at the earliest and oblige.

Thanking you in anticipation.

Yours faithfully,

{name}
Date: {today}
{('DOB: ' + dob) if dob else ''}
Contact: ___________________
Signature: _________________


---
This letter was generated by DocuFix AI — AI-Powered Indian Document Mismatch Detector
Verified by: {auth_info[2]}
"""
        return jsonify({"letter": letter, "name": name})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/reset", methods=["POST"])
def reset():
    global collection
    chroma_client.delete_collection("docufix_documents")
    collection = chroma_client.get_or_create_collection(
        name="docufix_documents",
        embedding_function=sentence_transformer_ef,
        metadata={"hnsw:space": "cosine"},
    )
    return jsonify({"status": "reset ok"})

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "DocuFix AI running",
        "ocr": "Tesseract " + ("✅" if tesseract_ok else "❌"),
        "vectordb": "ChromaDB",
        "port": 5001
    })

if __name__ == "__main__":
    print("🚀 DocuFix AI Backend Starting...")
    print(f"📦 ChromaDB: Ready ({collection.count()} vectors)")
    print(f"🔍 Tesseract OCR: {'✅ Ready' if tesseract_ok else '❌ Install needed'}")
    print("🌐 Server: http://localhost:5001")
    app.run(host="0.0.0.0", port=5001, debug=True)