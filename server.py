import json
import os
import re
import math
import uuid
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime

# --- CONFIG & PATHS ---
DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(DB_DIR, "db.json")
QUEUE_FILE = os.path.join(DB_DIR, "queue.json")
STATS_FILE = os.path.join(DB_DIR, "stats.json")
SETTINGS_FILE = os.path.join(DB_DIR, "settings.json")
PUBLIC_DIR = os.path.join(DB_DIR, "public")

# Default settings
DEFAULT_SETTINGS = {
    "jw_threshold": 0.85,          # Names and emails
    "cosine_threshold": 0.75,      # Addresses and notes
    "strictness": "balanced",      # lenient, balanced, strict
    "standardize_address": True,
    "strip_phone_country": True,
}

# --- DB HELPERS ---
def load_json(path, default):
    if not os.path.exists(path):
        save_json(path, default)
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def initialize_files():
    if not os.path.exists(PUBLIC_DIR):
        os.makedirs(PUBLIC_DIR)
    load_json(DB_FILE, [])
    load_json(QUEUE_FILE, [])
    load_json(STATS_FILE, {
        "blocked_duplicates": 0,
        "false_positives_saved": 0,
        "manual_reviews": 0,
        "storage_saved_bytes": 0
    })
    load_json(SETTINGS_FILE, DEFAULT_SETTINGS)

# --- DEDUPLICATION ENGINE ALGORITHMS ---

def normalize_text(text):
    if not text:
        return ""
    text = str(text).strip().lower()
    # Remove excessive spaces and standard punctuations (keep alphanumerics and basic address symbols)
    text = re.sub(r'[^\w\s\-\,\.]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def normalize_phone(phone, strip_country=True):
    if not phone:
        return ""
    # Strip all non-digit characters
    digits = "".join(filter(str.isdigit, str(phone)))
    if strip_country and len(digits) > 10:
        # standard 10 digit suffix for USA/many countries, adjustment if needed
        return digits[-10:]
    return digits

def normalize_address(address, active=True):
    if not address or not active:
        return normalize_text(address)
    
    addr = normalize_text(address)
    # Standard abbreviations
    replacements = {
        r'\bstreet\b': 'st',
        r'\broad\b': 'rd',
        r'\bavenue\b': 'ave',
        r'\bboulevard\b': 'blvd',
        r'\bdrive\b': 'dr',
        r'\bcourt\b': 'ct',
        r'\blane\b': 'ln',
        r'\bhighway\b': 'hwy',
        r'\bapartment\b': 'apt',
        r'\bsuite\b': 'ste',
        r'\bpost office box\b': 'po box',
        r'\bp\.?o\.?\s*box\b': 'po box'
    }
    for pattern, replacement in replacements.items():
        addr = re.sub(pattern, replacement, addr)
    return addr

# Exact hash generation
def generate_record_hash(norm_name, norm_email, norm_phone, norm_address):
    # Combine key fields using delimiter to avoid collision
    combined = f"{norm_name}|{norm_email}|{norm_phone}|{norm_address}"
    # Use simple Python hash or a stable checksum
    # Since built-in hash() is salted per-session, we write a stable DJB2-like hash or simple calculation
    h = 5381
    for char in combined:
        h = ((h << 5) + h) + ord(char)
    return str(h & 0xFFFFFFFF)

# Jaro-Winkler Distance Implementation
def jaro_distance(s1, s2):
    if s1 == s2:
        return 1.0
    
    len1 = len(s1)
    len2 = len(s2)
    
    if len1 == 0 or len2 == 0:
        return 0.0
        
    max_dist = (max(len1, len2) // 2) - 1
    if max_dist < 0:
        max_dist = 0
        
    match = 0
    hash_s1 = [0] * len1
    hash_s2 = [0] * len2
    
    for i in range(len1):
        start = max(0, i - max_dist)
        end = min(len2, i + max_dist + 1)
        for j in range(start, end):
            if s1[i] == s2[j] and hash_s2[j] == 0:
                hash_s1[i] = 1
                hash_s2[j] = 1
                match += 1
                break
                
    if match == 0:
        return 0.0
        
    t = 0
    point = 0
    for i in range(len1):
        if hash_s1[i]:
            while hash_s2[point] == 0:
                point += 1
            if s1[i] != s2[point]:
                t += 1
            point += 1
            
    t = t / 2
    return (match / len1 + match / len2 + (match - t) / match) / 3.0

def jaro_winkler_distance(s1, s2, p=0.1):
    j_dist = jaro_distance(s1, s2)
    if j_dist > 0.7:
        prefix = 0
        for i in range(min(len(s1), len(s2))):
            if s1[i] == s2[i]:
                prefix += 1
            else:
                break
            if prefix == 4:
                break
        return j_dist + prefix * p * (1.0 - j_dist)
    return j_dist

# Cosine Similarity on word frequencies
def get_cosine_similarity(text1, text2):
    if not text1 or not text2:
        return 0.0
    
    words = re.compile(r'\w+')
    
    def text_to_vector(text):
        vec = {}
        for word in words.findall(text.lower()):
            vec[word] = vec.get(word, 0) + 1
        return vec
        
    vec1 = text_to_vector(text1)
    vec2 = text_to_vector(text2)
    
    intersection = set(vec1.keys()) & set(vec2.keys())
    numerator = sum([vec1[x] * vec2[x] for x in intersection])
    
    sum1 = sum([vec1[x]**2 for x in vec1.keys()])
    sum2 = sum([vec2[x]**2 for x in vec2.keys()])
    denominator = math.sqrt(sum1) * math.sqrt(sum2)
    
    if not denominator:
        return 0.0
    else:
        return float(numerator) / denominator

# --- CORE INGESTION & CLASSIFICATION ENGINE ---

def evaluate_entry(entry, settings, db_records):
    # 1. Normalization
    norm_name = normalize_text(entry.get("name", ""))
    norm_email = normalize_text(entry.get("email", ""))
    norm_phone = normalize_phone(entry.get("phone", ""), settings.get("strip_phone_country", True))
    norm_address = normalize_address(entry.get("address", ""), settings.get("standardize_address", True))
    norm_notes = normalize_text(entry.get("notes", ""))
    
    # 2. Exact Match Hashing
    entry_hash = generate_record_hash(norm_name, norm_email, norm_phone, norm_address)
    
    trace = {
        "normalization": {
            "name": {"original": entry.get("name", ""), "normalized": norm_name},
            "email": {"original": entry.get("email", ""), "normalized": norm_email},
            "phone": {"original": entry.get("phone", ""), "normalized": norm_phone},
            "address": {"original": entry.get("address", ""), "normalized": norm_address},
            "hash": entry_hash
        },
        "exact_match": False,
        "fuzzy_matches": [],
        "rules_applied": []
    }
    
    # Check for exact matches
    for existing in db_records:
        if existing.get("hash") == entry_hash:
            trace["exact_match"] = True
            return {
                "status": "DUPLICATE",
                "reason": "Exact hash match in database.",
                "matching_id": existing.get("id"),
                "matching_entry": existing,
                "scores": {"name": 1.0, "email": 1.0, "phone": 1.0, "address": 1.0},
                "trace": trace
            }
    
    # 3. Fuzzy & Semantic similarity checks
    best_match = None
    best_avg_score = -1
    best_scores = {}
    
    jw_threshold = settings.get("jw_threshold", 0.85)
    cosine_threshold = settings.get("cosine_threshold", 0.75)
    strictness = settings.get("strictness", "balanced")
    
    for existing in db_records:
        ex_norm = existing.get("normalized", {})
        
        # Calculate scores
        name_sim = jaro_winkler_distance(norm_name, ex_norm.get("name", "")) if norm_name and ex_norm.get("name") else 0.0
        email_sim = jaro_winkler_distance(norm_email, ex_norm.get("email", "")) if norm_email and ex_norm.get("email") else 0.0
        
        # Phone: if either is missing, it's 0. If they match exactly (since phone is numeric), it's 1.0, otherwise Jaro
        phone_sim = 1.0 if norm_phone and ex_norm.get("phone") and norm_phone == ex_norm.get("phone") else (
            jaro_winkler_distance(norm_phone, ex_norm.get("phone", "")) if norm_phone and ex_norm.get("phone") else 0.0
        )
        
        address_sim = get_cosine_similarity(norm_address, ex_norm.get("address", "")) if norm_address and ex_norm.get("address") else 0.0
        
        # Average weight based on available fields
        active_fields = 0
        total_score = 0.0
        
        if norm_name:
            active_fields += 1.5 # Weight name higher
            total_score += name_sim * 1.5
        if norm_email:
            active_fields += 1.2
            total_score += email_sim * 1.2
        if norm_phone:
            active_fields += 1.2
            total_score += phone_sim * 1.2
        if norm_address:
            active_fields += 1.0
            total_score += address_sim * 1.0
            
        avg_score = (total_score / active_fields) if active_fields > 0 else 0.0
        
        scores = {
            "name": name_sim,
            "email": email_sim,
            "phone": phone_sim,
            "address": address_sim,
            "average": avg_score
        }
        
        if avg_score > 0.4:
            trace["fuzzy_matches"].append({
                "id": existing.get("id"),
                "name": existing.get("name"),
                "scores": scores
            })
            
        if avg_score > best_avg_score:
            best_avg_score = avg_score
            best_match = existing
            best_scores = scores
            
    # Sort fuzzy matches for the trace view
    trace["fuzzy_matches"].sort(key=lambda x: x["scores"]["average"], reverse=True)
    trace["fuzzy_matches"] = trace["fuzzy_matches"][:3] # Keep top 3
    
    # 4. Apply False Positive and Decision Rules
    if not best_match or best_avg_score < 0.4:
        return {
            "status": "UNIQUE",
            "reason": "No similar records found in the database.",
            "trace": trace
        }
        
    status = "UNIQUE"
    reason = "Below critical similarity thresholds."
    
    # Rule Evaluation
    rules = []
    
    # Extract details for readability
    name_score = best_scores["name"]
    email_score = best_scores["email"]
    phone_score = best_scores["phone"]
    addr_score = best_scores["address"]
    
    # Rule: Same Name, Same Email/Phone -> HIGH DUPLICATE
    if name_score >= jw_threshold and (email_score >= 0.95 or phone_score >= 0.95):
        status = "DUPLICATE"
        reason = "Automated Reject: Name matches and contact information is verified duplicate."
        rules.append("Rule: High Name and matching contact details.")
        
    # Rule: Different Name, Same Email/Phone -> CONFLICT (manual review)
    elif name_score < 0.80 and (email_score >= 0.98 or phone_score >= 0.98) and (norm_email or norm_phone):
        status = "CONFLICT"
        reason = "Requires Review: Shared contact details (phone/email) but name is entirely different (potential family member or data conflict)."
        rules.append("Rule: Different names sharing verified contact.")
        
    # Rule: Same Name, Different Email AND Phone -> FALSE POSITIVE (Auto-approved as Unique)
    elif name_score >= jw_threshold and (email_score < 0.85 and phone_score < 0.85) and (norm_email or norm_phone):
        status = "UNIQUE"
        reason = "Automated Approve (False Positive Avoided): Similar name, but verified unique contact details (different individuals with the same name)."
        rules.append("Rule: Identical names but distinct contact details (False Positive classification).")

        
    # Rule: Borderline similarity (Name similarity is high and address or other detail matches partially)
    elif name_score >= 0.75 and (addr_score >= cosine_threshold or email_score >= 0.70 or phone_score >= 0.70):
        # Depending on strictness settings:
        if strictness == "strict":
            status = "CONFLICT"
            reason = "Requires Review: Strict policy requires manual review for borderline similarities."
        elif strictness == "balanced":
            if name_score >= 0.88:
                status = "DUPLICATE"
                reason = "Automated Reject: High name similarity combined with matching secondary fields."
            else:
                status = "CONFLICT"
                reason = "Requires Review: Moderate similarity across multiple fields."
        else: # lenient
            status = "UNIQUE"
            reason = "Automated Approve: Lenient settings auto-approve borderline matches."
        rules.append(f"Rule: Borderline overlap under {strictness} strictness.")
        
    # Rule: Identical Name & Address but missing or minor contact differences
    elif name_score >= jw_threshold and addr_score >= cosine_threshold:
        status = "DUPLICATE"
        reason = "Automated Reject: High name and address match (likely same person, different contact info formats)."
        rules.append("Rule: Matching Name and Physical Address.")

    trace["rules_applied"] = rules
    
    return {
        "status": status,
        "reason": reason,
        "matching_id": best_match.get("id"),
        "matching_entry": best_match,
        "scores": best_scores,
        "trace": trace
    }

# --- HTTP HANDLER ---

class DedupRequestHandler(BaseHTTPRequestHandler):
    
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()
        
    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()
        
    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path
        
        # --- API ENDPOINTS ---
        if path == "/api/stats":
            stats = load_json(STATS_FILE, {})
            db = load_json(DB_FILE, [])
            stats["unique_records"] = len(db)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(stats).encode("utf-8"))
            return
            
        elif path == "/api/records":
            db = load_json(DB_FILE, [])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            # return newest first
            self.wfile.write(json.dumps(list(reversed(db))).encode("utf-8"))
            return
            
        elif path == "/api/queue":
            queue = load_json(QUEUE_FILE, [])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(queue).encode("utf-8"))
            return
            
        elif path == "/api/settings":
            settings = load_json(SETTINGS_FILE, DEFAULT_SETTINGS)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(settings).encode("utf-8"))
            return
            
        # --- STATIC FILE SERVING ---
        else:
            if path == "/":
                file_path = os.path.join(PUBLIC_DIR, "index.html")
            else:
                # Strip leading slash and match
                rel_path = path.lstrip("/")
                file_path = os.path.join(PUBLIC_DIR, rel_path)
                
            # Basic security check to stay in public directory
            normalized_file_path = os.path.abspath(file_path)
            if not normalized_file_path.startswith(PUBLIC_DIR):
                self.send_error(403, "Access Forbidden")
                return
                
            if os.path.exists(file_path) and os.path.isfile(file_path):
                # Determine mime type
                mime = "text/html"
                if file_path.endswith(".css"):
                    mime = "text/css"
                elif file_path.endswith(".js"):
                    mime = "application/javascript"
                elif file_path.endswith(".json"):
                    mime = "application/json"
                elif file_path.endswith(".png"):
                    mime = "image/png"
                    
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.end_headers()
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                # If not found, send index.html for SPA router-like behavior or a standard 404
                index_path = os.path.join(PUBLIC_DIR, "index.html")
                if os.path.exists(index_path):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    with open(index_path, "rb") as f:
                        self.wfile.write(f.read())
                else:
                    self.send_error(404, "File Not Found")

    def do_POST(self):
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path
        
        # Read body
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length).decode('utf-8')
        
        try:
            body = json.loads(post_data) if post_data else {}
        except Exception:
            self.send_error(400, "Invalid JSON data")
            return
            
        if path == "/api/ingest":
            # Ingestion payload
            db = load_json(DB_FILE, [])
            queue = load_json(QUEUE_FILE, [])
            stats = load_json(STATS_FILE, {})
            settings = load_json(SETTINGS_FILE, DEFAULT_SETTINGS)
            
            # dry_run option doesn't save to db or queue
            dry_run = body.get("dry_run", False)
            
            evaluation = evaluate_entry(body, settings, db)
            
            status = evaluation["status"]
            reason = evaluation["reason"]
            
            result = {
                "status": status,
                "reason": reason,
                "scores": evaluation.get("scores"),
                "matching_entry": evaluation.get("matching_entry"),
                "trace": evaluation.get("trace")
            }
            
            if not dry_run:
                # Approximate storage size of entry
                entry_size = len(json.dumps(body))
                
                if status == "UNIQUE":
                    # Save to DB
                    new_id = str(uuid.uuid4())
                    norm_data = evaluation["trace"]["normalization"]
                    record = {
                        "id": new_id,
                        "name": body.get("name", "").strip(),
                        "email": body.get("email", "").strip(),
                        "phone": body.get("phone", "").strip(),
                        "address": body.get("address", "").strip(),
                        "notes": body.get("notes", "").strip(),
                        "normalized": {
                            "name": norm_data["name"]["normalized"],
                            "email": norm_data["email"]["normalized"],
                            "phone": norm_data["phone"]["normalized"],
                            "address": norm_data["address"]["normalized"]
                        },
                        "hash": norm_data["hash"],
                        "timestamp": datetime.now().isoformat(),
                        "source": "auto"
                    }
                    
                    # Check if there's rules classifying it as a false-positive saved
                    if len(evaluation["trace"]["rules_applied"]) > 0 and "False Positive" in evaluation["trace"]["rules_applied"][0]:
                        stats["false_positives_saved"] += 1
                        record["false_positive_marker"] = True
                        
                    db.append(record)
                    save_json(DB_FILE, db)
                    
                elif status == "DUPLICATE":
                    stats["blocked_duplicates"] += 1
                    stats["storage_saved_bytes"] += entry_size
                    
                elif status == "CONFLICT":
                    # Add to review queue
                    conflict_id = str(uuid.uuid4())
                    conflict_item = {
                        "id": conflict_id,
                        "entry": body,
                        "matching_entry": evaluation["matching_entry"],
                        "scores": evaluation["scores"],
                        "reason": reason,
                        "timestamp": datetime.now().isoformat()
                    }
                    queue.append(conflict_item)
                    save_json(QUEUE_FILE, queue)
                    stats["manual_reviews"] += 1
                    
                save_json(STATS_FILE, stats)
                
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode("utf-8"))
            return
            
        elif path == "/api/resolve":
            # Resolve conflict
            conflict_id = body.get("id")
            action = body.get("action") # "approve" or "reject"
            
            queue = load_json(QUEUE_FILE, [])
            db = load_json(DB_FILE, [])
            stats = load_json(STATS_FILE, {})
            settings = load_json(SETTINGS_FILE, DEFAULT_SETTINGS)
            
            # Find in queue
            item = next((x for x in queue if x["id"] == conflict_id), None)
            if not item:
                self.send_error(404, "Conflict ID not found in review queue")
                return
                
            # Remove from queue
            queue = [x for x in queue if x["id"] != conflict_id]
            save_json(QUEUE_FILE, queue)
            
            entry = item["entry"]
            entry_size = len(json.dumps(entry))
            
            if action == "approve":
                # Save as verified unique
                norm_name = normalize_text(entry.get("name", ""))
                norm_email = normalize_text(entry.get("email", ""))
                norm_phone = normalize_phone(entry.get("phone", ""), settings.get("strip_phone_country", True))
                norm_address = normalize_address(entry.get("address", ""), settings.get("standardize_address", True))
                entry_hash = generate_record_hash(norm_name, norm_email, norm_phone, norm_address)
                
                record = {
                    "id": str(uuid.uuid4()),
                    "name": entry.get("name", "").strip(),
                    "email": entry.get("email", "").strip(),
                    "phone": entry.get("phone", "").strip(),
                    "address": entry.get("address", "").strip(),
                    "notes": entry.get("notes", "").strip(),
                    "normalized": {
                        "name": norm_name,
                        "email": norm_email,
                        "phone": norm_phone,
                        "address": norm_address
                    },
                    "hash": entry_hash,
                    "timestamp": datetime.now().isoformat(),
                    "source": "manual"
                }
                db.append(record)
                save_json(DB_FILE, db)
                stats["false_positives_saved"] += 1 # Resolving conflict manually acts as checking false positive
            else:
                # Rejected as duplicate
                stats["blocked_duplicates"] += 1
                stats["storage_saved_bytes"] += entry_size
                
            save_json(STATS_FILE, stats)
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True}).encode("utf-8"))
            return
            
        elif path == "/api/settings":
            # Save settings
            save_json(SETTINGS_FILE, body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True}).encode("utf-8"))
            return
            
        elif path == "/api/clear":
            # Reset DB for testing
            save_json(DB_FILE, [])
            save_json(QUEUE_FILE, [])
            save_json(STATS_FILE, {
                "blocked_duplicates": 0,
                "false_positives_saved": 0,
                "manual_reviews": 0,
                "storage_saved_bytes": 0
            })
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"success": True}).encode("utf-8"))
            return
            
        else:
            self.send_error(404, "Endpoint Not Found")

def run_server(port=8000):
    initialize_files()
    server_address = ('', port)
    httpd = HTTPServer(server_address, DedupRequestHandler)
    print(f"Data Redundancy Removal System Server started on port {port}...")
    print(f"To access the interface, open http://localhost:{port}/ in your web browser.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == "__main__":
    import sys
    port = 8000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run_server(port)
