import threading
import datetime
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from pkg_resources import require
from pymongo import MongoClient
import nlp_engine

app = Flask(__name__)
CORS(app)

require('dotenv').config()  # Load environment variables from .env file

# --- HARDENED MONGODB INITIALIZATION ---
#MONGO_URI = process.env.MONGO_URI  
MONGO_URI = "YOUR_MONGODB_ATLAS"
use_local_fallback = False
collection = None

if "YOUR_MONGODB_ATLAS" in MONGO_URI or not MONGO_URI.startswith("mongodb"):
    print("⚠️ WARNING: MongoDB URI string placeholder detected. Switching application to Local memory mode.")
    use_local_fallback = True
else:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command('ping')
        db = client["VoiceLedgerDB"]
        collection = db["transactions"]
        print("🔌 Successfully synced to cloud MongoDB Atlas cluster layer!")
    except Exception as e:
        print(f"❌ Connection failed: {e}. Defaulting to volatile emergency local memory array store.")
        use_local_fallback = True

LOCAL_MEMORY_DB = []

# Global Thread Controls
recording_stop_event = threading.Event()
active_audio_chunks = []  # This list will be passed by reference
is_system_recording = False

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status", methods=["GET"])
def server_status():
    mode = "Cloud MongoDB" if not use_local_fallback else "Local Session Memory Only"
    return jsonify({"status": "online", "recording": is_system_recording, "storage_mode": mode})

@app.route("/api/history", methods=["GET"])
def get_transaction_history():
    try:
        if use_local_fallback:
            return jsonify(LOCAL_MEMORY_DB), 200
            
        records = list(collection.find().sort("timestamp", -1).limit(50))
        for r in records:
            r["_id"] = str(r["_id"])
        return jsonify(records), 200
    except Exception as e:
        print(f"Database error caught: {e}")
        return jsonify(LOCAL_MEMORY_DB), 200

@app.route("/api/start-record", methods=["POST"])
def start_hardware_recording():
    global is_system_recording, active_audio_chunks, recording_stop_event
    if is_system_recording:
        return jsonify({"error": "Recording is already active"}), 400
        
    active_audio_chunks.clear()  # Empty out past iterations clean
    recording_stop_event.clear()
    is_system_recording = True
    
    # CRITICAL: We pass active_audio_chunks directly into the execution arguments
    record_thread = threading.Thread(
        target=nlp_engine.record_audio_stream,
        args=(recording_stop_event, active_audio_chunks)
    )
    record_thread.start()
    return jsonify({"status": "recording_started"}), 200

@app.route("/api/stop-record", methods=["POST"])
def stop_hardware_recording():
    global is_system_recording, active_audio_chunks, recording_stop_event
    if not is_system_recording:
        return jsonify({"error": "No recording is currently active"}), 400
        
    recording_stop_event.set()
    is_system_recording = False
    
    # Debug statement to ensure numbers are inflating
    print(f"⚙️ Stop received! Chunks captured in memory list: {len(active_audio_chunks)}")
    
    ai_results = nlp_engine.process_audio_payload(active_audio_chunks)
    
    if "error" in ai_results:
        return jsonify({
            "transcription": "", 
            "new_records": [], 
            "warning": ai_results["error"]
        }), 200
        
    records_saved = []
    
    for item in ai_results["records"]:
        transaction_doc = {
            "transcription": ai_results["transcription"],
            "amount": item["amount"],
            "vendor": item["vendor"],
            "category": item["category"],
            "confidence": item["confidence"],
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
        
        if use_local_fallback:
            transaction_doc["_id"] = f"local_{len(LOCAL_MEMORY_DB) + 1}"
            LOCAL_MEMORY_DB.insert(0, transaction_doc)
        else:
            inserted_id = collection.insert_one(transaction_doc).inserted_id
            transaction_doc["_id"] = str(inserted_id)
            
        records_saved.append(transaction_doc)
        
    return jsonify({
        "transcription": ai_results["transcription"],
        "new_records": records_saved
    }), 200

if __name__ == "__main__":
    try:
        app.run(host="127.0.0.1", port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n👋 Ledger Server shutting down cleanly...")
        import os
        os._exit(0)