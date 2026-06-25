import sounddevice as sd
import numpy as np
import threading
import re
import spacy
from faster_whisper import WhisperModel
from transformers import pipeline

# --- 1. INITIALIZATION & MODEL LOADING ---
print("🧠 Loading AI Models into memory (this may take a moment)...")

# Audio Conf
sample_rate = 16000
audio_chunks = []
is_recording = True

# Whisper Speech-to-Text Engine
whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")

# spaCy Entity Extractor (For Vendor/Organization Names)
nlp = spacy.load("en_core_web_sm")

# Hugging Face Zero-Shot Classifier (For Dynamic Categorization)
# We use a highly optimized, lightweight DistilBERT pipeline for speed on local CPUs
classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

# Define your exact budget categories here
BUDGET_CATEGORIES = ["food", "groceries", "fuel", "entertainment", "miscellaneous"]


# --- 2. NLP EXTRACTION LAYER ---
def process_text_nlp(text):
    text_lower = text.lower()
    doc = nlp(text)
    
    detected_vendors = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    clauses = re.split(r'\band\b|,\s*|\bthen\b', text_lower)
    extracted_records = []
    vendor_idx = 0
    
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
            
        amount_match = re.search(r'\d+(?:\.\d+)?', clause)
        
        if amount_match:
            amount = float(amount_match.group())
            vendor = "Unknown Vendor"
            
            # Vendor Mapping
            if vendor_idx < len(detected_vendors):
                vendor = detected_vendors[vendor_idx].title()
                vendor_idx += 1
            else:
                pattern_match = re.search(r'(?:called|at|from|to)\s+([a-z0-9\'\s]+?)(?:\s+for|\s+and|\s+then|\s+a\b|$)', clause)
                if pattern_match:
                    vendor = pattern_match.group(1).strip().title()
                else:
                    clause_doc = nlp(clause)
                    nouns = [token.text for token in clause_doc if token.pos_ in ["NOUN", "PROPN"] and not token.like_num]
                    vendor = f"{nouns[0].title()} Purchase" if nouns else "General Expense"

            # --- THE FIX: NATURAL LANGUAGE TEMPLATE PROMPTING ---
            clause_doc = nlp(clause)
            context_tokens = [token.text for token in clause_doc if token.pos_ in ["NOUN", "PROPN", "VERB"] and not token.like_num]
            enriched_context = " ".join(context_tokens)
            
            # Wrap the keywords into a highly formal sentence structure for the AI
            formal_sentence_prompt = f"This business statement and transaction is explicitly about: {enriched_context}."

            # Pass the structured sentence to the classifier
            classification = classifier(formal_sentence_prompt, BUDGET_CATEGORIES)
            predicted_category = classification['labels'][0].capitalize()
            confidence = classification['scores'][0]
            
            extracted_records.append({
                "amount": amount,
                "vendor": vendor,
                "category": predicted_category,
                "confidence": confidence
            })
            
    return extracted_records


# --- 3. MICROPHONE AUDIO STREAM LOOP ---
def record_loop():
    global audio_chunks, is_recording
    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", device=2) as stream:
        while is_recording:
            chunk, _ = stream.read(1024)
            audio_chunks.append(chunk.copy())


# --- 4. MAIN ENGINE EXECUTION ---
if __name__ == "__main__":
    print("Press ENTER to stop recording...")
    print("-" * 60)

    record_thread = threading.Thread(target=record_loop)
    record_thread.start()

    input()  # Halts execution until user presses enter key

    is_recording = False
    record_thread.join()

    print("\n⚙️ Processing audio stream and running NLP layers...")

    if len(audio_chunks) > 0:
        final_audio = np.concatenate(audio_chunks, axis=0).ravel()
        
        # Phase 1: Transcribe the spoken audio using Faster-Whisper
       # Injected predictive terminology prevents "fuel" from becoming "a few"
        segments, info = whisper_model.transcribe(
            final_audio, 
            beam_size=5,
            initial_prompt="Personal finance tracking ledger items. Specific keywords: fuel, gas, groceries, dining, coffee, paid at a local place called."
        )
        transcription = "".join([segment.text for segment in segments]).strip()
        
        print(f"\n📝 Raw Transcription: \"{transcription}\"")
        print("=" * 65)
        
        # Phase 2: Run the analytical NLP Intelligence layer
        parsed_ledger = process_text_nlp(transcription)
        
        if parsed_ledger:
            print("📊 Cleaned Ledger Logs:")
            for idx, item in enumerate(parsed_ledger, 1):
                print(f"  Item #{idx}:")
                print(f"    💰 Amount:   ${item['amount']:.2f}")
                print(f"    🏪 Vendor:   {item['vendor']}")
                print(f"    📁 Category: {item['category']} (AI Confidence: {item['confidence']*100:.1f}%)")
                print("-" * 45)
        else:
            print("⚠️ Transcription successful, but no pricing numbers were detected.")
        print("=" * 65)
    else:
        print("❌ Error: Audio capture interface received no data frames.")