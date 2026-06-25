import re
import spacy
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from transformers import pipeline

print("🧠 Loading AI Models into memory...")

sample_rate = 16000
whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
nlp = spacy.load("en_core_web_sm")
classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

BUDGET_CATEGORIES = ["food", "groceries", "fuel", "entertainment", "miscellaneous"]

def record_audio_stream(stop_event, output_array_list):
   
    try:
        # FORCE TARGET DEVICE 2 (Your physical Intel Smart Sound Hardware Array)
        target_device_idx = 2 
        
        device_info = sd.query_devices(target_device_idx, 'input')
        native_samplerate = int(device_info['default_samplerate'])
        block_allocation_size = 1024
        
        print(f"🎙️ [HARDWARE] Activating hardware bridge on Device #{target_device_idx}: {device_info['name']}")
        
        # Enforce recording channel directly on your real hardware device layer
        with sd.InputStream(samplerate=native_samplerate, channels=1, dtype="float32", 
                            blocksize=block_allocation_size, device=target_device_idx) as stream:
            while not stop_event.is_set():
                chunk, overflowed = stream.read(block_allocation_size)
                if not overflowed:
                    output_array_list.append(chunk.copy())
        return native_samplerate
    except Exception as e:
        print(f"❌ Microphone Stream Failure: {e}")
        return sample_rate
    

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

            clause_doc = nlp(clause)
            context_tokens = [token.text for token in clause_doc if token.pos_ in ["NOUN", "PROPN", "VERB"] and not token.like_num]
            enriched_context = " ".join(context_tokens)
            
            if not enriched_context:
                enriched_context = clause

            formal_sentence_prompt = f"This business statement and transaction is explicitly about: {enriched_context}."
            classification = classifier(formal_sentence_prompt, BUDGET_CATEGORIES)
            predicted_category = classification['labels'][0].capitalize()
            confidence = float(classification['scores'][0])
            
            extracted_records.append({
                "amount": amount,
                "vendor": vendor,
                "category": predicted_category,
                "confidence": confidence
            })
            
    return extracted_records


def process_audio_payload(audio_chunks):
    if not audio_chunks or len(audio_chunks) < 5:
        return {"error": "Audio track too brief. Please speak closer into your microphone."}
        
    # Combine chunks into one raw array
    raw_audio = np.concatenate(audio_chunks, axis=0).ravel()
    
    # 🕵️‍♂️ Check physical amplitude sanity
    max_amplitude = float(np.max(np.abs(raw_audio)))
    print(f"\n🔊 [DEBUG] Audio Amplitude: {max_amplitude:.4f}")
    if max_amplitude < 0.001:
        return {"error": "Microphone hardware stream captured, but signal is completely silent."}
    
    # 🛠️ HARDWARE RESAMPLING BRIDGE (From Native Audio Array down to Whisper 16kHz)
    # We figure out the scale ratio between your hardware rate and Whisper's target rate
    try:
        default_input_idx = 2  # Your fixed hardware index
        device_info = sd.query_devices(default_input_idx, 'input')
        native_rate = int(device_info['default_samplerate'])
    except:
        native_rate = 44100  # Fallback guess if hardware queries fail
        
    if native_rate != 16000:
        print(f"🔄 Resampling audio array layout from {native_rate}Hz down to 16000Hz...")
        # Use numpy interpolation to mathematically stretch/compress the wave cleanly
        duration = len(raw_audio) / native_rate
        num_target_samples = int(duration * 16000)
        final_audio = np.interp(
            np.linspace(0, len(raw_audio) - 1, num_target_samples),
            np.arange(len(raw_audio)),
            raw_audio
        ).astype(np.float32)
    else:
        final_audio = raw_audio

    print("⚙️ Running Whisper Speech-to-Text translation...")
    segments, info = whisper_model.transcribe(
        final_audio, # <--- Pass the beautifully cleaned 16kHz audio here!
        beam_size=5,
        initial_prompt="Personal finance tracking ledger items. Specific keywords: fuel, gas, groceries, dining, coffee, paid at a local place called."
    )
    transcription = "".join([segment.text for segment in segments]).strip()
    
    print(f"📝 [DEBUG] Whisper Transcribed: \"{transcription}\"")
    
    if not transcription:
        return {"error": "Whisper finished processing but returned an empty string output."}
        
    print("🧠 Running NLP parsing and regular expression tokenization...")
    parsed_records = process_text_nlp(transcription)
    
    print(f"📊 [DEBUG] Extracted Records Array: {parsed_records}")
    
    if not parsed_records:
        return {"error": f"Transcribed context ('{transcription}'), but failed identifying numerical price values."}
        
    return {
        "transcription": transcription,
        "records": parsed_records
    }