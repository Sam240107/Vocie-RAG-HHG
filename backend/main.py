import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from backend.harness import harness
from backend.vector_store import vector_store
from backend.config import settings

app = FastAPI(title="Voice RAG Production Engine - HH Goa 2026")

@app.on_event("startup")
def startup_event():
    init_docs = [
        {"chunk_id": "init_1", "text": "MSMARCO Context: The capital of India was officially relocated from Calcutta to Delhi in 1911."},
        {"chunk_id": "init_2", "text": "MSMARCO Context: Retrieval-augmented generation minimizes model hallucinations by anchoring generation to local database contexts."},
        {"chunk_id": "init_3", "text": "MSMARCO Context: Sarvam speech models provide low-latency processing pipelines tailored for Indian language environments."}
    ]
    init_embeddings = np.random.randn(len(init_docs), settings.VECTOR_DIMENSION).astype('float32')
    vector_store.add_documents(init_docs, init_embeddings)
    print("Vector database pre-loaded successfully in memory.")

@app.post("/api/process-voice")
async def process_voice_endpoint(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    pipeline_output = harness.execute_pipeline(audio_bytes)
    return pipeline_output

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    return HTML_DASHBOARD_TEMPLATE

HTML_DASHBOARD_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Voice RAG Control HUD | HH Goa 2026</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 font-sans min-h-screen flex flex-col items-center justify-center p-6">
    <div class="max-w-3xl w-full bg-slate-900 border border-slate-800 rounded-2xl shadow-2xl p-8 space-y-6">
        <div class="flex justify-between items-center border-b border-slate-800 pb-4">
            <div>
                <h1 class="text-2xl font-bold bg-gradient-to-r from-blue-400 to-indigo-400 bg-clip-text text-transparent">Voice RAG Core Engine</h1>
                <p class="text-xs text-slate-400">HH Goa 2026 Shortlisting Task 2 — Sub-200ms Live HUD</p>
            </div>
            <span id="badge" class="px-3 py-1 text-xs font-semibold rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">System Active</span>
        </div>

        <div class="flex flex-col items-center justify-center py-6 border border-dashed border-slate-800 rounded-xl bg-slate-950/50 space-y-3">
            <button id="rec-btn" onclick="toggleRecording()" class="w-20 h-20 rounded-full bg-blue-600 hover:bg-blue-500 transition flex items-center justify-center shadow-lg shadow-blue-600/30 text-white text-2xl">
                🎤
            </button>
            <p id="instruction" class="text-xs text-slate-400">Click to record voice query</p>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div class="bg-slate-950 p-4 rounded-xl border border-slate-800">
                <h2 class="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-1">Transcript</h2>
                <p id="transcript" class="text-sm text-slate-300 italic">Waiting for input...</p>
            </div>
            <div class="bg-slate-950 p-4 rounded-xl border border-slate-800">
                <h2 class="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-1">Pipeline Latency</h2>
                <div class="flex items-baseline space-x-1">
                    <span id="latency" class="text-3xl font-black text-blue-400">0.00</span>
                    <span class="text-xs text-slate-400">ms</span>
                </div>
            </div>
        </div>

        <div class="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-1">
            <h2 class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Engine Output & Guardrail Status</h2>
            <div id="output" class="text-sm font-mono text-slate-300">System initialized and standing by.</div>
        </div>
    </div>

    <script>
        let rec, chunks = [], isRec = false;
        async function toggleRecording() {
            const btn = document.getElementById('rec-btn');
            const inst = document.getElementById('instruction');
            if(!isRec) {
                chunks = [];
                const stream = await navigator.mediaDevices.getUserMedia({audio:true});
                rec = new MediaRecorder(stream);
                rec.ondataavailable = e => chunks.push(e.data);
                rec.onstop = async () => {
                    const blob = new Blob(chunks, {type:'audio/wav'});
                    const fd = new FormData(); fd.append("file", blob, "audio.wav");
                    const res = await fetch('/api/process-voice', {method:'POST', body:fd});
                    const data = await res.json();
                    document.getElementById('transcript').textContent = `\\"${data.transcript}\\"`;
                    document.getElementById('latency').textContent = data.total_latency_ms;
                    document.getElementById('output').innerHTML = `<strong>Answer:</strong> ${data.answer}<br><span class='text-xs text-amber-400'>Guardrail: ${data.guardrail_status}</span>`;
                    inst.textContent = "Click to record voice query";
                };
                rec.start(); isRec = true;
                btn.className = "w-20 h-20 rounded-full bg-rose-600 transition flex items-center justify-center shadow-lg shadow-rose-600/30 text-white text-2xl";
                inst.textContent = "Recording... Click again to evaluate.";
            } else {
                rec.stop(); isRec = false;
                btn.className = "w-20 h-20 rounded-full bg-blue-600 transition flex items-center justify-center shadow-lg shadow-blue-600/30 text-white text-2xl";
                inst.textContent = "Processing pipeline...";
            }
        }
    </script>
</body>
</html>
"""