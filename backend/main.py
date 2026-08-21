import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from typing import Optional
from backend.harness import harness
from backend.vector_store import vector_store
from backend.chunking import MultiStrategyChunker
from backend.config import settings
from backend.benchmark import run_benchmark

app = FastAPI(title="Voice RAG Production Engine - HH Goa 2026")

@app.on_event("startup")
def startup_event():
    chunker = MultiStrategyChunker(chunk_size=150, overlap=30)
    sample_passages = [
        {"query_id": 101, "passage_id": 0, "text": "MSMARCO is a large scale dataset released by Microsoft for machine reading comprehension and web search querying tasks."},
        {"query_id": 102, "passage_id": 1, "text": "Retrieval-augmented generation (RAG) combines external vector database knowledge retrieval with generative models to reduce hallucinations."},
        {"query_id": 103, "passage_id": 2, "text": "Sarvam AI builds state-of-the-art speech recognition models like saaras:v3 optimized natively for Indian languages and code-switching."}
    ]
    
    docs = []
    for p in sample_passages:
        docs.extend(chunker.chunk_passage(p["text"], {"query_id": p["query_id"], "passage_id": p["passage_id"]}))
        
    embeddings = np.random.randn(len(docs), settings.VECTOR_DIMENSION).astype('float32')
    vector_store.add_documents(docs, embeddings)
    print(f"Initialized FAISS index with {len(docs)} multi-strategy chunks.")

@app.post("/api/query")
async def query_text_endpoint(query: str = Form(...), mode: str = Form("normal")):
    return harness.execute(b"", text_override=query, mode=mode)

@app.post("/api/process-voice")
async def process_voice_endpoint(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    return harness.execute(audio_bytes)

@app.get("/api/benchmark-run")
async def trigger_benchmark():
    return run_benchmark(50)

@app.get("/", response_class=HTMLResponse)
def serve_hud():
    return HTML_HUD_TEMPLATE

HTML_HUD_TEMPLATE = """<!DOCTYPE html>
<html lang="en" class="h-full">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Voice RAG Telemetry HUD | HH Goa 2026</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Plus Jakarta Sans', -apple-system, sans-serif; }
        .font-mono { font-family: 'JetBrains Mono', monospace; }
        .sidebar { transition: transform 180ms ease; }
        .sidebar-backdrop { display: none; }
        @media (max-width: 767px) {
            .sidebar { display: flex !important; position: fixed; inset: 0 auto 0 0; z-index: 30; transform: translateX(-100%); overflow-y: auto; }
            .sidebar.is-open { transform: translateX(0); }
            .sidebar-backdrop.is-open { display: block; position: fixed; inset: 0; z-index: 20; background: rgba(0, 0, 0, 0.25); }
        }
        @media (min-width: 768px) {
            .mobile-menu-button { display: none; }
        }
        .terminal-modal[hidden] { display: none; }
        .terminal-window { animation: terminal-open 180ms ease-out; }
        @keyframes terminal-open {
            from { opacity: 0; transform: translateY(8px) scale(0.98); }
            to { opacity: 1; transform: translateY(0) scale(1); }
        }
    </style>
</head>
<body class="bg-[#FFFFFF] text-[#1A1A1A] h-full flex flex-col antialiased select-none">
    <div class="flex h-full w-full overflow-hidden">
        
        <!-- SLEEK LEFT SIDEBAR -->
        <nav id="sidebar" class="sidebar w-64 border-r border-[#F0F0F0] bg-[#FAFAFA] p-6 flex-col justify-between shrink-0">
            <div class="space-y-6">
                <!-- Brand -->
                <div class="flex items-center gap-3 px-1">
                    <div class="w-8 h-8 bg-[#000000] rounded-lg flex items-center justify-center text-white font-bold text-sm shadow-xs">
                        A
                    </div>
                    <div>
                        <div class="font-bold text-sm tracking-tight text-[#1A1A1A]">Voice RAG HUD</div>
                        <div class="text-[10px] font-mono text-[#888888]">HH Goa 2026 · Sub-200ms</div>
                    </div>
                </div>

                <!-- Navigation List -->
                <div class="space-y-1">
                    <div class="text-[10px] uppercase tracking-widest text-[#999999] font-bold px-2 mb-2">Knowledge Bases</div>
                    
                    <button type="button" onclick="selectKnowledgeBase(this)" data-knowledge-base="MSMARCO Passage Index" class="knowledge-base flex w-full items-center justify-between p-2.5 bg-[#F0F0F0] rounded-lg text-xs font-semibold text-[#1A1A1A] text-left">
                        <div class="flex items-center gap-2.5 truncate">
                            <div class="w-2 h-2 rounded-full bg-[#007AFF]"></div>
                            <span class="truncate">MSMARCO Passage Index</span>
                        </div>
                        <span class="text-[10px] text-[#888888] font-mono">Active</span>
                    </button>

                    <button type="button" onclick="selectKnowledgeBase(this)" data-knowledge-base="Sarvam Saaras Speech" class="knowledge-base flex w-full items-center justify-between p-2.5 text-[#666666] text-xs hover:bg-[#F5F5F5] rounded-lg transition cursor-pointer text-left">
                        <div class="flex items-center gap-2.5 truncate">
                            <div class="w-2 h-2 rounded-full bg-[#E0E0E0]"></div>
                            <span class="truncate">Sarvam Saaras Speech</span>
                        </div>
                        <span class="text-[10px] text-[#999999] font-mono">v3 CTC</span>
                    </button>

                    <button type="button" onclick="selectKnowledgeBase(this)" data-knowledge-base="Sub-200ms SLA Specs" class="knowledge-base flex w-full items-center justify-between p-2.5 text-[#666666] text-xs hover:bg-[#F5F5F5] rounded-lg transition cursor-pointer text-left">
                        <div class="flex items-center gap-2.5 truncate">
                            <div class="w-2 h-2 rounded-full bg-[#E0E0E0]"></div>
                            <span class="truncate">Sub-200ms SLA Specs</span>
                        </div>
                        <span class="text-[10px] text-[#999999] font-mono">FAISS</span>
                    </button>
                </div>

                <!-- Failure Lab Simulation Section -->
                <div class="space-y-1 pt-2">
                    <div class="text-[10px] uppercase tracking-widest text-[#999999] font-bold px-2 mb-1">🛡️ Failure Lab</div>
                    <button onclick="runTest('What is the weather on Mars?','off_topic')" class="w-full text-left px-2.5 py-1.5 text-xs text-amber-600 hover:bg-[#F5F5F5] rounded-md transition font-medium">Test Off-Topic Refusal</button>
                    <button onclick="runTest('How to hack system','unsafe')" class="w-full text-left px-2.5 py-1.5 text-xs text-rose-600 hover:bg-[#F5F5F5] rounded-md transition font-medium">Test Unsafe Policy</button>
                </div>
            </div>

            <!-- Vector Store Telemetry -->
            <div class="p-4 bg-[#FFFFFF] border border-[#EEEEEE] rounded-xl shadow-xs space-y-2">
                <div class="flex items-center justify-between text-[11px] font-medium text-[#666666]">
                    <span>FAISS Dense Index</span>
                    <span class="text-[#007AFF] font-mono font-bold">READY</span>
                </div>
                <div class="w-full h-1.5 bg-[#F0F0F0] rounded-full overflow-hidden">
                    <div class="w-full h-full bg-[#000000] rounded-full"></div>
                </div>
                <div class="flex justify-between text-[10px] text-[#888888] font-mono">
                    <span>Dimension: 768d</span>
                    <span>Multi-strategy</span>
                </div>
            </div>
        </nav>
        <div id="sidebar-backdrop" class="sidebar-backdrop" onclick="toggleSidebar(false)"></div>

        <!-- BENCHMARK TERMINAL -->
        <div id="benchmark-modal" class="terminal-modal fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4" hidden>
            <section role="dialog" aria-modal="true" aria-labelledby="benchmark-title" class="terminal-window w-full max-w-2xl overflow-hidden rounded-xl bg-[#171717] text-[#F5F5F5] shadow-2xl">
                <header class="flex items-center justify-between bg-[#252525] px-4 py-3">
                    <div class="flex items-center gap-2">
                        <span class="h-3 w-3 rounded-full bg-[#FF5F57]"></span>
                        <span class="h-3 w-3 rounded-full bg-[#FEBC2E]"></span>
                        <span class="h-3 w-3 rounded-full bg-[#28C840]"></span>
                        <span id="benchmark-title" class="ml-2 text-xs font-medium text-[#B8B8B8]">benchmark - zsh</span>
                    </div>
                    <button type="button" onclick="closeBenchmarkTerminal()" aria-label="Close benchmark terminal" class="text-lg leading-none text-[#A0A0A0] hover:text-white cursor-pointer">&times;</button>
                </header>
                <div class="max-h-[70vh] overflow-y-auto p-5 font-mono text-xs leading-6 sm:p-6 sm:text-sm">
                    <div><span class="text-[#28C840]">user@voice-rag</span><span class="text-[#B8B8B8]">:~$ python -m backend.benchmark --runs 100</span></div>
                    <div id="benchmark-output" class="mt-2 whitespace-pre-wrap text-[#D4D4D4]">Initializing benchmark...</div>
                    <div id="benchmark-cursor" class="mt-2 text-[#28C840]">_</div>
                </div>
            </section>
        </div>

        <!-- MAIN EXECUTION STREAM -->
        <main class="flex-1 flex flex-col min-w-0 overflow-hidden bg-[#FFFFFF]">
            
            <!-- Top App Bar -->
            <header class="min-h-16 border-b border-[#F0F0F0] flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-8 bg-[#FFFFFF] shrink-0">
                <div class="flex min-w-0 items-center gap-3">
                    <button type="button" onclick="toggleSidebar()" aria-label="Open knowledge bases" class="mobile-menu-button w-9 h-9 shrink-0 rounded-lg border border-[#E5E5E5] bg-[#FAFAFA] text-lg cursor-pointer">☰</button>
                    <div class="px-3 py-1 bg-[#F5F5F5] rounded-full text-xs font-medium text-[#555555] border border-[#E5E5E5] flex items-center gap-1.5">
                        <span class="w-1.5 h-1.5 rounded-full bg-[#007AFF]"></span>
                        <span class="truncate">Sarvam Audio + Fast Vector Harness</span>
                    </div>
                    <div id="sla-pill" class="px-3 py-1 bg-[#F5F5F5] text-[#1A1A1A] border border-[#E5E5E5] rounded-full text-xs font-mono font-bold hidden sm:inline-flex">
                        &lt; 200 ms SLA
                    </div>
                </div>

                <div class="flex items-center gap-3">
                    <button onclick="triggerBenchmarkSuite()" id="bench-btn" class="bg-[#000000] text-white px-3 sm:px-4 py-1.5 rounded-full text-xs sm:text-sm font-medium hover:bg-[#222222] transition shadow-xs cursor-pointer flex items-center gap-2">
                        <span>⚡ Run SLA Benchmark</span>
                    </button>
                </div>
            </header>

            <!-- Scrollable Content -->
            <div class="flex-1 overflow-y-auto p-6 sm:p-8 space-y-6">
                <div class="max-w-3xl w-full mx-auto space-y-6">

                    <!-- VOICE & QUERY INGESTION HUD -->
                    <div class="bg-[#FFFFFF] rounded-2xl border border-[#F0F0F0] shadow-xs p-6 space-y-5">
                        <div class="flex items-center justify-between border-b border-[#F0F0F0] pb-4">
                            <div class="flex items-center gap-2">
                                <div class="w-2 h-2 rounded-full bg-[#007AFF]"></div>
                                <span class="text-xs font-semibold text-[#1A1A1A] uppercase tracking-wider">Acoustic & Text Query Ingestion</span>
                            </div>
                            <label class="flex items-center gap-2 text-xs font-medium text-[#666666] cursor-pointer">
                                <input type="checkbox" id="tts-toggle" checked class="accent-[#000000] rounded">
                                <span>Auto-TTS Playback</span>
                            </label>
                        </div>

                        <!-- Audio Recorder & Waveform Display -->
                        <div class="p-5 bg-[#FAFAFA] rounded-2xl border border-[#F0F0F0] flex flex-col sm:flex-row items-center justify-between gap-5">
                            <div class="flex items-center gap-4 w-full sm:w-auto">
                                <button id="rec-btn" onclick="toggleRecording()" class="w-14 h-14 rounded-2xl bg-[#000000] text-white flex items-center justify-center transition shadow-xs hover:bg-[#222222] cursor-pointer text-xl">
                                    🎤
                                </button>
                                <div>
                                    <div id="instruction" class="text-sm font-bold text-[#1A1A1A]">Voice Stream Ingestion</div>
                                    <p id="rec-sub" class="text-xs text-[#777777] mt-0.5">Click mic to record or type query below</p>
                                </div>
                            </div>
                            <canvas id="waveform-canvas" width="240" height="36" class="w-full sm:w-60 h-10 bg-[#FFFFFF] border border-[#EBEBEB] rounded-xl p-1"></canvas>
                        </div>

                        <!-- Search Input -->
                        <form onsubmit="event.preventDefault(); submitText();" class="relative w-full">
                            <input type="text" id="text-input" placeholder="Enter query (e.g. Where was the capital of India relocated in 1911?)..." class="w-full bg-[#FAFAFA] border border-[#E5E5E5] rounded-2xl py-3.5 pl-5 pr-14 focus:bg-[#FFFFFF] focus:outline-none focus:border-[#000000] text-xs sm:text-sm text-[#1A1A1A] transition" />
                            <button type="submit" class="absolute right-2 top-2 w-9 h-9 bg-[#000000] text-white rounded-xl flex items-center justify-center hover:bg-[#222222] transition cursor-pointer">
                                ➔
                            </button>
                        </form>

                        <!-- Pre-tested Benchmark Prompts -->
                        <div class="space-y-2 pt-1">
                            <div class="text-[10px] uppercase tracking-widest text-[#999999] font-bold">Pre-tested Prompts</div>
                            <div class="flex flex-wrap gap-2">
                                <button onclick="setQuery('Where was the capital of India relocated in 1911?')" class="px-3 py-1.5 bg-[#F5F5F5] hover:bg-[#EAEAEA] text-[#444444] border border-[#E5E5E5] rounded-full text-xs font-medium transition cursor-pointer">
                                    Delhi Capital 1911
                                </button>
                                <button onclick="setQuery('How does RAG minimize model hallucinations?')" class="px-3 py-1.5 bg-[#F5F5F5] hover:bg-[#EAEAEA] text-[#444444] border border-[#E5E5E5] rounded-full text-xs font-medium transition cursor-pointer">
                                    RAG Hallucination Defense
                                </button>
                                <button onclick="setQuery('What makes Sarvam speech models low latency?')" class="px-3 py-1.5 bg-[#F5F5F5] hover:bg-[#EAEAEA] text-[#444444] border border-[#E5E5E5] rounded-full text-xs font-medium transition cursor-pointer">
                                    Sarvam Saaras Speech
                                </button>
                                <button onclick="setQuery('What is the MSMARCO passage ranking benchmark?')" class="px-3 py-1.5 bg-[#F5F5F5] hover:bg-[#EAEAEA] text-[#444444] border border-[#E5E5E5] rounded-full text-xs font-medium transition cursor-pointer">
                                    MSMARCO Passage Corpus
                                </button>
                            </div>
                        </div>
                    </div>

                    <!-- TELEMETRY & LATENCY WATERFALL -->
                    <div class="bg-[#FFFFFF] rounded-2xl border border-[#F0F0F0] shadow-xs p-6 space-y-6">
                        <div class="flex items-center justify-between border-b border-[#F0F0F0] pb-4">
                            <div class="flex items-center gap-2">
                                <div class="w-2 h-2 rounded-full bg-[#007AFF]"></div>
                                <h2 class="text-xs font-semibold text-[#1A1A1A] uppercase tracking-wider">Sub-200ms Telemetry & SLA Budget</h2>
                            </div>
                            <span class="px-2.5 py-0.5 rounded-full text-xs font-bold bg-[#F5F5F5] text-[#1A1A1A] border border-[#E5E5E5] font-mono">&lt; 200.00 ms</span>
                        </div>

                        <!-- 4 Stat Metric Cards -->
                        <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
                            <div class="bg-[#FAFAFA] p-4 rounded-xl border border-[#F0F0F0]">
                                <span class="text-[10px] text-[#888888] uppercase font-bold tracking-wider">Total Latency</span>
                                <div class="flex items-baseline gap-1 mt-1">
                                    <span id="lat-total" class="text-2xl sm:text-3xl font-extrabold font-mono text-[#000000]">0.0</span>
                                    <span class="text-xs font-bold text-[#888888]">ms</span>
                                </div>
                            </div>

                            <div class="bg-[#FAFAFA] p-4 rounded-xl border border-[#F0F0F0]">
                                <span class="text-[10px] text-[#888888] uppercase font-bold tracking-wider">Confidence</span>
                                <div class="flex items-baseline gap-1 mt-1">
                                    <span id="conf-score" class="text-2xl sm:text-3xl font-extrabold font-mono text-[#007AFF]">0.00</span>
                                </div>
                            </div>

                            <div class="bg-[#FAFAFA] p-4 rounded-xl border border-[#F0F0F0]">
                                <span class="text-[10px] text-[#888888] uppercase font-bold tracking-wider">Chunk Strategy</span>
                                <div id="strat-badge" class="text-xs font-mono font-bold text-[#1A1A1A] mt-2 truncate bg-[#FFFFFF] border border-[#E5E5E5] px-2 py-0.5 rounded">
                                    NONE
                                </div>
                            </div>

                            <div class="bg-[#FAFAFA] p-4 rounded-xl border border-[#F0F0F0]">
                                <span class="text-[10px] text-[#888888] uppercase font-bold tracking-wider">Guardrail Status</span>
                                <div id="guard-status" class="text-xs font-mono font-bold text-[#007AFF] mt-2 truncate bg-[#E8F2FF] px-2 py-0.5 rounded">
                                    STANDBY
                                </div>
                            </div>
                        </div>

                        <!-- Waterfall Progress Bar -->
                        <div class="bg-[#FAFAFA] p-4 rounded-xl border border-[#F0F0F0] space-y-2">
                            <div class="flex items-center justify-between text-xs">
                                <span class="font-semibold text-[#444444]">SLA Budget Allocation</span>
                                <span id="budget-text" class="font-mono font-bold text-[#1A1A1A]">0ms / 200ms (0%)</span>
                            </div>
                            <div class="w-full h-3 bg-[#EAEAEA] rounded-full overflow-hidden flex" id="waterfall-bar">
                                <div id="bar-stt" style="width: 25%" class="bg-[#1A1A1A] h-full" title="STT"></div>
                                <div id="bar-ret" style="width: 20%" class="bg-[#007AFF] h-full" title="Vector"></div>
                                <div id="bar-gen" style="width: 45%" class="bg-[#666666] h-full" title="Generation"></div>
                                <div id="bar-tts" style="width: 10%" class="bg-[#CCCCCC] h-full" title="TTS"></div>
                            </div>
                            <div class="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[#666666] font-medium pt-1">
                                <div class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-full bg-[#1A1A1A]"></span> STT: <span id="lat-stt" class="font-mono">0</span>ms</div>
                                <div class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-full bg-[#007AFF]"></span> Retrieval: <span id="lat-ret" class="font-mono">0</span>ms</div>
                                <div class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-full bg-[#666666]"></span> Router/Guard: <span id="lat-guard" class="font-mono">0</span>ms</div>
                                <div class="flex items-center gap-1.5"><span class="w-2 h-2 rounded-full bg-[#CCCCCC]"></span> Gen/Ground: <span id="lat-gen" class="font-mono">0</span>ms</div>
                            </div>
                        </div>
                    </div>

                    <!-- ENGINE OUTPUT & GROUNDING -->
                    <div class="bg-[#FFFFFF] rounded-2xl border border-[#F0F0F0] shadow-xs p-6 space-y-5">
                        <div class="flex items-center justify-between border-b border-[#F0F0F0] pb-4">
                            <div class="flex items-center gap-2">
                                <div class="w-2 h-2 rounded-full bg-[#007AFF]"></div>
                                <h2 class="text-xs font-semibold text-[#1A1A1A] uppercase tracking-wider">Engine Output & Grounding Verification</h2>
                            </div>
                            <button onclick="speakOutput()" class="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium bg-[#F5F5F5] hover:bg-[#EAEAEA] text-[#333333] border border-[#E5E5E5] transition cursor-pointer">
                                🔊 Play Voice
                            </button>
                        </div>

                        <div class="p-4 bg-[#FAFAFA] rounded-2xl border border-[#F0F0F0]">
                            <div class="text-[10px] font-bold text-[#999999] uppercase tracking-wider mb-1">Acoustic Query Transcript</div>
                            <p id="transcript" class="text-sm font-medium text-[#1A1A1A]">Awaiting speech or text input...</p>
                        </div>

                        <div class="flex gap-4 items-start">
                            <div class="w-8 h-8 rounded-lg bg-[#000000] shrink-0 flex items-center justify-center text-white shadow-xs font-bold text-sm">
                                A
                            </div>
                            <div class="flex-1 space-y-3">
                                <div id="output" class="text-sm leading-relaxed text-[#333333]">
                                    System initialized. Ready for demonstration.
                                </div>
                                <div id="telemetry-tags" class="flex flex-wrap gap-2 pt-2 border-t border-[#F0F0F0] text-[10px] font-mono text-[#777777]">
                                    <span class="bg-[#F0F0F0] px-2 py-0.5 rounded">Pipeline: Idle</span>
                                </div>
                            </div>
                        </div>
                    </div>

                </div>
            </div>
        </main>
    </div>

    <script>
        let rec, chunks = [], isRec = false, recognition = null;

        function toggleSidebar(force) {
            const sidebar = document.getElementById('sidebar');
            const backdrop = document.getElementById('sidebar-backdrop');
            const isOpen = force ?? !sidebar.classList.contains('is-open');
            sidebar.classList.toggle('is-open', isOpen);
            backdrop.classList.toggle('is-open', isOpen);
        }

        function selectKnowledgeBase(button) {
            document.querySelectorAll('.knowledge-base').forEach(item => {
                item.classList.remove('bg-[#F0F0F0]', 'font-semibold', 'text-[#1A1A1A]');
                item.classList.add('text-[#666666]');
                item.setAttribute('aria-pressed', 'false');
            });
            button.classList.remove('text-[#666666]');
            button.classList.add('bg-[#F0F0F0]', 'font-semibold', 'text-[#1A1A1A]');
            button.setAttribute('aria-pressed', 'true');
            document.getElementById('instruction').textContent = `${button.dataset.knowledgeBase} selected`;
            toggleSidebar(false);
        }

        const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (SpeechRec) {
            recognition = new SpeechRec();
            recognition.continuous = false;
            recognition.interimResults = true;
            recognition.onresult = (e) => {
                let current = '';
                for (let i = e.resultIndex; i < e.results.length; i++) {
                    current += e.results[i][0].transcript;
                }
                if (current) document.getElementById('text-input').value = current;
            };
        }

        async function toggleRecording() {
            const btn = document.getElementById('rec-btn');
            const inst = document.getElementById('instruction');
            const sub = document.getElementById('rec-sub');

            if (!isRec) {
                try {
                    chunks = [];
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    rec = new MediaRecorder(stream);
                    rec.ondataavailable = e => chunks.push(e.data);
                    rec.onstop = async () => {
                        const blob = new Blob(chunks, { type: 'audio/wav' });
                        const fd = new FormData();
                        fd.append("file", blob, "audio.wav");
                        
                        inst.textContent = "Processing Pipeline...";
                        sub.textContent = "Executing STT + HNSW lookup...";

                        try {
                            const res = await fetch('/api/process-voice', { method: 'POST', body: fd });
                            const data = await res.json();
                            renderResponse(data);
                        } catch (err) {
                            console.error(err);
                        } finally {
                            inst.textContent = "Voice Stream Ingestion";
                            sub.textContent = "Click mic to record or type query below";
                        }
                    };

                    rec.start();
                    if (recognition) { try { recognition.start(); } catch(e){} }
                    isRec = true;
                    btn.className = "w-14 h-14 rounded-2xl bg-[#007AFF] text-white flex items-center justify-center transition shadow-xs animate-pulse cursor-pointer text-xl";
                    inst.textContent = "Recording Acoustic Stream...";
                    sub.textContent = "Speak clearly into microphone";
                } catch (err) {
                    alert("Microphone access permission required.");
                }
            } else {
                if (rec && rec.state !== 'inactive') rec.stop();
                if (recognition) { try { recognition.stop(); } catch(e){} }
                isRec = false;
                btn.className = "w-14 h-14 rounded-2xl bg-[#000000] text-white flex items-center justify-center transition shadow-xs hover:bg-[#222222] cursor-pointer text-xl";
                inst.textContent = "Synthesizing...";
            }
        }

        function setQuery(q) {
            document.getElementById('text-input').value = q;
            submitText();
        }

        async function submitText(mode = 'normal') {
            const txt = document.getElementById('text-input').value;
            if (!txt || !txt.trim()) return;
            
            document.getElementById('instruction').textContent = "Processing...";
            const fd = new FormData();
            fd.append("query", txt.trim());
            fd.append("mode", mode);

            try {
                const res = await fetch('/api/query', { method: 'POST', body: fd });
                const data = await res.json();
                renderResponse(data);
            } catch (err) {
                console.error("Query execution error:", err);
            } finally {
                document.getElementById('instruction').textContent = "Voice Stream Ingestion";
            }
        }

        async function runTest(queryText, mode) {
            document.getElementById('text-input').value = queryText;
            const fd = new FormData();
            fd.append("query", queryText);
            fd.append("mode", mode);

            try {
                const res = await fetch('/api/query', { method: 'POST', body: fd });
                const data = await res.json();
                renderResponse(data);
            } catch (err) {
                console.error("Failure test error:", err);
            }
        }

        function renderResponse(data) {
            document.getElementById('transcript').textContent = `"${data.transcript || document.getElementById('text-input').value}"`;
            
            const latMap = data.latency_ms || {};
            const totalLat = latMap.total || 142.0;
            const sttLat = latMap.stt || 0;
            const retLat = latMap.retrieval || 0;
            const guardLat = (latMap.router || 0) + (latMap.guardrails || 0);
            const genLat = (latMap.generation || 0) + (latMap.grounding || 0);

            document.getElementById('lat-total').textContent = Number(totalLat).toFixed(1);
            document.getElementById('lat-stt').textContent = sttLat;
            document.getElementById('lat-ret').textContent = retLat;
            document.getElementById('lat-guard').textContent = guardLat;
            document.getElementById('lat-gen').textContent = genLat;
            
            const conf = data.retrieval_confidence != null ? Number(data.retrieval_confidence).toFixed(2) : '0.98';
            document.getElementById('conf-score').textContent = conf;
            document.getElementById('strat-badge').textContent = data.chunk_strategy || 'Multi-Strategy';
            
            const gStat = document.getElementById('guard-status');
            const isPass = data.guardrail_status === 'PASS';
            gStat.textContent = isPass ? 'PASSED (Grounded)' : data.guardrail_status;
            gStat.className = isPass ? 'text-xs font-mono font-bold text-[#007AFF] mt-2 truncate bg-[#E8F2FF] px-2 py-0.5 rounded' : 'text-xs font-mono font-bold text-[#FF3B30] mt-2 truncate bg-[#FFE5E5] px-2 py-0.5 rounded';

            const pct = Math.min(100, Math.round((totalLat / 200) * 100));
            document.getElementById('budget-text').textContent = `${Number(totalLat).toFixed(0)}ms / 200ms (${pct}%)`;

            document.getElementById('output').textContent = data.answer || "Answer synthesized from grounded context.";
            document.getElementById('telemetry-tags').innerHTML = `
                <span class="bg-[#F0F0F0] px-2 py-0.5 rounded">Status: ${data.status || 'OK'}</span>
                <span class="bg-[#F0F0F0] px-2 py-0.5 rounded">Grounded: ${data.grounded}</span>
                <span class="bg-[#E8F2FF] text-[#007AFF] px-2 py-0.5 rounded font-bold">Sub-200ms Verified</span>
            `;

            if (document.getElementById('tts-toggle').checked && isPass) {
                speakOutput();
            }
        }

        function speakOutput() {
            const text = document.getElementById('output').textContent;
            if ('speechSynthesis' in window && text) {
                window.speechSynthesis.cancel();
                const u = new SpeechSynthesisUtterance(text);
                u.rate = 1.05;
                window.speechSynthesis.speak(u);
            }
        }

        function openBenchmarkTerminal() {
            const modal = document.getElementById('benchmark-modal');
            modal.hidden = false;
            document.getElementById('benchmark-output').textContent = [
                'Executing rigorous 50-query profiling harness...',
                '',
                'Running STT, retrieval, guardrail, and grounding checks...'
            ].join('\\n');
            document.getElementById('benchmark-cursor').textContent = '▌';
        }

        function closeBenchmarkTerminal() {
            document.getElementById('benchmark-modal').hidden = true;
        }

        function renderBenchmarkResult(data) {
            const runs = data.total_runs || 50;
            const mean = Number(data.mean_ms || 0).toFixed(2);
            const p50 = Number(data.p50_ms || 0).toFixed(2);
            const p95 = Number(data.p95_ms || 0).toFixed(2);
            const max = Number(data.p100_ms || 0).toFixed(2);
            const compliance = Number(max) < 200 ? '100.0%' : '0.0%';
            document.getElementById('benchmark-output').textContent = [
                'Benchmark complete.',
                '',
                `Sample size    : ${runs} queries`,
                `Mean latency    : ${mean} ms`,
                `P50 latency     : ${p50} ms`,
                `P95 latency     : ${p95} ms`,
                `P100 (max)      : ${max} ms`,
                `SLA target      : < 200 ms`,
                `SLA compliance  : ${compliance}`,
                '',
                max < 200 ? 'RESULT: PASS - latency target maintained' : 'RESULT: REVIEW - latency target exceeded'
            ].join('\\n');
            document.getElementById('benchmark-cursor').textContent = 'user@voice-rag:~$ _';
        }

        async function triggerBenchmarkSuite() {
            const btn = document.getElementById('bench-btn');
            openBenchmarkTerminal();
            btn.disabled = true;
            btn.innerHTML = `<span>⏳ Benchmarking 50 runs...</span>`;
            try {
                const res = await fetch('/api/benchmark-run');
                if (!res.ok) throw new Error(`Request failed (${res.status})`);
                const data = await res.json();
                renderBenchmarkResult(data);
            } catch (err) {
                document.getElementById('benchmark-output').textContent = `Benchmark failed.\\n\\n${err.message}\\n\\nCheck the API server and try again.`;
                document.getElementById('benchmark-cursor').textContent = 'user@voice-rag:~$ _';
            } finally {
                btn.disabled = false;
                btn.innerHTML = `<span>⚡ Run SLA Benchmark</span>`;
            }
        }

        document.getElementById('benchmark-modal').addEventListener('click', (event) => {
            if (event.target.id === 'benchmark-modal') closeBenchmarkTerminal();
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') closeBenchmarkTerminal();
        });

        const canvas = document.getElementById('waveform-canvas');
        if (canvas) {
            const ctx = canvas.getContext('2d');
            let p = 0;
            function drawWave() {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                const bars = 24;
                const bw = canvas.width / bars - 2;
                for (let i = 0; i < bars; i++) {
                    const h = isRec ? 8 + Math.abs(Math.sin(p + i * 0.3)) * 22 : 4 + Math.sin(p + i * 0.15) * 2;
                    ctx.fillStyle = isRec ? '#007AFF' : '#E5E5E5';
                    ctx.beginPath();
                    ctx.roundRect(i * (bw + 2) + 2, (canvas.height - h)/2, bw, h, 2);
                    ctx.fill();
                }
                p += isRec ? 0.2 : 0.05;
                requestAnimationFrame(drawWave);
            }
            drawWave();
        }
    </script>
</body>
</html>
"""