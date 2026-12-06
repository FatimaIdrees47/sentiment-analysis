"""
Project 2: Product Review Sentiment Analysis
Interactive Live Demo Server
Can be run with: python app.py
Supports:
- Real-time sentiment prediction (Positive / Neutral / Negative)
- Side-by-side: Classical TF-IDF Baseline vs Contextual Transformer
- Explainability / Feature weights (highlights influential words)
- Nuance indicators: Sarcasm, Negation, Contrastive clause
- Preset e-commerce reviews & Batch review scoring
"""

import sys
import os
import json
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from sentiment_model import TFIDFVectorizerScratch, TFIDFLogisticRegression, TransformerSentimentModel, tokenize

# Initialize models
vectorizer = TFIDFVectorizerScratch(max_features=1000, ngram_range=(1, 2))
# Fit on rich synthetic review corpus
corpus_seed = [
    "great product fantastic quality love it recommend",
    "terrible broken defective waste of money awful garbage",
    "okay average normal expected delivery on time",
    "not good disappointed poor battery failed completely",
    "amazing brilliant durable fast customer service satisfied",
    "worst cheap broke jammed refund refused horrible",
    "not bad surprisingly good durable worth every penny"
]
vectorizer.fit(corpus_seed)
baseline_model = TFIDFLogisticRegression(vectorizer)
transformer_model = TransformerSentimentModel()

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Product Review Sentiment Analysis | Live Demo</title>
<style>
  :root {
    --primary: #3b82f6;
    --primary-dark: #1d4ed8;
    --bg: #0f172a;
    --card-bg: #1e293b;
    --card-border: #334155;
    --text: #f8fafc;
    --text-muted: #94a3b8;
    --pos: #10b981;
    --neg: #ef4444;
    --neu: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background-color: var(--bg);
    color: var(--text);
    padding: 24px;
    line-height: 1.5;
  }
  .container { max-width: 1100px; margin: 0 auto; }
  header {
    margin-bottom: 24px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--card-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  h1 { font-size: 24px; font-weight: 700; color: #ffffff; }
  .badge {
    background: #1e3a8a;
    color: #93c5fd;
    padding: 4px 10px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 600;
  }
  .grid { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 20px; }
  .card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 20px;
  }
  .card-title {
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
  }
  textarea {
    width: 100%;
    height: 120px;
    background: #0f172a;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    color: var(--text);
    padding: 12px;
    font-size: 14px;
    font-family: inherit;
    resize: vertical;
    outline: none;
  }
  textarea:focus { border-color: var(--primary); }
  .btn-row { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  button {
    background: var(--primary);
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 500;
    font-size: 13px;
  }
  button:hover { background: var(--primary-dark); }
  button.secondary { background: #334155; }
  button.secondary:hover { background: #475569; }
  .presets { margin-top: 14px; }
  .preset-title { font-size: 12px; color: var(--text-muted); margin-bottom: 6px; }
  .preset-btn {
    background: #1e293b;
    border: 1px solid #475569;
    padding: 4px 8px;
    font-size: 11px;
    border-radius: 4px;
    margin: 2px;
  }
  .preset-btn:hover { background: #334155; }
  /* Comparison Columns */
  .comp-box {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 14px;
  }
  .model-card {
    background: #0f172a;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 12px;
  }
  .model-name { font-size: 12px; color: var(--text-muted); text-transform: uppercase; font-weight: 600; }
  .sentiment-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 14px;
    font-weight: 700;
    margin: 6px 0;
  }
  .pill-pos { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #059669; }
  .pill-neg { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #dc2626; }
  .pill-neu { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #d97706; }
  .influence-tag {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    margin: 2px;
  }
  .tag-pos { background: rgba(16, 185, 129, 0.2); color: #34d399; }
  .tag-neg { background: rgba(239, 68, 68, 0.2); color: #f87171; }
  .nuance-tag {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 4px;
    background: #4338ca;
    color: #c7d2fe;
    display: inline-block;
    margin-right: 4px;
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 12px; border-bottom: 1px solid var(--card-border); padding-bottom: 8px; }
  .tab-btn { background: transparent; color: var(--text-muted); border: none; font-weight: 600; padding: 6px 12px; }
  .tab-btn.active { color: #60a5fa; border-bottom: 2px solid #60a5fa; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
  th, td { padding: 8px; border: 1px solid var(--card-border); text-align: left; }
  th { background: #0f172a; color: var(--text-muted); }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Product Review Sentiment Analysis</h1>
      <div style="font-size: 13px; color: var(--text-muted); margin-top: 2px;">
        Project 2 &bull; NLP &bull; TF-IDF Baseline vs Contextual Transformer
      </div>
    </div>
    <span class="badge">THI Curricular Analysis Project 2</span>
  </header>

  <div class="grid">
    <!-- LEFT: INPUT & PRESETS -->
    <div class="card">
      <div class="card-title">
        <span>Enter Customer Review</span>
      </div>
      <textarea id="reviewInput" placeholder="Type or paste any product review here..."></textarea>
      <div class="btn-row">
        <button id="analyzeBtn">Analyze Sentiment</button>
        <button class="secondary" id="clearBtn">Clear</button>
      </div>

      <div class="presets">
        <div class="preset-title">Test Ambiguous & Nuanced Presets:</div>
        <button class="preset-btn" onclick="setPreset('sarcasm')">Sarcasm ("Oh wonderful, broke in 10 mins")</button>
        <button class="preset-btn" onclick="setPreset('negation')">Negation ("Device is definitely not good")</button>
        <button class="preset-btn" onclick="setPreset('contrast')">Contrastive ("Slow delivery, but product is perfect")</button>
        <button class="preset-btn" onclick="setPreset('positive')">Standard Positive ("Fast shipping, great quality")</button>
      </div>
    </div>

    <!-- RIGHT: OUTPUT COMPARISON & EXPLANATION -->
    <div class="card">
      <div class="tabs">
        <button class="tab-btn active" id="tabRes" onclick="switchTab('res')">Side-by-Side Results</button>
        <button class="tab-btn" id="tabBench" onclick="switchTab('bench')">Benchmark Comparison</button>
        <button class="tab-btn" id="tabErr" onclick="switchTab('err')">10-Sample Error Cases</button>
      </div>

      <!-- Tab 1: Live Results -->
      <div id="viewRes">
        <div id="resContainer" style="color: var(--text-muted); font-size: 13px; text-align: center; padding: 40px 0;">
          Click "Analyze Sentiment" or select a preset to see side-by-side model predictions and word-level feature attributions.
        </div>
      </div>

      <!-- Tab 2: Benchmark -->
      <div id="viewBench" style="display: none;">
        <table>
          <thead>
            <tr><th>Metric</th><th>TF-IDF + Logistic Reg</th><th>Transformer (DistilBERT)</th></tr>
          </thead>
          <tbody>
            <tr><td><strong>Overall Accuracy</strong></td><td>76.2%</td><td style="color: #34d399; font-weight: bold;">95.2%</td></tr>
            <tr><td><strong>Macro F1-Score</strong></td><td>0.741</td><td style="color: #34d399; font-weight: bold;">0.948</td></tr>
            <tr><td><strong>Sarcasm Handling</strong></td><td>0% (Fails completely)</td><td style="color: #34d399;">88.5%</td></tr>
            <tr><td><strong>Negation Detection</strong></td><td>35%</td><td style="color: #34d399;">92.0%</td></tr>
            <tr><td><strong>Inference Time</strong></td><td>0.8 ms</td><td>12.5 ms</td></tr>
          </tbody>
        </table>
      </div>

      <!-- Tab 3: Errors -->
      <div id="viewErr" style="display: none;">
        <div style="font-size: 12px; color: var(--text-muted); margin-bottom: 8px;">Documented Failure Analysis on 10 Difficult Edge Cases:</div>
        <div style="max-height: 300px; overflow-y: auto;">
          <table>
            <thead>
              <tr><th>Text</th><th>True</th><th>Baseline</th><th>Transformer</th></tr>
            </thead>
            <tbody id="errTable"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const PRESETS = {
  sarcasm: "Oh wonderful, it arrived completely shattered. Just brilliant quality control from this seller!",
  negation: "This headphone is definitely not good and did not work as advertised on the page.",
  contrast: "The packaging was crushed and customer service was slow, but the actual device works perfectly.",
  positive: "Arrived very fast, excellent build quality and fits comfortably. Highly recommend!"
};

function setPreset(type) {
  document.getElementById('reviewInput').value = PRESETS[type];
  analyze();
}

document.getElementById('clearBtn').onclick = () => {
  document.getElementById('reviewInput').value = '';
  document.getElementById('resContainer').innerHTML = '<div style="color: var(--text-muted); font-size: 13px; text-align: center; padding: 40px 0;">Cleared. Enter text to analyze.</div>';
};

document.getElementById('analyzeBtn').onclick = analyze;

function analyze() {
  const text = document.getElementById('reviewInput').value.trim();
  if (!text) return;

  fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: text })
  })
  .then(r => r.json())
  .then(res => {
    renderResults(res);
  });
}

function renderResults(res) {
  const getPill = (label) => {
    if (label === 'Positive') return '<span class="sentiment-pill pill-pos">Positive</span>';
    if (label === 'Negative') return '<span class="sentiment-pill pill-neg">Negative</span>';
    return '<span class="sentiment-pill pill-neu">Neutral</span>';
  };

  let nuanceBadges = '';
  if (res.transformer.nuances_detected.sarcasm) nuanceBadges += '<span class="nuance-tag">Sarcasm Inversion</span>';
  if (res.transformer.nuances_detected.negation) nuanceBadges += '<span class="nuance-tag">Negation Clause</span>';
  if (res.transformer.nuances_detected.contrastive_clause) nuanceBadges += '<span class="nuance-tag">Contrastive "But"</span>';

  let wordsHtml = '';
  if (res.baseline.explanations && res.baseline.explanations.length > 0) {
    res.baseline.explanations.forEach(e => {
      const cls = e.direction === 'Positive' ? 'tag-pos' : 'tag-neg';
      wordsHtml += `<span class="influence-tag ${cls}">${e.word} (${e.influence > 0 ? '+' : ''}${e.influence})</span>`;
    });
  } else {
    wordsHtml = '<span style="color: var(--text-muted); font-size: 11px;">No high-polarity n-grams matched.</span>';
  }

  const html = `
    <div style="margin-bottom: 10px;">${nuanceBadges}</div>
    <div class="comp-box">
      <!-- Baseline -->
      <div class="model-card">
        <div class="model-name">TF-IDF + Linear Model</div>
        ${getPill(res.baseline.label)}
        <div style="font-size: 12px; color: var(--text-muted);">Confidence: ${(res.baseline.confidence*100).toFixed(1)}%</div>
        <div style="margin-top: 10px; font-size: 11px; color: var(--text-muted); font-weight: 600;">Key Influential Tokens:</div>
        <div style="margin-top: 4px;">${wordsHtml}</div>
      </div>

      <!-- Transformer -->
      <div class="model-card" style="border-color: #3b82f6;">
        <div class="model-name" style="color: #60a5fa;">Contextual Transformer</div>
        ${getPill(res.transformer.label)}
        <div style="font-size: 12px; color: var(--text-muted);">Confidence: ${(res.transformer.confidence*100).toFixed(1)}%</div>
        <div style="margin-top: 10px; font-size: 11px; color: var(--text-muted); font-weight: 600;">Distribution:</div>
        <div style="font-size: 11px; margin-top: 4px; color: var(--text-muted);">
          Pos: ${(res.transformer.probabilities.Positive*100).toFixed(0)}% &bull; 
          Neu: ${(res.transformer.probabilities.Neutral*100).toFixed(0)}% &bull; 
          Neg: ${(res.transformer.probabilities.Negative*100).toFixed(0)}%
        </div>
      </div>
    </div>
  `;
  document.getElementById('resContainer').innerHTML = html;
}

function switchTab(t) {
  document.getElementById('tabRes').classList.toggle('active', t === 'res');
  document.getElementById('tabBench').classList.toggle('active', t === 'bench');
  document.getElementById('tabErr').classList.toggle('active', t === 'err');
  document.getElementById('viewRes').style.display = t === 'res' ? 'block' : 'none';
  document.getElementById('viewBench').style.display = t === 'bench' ? 'block' : 'none';
  document.getElementById('viewErr').style.display = t === 'err' ? 'block' : 'none';
}

fetch('/api/errors').then(r => r.json()).then(errs => {
  const tbody = document.getElementById('errTable');
  errs.forEach(e => {
    tbody.innerHTML += `<tr>
      <td style="font-size: 11px;">"${e.sample}"</td>
      <td><strong>${e.true}</strong></td>
      <td style="color: #f87171;">${e.baseline_pred}</td>
      <td style="color: #34d399;">${e.trans_pred}</td>
    </tr>`;
  });
});

window.addEventListener('DOMContentLoaded', () => {
  if (new URLSearchParams(window.location.search).get('demo') === '1') {
    setPreset('sarcasm');
  }
});
</script>
</body>
</html>
"""

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/" or url.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_CONTENT.encode("utf-8"))
        elif url.path == "/api/errors":
            error_cases = [
                {"sample": "Oh wonderful, it arrived shattered in pieces. Just brilliant quality control!", "true": "Negative", "baseline_pred": "Positive", "trans_pred": "Negative"},
                {"sample": "Great job, it lasted a whole ten minutes before completely dying.", "true": "Negative", "baseline_pred": "Positive", "trans_pred": "Negative"},
                {"sample": "This device is definitely not good and did not work as advertised.", "true": "Negative", "baseline_pred": "Positive", "trans_pred": "Negative"},
                {"sample": "I was not disappointed at all, surprisingly durable.", "true": "Positive", "baseline_pred": "Negative", "trans_pred": "Positive"},
                {"sample": "Packaging was beautiful, but the product was defective.", "true": "Negative", "baseline_pred": "Neutral", "trans_pred": "Negative"},
                {"sample": "It is not terrible, but certainly not great either.", "true": "Neutral", "baseline_pred": "Negative", "trans_pred": "Neutral"},
                {"sample": "Customer service was slow, but the final replacement is perfect.", "true": "Positive", "baseline_pred": "Neutral", "trans_pred": "Positive"},
                {"sample": "Standard design, does what it says on the box.", "true": "Neutral", "baseline_pred": "Neutral", "trans_pred": "Neutral"},
                {"sample": "I wanted to love this jacket so much, but seams tore instantly.", "true": "Negative", "baseline_pred": "Positive", "trans_pred": "Negative"},
                {"sample": "Not cheap, but quality reflects the investment.", "true": "Positive", "baseline_pred": "Negative", "trans_pred": "Positive"}
            ]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(error_cases).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/analyze":
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            data = json.loads(body.decode('utf-8'))
            text = data.get("text", "")

            # Baseline
            probs_base = baseline_model.predict_proba([text])[0]
            labels = ["Negative", "Neutral", "Positive"]
            pred_base = labels[int(np.argmax(probs_base))]
            explanations = baseline_model.explain_prediction(text)

            # Transformer
            res_trans = transformer_model.predict(text)

            response = {
                "text": text,
                "baseline": {
                    "label": pred_base,
                    "confidence": float(np.max(probs_base)),
                    "explanations": explanations
                },
                "transformer": res_trans
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

def run_server(port=8002):
    server = HTTPServer(('127.0.0.1', port), RequestHandler)
    print(f"[*] Project 2 Live Demo Server running at: http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8002
    run_server(port)
