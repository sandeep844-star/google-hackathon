/* ================================================================
   Cognitive Warfare Simulator — Frontend Logic (Clean Edition)
   ================================================================ */

const API_BASE = "http://localhost:8000";

// DOM elements
const newsInput    = document.getElementById("news-input");
const analyzeBtn   = document.getElementById("analyze-btn");
const btnText      = document.getElementById("btn-text");
const spinner      = document.getElementById("spinner");
const resultsDiv   = document.getElementById("results");
const errorBanner  = document.getElementById("error-banner");
const errorText    = document.getElementById("error-text");

// Main analysis function
async function analyzeNews() {
  const text = newsInput.value.trim();
  if (!text) {
    showError("Please enter news text to analyze.");
    return;
  }
  if (text.length < 10) {
    showError("Text is too short. Please enter at least 10 characters.");
    return;
  }

  hideError();
  setLoading(true);
  resultsDiv.style.display = "none";

  try {
    const response = await fetch(`${API_BASE}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Server error (${response.status})`);
    }

    const data = await response.json();
    renderResults(data);
  } catch (err) {
    if (err.message.includes("Failed to fetch") || err.message.includes("NetworkError")) {
      showError("Cannot connect to the backend. Make sure the server is running on localhost:8000.");
    } else {
      showError(err.message);
    }
  } finally {
    setLoading(false);
  }
}

// Render all results
function renderResults(data) {
  renderVerdict(data);
  renderRiskBanner(data);
  renderSentiment(data);
  renderIntents(data);
  renderSources(data);
  renderReasoning(data);

  resultsDiv.style.display = "grid";
  resultsDiv.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Verdict
function renderVerdict(data) {
  const label = document.getElementById("verdict-label");
  const conf = document.getElementById("verdict-confidence");

  if (data.label === "REAL") {
    label.className = "text-3xl font-extrabold text-green-600 mb-1";
    label.textContent = "Verified";
  } else if (data.label === "FAKE") {
    label.className = "text-3xl font-extrabold text-error mb-1";
    label.textContent = "Fabricated";
  } else {
    label.className = "text-3xl font-extrabold text-orange-500 mb-1";
    label.textContent = "Suspicious";
  }

  conf.textContent = `${(data.confidence * 100).toFixed(0)}%`;
}

// Risk Banner
function renderRiskBanner(data) {
  const text = document.getElementById("risk-text");
  const risk = (data.risk_level || "LOW").toLowerCase();
  
  const config = {
    critical: "Confidence Rating: Critical Risk",
    high:     "Confidence Rating: High Risk",
    moderate: "Confidence Rating: Moderate",
    low:      "Confidence Rating: Low Risk",
  };
  
  text.textContent = config[risk] || config.low;
}

// Sentiment
function renderSentiment(data) {
  const barsDiv = document.getElementById("sentiment-bars");
  const scores = data.sentiment_scores || {};
  barsDiv.innerHTML = "";

  const renderBar = (label, colorClass, bgClass, pct) => `
    <div>
      <div class="flex justify-between mb-2">
        <span class="text-sm font-bold text-on-surface">${label}</span>
        <span class="text-sm font-bold ${colorClass}">${pct}%</span>
      </div>
      <div class="h-2 w-full bg-surface-container rounded-full overflow-hidden">
        <div class="h-full ${bgClass} rounded-full transition-all duration-1000" style="width: ${pct}%;"></div>
      </div>
    </div>
  `;

  barsDiv.innerHTML += renderBar("Negative", "text-error", "bg-error", (scores.negative * 100 || 0).toFixed(0));
  barsDiv.innerHTML += renderBar("Neutral", "text-outline", "bg-outline-variant", (scores.neutral * 100 || 0).toFixed(0));
  barsDiv.innerHTML += renderBar("Positive", "text-green-600", "bg-green-500", (scores.positive * 100 || 0).toFixed(0));
}

// Intents
function renderIntents(data) {
  const container = document.getElementById("intent-badges");
  container.innerHTML = "";
  const scores = data.intent_scores || {};

  const renderBadge = (label, score, colorClasses) => `
    <div class="flex flex-col items-center gap-1 ${colorClasses} px-5 py-4 rounded-2xl min-w-[100px] flex-1 transition-transform hover:scale-105">
      <span class="text-xl font-black">${score}</span>
      <span class="text-[10px] font-bold uppercase tracking-wider">${label}</span>
    </div>
  `;

  const fearScore = (scores.FEAR * 10 || 0).toFixed(1);
  const propagandaScore = (scores.MANIPULATION * 10 || 0).toFixed(1);
  const politicalScore = (scores.POLITICAL * 10 || 0).toFixed(1);
  const hateScore = (scores.HATE * 10 || 0).toFixed(1);

  container.innerHTML += renderBadge("Fear", fearScore, "bg-error/10 text-error");
  container.innerHTML += renderBadge("Propaganda", propagandaScore, "bg-orange-100 text-orange-700");
  container.innerHTML += renderBadge("Political", politicalScore, "bg-surface-container text-on-surface");
  container.innerHTML += renderBadge("Hate", hateScore, "bg-surface-container text-on-surface");
}

// Sources (Clickable Links)
function renderSources(data) {
  const list = document.getElementById("sources-list");
  list.innerHTML = "";

  const sources = data.sources || [];
  if (sources.length === 0) {
    list.innerHTML = '<div class="text-sm text-outline p-4">No matching sources found in real-time search.</div>';
    return;
  }

  sources.forEach(src => {
    // If it's a real link, use the actual href. Otherwise fallback to '#'
    const url = src.link && src.link !== 'N/A' ? escapeHtml(src.link) : '#';
    
    list.innerHTML += `
      <a href="${url}" target="_blank" rel="noopener noreferrer" class="block flex items-center justify-between p-4 ${src.trusted ? 'bg-surface-container-low hover:bg-surface-container' : 'bg-error-container/10 border border-error/20 hover:bg-error-container/20'} rounded-2xl transition-colors cursor-pointer group">
        <div class="flex items-center gap-3 overflow-hidden">
          <div class="w-10 h-10 shrink-0 rounded-xl bg-white flex items-center justify-center shadow-sm">
            <span class="material-symbols-outlined ${src.trusted ? 'text-primary' : 'text-error'}" data-icon="${src.trusted ? 'public' : 'warning'}">${src.trusted ? 'public' : 'warning'}</span>
          </div>
          <div class="min-w-0 flex-1">
            <p class="text-sm font-bold text-on-surface truncate group-hover:text-primary transition-colors" title="${escapeHtml(src.source)}">${escapeHtml(src.source)}</p>
            <p class="text-[10px] ${src.trusted ? 'text-outline' : 'text-error'} font-semibold uppercase tracking-wider truncate" title="${escapeHtml(src.title)}">${escapeHtml(src.title)}</p>
          </div>
        </div>
        <div class="flex items-center gap-2 pl-3">
            <span class="material-symbols-outlined text-outline group-hover:text-primary text-sm transition-colors">open_in_new</span>
            <span class="material-symbols-outlined ${src.trusted ? 'text-green-500' : 'text-error'} text-lg">${src.trusted ? 'check_circle' : 'cancel'}</span>
        </div>
      </a>
    `;
  });
}

// Reasoning
function renderReasoning(data) {
  document.getElementById("reasoning-text").innerHTML = `<p>${escapeHtml(data.reasoning || "No reasoning available.")}</p>`;
  
  if (data.explanation && data.explanation.length > 0) {
    const maxImportance = Math.max(...data.explanation.map(e => e.importance));
    const words = data.explanation.map(item => {
      const ratio = item.importance / maxImportance;
      let cls = "text-on-surface font-bold";
      if (ratio > 0.7) cls = "text-error font-black bg-error/10 px-1 rounded";
      else if (ratio > 0.4) cls = "text-orange-600 font-bold bg-orange-100 px-1 rounded";

      return `<span class="${cls}" title="Importance: ${(item.importance * 100).toFixed(1)}%">${escapeHtml(item.word)}</span>`;
    });

    document.getElementById("reasoning-text").innerHTML += `
      <div class="grid grid-cols-1 gap-8 pt-6 mt-6 border-t border-surface-container">
        <div>
          <h4 class="text-sm font-bold text-on-surface mb-3 flex items-center gap-2">
            <span class="w-1.5 h-1.5 rounded-full bg-primary"></span>
            Linguistic Signatures (Attention Weights)
          </h4>
          <div class="text-sm leading-loose">${words.join(" ")}</div>
        </div>
      </div>
    `;
  }
}

// Utility functions
function setLoading(loading) {
  analyzeBtn.disabled = loading;
  spinner.style.display = loading ? "inline-block" : "none";
  btnText.textContent = loading ? "Analyzing..." : "Analyze Intel";
}

function showError(msg) {
  errorText.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// Enter key shortcut for main analysis
newsInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.ctrlKey) {
    analyzeNews();
  }
});

// ================================================================
// Basic AI News Verification Section
// ================================================================
const verifyInput   = document.getElementById("verify-input");
const verifyBtn     = document.getElementById("verify-btn");
const verifyBtnText = document.getElementById("verify-btn-text");
const verifySpinner = document.getElementById("verify-spinner");
const verifyResult  = document.getElementById("verify-result");
const verifyLabel   = document.getElementById("verify-label");
const verifyConf    = document.getElementById("verify-conf");
const verifySources = document.getElementById("verify-sources");
const verifyReason      = document.getElementById("verify-reason");
const verifyClaimBox    = document.getElementById("verify-claim-box");
const verifyClaimText   = document.getElementById("verify-claim-text");
const verifyEntities    = document.getElementById("verify-entities");
const verifyLayersBox   = document.getElementById("verify-layers-box");
const verifyLayers      = document.getElementById("verify-layers");
const contradictionPanel   = document.getElementById("contradiction-panel");
const contradictionSummary = document.getElementById("contradiction-summary");
const contradictionSources = document.getElementById("contradiction-sources");

async function verifyNewsBasic() {
  const text = verifyInput.value.trim();
  if (!text) {
    alert("Please enter news text to verify.");
    return;
  }
  if (text.length < 10) {
    alert("Text is too short. Please enter at least 10 characters.");
    return;
  }

  // Set loading state
  verifyBtn.disabled = true;
  verifySpinner.classList.remove("hidden");
  verifyBtnText.textContent = "Verifying...";
  
  // Hide all output elements
  verifyResult.classList.add("hidden");
  verifyResult.classList.remove("flex");
  verifySources.classList.add("hidden");
  verifyReason.classList.add("hidden");
  verifyClaimBox.classList.add("hidden");
  verifyLayersBox.classList.add("hidden");
  contradictionPanel.classList.add("hidden");
  contradictionPanel.classList.remove("flex");

  try {
    const response = await fetch(`${API_BASE}/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Server error (${response.status})`);
    }

    const data = await response.json();
    
    // Display result dynamically
    verifyResult.classList.remove("hidden", "bg-green-100", "text-green-800", "bg-red-100", "text-red-800", "bg-orange-100", "text-orange-800");
    verifyResult.classList.add("flex");
    
    if (data.prediction === "REAL") {
      verifyResult.classList.add("bg-green-100", "text-green-800");
      verifyLabel.textContent = "✅ REAL NEWS";
    } else if (data.prediction === "FAKE") {
      verifyResult.classList.add("bg-red-100", "text-red-800");
      verifyLabel.textContent = "❌ FAKE NEWS";
    } else {
      verifyResult.classList.add("bg-orange-100", "text-orange-800");
      verifyLabel.textContent = "⚠️ SUSPICIOUS";
    }

    verifyConf.textContent = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

    // Display Reason
    if (data.reason) {
        verifyReason.textContent = data.reason;
        verifyReason.classList.remove("hidden");
    }

    // Display Claim & Entities
    if (data.claim) {
        verifyClaimText.textContent = `"${data.claim}"`;
        verifyEntities.innerHTML = "";
        if (data.entities && data.entities.length > 0) {
            data.entities.forEach(ent => {
                const badge = document.createElement("span");
                badge.className = "px-1.5 py-0.5 bg-black/10 rounded text-[10px] font-bold";
                badge.textContent = `${ent.text} (${ent.type})`;
                verifyEntities.appendChild(badge);
            });
        }
        verifyClaimBox.classList.remove("hidden");
    }

    // Display Evidence Layers
    if (data.evidence_layers && data.evidence_layers.length > 0) {
        verifyLayers.innerHTML = "";
        data.evidence_layers.forEach(layer => {
            const badge = document.createElement("span");
            badge.className = "px-1.5 py-0.5 bg-indigo-100 text-indigo-800 rounded text-[10px] font-bold";
            badge.textContent = layer;
            verifyLayers.appendChild(badge);
        });
        verifyLayersBox.classList.remove("hidden");
    }

    // Display Sources
    if (data.sources && data.sources.length > 0) {
      verifySources.innerHTML = `<strong>Sources:</strong> ${data.sources.map(s => escapeHtml(typeof s === 'string' ? s : s.title)).join(", ")}`;
      verifySources.classList.remove("hidden");
    } else {
      verifySources.innerHTML = `<strong>Sources:</strong> None found`;
      verifySources.classList.remove("hidden");
    }
    
    // Display Contradiction Alert
    if (data.contradiction && data.contradiction.contradiction_found) {
        contradictionSummary.textContent = data.contradiction.summary;
        contradictionSources.innerHTML = "";
        if (data.contradiction.counter_sources) {
            data.contradiction.counter_sources.forEach(src => {
                const link = document.createElement("a");
                link.href = src.link || "#";
                link.target = "_blank";
                link.className = "block text-red-700 hover:underline";
                link.textContent = src.title;
                contradictionSources.appendChild(link);
            });
        }
        contradictionPanel.classList.remove("hidden");
        contradictionPanel.classList.add("flex");
    }

  } catch (err) {
    alert("Verification failed: " + err.message);
  } finally {
    verifyBtn.disabled = false;
    verifySpinner.classList.add("hidden");
    verifyBtnText.textContent = "Verify News";
  }
}

// Enter key shortcut for basic verification
verifyInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.ctrlKey) {
    verifyNewsBasic();
  }
});
