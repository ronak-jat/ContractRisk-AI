(() => {
  "use strict";
  const DEFAULT_API = "http://localhost:8000/api/v1";
  const state = { apiBase: localStorage.getItem("contractrisk_api_base") || DEFAULT_API, documents: [], findings: [], activeAudit: null };
  const $ = (id) => document.getElementById(id);
  const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
  let toastTimer;
  function toast(message) {
    const el = $("toast"); el.textContent = message; el.classList.add("show");
    clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
  }
  function apiURL(path) { return `${state.apiBase.replace(/\/+$/, "")}/${path.replace(/^\/+/, "")}`; }
  async function request(path, options = {}) {
    const response = await fetch(apiURL(path), options);
    const raw = await response.text();
    let data = {};
    try { data = raw ? JSON.parse(raw) : {}; } catch { data = { detail: raw }; }
    if (!response.ok) throw new Error(data.detail || data.message || `Request failed (${response.status})`);
    return data;
  }
  function setConnection(connected, label) {
    const pill = document.querySelector(".connection-pill");
    pill.classList.toggle("connected", connected); pill.classList.toggle("disconnected", !connected);
    $("connection-label").textContent = label;
    $("stat-api").textContent = connected ? "Connected" : "Offline";
    $("status-copy").textContent = connected ? "API responding" : "Could not reach API";
    $("status-dot").parentElement.classList.toggle("connected", connected);
    $("status-dot").parentElement.classList.toggle("disconnected", !connected);
    $("api-notice").classList.toggle("hidden", connected);
  }
  async function checkConnection() {
    try { await fetch(state.apiBase.replace(/\/api\/v1\/?$/, "") + "/", { method: "GET" }); setConnection(true, "API connected"); return true; }
    catch { setConnection(false, "API unavailable"); return false; }
  }
  function go(page) {
    document.querySelectorAll(".page").forEach(el => el.classList.toggle("active-page", el.id === `page-${page}`));
    document.querySelectorAll(".nav-item[data-page]").forEach(el => el.classList.toggle("active", el.dataset.page === page));
    const labels = {overview:"Overview",documents:"Documents",audit:"Risk audit",compare:"Version compare",ask:"Ask AI",settings:"Connection settings"};
    $("breadcrumb-current").textContent = labels[page] || "Overview";
    $("sidebar").classList.remove("open");
    if (page === "audit" || page === "compare") refreshDocumentSelects();
  }
  document.querySelectorAll("[data-page]").forEach(el => el.addEventListener("click", () => go(el.dataset.page)));
  document.querySelectorAll("[data-go]").forEach(el => el.addEventListener("click", () => go(el.dataset.go)));
  $("mobile-menu").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  $("notice-close").addEventListener("click", () => $("api-notice").classList.add("hidden"));

  function statusBadge(status) {
    const s = String(status || "unknown").toLowerCase();
    return `<span class="status-badge ${escapeHTML(s)}">${escapeHTML(s)}</span>`;
  }
  function updateStats() {
    $("stat-docs").textContent = state.documents.length;
    $("nav-doc-count").textContent = state.documents.length;
    $("document-subtitle").textContent = `${state.documents.length} document${state.documents.length === 1 ? "" : "s"} in this session`;
    const findings = state.findings;
    $("stat-findings").textContent = state.activeAudit ? findings.length : "—";
    $("stat-high").textContent = state.activeAudit ? findings.filter(f => ["high","critical"].includes(String(f.severity).toLowerCase())).length : "—";
  }
  function renderDocuments() {
    const search = ($("document-search")?.value || "").trim().toLowerCase();
    const docs = state.documents.filter(d => !search || String(d.filename).toLowerCase().includes(search) || String(d.id).toLowerCase().includes(search));
    const tbody = $("document-list");
    if (!docs.length) {
      tbody.innerHTML = `<tr><td colspan="5"><div class="empty-state compact"><span class="empty-icon">▤</span><strong>${search ? "No matching documents" : "Your library is empty"}</strong><p>${search ? "Try another search term." : "Upload a PDF above to get started."}</p></div></td></tr>`;
    } else {
      tbody.innerHTML = docs.map(d => `<tr>
        <td><div class="doc-name"><span class="pdf-icon">PDF</span><span>${escapeHTML(d.filename || "Contract.pdf")}</span></div></td>
        <td><span class="doc-id" title="${escapeHTML(d.id)}">${escapeHTML(String(d.id).slice(0, 8))}…</span></td>
        <td>${statusBadge(d.status || "completed")}</td><td>${escapeHTML(d.page_count ?? "—")}</td>
        <td><div class="row-actions"><button class="tiny-btn audit-this" data-id="${escapeHTML(d.id)}">Audit</button><button class="tiny-btn compare-this" data-id="${escapeHTML(d.id)}">Compare</button><button class="tiny-btn copy-id" data-id="${escapeHTML(d.id)}">Copy ID</button></div></td>
      </tr>`).join("");
    }
    $("recent-docs").innerHTML = state.documents.length ? state.documents.slice(-5).reverse().map(d => `<tr><td><div class="doc-name"><span class="pdf-icon">PDF</span><span>${escapeHTML(d.filename || "Contract.pdf")}</span></div></td><td>${statusBadge(d.status || "completed")}</td><td class="muted">Not audited</td><td><button class="tiny-btn audit-this" data-id="${escapeHTML(d.id)}">Review →</button></td></tr>`).join("") : `<tr class="empty-row"><td colspan="4"><div class="empty-state"><span class="empty-icon">▤</span><strong>No documents yet</strong><p>Upload a PDF contract to begin your review.</p><button class="secondary-btn" data-go="documents">Upload first contract</button></div></td></tr>`;
    refreshDocumentSelects(); updateStats();
  }
  function refreshDocumentSelects() {
    const completed = state.documents.filter(d => String(d.status || "completed").toLowerCase() === "completed");
    const audit = $("audit-document"), ask = $("ask-document");
    const compOrig = $("compare-orig-doc"), compRev = $("compare-rev-doc");

    const optionsHTML = completed.length ? `<option value="">Select a processed document</option>` + completed.map(d => `<option value="${escapeHTML(d.id)}">${escapeHTML(d.filename || d.id)}</option>`).join("") : `<option value="">Upload a processed document first</option>`;

    if (audit) {
      const previous = audit.value;
      audit.innerHTML = optionsHTML;
      if (completed.some(d => d.id === previous)) audit.value = previous;
    }
    if (ask) {
      const previous = ask.value;
      ask.innerHTML = `<option value="">All indexed documents</option>` + completed.map(d => `<option value="${escapeHTML(d.id)}">${escapeHTML(d.filename || d.id)}</option>`).join("");
      if (completed.some(d => d.id === previous)) ask.value = previous;
    }
    if (compOrig) {
      const previous = compOrig.value;
      compOrig.innerHTML = optionsHTML;
      if (completed.some(d => d.id === previous)) compOrig.value = previous;
    }
    if (compRev) {
      const previous = compRev.value;
      compRev.innerHTML = optionsHTML;
      if (completed.some(d => d.id === previous)) compRev.value = previous;
    }
  }
  $("document-list").addEventListener("click", async e => {
    const auditBtn = e.target.closest(".audit-this");
    const copyBtn = e.target.closest(".copy-id");
    if (auditBtn) { $("audit-document").value = auditBtn.dataset.id; go("audit"); $("audit-document").value = auditBtn.dataset.id; }
    if (copyBtn) { try { await navigator.clipboard.writeText(copyBtn.dataset.id); toast("Document ID copied."); } catch { toast(copyBtn.dataset.id); } }
  });
  $("recent-docs").addEventListener("click", e => {
    const btn = e.target.closest(".audit-this"); if (btn) { go("audit"); $("audit-document").value = btn.dataset.id; }
    const goBtn = e.target.closest("[data-go]"); if (goBtn) go(goBtn.dataset.go);
  });
  $("document-search").addEventListener("input", renderDocuments);

  const drop = $("drop-zone"), fileInput = $("file-input");
  ["dragenter","dragover"].forEach(evt => drop.addEventListener(evt, e => { e.preventDefault(); drop.classList.add("dragover"); }));
  ["dragleave","drop"].forEach(evt => drop.addEventListener(evt, e => { e.preventDefault(); drop.classList.remove("dragover"); }));
  drop.addEventListener("drop", e => uploadFiles(e.dataTransfer.files));
  fileInput.addEventListener("change", () => { uploadFiles(fileInput.files); fileInput.value = ""; });
  async function uploadFiles(fileList) {
    const files = [...fileList];
    if (!files.length) return;
    const invalid = files.filter(f => !f.name.toLowerCase().endsWith(".pdf"));
    if (invalid.length) { toast("Only PDF files are supported."); return; }
    $("upload-progress").classList.remove("hidden");
    $("upload-status").textContent = `Uploading ${files.length} PDF file${files.length === 1 ? "" : "s"}…`;
    try {
      const form = new FormData(); files.forEach(f => form.append("files", f));
      const result = await request("ingest", { method:"POST", body:form });
      const ids = result.document_ids || [];
      for (let i = 0; i < ids.length; i++) {
        const doc = { id: ids[i], filename: files[i]?.name || "Contract.pdf", status: "completed", page_count: null };
        try {
          const detail = await request(`documents/${encodeURIComponent(ids[i])}`);
          Object.assign(doc, { filename: detail.filename || doc.filename, status: String(detail.status || "completed").toLowerCase(), page_count: detail.page_count ?? null });
        } catch (err) { console.warn("Could not fetch document metadata:", err.message); }
        state.documents.push(doc);
      }
      renderDocuments(); toast(result.message || `Uploaded ${ids.length} document(s).`);
      if (!ids.length) toast("Upload returned no document IDs. Check the API response.");
    } catch (err) {
      toast(`Upload failed: ${err.message}`);
      console.error(err);
    } finally { $("upload-progress").classList.add("hidden"); }
  }

  $("run-audit").addEventListener("click", async () => {
    const documentId = $("audit-document").value;
    if (!documentId) { $("audit-error").textContent = "Choose a processed document first."; $("audit-error").classList.remove("hidden"); return; }
    const btn = $("run-audit"); btn.disabled = true; btn.textContent = "Auditing…";
    $("audit-error").classList.add("hidden");
    try {
      const result = await request(`audit?use_llm=${$("audit-method").value}`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({document_id:documentId}) });
      state.findings = result.findings || []; state.activeAudit = result;
      const verifiedCount = result.verified_findings ?? state.findings.filter(f => f.evidence_verified).length;
      const reviewCount = result.review_required_count ?? state.findings.filter(f => f.review_required).length;
      $("audit-summary").innerHTML = `<span><strong>${result.total_findings ?? state.findings.length}</strong> finding(s)</span> · <span style="color:#19876b"><strong>${verifiedCount}</strong> verified</span>${reviewCount ? ` · <span style="color:#b46b0a"><strong>${reviewCount}</strong> need review</span>` : ""} · <span class="muted">Document ${String(documentId).slice(0,8)}…</span>`;
      $("risk-score").textContent = result.risk_score !== undefined && result.risk_score !== null ? result.risk_score : "—";
      $("risk-score-box").classList.remove("hidden");
      if (result.classification) {
        renderClassification(result.classification, documentId);
      } else {
        $("classification-card").classList.add("hidden");
      }
      renderAuditResults(state.findings); updateStats(); toast("Audit completed.");
    } catch (err) {
      $("audit-error").textContent = `Audit failed: ${err.message}`; $("audit-error").classList.remove("hidden"); console.error(err);
    } finally { btn.disabled = false; btn.innerHTML = 'Run risk audit <span>→</span>'; }
  });

  const CONTRACT_TYPES_LIST = [
    { value: "nda", label: "Non-Disclosure Agreement (NDA)" },
    { value: "employment", label: "Employment Agreement" },
    { value: "service", label: "Service Agreement" },
    { value: "contractor", label: "Freelance / Contractor Agreement" },
    { value: "lease", label: "Lease or Rental Agreement" },
    { value: "sales", label: "Sales or Purchase Agreement" },
    { value: "hire_purchase", label: "Hire-Purchase Agreement" },
    { value: "loan", label: "Loan or Financing Agreement" },
    { value: "partnership", label: "Partnership Agreement" },
    { value: "indemnity", label: "Indemnity Agreement" },
    { value: "licensing", label: "Licensing Agreement" },
    { value: "other", label: "Other Agreement" },
    { value: "unknown", label: "Unknown / Needs Review" },
  ];

  function renderClassification(c, documentId) {
    const card = $("classification-card");
    if (!c) { card.classList.add("hidden"); return; }
    card.classList.remove("hidden");

    const typeLabel = c.contract_type_label || (c.contract_type || "Unknown").replaceAll("_", " ");
    const confPercent = Math.round((c.confidence || 0) * 100);
    const isOverride = c.classified_by === "user_override";
    const methodLabel = isOverride ? "User confirmed" : (c.classified_by === "llm" ? "AI Classified" : "Rule Classified");
    const methodClass = isOverride ? "override" : (c.review_required ? "review" : "");

    let secBadges = "";
    if (c.secondary_types && c.secondary_types.length) {
      secBadges = c.secondary_types.map(s => `<span class="class-badge" style="background:#eef4fd;color:#1e40af" title="Mixed-purpose contract secondary possibility">+ ${escapeHTML(s.replaceAll("_", " "))}</span>`).join(" ");
    } else {
      secBadges = `<span class="class-badge" style="background:#f1f5f9;color:#475569" title="Single-purpose agreement (standard ancillary clauses integrated)">Single-Purpose Agreement</span>`;
    }

    let secDetailsHTML = "";
    if (c.secondary_classifications && c.secondary_classifications.length) {
      secDetailsHTML = `
        <div class="secondary-classification-box" style="margin-top:14px;padding:12px 14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px">
          <div style="font-size:11px;font-weight:700;color:#334155;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px">Secondary / Mixed-Purpose Possibilities</div>
          ${c.secondary_classifications.map(s => `
            <div style="margin-bottom:10px;padding-bottom:8px;border-bottom:1px dashed #e2e8f0">
              <div style="display:flex;align-items:center;gap:8px">
                <strong style="color:#0f172a">+ ${escapeHTML(s.contract_type_label || s.contract_type)}</strong>
                <span class="class-badge" style="font-size:11px">Confidence: ${Math.round((s.confidence || 0) * 100)}%</span>
              </div>
              ${s.evidence_text ? `<blockquote class="classification-quote" style="margin:4px 0 2px;font-size:12px">“${escapeHTML(s.evidence_text)}”</blockquote>` : ""}
              ${s.reasoning ? `<div style="font-size:12px;color:#64748b;margin-top:2px">${escapeHTML(s.reasoning)}</div>` : ""}
            </div>
          `).join("")}
          <div style="font-size:11px;color:#64748b;margin-top:4px"><em>Note: Requires meaningful supporting signals (e.g. dual titles or standalone schedules). Standard ancillary clauses are integrated into the primary agreement.</em></div>
        </div>
      `;
    } else if (c.secondary_types && c.secondary_types.length) {
      secDetailsHTML = `
        <div class="secondary-classification-box" style="margin-top:14px;padding:12px 14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px">
          <div style="font-size:11px;font-weight:700;color:#334155;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:6px">Secondary / Mixed-Purpose Possibilities</div>
          ${c.secondary_types.map(s => `
            <div style="margin-bottom:6px"><strong style="color:#0f172a">+ ${escapeHTML(s.replaceAll("_", " "))}</strong></div>
          `).join("")}
        </div>
      `;
    }

    let warningHTML = "";
    if (c.review_required) {
      warningHTML = `<div class="classification-warning"><span>⚠️</span><span><strong>Human review recommended:</strong> ${escapeHTML(c.review_reason || "Classification is uncertain or mixed-purpose.")}</span></div>`;
    }

    let quoteHTML = "";
    if (c.evidence_text) {
      quoteHTML = `
        <div style="font-size:11px;font-weight:600;color:#64748b;text-transform:uppercase;margin-top:10px;margin-bottom:2px">Primary Classification Evidence:</div>
        <blockquote class="classification-quote">“${escapeHTML(c.evidence_text)}”</blockquote>
      `;
    }

    let checksHTML = "";
    if (c.relevant_risk_categories && c.relevant_risk_categories.length) {
      checksHTML = `<div class="classification-checks-row"><span>Tailored Risk Checks:</span> ${c.relevant_risk_categories.map(k => `<span class="check-chip">${escapeHTML(k.replaceAll("_", " "))}</span>`).join(" ")}</div>`;
    }

    const selectOptions = CONTRACT_TYPES_LIST.map(opt => `<option value="${opt.value}" ${opt.value === c.contract_type ? "selected" : ""}>${opt.label}</option>`).join("");

    card.innerHTML = `
      <section class="classification-panel">
        <div class="classification-top">
          <div class="classification-title-wrap">
            <div class="classification-icon">📋</div>
            <div>
              <div class="eyebrow" style="margin-bottom:2px">PRIMARY CONTRACT TYPE</div>
              <div class="classification-name">${escapeHTML(typeLabel)}</div>
            </div>
          </div>
          <div class="classification-meta-badges">
            <span class="class-badge ${methodClass}">● ${escapeHTML(methodLabel)}</span>
            <span class="class-badge" title="Confidence estimate based on structural signals and verified evidence. Not a calibrated statistical probability.">Confidence: ${confPercent}% (Estimate)</span>
            ${secBadges}
          </div>
        </div>
        <div class="classification-body">
          ${warningHTML}
          <div class="classification-reason">${escapeHTML(c.reasoning || "Contract type identified based on structural preamble and title cues.")}</div>
          ${quoteHTML}
          ${secDetailsHTML}
          ${checksHTML}
          <div class="classification-override-row">
            <span>Incorrect category?</span>
            <select id="override-type-select">${selectOptions}</select>
            <button class="secondary-btn" id="confirm-type-btn">Confirm / Change Type</button>
          </div>
        </div>
      </section>
    `;

    $("confirm-type-btn").addEventListener("click", async () => {
      const newType = $("override-type-select").value;
      const confirmBtn = $("confirm-type-btn");
      confirmBtn.disabled = true; confirmBtn.textContent = "Updating…";
      try {
        const updated = await request(`documents/${documentId}/classification/override`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ contract_type: newType, reason: "Manual user selection from UI" })
        });
        toast("Contract type updated. Re-running audit with updated checks…");
        renderClassification(updated, documentId);
        $("run-audit").click();
      } catch (err) {
        toast(`Failed to update type: ${err.message}`);
        confirmBtn.disabled = false; confirmBtn.textContent = "Confirm / Change Type";
      }
    });
  }
  function formatCategory(cat) {
    if (!cat) return "General Commercial";
    const map = {
      financial_exposure: "Financial Exposure",
      operational_disruption: "Operational Disruption",
      data_privacy_security: "Data Privacy & Security",
      compliance_governance: "Compliance & Governance",
      restrictive_covenants: "Restrictive Covenants",
      commercial_terms: "Commercial Terms"
    };
    return map[cat] || cat.replace(/_/g, " ").replace(/\b\w/g, l => l.toUpperCase());
  }

  function renderAuditResults(findings) {
    const container = $("audit-results");
    if (!findings.length) {
      container.innerHTML = `<div class="panel empty-results"><span class="empty-icon">✓</span><h3>No findings returned</h3><p>The audit returned no findings. This does not guarantee that the contract is risk-free.</p></div>`;
      return;
    }
    container.innerHTML = findings.map(f => {
      const severity = String(f.severity || "medium").toLowerCase();
      const title = f.title || (f.finding_type || "Potential risk").replaceAll("_", " ");
      const isVerified = Boolean(f.evidence_verified);
      const matchType = f.evidence_match_type || (isVerified ? "exact" : "unverified");
      const page = f.page_number ?? f.page;
      const meta = f.finding_metadata || {};

      // Decoupled evidence confidence
      const rawConf = f.evidence_confidence ?? f.confidence;
      const confidence = rawConf !== undefined && rawConf !== null ? Math.round(rawConf * 100) : null;

      // Structured severity attributes
      const impactCat = f.impact_category || meta.impact_category || "commercial_terms";
      const isContextDep = Boolean(f.context_dependent ?? meta.context_dependent);
      const isReviewReq = Boolean(f.review_required ?? meta.review_required);
      const reviewReason = f.review_reason || meta.review_reason || "";
      const severityReason = f.severity_reason || meta.severity_reason || meta.severity_justification || "";

      let verBadge = "";
      if (isVerified) {
        const matchLabel = matchType === "normalized" ? "Verified (Normalized)" : "Evidence verified";
        verBadge = `<span class="verification-badge verified" title="Quotation was verified verbatim in original contract text.">✓ ${escapeHTML(matchLabel)}</span>`;
      } else {
        verBadge = `<span class="verification-badge unverified" title="Quotation could not be confirmed in source text.">⚠️ Unverified</span>`;
      }

      let locPill = "";
      if (page !== null && page !== undefined) {
        const offsetText = (f.char_start !== null && f.char_start !== undefined) ? ` [chars ${f.char_start}–${f.char_end}]` : "";
        locPill = `<span class="location-pill" title="Verified source location in original document">📄 Page ${escapeHTML(page)}${escapeHTML(offsetText)}</span>`;
      } else {
        locPill = `<span class="location-pill muted-pill" title="Page location could not be confirmed">📄 Page unconfirmed</span>`;
      }

      let confPill = "";
      if (confidence !== null) {
        confPill = `<span class="confidence-pill" title="Evidence text match confidence (0-100%). Kept distinct from legal risk severity.">Evidence Match: ${confidence}%</span>`;
      }

      const isCrossClause = Boolean(f.is_cross_clause || meta.is_cross_clause || (f.evidence_passages && f.evidence_passages.length > 0));
      const crossBadge = isCrossClause ? `<span class="cross-clause-badge" title="This finding identifies an interaction or conflict between multiple clauses">⚡ Cross-Clause</span>` : "";

      const categoryChip = `<span class="category-chip ${escapeHTML(impactCat)}" title="Impact Category: ${escapeHTML(formatCategory(impactCat))}">📂 ${escapeHTML(formatCategory(impactCat))}</span>`;
      const contextPill = isContextDep ? `<span class="context-pill" title="This clause is context-dependent. Its legal/commercial impact depends on your organization's location, size, and operational setup.">🌐 Context-Dependent</span>` : "";
      const reviewPill = isReviewReq ? `<span class="review-pill" title="${escapeHTML(reviewReason || 'Human legal review recommended')}">⚠️ Review Required</span>` : "";

      const isConsolidated = Boolean(meta.consolidated);
      const consolCount = meta.consolidation_count || 1;

      let consolPill = "";
      let consolBannerHTML = "";
      if (isConsolidated && consolCount > 1) {
        consolPill = `<span class="consolidated-pill" title="${escapeHTML(meta.severity_justification || 'Consolidated duplicate detections')}">🔗 Consolidated (${escapeHTML(consolCount)})</span>`;

        const otherTitles = (meta.original_titles || []).filter(t => t && t.toLowerCase() !== title.toLowerCase());
        const otherTypes = (meta.original_finding_types || []).filter(t => t && t.toLowerCase() !== (f.finding_type || "").toLowerCase());
        const mergedList = otherTitles.length ? otherTitles.join(", ") : otherTypes.join(", ");
        const mergedNote = mergedList ? ` Detected as: <em>${escapeHTML(mergedList)}</em>.` : "";

        consolBannerHTML = `<div class="consolidated-banner"><span>🔗</span><div><strong>Consolidated Risk:</strong> ${escapeHTML(meta.severity_justification || `Unified ${consolCount} duplicate detections into this verified finding.`)}${mergedNote}</div></div>`;
      }

      let reviewBannerHTML = "";
      if (isReviewReq) {
        reviewBannerHTML = `<div class="review-banner"><span>⚠️</span><div><strong>Human Review Required:</strong> ${escapeHTML(reviewReason || 'Contractual language is ambiguous, contradictory, or requires context-specific legal interpretation.')}</div></div>`;
      }

      let interactionHTML = "";
      if (f.interaction_explanation) {
        interactionHTML = `<div class="interaction-explanation-banner"><span>⚡</span><div><strong>Cross-Clause Interaction:</strong> ${escapeHTML(f.interaction_explanation)}</div></div>`;
      }

      let severityReasonHTML = "";
      if (severityReason) {
        severityReasonHTML = `<div class="severity-reason-banner"><span>⚖️</span><div><strong>Severity Calibration:</strong> ${escapeHTML(severityReason)}</div></div>`;
      }

      let evidenceHTML = "";
      if (isCrossClause && f.evidence_passages && f.evidence_passages.length > 0) {
        evidenceHTML = `<div class="cross-passages-container"><div class="cross-passages-heading">INTERACTING SOURCE CLAUSES (${f.evidence_passages.length} PASSAGES)</div>` +
          f.evidence_passages.map((p, idx) => {
            const pHead = p.heading ? escapeHTML(p.heading) : (p.clause_id ? `Clause ${escapeHTML(p.clause_id)}` : `Clause ${idx + 1}`);
            const pPage = p.page_number ? `Page ${escapeHTML(p.page_number)}` : "Page unconfirmed";
            const pOffset = (p.char_start !== null && p.char_start !== undefined) ? ` [chars ${p.char_start}–${p.char_end}]` : "";
            const pVer = p.verified ? `<span class="passage-ver-pill verified">✓ Verified</span>` : `<span class="passage-ver-pill unverified">⚠️ Unverified</span>`;
            return `<div class="cross-passage-card"><div class="cross-passage-top"><span class="cross-passage-title">📌 ${pHead} (${pPage}${pOffset})</span>${pVer}</div><blockquote>“${escapeHTML(p.text)}”</blockquote></div>`;
          }).join("") + `</div>`;
      } else if (isVerified && f.evidence_text) {
        evidenceHTML = `<div class="evidence-box verified-box"><div class="evidence-label">✓ VERIFIED CONTRACT EVIDENCE ${page ? `(PAGE ${escapeHTML(page)})` : ""}</div><blockquote>“${escapeHTML(f.evidence_text)}”</blockquote></div>`;
      } else {
        evidenceHTML = `<div class="evidence-box unverified-box"><div class="evidence-label">⚠️ UNVERIFIED EVIDENCE · REQUIRES HUMAN REVIEW</div><p class="unverified-note">${escapeHTML(reviewReason || "Quotation could not be confirmed verbatim in source text. Verify this finding manually before making legal decisions.")}</p>${f.evidence_text ? `<blockquote class="unverified-quote">Cited passage: “${escapeHTML(f.evidence_text)}”</blockquote>` : ""}</div>`;
      }

      const riskExpHTML = (f.risk_explanation && !f.interaction_explanation) ? `<div class="risk-explanation"><strong>Why this is a risk:</strong> ${escapeHTML(f.risk_explanation)}</div>` : "";
      const recHTML = f.recommendation ? `<div class="recommendation"><strong>Suggested next step:</strong> ${escapeHTML(f.recommendation)}</div>` : "";

      return `<article class="finding-card"><div class="finding-head"><div class="finding-head-left"><span class="severity-badge ${escapeHTML(severity)}">${escapeHTML(severity)}</span><div class="finding-title">${escapeHTML(title)}</div></div><div class="finding-meta-pills">${crossBadge}${categoryChip}${contextPill}${reviewPill}${verBadge}${locPill}${confPill}${consolPill}</div></div><p class="finding-description">${escapeHTML(f.description || "No description provided.")}</p>${severityReasonHTML}${interactionHTML}${reviewBannerHTML}${consolBannerHTML}${evidenceHTML}${riskExpHTML}${recHTML}</article>`;
    }).join("");
  }

  function appendMessage(role, html) {
    const wrap = document.createElement("div");
    wrap.className = role === "user" ? "user-message" : "assistant-message";
    wrap.innerHTML = role === "user" ? `<div class="message-content">${html}</div><div class="message-avatar">R</div>` : `<div class="message-avatar">✳</div><div class="message-content">${html}</div>`;
    $("chat-messages").appendChild(wrap); $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
    return wrap;
  }
  document.querySelectorAll("[data-question]").forEach(btn => btn.addEventListener("click", () => { $("question-input").value = btn.dataset.question; $("question-input").focus(); }));
  $("ask-form").addEventListener("submit", async e => {
    e.preventDefault();
    const question = $("question-input").value.trim(); if (!question) return;
    appendMessage("user", escapeHTML(question)); $("question-input").value = "";
    const loading = appendMessage("assistant", `<span class="muted">Searching indexed contract text…</span>`);
    try {
      // The exact request/response schema will be confirmed against app/api/ask.py.
      const body = { question };
      if ($("ask-document").value) body.document_ids = [$("ask-document").value];
      const result = await request("ask", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body) });
      const answer = result.answer || result.response || result.message || JSON.stringify(result);
      let citations = result.citations || result.sources || [];
      const citationHTML = Array.isArray(citations) && citations.length ? `<div class="evidence-box" style="margin-top:10px"><div class="evidence-label">SOURCES</div>${citations.map(c => `<p>${escapeHTML(c.filename || c.document_id || c.source || "Document")} ${c.page_number ? `· Page ${escapeHTML(c.page_number)}` : ""}<br>${escapeHTML(c.text || c.evidence_text || "")}</p>`).join("<hr>")}</div>` : `<p class="muted" style="margin-top:10px">No source citations were returned. Verify this answer against the original contract.</p>`;
      loading.querySelector(".message-content").innerHTML = `<p>${escapeHTML(answer)}</p>${citationHTML}`;
    } catch (err) {
      loading.querySelector(".message-content").innerHTML = `<strong>Could not get an answer</strong><p>${escapeHTML(err.message)}</p><p class="muted">Ensure your LLM provider API key (GEMINI_API_KEY or OPENAI_API_KEY) is configured and the document is indexed.</p>`;
      console.error(err);
    }
  });

  // Phase 3: Version Comparison Implementation
  state.activeComparison = null;
  state.clauseFilter = "all";
  state.riskFilter = "all";

  $("document-list").addEventListener("click", e => {
    const compBtn = e.target.closest(".compare-this");
    if (compBtn) {
      go("compare");
      const docId = compBtn.dataset.id;
      if ($("compare-orig-doc")) $("compare-orig-doc").value = docId;
      toast("Set as original contract version.");
    }
  });

  $("run-compare").addEventListener("click", async () => {
    const errBox = $("compare-error");
    errBox.classList.add("hidden");
    const origFile = $("compare-orig-file").files[0];
    const revFile = $("compare-rev-file").files[0];
    const origDocId = $("compare-orig-doc").value;
    const revDocId = $("compare-rev-doc").value;
    const useLLM = $("compare-use-llm").checked;
    const btn = $("run-compare");

    if (!origFile && !origDocId) {
      errBox.textContent = "Please select or upload an original contract version.";
      errBox.classList.remove("hidden");
      return;
    }
    if (!revFile && !revDocId) {
      errBox.textContent = "Please select or upload a revised contract version.";
      errBox.classList.remove("hidden");
      return;
    }
    if (!origFile && !revFile && origDocId === revDocId) {
      errBox.textContent = "Cannot compare a document with itself. Please select two distinct versions.";
      errBox.classList.remove("hidden");
      return;
    }

    btn.disabled = true;
    btn.innerHTML = `Comparing versions… <span class="spinner" style="display:inline-block;width:12px;height:12px;margin-left:5px"></span>`;

    try {
      let result;
      if (origFile || revFile) {
        if (!origFile || !revFile) {
          throw new Error("Both original and revised PDF files must be provided when uploading directly.");
        }
        const formData = new FormData();
        formData.append("original_file", origFile);
        formData.append("revised_file", revFile);
        formData.append("use_llm_for_audit", useLLM ? "true" : "false");
        result = await request("compare/upload", { method: "POST", body: formData });
        // Refresh documents library with new uploads
        await loadDocumentsFromBackend();
      } else {
        const body = {
          original_document_id: origDocId,
          revised_document_id: revDocId,
          use_llm_for_audit: useLLM
        };
        result = await request("compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body)
        });
      }

      state.activeComparison = result;
      renderComparisonResults(result);
      toast("Version comparison completed.");
    } catch (err) {
      errBox.textContent = `Comparison failed: ${err.message}`;
      errBox.classList.remove("hidden");
      console.error(err);
    } finally {
      btn.disabled = false;
      btn.innerHTML = `Compare versions <span>⇄</span>`;
    }
  });

  function renderComparisonResults(res) {
    if (!res || !res.summary) return;
    $("compare-empty").classList.add("hidden");
    $("compare-results-container").classList.remove("hidden");

    const sum = res.summary;
    const delta = sum.risk_score_delta ?? 0;
    const deltaClass = delta < 0 ? "reduced" : delta > 0 ? "increased" : "neutral";
    const deltaSign = delta > 0 ? `+${delta}` : `${delta}`;

    $("compare-summary-meta").innerHTML = `Comparing <strong>${escapeHTML(res.original_document.filename)}</strong> (${escapeHTML(String(res.original_document.document_id).slice(0,8))}…) vs <strong>${escapeHTML(res.revised_document.filename)}</strong> (${escapeHTML(String(res.revised_document.document_id).slice(0,8))}…)`;

    $("compare-summary-cards").innerHTML = `
      <div class="compare-metric-card">
        <div class="compare-metric-top"><span>Aligned clauses</span><span>▤</span></div>
        <div class="compare-metric-num">${sum.total_aligned_clauses}</div>
        <div class="compare-metric-sub">${sum.modified_clauses_count} modified · ${sum.unchanged_clauses_count} unchanged</div>
      </div>
      <div class="compare-metric-card">
        <div class="compare-metric-top"><span>Added clauses</span><span style="color:#166534">＋</span></div>
        <div class="compare-metric-num" style="color:#166534">${sum.added_clauses_count}</div>
        <div class="compare-metric-sub">Newly drafted sections</div>
      </div>
      <div class="compare-metric-card">
        <div class="compare-metric-top"><span>Removed clauses</span><span style="color:#991b1b">−</span></div>
        <div class="compare-metric-num" style="color:#991b1b">${sum.removed_clauses_count}</div>
        <div class="compare-metric-sub">Deleted from revised text</div>
      </div>
      <div class="compare-metric-card">
        <div class="compare-metric-top"><span>Reordered / Renumbered</span><span style="color:#5b21b6">⇅</span></div>
        <div class="compare-metric-num" style="color:#5b21b6">${sum.reordered_clauses_count}</div>
        <div class="compare-metric-sub">Shifted section positions</div>
      </div>
      <div class="compare-metric-card">
        <div class="compare-metric-top"><span>Risk Score Shift</span><span class="risk-delta-badge ${deltaClass}">Δ ${deltaSign} pts</span></div>
        <div class="compare-metric-num">${sum.original_risk_score ?? "—"} → ${sum.revised_risk_score ?? "—"}</div>
        <div class="compare-metric-sub">${sum.introduced_risks_count} introduced · ${sum.removed_risks_count} resolved</div>
      </div>
    `;

    // Counts on filter buttons
    $("cnt-r-all").textContent = res.risk_diffs.length;
    $("cnt-r-intro").textContent = res.risk_diffs.filter(r => r.change_type === "introduced").length;
    $("cnt-r-rem").textContent = res.risk_diffs.filter(r => r.change_type === "removed").length;
    $("cnt-r-mod").textContent = res.risk_diffs.filter(r => r.change_type === "modified_severity").length;
    $("cnt-r-unch").textContent = res.risk_diffs.filter(r => r.change_type === "unchanged").length;

    $("cnt-c-all").textContent = res.clause_alignments.length;
    $("cnt-c-mod").textContent = res.clause_alignments.filter(c => c.change_type === "modified").length;
    $("cnt-c-add").textContent = res.clause_alignments.filter(c => c.change_type === "added").length;
    $("cnt-c-rem").textContent = res.clause_alignments.filter(c => c.change_type === "removed").length;
    $("cnt-c-reord").textContent = res.clause_alignments.filter(c => c.is_reordered).length;
    $("cnt-c-unch").textContent = res.clause_alignments.filter(c => c.change_type === "unchanged").length;

    renderRiskDiffsList();
    renderClauseAlignmentsList();
  }

  function renderRiskDiffsList() {
    if (!state.activeComparison) return;
    const filter = state.riskFilter;
    const list = state.activeComparison.risk_diffs.filter(r => filter === "all" || r.change_type === filter);
    const container = $("risk-diffs-list");

    if (!list.length) {
      container.innerHTML = `<div class="panel empty-results compact" style="min-height:90px"><p class="muted">No risk findings match filter '${escapeHTML(filter)}'.</p></div>`;
      return;
    }

    container.innerHTML = list.map(r => {
      const origSev = r.original_severity || "none";
      const revSev = r.revised_severity || "none";
      const sevShiftHTML = r.change_type === "introduced"
        ? `<span class="sev-pill ${escapeHTML(revSev)}">${escapeHTML(revSev)}</span> (Newly introduced)`
        : r.change_type === "removed"
        ? `<span class="sev-pill ${escapeHTML(origSev)}">${escapeHTML(origSev)}</span> → <span class="sev-pill none">RESOLVED</span>`
        : `<span class="sev-pill ${escapeHTML(origSev)}">${escapeHTML(origSev)}</span> → <span class="sev-pill ${escapeHTML(revSev)}">${escapeHTML(revSev)}</span>`;

      const evidenceHTML = (r.original_evidence || r.revised_evidence) ? `
        <div class="risk-diff-evidence-grid">
          <div class="risk-diff-evidence-col">
            <strong>ORIGINAL EVIDENCE ${r.original_page ? `(PAGE ${escapeHTML(r.original_page)})` : ""}</strong>
            ${r.original_evidence ? `<blockquote>“${escapeHTML(r.original_evidence)}”</blockquote>` : `<span class="clause-absent-note">No evidence (absent in original)</span>`}
          </div>
          <div class="risk-diff-evidence-col">
            <strong>REVISED EVIDENCE ${r.revised_page ? `(PAGE ${escapeHTML(r.revised_page)})` : ""}</strong>
            ${r.revised_evidence ? `<blockquote>“${escapeHTML(r.revised_evidence)}”</blockquote>` : `<span class="clause-absent-note">No evidence (resolved / absent)</span>`}
          </div>
        </div>
      ` : "";

      return `
        <article class="risk-diff-card">
          <div class="risk-diff-top">
            <span class="risk-diff-type ${escapeHTML(r.change_type)}">${escapeHTML(r.change_type.replaceAll("_"," "))}</span>
            <div class="finding-title">${escapeHTML(r.title)}</div>
            <div class="severity-shift-row" style="margin-left:auto">${sevShiftHTML}</div>
          </div>
          <p class="finding-description">${escapeHTML(r.description)}</p>
          <div class="risk-diff-explanation"><strong>Analytical context:</strong> ${escapeHTML(r.explanation)}</div>
          ${evidenceHTML}
          ${r.recommendation ? `<div class="recommendation"><strong>Next step:</strong> ${escapeHTML(r.recommendation)}</div>` : ""}
        </article>
      `;
    }).join("");
  }

  function renderClauseAlignmentsList() {
    if (!state.activeComparison) return;
    const filter = state.clauseFilter;
    const list = state.activeComparison.clause_alignments.filter(c => {
      if (filter === "all") return true;
      if (filter === "reordered") return c.is_reordered;
      return c.change_type === filter;
    });
    const container = $("clause-alignments-list");

    if (!list.length) {
      container.innerHTML = `<div class="panel empty-results compact" style="min-height:90px"><p class="muted">No clauses match filter '${escapeHTML(filter)}'.</p></div>`;
      return;
    }

    container.innerHTML = list.map(a => {
      const orig = a.original_clause;
      const rev = a.revised_clause;
      const simPercent = Math.round(a.similarity_score * 100);

      const reorderedBadge = a.is_reordered ? `<span class="reordered-pill">⇅ REORDERED / RENUMBERED</span>` : "";
      const uncertainBadge = a.uncertain_alignment ? `<span class="uncertain-pill" title="${escapeHTML(a.uncertainty_reason || 'Uncertain alignment')}">⚠️ UNCERTAIN ALIGNMENT</span>` : "";

      const subTagsHTML = a.substantive_changes && a.substantive_changes.length
        ? `<div class="substantive-tags">${a.substantive_changes.map(t => `<span class="sub-tag">${escapeHTML(t)}</span>`).join("")}</div>`
        : "";

      const diffBannerHTML = (a.diff_summary && a.change_type !== "unchanged") ? `
        <div class="diff-summary-banner">
          <div><strong>Change summary:</strong> ${escapeHTML(a.diff_summary)}${subTagsHTML}</div>
        </div>
      ` : "";

      return `
        <article class="comparison-card">
          <div class="comparison-card-head">
            <div class="comparison-card-head-left">
              <span class="change-badge ${escapeHTML(a.change_type)}">${escapeHTML(a.change_type)}</span>
              ${reorderedBadge}
              ${uncertainBadge}
              <span class="sim-score-pill">Similarity: ${simPercent}%</span>
            </div>
            <div style="font-size:9px;color:#94a3b8">${escapeHTML(a.alignment_id)}</div>
          </div>
          ${diffBannerHTML}
          <div class="comparison-grid">
            <div class="clause-col original">
              <div class="clause-col-header">
                <strong>${orig ? escapeHTML(orig.heading || "Untitled Section") : "—"}</strong>
                <span>${orig ? `Page ${escapeHTML(orig.page_number ?? 1)} · Offsets ${orig.char_start}–${orig.char_end}` : ""}</span>
              </div>
              ${orig ? `<blockquote>${escapeHTML(orig.text || "")}</blockquote>` : `<div class="clause-absent-note">[Clause was not present in original agreement]</div>`}
            </div>
            <div class="clause-col revised">
              <div class="clause-col-header">
                <strong>${rev ? escapeHTML(rev.heading || "Untitled Section") : "—"}</strong>
                <span>${rev ? `Page ${escapeHTML(rev.page_number ?? 1)} · Offsets ${rev.char_start}–${rev.char_end}` : ""}</span>
              </div>
              ${rev ? `<blockquote>${escapeHTML(rev.text || "")}</blockquote>` : `<div class="clause-absent-note">[Clause was removed in revised draft]</div>`}
            </div>
          </div>
        </article>
      `;
    }).join("");
  }

  // Filter click handlers
  $("risk-diff-filters").addEventListener("click", e => {
    const btn = e.target.closest("[data-rfilter]");
    if (!btn) return;
    $("risk-diff-filters").querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.riskFilter = btn.dataset.rfilter;
    renderRiskDiffsList();
  });

  $("clause-align-filters").addEventListener("click", e => {
    const btn = e.target.closest("[data-cfilter]");
    if (!btn) return;
    $("clause-align-filters").querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    state.clauseFilter = btn.dataset.cfilter;
    renderClauseAlignmentsList();
  });

  async function loadDocumentsFromBackend() {
    try {
      const docs = await request("documents");
      if (Array.isArray(docs)) {
        state.documents = docs;
        renderDocuments();
      }
    } catch (e) {
      console.warn("Could not load documents from backend:", e.message);
    }
  }

  $("test-connection").addEventListener("click", async () => {
    const value = $("api-url").value.trim().replace(/\/+$/, "");
    if (!value) { $("settings-message").textContent = "Enter an API URL."; return; }
    const previous = state.apiBase; state.apiBase = value;
    const connected = await checkConnection();
    $("settings-message").textContent = connected ? "Connection successful." : "Could not connect. Check that FastAPI is running and the URL is correct.";
    if (!connected) state.apiBase = previous;
    else loadDocumentsFromBackend();
  });
  $("save-settings").addEventListener("click", async () => {
    const value = $("api-url").value.trim().replace(/\/+$/, "");
    if (!/^https?:\/\/.+/.test(value)) { $("settings-message").textContent = "Enter a valid http:// or https:// URL."; return; }
    state.apiBase = value; localStorage.setItem("contractrisk_api_base", value);
    const connected = await checkConnection();
    $("settings-message").textContent = connected ? "Settings saved. API is reachable." : "Settings saved, but the API could not be reached.";
    toast("API settings saved.");
    if (connected) loadDocumentsFromBackend();
  });
  $("api-url").value = state.apiBase;

  // Initialize local UI and load documents from the backend
  renderDocuments();
  checkConnection().then(connected => {
    if (connected) loadDocumentsFromBackend();
  });
})();