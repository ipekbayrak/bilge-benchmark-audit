/* BİLGE Modelleri — Bağımsız Topluluk Kıyaslama Panosu (Static Plotly.js) */
(() => {
  "use strict";

  const JSON_FILES = [
    ["bilge9b_community_finetunes_bf16.json", "Bilge-9B 5 topluluk modeli (BF16)"],
    ["bilge9b_zeroforget_sft.json", "Bilge-9B IFEval_tr ve 4 sıfır-unutma SFT reçetesi"],
    ["bilge9b_risyasin_v01.json", "risyasin/Bilge-9B-Instruct-v0.1 (BF16)"],
    ["bilge9b_talimat_v19.json", "DenizDius/Bilge-9B-Talimat v1.9 (BF16)"],
    ["bilge9b_kts_reasoning_v3.json", "AlperKTS/KTS-Bilge-9B-Reasoning v3 Apex (BF16, think=OFF)"],
    ["bilge9b_knowledge_vs_format.json", "Bilge-9B bilgi vs. format LoRA (NF4)"],
    ["bilge9b_quant_complete.json", "Bilge-9B nicemleme (GPTQ / INT8 / NF4)"],
    ["turkishmmlu_bf16_3models.json", "TurkishMMLU 9 ders (3 taban model, BF16)"],
    ["niah_bilge9b_bf16_results.json", "Bilge-9B 2K–38K Türkçe NIAH (105 test)"],
    ["bilge_embed_enterprise_rag.json", "Bilge-embedding-1B RAG sıkıştırma (4 görev × 5 model)"],
    ["bilge_embed_longctx_v2.json", "Bilge-embedding-1B uzun belge (120→16K token)"],
    ["mteb_bilge_embedding_1b_23tasks.json", "MTEB Türkçe 23 görev sonuçları"],
    ["bilge27b_translate_full_eval.json", "Bilge-27B çift yönlü EN↔TR ve uzun paragraf"],
    ["eamt_27b_summary.json", "EA-MT-Benchmark-1375 (8-bit vs. NF4)"],
  ];

  // Refined, restrained editorial palette (colorblind-safe)
  const PALETTE = {
    "BILGEM-AI/Bilge-embedding-1B": "#0f766e",
    "Qwen/Qwen3-Embedding-4B": "#2563eb",
    "intfloat/multilingual-e5-large-instruct": "#c2410c",
    "BAAI/bge-m3": "#6d28d9",
    "Qwen/Qwen3-Embedding-0.6B": "#64748b",
  };

  const EMBED_SHORT = {
    "BILGEM-AI/Bilge-embedding-1B": "Bilge-embedding-1B (1.3B)",
    "Qwen/Qwen3-Embedding-4B": "Qwen3-Embedding-4B (4.0B)",
    "intfloat/multilingual-e5-large-instruct": "multilingual-e5-large (0.56B)",
    "BAAI/bge-m3": "bge-m3 (0.57B)",
    "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Embedding-0.6B (0.6B)",
  };

  const SUBJECT_TR = {
    Biology: "Biyoloji",
    Chemistry: "Kimya",
    Geography: "Coğrafya",
    History: "Tarih",
    Mathematics: "Matematik",
    Philosophy: "Felsefe",
    Physics: "Fizik",
    "Religion and Ethics": "Din Kültürü",
    "Turkish Language and Literature": "Edebiyat",
  };

  const MODEL_URL = {
    "BILGEM-AI/Bilge-9B-base": "https://huggingface.co/BILGEM-AI/Bilge-9B-base",
    "mesutfelat/Kervan-Bilge-9B-Instruct": "https://huggingface.co/mesutfelat/Kervan-Bilge-9B-Instruct",
    "DenizDius/Bilge-9B-Talimat (v1.9)": "https://huggingface.co/DenizDius/Bilge-9B-Talimat",
    "DenizDius/Bilge-9B-Talimat (v1.8)": "https://huggingface.co/DenizDius/Bilge-9B-Talimat",
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR": "https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR",
    "risyasin/Bilge-9B-Instruct-v0.1": "https://huggingface.co/risyasin/Bilge-9B-Instruct-v0.1",
    "tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2": "https://huggingface.co/tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2",
    "AlperKTS/KTS-Bilge-9B-Reasoning (v3 Apex)": "https://huggingface.co/AlperKTS/KTS-Bilge-9B-Reasoning",
    "AlperKTS/KTS-Bilge-9B-Reasoning (eski)": "https://huggingface.co/AlperKTS/KTS-Bilge-9B-Reasoning",
    "AlperKTS/KTS-Bilge-9B-Sohbet": "https://huggingface.co/AlperKTS/KTS-Bilge-9B-Sohbet",
    "ardacik/Bitig-Bilge-9B-Instruct-Tools": "https://huggingface.co/ardacik/Bitig-Bilge-9B-Instruct-Tools",
  };

  const PARETO_SHORT = {
    "BILGEM-AI/Bilge-9B-base": "Bilge-9B-base",
    "mesutfelat/Kervan-Bilge-9B-Instruct": "Kervan",
    "DenizDius/Bilge-9B-Talimat (v1.9)": "Talimat v1.9",
    "DenizDius/Bilge-9B-Talimat (v1.8)": "Talimat v1.8",
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR": "Kivilcim",
    "risyasin/Bilge-9B-Instruct-v0.1": "risyasin v0.1",
    "tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2": "RaceOfTech",
    "AlperKTS/KTS-Bilge-9B-Reasoning (v3 Apex)": "KTS v3 Apex",
    "AlperKTS/KTS-Bilge-9B-Reasoning (eski)": "KTS-Reas. (eski)",
    "AlperKTS/KTS-Bilge-9B-Sohbet": "KTS-Sohbet",
    "ardacik/Bitig-Bilge-9B-Instruct-Tools": "Bitig-Tools",
    "Reçete A · Tam Dizi SFT": "Reçete A",
    "Reçete B · Yalnız-Asistan SFT": "Reçete B",
    "Reçete C · Asistan + %20 Replay": "Reçete C",
    "Reçete D · WiSE-FT (0,7)": "Reçete D",
  };

  const PLOT_CFG = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
  };

  const BASE_LAYOUT = {
    font: { family: '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif', size: 12, color: "#3f3f46" },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    hoverlabel: { bgcolor: "#18181b", bordercolor: "#18181b", font: { color: "#ffffff", size: 12 } },
    xaxis: { gridcolor: "#f4f4f5", linecolor: "#e4e4e7", zeroline: false },
    yaxis: { gridcolor: "#f4f4f5", linecolor: "#e4e4e7", zeroline: false },
  };

  const state = {
    data: {},
    bilge9bRows: [],
    sortCol: "ife",
    sortDir: "desc",
    groupFilter: "all",
    searchQuery: "",
    showDetailCols: false,
    paretoY: "ife",
    activeSub: "mmlu",
    mmluShot: "0shot",
    longctxMetric: "overall",
    transMetric: "chrf_pp",
    renderedTabs: new Set(),
    renderedSubs: new Set(),
  };

  function fmt(num, digits = 2) {
    if (num === null || num === undefined || Number.isNaN(num)) return "—";
    return Number(num).toFixed(digits);
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(msg) {
    const el = document.getElementById("status-banner");
    el.textContent = msg;
    el.style.display = "block";
  }

  function mergeLayout(extra) {
    return {
      ...BASE_LAYOUT,
      ...extra,
      xaxis: { ...BASE_LAYOUT.xaxis, ...(extra.xaxis || {}) },
      yaxis: { ...BASE_LAYOUT.yaxis, ...(extra.yaxis || {}) },
    };
  }

  // ---------------------------------------------------------------------------
  // TAB 1: Bilge-9B Topluluk & SFT
  // ---------------------------------------------------------------------------
  function buildBilge9bRows() {
    const comm5 = state.data["bilge9b_community_finetunes_bf16.json"];
    const zf = state.data["bilge9b_zeroforget_sft.json"];
    const ris = state.data["bilge9b_risyasin_v01.json"];
    const t19 = state.data["bilge9b_talimat_v19.json"];
    const kts3 = state.data["bilge9b_kts_reasoning_v3.json"];
    const prevIfe = zf.part1_prev_community_ifeval || {};

    const rows = [
      {
        name: "BILGEM-AI/Bilge-9B-base",
        group: "Taban",
        arcC: 46.76,
        arcMc: 68.86,
        hs: 66.15,
        hsDiff: 0.0,
        piqa: 72.36,
        gsm: 57.77,
        gsmFlex: 58.0,
        tr0: 39.89,
        tr5: 46.44,
        ife: null,
        ifeInst: null,
      },
    ];

    for (const [mid, m] of Object.entries(comm5.models)) {
      if (m.status !== "ok") continue;
      const r = m.results;
      const hs = +(r.bilge_hellaswag_tr["acc_norm,none"] * 100).toFixed(2);
      const ifeObj = prevIfe[mid] || {};
      const displayName =
        mid === "DenizDius/Bilge-9B-Talimat"
          ? "DenizDius/Bilge-9B-Talimat (v1.8)"
          : mid === "AlperKTS/KTS-Bilge-9B-Reasoning"
            ? "AlperKTS/KTS-Bilge-9B-Reasoning (eski)"
            : mid;
      rows.push({
        name: displayName,
        group: "Topluluk",
        arcC: +(r.bilge_arc_challenge_tr["acc_norm,none"] * 100).toFixed(2),
        arcMc: +(r.bilge_arc_challenge_tr_mc["acc,none"] * 100).toFixed(2),
        hs,
        hsDiff: +(hs - 66.15).toFixed(2),
        piqa: +(r.bilge_piqa_tr["acc_norm,none"] * 100).toFixed(2),
        gsm: +(r.bilge_gsm8k_tr["exact_match,strict-match"] * 100).toFixed(2),
        gsmFlex: +(r.bilge_gsm8k_tr["exact_match,flexible-extract"] * 100).toFixed(2),
        tr0: m.turkishmmlu["0shot"].overall_acc_pct,
        tr5: m.turkishmmlu["5shot"].overall_acc_pct,
        ife: ifeObj.prompt_strict_acc ?? null,
        ifeInst: ifeObj.inst_strict_acc ?? null,
      });
    }

    for (const [mid, m] of Object.entries(zf.part1_new_community_full || {})) {
      if (m.status !== "ok") continue;
      const r = m.lm_eval;
      const hs = +(r.bilge_hellaswag_tr["acc_norm,none"] * 100).toFixed(2);
      rows.push({
        name: mid,
        group: "Topluluk",
        arcC: +(r.bilge_arc_challenge_tr["acc_norm,none"] * 100).toFixed(2),
        arcMc: +(r.bilge_arc_challenge_tr_mc["acc,none"] * 100).toFixed(2),
        hs,
        hsDiff: +(hs - 66.15).toFixed(2),
        piqa: +(r.bilge_piqa_tr["acc_norm,none"] * 100).toFixed(2),
        gsm: +(r.bilge_gsm8k_tr["exact_match,strict-match"] * 100).toFixed(2),
        gsmFlex: +(r.bilge_gsm8k_tr["exact_match,flexible-extract"] * 100).toFixed(2),
        tr0: m.turkishmmlu["0shot"].overall_acc_pct,
        tr5: m.turkishmmlu["5shot"].overall_acc_pct,
        ife: m.ifeval_tr.prompt_strict_acc,
        ifeInst: m.ifeval_tr.inst_strict_acc,
      });
    }

    const singles = [
      [ris, ris && ris.model],
      [t19, "DenizDius/Bilge-9B-Talimat (v1.9)"],
      [kts3, "AlperKTS/KTS-Bilge-9B-Reasoning (v3 Apex)"],
    ];
    for (const [obj, label] of singles) {
      if (!obj || !obj.result || obj.result.status !== "ok") continue;
      const m = obj.result;
      const r = m.lm_eval;
      const hs = +(r.bilge_hellaswag_tr["acc_norm,none"] * 100).toFixed(2);
      rows.push({
        name: label,
        group: "Topluluk",
        arcC: +(r.bilge_arc_challenge_tr["acc_norm,none"] * 100).toFixed(2),
        arcMc: +(r.bilge_arc_challenge_tr_mc["acc,none"] * 100).toFixed(2),
        hs,
        hsDiff: +(hs - 66.15).toFixed(2),
        piqa: +(r.bilge_piqa_tr["acc_norm,none"] * 100).toFixed(2),
        gsm: +(r.bilge_gsm8k_tr["exact_match,strict-match"] * 100).toFixed(2),
        gsmFlex: +(r.bilge_gsm8k_tr["exact_match,flexible-extract"] * 100).toFixed(2),
        tr0: m.turkishmmlu["0shot"].overall_acc_pct,
        tr5: m.turkishmmlu["5shot"].overall_acc_pct,
        ife: m.ifeval_tr.prompt_strict_acc,
        ifeInst: m.ifeval_tr.inst_strict_acc,
      });
    }

    const recMap = [
      ["recipe_a_full_loss", "Reçete A · Tam Dizi SFT"],
      ["recipe_b_assistant_only", "Reçete B · Yalnız-Asistan SFT"],
      ["recipe_c_assistant_plus_20pct_replay", "Reçete C · Asistan + %20 Replay"],
      ["recipe_d_recipe_c_wiseft_0.7", "Reçete D · WiSE-FT (0,7)"],
    ];
    for (const [rk, rlabel] of recMap) {
      const m = (zf.part2_recipes || {})[rk];
      if (!m || m.status !== "ok") continue;
      const r = m.lm_eval;
      const hs = +(r.bilge_hellaswag_tr["acc_norm,none"] * 100).toFixed(2);
      rows.push({
        name: rlabel,
        group: "Kontrollü SFT",
        arcC: +(r.bilge_arc_challenge_tr["acc_norm,none"] * 100).toFixed(2),
        arcMc: +(r.bilge_arc_challenge_tr_mc["acc,none"] * 100).toFixed(2),
        hs,
        hsDiff: +(hs - 66.15).toFixed(2),
        piqa: +(r.bilge_piqa_tr["acc_norm,none"] * 100).toFixed(2),
        gsm: +(r.bilge_gsm8k_tr["exact_match,strict-match"] * 100).toFixed(2),
        gsmFlex: +(r.bilge_gsm8k_tr["exact_match,flexible-extract"] * 100).toFixed(2),
        tr0: m.turkishmmlu["0shot"].overall_acc_pct,
        tr5: m.turkishmmlu["5shot"].overall_acc_pct,
        ife: m.ifeval_tr.prompt_strict_acc,
        ifeInst: m.ifeval_tr.inst_strict_acc,
      });
    }

    state.bilge9bRows = rows;
  }

  function renderBilge9bTable() {
    const q = state.searchQuery.trim().toLowerCase();
    let rows = state.bilge9bRows.filter((r) => {
      if (state.groupFilter !== "all" && r.group !== state.groupFilter) return false;
      if (q && !r.name.toLowerCase().includes(q) && !r.group.toLowerCase().includes(q)) return false;
      return true;
    });

    const col = state.sortCol;
    const dir = state.sortDir === "asc" ? 1 : -1;
    rows = rows.slice().sort((a, b) => {
      const va = a[col];
      const vb = b[col];
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      if (typeof va === "string") return dir * va.localeCompare(vb, "tr");
      return dir * (va - vb);
    });

    const cols = [
      { key: "name", label: "Model / Reçete", num: false },
      { key: "ife", label: "IFEval_tr", num: true },
      { key: "gsm", label: "GSM8K-TR", num: true },
      ...(state.showDetailCols ? [{ key: "gsmFlex", label: "GSM8K flex", num: true }] : []),
      { key: "tr5", label: "TrMMLU 5s", num: true },
      ...(state.showDetailCols ? [{ key: "tr0", label: "TrMMLU 0s", num: true }] : []),
      { key: "hs", label: "Hellaswag-TR", num: true },
      ...(state.showDetailCols ? [{ key: "hsDiff", label: "HS Fark", num: true }] : []),
      { key: "arcMc", label: "ARC-MC", num: true },
      ...(state.showDetailCols ? [{ key: "arcC", label: "ARC-C", num: true }] : []),
      { key: "piqa", label: "PIQA-TR", num: true },
    ];

    const best = {};
    for (const c of cols) {
      if (!c.num) continue;
      const vals = rows.map((r) => r[c.key]).filter((v) => v !== null && v !== undefined);
      best[c.key] = vals.length ? Math.max(...vals) : null;
    }

    const ths = cols
      .map((c) => {
        const active = state.sortCol === c.key;
        const arrow = active ? (state.sortDir === "desc" ? "↓" : "↑") : "↕";
        const ariaSort = active ? (state.sortDir === "desc" ? "descending" : "ascending") : "none";
        return `<th scope="col" class="sortable ${c.num ? "num" : ""} ${active ? "sort-active" : ""}" data-sort="${c.key}" aria-sort="${ariaSort}">${c.label}<span class="sort-ind">${arrow}</span></th>`;
      })
      .join("");

    const trs = rows
      .map((r) => {
        const cls = r.group === "Taban" ? "row-base" : "";
        const url = MODEL_URL[r.name];
        const titleHtml = url
          ? `<a class="model-link" href="${url}" target="_blank" rel="noopener">${esc(r.name)}</a>`
          : `<span class="model-link">${esc(r.name)}</span>`;
        const cells = cols
          .map((c) => {
            if (c.key === "name") {
              return `<td><div class="model-cell">${titleHtml}<span class="model-meta">${esc(r.group)}</span></div></td>`;
            }
            const val = r[c.key];
            if (val === null || val === undefined) return `<td class="num">—</td>`;
            const isBest = best[c.key] !== null && Math.abs(val - best[c.key]) < 1e-6 && rows.length > 1;
            if (c.key === "hs") {
              const dStr = r.group === "Taban" ? "taban" : `${r.hsDiff >= 0 ? "+" : ""}${fmt(r.hsDiff)}`;
              const dCls = r.hsDiff > 0 ? "delta-pos" : r.hsDiff < 0 ? "delta-neg" : "";
              return `<td class="num ${isBest ? "cell-best" : ""}">${fmt(val)}<span class="cell-sub ${dCls}">${dStr}</span></td>`;
            }
            if (c.key === "hsDiff") {
              const dStr = r.group === "Taban" ? "0.00" : `${val >= 0 ? "+" : ""}${fmt(val)}`;
              const dCls = val > 0 ? "delta-pos" : val < 0 ? "delta-neg" : "";
              return `<td class="num ${dCls}">${dStr}</td>`;
            }
            if (c.key === "ife") {
              const sub = r.ifeInst !== null ? `<span class="cell-sub">inst ${fmt(r.ifeInst, 1)}</span>` : "";
              return `<td class="num ${isBest ? "cell-best" : ""}">${fmt(val, 1)}${sub}</td>`;
            }
            return `<td class="num ${isBest ? "cell-best" : ""}">${fmt(val)}</td>`;
          })
          .join("");
        return `<tr class="${cls}">${cells}</tr>`;
      })
      .join("");

    const wrap = document.getElementById("bilge9b-table-wrap");
    wrap.innerHTML = `
      <table>
        <thead><tr>${ths}</tr></thead>
        <tbody>${trs || `<tr><td colspan="${cols.length}" style="color:var(--text-faint);text-align:center;padding:20px;">Eşleşen model bulunamadı.</td></tr>`}</tbody>
      </table>`;

    wrap.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.dataset.sort;
        if (state.sortCol === k) {
          state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
        } else {
          state.sortCol = k;
          state.sortDir = k === "name" ? "asc" : "desc";
        }
        renderBilge9bTable();
      });
    });
  }

  function renderPareto() {
    const labels = {
      ife: "IFEval_tr strict (%)",
      gsm: "GSM8K-TR 5-shot (%)",
      tr0: "TurkishMMLU 0-shot (%)",
      arcMc: "ARC-Challenge MC (%)",
    };
    const f = state.paretoY;
    const groups = [
      { key: "Taban", color: "#18181b", symbol: "diamond" },
      { key: "Topluluk", color: "#c2410c", symbol: "circle" },
      { key: "Kontrollü SFT", color: "#0f766e", symbol: "square" },
    ];
    const traces = [];
    for (const g of groups) {
      const pts = state.bilge9bRows.filter((r) => r.group === g.key && r[f] !== null);
      if (!pts.length) continue;
      traces.push({
        x: pts.map((p) => p.hs),
        y: pts.map((p) => p[f]),
        text: pts.map((p) => PARETO_SHORT[p.name] || p.name),
        customdata: pts.map((p) => [p.name, p.hsDiff]),
        hovertemplate: `<b>%{customdata[0]}</b><br>Hellaswag-TR: %{x:.2f}% (%{customdata[1]:+.2f})<br>${labels[f]}: %{y:.2f}%<extra></extra>`,
        mode: "markers+text",
        textposition: "top center",
        textfont: { size: 11, color: "#27272a" },
        name: g.key,
        marker: { size: 10, color: g.color, symbol: g.symbol, line: { width: 1.2, color: "#ffffff" } },
      });
    }

    Plotly.react(
      "pareto-plot",
      traces,
      mergeLayout({
        xaxis: { title: "Hellaswag-TR acc_norm (%)" },
        yaxis: { title: labels[f] },
        shapes: [
          {
            type: "line",
            x0: 66.15,
            x1: 66.15,
            y0: 0,
            y1: 1,
            yref: "paper",
            line: { color: "#71717a", width: 1.2, dash: "dot" },
          },
        ],
        annotations: [
          {
            x: 66.15,
            y: 1.03,
            yref: "paper",
            text: "Taban (66,15%)",
            showarrow: false,
            font: { size: 11, color: "#52525b" },
          },
        ],
        margin: { l: 54, r: 24, t: 28, b: 52 },
        height: 400,
        legend: { orientation: "h", y: -0.2, x: 0 },
      }),
      PLOT_CFG
    );
  }

  function renderTurkishMmlu() {
    const tr3 = state.data["turkishmmlu_bf16_3models.json"];
    const kvf = state.data["bilge9b_knowledge_vs_format.json"];
    const zf = state.data["bilge9b_zeroforget_sft.json"];
    const ris = state.data["bilge9b_risyasin_v01.json"];
    const t19 = state.data["bilge9b_talimat_v19.json"];
    const kts3 = state.data["bilge9b_kts_reasoning_v3.json"];
    const k = state.mmluShot;
    const subjects = Object.keys(SUBJECT_TR);
    const trNames = subjects.map((s) => SUBJECT_TR[s]);

    const series = [
      { name: "Bilge-9B-base", color: "#0f766e", vals: subjects.map((s) => tr3.models["BILGEM-AI/Bilge-9B-base"][k].by_subject[s].acc_pct) },
      { name: "Kervan", color: "#c2410c", vals: subjects.map((s) => zf.part1_new_community_full["mesutfelat/Kervan-Bilge-9B-Instruct"].turkishmmlu[k].by_subject[s]) },
      { name: "Talimat v1.9", color: "#be185d", vals: subjects.map((s) => t19.result.turkishmmlu[k].by_subject[s]) },
      { name: "KTS v3 Apex", color: "#0369a1", vals: subjects.map((s) => kts3.result.turkishmmlu[k].by_subject[s]) },
      { name: "risyasin v0.1", color: "#b45309", vals: subjects.map((s) => ris.result.turkishmmlu[k].by_subject[s]) },
      { name: "glm-4-9b", color: "#6d28d9", vals: subjects.map((s) => tr3.models["zai-org/glm-4-9b-hf"][k].by_subject[s].acc_pct) },
      { name: "Qwen3-8B", color: "#2563eb", vals: subjects.map((s) => tr3.models["Qwen/Qwen3-8B-Base"][k].by_subject[s].acc_pct) },
    ];

    Plotly.react(
      "mmlu-plot",
      series.map((s) => ({ x: trNames, y: s.vals, name: s.name, type: "bar", marker: { color: s.color } })),
      mergeLayout({
        barmode: "group",
        yaxis: { title: "Doğruluk (%)", range: [0, 100] },
        margin: { l: 48, r: 16, t: 16, b: 84 },
        height: 360,
        legend: { orientation: "h", y: -0.26, x: 0 },
      }),
      PLOT_CFG
    );

    const trs = subjects
      .map((s, i) => {
        const rowVals = series.map((ser) => ser.vals[i]);
        const hi = Math.max(...rowVals);
        return `<tr><td>${SUBJECT_TR[s]}</td>${rowVals
          .map((v) => `<td class="num ${Math.abs(v - hi) < 1e-6 ? "cell-best" : ""}">${fmt(v, 1)}</td>`)
          .join("")}</tr>`;
      })
      .join("");

    document.getElementById("mmlu-table-wrap").innerHTML = `
      <table>
        <thead><tr><th scope="col">Ders</th>${series.map((s) => `<th scope="col" class="num">${s.name}</th>`).join("")}</tr></thead>
        <tbody>${trs}</tbody>
      </table>`;
  }

  function renderQuant() {
    const q = state.data["bilge9b_quant_complete.json"];
    const qRows = [
      { label: "Bilge-9B-base (BF16 taban)", vram: 18.1, arcC: 46.76, arcMc: 68.86, hs: 66.15, piqa: 72.36, gsm: 57.77, base: true },
    ];
    for (const v of Object.values(q.variants)) {
      const r = v.results;
      qRows.push({
        label: v.label,
        vram: v.model_mem_gb,
        arcC: +(r.bilge_arc_challenge_tr["acc_norm,none"] * 100).toFixed(2),
        arcMc: +(r.bilge_arc_challenge_tr_mc["acc,none"] * 100).toFixed(2),
        hs: +(r.bilge_hellaswag_tr["acc_norm,none"] * 100).toFixed(2),
        piqa: +(r.bilge_piqa_tr["acc_norm,none"] * 100).toFixed(2),
        gsm: +(r.bilge_gsm8k_tr["exact_match,strict-match"] * 100).toFixed(2),
        base: false,
      });
    }
    document.getElementById("quant-table-wrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th scope="col">Sürüm</th>
            <th scope="col" class="num">VRAM</th>
            <th scope="col" class="num">ARC-C</th>
            <th scope="col" class="num">ARC-MC</th>
            <th scope="col" class="num">Hellaswag-TR</th>
            <th scope="col" class="num">PIQA-TR</th>
            <th scope="col" class="num">GSM8K-TR</th>
          </tr>
        </thead>
        <tbody>
          ${qRows
            .map(
              (r) => `
            <tr class="${r.base ? "row-base row-accent" : ""}">
              <td>${esc(r.label)}</td>
              <td class="num">${fmt(r.vram, 1)} GB</td>
              <td class="num">${fmt(r.arcC)}</td>
              <td class="num">${fmt(r.arcMc)}</td>
              <td class="num">${fmt(r.hs)}</td>
              <td class="num">${fmt(r.piqa)}</td>
              <td class="num">${fmt(r.gsm)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderNiah() {
    const niah = state.data["niah_bilge9b_bf16_results.json"];
    const lengths = ["2048", "4096", "8192", "16384", "24576", "32768", "38912"];
    const depths = ["10%", "30%", "50%", "70%", "90%"];
    const z = [];
    const text = [];
    for (const dp of depths) {
      const zr = [];
      const tr = [];
      for (const L of lengths) {
        const frac = niah.by_length[L].by_depth[dp];
        const [p, tot] = frac.split("/").map(Number);
        zr.push(+((100 * p) / tot).toFixed(1));
        tr.push(frac);
      }
      z.push(zr);
      text.push(tr);
    }

    Plotly.react(
      "niah-plot",
      [
        {
          type: "heatmap",
          z,
          x: lengths.map((L) => `${Math.round(Number(L) / 1024)}K`),
          y: depths,
          text,
          texttemplate: "%{text}",
          colorscale: [
            [0.0, "#c2410c"],
            [0.5, "#e5e7eb"],
            [1.0, "#0f766e"],
          ],
          zmin: 0,
          zmax: 100,
          colorbar: { title: "%", thickness: 12 },
        },
      ],
      mergeLayout({
        xaxis: { title: "Bağlam Uzunluğu (Token)" },
        yaxis: { title: "İğne Derinliği" },
        margin: { l: 54, r: 20, t: 12, b: 48 },
        height: 320,
      }),
      PLOT_CFG
    );
  }

  function activateSubTab(subId) {
    state.activeSub = subId;
    document.querySelectorAll("#b9-subtabs .seg-btn").forEach((b) => {
      const on = b.dataset.sub === subId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".sub-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `sub-${subId}`);
    });
    if (!state.renderedSubs.has(subId)) {
      if (subId === "mmlu") renderTurkishMmlu();
      else if (subId === "quant") renderQuant();
      else if (subId === "niah") renderNiah();
      state.renderedSubs.add(subId);
    } else {
      document.querySelectorAll(`#sub-${subId} .plot-box`).forEach((el) => {
        if (el.data && window.Plotly) Plotly.Plots.resize(el);
      });
    }
  }

  // ---------------------------------------------------------------------------
  // TAB 2: Embedding & RAG
  // ---------------------------------------------------------------------------
  function tierSpec(dim, mode) {
    if (mode === "fp32") return { key: `fp32_${dim}d`, bpv: dim * 4, label: "FP32 Tam" };
    if (mode === "int8") return { key: `int8_${dim}d`, bpv: dim, label: "Int8 Tam" };
    if (mode === "fp32_512d") return { key: "fp32_512d", bpv: 512 * 4, label: "512d FP32" };
    if (mode === "int8_512d") return { key: "int8_512d", bpv: 512, label: "512d Int8" };
    if (mode === "binary") return { key: `binary_${dim}d`, bpv: dim / 8, label: "1-bit Binary" };
    return { key: `binary_top50_rescore_${dim}d`, bpv: dim / 8, label: "Binary+Rescore" };
  }

  function renderRagCalculator() {
    const rag = state.data["bilge_embed_enterprise_rag.json"];
    const p1 = rag.part1_compression;
    const nM = parseFloat(document.getElementById("rag-docs-slider").value);
    const dsChoice = document.getElementById("rag-dataset").value;
    const tierMode = document.getElementById("rag-tier").value;
    document.getElementById("rag-docs-val").textContent = `${nM.toFixed(1).replace(".", ",")}M vektör`;

    const nDocs = Math.round(nM * 1_000_000);
    const rows = [];
    const traces = [];

    for (const [mid, v] of Object.entries(p1)) {
      if (v.status !== "ok") continue;
      const dim = v.dim;
      let tiers;
      let speed;
      if (dsChoice === "4 Görev Ortalaması") {
        tiers = v.macro_mean_4datasets;
        const dvals = Object.values(v.datasets);
        speed = dvals.reduce((s, d) => s + d.docs_per_sec, 0) / dvals.length;
      } else {
        tiers = v.datasets[dsChoice].tiers;
        speed = v.datasets[dsChoice].docs_per_sec;
      }

      const spec = tierSpec(dim, tierMode);
      const t = tiers[spec.key];
      const ramGb = (spec.bpv * nDocs) / 1e9;
      const fp32Gb = (dim * 4 * nDocs) / 1e9;
      const idxMin = nDocs / Math.max(speed, 1) / 60;

      rows.push({
        mid,
        name: EMBED_SHORT[mid] || mid,
        dim,
        tierLabel: spec.label,
        ramGb,
        saving: fp32Gb / Math.max(ramGb, 1e-6),
        ndcg10: t.ndcg_at_10,
        recall10: t.recall_at_10,
        speed,
        idxMin,
        vram: v.loaded_vram_gb,
      });

      const curveSpecs = [
        ["1-bit Binary", `binary_${dim}d`, dim / 8],
        ["512d Int8", "int8_512d", 512],
        ["Int8 Tam", `int8_${dim}d`, dim],
        ["FP32 Tam", `fp32_${dim}d`, dim * 4],
      ];
      const xs = [];
      const ys = [];
      const texts = [];
      for (const [cname, ck, cb] of curveSpecs) {
        if (tiers[ck]) {
          const xgb = (cb * nDocs) / 1e9;
          xs.push(xgb);
          ys.push(tiers[ck].ndcg_at_10);
          texts.push(`${EMBED_SHORT[mid]}<br>${cname}: ${xgb.toFixed(2)} GB · nDCG@10=${tiers[ck].ndcg_at_10.toFixed(2)}%`);
        }
      }
      traces.push({
        x: xs,
        y: ys,
        mode: "lines+markers",
        name: EMBED_SHORT[mid] || mid,
        text: texts,
        hoverinfo: "text",
        line: { width: mid.includes("Bilge") ? 3 : 1.6, color: PALETTE[mid] || "#52525b" },
        marker: { size: mid.includes("Bilge") ? 8 : 6 },
      });
    }

    rows.sort((a, b) => b.ndcg10 - a.ndcg10);

    const bilge = rows.find((r) => r.mid === "BILGEM-AI/Bilge-embedding-1B");
    const qwen4 = rows.find((r) => r.mid === "Qwen/Qwen3-Embedding-4B");
    if (bilge && qwen4) {
      const diff = bilge.ndcg10 - qwen4.ndcg10;
      const ratio = bilge.speed / Math.max(qwen4.speed, 1);
      document.getElementById("rag-metrics").innerHTML = `
        <div class="metric-item">
          <div class="metric-label">Bilge-embedding-1B · nDCG@10</div>
          <div class="metric-value">${fmt(bilge.ndcg10)}%</div>
          <div class="metric-sub">Qwen3-4B farkı: ${diff >= 0 ? "+" : ""}${fmt(diff)} puan</div>
        </div>
        <div class="metric-item">
          <div class="metric-label">Vektör RAM (${nM.toFixed(1)}M parça)</div>
          <div class="metric-value">${fmt(bilge.ramGb)} GB</div>
          <div class="metric-sub">FP32'ye göre ${fmt(bilge.saving, 1)}× tasarruf (${bilge.tierLabel})</div>
        </div>
        <div class="metric-item">
          <div class="metric-label">1×A100 İndeksleme</div>
          <div class="metric-value">${fmt(bilge.idxMin, 1)} dk</div>
          <div class="metric-sub">Qwen3-4B karşısında ${fmt(ratio, 1)}× hızlı · ${fmt(bilge.vram)} GB VRAM</div>
        </div>
      `;
    }

    Plotly.react(
      "rag-plot",
      traces,
      mergeLayout({
        xaxis: { title: `Toplam Vektör RAM (${nM.toFixed(1)}M parça, GB, log ölçek)`, type: "log" },
        yaxis: { title: "nDCG@10 (%)" },
        margin: { l: 54, r: 16, t: 16, b: 82 },
        height: 380,
        legend: { orientation: "h", y: -0.25, x: 0 },
      }),
      PLOT_CFG
    );

    const bestNdcg = rows.length ? Math.max(...rows.map((r) => r.ndcg10)) : null;
    document.getElementById("rag-table-wrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col" class="num">Boyut</th>
            <th scope="col" class="num">RAM (${nM.toFixed(1)}M)</th>
            <th scope="col" class="num">Tasarruf</th>
            <th scope="col" class="num">nDCG@10</th>
            <th scope="col" class="num">Recall@10</th>
            <th scope="col" class="num">A100 (belge/sn)</th>
            <th scope="col" class="num">İndeks</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) => `
            <tr class="${r.mid.includes("Bilge") ? "row-accent" : ""}">
              <td><a class="model-link" href="https://huggingface.co/${r.mid}" target="_blank" rel="noopener">${esc(r.name)}</a></td>
              <td class="num">${r.dim}</td>
              <td class="num">${fmt(r.ramGb)} GB</td>
              <td class="num">${fmt(r.saving, 1)}×</td>
              <td class="num ${Math.abs(r.ndcg10 - bestNdcg) < 1e-6 ? "cell-best" : ""}">${fmt(r.ndcg10)}%</td>
              <td class="num">${fmt(r.recall10)}%</td>
              <td class="num">${fmt(r.speed, 1)}</td>
              <td class="num">${fmt(r.idxMin, 1)} dk</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderLongCtx() {
    const lc = state.data["bilge_embed_longctx_v2.json"];
    const keys = ["unpadded", "512", "1024", "2048", "4096", "8192", "16384"];
    const xlabels = ["~120t", "512", "1K", "2K", "4K", "8K", "16K"];
    const yTitles = {
      overall: "Genel nDCG@10 (%)",
      start: "Baş (%10) Recall@1 (%)",
      middle: "Orta (%50) Recall@1 (%)",
      end: "Son (%90) Recall@1 (%)",
    };

    const traces = [];
    for (const [mid, m] of Object.entries(lc.models)) {
      if (m.status !== "ok") continue;
      const ys = keys.map((k) => {
        const blk = m.lengths[k];
        return state.longctxMetric === "overall" ? blk.overall.ndcg_at_10 : blk.by_depth[state.longctxMetric].recall_at_1;
      });
      traces.push({
        x: xlabels,
        y: ys,
        mode: "lines+markers",
        name: EMBED_SHORT[mid] || mid,
        line: { width: mid.includes("Bilge") ? 3 : 1.6, color: PALETTE[mid] || "#52525b" },
        marker: { size: mid.includes("Bilge") ? 8 : 5 },
      });
    }

    Plotly.react(
      "longctx-plot",
      traces,
      mergeLayout({
        xaxis: { title: "Belge Uzunluğu (Bilge Token)" },
        yaxis: { title: yTitles[state.longctxMetric], range: [0, 105] },
        margin: { l: 54, r: 16, t: 16, b: 82 },
        height: 360,
        legend: { orientation: "h", y: -0.26, x: 0 },
      }),
      PLOT_CFG
    );
  }

  function renderMtebSummary() {
    const mteb = state.data["mteb_bilge_embedding_1b_23tasks.json"];
    const v22 = mteb.mmteb_v2_2_turkish_10;
    document.getElementById("mteb-metrics").innerHTML = `
      <div class="metric-item">
        <div class="metric-label">MTEB v2.2 Türkçe (10 görev)</div>
        <div class="metric-value">${fmt(v22.mean_task_pct)}%</div>
        <div class="metric-sub">Tür ortalaması: ${fmt(v22.mean_task_type_pct)}%</div>
      </div>
      <div class="metric-item">
        <div class="metric-label">Genişletilmiş 23 Türkçe görev</div>
        <div class="metric-value">${fmt(mteb.mean_task_pct)}%</div>
        <div class="metric-sub">Tür ortalaması: ${fmt(mteb.mean_task_type_pct)}%</div>
      </div>
      <div class="metric-item">
        <div class="metric-label">Retrieval / STS / BitextMining</div>
        <div class="metric-value">${fmt(mteb.by_task_type_pct.Retrieval)}% / ${fmt(mteb.by_task_type_pct.STS)}%</div>
        <div class="metric-sub">BitextMining: ${fmt(mteb.by_task_type_pct.BitextMining)}% · BF16</div>
      </div>
    `;

    const trs = mteb.tasks
      .slice()
      .sort((a, b) => a.type.localeCompare(b.type) || b.main_score_pct - a.main_score_pct)
      .map(
        (t) => `
      <tr>
        <td><code>${esc(t.task)}</code></td>
        <td>${esc(t.type)}</td>
        <td class="num">${fmt(t.main_score_pct)}%</td>
        <td class="num">${fmt(t.elapsed_s, 1)} sn</td>
      </tr>`
      )
      .join("");

    document.getElementById("mteb-table-wrap").innerHTML = `
      <table>
        <thead><tr><th scope="col">Görev</th><th scope="col">Tür</th><th scope="col" class="num">Skor</th><th scope="col" class="num">Süre</th></tr></thead>
        <tbody>${trs}</tbody>
      </table>`;
  }

  // ---------------------------------------------------------------------------
  // TAB 3: Çeviri (27B)
  // ---------------------------------------------------------------------------
  function renderTranslate() {
    const tr = state.data["bilge27b_translate_full_eval.json"];
    const key = state.transMetric;
    const label = key === "chrf_pp" ? "chrF++" : "BLEU";
    const splits = [
      ["flores_en_tr", "FLORES EN→TR"],
      ["flores_tr_en", "FLORES TR→EN"],
      ["ntrex_en_tr", "NTREX EN→TR"],
      ["ntrex_tr_en", "NTREX TR→EN"],
      ["longpara_en_tr", "Parag. EN→TR"],
      ["longpara_tr_en", "Parag. TR→EN"],
    ];
    const short = {
      "BILGEM-AI/Bilge-gemma3-27b-translate": "Bilge-27B-translate (NF4)",
      "unsloth/gemma-3-27b-it": "Gemma-3-27B-it (NF4)",
      "Qwen/Qwen3-14B": "Qwen3-14B (BF16)",
      "facebook/nllb-200-3.3B": "NLLB-200-3.3B (BF16)",
    };
    const colors = ["#0f766e", "#2563eb", "#c2410c", "#6d28d9"];

    const b = tr.models["BILGEM-AI/Bilge-gemma3-27b-translate"].splits;
    const g = tr.models["unsloth/gemma-3-27b-it"].splits;
    const nllb = tr.models["facebook/nllb-200-3.3B"].splits;

    document.getElementById("trans-metrics").innerHTML = `
      <div class="metric-item">
        <div class="metric-label">FLORES / NTREX TR→EN (BLEU)</div>
        <div class="metric-value">${fmt(b.flores_tr_en.bleu)} / ${fmt(b.ntrex_tr_en.bleu)}</div>
        <div class="metric-sub">Gemma-3-27B farkı: +${fmt(b.flores_tr_en.bleu - g.flores_tr_en.bleu)} / +${fmt(b.ntrex_tr_en.bleu - g.ntrex_tr_en.bleu)}</div>
      </div>
      <div class="metric-item">
        <div class="metric-label">5-Cümlelik Paragraf TR→EN</div>
        <div class="metric-value">${fmt(b.longpara_tr_en.bleu)} BLEU</div>
        <div class="metric-sub">Gemma-3-27B farkı: +${fmt(b.longpara_tr_en.bleu - g.longpara_tr_en.bleu)} BLEU</div>
      </div>
      <div class="metric-item">
        <div class="metric-label">Uzun Paragraf Atlama / Döngü</div>
        <div class="metric-value">0,0% / 0,0%</div>
        <div class="metric-sub">NLLB-200: ${fmt(Math.max(nllb.longpara_en_tr.severe_omission_pct, nllb.longpara_tr_en.severe_omission_pct), 1)}% / ${fmt(Math.max(nllb.longpara_en_tr.repetition_loop_pct, nllb.longpara_tr_en.repetition_loop_pct), 1)}%</div>
      </div>
    `;

    const traces = [];
    const tableRows = [];
    let idx = 0;
    for (const [mid, m] of Object.entries(tr.models)) {
      if (m.gen_status !== "ok") continue;
      const sp = m.splits;
      traces.push({
        type: "bar",
        name: short[mid] || mid,
        x: splits.map(([, l]) => l),
        y: splits.map(([sk]) => sp[sk][key]),
        text: splits.map(([sk]) => fmt(sp[sk][key], 1)),
        textposition: "outside",
        textfont: { size: 10 },
        marker: { color: colors[idx % colors.length] },
      });
      tableRows.push({
        mid,
        name: short[mid] || mid,
        vram: m.peak_vram_gb,
        sp,
        omit: Math.max(sp.longpara_en_tr.severe_omission_pct, sp.longpara_tr_en.severe_omission_pct),
        loop: Math.max(sp.longpara_en_tr.repetition_loop_pct, sp.longpara_tr_en.repetition_loop_pct),
      });
      idx += 1;
    }

    Plotly.react(
      "trans-plot",
      traces,
      mergeLayout({
        barmode: "group",
        yaxis: { title: label },
        margin: { l: 50, r: 16, t: 22, b: 82 },
        height: 380,
        legend: { orientation: "h", y: -0.24, x: 0 },
      }),
      PLOT_CFG
    );

    const cell = (obj) => `${fmt(obj.chrf_pp, 1)} / ${fmt(obj.bleu, 1)}`;
    document.getElementById("trans-table-wrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col" class="num">VRAM</th>
            <th scope="col" class="num">FLORES EN→TR</th>
            <th scope="col" class="num">FLORES TR→EN</th>
            <th scope="col" class="num">NTREX EN→TR</th>
            <th scope="col" class="num">NTREX TR→EN</th>
            <th scope="col" class="num">Parag. EN→TR</th>
            <th scope="col" class="num">Parag. TR→EN</th>
            <th scope="col" class="num">Atlama</th>
          </tr>
        </thead>
        <tbody>
          ${tableRows
            .map(
              (r) => `
            <tr class="${r.mid.includes("Bilge") ? "row-accent" : ""}">
              <td><a class="model-link" href="https://huggingface.co/${r.mid}" target="_blank" rel="noopener">${esc(r.name)}</a></td>
              <td class="num">${fmt(r.vram, 1)} GB</td>
              <td class="num">${cell(r.sp.flores_en_tr)}</td>
              <td class="num">${cell(r.sp.flores_tr_en)}</td>
              <td class="num">${cell(r.sp.ntrex_en_tr)}</td>
              <td class="num">${cell(r.sp.ntrex_tr_en)}</td>
              <td class="num">${cell(r.sp.longpara_en_tr)}</td>
              <td class="num">${cell(r.sp.longpara_tr_en)}</td>
              <td class="num ${r.omit > 5 ? "delta-neg" : ""}">${fmt(r.omit, 1)}%</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderEamt() {
    const eamt = state.data["eamt_27b_summary.json"];
    const int8T = eamt.modes.int8.m_eta.by_entity_type;
    const nf4T = eamt.modes.nf4.m_eta.by_entity_type;
    const topTypes = Object.keys(int8T).slice(0, 10);

    Plotly.react(
      "eamt-plot",
      [
        {
          type: "bar",
          name: `8-bit LLM.int8 (${eamt.modes.int8.m_eta.accuracy_pct}%)`,
          x: topTypes,
          y: topTypes.map((t) => int8T[t].accuracy_pct),
          marker: { color: "#0f766e" },
        },
        {
          type: "bar",
          name: `4-bit NF4 (${eamt.modes.nf4.m_eta.accuracy_pct}%)`,
          x: topTypes,
          y: topTypes.map((t) => nf4T[t].accuracy_pct),
          marker: { color: "#2563eb" },
        },
      ],
      mergeLayout({
        barmode: "group",
        yaxis: { title: "M-ETA Doğruluğu (%)" },
        margin: { l: 50, r: 16, t: 16, b: 92 },
        height: 340,
        legend: { orientation: "h", y: -0.32, x: 0 },
      }),
      PLOT_CFG
    );
  }

  // ---------------------------------------------------------------------------
  // TAB 4: Katkılar & Veri
  // ---------------------------------------------------------------------------
  function renderJsonIndex() {
    document.getElementById("json-list").innerHTML = JSON_FILES.map(
      ([fname, desc]) => `
      <div class="json-row">
        <div>
          <code>${esc(fname)}</code>
          <div class="json-desc">${esc(desc)}</div>
        </div>
        <a href="data/${esc(fname)}" target="_blank" rel="noopener">JSON</a>
      </div>`
    ).join("");
  }

  // ---------------------------------------------------------------------------
  // Tab routing & Keyboard navigation
  // ---------------------------------------------------------------------------
  function activateTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const on = b.dataset.tab === tabId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabId}`);
    });
    if (history.replaceState) {
      history.replaceState(null, "", `#${tabId}`);
    }

    if (!state.renderedTabs.has(tabId)) {
      if (tabId === "bilge9b") {
        renderBilge9bTable();
        renderPareto();
        activateSubTab(state.activeSub);
      } else if (tabId === "rag") {
        renderRagCalculator();
        renderLongCtx();
        renderMtebSummary();
      } else if (tabId === "translate") {
        renderTranslate();
        renderEamt();
      } else if (tabId === "audit") {
        renderJsonIndex();
      }
      state.renderedTabs.add(tabId);
    } else {
      document.querySelectorAll(`#tab-${tabId} .plot-box`).forEach((el) => {
        if (el.data && window.Plotly) Plotly.Plots.resize(el);
      });
    }
  }

  function wireTablistArrows(selector, onSelect) {
    const btns = Array.from(document.querySelectorAll(selector));
    btns.forEach((btn, idx) => {
      btn.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        e.preventDefault();
        const next = btns[(idx + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length];
        next.focus();
        onSelect(next);
      });
    });
  }

  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
    wireTablistArrows(".tab-btn", (btn) => activateTab(btn.dataset.tab));

    // Bilge-9B table controls
    const searchEl = document.getElementById("b9-search");
    searchEl.addEventListener("input", () => {
      state.searchQuery = searchEl.value;
      renderBilge9bTable();
    });

    document.querySelectorAll("#b9-group-filter .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#b9-group-filter .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.groupFilter = btn.dataset.group;
        renderBilge9bTable();
      });
    });

    const detailEl = document.getElementById("b9-detail-toggle");
    detailEl.addEventListener("change", () => {
      state.showDetailCols = detailEl.checked;
      renderBilge9bTable();
    });

    document.querySelectorAll("#pareto-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#pareto-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.paretoY = btn.dataset.y;
        renderPareto();
      });
    });

    document.querySelectorAll("#b9-subtabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateSubTab(btn.dataset.sub));
    });
    wireTablistArrows("#b9-subtabs .seg-btn", (btn) => activateSubTab(btn.dataset.sub));

    document.querySelectorAll("#mmlu-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#mmlu-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.mmluShot = btn.dataset.shot;
        renderTurkishMmlu();
      });
    });

    // RAG controls
    ["rag-docs-slider", "rag-dataset", "rag-tier"].forEach((id) => {
      const el = document.getElementById(id);
      el.addEventListener("input", renderRagCalculator);
      el.addEventListener("change", renderRagCalculator);
    });

    document.querySelectorAll("#longctx-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#longctx-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.longctxMetric = btn.dataset.metric;
        renderLongCtx();
      });
    });

    // Translation controls
    document.querySelectorAll("#trans-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#trans-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.transMetric = btn.dataset.metric;
        renderTranslate();
      });
    });
  }

  async function init() {
    bindEvents();
    try {
      const loaded = await Promise.all(
        JSON_FILES.map(async ([fname]) => {
          const res = await fetch(`data/${fname}`);
          if (!res.ok) throw new Error(`${fname} yüklenemedi (HTTP ${res.status})`);
          return [fname, await res.json()];
        })
      );
      for (const [fname, obj] of loaded) state.data[fname] = obj;
      buildBilge9bRows();

      const hash = (window.location.hash || "").replace("#", "");
      const initialTab = ["bilge9b", "rag", "translate", "audit"].includes(hash) ? hash : "bilge9b";
      activateTab(initialTab);
    } catch (err) {
      showError(`Veri yükleme hatası: ${err.message}`);
      console.error(err);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
