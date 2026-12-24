# Design References, Agent Skills & Engineering Tools

This document catalogs every **Pinterest visual reference**, **AI agent skill**, **diagram/visual tool**, and **software stack component** used to design, build, document, and verify **Sentinel**.

---

## 1. Pinterest Design References

All pins were discovered live on `in.pinterest.com` with **`Less AI`** enabled (`filter_genai=true`).

### Round 1 — Layout, Sidebar, Tables, Filters & Color Palettes

| Category | Pin Title / Description | URL | What Was Borrowed |
| :--- | :--- | :--- | :--- |
| **Hero Terminal (Primary)** | Clinical Dark Mode Analytics Terminal | https://in.pinterest.com/pin/350577152266452519/ | **Exact palette & sidebar**: pure obsidian `#09090B` canvas, `#111113` flat cards, `1px rgba(255,255,255,0.07)` hairlines, monochrome charcoal active nav pill, embedded `Search... ⌘K`, grouped `Platform`/`Analytics` nav, inset bottom `System Status` card, emerald/coral strictly for status pills |
| **Layout** | Pacbuck Fintech Dashboard UI | https://in.pinterest.com/pin/1140114461956597535/ | Left navigation rail + top KPI strip + dense transaction queue pairing |
| **Inspector Drawer** | Right-Side Details Drawer Fintech UI | https://in.pinterest.com/pin/1128714725385903249/ | Slide-over right master–detail drawer pattern (inspect & score without leaving the table) |
| **Data Table** | Reservations Dark Data Table | https://in.pinterest.com/pin/444660163238856065/ | Hairline row dividers, tabular monospace IDs, inline horizontal anomaly signal bars, leading-dot status pills |
| **Table Toolbar** | Data Table UI Design Guide (30+ Examples) | https://in.pinterest.com/pin/781656079094608937/ | Top filter toolbar, search input, class filter pills, status tags |
| **Table Headers** | Dashboard Data Table (Boltstack.dev) | https://in.pinterest.com/pin/818670038554006609/ | Uppercase muted column headers, sortable chevrons, clean hover separation |
| **Controls & CTA** | Data Table UI (Dark) — Shaumitra Dutta | https://in.pinterest.com/pin/219691288069369485/ | Airy row padding, pill filter buttons, high-contrast primary action CTA |
| **Dropdown Filters** | Big Data Tasks Dark Table | https://in.pinterest.com/pin/1147010598890593625/ | Inline status dropdowns with colored dot indicators |
| **Light Ref (Evaluated)** | Green & White Clinical Analytics | https://in.pinterest.com/pin/333829391151922550/ | Evaluated as light-mode alternative (not selected for final dark terminal) |
| **Palette Refs (Evaluated)** | CliprMeta / Deep Sapphire / Business Blue / Scooter Teal / Alert Swatches | [pin/187180928261221983](https://in.pinterest.com/pin/187180928261221983/) · [pin/1134625699898812809](https://in.pinterest.com/pin/1134625699898812809/) · [pin/990932724272275856](https://in.pinterest.com/pin/990932724272275856/) · [pin/789818853410009665](https://in.pinterest.com/pin/789818853410009665/) · [pin/461196818107986508](https://in.pinterest.com/pin/461196818107986508/) | Used for initial `SET-002` palette exploration before locking to Pin `350577152266452519`'s pure monochrome obsidian terminal |

### Round 2 — Dark-Terminal Graphs, Heatmaps & SHAP Visuals

| Graph Type | Pin Title / Description | URL | What Was Borrowed |
| :--- | :--- | :--- | :--- |
| **ROC / Area Curves** | Clinical Dark Analytics Terminal *(hero)* | https://in.pinterest.com/pin/350577152266452519/ | Crisp `#FAFAFA` stroke + soft vertical gradient fade, faint horizontal guides, dark floating hover tooltip |
| **Spline Area Curve** | Line Chart UI Design Tips & Tricks | https://in.pinterest.com/pin/251005379225753191/ | Translucent area wash fading into `#111113`, tabular headline metric badges |
| **Multi-Series Curve** | Dark Dashboard Free UI Kits | https://in.pinterest.com/pin/219691288069228633/ | Muted emerald (`#22C55E`) + silver/white line pairing inside hairline dark panels |
| **Confusion Matrix** | GitHub — `williamtroup/Heat.js` | https://in.pinterest.com/pin/424816177368936336/ | Rounded dark-gap heatmap cells with stepped emerald tonal ramp & compact legend |
| **Matrix + Factors** | Real-Time Cohort Sentiment | https://in.pinterest.com/pin/596797388165022286/ | Centered `tabular-nums` counts + `%` inside rounded tonal cells + horizontal attribution rows |
| **Feature Importance** | Dark Mode Design & Monochrome UI | https://in.pinterest.com/pin/285204588900493137/ | Thin rounded silver/white horizontal bars over faint `rgba(255,255,255,0.05)` tracks with right-aligned values |
| **Horizontal Strips** | Stunning Dark Dashboards | https://in.pinterest.com/pin/285204588900185963/ | Compact rounded horizontal bar rows with hairline separators |
| **SHAP Diverging Bars** | Dark Crimson/Silver Attribution Terminal | https://in.pinterest.com/pin/336995984604467840/ | Pure black matte terminal with coral `#EF4444` (`+Fraud`) vs emerald `#22C55E` (`−Legit`) thin bars |
| **Model Radar** | Dark Dual-Series Radar Comparison | https://in.pinterest.com/pin/340232946872452462/ | Faint concentric hairline rings comparing XGBoost (`#22C55E`) vs Random Forest (`#EF4444`) |

---

## 2. AI Agent Skills & Orchestration Used

| Skill / Capability | Purpose |
| :--- | :--- |
| **`/modern-ui-architect`** | Structured Redesign Mode workflow: codebase audit first, 4-axis product scoring, anti-repeat ledger check (`SET-001` excluded, `SET-002` logged), live Pinterest discovery, WCAG AA token locking |
| **`/readme-writer`** | README information architecture: pitch-first hierarchy, badges, working copy-paste quickstart, API reference, contributing, license |
| **`content-humanizer`** | Rewrote README prose to remove AI filler (*robust, comprehensive, leverage, seamless, furthermore*), tighten sentence rhythm, and surface real metrics and honest limitations |
| **Browser Subagents (Chrome DevTools)** | Live Pinterest search & visual inspection, end-to-end QA audit of `http://127.0.0.1:5173` (8/8 checks), and `1440×900` screenshot capture of every page |

---

## 3. Project Tools & Repositories

### Architecture Diagrams & Visual Gallery Assets
- **D2** ([`terrastruct/d2`](https://github.com/terrastruct/d2)) — Declarative `.d2` source files stored in `docs/diagrams/` (`system-topology.d2`, `ml-pipeline.d2`, `scoring-sequence.d2`).
- **Custom Dark-Obsidian SVGs** (`docs/assets/*.svg`) — Zero-dependency vector diagrams styled to match Sentinel's `#09090B` / `#111113` / `#22C55E` / `#EF4444` palette.
- **Pillow (PIL) Browser Framer** (`docs/scripts/frame_screenshots.py`) — Local Python script that wraps raw `1440×900` screenshots into obsidian macOS browser frames with drop shadows and hairline borders (local alternative to Shotcandy/KromaStudio).

### Additional Open-Source Tools Researched (Optional Alternatives)
| Tool | Repo / Site | Best For |
| :--- | :--- | :--- |
| **Diagrams** | [`mingrammer/diagrams`](https://github.com/mingrammer/diagrams) | Cloud / infrastructure architecture via Python |
| **Structurizr** | https://structurizr.com/dsl | Enterprise C4 model diagrams-as-code |
| **Excalidraw** | [`excalidraw/excalidraw`](https://github.com/excalidraw/excalidraw) | Hand-drawn architecture whiteboards |
| **Shotcandy / Snappify / KromaStudio** | https://snappify.com · https://kromastudio.in | Hosted screenshot framing & README mockups |
| **Ray.so / Carbon** | https://ray.so · https://carbon.now.sh | Styled code & API `curl` snippet cards |

### Application Stack
- **Frontend (`web/`):** React 18, Vite 6, TypeScript, Tailwind CSS 3.4, Lucide React, Recharts 2.15
- **Backend (`api/`):** FastAPI, Pydantic v2, Uvicorn, CORS Middleware
- **ML & Explainability (`src/`, `app/utils.py`):** XGBoost 3.2, scikit-learn, imbalanced-learn (SMOTE), SHAP (`TreeExplainer`), Pandas, NumPy, Joblib, Matplotlib
- **Legacy Backup (`app/`):** Streamlit 1.58 (preserved untouched in `app/app.py` with `app/tokens.css`)
- **Testing & Version Control:** pytest, Git, GitHub, GitHub Actions CI/CD, Docker / Docker Compose
