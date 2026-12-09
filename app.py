import io, requests, pandas as pd, streamlit as st
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(page_title="AI Research Supervisor", layout="wide")
S = st.session_state
for k, v in dict(cur=0, done=set(), papers=pd.DataFrame(), sums={}, out={}, tok=0, cfg={}, txt={}).items():
    S.setdefault(k, v)

D = ["CS / IT / AI", "Engineering", "Life sciences", "Natural sciences", "Social sciences", "Business / Education"]
CS = ["APA 7", "IEEE", "Harvard", "Chicago", "MLA", "Vancouver"]
TP = ["IEEE", "Elsevier", "Springer", "MDPI", "Wiley", "University thesis"]
P14 = ["Aim", "Year and domain", "Population / dataset", "Method / model", "Features / parameters",
       "Tools / environment", "Metrics", "Results", "Baselines", "Validation", "Strengths",
       "Limitations", "Reproducibility", "Ethics"]
PACK = {D[0]: "Methods: ML/DL, NLP, systems, security, HCI. Tools: PyTorch, TensorFlow, scikit-learn, NS-3, CloudSim, OMNeT++. Datasets: Kaggle, UCI, Hugging Face, Papers With Code. Editors: VS Code, PyCharm, Jupyter, Colab.",
        D[1]: "Methods: modeling, simulation, optimization, experiments. Tools: MATLAB/Simulink, ANSYS, COMSOL, Proteus, PSCAD. Datasets: IEEE DataPort, lab data. Editors: MATLAB, VS Code.",
        D[2]: "Methods: clinical, cohort, bioinformatics, lab assays. Tools: R/Bioconductor, GraphPad, BLAST, PyMOL. Datasets: PubMed, GEO, UK Biobank, TCGA. Editors: RStudio, Jupyter.",
        D[3]: "Methods: experimental, computational, field studies. Tools: Python (SciPy), Origin, GROMACS, Gaussian. Datasets: NASA, NOAA, Materials Project. Editors: Jupyter, RStudio.",
        D[4]: "Methods: surveys, interviews, case studies, econometrics. Tools: SPSS, Stata, NVivo, R, AMOS, SmartPLS. Datasets: World Bank, ICPSR, own surveys. Editors: RStudio, SPSS.",
        D[5]: "Methods: SEM, mixed methods, action research. Tools: SmartPLS, Stata, NVivo. Datasets: surveys, institutional data. Editors: RStudio, Excel."}
PER = {"Editor": "scope, novelty, journal fit", "Methodologist": "validity, statistics, baselines",
       "Domain expert": "correctness, missing citations", "Language and structure": "clarity, flow, figures",
       "Thesis examiner": "questions answered, viva prep", "Integrity": "unsupported or fake references"}
# step = (title, group, description, fields); field = (label, kind one|many|text, options|placeholder)
ST = [
 ("Project setup", "Setup", "Tell the system what you are writing and at what level.",
  [("Mode", "one", ["Paper", "Proposal", "Thesis", "Review-only", "Literature-only"]), ("Level", "one", ["MS", "PhD"]),
   ("Domain", "one", D), ("Research type", "one", ["Quantitative", "Qualitative", "Mixed"]),
   ("Interest", "text", "Describe your interest or problem"), ("Citation style", "one", CS), ("Template", "one", TP)]),
 ("Topic finder", "Setup", "Ranked topic ideas.",
  [("Ideas from", "many", ["Recent trends", "Research gaps", "My interest", "Available datasets"]), ("Rank by", "one", ["Feasibility", "Novelty", "Low risk"])]),
 ("Search and Q1 filter", "Research", "Verified papers from OpenAlex, Q1 by SCImago, DOIs checked on Crossref.",
  [("Query", "text", "Topic keywords"), ("Years", "one", ["2020-2027", "2023-2027", "2015-2027"]), ("Quartile", "one", ["Q1", "Q1-Q2", "Any"]),
   ("Min citations", "one", ["0", "10", "50", "100"]), ("Article type", "one", ["Research", "Review"]), ("Access", "one", ["Any", "Open access only"])]),
 ("Paper summaries", "Research", "Plain-language cards for the papers you ticked.",
  [("Detail", "one", ["Brief", "Detailed"]), ("Include", "many", ["Simple summary", "Method", "Dataset", "Metrics and results", "Limitations"])]),
 ("Equation explainer", "Research", "Formulas in simple words.",
  [("Level", "one", ["Simple", "Deeper"]), ("Show", "many", ["Symbol table", "Plain-words meaning", "Worked example", "Intuition"])]),
 ("Gap finder", "Analyze", "Defensible research gaps with evidence.",
  [("Gap types", "many", ["Missing dataset", "Missing population", "Untested method", "Contradictory results", "Weak metrics"]), ("Rank by", "one", ["Impact", "Feasibility"])]),
 ("Comparison matrix", "Analyze", "Your study against previous studies.", [("Parameters", "many", P14)]),
 ("Critical thinking and limits", "Analyze", "Critique the literature and your own design.",
  [("Include", "many", ["Strengths", "Weaknesses", "Bias", "Validity threats", "My study limitations"])]),
 ("Methodology and domain", "Analyze", "Methods, simulators, datasets, editors.",
  [("Focus", "many", ["Methods", "Simulators and tools", "Datasets", "Code editors"])]),
 ("Results and figures", "Analyze", "Plan results, graphs, tables, diagrams.",
  [("Charts", "many", ["Bar", "Line", "ROC", "Confusion matrix", "Box plot", "Heatmap"]), ("Tables", "many", ["Comparison", "Results", "Descriptive stats"]),
   ("Diagrams", "many", ["Framework", "Flowchart", "Architecture", "Mermaid", "Graphviz", "draw.io"]), ("Expected results", "one", ["Hypotheses and ranges", "Baseline targets"])]),
 ("Writer", "Write", "Draft sections at the right level.",
  [("Output", "one", ["Paper", "Proposal", "Thesis chapter"]), ("Sections", "many", ["Abstract", "Introduction", "Related work", "Methods", "Results", "Discussion", "Conclusion"]), ("Tone", "one", ["MS guidance", "PhD rigor"])]),
 ("Citations and format", "Write", "Style, template and reference checks.", [("Style", "one", CS), ("Template", "one", TP)]),
 ("Reviewer panel", "Review", "The toughest reviewers on your draft.", [("Personas", "many", list(PER))]),
 ("Revise and re-review", "Review", "Fix issues and check again.", [("Actions", "many", ["Apply fixes", "Response-to-reviewers letter", "Re-run panel"])]),
 ("Export", "Review", "Download your work.", [])]
TX = {4: "Paste an equation or paper section (optional)", 6: "Describe your proposed study", 7: "Your study (optional)",
      8: "Your study (optional)", 10: "Your notes, data, section text", 12: "Paste your draft", 13: "Paste your revised draft (optional)"}

with st.sidebar:
    st.header("AI Research Supervisor")
    key = st.text_input("Groq API key", type="password")
    model = st.text_input("Model", "llama-3.3-70b-versatile")
    sj = st.file_uploader("SCImago CSV (scimagojr.com)", type="csv")
    cap = st.number_input("Token cap", 1000, 2000000, 200000, step=10000)
    st.metric("Tokens used", f"{S.tok:,}")
    nav = st.radio("Steps", range(15), index=S.cur,
                   format_func=lambda i: f"{'✓ ' if i in S.done else ''}{i + 1}. {ST[i][0]}")

def C(i, l):
    f = next(x for x in ST[i][3] if x[0] == l)
    d = S.cfg.get((i, l))
    if d is None:
        d = f[2][0] if f[1] == "one" else (list(f[2]) if f[1] == "many" else "")
    return d

def field(i, f):
    l, k, o = f; d = C(i, l); kk = f"{i}|{l}"
    v = (st.radio(l, o, index=o.index(d), horizontal=True, key=kk) if k == "one" else
         st.multiselect(l, o, default=d, key=kk) if k == "many" else
         st.text_input(l, value=d, placeholder=o, key=kk))
    S.cfg[(i, l)] = v

def llm(prompt):
    if not key: st.error("Add your Groq API key in the sidebar."); st.stop()
    if S.tok >= cap: st.error("Token cap reached. Raise it in the sidebar."); st.stop()
    sysm = (f"You are a rigorous research supervisor and journal reviewer. Level: {C(0, 'Level')}"
            f" ({'novel contribution, defensible gap' if C(0, 'Level') == 'PhD' else 'apply and extend known methods, clear scope'})."
            f" Domain: {C(0, 'Domain')}. Research type: {C(0, 'Research type')}. Never invent data or citations.")
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=180,
                      headers={"Authorization": f"Bearer {key}"},
                      json={"model": model, "temperature": 0.3,
                            "messages": [{"role": "system", "content": sysm}, {"role": "user", "content": prompt}]})
    r.raise_for_status(); j = r.json()
    S.tok += j.get("usage", {}).get("total_tokens", 0)
    return j["choices"][0]["message"]["content"]

def abstract(inv):
    w = {p: word for word, ps in (inv or {}).items() for p in ps}
    return " ".join(w[i] for i in sorted(w))

@st.cache_data(show_spinner=False)
def q_issns(data, qs):
    df = pd.read_csv(io.BytesIO(data), sep=";", low_memory=False)
    df = df[df["SJR Best Quartile"].isin(qs)]
    return {i.strip() for s in df["Issn"].dropna() for i in str(s).split(",")}

def search():
    y1, y2 = C(2, "Years").split("-")
    fl = [f"from_publication_date:{y1}-01-01", f"to_publication_date:{y2}-12-31",
          "type:" + ("review" if C(2, "Article type") == "Review" else "article")]
    if C(2, "Min citations") != "0": fl.append(f"cited_by_count:>{C(2, 'Min citations')}")
    if C(2, "Access") != "Any": fl.append("is_oa:true")
    items = requests.get("https://api.openalex.org/works", timeout=30, params={
        "search": C(2, "Query"), "per-page": 60, "sort": "cited_by_count:desc", "filter": ",".join(fl)}).json()["results"]
    rows = []
    for w in items:
        src = (w.get("primary_location") or {}).get("source") or {}
        rows.append({"title": w["title"], "journal": src.get("display_name"), "year": w["publication_year"],
                     "cites": w["cited_by_count"], "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                     "issn": [i.replace("-", "") for i in (src.get("issn") or [])],
                     "authors": ", ".join(a["author"]["display_name"] for a in w["authorships"][:3]),
                     "abstract": abstract(w.get("abstract_inverted_index"))})
    return pd.DataFrame(rows)

def crossref_ok(doi):
    try: return bool(doi) and requests.get(f"https://api.crossref.org/works/{doi}", timeout=15).status_code == 200
    except Exception: return False

def sel():
    p = S.papers
    return p[(p.pick) & (p.verified)] if len(p) else p

def refs():
    return "\n".join(f"[{n + 1}] {r.authors} ({r.year}). {r.title}. {r.journal}. doi:{r.doi}" for n, r in enumerate(sel().itertuples()))

def ctx():
    return "\n\n".join(f"[{n + 1}] {r.title} ({r.year}), {r.journal}.\n{S.sums.get(r.doi) or r.abstract}" for n, r in enumerate(sel().itertuples()))

def run(i):
    o = {f[0]: C(i, f[0]) for f in ST[i][3]}; t = S.txt.get(i, "")
    if i not in (1, 4, 12) and sel().empty and i in (3, 5, 6, 7, 10, 11):
        return "Tick papers in step 3 first. Only Crossref-verified papers are used."
    mine = S.txt.get(6, "")
    if i == 1:
        return llm(f"Suggest 5 ranked research topic ideas. Interest: {C(0, 'Interest') or 'not given'}. Base them on: {', '.join(o['Ideas from'])}. Rank by {o['Rank by']}. For each: title, feasibility, novelty, risk, fit for a {C(0, 'Level')} {C(0, 'Mode')}.")
    if i == 3:
        for r in sel().itertuples():
            if r.doi not in S.sums:
                S.sums[r.doi] = llm(f"Title: {r.title}\nAbstract: {r.abstract}\nDetail: {o['Detail']}. Give only: {', '.join(o['Include'])}. Say 'not in abstract' if missing.")
        return "\n\n".join(f"### {r.title}\n{S.sums[r.doi]}" for r in sel().itertuples())
    if i == 4:
        return llm(f"Explain every equation in the text. Level: {o['Level']}. Include: {', '.join(o['Show'])}.\nText:\n{t or ctx()}")
    if i == 5:
        return llm(f"Using ONLY these studies:\n{ctx()}\nFind research gaps of types: {', '.join(o['Gap types'])}. Rank by {o['Rank by']}. Give evidence with [n] references.")
    if i == 6:
        return llm(f"Studies:\n{ctx()}\n\nMy study:\n{t}\n\nBuild a markdown comparison table. Rows: {', '.join(o['Parameters'])}. Columns: My study, then each study [n]. Write 'not reported' when unknown. End with a 'What is new' statement.")
    if i == 7:
        return llm(f"Studies:\n{ctx()}\nMy study: {t or mine or 'not given'}\nProvide: {', '.join(o['Include'])}.")
    if i == 8:
        return llm(f"Domain pack: {PACK[C(0, 'Domain')]}\nFocus: {', '.join(o['Focus'])}\nStudy: {t or mine or 'not given'}\nWrite a method blueprint for a {C(0, 'Research type')} {C(0, 'Level')} study.")
    if i == 9:
        return llm(f"Study: {mine}\nPlan results. Charts: {o['Charts']}. Tables: {o['Tables']}. Diagrams: {o['Diagrams']}. Expected results as: {o['Expected results']}. Map each figure to the claim it supports. Never invent data. Give Mermaid code for requested diagrams.")
    if i == 10:
        return llm(f"Write a {o['Output']}: sections {', '.join(o['Sections'])}; tone {o['Tone']}.\nNotes:\n{t}\nEarlier analysis:\n{S.out.get(5, '')[:1500]}\nCite ONLY these references in {C(11, 'Style')} style:\n{refs()}\nEnd with a reference list and an AI-use disclosure.")
    if i == 11:
        n = len(sel()); bad = len(S.papers[S.papers.pick & ~S.papers.verified]) if len(S.papers) else 0
        return llm(f"Format these references in {o['Style']} style, one per line, using only the data given:\n{refs()}") + f"\n\n**Checks:** {n} verified references used, {bad} ticked papers excluded (DOI not verified). Template: {o['Template']}."
    if i == 12:
        rv = {p: llm(f"Act as the {p} reviewer for a Q1 journal. Focus: {PER[p]}. Be harsh and specific. List MAJOR and MINOR issues, quote the text, say why it matters, give a concrete fix.\n\nDRAFT:\n{t}") for p in o["Personas"]}
        dec = llm("Merge these reviews: decision (accept/minor/major/reject), ranked fix list, response-to-reviewers draft.\n\n" + "\n\n".join(f"{k}:\n{v}" for k, v in rv.items()))
        return "\n\n".join(f"### {k}\n{v}" for k, v in rv.items()) + f"\n\n### Editorial decision\n{dec}"
    if i == 13:
        return llm(f"Reviews:\n{S.out.get(12, 'none')}\nDraft:\n{t}\nDo: {', '.join(o['Actions'])}. Give the fix for each issue; if selected, write the response letter and a short re-review.")

def bib():
    out = []
    for n, r in enumerate(sel().itertuples()):
        au = " and ".join(r.authors.split(", "))
        out.append(f"@article{{ref{n + 1},\n  author = {{{au}}},\n  title = {{{r.title}}},\n  journal = {{{r.journal}}},\n  year = {{{r.year}}},\n  doi = {{{r.doi}}}\n}}")
    return "\n\n".join(out)

S.cur = nav; i = nav
name, grp, desc, fields = ST[i]
st.caption(f"Step {i + 1} of 15 · {grp} · {len(S.done)} complete")
st.title(name); st.write(desc)
for f in fields: field(i, f)
if i in TX: S.txt[i] = st.text_area(TX[i], value=S.txt.get(i, ""), height=200, key=f"t{i}")

if i == 0:
    st.info(f"{C(0, 'Level')} {C(0, 'Mode')} in {C(0, 'Domain')}, {C(0, 'Research type').lower()}. Settings feed every later step.")
elif i == 2:
    if st.button("Search", type="primary") and C(2, "Query"):
        with st.spinner("Searching OpenAlex and verifying DOIs..."):
            df = search(); q = C(2, "Quartile")
            if q != "Any":
                if sj:
                    ok = q_issns(sj.getvalue(), ("Q1",) if q == "Q1" else ("Q1", "Q2"))
                    df = df[df.issn.apply(lambda l: any(x in ok for x in l))]
                else: st.warning("Upload the SCImago CSV in the sidebar to filter by quartile.")
            with ThreadPoolExecutor(8) as ex: df["verified"] = list(ex.map(crossref_ok, df.doi))
            df["pick"] = False; S.papers = df.reset_index(drop=True)
    if len(S.papers):
        ed = st.data_editor(S.papers.drop(columns=["issn", "abstract"]), hide_index=True,
                            disabled=[c for c in S.papers.columns if c != "pick"])
        S.papers["pick"] = ed["pick"].values
        st.caption("Tick papers to use. Unverified DOIs are never cited.")
elif i == 14:
    md = "\n\n".join(f"# {ST[k][0]}\n\n{v}" for k, v in sorted(S.out.items()))
    st.download_button("Markdown (project)", md, "research_project.md")
    st.download_button("BibTeX (Zotero, EndNote, LaTeX)", bib(), "references.bib")
    try:
        from docx import Document
        d = Document()
        for ln in md.splitlines():
            d.add_heading(ln.lstrip("# "), 1) if ln.startswith("# ") else d.add_paragraph(ln)
        b = io.BytesIO(); d.save(b); st.download_button("DOCX", b.getvalue(), "research_project.docx")
    except ImportError: st.caption("pip install python-docx for DOCX export.")
    st.caption("For PDF or LaTeX: pandoc research_project.md -o research_project.pdf")
else:
    if st.button("Run", type="primary"):
        with st.spinner("Working..."): S.out[i] = run(i)
    if i in S.out: st.markdown(S.out[i])

c1, c2, _ = st.columns([1, 2, 6])
if c1.button("Back", disabled=i == 0): S.cur = i - 1; st.rerun()
if c2.button("Complete and next"): S.done.add(i); S.cur = min(i + 1, 14); st.rerun()
