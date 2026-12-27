"""BioLab X - Streamlit + Biopython bioinformatics workbench."""
import html, io, json, re
from collections import Counter
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from Bio import AlignIO, Entrez, Phylo, Restriction, SeqIO
from Bio.Align import MultipleSeqAlignment, PairwiseAligner
from Bio.Blast import NCBIWWW, NCBIXML
from Bio.Data import CodonTable
from Bio.PDB import PDBParser, PPBuilder
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils import MeltingTemp as mt, gc_fraction, molecular_weight
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# ================= PAGE, THEME, CSS =================
st._config.set_option("theme.base", "light")
st.set_page_config(page_title="BioLab X", page_icon="🧬", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#101b19;--muted:#66736f;--green:#176b55;--line:#e2e9e5;--soft:#f4f8f5;--white:#ffffff}
html,body,[class*="css"],button,input,textarea{font-family:'DM Sans',sans-serif!important;color:var(--ink)}
.stApp{background:#fff;color:var(--ink)}
[data-testid="stAppViewContainer"]{background:linear-gradient(180deg,#fff 0%,#fbfdfb 55%,#f5f9f6 100%)}
[data-testid="stHeader"]{background:rgba(255,255,255,.92)}
/* Completely restyled research-control sidebar */
[data-testid="stSidebar"]{background:#ffffff!important;border-right:1px solid #d7e4dc!important;box-shadow:10px 0 34px rgba(16,48,34,.09)!important}
[data-testid="stSidebar"]>div:first-child{padding:1.1rem .9rem 2rem!important}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.72rem!important}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{font-family:'Manrope',sans-serif!important;font-weight:900!important;letter-spacing:-.045em!important;color:#103d2d!important}
[data-testid="stSidebar"] label{color:#203c30!important;font-weight:750!important;font-size:.88rem!important}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] .stCaption{color:#64766c!important;font-weight:600!important}
[data-testid="stSidebar"] [data-testid="stTextInput"] input,[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#f6faf7!important;border:1px solid #cbdcd1!important;border-radius:9px!important}
[data-testid="stSidebar"] [data-testid="stCheckbox"]{padding:.22rem .35rem!important;border:1px solid #e2ebe5!important;border-radius:8px!important;background:#f9fcfa!important}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]{background:#176b55!important}
.sidebar-brand{padding:17px 15px;margin:0 0 18px;background:linear-gradient(145deg,#103d2d,#1c6248);border-radius:14px;color:white;box-shadow:0 10px 24px rgba(16,61,45,.18)}
.sidebar-brand .sb-eyebrow{font-size:9px;letter-spacing:.2em;font-weight:900;color:#b9d8c6}
.sidebar-brand .sb-title{font-family:Manrope,sans-serif;font-size:23px;line-height:1.05;font-weight:900;letter-spacing:-.05em;color:white;margin:8px 0}
.sidebar-brand .sb-copy{font-size:11px;line-height:1.5;color:#e0eee5}
.sidebar-section{padding:8px 10px;margin:10px 0 2px;border-left:3px solid #176b55;background:#f1f7f3;color:#174b37;font-size:10px;letter-spacing:.15em;font-weight:900;text-transform:uppercase}
h1,h2,h3{font-family:'Manrope',sans-serif!important;font-weight:800!important;letter-spacing:-.045em!important;color:#10251e!important}
h1{font-size:2.35rem!important} h2{font-size:1.65rem!important} h3{font-size:1.2rem!important}
p,label,.stCaption{color:#53645c}
.title{font-family:'Manrope',sans-serif;font-size:clamp(2.8rem,7vw,5.2rem);font-weight:800;letter-spacing:-.075em;color:#10251e;line-height:1.02;margin:1rem 0 .4rem}
.hero-kicker{font-size:.72rem;letter-spacing:.22em;text-transform:uppercase;font-weight:800;color:#28745c;margin-top:1.2rem}
.hero-sub{font-size:1.05rem;color:#63736b;font-weight:500;margin:.7rem 0 1.3rem}
.helix{display:inline-flex;gap:5px;align-items:center;margin:.4rem 0}
.helix span{display:inline-block;width:8px;height:8px;border-radius:50%;background:#1d795f;opacity:.9;animation:wave 1.8s ease-in-out infinite}
.helix.b span{background:#a5c6b4;animation-delay:-.8s!important}
@keyframes wave{50%{transform:translateY(8px) scale(.72)}}
.glass,[data-testid="stExpander"]{background:#fff;border:1px solid #e1eae4;border-radius:16px;box-shadow:0 8px 24px rgba(22,62,44,.045)}
.glass{padding:18px;margin:7px 0;transition:.2s}
.glass:hover{border-color:#9bbbab;box-shadow:0 12px 30px rgba(22,62,44,.08);transform:translateY(-2px)}
.big{font-size:2.1rem;font-weight:800;color:#176b55;overflow-wrap:anywhere;letter-spacing:-.04em}
/* Premium black action buttons */
.stButton>button,.stDownloadButton>button,[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"]{background:#101614!important;color:#ffffff!important;border:1px solid #101614!important;border-radius:9px!important;font-weight:900!important;letter-spacing:.055em!important;min-height:2.9rem!important;padding:.6rem 1.15rem!important;box-shadow:0 5px 14px rgba(10,25,18,.16)!important;transition:all .18s ease!important;opacity:1!important}
.stButton>button *, .stDownloadButton>button *,[data-testid="stBaseButton-primary"] *,[data-testid="stBaseButton-secondary"] *{color:#ffffff!important;fill:#ffffff!important;font-weight:900!important;opacity:1!important}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseButton-secondary"]:hover{background:#245b48!important;border-color:#245b48!important;color:#fff!important;box-shadow:0 8px 20px rgba(23,107,85,.2)!important;transform:translateY(-1px)}
.stButton>button:focus,.stDownloadButton>button:focus{color:#fff!important;border-color:#176b55!important;box-shadow:0 0 0 .2rem rgba(23,107,85,.15)!important}
/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid #e2e9e5}
[data-testid="stTabs"] button[role="tab"]{background:#f4f7f5;border:1px solid #e4ebe6;border-radius:8px 8px 0 0;color:#52635b;font-weight:700;padding:.65rem .9rem}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{background:#fff;color:#176b55;border-color:#d7e4dc;border-bottom:2px solid #176b55}
/* Inputs */
.stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#fff!important;border:1px solid #d8e2dc!important;border-radius:9px!important;color:#15251f!important}
.stTextInput input:focus,.stTextArea textarea:focus{border-color:#6e9b84!important;box-shadow:0 0 0 .15rem rgba(23,107,85,.1)!important}
.stTextArea textarea{font-family:'SFMono-Regular',Consolas,monospace!important;font-size:21px!important;font-weight:800!important;line-height:1.85!important;letter-spacing:.055em!important;min-height:340px!important;background:#fbfdfb!important;color:#10251e!important;-webkit-text-fill-color:#10251e!important}
[data-testid="stFileUploader"]{background:#fbfdfb;border:1px dashed #b9cfc1;border-radius:12px;padding:.5rem}
[data-testid="stExpander"] summary{font-weight:700;color:#18382b}
[data-testid="stDataFrame"]{border:1px solid #e2e9e5;border-radius:12px;overflow:hidden}
.stCodeBlock pre,.stCode pre,pre{font-size:16px!important;line-height:1.8!important;letter-spacing:.025em!important;border-radius:12px!important}
.stCodeBlock,.stCode{border:1px solid #e1eae4!important;border-radius:12px!important;background:#f6faf7!important}
.seq{font-family:Consolas,monospace;font-size:19px;line-height:1.9;letter-spacing:.055em;word-break:break-all;max-height:420px;overflow:auto;color:#173c2d;background:#f6faf7;border:1px solid #dce9e0;border-radius:12px;padding:18px}
mark{background:#dceee3;color:#15543e;border-radius:3px;padding:0 2px}
hr{border-color:#e3ebe6!important}
@media(max-width:700px){.title{font-size:2.8rem}.stTextArea textarea{font-size:19px!important;font-weight:800!important;min-height:300px!important}.stCodeBlock pre,.stCode pre{font-size:14px!important}[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:3px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>""", unsafe_allow_html=True)
dots = lambda c: f'<div class="helix {c}">' + "".join(
    f'<span style="animation-delay:{-i*.13 - (.8 if c else 0)}s"></span>' for i in range(24)) + "</div>"
st.markdown(f'<div class="hero-kicker">MOLECULAR SCIENCE · SEQUENCE INTELLIGENCE</div><div class="title">BioLab X<span style="color:#176b55">.</span></div>{dots("")}{dots("b")}<p class="hero-sub">A precision workspace for sequence analysis, molecular data and discovery.</p>', unsafe_allow_html=True)

# ================= STATE + HELPERS =================
S = st.session_state
for k, v in dict(seq="", records=[], pdbs={}, aln=None, hits=None, tree="", found=None, pubs=[]).items():
    S.setdefault(k, v)
if "pending" in S:  # load a new sequence before the text box is drawn
    S.seq = S.pop("pending")

@contextmanager
def safe():
    """Friendly errors instead of crashes."""
    try:
        yield
    except Exception as e:
        st.error(f"Something went wrong: {e}. Check the input and try again.")

def load(seq):
    S.pending = str(seq)
    st.rerun()

def clean(s):
    s = "".join(l for l in s.splitlines() if not l.startswith(">"))
    return re.sub(r"[^A-Za-z*]", "", s).upper()

def kind(s):
    if set(s) <= set("ACGTN"): return "DNA"
    if set(s) <= set("ACGUN"): return "RNA"
    return "Protein"

def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="glass">{label}<div class="big">{html.escape(str(value))}</div></div>', unsafe_allow_html=True)

def chart(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)", font=dict(family="DM Sans", color="#243b30"))
    st.plotly_chart(fig, use_container_width=True)

def table(df, name):
    st.dataframe(df, use_container_width=True, hide_index=True)
    x = io.BytesIO()
    # keep text that looks like a formula as plain text
    df.map(lambda v: "'" + v if isinstance(v, str) and v.startswith("=") else v).to_excel(x, index=False)
    a, b, c = st.columns(3)
    a.download_button("CSV", df.to_csv(index=False), f"{name}.csv", key=name+"c")
    b.download_button("Excel", x.getvalue(), f"{name}.xlsx", key=name+"x")
    c.download_button("JSON", df.to_json(orient="records"), f"{name}.json", key=name+"j")

def fasta(records):
    return "".join(f">{r.id} {r.description if r.description != r.id else ''}\n{r.seq}\n" for r in records)

def mass(s, t):
    letters = {"DNA": "ACGT", "RNA": "ACGU", "Protein": "ACDEFGHIKLMNPQRSTVWY"}[t]
    s = "".join(c for c in s if c in letters)
    return molecular_weight(s, "protein" if t == "Protein" else t) if s else 0

def fetch_record(db, acc):
    h = Entrez.efetch(db=db, id=acc.strip(), rettype="gbwithparts" if db == "nucleotide" else "gp", retmode="text")
    with h:
        return SeqIO.read(h, "genbank")

def fetch_pdb(pid):
    r = requests.get(f"https://files.rcsb.org/download/{pid.strip().upper()}.pdb", timeout=30)
    if r.status_code != 200:
        raise ValueError("No PDB-format file for that ID (very large entries are mmCIF only)")
    S.pdbs[pid.strip().upper()] = r.text

def parse_blast(handle):
    rows = []
    for rec in NCBIXML.parse(handle):
        for al in rec.alignments:
            for h in al.hsps:
                rows.append(dict(query=rec.query, hit=al.title, accession=al.accession,
                    identity=round(100*h.identities/h.align_length, 2), evalue=h.expect, bits=h.bits,
                    length=h.align_length, gaps=h.gaps or 0, q=h.query, match=h.match, s=h.sbjct,
                    qstart=h.query_start, sstart=h.sbjct_start))
    return pd.DataFrame(rows)

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("<div class='sidebar-brand'><div class='sb-eyebrow'>BIOLAB X · RESEARCH CONTROL</div><div class='sb-title'>Control<br>Centre</div><div class='sb-copy'>Configure molecular analysis, sequence parameters and research preferences.</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section'>01 / NCBI connection</div>", unsafe_allow_html=True)
    Entrez.email = st.text_input("Your email (required by NCBI)")
    st.markdown("<div class='sidebar-section'>02 / Analysis modules</div>", unsafe_allow_html=True)
    st.caption("Select the analyses to run")
    run = [n for n in ["Basics", "Strands", "Translation", "ORFs", "Protein", "Codons", "Motif", "Restriction"] if st.checkbox(n, True)]
    st.markdown("<div class='sidebar-section'>03 / Parameters</div>", unsafe_allow_html=True)
    tables = CodonTable.unambiguous_dna_by_id
    code = st.selectbox("Genetic code", list(tables), format_func=lambda i: f"{i}: {tables[i].names[0]}")
    enzymes = st.multiselect("Restriction enzymes", sorted(str(e) for e in Restriction.CommOnly), ["EcoRI", "BamHI", "HindIII"])
    min_orf = st.slider("Minimum ORF length (aa)", 5, 500, 30)
    window = st.slider("GC window (bases)", 10, 500, 50)
    st.markdown("<div class='sidebar-section'>04 / Visualization</div>", unsafe_allow_html=True)
    c1 = st.color_picker("Chart color 1", "#22d3ee")
    c2 = st.color_picker("Chart color 2", "#ec4899")
    raw = st.toggle("Show raw data")

tabs = st.tabs(["📥 Input", "🔬 Analysis", "📂 Files", "🚀 BLAST", "🧩 Alignment", "🧊 Structure", "🌳 Phylogeny", "🌐 NCBI", "💾 Export"])

# ================= 1. INPUT =================
with tabs[0], safe():
    st.markdown("<div class='sidebar-section'>01 / Start with a sample</div>", unsafe_allow_html=True)
    if st.button("LOAD DEMO SEQUENCE", type="primary", use_container_width=True):
        demo = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGGAATTCGGATCCATGAAAGCTTTTGTTCTGGCAGCTGCAGCTAAATAG"
        S.records = [SeqRecord(Seq(demo), id="demo1", description="demo gene"),
                     SeqRecord(Seq(demo[:60]), id="demo2", description="truncated"),
                     SeqRecord(Seq(demo.replace("GCC", "GCA")), id="demo3", description="variant")]
        S.tree = "((demo1:0.1,demo3:0.15):0.05,demo2:0.3);"
        load(demo)
    st.text_area("Paste a DNA, RNA or protein sequence", key="seq", height=300, help="Sequence editor · monospaced display for clearer reading")
    files = st.file_uploader("Upload files (FASTA, GenBank, FASTQ, PDB, BLAST XML, Clustal, Newick)", accept_multiple_files=True)
    if st.button("LOAD UPLOADED FILES", type="primary", use_container_width=True) and files:
        new, hits = [], []
        for f in files:
            with safe():
                text = f.getvalue().decode("utf-8", errors="replace")
                ext = f.name.lower().rsplit(".", 1)[-1]
                if ext in ("pdb", "ent"): S.pdbs[f.name] = text
                elif ext == "xml": hits.append(parse_blast(io.StringIO(text)))
                elif ext in ("aln", "clustal", "clw"): S.aln = AlignIO.read(io.StringIO(text), "clustal")
                elif ext in ("nwk", "tree", "newick"): S.tree = text
                else:
                    fmt = "genbank" if ext in ("gb", "gbk", "genbank") else "fastq" if ext in ("fq", "fastq") else "fasta"
                    got = list(SeqIO.parse(io.StringIO(text), fmt))
                    if not got: raise ValueError(f"{f.name}: no {fmt} records found")
                    new += got
                st.success(f"Loaded {f.name}")
        if new: S.records = new
        if hits: S.hits = pd.concat(hits, ignore_index=True)
        if new: S.pending = str(new[0].seq)
        if new: st.button("Show first sequence")
    a, b, c = st.columns(3)
    db = a.selectbox("NCBI database", ["nucleotide", "protein"])
    acc = b.text_input("Accession", placeholder="NM_000546")
    if c.button("Fetch from NCBI"):
        if not Entrez.email or not acc: st.warning("Add your email in the sidebar and an accession.")
        else:
            with st.spinner("Fetching from NCBI..."):
                rec = fetch_record(db, acc)
            S.records.append(rec)
            load(rec.seq)
    pid = st.text_input("PDB ID", placeholder="1CRN")
    if st.button("Fetch structure") and pid:
        with st.spinner("Fetching from RCSB..."):
            fetch_pdb(pid)
        st.success("Loaded. Open the Structure tab.")

seq = clean(S.seq)
typ = kind(seq) if seq else ""
report = {}

# ================= 2. SEQUENCE ANALYSIS =================
with tabs[1], safe():
    if not seq:
        st.info("Paste a sequence or load the demo in the Input tab.")
    else:
        nuc = typ != "Protein"
        dna = Seq(seq.replace("U", "T"))
        if "Basics" in run:
            gc = 100*gc_fraction(seq) if nuc else None
            report = dict(type=typ, length=len(seq), molecular_weight=round(mass(seq, typ), 2))
            cards([("Type", typ), ("Length", len(seq)), ("GC %", f"{gc:.1f}" if nuc else "n/a"), ("MW (Da)", f"{report['molecular_weight']:,}")])
            if nuc:
                tm = None
                with safe():
                    if len(seq) < 14: tm = mt.Tm_Wallace(seq, strict=False)
                    elif typ == "RNA": tm = mt.Tm_NN(seq, nn_table=mt.RNA_NN3)
                    elif "N" in seq: tm = mt.Tm_GC(seq, strict=False)
                    else: tm = mt.Tm_NN(seq)
                at = 100*sum(seq.count(x) for x in "ATU")/len(seq)
                report.update(gc=round(gc, 2), at=round(at, 2), tm=round(tm, 2) if tm is not None else None)
                cards([("AT/AU %", f"{at:.1f}"), ("Tm °C", report["tm"])])
                w = min(window, len(seq))
                pos = range(0, len(seq)-w+1, max(1, len(seq)//500))
                chart(px.line(x=list(pos), y=[100*gc_fraction(seq[i:i+w]) for i in pos], title="GC content",
                              labels={"x": "Position", "y": "GC %"}, color_discrete_sequence=[c1]))
        if nuc and "Strands" in run:
            s = Seq(seq)
            comp = s.complement_rna() if typ == "RNA" else s.complement()
            for name, val in [("Complement", comp), ("Reverse complement", comp[::-1]),
                              ("Transcription", s.transcribe()), ("Back-transcription", s.back_transcribe())]:
                st.caption(name); st.code(str(val), wrap_lines=True)
        frames = []
        if nuc:
            for strand, s in (("+", dna), ("-", dna.reverse_complement())):
                for f in range(3):
                    part = s[f:]
                    frames.append((strand, f+1, str(part[:len(part)//3*3].translate(table=code))))
        if nuc and "Translation" in run:
            st.subheader("Six reading frames")
            for strand, f, p in frames:
                st.caption(f"Frame {strand}{f}"); st.code(p, wrap_lines=True)
        orfs = []
        if nuc and "ORFs" in run:
            for strand, f, p in frames:
                for m in re.finditer(r"(?=(M[^*]*\*))", p):
                    # keep only the longest ORF per stop codon
                    if len(m[1])-1 >= min_orf and not any(o["strand"] == strand and o["frame"] == f and o["end_aa"] == m.start()+len(m[1]) for o in orfs):
                        orfs.append(dict(strand=strand, frame=f, start_aa=m.start()+1, end_aa=m.start()+len(m[1]), length=len(m[1])-1, protein=m[1][:-1]))
            st.subheader(f"ORFs found: {len(orfs)} (Met start; positions are in the frame, in amino acids)")
            if orfs: table(pd.DataFrame(orfs), "orfs")
        if "Protein" in run:
            prot = seq if not nuc else max((o["protein"] for o in orfs), key=len, default=frames[0][2].split("*")[0])
            prot = "".join(x for x in prot if x in "ACDEFGHIKLMNPQRSTVWY")
            if len(prot) > 1:
                p = ProteinAnalysis(prot)
                st.subheader("Protein properties" + (" (longest ORF or frame +1)" if nuc else ""))
                cards([("pI", f"{p.isoelectric_point():.2f}"), ("Instability", f"{p.instability_index():.1f}"),
                       ("Aromaticity", f"{p.aromaticity():.3f}"), ("GRAVY", f"{p.gravy():.3f}")])
                chart(px.bar(x=list(prot_c := Counter(prot)), y=list(prot_c.values()), title="Amino acid composition", color_discrete_sequence=[c2]))
        if nuc and "Codons" in run and len(seq) >= 3:
            n = Counter(str(dna[i:i+3]) for i in range(0, len(dna)//3*3, 3))
            table(pd.DataFrame([dict(codon=k, count=v, per_thousand=round(1000*v/sum(n.values()), 1)) for k, v in sorted(n.items())]), "codons")
        if "Motif" in run:
            motif = st.text_input("Motif to find (regex allowed, e.g. GAATTC or GG.CC)").upper()
            if motif:
                spans = [(m.start(1), m.end(1)) for m in re.finditer(f"(?=({motif}))", seq) if m[1]]
                st.write(f"{len(spans)} matches at positions: {[a+1 for a, _ in spans][:100]}")
                on = {i for a, b in spans for i in range(a, b)}
                view = "".join(f"<mark>{x}</mark>" if i in on else x for i, x in enumerate(seq[:10000]))
                st.markdown(f'<div class="glass seq">{view}</div>', unsafe_allow_html=True)
        if typ == "DNA" and "Restriction" in run and enzymes:
            st.subheader("Restriction analysis (linear DNA)")
            batch = Restriction.RestrictionBatch(enzymes)
            found = batch.search(dna)
            table(pd.DataFrame([dict(enzyme=str(e), cuts=len(v), positions=str(v)) for e, v in found.items()]), "sites")
            cuts = sorted({p-1 for v in found.values() for p in v})
            edges = [0] + cuts + [len(dna)]
            table(pd.DataFrame([dict(start=a+1, end=b, length=b-a, sequence=str(dna[a:b])) for a, b in zip(edges, edges[1:])]), "fragments")

# ================= 3. FILE PARSER =================
with tabs[2], safe():
    if not S.records:
        st.info("Upload sequence files or load the demo first.")
    else:
        rows = [dict(n=i, id=r.id, description=r.description, length=len(r), type=kind(str(r.seq).upper()),
                     gc=round(100*gc_fraction(r.seq), 2) if kind(str(r.seq).upper()) != "Protein" else 0,
                     avg_quality=round(float(np.mean(r.letter_annotations["phred_quality"])), 2) if "phred_quality" in r.letter_annotations and len(r) else None)
                for i, r in enumerate(S.records)]
        df = pd.DataFrame(rows)
        hi = max(int(df.length.max()), 1)
        lr = st.slider("Length range", 0, hi, (0, hi))
        gr = st.slider("GC % range (proteins count as 0)", 0, 100, (0, 100))
        by = st.selectbox("Sort by", ["length", "gc", "id"])
        df = df[df.length.between(*lr) & df.gc.between(*gr)].sort_values(by)
        table(df.drop(columns="n"), "records")
        chart(px.histogram(df, x="length", title="Sequence length distribution", color_discrete_sequence=[c1]))
        sel = [S.records[i] for i in df.n]
        if sel:
            i = st.selectbox("Inspect record", range(len(sel)), format_func=lambda i: sel[i].id)
            r = sel[i]
            if st.button("Analyze this sequence"): load(r.seq)
            if r.features:
                table(pd.DataFrame([dict(type=f.type, location=str(f.location), gene=";".join(map(str, f.qualifiers.get("gene", []))),
                    qualifiers=json.dumps(dict(f.qualifiers), default=str)) for f in r.features]), "features")
            q = r.letter_annotations.get("phred_quality")
            if q: chart(px.line(y=q, title="Quality per base", color_discrete_sequence=[c2]))
            fmt = st.selectbox("Convert to", ["fasta", "genbank", "tab", "fastq"])
            with safe():
                out = []
                for r in sel:
                    r = r[:]
                    r.annotations.setdefault("molecule_type", "protein" if kind(str(r.seq).upper()) == "Protein" else "DNA")
                    out.append(r)
                buf = io.StringIO()
                SeqIO.write(out, buf, fmt)
                st.download_button("Download converted", buf.getvalue(), f"converted.{fmt}")
            unique = list({str(r.seq).upper(): r for r in sel}.values())
            a, b = st.columns(2)
            a.download_button(f"Merged, no duplicates ({len(unique)})", fasta(unique), "unique.fasta")
            b.download_button("Join into one sequence", ">merged\n" + "".join(str(r.seq) for r in unique), "joined.fasta")
        if raw: st.text(fasta(S.records)[:5000])

# ================= 4. BLAST =================
with tabs[3], safe():
    prog = st.selectbox("Program", ["blastn", "blastp", "blastx", "tblastn"])
    bdb = st.selectbox("Database", ["nt", "pdbnt"] if prog in ("blastn", "tblastn") else ["nr", "swissprot", "pdb"])
    ev = st.number_input("E-value threshold", 1e-100, 1000.0, 0.01, format="%.2e")
    mx = st.slider("Max hits", 5, 100, 20)
    if st.button("🚀 Run BLAST"):
        need = "Protein" if prog in ("blastp", "tblastn") else "nucleotide"
        if not seq or (typ == "Protein") != (need == "Protein"):
            st.warning(f"{prog} needs a {need} query. Load one first.")
        else:
            NCBIWWW.email = Entrez.email
            with st.spinner("NCBI BLAST is running. This can take several minutes..."):
                with NCBIWWW.qblast(prog, bdb, seq, expect=ev, hitlist_size=mx) as h:
                    S.hits = parse_blast(h)
    up = st.file_uploader("Or parse a BLAST XML file", type="xml")
    if up and st.button("Parse XML"):
        S.hits = parse_blast(io.StringIO(up.getvalue().decode()))
    if S.hits is not None:
        if S.hits.empty: st.info("No hits. Try a higher E-value.")
        else:
            maxe = st.select_slider("Keep E-value up to", [1e-100, 1e-50, 1e-20, 1e-10, 1e-5, .01, 1, 10, 1000], 1000)
            mini = st.slider("Minimum identity %", 0, 100, 0)
            d = S.hits[(S.hits.evalue <= maxe) & (S.hits.identity >= mini)].reset_index(drop=True)
            table(d.drop(columns=["q", "match", "s"]), "blast_hits")
            if len(d):
                i = st.selectbox("View alignment", d.index, format_func=lambda i: f"{i+1}. {d.hit[i][:90]}")
                h = d.loc[i]
                st.code("\n\n".join(f"Query {h.q[j:j+60]}\n      {h.match[j:j+60]}\nSbjct {h.s[j:j+60]}" for j in range(0, len(h.q), 60)), language=None)
                st.download_button("Hit segments (FASTA)", "".join(f">{r.accession}_{n}\n{r.s.replace('-', '')}\n" for n, r in d.iterrows()), "hits.fasta")

# ================= 5. ALIGNMENT =================
with tabs[4], safe():
    a, b = st.columns(2)
    x = clean(a.text_area("Sequence A", seq[:2000], height=240))
    y = clean(b.text_area("Sequence B", height=240))
    mode = st.radio("Mode", ["global", "local"], horizontal=True)
    cols = st.columns(4)
    m, mm, go_, ge = [c.number_input(n, value=v) for c, n, v in zip(cols, ["Match", "Mismatch", "Gap open", "Gap extend"], [2.0, -1.0, -5.0, -0.5])]
    if st.button("Align"):
        if not x or not y: st.warning("Enter both sequences.")
        elif len(x)*len(y) > 25_000_000: st.warning("Too long for this app. Use shorter sequences.")
        else:
            al = PairwiseAligner(mode=mode, match_score=m, mismatch_score=mm, open_gap_score=go_, extend_gap_score=ge)
            res = al.align(x, y)
            if al.score(x, y) <= 0 and mode == "local": st.info("No positive local alignment.")
            else:
                best = res[0]
                p, q = best[0], best[1]
                cards([("Score", best.score), ("Identity %", f"{100*sum(i == j for i, j in zip(p, q))/len(p):.1f}")])
                st.code(str(best), language=None)
    st.subheader("Multiple sequence alignment")
    up = st.file_uploader("Aligned Clustal or FASTA file", key="msa")
    if up and st.button("Parse alignment"):
        text = up.getvalue().decode()
        S.aln = AlignIO.read(io.StringIO(text), "fasta" if text.lstrip().startswith(">") else "clustal")
    if S.aln:
        columns = [Counter(S.aln[:, i]).most_common(1)[0] for i in range(S.aln.get_alignment_length())]
        st.caption("Consensus (most common character per column)")
        st.code("".join(c for c, _ in columns), wrap_lines=True)
        chart(px.line(y=[100*n/len(S.aln) for _, n in columns], title="Conservation %", color_discrete_sequence=[c1]))
        st.code("\n".join(f"{r.id[:15]:15} {r.seq}" for r in S.aln), language=None)

# ================= 6. PDB STRUCTURE =================
with tabs[5], safe():
    if not S.pdbs:
        st.info("Fetch a PDB ID or upload a .pdb file in the Input tab.")
    else:
        name = st.selectbox("Structure", list(S.pdbs))
        text = S.pdbs[name]
        model = next(PDBParser(QUIET=True).get_structure("s", io.StringIO(text)).get_models())
        atoms = list(model.get_atoms())
        cards([("Chains", len(list(model))), ("Atoms (model 1)", len(atoms))])
        table(pd.DataFrame([dict(chain=c.id, residues=sum(r.id[0] == " " for r in c),
            hetero=", ".join(sorted({r.resname for r in c if r.id[0].startswith("H_")})),
            waters=sum(r.id[0] == "W" for r in c)) for c in model]), "chains")
        angles = []
        for c in model:
            for pp in PPBuilder().build_peptides(c):
                st.caption(f"Chain {c.id} segment"); st.code(str(pp.get_sequence()), wrap_lines=True)
                angles += [(np.degrees(a), np.degrees(b)) for a, b in pp.get_phi_psi_list() if a is not None and b is not None]
        if angles:
            fig = go.Figure(go.Scatter(x=[a for a, _ in angles], y=[b for _, b in angles], mode="markers", marker_color=c2))
            fig.update_layout(title="Ramachandran plot", xaxis=dict(title="phi", range=[-180, 180]), yaxis=dict(title="psi", range=[-180, 180]), height=500)
            chart(fig)
        st.subheader("Distance between two atoms")
        label = lambda i: f"{atoms[i].parent.parent.id}:{atoms[i].parent.resname}{atoms[i].parent.id[1]}:{atoms[i].name} #{atoms[i].serial_number}"
        a, b = st.columns(2)
        i = a.selectbox("Atom 1", range(len(atoms)), format_func=label)
        j = b.selectbox("Atom 2", range(len(atoms)), format_func=label, index=min(10, len(atoms)-1))
        cards([("Distance (Å)", f"{atoms[i]-atoms[j]:.2f}")])
        ss = [l for l in text.splitlines() if l.startswith(("HELIX", "SHEET"))]
        st.subheader("Secondary structure records")
        st.code("\n".join(ss) or "None recorded in this file", language=None)
        if raw: st.code(text[:5000], language=None)

# ================= 7. PHYLOGENY =================
with tabs[6], safe():
    up = st.file_uploader("Newick tree", key="nwk")
    if up and st.button("Load tree"): S.tree = up.getvalue().decode()
    method = st.radio("Method", ["nj", "upgma"], horizontal=True)
    if st.button("Build tree from alignment"):
        if not S.aln or len(S.aln) < 3: st.warning("Load an aligned file with 3+ sequences (Alignment tab).")
        else:
            dm = DistanceCalculator("identity").get_distance(S.aln)
            tree = getattr(DistanceTreeConstructor(), method)(dm)
            buf = io.StringIO(); Phylo.write(tree, buf, "newick"); S.tree = buf.getvalue()
    if st.button("Build from loaded records (equal lengths only)"):
        if len(S.records) < 3 or len({len(r) for r in S.records}) > 1:
            st.warning("Need 3+ records of equal length. Otherwise align them first.")
        else:
            S.aln = MultipleSeqAlignment(S.records)
            st.success("Alignment created. Now press Build tree from alignment.")
    if S.tree:
        tree = Phylo.read(io.StringIO(S.tree), "newick")
        with plt.style.context("default"):
            fig, ax = plt.subplots(figsize=(10, max(4, .35*tree.count_terminals())))
            Phylo.draw(tree, axes=ax, do_show=False)
            png = io.BytesIO(); fig.savefig(png, format="png", dpi=160, bbox_inches="tight"); plt.close(fig)
        st.image(png.getvalue())
        st.download_button("Tree PNG", png.getvalue(), "tree.png")
        st.download_button("Tree Newick", S.tree, "tree.nwk")

# ================= 8. NCBI / ENTREZ =================
with tabs[7], safe():
    where = st.selectbox("Search in", ["pubmed", "nucleotide", "protein"])
    term = st.text_input("Keywords")
    if st.button("Search NCBI"):
        if not Entrez.email or not term: st.warning("Add your email (sidebar) and keywords.")
        else:
            with st.spinner("Searching..."):
                with Entrez.esearch(db=where, term=term, retmax=10) as h: ids = Entrez.read(h)["IdList"]
                if not ids: st.info("No results.")
                elif where == "pubmed":
                    with Entrez.efetch(db="pubmed", id=",".join(ids), retmode="xml") as h: S.pubs = Entrez.read(h)["PubmedArticle"]
                else:
                    with Entrez.esummary(db=where, id=",".join(ids)) as h:
                        S.found = (where, [(str(r["AccessionVersion"]), str(r["Title"])) for r in Entrez.read(h)])
    if where == "pubmed":
        for art in S.pubs:
            d = art["MedlineCitation"]["Article"]
            with st.expander(str(d["ArticleTitle"])):
                st.write(", ".join(f"{a.get('LastName', a.get('CollectiveName', ''))} {a.get('Initials', '')}" for a in d.get("AuthorList", [])))
                st.write(" ".join(map(str, d.get("Abstract", {}).get("AbstractText", ["No abstract."]))))
    elif S.found and S.found[0] == where:
        pick = st.selectbox("Results", S.found[1], format_func=lambda r: f"{r[0]} | {r[1][:80]}")
        if st.button("Load into Analysis"):
            with st.spinner("Fetching..."):
                rec = fetch_record(where, pick[0])
            S.records.append(rec)
            load(rec.seq)

# ================= 9. EXPORT =================
with tabs[8], safe():
    if not (seq or S.records):
        st.info("Nothing to export yet.")
    else:
        summary = dict(report, sequence=seq, records=len(S.records), blast_hits=0 if S.hits is None else len(S.hits))
        txt = "BioLab X report\n\n" + "\n".join(f"{k}: {v}" for k, v in summary.items())
        page = f"<meta charset='utf-8'><body style='font-family:sans-serif;word-break:break-all'><h1>BioLab X report</h1><pre style='white-space:pre-wrap'>{html.escape(txt)}</pre>"
        if S.hits is not None and len(S.hits):
            page += "<h2>BLAST hits</h2>" + S.hits.drop(columns=["q", "match", "s"]).to_html(index=False)
        st.download_button("HTML report (print to PDF)", page, "report.html")
        st.download_button("TXT report", txt, "report.txt")
        st.download_button("FASTA", fasta(S.records) or f">query\n{seq}\n", "sequences.fasta")
        table(pd.DataFrame([summary]), "summary")
