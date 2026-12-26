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
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
html,body,h1,h2,h3,p,label,button{font-family:'Space Grotesk',sans-serif}
.stApp{background:radial-gradient(circle at 10% 0%,#3b146655,transparent 45%),radial-gradient(circle at 90% 20%,#06607055,transparent 40%),#080914}
[data-testid="stSidebar"]{background:#0e0f22e6;border-right:1px solid #a855f7;box-shadow:0 0 25px #a855f755}
.glass,[data-testid="stExpander"]{background:#ffffff0b;backdrop-filter:blur(14px);border:1px solid #ffffff22;border-radius:18px}
.glass{padding:18px;margin:6px 0;transition:.25s}
.glass:hover{transform:translateY(-4px);border-color:#22d3ee;box-shadow:0 0 24px #22d3ee55}
.big{font-size:2.1rem;font-weight:700;color:#67e8f9;overflow-wrap:anywhere}
.title{font-size:clamp(2.6rem,7vw,5rem);font-weight:700;background:linear-gradient(90deg,#a855f7,#22d3ee,#ec4899,#a855f7);background-size:300%;-webkit-background-clip:text;color:transparent;animation:flow 6s linear infinite}
@keyframes flow{to{background-position:300%}}
.helix span{display:inline-block;width:10px;height:10px;margin:0 5px;border-radius:50%;background:#22d3ee;box-shadow:0 0 10px #22d3ee;animation:wave 1.6s ease-in-out infinite}
.helix.b span{background:#ec4899;box-shadow:0 0 10px #ec4899;animation-delay:-.8s!important}
@keyframes wave{50%{transform:translateY(16px) scale(.6)}}
.stButton button,.stDownloadButton button{border-radius:12px;border:0;color:white;background:linear-gradient(90deg,#7c3aed,#0891b2,#db2777);box-shadow:0 0 12px #a855f766;transition:.2s}
.stButton button:hover,.stDownloadButton button:hover{color:white;transform:scale(1.04);box-shadow:0 0 24px #ec4899}
mark{background:#ec4899;color:white;border-radius:3px}
.seq{font-family:monospace;word-break:break-all;max-height:260px;overflow:auto}
@media(prefers-reduced-motion:reduce){*{animation:none!important}}
</style>""", unsafe_allow_html=True)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Inter:wght@400;500;600&display=swap');
.stApp{background:#FFF8F1 !important;font-family:'Inter',sans-serif !important;color:#2B1A12 !important}
[data-testid="stSidebar"]{background:#FFF1E6 !important;border-right:1px solid #F2C4A0 !important}
h1,h2,h3,.title{font-family:'Fraunces',serif !important;color:#2B1A12 !important;background:none !important;-webkit-text-fill-color:#2B1A12 !important}
.big{color:#C96F4A !important}
.glass,[data-testid="stExpander"]{background:white !important;border:1px solid #F6DCC8 !important;border-radius:20px !important;box-shadow:0 10px 30px rgba(201,111,74,.08) !important}
.helix span{background:#F2C4A0 !important;box-shadow:0 0 10px #F2C4A0 !important}
.helix.b span{background:#C96F4A !important;box-shadow:0 0 10px #C96F4A !important}
.stButton button,.stDownloadButton button{background:#C96F4A !important;color:white !important;border-radius:999px !important}
mark{background:#F2C4A0 !important;color:#2B1A12 !important}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,900&family=Inter:wght@400;500;600;700&display=swap');
.stApp{background:radial-gradient(900px 500px at 85% -10%,#E7EFE6,transparent),linear-gradient(#FAF7F0,#F3EEE3) !important;font-family:'Inter',sans-serif !important;color:#14231C !important}
[data-testid="stSidebar"]{background:#0E2A21 !important;border-right:1px solid #C6A15B !important}
[data-testid="stSidebar"] *{color:#F3E9D2 !important}
[data-testid="stHeader"]{background:transparent !important}
h1,h2,h3,.title{font-family:'Fraunces',serif !important;font-weight:900 !important;letter-spacing:-.02em !important;color:#0E2A21 !important;background:none !important;-webkit-text-fill-color:#0E2A21 !important}
.big{color:#B08A3E !important}
.glass,[data-testid="stExpander"]{background:rgba(255,255,255,.82) !important;border:1px solid #E3D5B8 !important;border-radius:22px !important;box-shadow:0 18px 45px rgba(14,42,33,.10) !important;backdrop-filter:blur(10px)}
textarea,input,[data-baseweb="select"]>div,[data-testid="stFileUploaderDropzone"]{background:white !important;color:#14231C !important;border:1px solid #D8C69A !important;border-radius:14px !important}
[data-baseweb="tag"]{background:#0E2A21 !important;color:#F3E9D2 !important;border:1px solid #C6A15B !important}
.stButton button,.stDownloadButton button{background:#0E2A21 !important;color:#F3E9D2 !important;border:1px solid #C6A15B !important;border-radius:999px !important;font-weight:600 !important;letter-spacing:.02em}
.stButton button:hover{background:#174636 !important;transform:translateY(-1px)}
.helix span{width:7px !important;height:7px !important;background:#C6A15B !important;box-shadow:0 0 0 3px rgba(198,161,91,.18) !important;border-radius:50% !important}
.helix.b span{background:#0E2A21 !important;box-shadow:0 0 0 3px rgba(14,42,33,.14) !important}
mark{background:#EAD9AE !important;color:#0E2A21 !important;border-radius:4px;padding:0 3px}
.labitems{position:fixed;right:26px;top:110px;display:flex;flex-direction:column;gap:14px;z-index:0;opacity:.9}
.labitems div{width:52px;height:52px;display:grid;place-items:center;background:white;border:1px solid #E3D5B8;border-radius:16px;box-shadow:0 12px 30px rgba(14,42,33,.10);font-size:24px}
</style>
<div class="labitems"><div>⚗️</div><div>🧬</div><div>🔬</div><div>🧪</div></div>
""", unsafe_allow_html=True)
dots = lambda c: f'<div class="helix {c}">' + "".join(
    f'<span style="animation-delay:{-i*.13 - (.8 if c else 0)}s"></span>' for i in range(24)) + "</div>"
st.markdown(f'<div class="title">🧬 BioLab X</div>{dots("")}{dots("b")}<p>Your neon bioinformatics workbench. Start in the Input tab.</p>', unsafe_allow_html=True)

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
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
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
    st.header("⚙️ Customize")
    Entrez.email = st.text_input("Your email (required by NCBI)")
    st.caption("Analyses to run")
    run = [n for n in ["Basics", "Strands", "Translation", "ORFs", "Protein", "Codons", "Motif", "Restriction"] if st.checkbox(n, True)]
    tables = CodonTable.unambiguous_dna_by_id
    code = st.selectbox("Genetic code", list(tables), format_func=lambda i: f"{i}: {tables[i].names[0]}")
    enzymes = st.multiselect("Restriction enzymes", sorted(str(e) for e in Restriction.CommOnly), ["EcoRI", "BamHI", "HindIII"])
    min_orf = st.slider("Minimum ORF length (aa)", 5, 500, 30)
    window = st.slider("GC window (bases)", 10, 500, 50)
    c1 = st.color_picker("Chart color 1", "#22d3ee")
    c2 = st.color_picker("Chart color 2", "#ec4899")
    raw = st.toggle("Show raw data")

tabs = st.tabs(["📥 Input", "🔬 Analysis", "📂 Files", "🚀 BLAST", "🧩 Alignment", "🧊 Structure", "🌳 Phylogeny", "🌐 NCBI", "💾 Export"])

# ================= 1. INPUT =================
with tabs[0], safe():
    if st.button("✨ Load demo data"):
        demo = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGGAATTCGGATCCATGAAAGCTTTTGTTCTGGCAGCTGCAGCTAAATAG"
        S.records = [SeqRecord(Seq(demo), id="demo1", description="demo gene"),
                     SeqRecord(Seq(demo[:60]), id="demo2", description="truncated"),
                     SeqRecord(Seq(demo.replace("GCC", "GCA")), id="demo3", description="variant")]
        S.tree = "((demo1:0.1,demo3:0.15):0.05,demo2:0.3);"
        load(demo)
    st.text_area("Paste a DNA, RNA or protein sequence", key="seq", height=160)
    files = st.file_uploader("Upload files (FASTA, GenBank, FASTQ, PDB, BLAST XML, Clustal, Newick)", accept_multiple_files=True)
    if st.button("Load uploaded files") and files:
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
    run_all = st.toggle(f"Run for all loaded sequences ({len(S.records)})", value=len(S.records) > 1)
    if st.button("🚀 Run BLAST"):
        need = "Protein" if prog in ("blastp", "tblastn") else "nucleotide"
        queries = [(r.id, clean(str(r.seq))) for r in S.records] if run_all and S.records else [("current_sequence", seq)]
        queries = [(n, s) for n, s in queries if s and (kind(s) == "Protein") == (need == "Protein")]
        if not queries:
            st.warning(f"{prog} needs a {need} query. Load one first.")
        else:
            NCBIWWW.email = Entrez.email
            frames, bar = [], st.progress(0)
            for i, (name, qseq) in enumerate(queries, 1):
                with st.spinner(f"BLAST {i}/{len(queries)}: {name}"):
                    with NCBIWWW.qblast(prog, bdb, f">{name}\n{qseq}", expect=ev, hitlist_size=mx) as h:
                        df = parse_blast(h)
                if not df.empty: df["query"] = name
                frames.append(df)
                bar.progress(i / len(queries))
            S.hits = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            st.success(f"Done: {len(queries)} sequences, {len(S.hits)} hits")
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
    x = clean(a.text_area("Sequence A", seq[:2000]))
    y = clean(b.text_area("Sequence B"))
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
        with plt.style.context("dark_background"):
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
