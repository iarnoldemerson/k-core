"""Streamlit app for residue contact-graph k-core analysis of PDB structures."""

from __future__ import annotations

import io
import json
from collections import defaultdict

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


st.set_page_config(page_title="Protein k-core explorer", page_icon="🧬", layout="wide")

CORE_COLORS = [
    "#440154", "#482878", "#3e4989", "#31688e", "#26828e",
    "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725",
]


def parse_structure(pdb_text: str, chain_choice: str) -> tuple[list[dict], dict]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", io.StringIO(pdb_text))
    model = next(structure.get_models(), None)
    if model is None:
        raise ValueError("No coordinate model was found in this PDB file.")

    chains = [c.id for c in model if any(is_aa(r, standard=False) and r.has_id("CA") for r in c)]
    if not chains:
        raise ValueError("No amino-acid residues with alpha-carbon (CA) atoms were found.")
    if chain_choice == "All chains":
        chosen = set(chains)
    else:
        chosen = {chain_choice}

    residues: list[dict] = []
    for chain in model:
        if chain.id not in chosen:
            continue
        for residue in chain:
            if not is_aa(residue, standard=False) or not residue.has_id("CA"):
                continue
            hetflag, number, insertion = residue.id
            if hetflag.strip():
                continue
            residues.append({
                "key": (chain.id, int(number), str(insertion).strip()),
                "chain": chain.id,
                "number": int(number),
                "insertion": str(insertion).strip(),
                "resname": residue.resname,
                "coord": residue["CA"].coord.astype(float),
            })
    if not residues:
        raise ValueError("The selected chain has no standard amino-acid residues with CA atoms.")
    return residues, {"chains": chains, "model": model}


def analyze(residues: list[dict], cutoff: float) -> tuple[nx.Graph, list[dict]]:
    graph = nx.Graph()
    for i, residue in enumerate(residues):
        graph.add_node(residue["key"], residue_index=i)
    # CA contact graph: an edge joins residues within the selected distance.
    for i, left in enumerate(residues):
        for j in range(i + 1, len(residues)):
            right = residues[j]
            delta = left["coord"] - right["coord"]
            distance = float((delta @ delta) ** 0.5)
            if distance <= cutoff:
                graph.add_edge(left["key"], right["key"], distance=distance)
    cores = batagelj_zaversnik_core_decomposition(graph)
    annotated = []
    for item in residues:
        row = {k: v for k, v in item.items() if k not in ("key", "coord")}
        row["core"] = int(cores[item["key"]])
        row["degree"] = int(graph.degree[item["key"]])
        row["key"] = item["key"]
        annotated.append(row)
    return graph, annotated


def batagelj_zaversnik_core_decomposition(graph: nx.Graph) -> dict:
    """Return every node's core number using Batagelj–Zaversnik's O(n + m) algorithm.

    Nodes are sorted into degree buckets. During the vertex scan, a neighbor's
    degree is lowered only when it is greater than the current vertex's degree;
    the resulting degree is that node's coreness.
    """
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    degree = {v: graph.degree[v] for v in nodes}
    max_degree = max(degree.values())
    bins = [0] * (max_degree + 1)
    for d in degree.values():
        bins[d] += 1

    # Convert degree counts to the first position of each degree bucket.
    start = 0
    for d, count in enumerate(bins):
        bins[d] = start
        start += count

    vertices = [None] * n
    position = {}
    for v in nodes:
        d = degree[v]
        position[v] = bins[d]
        vertices[bins[d]] = v
        bins[d] += 1

    # Restore bucket starts after the placement pass.
    for d in range(max_degree, 0, -1):
        bins[d] = bins[d - 1]
    bins[0] = 0

    for i in range(n):
        v = vertices[i]
        for u in graph.neighbors(v):
            if degree[u] > degree[v]:
                du = degree[u]
                pu = position[u]
                pw = bins[du]
                w = vertices[pw]
                if u != w:
                    vertices[pu], vertices[pw] = w, u
                    position[u], position[w] = pw, pu
                bins[du] += 1
                degree[u] -= 1
    return degree


def pdb_residue_selector(chain_id: str, number: int, insertion: str) -> str:
    selector = {"chain": chain_id, "resi": number}
    if insertion:
        selector["icode"] = insertion
    return json.dumps(selector)


def render_viewer(pdb_text: str, rows: list[dict], height: int = 610) -> None:
    max_core = max((r["core"] for r in rows), default=0)
    styles = []
    for row in rows:
        color = CORE_COLORS[min(row["core"], len(CORE_COLORS) - 1)]
        selector = pdb_residue_selector(row["chain"], row["number"], row["insertion"])
        styles.append(f"viewer.setStyle({selector}, {{cartoon: {{color: '{color}'}}}});")
    pdb_json = json.dumps(pdb_text)
    style_js = "\n".join(styles)
    html = f"""<!doctype html><html><head>
      <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
      <style>html,body,#viewer{{margin:0;width:100%;height:100%;overflow:hidden;background:#fff;}}</style>
      </head><body><div id="viewer"></div><script>
      const viewer=$3Dmol.createViewer(document.getElementById('viewer'),{{backgroundColor:'white'}});
      viewer.addModel({pdb_json},'pdb');
      viewer.setStyle({{}}, {{cartoon: {{color: '#d1d5db'}}}});
      {style_js}
      viewer.zoomTo(); viewer.zoom(0.9); viewer.render();
      </script></body></html>"""
    components.html(html, height=height, scrolling=False)
    if max_core >= len(CORE_COLORS):
        st.caption(f"Core levels above {len(CORE_COLORS)-1} share the highest palette color.")


def main() -> None:
    st.title("🧬 Protein k-core explorer")
    st.write("Build a residue contact graph from a PDB structure, calculate each residue’s k-core number, and inspect the result in 3D.")

    with st.sidebar:
        st.header("Structure")
        source = st.radio("Input method", ["Upload a PDB file", "PDB ID"], horizontal=False)
        pdb_text = None
        filename = "uploaded structure"
        if source == "Upload a PDB file":
            upload = st.file_uploader("Choose a .pdb or .ent file", type=["pdb", "ent", "txt"])
            if upload:
                pdb_text = upload.getvalue().decode("utf-8", errors="replace")
                filename = upload.name
        else:
            pdb_id = st.text_input("PDB accession", placeholder="e.g. 1CRN", max_chars=8).strip().upper()
            if st.button("Load structure", type="primary", disabled=not pdb_id):
                try:
                    import requests
                    response = requests.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=25)
                    response.raise_for_status()
                    st.session_state["pdb_text"] = response.text
                    st.session_state["pdb_filename"] = f"{pdb_id}.pdb"
                except Exception as exc:
                    st.error(f"Could not load {pdb_id}: {exc}")
            pdb_text = st.session_state.get("pdb_text")
            filename = st.session_state.get("pdb_filename", "PDB structure")

    if not pdb_text:
        st.info("Upload a PDB file or enter a PDB accession in the sidebar to begin.")
        st.markdown("**Method:** each amino acid with a CA atom is a graph node. Two residues are connected when their CA atoms are within the selected cutoff. The core number is the largest *k* for which a residue remains in the graph’s *k*-core.")
        return

    try:
        all_residues, meta = parse_structure(pdb_text, "All chains")
    except Exception as exc:
        st.error(f"Could not parse structure: {exc}")
        return

    controls = st.columns([1, 1, 2])
    chain_choice = controls[0].selectbox("Chain", ["All chains", *meta["chains"]])
    cutoff = controls[1].slider("CA contact cutoff (Å)", min_value=4.0, max_value=12.0, value=8.0, step=0.5)
    controls[2].caption(f"Loaded **{filename}** · {len(meta['chains'])} chain(s) detected")
    try:
        residues, _ = parse_structure(pdb_text, chain_choice)
        graph, rows = analyze(residues, cutoff)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        return

    by_core: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_core[row["core"]].append(row)
    max_core = max(by_core)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Residues", len(rows))
    m2.metric("Contact edges", graph.number_of_edges())
    m3.metric("Highest core", max_core)
    m4.metric("Core levels", len(by_core))

    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.subheader("Residues by core")
        selected_cores = st.multiselect("Show core levels", sorted(by_core), default=sorted(by_core))
        table_rows = []
        for core in selected_cores:
            for row in by_core[core]:
                table_rows.append({
                    "Core": core,
                    "Chain": row["chain"] if row["chain"] != " " else "_",
                    "Residue": f"{row['resname']} {row['number']}{row['insertion']}",
                    "Degree": row["degree"],
                })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True, height=410)
        with st.expander("Core summary"):
            st.dataframe(pd.DataFrame([{"Core": k, "Residues": len(v), "Residue names": ", ".join(f"{r['chain'].strip() or '_'}:{r['resname']}{r['number']}{r['insertion']}" for r in v)} for k, v in sorted(by_core.items())]), use_container_width=True, hide_index=True)

    with right:
        st.subheader("3D structure by core")
        st.caption("Residues use a low-to-high viridis color scale; the legend shows the core number.")
        render_viewer(pdb_text, rows)
        legend = " &nbsp; ".join(f"<span style='display:inline-block;width:16px;height:12px;background:{CORE_COLORS[min(k, len(CORE_COLORS)-1)]};margin-right:4px'></span><b>{k}</b>" for k in sorted(by_core))
        st.markdown(f"<div style='line-height:2'>{legend}</div>", unsafe_allow_html=True)

    st.download_button("Download residue core assignments (CSV)", pd.DataFrame([{k: v for k, v in r.items() if k != "key"} for r in rows]).to_csv(index=False), file_name="k_core_residues.csv", mime="text/csv")


if __name__ == "__main__":
    main()
