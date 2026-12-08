"""Shared UI primitives and measured project data for the Streamlit app."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.utils import PROJECT_ROOT


def apply_app_styles() -> None:
    """Apply the AerialVision design system across every multipage route."""
    st.markdown(
        """
        <style>
        :root {
          --av-navy: #101b2d; --av-navy-2: #17263c; --av-blue: #2563eb;
          --av-blue-dark: #1d4ed8; --av-text: #182334; --av-muted: #66758a;
          --av-line: #e2e8f0; --av-surface: #ffffff; --av-canvas: #f5f7fb;
          --av-radius: 14px;
        }
        html, body, [class*="stApp"] { font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        [data-testid="stAppViewContainer"] { background: var(--av-canvas); color: var(--av-text); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] { background: var(--av-navy); border-right: 1px solid #26364c; position: relative; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] small { color: #dce6f3; }
        [data-testid="stSidebar"] hr { border-color: #304159; }
        [data-testid="stSidebarHeader"] { padding: .6rem .8rem .2rem; }
        [data-testid="stSidebarHeader"] img { max-height: 58px !important; max-width: 100% !important; object-fit: contain; object-position: left center; }
        [data-testid="stSidebarNav"] { padding-top: .55rem; }
        [data-testid="stSidebarNav"] a { border-radius: 9px; margin: 3px 8px; color: #dce6f3 !important; }
        [data-testid="stSidebarNav"] a:hover { background: #243650; color: #fff !important; }
        [data-testid="stSidebarNav"] a[aria-current="page"] { background: #244a83; color: #fff !important; font-weight: 650; }
        [data-testid="stSidebarNav"] a span { color: inherit !important; }
        .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
        h1, h2, h3 { color: var(--av-text); letter-spacing: -.025em; }
        h1 { font-size: clamp(1.8rem, 3vw, 2.35rem) !important; font-weight: 700 !important; }
        h2 { font-weight: 650 !important; }
        .av-page-kicker { color:var(--av-blue); font-size:.72rem; font-weight:750; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.35rem; }
        .av-page-title { color:var(--av-text); font-size:clamp(1.8rem,3vw,2.4rem); font-weight:730; letter-spacing:-.04em; line-height:1.1; margin:0; }
        .av-page-description { color:var(--av-muted); font-size:1rem; line-height:1.55; margin:.6rem 0 1.35rem; max-width:900px; }
        .av-card { background:var(--av-surface); border:1px solid var(--av-line); border-radius:var(--av-radius); padding:1.15rem 1.25rem; box-shadow:0 3px 12px rgba(16,27,45,.035); height:100%; }
        .av-card-title { color:#718096; font-size:.76rem; font-weight:650; letter-spacing:.05em; text-transform:uppercase; }
        .av-card-value { color:var(--av-text); font-size:1.7rem; font-weight:720; margin-top:.45rem; }
        .av-card-caption { color:var(--av-muted); font-size:.82rem; margin-top:.2rem; }
        .av-callout { background:#eff6ff; color:#24466f; border:1px solid #cfe0f8; padding:.9rem 1rem; border-radius:11px; }
        .av-status { display:inline-flex; align-items:center; border-radius:99px; padding:.27rem .65rem; font-size:.75rem; font-weight:650; background:#e8f5ee; color:#236747; }
        div[data-testid="stMetric"] { background:white; border:1px solid var(--av-line); padding:.9rem 1rem; border-radius:12px; box-shadow:0 2px 8px rgba(16,27,45,.025); }
        div[data-testid="stMetricLabel"] { color:#64748b; }
        div[data-testid="stFileUploader"] section { border:1px dashed #9bb4d2; background:#fff; border-radius:13px; }
        div[data-testid="stFileUploader"] section:hover { border-color:var(--av-blue); }
        .stButton > button, .stDownloadButton > button { border-radius:9px; font-weight:620; min-height:2.6rem; }
        .stButton > button[kind="primary"] { background:var(--av-blue); border-color:var(--av-blue); }
        .stButton > button[kind="primary"]:hover { background:var(--av-blue-dark); border-color:var(--av-blue-dark); }
        [data-testid="stDataFrame"], [data-testid="stDataEditor"] { border:1px solid var(--av-line); border-radius:11px; overflow:hidden; }
        [data-testid="stExpander"] { background:#fff; border:1px solid var(--av-line); border-radius:11px; }
        [data-testid="stTabs"] button { font-weight:620; }
        @media (max-width: 900px) {
          .block-container { padding-left:1.2rem; padding-right:1.2rem; }
          div[data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:.8rem; }
          div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] { flex:1 1 calc(50% - .4rem) !important; min-width:0 !important; }
        }
        @media (max-width: 640px) {
          .block-container { padding:2.8rem .85rem 2rem; }
          .av-page-description { font-size:.92rem; }
          div[data-testid="stMetric"] { padding:.7rem; }
          .av-card { padding:1rem; }
          div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] { flex:1 1 100% !important; min-width:100%; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, description: str, kicker: str = "AerialVision AI") -> None:
    st.markdown(
        f'<div class="av-page-kicker">{kicker}</div><div class="av-page-title">{title}</div><div class="av-page-description">{description}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def dataset_counts() -> dict:
    """Count current image and annotation files in the extracted project datasets."""
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    classification: dict[str, dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        classification[split] = {}
        for class_name in ("bird", "drone"):
            path = PROJECT_ROOT / "classification_dataset" / split / class_name
            classification[split][class_name] = sum(
                p.suffix.lower() in image_suffixes for p in path.iterdir()
            ) if path.is_dir() else 0
    detection = {}
    for split in ("train", "valid", "test"):
        image_dir = PROJECT_ROOT / "object_detection_Dataset" / split / "images"
        label_dir = PROJECT_ROOT / "object_detection_Dataset" / split / "labels"
        images = [p for p in image_dir.iterdir() if p.suffix.lower() in image_suffixes] if image_dir.is_dir() else []
        labels = list(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        detection[split] = {
            "images": len(images), "labels": len(labels),
            "empty_labels": sum(not p.read_text(encoding="utf-8").strip() for p in labels),
        }
    return {"classification": classification, "detection": detection}


def evaluation_json(relative_path: str) -> dict | None:
    path = PROJECT_ROOT / relative_path
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def local_card(title: str, value: str | int, caption: str = "") -> None:
    st.markdown(
        f'<div class="av-card"><div class="av-card-title">{title}</div><div class="av-card-value">{value}</div><div class="av-card-caption">{caption}</div></div>',
        unsafe_allow_html=True,
    )
