"""Custom CSS styling for the Market Research AI Streamlit dashboard."""

import streamlit as st


def inject_custom_css() -> None:
    """Inject production dashboard CSS styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 58, 138, 0.88) 100%);
            border: 1px solid rgba(96, 165, 250, 0.25);
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.25rem;
            color: #f8fafc;
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.96rem;
        }
        .kpi-card {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.75;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            opacity: 0.72;
            margin-top: 0.25rem;
        }
        .swot-card {
            border-radius: 12px;
            padding: 1rem 1.15rem;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(148, 163, 184, 0.06);
            margin-bottom: 0.85rem;
        }
        .swot-s { border-top: 4px solid #10b981; }
        .swot-w { border-top: 4px solid #f59e0b; }
        .swot-o { border-top: 4px solid #3b82f6; }
        .swot-t { border-top: 4px solid #ef4444; }
        .badge-live {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .badge-ai {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: rgba(245, 158, 11, 0.16);
            color: #f59e0b;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .trend-card {
            border-radius: 10px;
            padding: 0.85rem 1rem;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(148, 163, 184, 0.05);
            margin-bottom: 0.7rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

