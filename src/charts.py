"""Plotly visualizations for crop severity assessment."""

from __future__ import annotations

import plotly.graph_objects as go


def create_severity_gauge(infected_pct: float, severity_level: str) -> go.Figure:
    """Create a clean severity gauge chart aligned with agricultural thresholds."""
    color_map = {
        "Healthy": "#2E7D32",
        "Mild": "#D9A404",
        "Moderate": "#E65100",
        "Severe": "#C62828",
    }
    bar_color = color_map.get(severity_level, "#2E6F40")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=infected_pct,
            number={"suffix": "%", "font": {"size": 34, "color": "#1C2B1E"}},
            title={
                "text": f"<b>Infected Leaf Area</b><br><span style='font-size:0.85em;color:{bar_color}'>Status: {severity_level}</span>",
                "font": {"size": 16, "color": "#1C2B1E"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#4A5D4E"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#D4DFD0",
                "steps": [
                    {"range": [0, 5], "color": "#DDF2E0"},
                    {"range": [5, 20], "color": "#FFF3CD"},
                    {"range": [20, 50], "color": "#FFE0B2"},
                    {"range": [50, 100], "color": "#FFCDD2"},
                ],
                "threshold": {
                    "line": {"color": "#1C2B1E", "width": 3},
                    "thickness": 0.8,
                    "value": infected_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(l=24, r=24, t=58, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif", "color": "#1C2B1E"},
    )
    return fig


def create_tissue_breakdown_chart(healthy_pct: float, infected_pct: float) -> go.Figure:
    """Create a horizontal stacked bar chart showing healthy vs. infected leaf pixels."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["Leaf Tissue"],
            x=[healthy_pct],
            name=f"Healthy ({healthy_pct:.1f}%)",
            orientation="h",
            marker_color="#2E7D32",
            text=f"{healthy_pct:.1f}% Healthy",
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="Healthy Tissue: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Leaf Tissue"],
            x=[infected_pct],
            name=f"Infected ({infected_pct:.1f}%)",
            orientation="h",
            marker_color="#D84315",
            text=f"{infected_pct:.1f}% Infected" if infected_pct >= 8 else "",
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="Infected / Discolored Tissue: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="stack",
        height=135,
        margin=dict(l=16, r=16, t=34, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 100], showgrid=False, zeroline=False, ticksuffix="%"),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
        font={"family": "sans-serif", "color": "#1C2B1E"},
    )
    return fig
