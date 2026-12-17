"""Standalone interactive report, built only from the published tables."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

root = Path("reports")
models = pd.read_csv(root / "models.csv").sort_values("predicted")
audit = pd.read_csv(root / "audit.csv").iloc[0]
cal = pd.read_csv(root / "calibration.csv")
fig = make_subplots(
    rows=2,
    cols=2,
    vertical_spacing=0.24,
    horizontal_spacing=0.16,
    subplot_titles=[
        "组合年赔付预测 · 虚线为实际值",
        "单笔赔款处理对年成本的影响",
        "风险十分组校准 · 负二项 × Gamma",
        "偏差越低越好 · Gini 越高越好",
    ],
)
fig.add_trace(
    go.Bar(
        x=models.predicted,
        y=models.model,
        orientation="h",
        text=models.predicted.round(2),
        marker_color="#147d71",
    ),
    1,
    1,
)
fig.add_vline(x=audit.raw, line_dash="dot", line_color="#bb502f", row=1, col=1)
fig.add_trace(
    go.Bar(
        x=["原始", "99% 封顶", "GPD 补回尾部"],
        y=[audit.raw, audit.capped, audit.gpd],
        texttemplate="%{y:.2f}",
        marker_color=["#147d71", "#80b9b2", "#c0683d"],
    ),
    1,
    2,
)
sub = cal[cal.model == "NB-Gamma"]
for name, amount, color in [
    ("实际", sub.observed, "#c0683d"),
    ("预测", sub.expected, "#147d71"),
]:
    fig.add_trace(
        go.Scatter(
            x=sub.band + 1,
            y=amount / sub.years,
            mode="lines+markers",
            name=name,
            line_color=color,
            showlegend=True,
        ),
        2,
        1,
    )
fig.add_trace(
    go.Scatter(
        x=models.deviance,
        y=models.gini,
        mode="markers",
        text=models.model,
        marker={"size": 13, "color": "#147d71"},
        hovertemplate="%{text}<br>偏差 %{x:.3f}<br>Gini %{y:.4f}<extra></extra>",
    ),
    2,
    2,
)
for i in [0, 1, 4]:
    fig.data[i].showlegend = False
fig.update_xaxes(title_text="欧元 / 承保年", row=1, col=1)
fig.update_xaxes(title_text="预测风险组（低 → 高）", row=2, col=1, dtick=1)
fig.update_xaxes(title_text="Tweedie 偏差", row=2, col=2)
fig.update_yaxes(title_text="欧元 / 承保年", row=2, col=1)
fig.update_yaxes(title_text="折均 Gini", row=2, col=2)
fig.update_layout(
    template="plotly_white",
    height=810,
    margin={"t": 135, "b": 90, "l": 160, "r": 65},
    font={"size": 13, "color": "#153648"},
    legend={"orientation": "h", "x": 0, "y": -0.16},
    title={
        "text": f"法国车险赔付研究　｜　每承保年 €{audit.raw:.2f}<br><sup>OpenML 41214 / 41215　·　{audit.policies:,.0f} 张保单　·　仅计匹配赔款　·　三折样本外评估　·　尾部分析使用全样本</sup>",
        "x": 0.04,
        "y": 0.97,
    },
)
fig.write_html(
    root / "dashboard.html",
    include_plotlyjs=True,
    div_id="motor",
    config={"displaylogo": False},
)
