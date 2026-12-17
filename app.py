from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="车险赔付研究", layout="wide")


def read(name):
    return pd.read_csv(Path(__file__).parent / "reports" / f"{name}.csv")


a = read("audit").iloc[0]
st.title("法国车险 · 每年赔付多少？")
st.caption("freMTPL2 真实保单与赔款记录 ｜ 金额按承保年折算，限可匹配的赔款")
c1, c2, c3 = st.columns(3)
c1.metric("保单数", f"{a.policies:,.0f}")
c2.metric("承保年", f"{a.years:,.0f}")
c3.metric("年均赔付", f"€{a.raw:.2f}")
st.write(
    f"保单重抽样的 95% 区间为 €{a.lower:.2f} 至 €{a.upper:.2f}。有 {a.unmatched:,.0f} 笔赔款无法关联保单。"
)
t1, t2, t3 = st.tabs(["赔付结构", "模型校准", "大额赔款"])
with t1:
    profile = read("profile")
    opts = {
        "每承保年赔付（欧元）": "annual_cost",
        "每承保年赔款笔数": "frequency",
        "每笔平均赔款（欧元）": "severity",
    }
    label = st.radio("按驾驶员年龄查看", list(opts), horizontal=True)
    st.plotly_chart(
        px.bar(
            profile,
            x="age",
            y=opts[label],
            labels={"age": "驾驶员年龄", opts[label]: label},
            hover_data=["policies", "years"],
            color_discrete_sequence=["#13776e"],
        )
    )
    st.caption("年龄组差异未调整其他因素，仅描述本样本。")
with t2:
    models = read("models").sort_values("deviance")
    st.write(
        "三折样本外结果。偏差越低越好，Gini 越高说明排序越好，实际与预测的比值越接近 1 越好。"
    )
    st.dataframe(
        models.rename(
            columns={
                "model": "模型",
                "deviance": "Tweedie 偏差",
                "gini": "Gini",
                "predicted": "预测年赔付",
                "actual_expected": "实际 / 预测",
            }
        ),
        hide_index=True,
    )
    model = st.selectbox(
        "查看风险分组", models.loc[models.model != "Portfolio", "model"].tolist()
    )
    cal = read("calibration")
    cal = cal[cal.model == model].copy()
    cal["实际"] = cal.observed / cal.years
    cal["预测"] = cal.expected / cal.years
    cal["风险组"] = cal.band + 1
    st.plotly_chart(
        px.line(
            cal,
            x="风险组",
            y=["实际", "预测"],
            markers=True,
            labels={"value": "欧元 / 承保年", "variable": "金额"},
        )
    )
    st.caption("按预测年赔付由低到高分组。实际金额易受少数大额赔款影响。")
    with st.expander("CatBoost 频率模型的特征贡献"):
        st.dataframe(read("shap").head(10), hide_index=True)
        st.caption("每折抽取 2,000 张测试保单，计算对数频率尺度上的平均绝对 SHAP 值。")
with t3:
    st.write(
        f"以单笔赔款第 99 百分位 €{a.threshold:,.2f} 为阈值，共 {a.exceedances:.0f} 笔超出。"
    )
    st.bar_chart(
        pd.Series(
            {"原始": a.raw, "封顶": a.capped, "封顶加 GPD 尾部估计": a.gpd},
            name="欧元 / 承保年",
        )
    )
    st.write(
        "封顶会移除超额赔付。GPD 用广义帕累托分布估计超额部分的均值，属于全样本敏感性分析。"
    )
