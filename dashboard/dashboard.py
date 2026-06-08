from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

projectRoot = Path(__file__).resolve().parent.parent
if str(projectRoot) not in sys.path:
    sys.path.append(str(projectRoot))

from app.utils import fetchArmStats, fetchEventTimeline, initDatabase


def renderSidebarControls() -> tuple[int, int, int]:
    with st.sidebar:
        st.header("Kontroller")
        st.caption("Veriyi yenilemek icin sayfayi tekrar calistirabilirsiniz.")
        if st.button("Yenile"):
            st.rerun()
        st.divider()
        st.caption(
            "Metrikler `arm_stats` ve `event_log` tablolarindan okunur. "
            "Ogrenme grafigi reward olaylarina gore hesaplanir."
        )
        eventLimitCount = int(
            st.number_input(
                "Grafik icin maksimum olay sayisi",
                min_value=1000,
                max_value=100000,
                value=10000,
                step=1000,
            )
        )
        recentWindowSize = int(
            st.number_input(
                "Son pencere olay sayisi",
                min_value=20,
                max_value=1000,
                value=100,
                step=20,
            )
        )
        rollingWindowSize = int(
            st.number_input(
                "Smoothing pencere boyutu",
                min_value=10,
                max_value=1000,
                value=50,
                step=10,
            )
        )
    return eventLimitCount, recentWindowSize, rollingWindowSize


def buildArmStatsFrame() -> pd.DataFrame:
    rows = fetchArmStats()
    if not rows:
        return pd.DataFrame(
            columns=["armId", "selectionCount", "rewardCount", "rewardRate"]
        )
    frame = pd.DataFrame(rows)
    frame["rewardRate"] = frame.apply(
        lambda row: (
            row["rewardCount"] / row["selectionCount"]
            if row["selectionCount"] > 0
            else 0.0
        ),
        axis=1,
    )
    return frame


def buildLearningFrame(limitCount: int = 10000) -> pd.DataFrame:
    events = fetchEventTimeline(limitCount=limitCount)
    if not events:
        return pd.DataFrame(columns=["eventId", "cumulativeReward", "reward"])
    rewardEvents = [event for event in events if event["eventType"] == "reward"]
    if not rewardEvents:
        return pd.DataFrame(columns=["eventId", "cumulativeReward", "reward"])
    frame = pd.DataFrame(rewardEvents)
    frame["reward"] = pd.to_numeric(frame["reward"], errors="coerce").fillna(0).astype(int)
    frame["cumulativeReward"] = frame["reward"].cumsum()
    frame["step"] = range(1, len(frame) + 1)
    return frame


def buildEventFrame(limitCount: int = 10000) -> pd.DataFrame:
    events = fetchEventTimeline(limitCount=limitCount)
    if not events:
        return pd.DataFrame()
    frame = pd.DataFrame(events)
    if "isExploration" not in frame.columns:
        frame["isExploration"] = 0
    if "decisionSource" not in frame.columns:
        frame["decisionSource"] = "unknown"
    if "epsilonUsed" not in frame.columns:
        frame["epsilonUsed"] = None
    frame["reward"] = pd.to_numeric(frame["reward"], errors="coerce").fillna(0).astype(int)
    frame["isExploration"] = (
        pd.to_numeric(frame["isExploration"], errors="coerce").fillna(0).astype(int)
    )
    return frame


def buildRecentWindowArmMetrics(eventFrame: pd.DataFrame, windowSize: int = 100) -> pd.DataFrame:
    if eventFrame.empty:
        return pd.DataFrame()
    rewardEvents = eventFrame[eventFrame["eventType"] == "reward"].tail(windowSize)
    if rewardEvents.empty:
        return pd.DataFrame()
    grouped = (
        rewardEvents.groupby("armId")
        .agg(recentSelections=("eventId", "count"), recentRewards=("reward", "sum"))
        .reset_index()
    )
    grouped["recentRewardRate"] = grouped.apply(
        lambda row: (
            row["recentRewards"] / row["recentSelections"]
            if row["recentSelections"] > 0
            else 0.0
        ),
        axis=1,
    )
    return grouped


def buildSelectionShareFrame(armFrame: pd.DataFrame) -> pd.DataFrame:
    if armFrame.empty:
        return pd.DataFrame()
    frame = armFrame.copy()
    totalSelections = frame["selectionCount"].sum()
    frame["selectionShare"] = (
        frame["selectionCount"] / totalSelections if totalSelections > 0 else 0.0
    )
    return frame[["armId", "selectionShare", "rewardRate"]]


def buildLearningByAlgorithmFrame(eventFrame: pd.DataFrame) -> pd.DataFrame:
    if eventFrame.empty:
        return pd.DataFrame()
    rewardEvents = eventFrame[eventFrame["eventType"] == "reward"].copy()
    if rewardEvents.empty:
        return pd.DataFrame()
    rewardEvents["algorithmType"] = rewardEvents["algorithmType"].fillna("unknown")
    rewardEvents["step"] = range(1, len(rewardEvents) + 1)
    rewardEvents["cumulativeReward"] = rewardEvents.groupby("algorithmType")[
        "reward"
    ].cumsum()
    return rewardEvents


def formatArmTable(armFrame: pd.DataFrame) -> pd.DataFrame:
    if armFrame.empty:
        return armFrame
    tableFrame = armFrame.copy()
    tableFrame["rewardRatePercent"] = (tableFrame["rewardRate"] * 100).round(2)
    tableFrame = tableFrame.rename(
        columns={
            "armId": "Arm",
            "selectionCount": "Secim Sayisi",
            "rewardCount": "Reward Sayisi",
            "rewardRatePercent": "Reward Orani (%)",
            "updatedAt": "Son Guncelleme",
        }
    )
    return tableFrame[
        ["Arm", "Secim Sayisi", "Reward Sayisi", "Reward Orani (%)", "Son Guncelleme"]
    ]


def renderSummaryCards(armFrame: pd.DataFrame) -> None:
    if armFrame.empty:
        st.info("Dashboard metriklerini gostermek icin henuz veri yok.")
        return

    totalSelections = int(armFrame["selectionCount"].sum())
    totalRewards = int(armFrame["rewardCount"].sum())
    averageRewardRate = (totalRewards / totalSelections) if totalSelections > 0 else 0.0
    bestArmRow = armFrame.sort_values(
        by=["rewardRate", "selectionCount"], ascending=[False, False]
    ).iloc[0]
    bestArmId = str(bestArmRow["armId"])
    bestArmRewardRate = float(bestArmRow["rewardRate"]) * 100

    cardOne, cardTwo, cardThree, cardFour = st.columns(4)
    cardOne.metric("Toplam Secim", totalSelections)
    cardTwo.metric("Toplam Reward", totalRewards)
    cardThree.metric("Genel Reward Orani", f"{averageRewardRate * 100:.2f}%")
    cardFour.metric("En Iyi Arm", f"{bestArmId} ({bestArmRewardRate:.2f}%)")


def renderCharts(
    armFrame: pd.DataFrame,
    learningFrame: pd.DataFrame,
    eventFrame: pd.DataFrame,
    recentWindowSize: int,
    rollingWindowSize: int,
) -> None:
    st.subheader("Temel Performans")
    chartLeft, chartRight = st.columns(2)
    with chartLeft:
        st.subheader("Arm Secim Dagilimi")
        st.caption("Hangi arm'in ne kadar secildigini gosterir.")
        if armFrame.empty:
            st.info("Henuz secim verisi yok.")
        else:
            selectionData = armFrame.set_index("armId")["selectionCount"]
            st.bar_chart(selectionData, height=320)

    with chartRight:
        st.subheader("Reward Oranlari")
        st.caption("Arm bazli basari oranlarini karsilastirir.")
        if armFrame.empty:
            st.info("Henuz reward verisi yok.")
        else:
            rewardRateData = armFrame.set_index("armId")["rewardRate"]
            st.bar_chart(rewardRateData, height=320)

    st.subheader("Zaman Icindeki Ogrenme")
    st.caption("Reward geri bildirimi geldikce kumeleatif kazanc nasil artiyor?")
    if learningFrame.empty:
        st.info("Ogrenme egrisini gostermek icin reward olayi bulunamadi.")
    else:
        learningData = learningFrame.set_index("step")["cumulativeReward"]
        st.line_chart(learningData, height=320)
        smoothedData = (
            learningFrame.set_index("step")["reward"]
            .rolling(window=rollingWindowSize, min_periods=1)
            .mean()
        )
        st.caption(f"Rolling reward ortalamasi (window={rollingWindowSize})")
        st.line_chart(smoothedData, height=220)

        recentLearningWindow = min(500, len(learningFrame))
        recentRewardRate = (
            learningFrame["reward"].tail(recentLearningWindow).mean()
            if recentLearningWindow > 0
            else 0.0
        )
        convergenceShareSeries = (
            eventFrame[eventFrame["eventType"] == "selection"]["armId"]
            .value_counts(normalize=True)
            .sort_values(ascending=False)
        )
        convergenceArmId = (
            str(convergenceShareSeries.index[0])
            if not convergenceShareSeries.empty
            else "-"
        )
        convergenceShare = (
            float(convergenceShareSeries.iloc[0])
            if not convergenceShareSeries.empty
            else 0.0
        )
        explorationRate = (
            float(eventFrame["isExploration"].mean())
            if not eventFrame.empty and "isExploration" in eventFrame
            else 0.0
        )
        metricOne, metricTwo, metricThree = st.columns(3)
        metricOne.metric("Son 500 Adim Reward Orani", f"{recentRewardRate * 100:.2f}%")
        metricTwo.metric("Yakinsama Armi", f"{convergenceArmId} ({convergenceShare * 100:.2f}%)")
        metricThree.metric("Kesif Orani", f"{explorationRate * 100:.2f}%")

    st.subheader("Son Pencere Performansi")
    st.caption(f"Son {recentWindowSize} reward olayina gore arm bazli performans.")
    recentWindowFrame = buildRecentWindowArmMetrics(
        eventFrame=eventFrame, windowSize=recentWindowSize
    )
    if recentWindowFrame.empty:
        st.info("Son pencere metrikleri icin yeterli reward verisi yok.")
    else:
        recentWindowFrame = recentWindowFrame.rename(
            columns={
                "armId": "Arm",
                "recentSelections": "Son Secim",
                "recentRewards": "Son Reward",
                "recentRewardRate": "Son Reward Orani",
            }
        )
        st.dataframe(recentWindowFrame, width="stretch")

    compareLeft, compareRight = st.columns(2)
    with compareLeft:
        st.subheader("Secim Payi Dagilimi")
        selectionShareFrame = buildSelectionShareFrame(armFrame=armFrame)
        if selectionShareFrame.empty:
            st.info("Secim payi hesaplamak icin veri yok.")
        else:
            shareSeries = selectionShareFrame.set_index("armId")["selectionShare"]
            st.bar_chart(shareSeries, height=280)

    with compareRight:
        st.subheader("Secim Payi vs Reward Orani")
        selectionShareFrame = buildSelectionShareFrame(armFrame=armFrame)
        if selectionShareFrame.empty:
            st.info("Karsilastirma icin veri yok.")
        else:
            compareFrame = selectionShareFrame.rename(
                columns={
                    "armId": "Arm",
                    "selectionShare": "SecimPayi",
                    "rewardRate": "RewardOrani",
                }
            ).set_index("Arm")
            st.dataframe(compareFrame, width="stretch")

    st.subheader("Algoritma Kiriliminda Ogrenme")
    algorithmLearningFrame = buildLearningByAlgorithmFrame(eventFrame=eventFrame)
    if algorithmLearningFrame.empty:
        st.info("Algoritma bazli ogrenme grafigi icin veri yok.")
    else:
        pivotFrame = algorithmLearningFrame.pivot_table(
            index="step",
            columns="algorithmType",
            values="cumulativeReward",
            aggfunc="last",
        ).ffill()
        st.line_chart(pivotFrame, height=320)


def main() -> None:
    initDatabase()
    st.set_page_config(page_title="MAB Dashboard", layout="wide")
    st.title("Multi-Armed Bandit Dashboard")
    st.markdown(
        "Bu panel, arm performansini canli takip etmek ve sistemin ogrenme davranisini "
        "tek ekranda yorumlamak icin hazirlandi."
    )

    eventLimitCount, recentWindowSize, rollingWindowSize = renderSidebarControls()
    armFrame = buildArmStatsFrame()
    learningFrame = buildLearningFrame(limitCount=eventLimitCount)
    eventFrame = buildEventFrame(limitCount=eventLimitCount)
    formattedArmTable = formatArmTable(armFrame)

    renderSummaryCards(armFrame)
    st.divider()
    renderCharts(armFrame, learningFrame, eventFrame, recentWindowSize, rollingWindowSize)

    with st.expander("Detayli Istatistik Tablosu"):
        if formattedArmTable.empty:
            st.info("Tabloyu gostermek icin veri bulunamadi.")
        else:
            st.dataframe(formattedArmTable, width="stretch")


if __name__ == "__main__":
    main()
