from __future__ import annotations

from statistics import mean, pstdev
from typing import Dict, Literal

import numpy as np

from app.bandit import EpsilonGreedyBandit, ThompsonSamplingBandit

AlgorithmType = Literal["epsilon_greedy", "thompson_sampling"]
RewardMode = Literal["binary", "composite"]
recommendedMinIterations = 500


def createBandit(
    algorithmType: AlgorithmType,
    armIds: list[str],
    epsilon: float = 0.12,
    minEpsilon: float = 0.02,
    epsilonDecay: float = 0.0001,
    seed: int | None = None,
):
    if algorithmType == "epsilon_greedy":
        return EpsilonGreedyBandit(
            armIds=armIds,
            epsilon=epsilon,
            minEpsilon=minEpsilon,
            epsilonDecay=epsilonDecay,
            seed=seed,
        )
    if algorithmType == "thompson_sampling":
        return ThompsonSamplingBandit(
            armIds=armIds,
            explorationRate=0.01,
            explorationInterval=100,
            seed=seed,
        )
    raise ValueError(f"Desteklenmeyen algorithmType: {algorithmType}")


def generateReward(
    selectedArm: str,
    randomGenerator: np.random.Generator,
    armProbabilities: Dict[str, float],
    rewardMode: RewardMode,
    conversionProbabilities: Dict[str, float] | None,
    conversionRewardMultiplier: float,
) -> tuple[int, float]:
    clickProbability = armProbabilities[selectedArm]
    clickReward = int(randomGenerator.random() < clickProbability)
    if rewardMode == "binary":
        return clickReward, float(clickReward)

    conversionProbability = 0.0
    if conversionProbabilities and selectedArm in conversionProbabilities:
        conversionProbability = conversionProbabilities[selectedArm]
    conversionReward = 0.0
    if clickReward == 1 and randomGenerator.random() < conversionProbability:
        conversionReward = conversionRewardMultiplier
    businessReward = float(clickReward + conversionReward)
    return clickReward, businessReward


def simulateBandit(
    armProbabilities: Dict[str, float],
    iterations: int = 1000,
    algorithmType: AlgorithmType = "epsilon_greedy",
    epsilon: float = 0.12,
    minEpsilon: float = 0.02,
    epsilonDecay: float = 0.0001,
    rewardMode: RewardMode = "binary",
    conversionProbabilities: Dict[str, float] | None = None,
    conversionRewardMultiplier: float = 4.0,
    seed: int | None = None,
) -> Dict[str, object]:
    if iterations <= 0:
        raise ValueError("iterations 0'dan buyuk olmalidir.")
    if not armProbabilities:
        raise ValueError("armProbabilities bos olamaz.")

    armIds = list(armProbabilities.keys())
    randomGenerator = np.random.default_rng(seed)
    banditModel = createBandit(
        algorithmType=algorithmType,
        armIds=armIds,
        epsilon=epsilon,
        minEpsilon=minEpsilon,
        epsilonDecay=epsilonDecay,
        seed=seed,
    )

    totalReward = 0
    totalBusinessReward = 0.0
    historyRows: list[dict[str, int | str]] = []

    for stepIndex in range(1, iterations + 1):
        selectedArm, decisionMeta = banditModel.selectArmWithMeta()
        rewardValue, businessReward = generateReward(
            selectedArm=selectedArm,
            randomGenerator=randomGenerator,
            armProbabilities=armProbabilities,
            rewardMode=rewardMode,
            conversionProbabilities=conversionProbabilities,
            conversionRewardMultiplier=conversionRewardMultiplier,
        )
        banditModel.update(selectedArm, rewardValue)

        totalReward += rewardValue
        totalBusinessReward += businessReward
        historyRows.append(
            {
                "step": stepIndex,
                "armId": selectedArm,
                "reward": rewardValue,
                "businessReward": round(businessReward, 4),
                "cumulativeReward": totalReward,
                "cumulativeBusinessReward": round(totalBusinessReward, 4),
                "decisionSource": decisionMeta.decisionSource,
                "epsilonUsed": decisionMeta.epsilonUsed,
            }
        )

    selectionCountsByArm = {
        armId: int(armData["selectionCount"])
        for armId, armData in banditModel.getStats().items()
    }
    bestArmBySelections = max(selectionCountsByArm, key=selectionCountsByArm.get)
    convergenceShare = selectionCountsByArm[bestArmBySelections] / iterations
    lastWindowSize = min(100, len(historyRows))
    lastWindowRows = historyRows[-lastWindowSize:]
    lastWindowRewardRate = (
        sum(int(row["reward"]) for row in lastWindowRows) / lastWindowSize
        if lastWindowSize > 0
        else 0.0
    )
    lastWindowBusinessRewardRate = (
        sum(float(row["businessReward"]) for row in lastWindowRows) / lastWindowSize
        if lastWindowSize > 0
        else 0.0
    )
    runWarnings: list[str] = []
    if iterations < recommendedMinIterations:
        runWarnings.append(
            f"iterations degeri dusuk ({iterations}). Daha guvenilir analiz icin en az {recommendedMinIterations} onerilir."
        )

    return {
        "algorithmType": algorithmType,
        "iterations": iterations,
        "totalReward": totalReward,
        "averageReward": totalReward / iterations,
        "totalBusinessReward": totalBusinessReward,
        "averageBusinessReward": totalBusinessReward / iterations,
        "lastWindowSize": lastWindowSize,
        "lastWindowRewardRate": lastWindowRewardRate,
        "lastWindowBusinessRewardRate": lastWindowBusinessRewardRate,
        "bestArmBySelections": bestArmBySelections,
        "convergenceShare": convergenceShare,
        "warnings": runWarnings,
        "armStats": banditModel.getStats(),
        "history": historyRows,
    }


def runSimulationVariations(
    iterations: int = 1000,
    seedValues: list[int] | None = None,
) -> Dict[str, object]:
    if seedValues is None:
        seedValues = [7, 21, 42, 84, 126]

    scenarios = {
        "easy_gap": {
            "clickProbabilities": {"A": 0.10, "B": 0.20, "C": 0.35},
            "conversionProbabilities": {"A": 0.04, "B": 0.06, "C": 0.10},
        },
        "medium_gap": {
            "clickProbabilities": {"A": 0.18, "B": 0.22, "C": 0.27},
            "conversionProbabilities": {"A": 0.05, "B": 0.06, "C": 0.08},
        },
        "hard_gap": {
            "clickProbabilities": {"A": 0.22, "B": 0.24, "C": 0.26},
            "conversionProbabilities": {"A": 0.07, "B": 0.07, "C": 0.08},
        },
    }
    algorithmTypes: list[AlgorithmType] = ["epsilon_greedy", "thompson_sampling"]
    scenarioResults: dict[str, dict[str, object]] = {}

    for scenarioName, scenarioValues in scenarios.items():
        armProbabilities = scenarioValues["clickProbabilities"]
        conversionProbabilities = scenarioValues["conversionProbabilities"]
        algorithmResults: dict[str, object] = {}
        trueBestArmId = max(armProbabilities, key=armProbabilities.get)

        for algorithmType in algorithmTypes:
            runResults = [
                simulateBandit(
                    armProbabilities=armProbabilities,
                    iterations=iterations,
                    algorithmType=algorithmType,
                    rewardMode="composite",
                    conversionProbabilities=conversionProbabilities,
                    seed=seedValue,
                )
                for seedValue in seedValues
            ]

            averageRewards = [float(runResult["averageReward"]) for runResult in runResults]
            averageBusinessRewards = [
                float(runResult["averageBusinessReward"]) for runResult in runResults
            ]
            bestArmHitRate = mean(
                [
                    1.0 if runResult["bestArmBySelections"] == trueBestArmId else 0.0
                    for runResult in runResults
                ]
            )
            convergenceShares = [float(runResult["convergenceShare"]) for runResult in runResults]

            algorithmResults[algorithmType] = {
                "runs": len(runResults),
                "averageRewardMean": mean(averageRewards),
                "averageRewardStd": pstdev(averageRewards) if len(averageRewards) > 1 else 0.0,
                "averageBusinessRewardMean": mean(averageBusinessRewards),
                "averageBusinessRewardStd": (
                    pstdev(averageBusinessRewards) if len(averageBusinessRewards) > 1 else 0.0
                ),
                "bestArmHitRate": bestArmHitRate,
                "convergenceShareMean": mean(convergenceShares),
            }

        scenarioResults[scenarioName] = {
            "armProbabilities": armProbabilities,
            "conversionProbabilities": conversionProbabilities,
            "trueBestArm": trueBestArmId,
            "algorithms": algorithmResults,
        }

    return {
        "iterations": iterations,
        "seedValues": seedValues,
        "scenarios": scenarioResults,
    }
