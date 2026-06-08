from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ArmStats:
    selectionCount: int = 0
    successCount: int = 0

    def successRate(self) -> float:
        if self.selectionCount == 0:
            return 0.0
        return self.successCount / self.selectionCount


@dataclass
class DecisionMeta:
    decisionSource: str
    isExploration: Optional[bool] = None
    epsilonUsed: Optional[float] = None


class BaseBandit:
    def __init__(self, armIds: List[str], seed: int | None = None) -> None:
        if not armIds:
            raise ValueError("armIds listesi bos olamaz.")
        self.armIds = armIds
        self.randomGenerator = np.random.default_rng(seed)
        self.armStats: Dict[str, ArmStats] = {armId: ArmStats() for armId in armIds}

    def validateArm(self, armId: str) -> None:
        if armId not in self.armStats:
            raise ValueError(f"Gecersiz armId: {armId}")

    def selectArm(self) -> str:
        raise NotImplementedError

    def selectArmWithMeta(self) -> tuple[str, DecisionMeta]:
        selectedArmId = self.selectArm()
        return selectedArmId, DecisionMeta(decisionSource="default")

    def validateReward(self, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError("reward yalnizca 0 veya 1 olabilir.")

    def recordSelection(self, armId: str) -> None:
        self.validateArm(armId)
        armStat = self.armStats[armId]
        armStat.selectionCount += 1

    def recordReward(self, armId: str, reward: int) -> None:
        self.validateArm(armId)
        self.validateReward(reward)
        armStat = self.armStats[armId]
        if armStat.selectionCount == 0:
            raise ValueError("Reward guncellemesi icin once arm secimi yapilmalidir.")
        if reward == 1:
            armStat.successCount += 1

    def update(self, armId: str, reward: int) -> None:
        self.recordSelection(armId)
        self.recordReward(armId, reward)

    def getStats(self) -> Dict[str, Dict[str, float]]:
        return {
            armId: {
                "selectionCount": stat.selectionCount,
                "successCount": stat.successCount,
                "successRate": stat.successRate(),
            }
            for armId, stat in self.armStats.items()
        }

    def setStats(self, statsByArm: Dict[str, Dict[str, int]]) -> None:
        for armId, values in statsByArm.items():
            self.validateArm(armId)
            selectionCount = int(values.get("selectionCount", 0))
            successCount = int(values.get("successCount", 0))
            if selectionCount < 0 or successCount < 0 or successCount > selectionCount:
                raise ValueError(f"Gecersiz istatistik degeri: {armId}")
            self.armStats[armId] = ArmStats(
                selectionCount=selectionCount, successCount=successCount
            )


class EpsilonGreedyBandit(BaseBandit):
    def __init__(
        self,
        armIds: List[str],
        epsilon: float = 0.12,
        minEpsilon: float = 0.02,
        epsilonDecay: float = 0.0001,
        seed: int | None = None,
    ) -> None:
        super().__init__(armIds=armIds, seed=seed)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon 0 ile 1 arasinda olmalidir.")
        if not 0.0 <= minEpsilon <= 1.0:
            raise ValueError("minEpsilon 0 ile 1 arasinda olmalidir.")
        if minEpsilon > epsilon:
            raise ValueError("minEpsilon epsilon degerinden buyuk olamaz.")
        if epsilonDecay < 0:
            raise ValueError("epsilonDecay negatif olamaz.")
        self.initialEpsilon = epsilon
        self.currentEpsilon = epsilon
        self.minEpsilon = minEpsilon
        self.epsilonDecay = epsilonDecay

    def getCurrentEpsilon(self) -> float:
        return self.currentEpsilon

    def decayEpsilon(self) -> None:
        nextEpsilon = self.currentEpsilon - self.epsilonDecay
        self.currentEpsilon = max(self.minEpsilon, nextEpsilon)

    def selectArmWithMeta(self) -> tuple[str, DecisionMeta]:
        currentEpsilon = self.currentEpsilon
        if self.randomGenerator.random() < currentEpsilon:
            selectedArmId = str(self.randomGenerator.choice(self.armIds))
            return selectedArmId, DecisionMeta(
                decisionSource="epsilon_greedy_explore",
                isExploration=True,
                epsilonUsed=currentEpsilon,
            )

        unexploredArms = [
            armId
            for armId, stat in self.armStats.items()
            if stat.selectionCount == 0
        ]
        if unexploredArms:
            selectedArmId = str(self.randomGenerator.choice(unexploredArms))
            return selectedArmId, DecisionMeta(
                decisionSource="epsilon_greedy_unexplored",
                isExploration=True,
                epsilonUsed=currentEpsilon,
            )

        selectedArmId = max(
            self.armIds,
            key=lambda armId: self.armStats[armId].successCount
            / self.armStats[armId].selectionCount,
        )
        return selectedArmId, DecisionMeta(
            decisionSource="epsilon_greedy_exploit",
            isExploration=False,
            epsilonUsed=currentEpsilon,
        )

    def recordSelection(self, armId: str) -> None:
        super().recordSelection(armId)
        self.decayEpsilon()


class ThompsonSamplingBandit(BaseBandit):
    def __init__(
        self,
        armIds: List[str],
        explorationRate: float = 0.01,
        explorationInterval: int = 100,
        seed: int | None = None,
    ) -> None:
        super().__init__(armIds=armIds, seed=seed)
        if not 0.0 <= explorationRate <= 1.0:
            raise ValueError("explorationRate 0 ile 1 arasinda olmalidir.")
        if explorationInterval <= 0:
            raise ValueError("explorationInterval pozitif olmalidir.")
        self.explorationRate = explorationRate
        self.explorationInterval = explorationInterval

    def totalSelections(self) -> int:
        return sum(stat.selectionCount for stat in self.armStats.values())

    def selectArmWithMeta(self) -> tuple[str, DecisionMeta]:
        totalSelections = self.totalSelections()
        if totalSelections > 0 and totalSelections % self.explorationInterval == 0:
            if self.randomGenerator.random() < self.explorationRate:
                selectedArmId = str(self.randomGenerator.choice(self.armIds))
                return selectedArmId, DecisionMeta(
                    decisionSource="thompson_sampling_explore",
                    isExploration=True,
                    epsilonUsed=self.explorationRate,
                )
        selectedArmId = self.selectArm()
        return selectedArmId, DecisionMeta(
            decisionSource="thompson_sampling",
            isExploration=False,
            epsilonUsed=self.explorationRate,
        )

    def selectArm(self) -> str:
        bestArmId = self.armIds[0]
        bestSample = -1.0
        for armId in self.armIds:
            armStat = self.armStats[armId]
            alphaValue = armStat.successCount + 1
            betaValue = (armStat.selectionCount - armStat.successCount) + 1
            sampledScore = float(self.randomGenerator.beta(alphaValue, betaValue))
            if sampledScore > bestSample:
                bestSample = sampledScore
                bestArmId = armId
        return bestArmId
