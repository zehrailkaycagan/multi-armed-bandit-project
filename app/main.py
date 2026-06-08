from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.bandit import DecisionMeta, EpsilonGreedyBandit, ThompsonSamplingBandit
from app.simulation import AlgorithmType
from app.utils import (
    initDatabase,
    loadStatsAsBanditInput,
    saveRewardAndStats,
    saveSelectionAndStats,
)

defaultArmIds = ["A", "B", "C"]
maxPendingDecisionCount = 5000


class SelectArmRequest(BaseModel):
    algorithmType: AlgorithmType = "epsilon_greedy"
    epsilon: float | None = Field(default=None, ge=0.0, le=1.0)
    minEpsilon: float | None = Field(default=None, ge=0.0, le=1.0)
    epsilonDecay: float | None = Field(default=None, ge=0.0)


class SelectArmResponse(BaseModel):
    decisionId: str
    armId: str
    algorithmType: AlgorithmType
    decisionSource: str
    isExploration: bool | None = None
    epsilonUsed: float | None = None
    armStats: Dict[str, Dict[str, float]]


class RewardRequest(BaseModel):
    decisionId: str | None = Field(default=None, min_length=1)
    armId: str = Field(..., min_length=1)
    reward: int = Field(..., ge=0, le=1)
    algorithmType: AlgorithmType = "epsilon_greedy"


class RewardResponse(BaseModel):
    decisionId: str | None = None
    armId: str
    reward: int
    algorithmType: AlgorithmType
    decisionSource: str | None = None
    isExploration: bool | None = None
    epsilonUsed: float | None = None
    armStats: Dict[str, Dict[str, float]]


@dataclass
class DecisionContext:
    decisionId: str
    armId: str
    algorithmType: AlgorithmType
    decisionMeta: DecisionMeta


class BanditService:
    def __init__(self, armIds: list[str], epsilon: float = 0.12) -> None:
        self.armIds = armIds
        self.epsilon = epsilon
        self.defaultMinEpsilon = 0.02
        self.defaultEpsilonDecay = 0.0001
        self.pendingDecisions: dict[str, DecisionContext] = {}
        self.lastDecisionIdByAlgorithm: dict[AlgorithmType, str] = {}
        self.banditsByType = {
            "epsilon_greedy": EpsilonGreedyBandit(
                armIds=armIds,
                epsilon=epsilon,
                minEpsilon=self.defaultMinEpsilon,
                epsilonDecay=self.defaultEpsilonDecay,
                seed=42,
            ),
            "thompson_sampling": ThompsonSamplingBandit(
                armIds=armIds,
                explorationRate=0.01,
                explorationInterval=100,
                seed=42,
            ),
        }
        self.hydrateFromDatabase()

    def getBanditModel(self, algorithmType: AlgorithmType):
        return self.banditsByType[algorithmType]

    def validateAlgorithmArm(self, armId: str) -> None:
        if armId not in self.armIds:
            raise ValueError(f"Gecersiz armId: {armId}")

    def hydrateFromDatabase(self) -> None:
        statsByArm = loadStatsAsBanditInput()
        if not statsByArm:
            return
        for banditModel in self.banditsByType.values():
            compatibleStats = {
                armId: statsByArm[armId]
                for armId in self.armIds
                if armId in statsByArm
            }
            if compatibleStats:
                banditModel.setStats(compatibleStats)

    def applyEpsilonStrategy(
        self,
        epsilonGreedyBandit: EpsilonGreedyBandit,
        epsilon: float | None,
        minEpsilon: float | None,
        epsilonDecay: float | None,
    ) -> None:
        if epsilon is not None:
            epsilonGreedyBandit.currentEpsilon = epsilon
        if minEpsilon is not None:
            epsilonGreedyBandit.minEpsilon = minEpsilon
        if epsilonDecay is not None:
            epsilonGreedyBandit.epsilonDecay = epsilonDecay
        if epsilonGreedyBandit.minEpsilon > epsilonGreedyBandit.currentEpsilon:
            raise ValueError("minEpsilon, epsilon degerinden buyuk olamaz.")

    def selectArm(
        self,
        algorithmType: AlgorithmType,
        epsilon: float | None = None,
        minEpsilon: float | None = None,
        epsilonDecay: float | None = None,
    ) -> tuple[DecisionContext, Dict[str, Dict[str, float]]]:
        banditModel = self.getBanditModel(algorithmType)
        if algorithmType == "epsilon_greedy":
            self.applyEpsilonStrategy(
                epsilonGreedyBandit=banditModel,
                epsilon=epsilon,
                minEpsilon=minEpsilon,
                epsilonDecay=epsilonDecay,
            )

        armId, decisionMeta = banditModel.selectArmWithMeta()
        banditModel.recordSelection(armId)
        decisionId = str(uuid4())
        decisionContext = DecisionContext(
            decisionId=decisionId,
            armId=armId,
            algorithmType=algorithmType,
            decisionMeta=decisionMeta,
        )
        self.pendingDecisions[decisionId] = decisionContext
        self.lastDecisionIdByAlgorithm[algorithmType] = decisionId
        self.trimPendingDecisions()
        armStats = banditModel.getStats()
        selectedArmStats = armStats[armId]
        saveSelectionAndStats(
            armId=armId,
            selectionCount=int(selectedArmStats["selectionCount"]),
            rewardCount=int(selectedArmStats["successCount"]),
            algorithmType=algorithmType,
            decisionId=decisionId,
            decisionSource=decisionMeta.decisionSource,
            isExploration=decisionMeta.isExploration,
            epsilonUsed=decisionMeta.epsilonUsed,
        )
        return decisionContext, armStats

    def trimPendingDecisions(self) -> None:
        if len(self.pendingDecisions) <= maxPendingDecisionCount:
            return
        oldestDecisionId = next(iter(self.pendingDecisions))
        del self.pendingDecisions[oldestDecisionId]

    def reward(
        self, decisionId: str, armId: str, reward: int, algorithmType: AlgorithmType
    ) -> tuple[Dict[str, Dict[str, float]], DecisionMeta]:
        self.validateAlgorithmArm(armId=armId)
        if decisionId not in self.pendingDecisions:
            raise ValueError("Gecersiz veya suresi dolmus decisionId.")

        decisionContext = self.pendingDecisions[decisionId]
        if decisionContext.armId != armId:
            raise ValueError("decisionId ile armId eslesmiyor.")
        if decisionContext.algorithmType != algorithmType:
            raise ValueError("decisionId ile algorithmType eslesmiyor.")

        banditModel = self.getBanditModel(algorithmType)
        banditModel.recordReward(armId=armId, reward=reward)
        armStats = banditModel.getStats()
        selectedArmStats = armStats[armId]
        saveRewardAndStats(
            armId=armId,
            selectionCount=int(selectedArmStats["selectionCount"]),
            rewardCount=int(selectedArmStats["successCount"]),
            reward=reward,
            algorithmType=algorithmType,
            decisionId=decisionId,
            decisionSource=decisionContext.decisionMeta.decisionSource,
            isExploration=decisionContext.decisionMeta.isExploration,
            epsilonUsed=decisionContext.decisionMeta.epsilonUsed,
        )
        del self.pendingDecisions[decisionId]
        return armStats, decisionContext.decisionMeta

    def resolveDecisionId(
        self, decisionId: str | None, algorithmType: AlgorithmType
    ) -> str:
        if decisionId is not None:
            return decisionId
        fallbackDecisionId = self.lastDecisionIdByAlgorithm.get(algorithmType)
        if fallbackDecisionId is None:
            raise ValueError(
                "decisionId gereklidir. Once /select_arm cagrisi yapilmali veya decisionId gonderilmelidir."
            )
        return fallbackDecisionId


app = FastAPI(title="Multi-Armed Bandit API", version="1.0.0")
banditService: BanditService | None = None


@app.on_event("startup")
def startupEvent() -> None:
    global banditService
    initDatabase()
    banditService = BanditService(armIds=defaultArmIds, epsilon=0.12)


@app.post("/select_arm", response_model=SelectArmResponse)
def selectArm(request: SelectArmRequest) -> SelectArmResponse:
    if banditService is None:
        raise HTTPException(status_code=500, detail="Bandit servisi hazir degil.")
    try:
        decisionContext, armStats = banditService.selectArm(
            algorithmType=request.algorithmType,
            epsilon=request.epsilon,
            minEpsilon=request.minEpsilon,
            epsilonDecay=request.epsilonDecay,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return SelectArmResponse(
        decisionId=decisionContext.decisionId,
        armId=decisionContext.armId,
        algorithmType=request.algorithmType,
        decisionSource=decisionContext.decisionMeta.decisionSource,
        isExploration=decisionContext.decisionMeta.isExploration,
        epsilonUsed=decisionContext.decisionMeta.epsilonUsed,
        armStats=armStats,
    )


@app.post("/reward", response_model=RewardResponse)
def reward(request: RewardRequest) -> RewardResponse:
    if banditService is None:
        raise HTTPException(status_code=500, detail="Bandit servisi hazir degil.")
    try:
        resolvedDecisionId = banditService.resolveDecisionId(
            decisionId=request.decisionId, algorithmType=request.algorithmType
        )
        rewardResult = banditService.reward(
            decisionId=resolvedDecisionId,
            armId=request.armId,
            reward=request.reward,
            algorithmType=request.algorithmType,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    updatedArmStats, decisionMeta = rewardResult
    return RewardResponse(
        decisionId=resolvedDecisionId,
        armId=request.armId,
        reward=request.reward,
        algorithmType=request.algorithmType,
        decisionSource=decisionMeta.decisionSource,
        isExploration=decisionMeta.isExploration,
        epsilonUsed=decisionMeta.epsilonUsed,
        armStats=updatedArmStats,
    )
