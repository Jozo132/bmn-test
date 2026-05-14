#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr int kRankCount = 5;
constexpr int kBitsPerCard = 3;
constexpr int kCardsPerLane = 21;
constexpr int kMaxPackedCards = kCardsPerLane * 2;
constexpr int kMaxModuleCards = 16;
constexpr int kMaxScanHistory = 128;
constexpr int kStoredTraceLimit = 64;
constexpr int kPrintedCycleTraceLimit = 32;
constexpr unsigned long long kEmptyKey = 0xffffffffffffffffULL;

enum Rank : std::uint8_t {
    kSpot = 0,
    kJack = 1,
    kQueen = 2,
    kKing = 3,
    kAce = 4,
};

struct Hash128 {
    unsigned long long lo = 0;
    unsigned long long hi = 0;
};

struct PackedDeck {
    unsigned long long lanes[2] = {0, 0};
    std::uint8_t length = 0;
};

struct SearchState {
    PackedDeck decks[2];
    std::uint8_t totalCards[2] = {0, 0};
    std::uint8_t knownCounts[kRankCount] = {0, 0, 0, 0, 0};
    std::uint8_t nextLeader = 0;
    std::uint8_t depth = 0;
    std::int16_t score = 0;
};

struct RelativeModule {
    std::uint8_t length = 0;
    std::uint8_t owners[kMaxModuleCards] = {0};
    std::uint8_t ranks[kMaxModuleCards] = {0};
    std::uint8_t winnerRelative = 0;
    std::uint8_t playedCounts[2] = {0, 0};
    std::uint8_t rankCounts[kRankCount] = {0, 0, 0, 0, 0};
    Hash128 hash{};
};

struct KernelResult {
    SearchState state{};
    Hash128 hash{};
    std::uint8_t valid = 0;
    std::uint8_t loopHit = 0;
};

struct TempPlay {
    std::uint8_t owner = 0;
    std::uint8_t rank = 0;
};

enum PickupOrder : std::uint8_t {
    kPickupPlayOrder = 0,
    kPickupReverseOrder = 1,
};

struct Options {
    int maxExpansions = 256;
    int maxModuleDepth = 3;
    int maxModuleCards = 12;
    int childLimit = 10;
    int hashSlots = 1 << 15;
    int eigenIterations = 12;
    int cycleSearchDepth = 0;
    int cycleBeamWidth = 256;
    int cycleBranchFactor = 16;
    int cycleTopK = 10;
    int cycleSwingLimit = 26;
    int exactTopK = 10;
    int exactTargetPieceCards = 0;
    int exactMaxPieceCards = 8;
    int scanBatchSize = 1 << 16;
    int scanTopK = 50;
    int scanTrajectoryCap = 64;
    int scanModuleRetries = 8;
    unsigned long long combinationScanCount = 0;
    unsigned long long combinationSeed = 0x9e3779b97f4a7c15ULL;
    unsigned long long exactStateCap = 1000000ULL;
    PickupOrder pickupOrder = kPickupPlayOrder;
    bool exactTargetFullBalancedDeck = false;
    bool runPickupRegressionDemo = false;
    bool printModules = false;
    bool runEigenDemo = true;
};

enum StopReason : std::uint8_t {
    kDeadEnd = 0,
    kLoop = 1,
    kCap = 2,
};

struct CombinationResult {
    unsigned long long combinationId = 0;
    unsigned long long combinationSeed = 0;
    std::uint32_t steps = 0;
    std::uint16_t tricks = 0;
    std::uint16_t storedTraceLength = 0;
    std::uint8_t traceTruncated = 0;
    std::uint8_t stopReason = kDeadEnd;
    std::uint32_t moduleTrace[kStoredTraceLimit] = {0};
    SearchState finalState{};
};

enum BuildFailureReason : std::uint8_t {
    kBuildOk = 0,
    kBuildInvalidTotals = 1,
    kBuildInventoryExceeded = 2,
    kBuildFrontOverflow = 3,
    kBuildDeckTotalMismatch = 4,
    kBuildReplayMismatch = 5,
    kBuildFailureCount = 6,
};

struct FrontierAnalysis {
    unsigned long long validModules = 0;
    unsigned long long failureCounts[kBuildFailureCount] = {0, 0, 0, 0, 0, 0};
    int remainingSpots = 0;
    int remainingFaces = 0;
    int maxAdditionalTricksByFaces = 0;
    int frontHeadroom[2] = {0, 0};
};

struct GpuCapacity {
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    std::size_t batchBytes = 0;
    std::size_t maxResultSlots = 0;
    double freePercent = 0.0;
    double batchMultiplier = 0.0;
};

struct ScanSummary {
    unsigned long long tested = 0;
    unsigned long long infinite = 0;
    unsigned long long totalSteps = 0;
    unsigned long long totalTricks = 0;
    PickupOrder pickupOrder = kPickupPlayOrder;
    double scanElapsedSeconds = 0.0;
    double totalElapsedSeconds = 0.0;
    double combinationsPerSecond = 0.0;
    GpuCapacity capacity{};
    std::vector<CombinationResult> topResults;
};

struct CycleCandidate {
    std::vector<std::uint32_t> moduleIndices;
    std::int32_t netSwing = 0;
    std::uint8_t startLeader = 0;
    std::uint8_t nextLeader = 0;
    std::uint16_t primitivePeriod = 0;
    int rankCounts[kRankCount] = {0, 0, 0, 0, 0};
    int playerTotals[2] = {0, 0};
    double couplingScore = 0.0;
    double score = 0.0;
};

struct CycleInventoryProfile {
    int rankCounts[kRankCount] = {0, 0, 0, 0, 0};
    int playerRankCounts[2][kRankCount] = {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}};
    int playerTotals[2] = {0, 0};
    bool valid = false;
};

struct SynthesizedDeckSketch {
    std::vector<std::uint8_t> activeDecks[2];
    std::vector<std::uint8_t> decks[2];
    int fillerCounts[kRankCount] = {0, 0, 0, 0, 0};
    int exactPeriodMultiplier = 0;
    bool exactCycle = false;
    bool valid = false;
};

enum FullDeckSketchFailureReason : std::uint8_t {
    kSketchNotAttempted = 0,
    kSketchInventoryInvalid = 1,
    kSketchTokenDeckUnderflow = 2,
    kSketchTokenRankConflict = 3,
    kSketchLeaderMismatch = 4,
    kSketchRootRankConflict = 5,
    kSketchRankCountOverflow = 6,
    kSketchRootAssignmentFailed = 7,
    kSketchMaterializationFailed = 8,
    kSketchExactReplayMismatch = 9,
};

struct FullDeckClosureConflict {
    int slotToken = -1;
    int mappedToken = -1;
    int leftRootSize = 0;
    int rightRootSize = 0;
    int leftExemplarToken = -1;
    int rightExemplarToken = -1;
    int leftExemplarRank = -1;
    int rightExemplarRank = -1;
    int leftRepeatIndex = -1;
    int leftModuleIndex = -1;
    int leftCardIndex = -1;
    int rightRepeatIndex = -1;
    int rightModuleIndex = -1;
    int rightCardIndex = -1;
};

struct FullDeckSketchDiagnostic {
    FullDeckSketchFailureReason reason = kSketchNotAttempted;
    int periodMultiplier = 0;
    int repeatIndex = -1;
    int moduleIndex = -1;
    int cardIndex = -1;
    int rootSize = 0;
    int largestUnassignedRoot = 0;
    int unassignedRootCount = 0;
    int endingLeader = -1;
    int endingDeckSizes[2] = {0, 0};
    int exemplarToken = -1;
    int conflictingToken = -1;
    int exemplarRank = -1;
    int conflictingRank = -1;
    int closureConflictSlotToken = -1;
    int closureConflictMappedToken = -1;
    int closureConflictLeftRootSize = 0;
    int closureConflictRightRootSize = 0;
    int closureConflictLeftExemplarToken = -1;
    int closureConflictRightExemplarToken = -1;
    int closureConflictLeftExemplarRank = -1;
    int closureConflictRightExemplarRank = -1;
    int closureConflictLeftRepeatIndex = -1;
    int closureConflictLeftModuleIndex = -1;
    int closureConflictLeftCardIndex = -1;
    int closureConflictRightRepeatIndex = -1;
    int closureConflictRightModuleIndex = -1;
    int closureConflictRightCardIndex = -1;
    std::vector<FullDeckClosureConflict> closureConflicts;
    std::array<int, 8> rootSampleTokens{};
    int rootSampleCount = 0;
    std::vector<int> rootMemberTokens;
    std::vector<int> rootMemberRanks;
    std::vector<int> rootMemberRepeatIndices;
    std::vector<int> rootMemberModuleIndices;
    std::vector<int> rootMemberCardIndices;
    std::array<int, kRankCount> remainingCounts{};
};

struct ForwardValidationResult {
    bool valid = false;
    bool repeated = false;
    bool ended = false;
    std::uint64_t tricks = 0;
    std::uint64_t cardPlays = 0;
    std::uint64_t repeatedAfterTricks = 0;
    std::uint64_t repeatedAfterCardPlays = 0;
    int winner = -1;
    std::string infiniteType;
    std::string summary;
};

struct ExactReservoirSearchResult {
    bool attempted = false;
    bool skippedBySize = false;
    bool skippedByEstimate = false;
    int maxPlayerCards = 0;
    unsigned long long estimatedStates = 0;
    unsigned long long testedStates = 0;
    unsigned long long repeatedStates = 0;
    unsigned long long finiteStates = 0;
    unsigned long long unresolvedStates = 0;
    ForwardValidationResult exampleRepeatedValidation;
    std::vector<std::uint8_t> exampleRepeatedDecks[2];
};

struct ExactReservoirBatchEntry {
    int candidateIndex = -1;
    CycleInventoryProfile inventory;
    ExactReservoirSearchResult result;
};

struct ExactReservoirBatchSummary {
    unsigned long long uniqueReservoirsTested = 0;
    unsigned long long cachedReservoirHits = 0;
    unsigned long long testedStates = 0;
    unsigned long long repeatedStates = 0;
    unsigned long long finiteStates = 0;
    unsigned long long unresolvedStates = 0;
    int skippedBySizeCount = 0;
    int skippedByEstimateCount = 0;
    int bestRepeatedCandidateIndex = -1;
    std::vector<ExactReservoirBatchEntry> entries;
};

struct CachedCycleEvaluation {
    SynthesizedDeckSketch sketch;
    ForwardValidationResult validation;
};

struct PartialCycleSignature {
    int lastModuleIndex = -1;
    std::int32_t netSwing = 0;
    std::uint8_t nextLeader = 0;
    std::array<int, kRankCount> rankCounts{};
    std::array<int, 2> playerTotals{};

    bool operator==(const PartialCycleSignature& other) const {
        return lastModuleIndex == other.lastModuleIndex && netSwing == other.netSwing &&
               nextLeader == other.nextLeader && rankCounts == other.rankCounts &&
               playerTotals == other.playerTotals;
    }
};

struct PartialCycleSignatureHasher {
    std::size_t operator()(const PartialCycleSignature& signature) const {
        std::size_t hash = 0x9e3779b97f4a7c15ULL;
        auto combine = [&](const std::size_t value) {
            hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6U) + (hash >> 2U);
        };

        combine(std::hash<int>{}(signature.lastModuleIndex));
        combine(std::hash<int>{}(signature.netSwing));
        combine(std::hash<int>{}(signature.nextLeader));
        for (int rank = 0; rank < kRankCount; ++rank) {
            combine(std::hash<int>{}(signature.rankCounts[rank]));
        }
        combine(std::hash<int>{}(signature.playerTotals[0]));
        combine(std::hash<int>{}(signature.playerTotals[1]));
        return hash;
    }
};

struct CycleSearchSummary {
    double elapsedSeconds = 0.0;
    int searchedDepth = 0;
    int beamWidth = 0;
    int branchFactor = 0;
    int exactTopK = 0;
    int exactTargetPieceCards = 0;
    int exactMaxPieceCards = 0;
    PickupOrder pickupOrder = kPickupPlayOrder;
    unsigned long long closedCandidates = 0;
    unsigned long long inventoryValidCycles = 0;
    unsigned long long duplicatePrimitiveCyclesSkipped = 0;
    unsigned long long frontierCandidatesCollapsed = 0;
    unsigned long long forwardValidatedCycles = 0;
    unsigned long long exactStateCap = 0;
    unsigned long long exactTargetMatches = 0;
    bool exactTargetFullBalancedDeck = false;
    bool hasForwardValidatedCycle = false;
    CycleCandidate bestForwardValidatedCycle;
    SynthesizedDeckSketch bestForwardValidatedSketch;
    ForwardValidationResult bestForwardValidation;
    std::vector<CycleCandidate> topCycles;
    std::vector<CycleCandidate> exactTargetCycles;
};

struct DeviceContext {
    RelativeModule* modules = nullptr;
    SearchState* states = nullptr;
    KernelResult* results = nullptr;
    unsigned long long* visitedLo = nullptr;
    unsigned long long* visitedHi = nullptr;
    int moduleCount = 0;
    int hashSlots = 0;
};

constexpr std::array<std::uint8_t, kRankCount> kCardLimits{36, 4, 4, 4, 4};

__device__ __constant__ std::uint8_t dCardLimits[kRankCount];

#define CUDA_CHECK(call)                                                                                              \
    do {                                                                                                              \
        cudaError_t error__ = (call);                                                                                 \
        if (error__ != cudaSuccess) {                                                                                 \
            std::cerr << "CUDA error at " << __FILE__ << ':' << __LINE__ << ": " << cudaGetErrorString(error__)    \
                      << std::endl;                                                                                   \
            std::exit(1);                                                                                             \
        }                                                                                                             \
    } while (false)

__host__ __device__ constexpr int iabs(const int value) {
    return value < 0 ? -value : value;
}

__host__ __device__ constexpr bool is_face(const std::uint8_t rank) {
    return rank != kSpot;
}

__host__ __device__ constexpr int cover_cards(const std::uint8_t rank) {
    return static_cast<int>(rank);
}

__host__ __device__ unsigned long long mix64(unsigned long long value) {
    value ^= value >> 30U;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27U;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31U;
    return value;
}

__host__ __device__ void hash_mix(Hash128& hash, const unsigned long long value) {
    hash.lo = mix64(hash.lo ^ (value + 0x9e3779b97f4a7c15ULL));
    hash.hi = mix64(hash.hi + (value ^ 0xc2b2ae3d27d4eb4fULL));
}

__host__ __device__ unsigned long long collapse_hash(const Hash128& hash) {
    return mix64(hash.lo ^ (hash.hi + 0x9e3779b97f4a7c15ULL));
}

__host__ __device__ std::uint8_t deck_get(const PackedDeck& deck, const int index) {
    const int lane = index / kCardsPerLane;
    const int shift = (index % kCardsPerLane) * kBitsPerCard;
    return static_cast<std::uint8_t>((deck.lanes[lane] >> shift) & 0x7ULL);
}

__host__ __device__ void deck_set(PackedDeck& deck, const int index, const std::uint8_t rank) {
    const int lane = index / kCardsPerLane;
    const int shift = (index % kCardsPerLane) * kBitsPerCard;
    const unsigned long long mask = 0x7ULL << shift;
    deck.lanes[lane] = (deck.lanes[lane] & ~mask) | (static_cast<unsigned long long>(rank) << shift);
}

__host__ __device__ bool deck_prepend(PackedDeck& deck, const std::uint8_t* cards, const int count) {
    if (count < 0 || deck.length + count > kMaxPackedCards) {
        return false;
    }
    for (int index = static_cast<int>(deck.length) - 1; index >= 0; --index) {
        deck_set(deck, index + count, deck_get(deck, index));
    }
    for (int index = 0; index < count; ++index) {
        deck_set(deck, index, cards[index]);
    }
    deck.length = static_cast<std::uint8_t>(deck.length + count);
    return true;
}

__host__ __device__ void deck_drop_front(PackedDeck& deck, const int count) {
    if (count <= 0) {
        return;
    }
    const int oldLength = deck.length;
    const int newLength = oldLength - count;
    for (int index = 0; index < newLength; ++index) {
        deck_set(deck, index, deck_get(deck, index + count));
    }
    for (int index = newLength; index < oldLength; ++index) {
        deck_set(deck, index, kSpot);
    }
    deck.length = static_cast<std::uint8_t>(newLength);
}

__host__ __device__ bool deck_equal(const PackedDeck& lhs, const PackedDeck& rhs) {
    return lhs.length == rhs.length && lhs.lanes[0] == rhs.lanes[0] && lhs.lanes[1] == rhs.lanes[1];
}

__host__ __device__ int deck_compare(const PackedDeck& lhs, const PackedDeck& rhs) {
    if (lhs.length != rhs.length) {
        return lhs.length < rhs.length ? -1 : 1;
    }
    if (lhs.lanes[0] != rhs.lanes[0]) {
        return lhs.lanes[0] < rhs.lanes[0] ? -1 : 1;
    }
    if (lhs.lanes[1] != rhs.lanes[1]) {
        return lhs.lanes[1] < rhs.lanes[1] ? -1 : 1;
    }
    return 0;
}

__host__ __device__ std::int16_t compute_score(const SearchState& state) {
    return static_cast<std::int16_t>(static_cast<int>(state.depth) - iabs(static_cast<int>(state.totalCards[0]) -
                                                                           static_cast<int>(state.totalCards[1])));
}

__host__ __device__ int core_compare(const SearchState& lhs, const SearchState& rhs) {
    if (lhs.totalCards[0] != rhs.totalCards[0]) {
        return lhs.totalCards[0] < rhs.totalCards[0] ? -1 : 1;
    }
    if (lhs.totalCards[1] != rhs.totalCards[1]) {
        return lhs.totalCards[1] < rhs.totalCards[1] ? -1 : 1;
    }
    if (lhs.nextLeader != rhs.nextLeader) {
        return lhs.nextLeader < rhs.nextLeader ? -1 : 1;
    }
    if (const int leftCmp = deck_compare(lhs.decks[0], rhs.decks[0]); leftCmp != 0) {
        return leftCmp;
    }
    if (const int rightCmp = deck_compare(lhs.decks[1], rhs.decks[1]); rightCmp != 0) {
        return rightCmp;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (lhs.knownCounts[rank] != rhs.knownCounts[rank]) {
            return lhs.knownCounts[rank] < rhs.knownCounts[rank] ? -1 : 1;
        }
    }
    return 0;
}

__host__ __device__ SearchState swap_players(const SearchState& state) {
    SearchState swapped = state;
    swapped.decks[0] = state.decks[1];
    swapped.decks[1] = state.decks[0];
    swapped.totalCards[0] = state.totalCards[1];
    swapped.totalCards[1] = state.totalCards[0];
    swapped.nextLeader = static_cast<std::uint8_t>(state.nextLeader ^ 1U);
    swapped.score = compute_score(swapped);
    return swapped;
}

__host__ __device__ SearchState canonical_state(const SearchState& state) {
    const SearchState swapped = swap_players(state);
    return core_compare(swapped, state) < 0 ? swapped : state;
}

__host__ __device__ Hash128 hash_state_core(const SearchState& state) {
    const SearchState canonical = canonical_state(state);
    Hash128 hash{0x123456789abcdef0ULL, 0x0fedcba987654321ULL};
    hash_mix(hash, canonical.decks[0].lanes[0]);
    hash_mix(hash, canonical.decks[0].lanes[1]);
    hash_mix(hash, canonical.decks[1].lanes[0]);
    hash_mix(hash, canonical.decks[1].lanes[1]);
    hash_mix(hash, canonical.decks[0].length);
    hash_mix(hash, canonical.decks[1].length << 8U);
    hash_mix(hash, canonical.totalCards[0] | (static_cast<unsigned long long>(canonical.totalCards[1]) << 8U) |
                         (static_cast<unsigned long long>(canonical.nextLeader) << 16U));
    unsigned long long counts = 0;
    for (int rank = 0; rank < kRankCount; ++rank) {
        counts |= static_cast<unsigned long long>(canonical.knownCounts[rank]) << (rank * 8U);
    }
    hash_mix(hash, counts);
    return hash;
}

__host__ __device__ bool states_equal_core(const SearchState& lhs, const SearchState& rhs) {
    if (lhs.totalCards[0] != rhs.totalCards[0] || lhs.totalCards[1] != rhs.totalCards[1] ||
        lhs.nextLeader != rhs.nextLeader) {
        return false;
    }
    if (!deck_equal(lhs.decks[0], rhs.decks[0]) || !deck_equal(lhs.decks[1], rhs.decks[1])) {
        return false;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (lhs.knownCounts[rank] != rhs.knownCounts[rank]) {
            return false;
        }
    }
    return true;
}

__host__ __device__ void write_module_capture_order(const RelativeModule& module, const PickupOrder pickupOrder,
                                                    std::uint8_t* orderedRanks) {
    for (int index = 0; index < module.length; ++index) {
        const int sourceIndex = pickupOrder == kPickupReverseOrder ? (module.length - 1 - index) : index;
        orderedRanks[index] = module.ranks[sourceIndex];
    }
}

__host__ __device__ bool deck_front_matches(const PackedDeck& deck, const std::uint8_t* cards, const int count) {
    if (count > deck.length) {
        return false;
    }
    for (int index = 0; index < count; ++index) {
        if (deck_get(deck, index) != cards[index]) {
            return false;
        }
    }
    return true;
}

__host__ __device__ bool forward_module(const SearchState& predecessor, const RelativeModule& module,
                                        const PickupOrder pickupOrder, SearchState* successor) {
    const std::uint8_t leader = predecessor.nextLeader;
    std::uint8_t played[2] = {0, 0};
    for (int index = 0; index < module.length; ++index) {
        const std::uint8_t owner = static_cast<std::uint8_t>(leader ^ module.owners[index]);
        if (played[owner] >= predecessor.decks[owner].length) {
            return false;
        }
        if (deck_get(predecessor.decks[owner], played[owner]) != module.ranks[index]) {
            return false;
        }
        ++played[owner];
    }

    *successor = predecessor;
    deck_drop_front(successor->decks[0], played[0]);
    deck_drop_front(successor->decks[1], played[1]);

    const std::uint8_t winner = static_cast<std::uint8_t>(leader ^ module.winnerRelative);
    const std::uint8_t loser = static_cast<std::uint8_t>(winner ^ 1U);
    const bool capturedPileBecomesVisible = predecessor.totalCards[winner] == played[winner];
    if (successor->totalCards[loser] < played[loser]) {
        return false;
    }
    successor->totalCards[winner] = static_cast<std::uint8_t>(predecessor.totalCards[winner] + played[loser]);
    successor->totalCards[loser] = static_cast<std::uint8_t>(predecessor.totalCards[loser] - played[loser]);
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (!capturedPileBecomesVisible) {
            if (successor->knownCounts[rank] < module.rankCounts[rank]) {
                return false;
            }
            successor->knownCounts[rank] =
                static_cast<std::uint8_t>(successor->knownCounts[rank] - module.rankCounts[rank]);
        }
    }
    if (capturedPileBecomesVisible) {
        if (successor->decks[winner].length != 0) {
            return false;
        }
        std::uint8_t captured[kMaxModuleCards] = {0};
        write_module_capture_order(module, pickupOrder, captured);
        if (!deck_prepend(successor->decks[winner], captured, module.length)) {
            return false;
        }
    }
    successor->nextLeader = winner;
    successor->depth = predecessor.depth > 0 ? static_cast<std::uint8_t>(predecessor.depth - 1U) : 0;
    successor->score = compute_score(*successor);
    return true;
}

__host__ __device__ bool build_predecessor(const SearchState& successor, const RelativeModule& module,
                                           const std::uint8_t* cardLimits, const PickupOrder pickupOrder,
                                           SearchState* predecessor) {
    const std::uint8_t leader = static_cast<std::uint8_t>(successor.nextLeader ^ module.winnerRelative);
    const std::uint8_t winner = successor.nextLeader;

    std::uint8_t prepend[2][kMaxModuleCards] = {{0}, {0}};
    std::uint8_t prependCount[2] = {0, 0};
    for (int index = 0; index < module.length; ++index) {
        const std::uint8_t owner = static_cast<std::uint8_t>(leader ^ module.owners[index]);
        prepend[owner][prependCount[owner]++] = module.ranks[index];
    }

    const std::uint8_t loser = static_cast<std::uint8_t>(winner ^ 1U);
    const int winnerTotal = static_cast<int>(successor.totalCards[winner]) - static_cast<int>(prependCount[loser]);
    const int loserTotal = static_cast<int>(successor.totalCards[loser]) + static_cast<int>(prependCount[loser]);
    if (winnerTotal < 0 || loserTotal < 0 || winnerTotal > 52 || loserTotal > 52) {
        return false;
    }
    const bool capturedPileBecomesVisible = winnerTotal == static_cast<int>(prependCount[winner]);
    std::uint8_t captured[kMaxModuleCards] = {0};
    if (capturedPileBecomesVisible) {
        write_module_capture_order(module, pickupOrder, captured);
    }

    *predecessor = successor;
    if (capturedPileBecomesVisible) {
        if (predecessor->decks[winner].length != module.length ||
            !deck_front_matches(predecessor->decks[winner], captured, module.length)) {
            return false;
        }
        deck_drop_front(predecessor->decks[winner], module.length);
    }
    predecessor->totalCards[winner] = static_cast<std::uint8_t>(winnerTotal);
    predecessor->totalCards[loser] = static_cast<std::uint8_t>(loserTotal);
    predecessor->nextLeader = leader;
    predecessor->depth = static_cast<std::uint8_t>(successor.depth + 1U);
    for (int rank = 0; rank < kRankCount; ++rank) {
        const int updated = static_cast<int>(successor.knownCounts[rank]) +
                            static_cast<int>(capturedPileBecomesVisible ? 0 : module.rankCounts[rank]);
        if (updated > cardLimits[rank]) {
            return false;
        }
        predecessor->knownCounts[rank] = static_cast<std::uint8_t>(updated);
    }
    if (!deck_prepend(predecessor->decks[0], prepend[0], prependCount[0]) ||
        !deck_prepend(predecessor->decks[1], prepend[1], prependCount[1])) {
        return false;
    }
    if (predecessor->decks[0].length > predecessor->totalCards[0] || predecessor->decks[1].length > predecessor->totalCards[1]) {
        return false;
    }
    predecessor->score = compute_score(*predecessor);

    SearchState replay{};
    return forward_module(*predecessor, module, pickupOrder, &replay) && states_equal_core(replay, successor);
}

BuildFailureReason diagnose_predecessor_failure(const SearchState& successor, const RelativeModule& module,
                                                const std::uint8_t* cardLimits, const PickupOrder pickupOrder) {
    const std::uint8_t leader = static_cast<std::uint8_t>(successor.nextLeader ^ module.winnerRelative);
    const std::uint8_t winner = successor.nextLeader;

    std::uint8_t prepend[2][kMaxModuleCards] = {{0}, {0}};
    std::uint8_t prependCount[2] = {0, 0};
    for (int index = 0; index < module.length; ++index) {
        const std::uint8_t owner = static_cast<std::uint8_t>(leader ^ module.owners[index]);
        prepend[owner][prependCount[owner]++] = module.ranks[index];
    }

    const std::uint8_t loser = static_cast<std::uint8_t>(winner ^ 1U);
    const int winnerTotal = static_cast<int>(successor.totalCards[winner]) - static_cast<int>(prependCount[loser]);
    const int loserTotal = static_cast<int>(successor.totalCards[loser]) + static_cast<int>(prependCount[loser]);
    if (winnerTotal < 0 || loserTotal < 0 || winnerTotal > 52 || loserTotal > 52) {
        return kBuildInvalidTotals;
    }
    const bool capturedPileBecomesVisible = winnerTotal == static_cast<int>(prependCount[winner]);
    std::uint8_t captured[kMaxModuleCards] = {0};
    if (capturedPileBecomesVisible) {
        write_module_capture_order(module, pickupOrder, captured);
    }

    SearchState predecessor = successor;
    if (capturedPileBecomesVisible) {
        if (predecessor.decks[winner].length != module.length ||
            !deck_front_matches(predecessor.decks[winner], captured, module.length)) {
            return kBuildReplayMismatch;
        }
        deck_drop_front(predecessor.decks[winner], module.length);
    }
    predecessor.totalCards[winner] = static_cast<std::uint8_t>(winnerTotal);
    predecessor.totalCards[loser] = static_cast<std::uint8_t>(loserTotal);
    predecessor.nextLeader = leader;
    predecessor.depth = static_cast<std::uint8_t>(successor.depth + 1U);
    for (int rank = 0; rank < kRankCount; ++rank) {
        const int updated = static_cast<int>(successor.knownCounts[rank]) +
                            static_cast<int>(capturedPileBecomesVisible ? 0 : module.rankCounts[rank]);
        if (updated > cardLimits[rank]) {
            return kBuildInventoryExceeded;
        }
        predecessor.knownCounts[rank] = static_cast<std::uint8_t>(updated);
    }
    if (!deck_prepend(predecessor.decks[0], prepend[0], prependCount[0]) ||
        !deck_prepend(predecessor.decks[1], prepend[1], prependCount[1])) {
        return kBuildFrontOverflow;
    }
    if (predecessor.decks[0].length > predecessor.totalCards[0] || predecessor.decks[1].length > predecessor.totalCards[1]) {
        return kBuildDeckTotalMismatch;
    }

    SearchState replay{};
    return forward_module(predecessor, module, pickupOrder, &replay) && states_equal_core(replay, successor)
               ? kBuildOk
               : kBuildReplayMismatch;
}

__device__ bool seen_or_insert_hash(const Hash128 hash, unsigned long long* visitedLo, unsigned long long* visitedHi,
                                    const int hashSlots) {
    int slot = static_cast<int>(hash.lo % static_cast<unsigned long long>(hashSlots));
    for (int probe = 0; probe < 32; ++probe) {
        const unsigned long long found = atomicCAS(&visitedLo[slot], kEmptyKey, hash.lo);
        if (found == kEmptyKey) {
            visitedHi[slot] = hash.hi;
            return false;
        }
        if (found == hash.lo && visitedHi[slot] == hash.hi) {
            return true;
        }
        slot = (slot + 1) % hashSlots;
    }
    return false;
}

__global__ void expand_predecessors_kernel(const SearchState* states, const int stateCount, const RelativeModule* modules,
                                           const int moduleCount, unsigned long long* visitedLo,
                                           unsigned long long* visitedHi, const int hashSlots,
                                           const std::uint8_t pickupOrder,
                                           KernelResult* outResults) {
    __shared__ std::uint8_t sharedLimits[kRankCount];
    if (threadIdx.x < kRankCount) {
        sharedLimits[threadIdx.x] = dCardLimits[threadIdx.x];
    }
    __syncthreads();

    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int totalWork = stateCount * moduleCount;
    if (index >= totalWork) {
        return;
    }

    outResults[index].valid = 0;
    outResults[index].loopHit = 0;

    const SearchState& successor = states[index / moduleCount];
    const RelativeModule& module = modules[index % moduleCount];
    bool countsValid = true;
    for (int rank = 0; rank < kRankCount; ++rank) {
        countsValid &= static_cast<int>(successor.knownCounts[rank]) + static_cast<int>(module.rankCounts[rank]) <=
                       static_cast<int>(sharedLimits[rank]);
    }

    const unsigned int rejectedMask = __ballot_sync(0xffffffffU, !countsValid);
    if (rejectedMask == 0xffffffffU) {
        return;
    }
    if (!countsValid) {
        return;
    }

    SearchState predecessor{};
    if (!build_predecessor(successor, module, sharedLimits, static_cast<PickupOrder>(pickupOrder), &predecessor)) {
        return;
    }

    const Hash128 hash = hash_state_core(predecessor);
    outResults[index].state = predecessor;
    outResults[index].hash = hash;
    outResults[index].loopHit = seen_or_insert_hash(hash, visitedLo, visitedHi, hashSlots) ? 1 : 0;
    outResults[index].valid = 1;
}

__global__ void matvec_kernel(const float* matrix, const float* input, float* output, const int dimension) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= dimension) {
        return;
    }
    float sum = 0.0f;
    const float* matrixRow = matrix + static_cast<std::size_t>(row) * dimension;
    for (int col = 0; col < dimension; ++col) {
        sum += matrixRow[col] * input[col];
    }
    output[row] = sum;
}

char rank_symbol(const std::uint8_t rank) {
    switch (rank) {
    case kSpot:
        return 'S';
    case kJack:
        return 'J';
    case kQueen:
        return 'Q';
    case kKing:
        return 'K';
    case kAce:
        return 'A';
    default:
        return '?';
    }
}

std::string deck_to_string(const PackedDeck& deck) {
    std::string output;
    output.reserve(deck.length);
    for (int index = 0; index < deck.length; ++index) {
        output.push_back(rank_symbol(deck_get(deck, index)));
    }
    return output;
}

std::string counts_to_string(const std::uint8_t* counts) {
    std::ostringstream stream;
    stream << "S:" << static_cast<int>(counts[kSpot]) << " J:" << static_cast<int>(counts[kJack])
           << " Q:" << static_cast<int>(counts[kQueen]) << " K:" << static_cast<int>(counts[kKing])
           << " A:" << static_cast<int>(counts[kAce]);
    return stream.str();
}

std::string module_to_string(const RelativeModule& module) {
    std::ostringstream stream;
    stream << '[';
    for (int index = 0; index < module.length; ++index) {
        if (index > 0) {
            stream << ' ';
        }
        stream << (module.owners[index] == 0 ? 'L' : 'R') << ':' << rank_symbol(module.ranks[index]);
    }
    stream << "] winner=" << (module.winnerRelative == 0 ? 'L' : 'R') << " played="
           << static_cast<int>(module.playedCounts[0]) << '/' << static_cast<int>(module.playedCounts[1]);
    return stream.str();
}

std::string state_to_string(const SearchState& state) {
    std::ostringstream stream;
    stream << "totals=" << static_cast<int>(state.totalCards[0]) << '/' << static_cast<int>(state.totalCards[1])
           << " next=P" << static_cast<int>(state.nextLeader + 1) << " depth=" << static_cast<int>(state.depth)
           << " score=" << state.score << " known{" << counts_to_string(state.knownCounts) << "} P1["
           << deck_to_string(state.decks[0]) << "] P2[" << deck_to_string(state.decks[1]) << ']';
    return stream.str();
}

Hash128 hash_relative_module(const std::vector<TempPlay>& plays, const std::uint8_t winner) {
    Hash128 hash{0x6a09e667f3bcc909ULL, 0xbb67ae8584caa73bULL};
    hash_mix(hash, static_cast<unsigned long long>(plays.size()) | (static_cast<unsigned long long>(winner) << 8U));
    for (const TempPlay& play : plays) {
        hash_mix(hash, static_cast<unsigned long long>(play.owner) | (static_cast<unsigned long long>(play.rank) << 8U));
    }
    return hash;
}

bool validate_relative_module(const RelativeModule& module) {
    if (module.length < 2 || module.owners[0] != 0 || !is_face(module.ranks[0])) {
        return false;
    }

    std::uint8_t attacker = 0;
    int cursor = 1;
    int cover = cover_cards(module.ranks[0]);
    while (true) {
        const std::uint8_t responder = static_cast<std::uint8_t>(attacker ^ 1U);
        bool answered = false;
        for (int attempt = 0; attempt < cover; ++attempt) {
            if (cursor >= module.length) {
                return false;
            }
            if (module.owners[cursor] != responder) {
                return false;
            }
            if (is_face(module.ranks[cursor])) {
                attacker = responder;
                cover = cover_cards(module.ranks[cursor]);
                ++cursor;
                answered = true;
                break;
            }
            ++cursor;
        }
        if (!answered) {
            return cursor == module.length && module.winnerRelative == attacker;
        }
    }
}

bool module_exists(const std::vector<RelativeModule>& modules, const RelativeModule& candidate) {
    for (const RelativeModule& existing : modules) {
        if (existing.length != candidate.length || existing.winnerRelative != candidate.winnerRelative) {
            continue;
        }
        bool same = true;
        for (int index = 0; index < candidate.length; ++index) {
            if (existing.owners[index] != candidate.owners[index] || existing.ranks[index] != candidate.ranks[index]) {
                same = false;
                break;
            }
        }
        if (same) {
            return true;
        }
    }
    return false;
}

void finalize_module(const std::vector<TempPlay>& plays, const std::uint8_t winner,
                     std::vector<RelativeModule>& modules) {
    if (plays.empty() || plays.size() > static_cast<std::size_t>(kMaxModuleCards)) {
        return;
    }
    RelativeModule candidate{};
    candidate.length = static_cast<std::uint8_t>(plays.size());
    candidate.winnerRelative = winner;
    for (std::size_t index = 0; index < plays.size(); ++index) {
        candidate.owners[index] = plays[index].owner;
        candidate.ranks[index] = plays[index].rank;
        ++candidate.playedCounts[plays[index].owner];
        ++candidate.rankCounts[plays[index].rank];
    }
    candidate.hash = hash_relative_module(plays, winner);
    if (!validate_relative_module(candidate) || module_exists(modules, candidate)) {
        return;
    }
    modules.push_back(candidate);
}

void enumerate_responses(std::vector<TempPlay>& plays, const std::uint8_t attacker, const std::uint8_t faceRank,
                         const int depth, const int maxDepth, const int maxCards,
                         std::vector<RelativeModule>& modules) {
    const std::uint8_t responder = static_cast<std::uint8_t>(attacker ^ 1U);
    const int cover = cover_cards(faceRank);

    if (static_cast<int>(plays.size()) + cover <= maxCards) {
        for (int attempt = 0; attempt < cover; ++attempt) {
            plays.push_back({responder, kSpot});
        }
        finalize_module(plays, attacker, modules);
        plays.resize(plays.size() - cover);
    }

    if (depth >= maxDepth) {
        return;
    }

    for (int faceIndex = 0; faceIndex < cover; ++faceIndex) {
        const int required = static_cast<int>(plays.size()) + faceIndex + 1;
        if (required > maxCards) {
            break;
        }
        for (int attempt = 0; attempt < faceIndex; ++attempt) {
            plays.push_back({responder, kSpot});
        }
        for (std::uint8_t counterFace = kJack; counterFace <= kAce; ++counterFace) {
            plays.push_back({responder, counterFace});
            enumerate_responses(plays, responder, counterFace, depth + 1, maxDepth, maxCards, modules);
            plays.pop_back();
        }
        plays.resize(plays.size() - faceIndex);
    }
}

std::vector<RelativeModule> generate_modules(const int maxDepth, const int maxCards) {
    std::vector<RelativeModule> modules;
    for (std::uint8_t starter = kJack; starter <= kAce; ++starter) {
        std::vector<TempPlay> plays;
        plays.push_back({0, starter});
        enumerate_responses(plays, 0, starter, 0, maxDepth, maxCards, modules);
    }
    std::sort(modules.begin(), modules.end(), [](const RelativeModule& lhs, const RelativeModule& rhs) {
        if (lhs.length != rhs.length) {
            return lhs.length < rhs.length;
        }
        if (lhs.playedCounts[1] != rhs.playedCounts[1]) {
            return lhs.playedCounts[1] > rhs.playedCounts[1];
        }
        return lhs.hash.lo < rhs.hash.lo;
    });
    return modules;
}

__host__ __device__ SearchState build_terminal_sink() {
    SearchState sink{};
    sink.totalCards[0] = 52;
    sink.totalCards[1] = 0;
    sink.nextLeader = 0;
    sink.depth = 0;
    sink.score = compute_score(sink);
    return sink;
}

PackedDeck make_packed_deck(const std::vector<std::uint8_t>& cards) {
    PackedDeck deck{};
    for (std::size_t index = 0; index < cards.size(); ++index) {
        deck_set(deck, static_cast<int>(index), cards[index]);
    }
    deck.length = static_cast<std::uint8_t>(cards.size());
    return deck;
}

RelativeModule make_relative_module(const std::vector<TempPlay>& plays, const std::uint8_t winner) {
    RelativeModule candidate{};
    candidate.length = static_cast<std::uint8_t>(plays.size());
    candidate.winnerRelative = winner;
    for (std::size_t index = 0; index < plays.size(); ++index) {
        candidate.owners[index] = plays[index].owner;
        candidate.ranks[index] = plays[index].rank;
        ++candidate.playedCounts[plays[index].owner];
        ++candidate.rankCounts[plays[index].rank];
    }
    candidate.hash = hash_relative_module(plays, winner);
    return candidate;
}

SearchState build_pickup_regression_predecessor() {
    SearchState predecessor{};
    predecessor.decks[0] = make_packed_deck({kQueen, kSpot});
    predecessor.decks[1] = make_packed_deck({kSpot, kJack});
    predecessor.totalCards[0] = 50;
    predecessor.totalCards[1] = 2;
    predecessor.knownCounts[kSpot] = 2;
    predecessor.knownCounts[kJack] = 1;
    predecessor.knownCounts[kQueen] = 1;
    predecessor.nextLeader = 0;
    predecessor.depth = 1;
    predecessor.score = compute_score(predecessor);
    return predecessor;
}

bool run_pickup_regression_demo() {
    const RelativeModule module = make_relative_module(
        {{0, kQueen}, {1, kSpot}, {1, kJack}, {0, kSpot}}, 1);
    if (!validate_relative_module(module)) {
        std::cerr << "Pickup regression harness failed: crafted module is invalid." << std::endl;
        return false;
    }

    const SearchState predecessor = build_pickup_regression_predecessor();
    SearchState successorPlay{};
    SearchState successorReverse{};
    const bool playOk = forward_module(predecessor, module, kPickupPlayOrder, &successorPlay);
    const bool reverseOk = forward_module(predecessor, module, kPickupReverseOrder, &successorReverse);
    if (!playOk || !reverseOk) {
        std::cerr << "Pickup regression harness failed: forward replay did not succeed under both pickup rules."
                  << std::endl;
        return false;
    }

    SearchState rebuiltPlay{};
    SearchState rebuiltReverse{};
    SearchState crossPlay{};
    SearchState crossReverse{};
    const bool roundTripPlay =
        build_predecessor(successorPlay, module, kCardLimits.data(), kPickupPlayOrder, &rebuiltPlay);
    const bool roundTripReverse =
        build_predecessor(successorReverse, module, kCardLimits.data(), kPickupReverseOrder, &rebuiltReverse);
    const bool crossPlayAccepted =
        build_predecessor(successorPlay, module, kCardLimits.data(), kPickupReverseOrder, &crossPlay);
    const bool crossReverseAccepted =
        build_predecessor(successorReverse, module, kCardLimits.data(), kPickupPlayOrder, &crossReverse);

    const bool statesDiverged = !states_equal_core(successorPlay, successorReverse);
    const bool playRoundTripMatches = roundTripPlay && states_equal_core(predecessor, rebuiltPlay) &&
                                      predecessor.depth == rebuiltPlay.depth;
    const bool reverseRoundTripMatches = roundTripReverse && states_equal_core(predecessor, rebuiltReverse) &&
                                         predecessor.depth == rebuiltReverse.depth;
    const bool crossRejected = !crossPlayAccepted && !crossReverseAccepted;

    std::cout << "Pickup-order regression harness:" << std::endl;
    std::cout << "  scenario: winner starts with exactly the cards consumed by the trick, so the captured pile becomes the new visible front" << std::endl;
    std::cout << "  module: " << module_to_string(module) << std::endl;
    std::cout << "  predecessor: " << state_to_string(predecessor) << std::endl;
    std::cout << "  successor under play order:    " << state_to_string(successorPlay) << std::endl;
    std::cout << "  successor under reverse order: " << state_to_string(successorReverse) << std::endl;
    std::cout << "  diverged successor state: " << (statesDiverged ? "yes" : "no") << std::endl;
    std::cout << "  play-order round trip: " << (playRoundTripMatches ? "yes" : "no") << std::endl;
    std::cout << "  reverse-order round trip: " << (reverseRoundTripMatches ? "yes" : "no") << std::endl;
    std::cout << "  cross-order rebuild rejected: " << (crossRejected ? "yes" : "no") << std::endl;

    const bool passed = statesDiverged && playRoundTripMatches && reverseRoundTripMatches && crossRejected;
    std::cout << "  result: " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed;
}

bool is_goal_state(const SearchState& state) {
    if (state.totalCards[0] != 26 || state.totalCards[1] != 26) {
        return false;
    }
    if (state.decks[0].length != 26 || state.decks[1].length != 26) {
        return false;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (state.knownCounts[rank] != kCardLimits[rank]) {
            return false;
        }
    }
    return true;
}

bool better_state(const SearchState& lhs, const SearchState& rhs) {
    if (lhs.score != rhs.score) {
        return lhs.score > rhs.score;
    }
    const int lhsKnown = lhs.decks[0].length + lhs.decks[1].length;
    const int rhsKnown = rhs.decks[0].length + rhs.decks[1].length;
    if (lhsKnown != rhsKnown) {
        return lhsKnown > rhsKnown;
    }
    return core_compare(lhs, rhs) < 0;
}

DeviceContext make_device_context(const std::vector<RelativeModule>& modules, const int hashSlots) {
    DeviceContext context{};
    context.moduleCount = static_cast<int>(modules.size());
    context.hashSlots = hashSlots;

    CUDA_CHECK(cudaMemcpyToSymbol(dCardLimits, kCardLimits.data(), kCardLimits.size() * sizeof(std::uint8_t)));
    CUDA_CHECK(cudaMalloc(&context.modules, modules.size() * sizeof(RelativeModule)));
    CUDA_CHECK(cudaMemcpy(context.modules, modules.data(), modules.size() * sizeof(RelativeModule), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&context.states, sizeof(SearchState)));
    CUDA_CHECK(cudaMalloc(&context.results, modules.size() * sizeof(KernelResult)));
    CUDA_CHECK(cudaMalloc(&context.visitedLo, hashSlots * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&context.visitedHi, hashSlots * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(context.visitedLo, 0xff, hashSlots * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(context.visitedHi, 0xff, hashSlots * sizeof(unsigned long long)));
    return context;
}

void release_device_context(DeviceContext& context) {
    cudaFree(context.modules);
    cudaFree(context.states);
    cudaFree(context.results);
    cudaFree(context.visitedLo);
    cudaFree(context.visitedHi);
    context = {};
}

std::vector<KernelResult> get_predecessors(const DeviceContext& context, const SearchState& state,
                                           const PickupOrder pickupOrder) {
    CUDA_CHECK(cudaMemcpy(context.states, &state, sizeof(SearchState), cudaMemcpyHostToDevice));
    const int threads = 128;
    const int blocks = (context.moduleCount + threads - 1) / threads;
    expand_predecessors_kernel<<<blocks, threads>>>(context.states, 1, context.modules, context.moduleCount,
                                                    context.visitedLo, context.visitedHi, context.hashSlots,
                                                    static_cast<std::uint8_t>(pickupOrder), context.results);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<KernelResult> results(context.moduleCount);
    CUDA_CHECK(cudaMemcpy(results.data(), context.results, results.size() * sizeof(KernelResult), cudaMemcpyDeviceToHost));
    return results;
}

GpuCapacity query_gpu_capacity(const int scanBatchSize) {
    GpuCapacity capacity{};
    CUDA_CHECK(cudaMemGetInfo(&capacity.freeBytes, &capacity.totalBytes));
    capacity.batchBytes = static_cast<std::size_t>(scanBatchSize) * sizeof(CombinationResult);
    capacity.maxResultSlots = sizeof(CombinationResult) > 0 ? capacity.freeBytes / sizeof(CombinationResult) : 0;
    capacity.freePercent = capacity.totalBytes > 0
                               ? (100.0 * static_cast<double>(capacity.freeBytes) /
                                  static_cast<double>(capacity.totalBytes))
                               : 0.0;
    capacity.batchMultiplier = capacity.batchBytes > 0
                                   ? static_cast<double>(capacity.freeBytes) / static_cast<double>(capacity.batchBytes)
                                   : 0.0;
    return capacity;
}

__global__ void scan_combinations_kernel(const RelativeModule* modules, const int moduleCount,
                                         const unsigned long long firstCombinationId, const int combinationCount,
                                         const int trajectoryCap, const int moduleRetries,
                                         const unsigned long long baseSeed, const std::uint8_t pickupOrder,
                                         CombinationResult* outResults) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= combinationCount) {
        return;
    }

    CombinationResult result{};
    result.combinationId = firstCombinationId + static_cast<unsigned long long>(index);
    result.combinationSeed = mix64(baseSeed ^ (result.combinationId * 0x9e3779b97f4a7c15ULL));
    result.finalState = build_terminal_sink();

    unsigned long long history[kMaxScanHistory] = {0};
    int historyCount = 0;
    history[historyCount++] = collapse_hash(hash_state_core(result.finalState));

    for (int step = 0; step < trajectoryCap; ++step) {
        const Hash128 stateHash = hash_state_core(result.finalState);
        bool advanced = false;
        SearchState nextState{};
        int chosenModuleIndex = -1;
        for (int attempt = 0; attempt < moduleRetries; ++attempt) {
            ++result.steps;
            const unsigned long long choiceHash =
                mix64(result.combinationSeed ^ stateHash.lo ^
                      (stateHash.hi + static_cast<unsigned long long>(attempt) * 0x94d049bb133111ebULL));
            const int moduleIndex = static_cast<int>(choiceHash % static_cast<unsigned long long>(moduleCount));
            if (build_predecessor(result.finalState, modules[moduleIndex], dCardLimits,
                                  static_cast<PickupOrder>(pickupOrder), &nextState)) {
                advanced = true;
                chosenModuleIndex = moduleIndex;
                ++result.tricks;
                break;
            }
        }
        if (!advanced) {
            result.stopReason = kDeadEnd;
            break;
        }

        if (result.storedTraceLength < kStoredTraceLimit) {
            result.moduleTrace[result.storedTraceLength++] = static_cast<std::uint32_t>(chosenModuleIndex);
        } else {
            result.traceTruncated = 1;
        }

        ++result.steps;
        result.finalState = nextState;
        const unsigned long long collapsed = collapse_hash(hash_state_core(result.finalState));
        bool looped = false;
        for (int seenIndex = 0; seenIndex < historyCount; ++seenIndex) {
            if (history[seenIndex] == collapsed) {
                looped = true;
                break;
            }
        }
        if (looped) {
            result.stopReason = kLoop;
            break;
        }
        if (historyCount < kMaxScanHistory) {
            history[historyCount++] = collapsed;
        }
        result.stopReason = kCap;
    }

    outResults[index] = result;
}

float coupling_weight(const RelativeModule& lhs, const RelativeModule& rhs) {
    const int lhsSwing = static_cast<int>(lhs.playedCounts[1]) - static_cast<int>(lhs.playedCounts[0]);
    const int rhsSwing = static_cast<int>(rhs.playedCounts[1]) - static_cast<int>(rhs.playedCounts[0]);
    int pressure = 0;
    for (int rank = 0; rank < kRankCount; ++rank) {
        const int combined = static_cast<int>(lhs.rankCounts[rank]) + static_cast<int>(rhs.rankCounts[rank]);
        const int softLimit = std::max(1, static_cast<int>(kCardLimits[rank]) / 2);
        pressure += std::max(0, combined - softLimit);
    }
    const float balanceTerm = 1.0f / (1.0f + static_cast<float>(iabs(lhsSwing + rhsSwing)));
    const float pressureTerm = 1.0f / (1.0f + static_cast<float>(pressure));
    const float handoffTerm = lhs.winnerRelative == rhs.winnerRelative ? 1.1f : 0.95f;
    return balanceTerm * pressureTerm * handoffTerm;
}

const char* stop_reason_label(const std::uint8_t stopReason) {
    switch (stopReason) {
    case kDeadEnd:
        return "dead-end";
    case kLoop:
        return "loop";
    case kCap:
        return "cap";
    default:
        return "unknown";
    }
}

bool better_combination_result(const CombinationResult& lhs, const CombinationResult& rhs) {
    if (lhs.tricks != rhs.tricks) {
        return lhs.tricks > rhs.tricks;
    }
    if (lhs.steps != rhs.steps) {
        return lhs.steps > rhs.steps;
    }
    if (lhs.stopReason != rhs.stopReason) {
        return lhs.stopReason > rhs.stopReason;
    }
    return lhs.combinationId < rhs.combinationId;
}

void consider_top_result(std::vector<CombinationResult>& topResults, const CombinationResult& candidate,
                         const int topK) {
    topResults.push_back(candidate);
    std::sort(topResults.begin(), topResults.end(), [](const CombinationResult& lhs, const CombinationResult& rhs) {
        return better_combination_result(lhs, rhs);
    });
    if (static_cast<int>(topResults.size()) > topK) {
        topResults.resize(topK);
    }
}

ScanSummary run_combination_scan(const DeviceContext& device, const Options& options) {
    ScanSummary summary{};
    summary.pickupOrder = options.pickupOrder;
    summary.topResults.reserve(options.scanTopK);
    summary.capacity = query_gpu_capacity(options.scanBatchSize);

    const auto startedAt = std::chrono::steady_clock::now();

    CombinationResult* deviceResults = nullptr;
    CUDA_CHECK(cudaMalloc(&deviceResults, static_cast<std::size_t>(options.scanBatchSize) * sizeof(CombinationResult)));
    std::vector<CombinationResult> hostResults(options.scanBatchSize);

    for (unsigned long long firstId = 0; firstId < options.combinationScanCount; firstId += options.scanBatchSize) {
        const int batchCount = static_cast<int>(std::min<unsigned long long>(
            static_cast<unsigned long long>(options.scanBatchSize), options.combinationScanCount - firstId));
        const int threads = 128;
        const int blocks = (batchCount + threads - 1) / threads;
        scan_combinations_kernel<<<blocks, threads>>>(device.modules, device.moduleCount, firstId, batchCount,
                                                      options.scanTrajectoryCap, options.scanModuleRetries,
                                                      options.combinationSeed,
                                                      static_cast<std::uint8_t>(options.pickupOrder), deviceResults);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hostResults.data(), deviceResults, static_cast<std::size_t>(batchCount) * sizeof(CombinationResult),
                              cudaMemcpyDeviceToHost));

        for (int index = 0; index < batchCount; ++index) {
            const CombinationResult& result = hostResults[index];
            ++summary.tested;
            summary.infinite += result.stopReason == kLoop ? 1ULL : 0ULL;
            summary.totalSteps += result.steps;
            summary.totalTricks += result.tricks;
            consider_top_result(summary.topResults, result, options.scanTopK);
        }
    }

    CUDA_CHECK(cudaFree(deviceResults));
    const auto finishedAt = std::chrono::steady_clock::now();
    summary.scanElapsedSeconds = std::chrono::duration<double>(finishedAt - startedAt).count();
    summary.combinationsPerSecond = summary.scanElapsedSeconds > 0.0
                                        ? static_cast<double>(summary.tested) / summary.scanElapsedSeconds
                                        : 0.0;
    return summary;
}

std::vector<float> run_eigen_demo(const std::vector<RelativeModule>& modules, const int iterations) {
    const int dimension = static_cast<int>(modules.size());
    std::vector<float> matrix(static_cast<std::size_t>(dimension) * dimension, 0.0f);
    for (int row = 0; row < dimension; ++row) {
        float rowSum = 0.0f;
        for (int col = 0; col < dimension; ++col) {
            const float weight = coupling_weight(modules[row], modules[col]);
            matrix[static_cast<std::size_t>(row) * dimension + col] = weight;
            rowSum += weight;
        }
        if (rowSum > 0.0f) {
            for (int col = 0; col < dimension; ++col) {
                matrix[static_cast<std::size_t>(row) * dimension + col] /= rowSum;
            }
        }
    }

    float* deviceMatrix = nullptr;
    float* deviceInput = nullptr;
    float* deviceOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&deviceMatrix, matrix.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&deviceInput, dimension * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&deviceOutput, dimension * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(deviceMatrix, matrix.data(), matrix.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> vector(dimension, 1.0f / static_cast<float>(dimension));
    std::vector<float> scratch(dimension, 0.0f);
    CUDA_CHECK(cudaMemcpy(deviceInput, vector.data(), vector.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 128;
    const int blocks = (dimension + threads - 1) / threads;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        matvec_kernel<<<blocks, threads>>>(deviceMatrix, deviceInput, deviceOutput, dimension);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(scratch.data(), deviceOutput, scratch.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float norm = 0.0f;
        for (const float value : scratch) {
            norm += value;
        }
        if (norm == 0.0f) {
            break;
        }
        for (float& value : scratch) {
            value /= norm;
        }
        CUDA_CHECK(cudaMemcpy(deviceInput, scratch.data(), scratch.size() * sizeof(float), cudaMemcpyHostToDevice));
        vector = scratch;
    }

    cudaFree(deviceMatrix);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
    return vector;
}

std::uint8_t next_leader_after_module(const std::uint8_t currentLeader, const RelativeModule& module) {
    return static_cast<std::uint8_t>(currentLeader ^ module.winnerRelative);
}

int net_swing_after_module(const std::uint8_t currentLeader, const RelativeModule& module) {
    const std::uint8_t absoluteWinner = next_leader_after_module(currentLeader, module);
    const int transfer = static_cast<int>(module.playedCounts[module.winnerRelative ^ 1U]);
    return absoluteWinner == 0 ? transfer : -transfer;
}

const char* pickup_order_name(const PickupOrder order) {
    switch (order) {
        case kPickupReverseOrder:
            return "reverse";
        case kPickupPlayOrder:
        default:
            return "play";
    }
}

double cycle_candidate_score(const CycleCandidate& candidate, const Options* options = nullptr);

void clear_cycle_inventory(CycleCandidate* candidate) {
    for (int rank = 0; rank < kRankCount; ++rank) {
        candidate->rankCounts[rank] = 0;
    }
    candidate->playerTotals[0] = 0;
    candidate->playerTotals[1] = 0;
}

void accumulate_cycle_inventory(CycleCandidate* candidate, const std::uint8_t leader,
                                const RelativeModule& module) {
    for (int cardIndex = 0; cardIndex < module.length; ++cardIndex) {
        const std::uint8_t owner = static_cast<std::uint8_t>(leader ^ module.owners[cardIndex]);
        const std::uint8_t rank = module.ranks[cardIndex];
        ++candidate->rankCounts[rank];
        ++candidate->playerTotals[owner];
    }
}

void rebuild_cycle_inventory(CycleCandidate* candidate, const std::vector<RelativeModule>& modules) {
    clear_cycle_inventory(candidate);
    std::uint8_t leader = candidate->startLeader;
    for (const std::uint32_t moduleIndex : candidate->moduleIndices) {
        accumulate_cycle_inventory(candidate, leader, modules[moduleIndex]);
        leader = next_leader_after_module(leader, modules[moduleIndex]);
    }
}

int cycle_total_touched_cards(const CycleCandidate& candidate) {
    return candidate.playerTotals[0] + candidate.playerTotals[1];
}

int cycle_rank_overflow(const CycleCandidate& candidate) {
    int overflow = 0;
    for (int rank = 0; rank < kRankCount; ++rank) {
        overflow += std::max(0, candidate.rankCounts[rank] - static_cast<int>(kCardLimits[rank]));
    }
    return overflow;
}

int cycle_player_overflow(const CycleCandidate& candidate) {
    return std::max(0, candidate.playerTotals[0] - 26) + std::max(0, candidate.playerTotals[1] - 26);
}

std::string cycle_candidate_key(const CycleCandidate& candidate) {
    std::string key;
    key.reserve(candidate.moduleIndices.size() * 12 + 4);
    key.push_back(static_cast<char>('0' + candidate.startLeader));
    key.push_back('|');
    for (const std::uint32_t moduleIndex : candidate.moduleIndices) {
        key.append(std::to_string(moduleIndex));
        key.push_back(',');
    }
    return key;
}

PartialCycleSignature partial_cycle_signature(const CycleCandidate& candidate) {
    PartialCycleSignature signature{};
    signature.lastModuleIndex = candidate.moduleIndices.empty() ? -1 : static_cast<int>(candidate.moduleIndices.back());
    signature.netSwing = candidate.netSwing;
    signature.nextLeader = candidate.nextLeader;
    for (int rank = 0; rank < kRankCount; ++rank) {
        signature.rankCounts[rank] = candidate.rankCounts[rank];
    }
    signature.playerTotals[0] = candidate.playerTotals[0];
    signature.playerTotals[1] = candidate.playerTotals[1];
    return signature;
}

std::vector<std::uint8_t> cycle_leader_prefix(const std::vector<std::uint32_t>& moduleIndices,
                                              const std::uint8_t startLeader,
                                              const std::vector<RelativeModule>& modules) {
    std::vector<std::uint8_t> leaders(moduleIndices.size() + 1, startLeader);
    for (std::size_t index = 0; index < moduleIndices.size(); ++index) {
        leaders[index + 1] = next_leader_after_module(leaders[index], modules[moduleIndices[index]]);
    }
    return leaders;
}

std::int32_t cycle_net_swing(const std::vector<std::uint32_t>& moduleIndices, const std::uint8_t startLeader,
                             const std::vector<RelativeModule>& modules) {
    std::uint8_t leader = startLeader;
    std::int32_t swing = 0;
    for (const std::uint32_t moduleIndex : moduleIndices) {
        swing += net_swing_after_module(leader, modules[moduleIndex]);
        leader = next_leader_after_module(leader, modules[moduleIndex]);
    }
    return swing;
}

double cycle_coupling_score(const std::vector<std::uint32_t>& moduleIndices, const std::vector<RelativeModule>& modules) {
    if (moduleIndices.empty()) {
        return 0.0;
    }
    double score = 0.0;
    for (std::size_t index = 1; index < moduleIndices.size(); ++index) {
        score += coupling_weight(modules[moduleIndices[index - 1]], modules[moduleIndices[index]]);
    }
    if (moduleIndices.size() > 1) {
        score += coupling_weight(modules[moduleIndices.back()], modules[moduleIndices.front()]);
    }
    return score;
}

bool cycle_period_repeats(const std::vector<std::uint32_t>& moduleIndices, const int period) {
    if (period <= 0 || moduleIndices.size() % static_cast<std::size_t>(period) != 0) {
        return false;
    }
    for (std::size_t index = 0; index < moduleIndices.size(); ++index) {
        if (moduleIndices[index] != moduleIndices[index % static_cast<std::size_t>(period)]) {
            return false;
        }
    }
    return true;
}

std::vector<std::uint32_t> rotate_cycle_sequence(const std::vector<std::uint32_t>& moduleIndices, const int offset) {
    std::vector<std::uint32_t> rotated;
    rotated.reserve(moduleIndices.size());
    for (std::size_t index = 0; index < moduleIndices.size(); ++index) {
        rotated.push_back(moduleIndices[(static_cast<std::size_t>(offset) + index) % moduleIndices.size()]);
    }
    return rotated;
}

CycleCandidate normalize_closed_cycle_candidate(const CycleCandidate& candidate,
                                                const std::vector<RelativeModule>& modules,
                                                const Options* options = nullptr) {
    CycleCandidate normalized = candidate;
    if (candidate.moduleIndices.empty()) {
        normalized.primitivePeriod = 0;
        return normalized;
    }

    int primitivePeriod = static_cast<int>(candidate.moduleIndices.size());
    for (int period = 1; period <= primitivePeriod; ++period) {
        if (!cycle_period_repeats(candidate.moduleIndices, period)) {
            continue;
        }
        const std::vector<std::uint32_t> prefix(candidate.moduleIndices.begin(), candidate.moduleIndices.begin() + period);
        const std::vector<std::uint8_t> leaders = cycle_leader_prefix(prefix, candidate.startLeader, modules);
        if (leaders.back() == candidate.startLeader && cycle_net_swing(prefix, candidate.startLeader, modules) == 0) {
            primitivePeriod = period;
            break;
        }
    }

    std::vector<std::uint32_t> primitive(candidate.moduleIndices.begin(),
                                         candidate.moduleIndices.begin() + primitivePeriod);
    std::vector<std::uint32_t> bestRotation = primitive;
    for (int offset = 1; offset < primitivePeriod; ++offset) {
        std::vector<std::uint32_t> rotated = rotate_cycle_sequence(primitive, offset);
        if (rotated < bestRotation) {
            bestRotation = std::move(rotated);
        }
    }

    normalized.moduleIndices = std::move(bestRotation);
    // Closed relative module cycles are valid under either absolute player labeling.
    // Canonicalize to P1 start so player-swap mirror cycles collapse into one key.
    normalized.startLeader = 0;
    normalized.nextLeader = 0;
    normalized.primitivePeriod = static_cast<std::uint16_t>(normalized.moduleIndices.size());
    normalized.netSwing = cycle_net_swing(normalized.moduleIndices, normalized.startLeader, modules);
    rebuild_cycle_inventory(&normalized, modules);
    normalized.couplingScore = cycle_coupling_score(normalized.moduleIndices, modules);
    normalized.score = cycle_candidate_score(normalized, options);
    return normalized;
}

CycleInventoryProfile analyze_cycle_inventory(const CycleCandidate& candidate,
                                             const std::vector<RelativeModule>& modules) {
    CycleInventoryProfile profile{};
    std::uint8_t leader = candidate.startLeader;
    for (const std::uint32_t moduleIndex : candidate.moduleIndices) {
        const RelativeModule& module = modules[moduleIndex];
        for (int cardIndex = 0; cardIndex < module.length; ++cardIndex) {
            const std::uint8_t absoluteOwner = static_cast<std::uint8_t>(leader ^ module.owners[cardIndex]);
            const std::uint8_t rank = module.ranks[cardIndex];
            ++profile.rankCounts[rank];
            ++profile.playerRankCounts[absoluteOwner][rank];
            ++profile.playerTotals[absoluteOwner];
        }
        leader = next_leader_after_module(leader, module);
    }

    profile.valid = leader == candidate.startLeader && candidate.netSwing == 0;
    for (int rank = 0; rank < kRankCount && profile.valid; ++rank) {
        profile.valid = profile.rankCounts[rank] <= static_cast<int>(kCardLimits[rank]);
    }
    for (int player = 0; player < 2 && profile.valid; ++player) {
        profile.valid = profile.playerTotals[player] <= 26;
    }
    return profile;
}

struct UnionFind {
    std::vector<int> parent;
    std::vector<int> rank;

    explicit UnionFind(const int size) : parent(size), rank(size, 0) {
        for (int index = 0; index < size; ++index) {
            parent[index] = index;
        }
    }

    int find(const int value) {
        if (parent[value] != value) {
            parent[value] = find(parent[value]);
        }
        return parent[value];
    }

    void unite(const int lhs, const int rhs) {
        int leftRoot = find(lhs);
        int rightRoot = find(rhs);
        if (leftRoot == rightRoot) {
            return;
        }
        if (rank[leftRoot] < rank[rightRoot]) {
            std::swap(leftRoot, rightRoot);
        }
        parent[rightRoot] = leftRoot;
        if (rank[leftRoot] == rank[rightRoot]) {
            ++rank[leftRoot];
        }
    }
};

template <typename ValueT>
void append_pile_to_bottom(std::deque<ValueT> decks[2], const std::vector<ValueT>& pile, const std::uint8_t winner,
                           const PickupOrder pickupOrder) {
    if (pickupOrder == kPickupReverseOrder) {
        for (auto iterator = pile.rbegin(); iterator != pile.rend(); ++iterator) {
            decks[winner].push_back(*iterator);
        }
        return;
    }
    for (const ValueT& value : pile) {
        decks[winner].push_back(value);
    }
}

bool apply_module_to_exact_decks(std::deque<std::uint8_t> decks[2], std::uint8_t* leader,
                                 const RelativeModule& module, const PickupOrder pickupOrder) {
    std::vector<std::uint8_t> pile;
    pile.reserve(module.length);
    const std::uint8_t trickLeader = *leader;
    for (int index = 0; index < module.length; ++index) {
        const std::uint8_t owner = static_cast<std::uint8_t>(trickLeader ^ module.owners[index]);
        if (decks[owner].empty()) {
            return false;
        }
        const std::uint8_t card = decks[owner].front();
        decks[owner].pop_front();
        if (card != module.ranks[index]) {
            return false;
        }
        pile.push_back(card);
    }
    const std::uint8_t winner = static_cast<std::uint8_t>(trickLeader ^ module.winnerRelative);
    append_pile_to_bottom(decks, pile, winner, pickupOrder);
    *leader = winner;
    return true;
}

bool simulate_cycle_exact_periods(const CycleCandidate& candidate, const std::vector<RelativeModule>& modules,
                                  const std::vector<std::uint8_t> fullDecks[2], const int periodMultiplier,
                                  const PickupOrder pickupOrder) {
    std::deque<std::uint8_t> decks[2] = {
        std::deque<std::uint8_t>(fullDecks[0].begin(), fullDecks[0].end()),
        std::deque<std::uint8_t>(fullDecks[1].begin(), fullDecks[1].end()),
    };
    std::uint8_t leader = candidate.startLeader;
    for (int repeat = 0; repeat < periodMultiplier; ++repeat) {
        for (const std::uint32_t moduleIndex : candidate.moduleIndices) {
            if (moduleIndex >= modules.size() ||
                !apply_module_to_exact_decks(decks, &leader, modules[moduleIndex], pickupOrder)) {
                return false;
            }
        }
    }
    return leader == candidate.startLeader && std::vector<std::uint8_t>(decks[0].begin(), decks[0].end()) == fullDecks[0] &&
           std::vector<std::uint8_t>(decks[1].begin(), decks[1].end()) == fullDecks[1];
}

struct FullDeckFeasibilityProbe {
    bool rankConflict = false;
    bool deckUnderflow = false;
    bool periodOneRootRankConflict = false;
    int distinctTouched[2] = {0, 0};
    int totalDistinctTouched = 0;
    int retouchedCards = 0;
    int balanceGap = 0;
    int periodOneConflictingRootSize = 0;
    std::vector<int> periodOneRootMemberTokens;
    std::vector<unsigned long long> periodOneClosureSlotPairs;
};

unsigned long long encode_full_deck_closure_slot_pair(const int slotToken, const int mappedToken) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(slotToken)) << 32U) |
           static_cast<unsigned long long>(static_cast<unsigned int>(mappedToken));
}

template <std::size_t N>
bool full_deck_cycle_sequence_available(const std::array<std::uint32_t, N>& moduleIndices,
                                        const std::vector<RelativeModule>& modules) {
    for (const std::uint32_t moduleIndex : moduleIndices) {
        if (moduleIndex >= modules.size()) {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
CycleCandidate make_full_deck_cycle_candidate(const std::array<std::uint32_t, N>& moduleIndices,
                                              const std::vector<RelativeModule>& modules) {
    CycleCandidate candidate{};
    candidate.moduleIndices.assign(moduleIndices.begin(), moduleIndices.end());
    candidate.startLeader = 0;
    candidate.nextLeader = 0;
    return normalize_closed_cycle_candidate(candidate, modules, nullptr);
}

const std::array<std::uint32_t, 6>& known_bad_full_deck_cycle_sequence() {
    static constexpr std::array<std::uint32_t, 6> kKnownBadFamily = {16U, 1065U, 2583U, 1201U, 211U, 25U};
    return kKnownBadFamily;
}

const std::array<std::uint32_t, 6>& known_bad_full_deck_two_trick_swap_sequence_one() {
    static constexpr std::array<std::uint32_t, 6> kKnownBadFamily = {21U, 231U, 25U, 1077U, 3810U, 211U};
    return kKnownBadFamily;
}

const std::array<std::uint32_t, 6>& known_bad_full_deck_two_trick_swap_sequence_two() {
    static constexpr std::array<std::uint32_t, 6> kKnownBadFamily = {25U, 211U, 25U, 1077U, 3810U, 211U};
    return kKnownBadFamily;
}

bool known_bad_full_deck_cycle_available(const std::vector<RelativeModule>& modules) {
    return full_deck_cycle_sequence_available(known_bad_full_deck_cycle_sequence(), modules);
}

CycleCandidate make_known_bad_full_deck_cycle_candidate(const std::vector<RelativeModule>& modules) {
    return make_full_deck_cycle_candidate(known_bad_full_deck_cycle_sequence(), modules);
}

bool candidate_contains_known_bad_full_deck_family(const CycleCandidate& candidate) {
    const auto& kKnownBadFamily = known_bad_full_deck_cycle_sequence();
    if (candidate.moduleIndices.size() < kKnownBadFamily.size()) {
        return false;
    }
    for (std::size_t start = 0; start + kKnownBadFamily.size() <= candidate.moduleIndices.size(); ++start) {
        for (std::size_t rotation = 0; rotation < kKnownBadFamily.size(); ++rotation) {
            bool matches = true;
            for (std::size_t index = 0; index < kKnownBadFamily.size(); ++index) {
                if (candidate.moduleIndices[start + index] !=
                    kKnownBadFamily[(rotation + index) % kKnownBadFamily.size()]) {
                    matches = false;
                    break;
                }
            }
            if (matches) {
                return true;
            }
        }
    }
    return false;
}

bool full_deck_probe_matches_known_bad_structure(const FullDeckFeasibilityProbe& probe,
                                                 const FullDeckFeasibilityProbe& knownBadProbe) {
    return probe.periodOneRootRankConflict && knownBadProbe.periodOneRootRankConflict &&
           probe.periodOneRootMemberTokens == knownBadProbe.periodOneRootMemberTokens &&
           probe.periodOneClosureSlotPairs == knownBadProbe.periodOneClosureSlotPairs;
}

FullDeckFeasibilityProbe probe_partial_full_deck_feasibility(const CycleCandidate& candidate,
                                                             const std::vector<RelativeModule>& modules,
                                                             const PickupOrder pickupOrder) {
    constexpr int totalTokens = 52;
    constexpr int playerDeckSize = 26;

    FullDeckFeasibilityProbe probe{};
    std::deque<int> tokenDecks[2];
    std::array<int, totalTokens> tokenRanks{};
    std::array<bool, totalTokens> tokenTouched{};
    tokenRanks.fill(-1);
    for (int player = 0; player < 2; ++player) {
        const int offset = player * playerDeckSize;
        for (int index = 0; index < playerDeckSize; ++index) {
            tokenDecks[player].push_back(offset + index);
        }
    }

    std::uint8_t leader = candidate.startLeader;
    for (const std::uint32_t moduleIndex : candidate.moduleIndices) {
        if (moduleIndex >= modules.size()) {
            probe.deckUnderflow = true;
            return probe;
        }
        const RelativeModule& module = modules[moduleIndex];
        std::vector<int> pile;
        pile.reserve(module.length);
        const std::uint8_t trickLeader = leader;
        for (int cardIndex = 0; cardIndex < module.length; ++cardIndex) {
            const std::uint8_t owner = static_cast<std::uint8_t>(trickLeader ^ module.owners[cardIndex]);
            if (tokenDecks[owner].empty()) {
                probe.deckUnderflow = true;
                return probe;
            }
            const int token = tokenDecks[owner].front();
            tokenDecks[owner].pop_front();
            if (tokenTouched[token]) {
                ++probe.retouchedCards;
                if (tokenRanks[token] != static_cast<int>(module.ranks[cardIndex])) {
                    probe.rankConflict = true;
                    return probe;
                }
            } else {
                tokenTouched[token] = true;
                tokenRanks[token] = static_cast<int>(module.ranks[cardIndex]);
                ++probe.totalDistinctTouched;
                ++probe.distinctTouched[token / playerDeckSize];
            }
            pile.push_back(token);
        }
        const std::uint8_t winner = static_cast<std::uint8_t>(trickLeader ^ module.winnerRelative);
        append_pile_to_bottom(tokenDecks, pile, winner, pickupOrder);
        leader = winner;
    }

    probe.balanceGap = iabs(static_cast<int>(tokenDecks[0].size()) - playerDeckSize) +
                       iabs(static_cast<int>(tokenDecks[1].size()) - playerDeckSize);
    if (leader != candidate.startLeader || static_cast<int>(tokenDecks[0].size()) != playerDeckSize ||
        static_cast<int>(tokenDecks[1].size()) != playerDeckSize) {
        return probe;
    }

    UnionFind dsu(totalTokens);
    std::array<int, totalTokens> rootAssignedRanks{};
    rootAssignedRanks.fill(-1);
    for (int token = 0; token < totalTokens; ++token) {
        if (tokenRanks[token] >= 0) {
            rootAssignedRanks[token] = tokenRanks[token];
        }
    }
    for (int player = 0; player < 2; ++player) {
        const int offset = player * playerDeckSize;
        for (int index = 0; index < playerDeckSize; ++index) {
            const int slotToken = offset + index;
            const int mappedToken = tokenDecks[player][index];
            const int leftRoot = dsu.find(slotToken);
            const int rightRoot = dsu.find(mappedToken);
            if (leftRoot == rightRoot) {
                continue;
            }
            if (rootAssignedRanks[leftRoot] >= 0 && rootAssignedRanks[rightRoot] >= 0 &&
                rootAssignedRanks[leftRoot] != rootAssignedRanks[rightRoot]) {
                probe.periodOneClosureSlotPairs.push_back(
                    encode_full_deck_closure_slot_pair(slotToken, mappedToken));
            }
            dsu.unite(slotToken, mappedToken);
            const int mergedRoot = dsu.find(slotToken);
            const int absorbedRoot = mergedRoot == leftRoot ? rightRoot : leftRoot;
            if (rootAssignedRanks[mergedRoot] == -1) {
                rootAssignedRanks[mergedRoot] = rootAssignedRanks[absorbedRoot];
            }
        }
    }

    std::array<int, totalTokens> rootSizes{};
    std::array<int, totalTokens> rootRanks{};
    rootRanks.fill(-1);
    for (int token = 0; token < totalTokens; ++token) {
        ++rootSizes[dsu.find(token)];
    }
    for (int token = 0; token < totalTokens; ++token) {
        if (tokenRanks[token] < 0) {
            continue;
        }
        const int root = dsu.find(token);
        if (rootRanks[root] == -1) {
            rootRanks[root] = tokenRanks[token];
            continue;
        }
        if (rootRanks[root] != tokenRanks[token]) {
            probe.periodOneRootRankConflict = true;
            probe.periodOneConflictingRootSize = rootSizes[root];
            for (int sampleToken = 0; sampleToken < totalTokens; ++sampleToken) {
                if (dsu.find(sampleToken) == root) {
                    probe.periodOneRootMemberTokens.push_back(sampleToken);
                }
            }
            std::sort(probe.periodOneClosureSlotPairs.begin(), probe.periodOneClosureSlotPairs.end());
            probe.periodOneClosureSlotPairs.erase(
                std::unique(probe.periodOneClosureSlotPairs.begin(), probe.periodOneClosureSlotPairs.end()),
                probe.periodOneClosureSlotPairs.end());
            return probe;
        }
    }
    return probe;
}

double partial_full_deck_feasibility_bonus(const CycleCandidate& candidate,
                                           const FullDeckFeasibilityProbe& probe) {
    const int minPlayerTotal = std::min(candidate.playerTotals[0], candidate.playerTotals[1]);
    if (minPlayerTotal < 12) {
        return 0.0;
    }

    if (probe.deckUnderflow || probe.rankConflict) {
        return -4000.0;
    }

    const int minDistinctTouched = std::min(probe.distinctTouched[0], probe.distinctTouched[1]);
    const double fullnessScale = std::clamp(static_cast<double>(minPlayerTotal - 12) / 14.0, 0.0, 1.0);
    const double balanceScale =
        std::clamp(1.0 - static_cast<double>(iabs(candidate.playerTotals[0] - candidate.playerTotals[1])) / 26.0,
                   0.0, 1.0);
    double bonus = 0.0;
    bonus += static_cast<double>(probe.totalDistinctTouched) * 10.0;
    bonus += static_cast<double>(minDistinctTouched) * 18.0;
    bonus -= static_cast<double>(probe.retouchedCards) * 14.0;
    bonus -= static_cast<double>(probe.balanceGap) * 12.0;
    if (probe.periodOneRootRankConflict) {
        bonus -= 180.0 + static_cast<double>(probe.periodOneConflictingRootSize) * 16.0;
    }
    if (candidate_contains_known_bad_full_deck_family(candidate)) {
        bonus -= 1800.0;
    }
    return bonus * (0.25 + 0.75 * fullnessScale * balanceScale);
}

double partial_full_deck_feasibility_bonus(const CycleCandidate& candidate,
                                           const std::vector<RelativeModule>& modules,
                                           const PickupOrder pickupOrder) {
    const FullDeckFeasibilityProbe probe = probe_partial_full_deck_feasibility(candidate, modules, pickupOrder);
    return partial_full_deck_feasibility_bonus(candidate, probe);
}

int full_deck_sketch_failure_stage(const FullDeckSketchFailureReason reason) {
    switch (reason) {
    case kSketchNotAttempted:
        return 0;
    case kSketchInventoryInvalid:
        return 1;
    case kSketchTokenDeckUnderflow:
    case kSketchTokenRankConflict:
        return 2;
    case kSketchLeaderMismatch:
        return 3;
    case kSketchRootRankConflict:
        return 4;
    case kSketchRankCountOverflow:
        return 5;
    case kSketchRootAssignmentFailed:
        return 6;
    case kSketchMaterializationFailed:
        return 7;
    case kSketchExactReplayMismatch:
        return 8;
    default:
        return 0;
    }
}

void maybe_record_full_deck_sketch_failure(FullDeckSketchDiagnostic* best,
                                           const FullDeckSketchDiagnostic& candidate) {
    if (best == nullptr) {
        return;
    }
    const int currentStage = full_deck_sketch_failure_stage(best->reason);
    const int candidateStage = full_deck_sketch_failure_stage(candidate.reason);
    if (candidateStage > currentStage ||
        (candidateStage == currentStage && candidate.periodMultiplier > best->periodMultiplier)) {
        *best = candidate;
    }
}

const char* full_deck_sketch_failure_label(const FullDeckSketchFailureReason reason) {
    switch (reason) {
    case kSketchInventoryInvalid:
        return "inventory-invalid";
    case kSketchTokenDeckUnderflow:
        return "token-deck-underflow";
    case kSketchTokenRankConflict:
        return "token-rank-conflict";
    case kSketchLeaderMismatch:
        return "period-not-closed";
    case kSketchRootRankConflict:
        return "root-rank-conflict";
    case kSketchRankCountOverflow:
        return "rank-count-overflow";
    case kSketchRootAssignmentFailed:
        return "root-assignment-failed";
    case kSketchMaterializationFailed:
        return "materialization-failed";
    case kSketchExactReplayMismatch:
        return "exact-replay-mismatch";
    case kSketchNotAttempted:
    default:
        return "not-attempted";
    }
}

std::string full_deck_sketch_token_label(const int token) {
    if (token < 0) {
        return "?";
    }
    std::ostringstream stream;
    stream << 'P' << ((token / 26) + 1) << '[' << ((token % 26) + 1) << ']';
    return stream.str();
}

std::string full_deck_sketch_origin_label(const int repeatIndex, const int moduleIndex, const int cardIndex) {
    if (repeatIndex < 0 || moduleIndex < 0 || cardIndex < 0) {
        return "unassigned";
    }
    std::ostringstream stream;
    stream << 'r' << (repeatIndex + 1) << ":m" << (moduleIndex + 1) << ":c" << (cardIndex + 1);
    return stream.str();
}

std::string full_deck_sketch_root_members_detail(const FullDeckSketchDiagnostic& diagnostic) {
    std::ostringstream stream;
    for (std::size_t index = 0; index < diagnostic.rootMemberTokens.size(); ++index) {
        if (index > 0) {
            stream << ", ";
        }
        stream << full_deck_sketch_token_label(diagnostic.rootMemberTokens[index]) << '=';
        const int rank = diagnostic.rootMemberRanks[index];
        if (rank >= 0) {
            stream << rank_symbol(static_cast<std::uint8_t>(rank));
        } else {
            stream << '?';
        }
        const int repeatIndex = diagnostic.rootMemberRepeatIndices[index];
        const int moduleIndex = diagnostic.rootMemberModuleIndices[index];
        const int cardIndex = diagnostic.rootMemberCardIndices[index];
        stream << '@' << full_deck_sketch_origin_label(repeatIndex, moduleIndex, cardIndex);
    }
    return stream.str();
}

std::vector<std::string> full_deck_sketch_root_member_entries(const FullDeckSketchDiagnostic& diagnostic) {
    std::vector<std::string> entries;
    entries.reserve(diagnostic.rootMemberTokens.size());
    for (std::size_t index = 0; index < diagnostic.rootMemberTokens.size(); ++index) {
        std::ostringstream stream;
        stream << full_deck_sketch_token_label(diagnostic.rootMemberTokens[index]) << '=';
        const int rank = diagnostic.rootMemberRanks[index];
        if (rank >= 0) {
            stream << rank_symbol(static_cast<std::uint8_t>(rank));
        } else {
            stream << '?';
        }
        stream << '@'
               << full_deck_sketch_origin_label(diagnostic.rootMemberRepeatIndices[index],
                                                diagnostic.rootMemberModuleIndices[index],
                                                diagnostic.rootMemberCardIndices[index]);
        entries.push_back(stream.str());
    }
    return entries;
}

std::vector<std::string> full_deck_sketch_root_member_slot_entries(const FullDeckSketchDiagnostic& diagnostic) {
    std::vector<std::string> entries;
    entries.reserve(diagnostic.rootMemberTokens.size());
    for (const int token : diagnostic.rootMemberTokens) {
        entries.push_back(full_deck_sketch_token_label(token));
    }
    return entries;
}

std::string full_deck_sketch_closure_conflict_detail(const FullDeckClosureConflict& conflict) {
    std::ostringstream stream;
    stream << "slot=" << full_deck_sketch_token_label(conflict.slotToken)
           << " mapped-to=" << full_deck_sketch_token_label(conflict.mappedToken)
           << " left-root(size=" << conflict.leftRootSize << ")="
           << full_deck_sketch_token_label(conflict.leftExemplarToken) << ':';
    if (conflict.leftExemplarRank >= 0) {
        stream << rank_symbol(static_cast<std::uint8_t>(conflict.leftExemplarRank));
    } else {
        stream << '?';
    }
    stream << '@'
           << full_deck_sketch_origin_label(conflict.leftRepeatIndex, conflict.leftModuleIndex,
                                            conflict.leftCardIndex)
           << " right-root(size=" << conflict.rightRootSize << ")="
           << full_deck_sketch_token_label(conflict.rightExemplarToken) << ':';
    if (conflict.rightExemplarRank >= 0) {
        stream << rank_symbol(static_cast<std::uint8_t>(conflict.rightExemplarRank));
    } else {
        stream << '?';
    }
    stream << '@'
           << full_deck_sketch_origin_label(conflict.rightRepeatIndex, conflict.rightModuleIndex,
                                            conflict.rightCardIndex);
    return stream.str();
}

std::string full_deck_sketch_closure_conflict_detail(const FullDeckSketchDiagnostic& diagnostic) {
    const FullDeckClosureConflict conflict{
        diagnostic.closureConflictSlotToken,
        diagnostic.closureConflictMappedToken,
        diagnostic.closureConflictLeftRootSize,
        diagnostic.closureConflictRightRootSize,
        diagnostic.closureConflictLeftExemplarToken,
        diagnostic.closureConflictRightExemplarToken,
        diagnostic.closureConflictLeftExemplarRank,
        diagnostic.closureConflictRightExemplarRank,
        diagnostic.closureConflictLeftRepeatIndex,
        diagnostic.closureConflictLeftModuleIndex,
        diagnostic.closureConflictLeftCardIndex,
        diagnostic.closureConflictRightRepeatIndex,
        diagnostic.closureConflictRightModuleIndex,
        diagnostic.closureConflictRightCardIndex,
    };
    return full_deck_sketch_closure_conflict_detail(conflict);
}

std::vector<std::string> full_deck_sketch_closure_conflict_entries(const FullDeckSketchDiagnostic& diagnostic) {
    std::vector<std::string> entries;
    entries.reserve(diagnostic.closureConflicts.size());
    for (const FullDeckClosureConflict& conflict : diagnostic.closureConflicts) {
        entries.push_back(full_deck_sketch_closure_conflict_detail(conflict));
    }
    return entries;
}

std::vector<std::string> full_deck_sketch_closure_slot_entries(const FullDeckSketchDiagnostic& diagnostic) {
    std::vector<std::string> entries;
    entries.reserve(diagnostic.closureConflicts.size());
    for (const FullDeckClosureConflict& conflict : diagnostic.closureConflicts) {
        std::ostringstream stream;
        stream << "slot=" << full_deck_sketch_token_label(conflict.slotToken)
               << " mapped-to=" << full_deck_sketch_token_label(conflict.mappedToken);
        entries.push_back(stream.str());
    }
    return entries;
}

std::vector<std::string> subtract_full_deck_sketch_entries(const std::vector<std::string>& lhs,
                                                           const std::vector<std::string>& rhs) {
    std::unordered_set<std::string> rhsSet(rhs.begin(), rhs.end());
    std::vector<std::string> difference;
    difference.reserve(lhs.size());
    for (const std::string& entry : lhs) {
        if (rhsSet.find(entry) == rhsSet.end()) {
            difference.push_back(entry);
        }
    }
    return difference;
}

std::vector<std::string> intersect_full_deck_sketch_entries(const std::vector<std::string>& lhs,
                                                            const std::vector<std::string>& rhs) {
    std::unordered_set<std::string> rhsSet(rhs.begin(), rhs.end());
    std::unordered_set<std::string> emitted;
    std::vector<std::string> shared;
    shared.reserve(std::min(lhs.size(), rhs.size()));
    for (const std::string& entry : lhs) {
        if (rhsSet.find(entry) == rhsSet.end()) {
            continue;
        }
        if (!emitted.emplace(entry).second) {
            continue;
        }
        shared.push_back(entry);
    }
    return shared;
}

void print_full_deck_sketch_entry_difference_block(const char* label, const std::vector<std::string>& entries) {
    std::cout << "      " << label << ':' << std::endl;
    if (entries.empty()) {
        std::cout << "        none" << std::endl;
        return;
    }
    for (std::size_t index = 0; index < entries.size(); ++index) {
        std::cout << "        " << (index + 1) << ". " << entries[index] << std::endl;
    }
}

void print_full_deck_sketch_family_comparison_with_labels(const std::string& lhsLabel,
                                                          const FullDeckSketchDiagnostic& lhs,
                                                          const std::string& rhsLabel,
                                                          const FullDeckSketchDiagnostic& rhs,
                                                          const char* headingLabel) {
    const std::vector<std::string> lhsRootEntries = full_deck_sketch_root_member_entries(lhs);
    const std::vector<std::string> rhsRootEntries = full_deck_sketch_root_member_entries(rhs);
    const std::vector<std::string> lhsClosureEntries = full_deck_sketch_closure_conflict_entries(lhs);
    const std::vector<std::string> rhsClosureEntries = full_deck_sketch_closure_conflict_entries(rhs);
    const std::vector<std::string> lhsRootOnly =
        subtract_full_deck_sketch_entries(lhsRootEntries, rhsRootEntries);
    const std::vector<std::string> rhsRootOnly =
        subtract_full_deck_sketch_entries(rhsRootEntries, lhsRootEntries);
    const std::vector<std::string> lhsClosureOnly =
        subtract_full_deck_sketch_entries(lhsClosureEntries, rhsClosureEntries);
    const std::vector<std::string> rhsClosureOnly =
        subtract_full_deck_sketch_entries(rhsClosureEntries, lhsClosureEntries);
    const std::vector<std::string> lhsRootSlotEntries = full_deck_sketch_root_member_slot_entries(lhs);
    const std::vector<std::string> rhsRootSlotEntries = full_deck_sketch_root_member_slot_entries(rhs);
    const std::vector<std::string> lhsClosureSlotEntries = full_deck_sketch_closure_slot_entries(lhs);
    const std::vector<std::string> rhsClosureSlotEntries = full_deck_sketch_closure_slot_entries(rhs);
    const std::vector<std::string> sharedRootSlots =
        intersect_full_deck_sketch_entries(lhsRootSlotEntries, rhsRootSlotEntries);
    const std::vector<std::string> sharedClosureSlots =
        intersect_full_deck_sketch_entries(lhsClosureSlotEntries, rhsClosureSlotEntries);
    const std::vector<std::string> lhsRootSlotOnly =
        subtract_full_deck_sketch_entries(lhsRootSlotEntries, rhsRootSlotEntries);
    const std::vector<std::string> rhsRootSlotOnly =
        subtract_full_deck_sketch_entries(rhsRootSlotEntries, lhsRootSlotEntries);
    const std::vector<std::string> lhsClosureSlotOnly =
        subtract_full_deck_sketch_entries(lhsClosureSlotEntries, rhsClosureSlotEntries);
    const std::vector<std::string> rhsClosureSlotOnly =
        subtract_full_deck_sketch_entries(rhsClosureSlotEntries, lhsClosureSlotEntries);
    std::cout << "      " << headingLabel << ": " << lhsLabel << " vs " << rhsLabel << std::endl;
    std::string label = "root-members only in " + lhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), lhsRootOnly);
    label = "root-members only in " + rhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), rhsRootOnly);
    label = "closure merges only in " + lhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), lhsClosureOnly);
    label = "closure merges only in " + rhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), rhsClosureOnly);

    std::cout << "      slot-key comparison: shared root-member slots=" << sharedRootSlots.size() << '/'
              << lhsRootSlotEntries.size() << " vs " << rhsRootSlotEntries.size()
              << ", shared closure slot-pairs=" << sharedClosureSlots.size() << '/'
              << lhsClosureSlotEntries.size() << " vs " << rhsClosureSlotEntries.size() << std::endl;
    label = "root-member slots only in " + lhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), lhsRootSlotOnly);
    label = "root-member slots only in " + rhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), rhsRootSlotOnly);
    label = "closure slot-pairs only in " + lhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), lhsClosureSlotOnly);
    label = "closure slot-pairs only in " + rhsLabel;
    print_full_deck_sketch_entry_difference_block(label.c_str(), rhsClosureSlotOnly);
}

void print_full_deck_sketch_family_comparison(const int lhsIndex, const FullDeckSketchDiagnostic& lhs,
                                              const int rhsIndex, const FullDeckSketchDiagnostic& rhs) {
    print_full_deck_sketch_family_comparison_with_labels("candidate #" + std::to_string(lhsIndex), lhs,
                                                         "candidate #" + std::to_string(rhsIndex), rhs,
                                                         "sibling family comparison");
}

void print_cycle_module_substitution_comparison(const std::string& lhsLabel, const CycleCandidate& lhs,
                                                const std::string& rhsLabel, const CycleCandidate& rhs,
                                                const std::vector<RelativeModule>& modules) {
    std::cout << "      module substitution comparison: " << lhsLabel << " vs " << rhsLabel << std::endl;
    const std::vector<std::uint8_t> lhsLeaders = cycle_leader_prefix(lhs.moduleIndices, lhs.startLeader, modules);
    const std::vector<std::uint8_t> rhsLeaders = cycle_leader_prefix(rhs.moduleIndices, rhs.startLeader, modules);
    const std::size_t sharedLength = std::min(lhs.moduleIndices.size(), rhs.moduleIndices.size());
    std::size_t differenceCount = 0;
    for (std::size_t index = 0; index < sharedLength; ++index) {
        if (lhs.moduleIndices[index] == rhs.moduleIndices[index]) {
            continue;
        }
        ++differenceCount;
        const std::uint32_t lhsModuleIndex = lhs.moduleIndices[index];
        const std::uint32_t rhsModuleIndex = rhs.moduleIndices[index];
        std::cout << "        trick " << (index + 1) << ": " << lhsLabel << " leader-before=P"
                  << static_cast<int>(lhsLeaders[index] + 1) << " module=" << lhsModuleIndex << ' '
                  << module_to_string(modules[lhsModuleIndex]) << " | " << rhsLabel << " leader-before=P"
                  << static_cast<int>(rhsLeaders[index] + 1) << " module=" << rhsModuleIndex << ' '
                  << module_to_string(modules[rhsModuleIndex]) << std::endl;
    }
    for (std::size_t index = sharedLength; index < lhs.moduleIndices.size(); ++index) {
        ++differenceCount;
        const std::uint32_t lhsModuleIndex = lhs.moduleIndices[index];
        std::cout << "        trick " << (index + 1) << ": " << lhsLabel << " only leader-before=P"
                  << static_cast<int>(lhsLeaders[index] + 1) << " module=" << lhsModuleIndex << ' '
                  << module_to_string(modules[lhsModuleIndex]) << std::endl;
    }
    for (std::size_t index = sharedLength; index < rhs.moduleIndices.size(); ++index) {
        ++differenceCount;
        const std::uint32_t rhsModuleIndex = rhs.moduleIndices[index];
        std::cout << "        trick " << (index + 1) << ": " << rhsLabel << " only leader-before=P"
                  << static_cast<int>(rhsLeaders[index] + 1) << " module=" << rhsModuleIndex << ' '
                  << module_to_string(modules[rhsModuleIndex]) << std::endl;
    }
    if (differenceCount == 0) {
        std::cout << "        none" << std::endl;
    }
}

std::string full_deck_sketch_failure_detail(const FullDeckSketchDiagnostic& diagnostic) {
    std::ostringstream stream;
    auto append_remaining_counts = [&]() {
        stream << "S:" << diagnostic.remainingCounts[kSpot] << " J:" << diagnostic.remainingCounts[kJack]
               << " Q:" << diagnostic.remainingCounts[kQueen] << " K:" << diagnostic.remainingCounts[kKing]
               << " A:" << diagnostic.remainingCounts[kAce];
    };
    auto append_token_label = [&](const int token) {
        stream << full_deck_sketch_token_label(token);
    };
    auto append_root_sample = [&]() {
        stream << '{';
        for (int index = 0; index < diagnostic.rootSampleCount; ++index) {
            if (index > 0) {
                stream << ',';
            }
            append_token_label(diagnostic.rootSampleTokens[index]);
        }
        stream << '}';
    };
    switch (diagnostic.reason) {
    case kSketchInventoryInvalid:
        stream << "cycle inventory does not fit inside a single 52-card deck";
        break;
    case kSketchTokenDeckUnderflow:
        stream << "repeat=" << diagnostic.repeatIndex + 1 << " module-offset=" << diagnostic.moduleIndex + 1
               << " card-offset=" << diagnostic.cardIndex + 1;
        break;
    case kSketchTokenRankConflict:
        stream << "repeat=" << diagnostic.repeatIndex + 1 << " module-offset=" << diagnostic.moduleIndex + 1
               << " card-offset=" << diagnostic.cardIndex + 1;
        break;
    case kSketchLeaderMismatch:
        stream << "period=" << diagnostic.periodMultiplier << " ended with leader=P" << (diagnostic.endingLeader + 1)
               << " deck-sizes=" << diagnostic.endingDeckSizes[0] << '/' << diagnostic.endingDeckSizes[1];
        break;
    case kSketchRootRankConflict:
        stream << "period=" << diagnostic.periodMultiplier << " root-size=" << diagnostic.rootSize
               << " exemplar=";
        append_token_label(diagnostic.exemplarToken);
        stream << ':' << rank_symbol(static_cast<std::uint8_t>(diagnostic.exemplarRank)) << " conflicting=";
        append_token_label(diagnostic.conflictingToken);
        stream << ':' << rank_symbol(static_cast<std::uint8_t>(diagnostic.conflictingRank)) << " root-sample=";
        append_root_sample();
        break;
    case kSketchRankCountOverflow:
         stream << "period=" << diagnostic.periodMultiplier << " root-size=" << diagnostic.rootSize << " remaining{";
         append_remaining_counts();
         stream << '}';
        break;
    case kSketchRootAssignmentFailed:
        stream << "period=" << diagnostic.periodMultiplier << " unassigned-roots=" << diagnostic.unassignedRootCount
             << " largest-root=" << diagnostic.largestUnassignedRoot << " remaining{";
         append_remaining_counts();
         stream << '}';
        break;
    case kSketchMaterializationFailed:
        stream << "period=" << diagnostic.periodMultiplier;
        break;
    case kSketchExactReplayMismatch:
        stream << "period=" << diagnostic.periodMultiplier;
        break;
    case kSketchNotAttempted:
    default:
        stream << "no sketch attempt recorded";
        break;
    }
    return stream.str();
}

bool assign_cycle_root_ranks_recursive(const std::vector<int>& roots, const std::vector<int>& rootSizes,
                                       const int index, int remainingCounts[kRankCount],
                                       std::vector<int>* rootRanks) {
    if (index >= static_cast<int>(roots.size())) {
        return true;
    }
    const int root = roots[index];
    const int size = rootSizes[root];
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (remainingCounts[rank] < size) {
            continue;
        }
        remainingCounts[rank] -= size;
        (*rootRanks)[root] = rank;
        if (assign_cycle_root_ranks_recursive(roots, rootSizes, index + 1, remainingCounts, rootRanks)) {
            return true;
        }
        (*rootRanks)[root] = -1;
        remainingCounts[rank] += size;
    }
    return false;
}

SynthesizedDeckSketch synthesize_cycle_deck_sketch_impl(const CycleCandidate& candidate,
                                                        const std::vector<RelativeModule>& modules,
                                                        const PickupOrder pickupOrder,
                                                        FullDeckSketchDiagnostic* diagnostic) {
    SynthesizedDeckSketch sketch{};
    if (diagnostic != nullptr) {
        *diagnostic = FullDeckSketchDiagnostic{};
    }
    const CycleInventoryProfile inventory = analyze_cycle_inventory(candidate, modules);
    if (!inventory.valid) {
        maybe_record_full_deck_sketch_failure(diagnostic, {kSketchInventoryInvalid});
        return sketch;
    }

    constexpr int totalTokens = 52;
    constexpr int playerDeckSize = 26;
    const int maxPeriodMultiplier = 32;
    for (int periodMultiplier = 1; periodMultiplier <= maxPeriodMultiplier; ++periodMultiplier) {
        std::deque<int> tokenDecks[2];
        std::vector<int> tokenRank(totalTokens, -1);
        std::vector<int> tokenAssignedRepeat(totalTokens, -1);
        std::vector<int> tokenAssignedModule(totalTokens, -1);
        std::vector<int> tokenAssignedCard(totalTokens, -1);
        std::vector<bool> tokenTouched(totalTokens, false);
        for (int player = 0; player < 2; ++player) {
            const int offset = player * playerDeckSize;
            for (int index = 0; index < playerDeckSize; ++index) {
                tokenDecks[player].push_back(offset + index);
            }
        }

        std::uint8_t leader = candidate.startLeader;
        bool periodValid = true;
        for (int repeat = 0; repeat < periodMultiplier && periodValid; ++repeat) {
            for (std::size_t sequenceIndex = 0; sequenceIndex < candidate.moduleIndices.size(); ++sequenceIndex) {
                const std::uint32_t moduleIndex = candidate.moduleIndices[sequenceIndex];
                if (moduleIndex >= modules.size()) {
                    periodValid = false;
                    FullDeckSketchDiagnostic failure{};
                    failure.reason = kSketchTokenDeckUnderflow;
                    failure.periodMultiplier = periodMultiplier;
                    failure.repeatIndex = repeat;
                    failure.moduleIndex = static_cast<int>(sequenceIndex);
                    maybe_record_full_deck_sketch_failure(diagnostic, failure);
                    break;
                }
                const RelativeModule& module = modules[moduleIndex];
                std::vector<int> pile;
                pile.reserve(module.length);
                const std::uint8_t trickLeader = leader;
                for (int cardIndex = 0; cardIndex < module.length; ++cardIndex) {
                    const std::uint8_t owner = static_cast<std::uint8_t>(trickLeader ^ module.owners[cardIndex]);
                    if (tokenDecks[owner].empty()) {
                        periodValid = false;
                        FullDeckSketchDiagnostic failure{};
                        failure.reason = kSketchTokenDeckUnderflow;
                        failure.periodMultiplier = periodMultiplier;
                        failure.repeatIndex = repeat;
                        failure.moduleIndex = static_cast<int>(sequenceIndex);
                        failure.cardIndex = cardIndex;
                        maybe_record_full_deck_sketch_failure(diagnostic, failure);
                        break;
                    }
                    const int token = tokenDecks[owner].front();
                    tokenDecks[owner].pop_front();
                    if (tokenRank[token] != -1 && tokenRank[token] != module.ranks[cardIndex]) {
                        periodValid = false;
                        FullDeckSketchDiagnostic failure{};
                        failure.reason = kSketchTokenRankConflict;
                        failure.periodMultiplier = periodMultiplier;
                        failure.repeatIndex = repeat;
                        failure.moduleIndex = static_cast<int>(sequenceIndex);
                        failure.cardIndex = cardIndex;
                        maybe_record_full_deck_sketch_failure(diagnostic, failure);
                        break;
                    }
                    if (tokenRank[token] == -1) {
                        tokenAssignedRepeat[token] = repeat;
                        tokenAssignedModule[token] = static_cast<int>(sequenceIndex);
                        tokenAssignedCard[token] = cardIndex;
                    }
                    tokenRank[token] = module.ranks[cardIndex];
                    tokenTouched[token] = true;
                    pile.push_back(token);
                }
                if (!periodValid) {
                    break;
                }
                const std::uint8_t winner = static_cast<std::uint8_t>(trickLeader ^ module.winnerRelative);
                append_pile_to_bottom(tokenDecks, pile, winner, pickupOrder);
                leader = winner;
            }
        }
        if (!periodValid) {
            continue;
        }
        if (leader != candidate.startLeader || static_cast<int>(tokenDecks[0].size()) != playerDeckSize ||
            static_cast<int>(tokenDecks[1].size()) != playerDeckSize) {
            FullDeckSketchDiagnostic failure{};
            failure.reason = kSketchLeaderMismatch;
            failure.periodMultiplier = periodMultiplier;
            failure.endingLeader = leader;
            failure.endingDeckSizes[0] = static_cast<int>(tokenDecks[0].size());
            failure.endingDeckSizes[1] = static_cast<int>(tokenDecks[1].size());
            maybe_record_full_deck_sketch_failure(diagnostic, failure);
            continue;
        }

        UnionFind dsu(totalTokens);
        std::vector<int> rootAssignedRank(totalTokens, -1);
        std::vector<int> rootAssignedToken(totalTokens, -1);
        std::vector<int> rootAssignedRepeat(totalTokens, -1);
        std::vector<int> rootAssignedModule(totalTokens, -1);
        std::vector<int> rootAssignedCard(totalTokens, -1);
        std::vector<int> rootSizes(totalTokens, 0);
        for (int token = 0; token < totalTokens; ++token) {
            rootSizes[token] = 1;
            if (tokenRank[token] >= 0) {
                rootAssignedRank[token] = tokenRank[token];
                rootAssignedToken[token] = token;
                rootAssignedRepeat[token] = tokenAssignedRepeat[token];
                rootAssignedModule[token] = tokenAssignedModule[token];
                rootAssignedCard[token] = tokenAssignedCard[token];
            }
        }
        FullDeckSketchDiagnostic closureConflict{};
        bool closureConflictRecorded = false;
        std::vector<FullDeckClosureConflict> closureConflicts;
        for (int player = 0; player < 2; ++player) {
            const int offset = player * playerDeckSize;
            for (int index = 0; index < playerDeckSize; ++index) {
                const int slotToken = offset + index;
                const int mappedToken = tokenDecks[player][index];
                int leftRoot = dsu.find(slotToken);
                int rightRoot = dsu.find(mappedToken);
                if (leftRoot == rightRoot) {
                    continue;
                }
                if (!closureConflictRecorded && rootAssignedRank[leftRoot] >= 0 && rootAssignedRank[rightRoot] >= 0 &&
                    rootAssignedRank[leftRoot] != rootAssignedRank[rightRoot]) {
                    closureConflictRecorded = true;
                    closureConflict.reason = kSketchRootRankConflict;
                    closureConflict.periodMultiplier = periodMultiplier;
                    closureConflict.closureConflictSlotToken = slotToken;
                    closureConflict.closureConflictMappedToken = mappedToken;
                    closureConflict.closureConflictLeftRootSize = rootSizes[leftRoot];
                    closureConflict.closureConflictRightRootSize = rootSizes[rightRoot];
                    closureConflict.closureConflictLeftExemplarToken = rootAssignedToken[leftRoot];
                    closureConflict.closureConflictRightExemplarToken = rootAssignedToken[rightRoot];
                    closureConflict.closureConflictLeftExemplarRank = rootAssignedRank[leftRoot];
                    closureConflict.closureConflictRightExemplarRank = rootAssignedRank[rightRoot];
                    closureConflict.closureConflictLeftRepeatIndex = rootAssignedRepeat[leftRoot];
                    closureConflict.closureConflictLeftModuleIndex = rootAssignedModule[leftRoot];
                    closureConflict.closureConflictLeftCardIndex = rootAssignedCard[leftRoot];
                    closureConflict.closureConflictRightRepeatIndex = rootAssignedRepeat[rightRoot];
                    closureConflict.closureConflictRightModuleIndex = rootAssignedModule[rightRoot];
                    closureConflict.closureConflictRightCardIndex = rootAssignedCard[rightRoot];
                }
                if (rootAssignedRank[leftRoot] >= 0 && rootAssignedRank[rightRoot] >= 0 &&
                    rootAssignedRank[leftRoot] != rootAssignedRank[rightRoot]) {
                    closureConflicts.push_back({
                        slotToken,
                        mappedToken,
                        rootSizes[leftRoot],
                        rootSizes[rightRoot],
                        rootAssignedToken[leftRoot],
                        rootAssignedToken[rightRoot],
                        rootAssignedRank[leftRoot],
                        rootAssignedRank[rightRoot],
                        rootAssignedRepeat[leftRoot],
                        rootAssignedModule[leftRoot],
                        rootAssignedCard[leftRoot],
                        rootAssignedRepeat[rightRoot],
                        rootAssignedModule[rightRoot],
                        rootAssignedCard[rightRoot],
                    });
                }
                dsu.unite(slotToken, mappedToken);
                const int mergedRoot = dsu.find(slotToken);
                const int absorbedRoot = mergedRoot == leftRoot ? rightRoot : leftRoot;
                rootSizes[mergedRoot] = rootSizes[leftRoot] + rootSizes[rightRoot];
                if (rootAssignedRank[mergedRoot] == -1) {
                    rootAssignedRank[mergedRoot] = rootAssignedRank[absorbedRoot];
                    rootAssignedToken[mergedRoot] = rootAssignedToken[absorbedRoot];
                    rootAssignedRepeat[mergedRoot] = rootAssignedRepeat[absorbedRoot];
                    rootAssignedModule[mergedRoot] = rootAssignedModule[absorbedRoot];
                    rootAssignedCard[mergedRoot] = rootAssignedCard[absorbedRoot];
                }
            }
        }

        std::fill(rootSizes.begin(), rootSizes.end(), 0);
        for (int token = 0; token < totalTokens; ++token) {
            ++rootSizes[dsu.find(token)];
        }

        std::vector<int> classRank(totalTokens, -1);
        std::vector<int> classToken(totalTokens, -1);
        bool rankValid = true;
        for (int token = 0; token < totalTokens; ++token) {
            if (tokenRank[token] < 0) {
                continue;
            }
            const int root = dsu.find(token);
            if (classRank[root] == -1) {
                classRank[root] = tokenRank[token];
                classToken[root] = token;
            } else if (classRank[root] != tokenRank[token]) {
                rankValid = false;
                FullDeckSketchDiagnostic failure{};
                failure.reason = kSketchRootRankConflict;
                failure.periodMultiplier = periodMultiplier;
                failure.rootSize = rootSizes[root];
                failure.exemplarToken = classToken[root];
                failure.conflictingToken = token;
                failure.exemplarRank = classRank[root];
                failure.conflictingRank = tokenRank[token];
                if (closureConflictRecorded) {
                    failure.closureConflictSlotToken = closureConflict.closureConflictSlotToken;
                    failure.closureConflictMappedToken = closureConflict.closureConflictMappedToken;
                    failure.closureConflictLeftRootSize = closureConflict.closureConflictLeftRootSize;
                    failure.closureConflictRightRootSize = closureConflict.closureConflictRightRootSize;
                    failure.closureConflictLeftExemplarToken = closureConflict.closureConflictLeftExemplarToken;
                    failure.closureConflictRightExemplarToken = closureConflict.closureConflictRightExemplarToken;
                    failure.closureConflictLeftExemplarRank = closureConflict.closureConflictLeftExemplarRank;
                    failure.closureConflictRightExemplarRank = closureConflict.closureConflictRightExemplarRank;
                    failure.closureConflictLeftRepeatIndex = closureConflict.closureConflictLeftRepeatIndex;
                    failure.closureConflictLeftModuleIndex = closureConflict.closureConflictLeftModuleIndex;
                    failure.closureConflictLeftCardIndex = closureConflict.closureConflictLeftCardIndex;
                    failure.closureConflictRightRepeatIndex = closureConflict.closureConflictRightRepeatIndex;
                    failure.closureConflictRightModuleIndex = closureConflict.closureConflictRightModuleIndex;
                    failure.closureConflictRightCardIndex = closureConflict.closureConflictRightCardIndex;
                }
                failure.closureConflicts = closureConflicts;
                for (int sampleToken = 0; sampleToken < totalTokens; ++sampleToken) {
                    if (dsu.find(sampleToken) != root) {
                        continue;
                    }
                    failure.rootMemberTokens.push_back(sampleToken);
                    failure.rootMemberRanks.push_back(tokenRank[sampleToken]);
                    failure.rootMemberRepeatIndices.push_back(tokenAssignedRepeat[sampleToken]);
                    failure.rootMemberModuleIndices.push_back(tokenAssignedModule[sampleToken]);
                    failure.rootMemberCardIndices.push_back(tokenAssignedCard[sampleToken]);
                    if (failure.rootSampleCount < static_cast<int>(failure.rootSampleTokens.size())) {
                        failure.rootSampleTokens[failure.rootSampleCount++] = sampleToken;
                    }
                }
                maybe_record_full_deck_sketch_failure(diagnostic, failure);
                break;
            }
        }
        if (!rankValid) {
            continue;
        }

        int remainingCounts[kRankCount] = {static_cast<int>(kCardLimits[0]), static_cast<int>(kCardLimits[1]),
                                           static_cast<int>(kCardLimits[2]), static_cast<int>(kCardLimits[3]),
                                           static_cast<int>(kCardLimits[4])};
        std::vector<int> unassignedRoots;
        bool countsValid = true;
        for (int root = 0; root < totalTokens; ++root) {
            if (dsu.find(root) != root) {
                continue;
            }
            if (classRank[root] >= 0) {
                remainingCounts[classRank[root]] -= rootSizes[root];
                if (remainingCounts[classRank[root]] < 0) {
                    countsValid = false;
                    FullDeckSketchDiagnostic failure{};
                    failure.reason = kSketchRankCountOverflow;
                    failure.periodMultiplier = periodMultiplier;
                    failure.rootSize = rootSizes[root];
                    for (int rank = 0; rank < kRankCount; ++rank) {
                        failure.remainingCounts[rank] = remainingCounts[rank];
                    }
                    maybe_record_full_deck_sketch_failure(diagnostic, failure);
                    break;
                }
            } else {
                unassignedRoots.push_back(root);
            }
        }
        if (!countsValid) {
            continue;
        }
        std::sort(unassignedRoots.begin(), unassignedRoots.end(), [&](const int lhs, const int rhs) {
            return rootSizes[lhs] > rootSizes[rhs];
        });
        if (!assign_cycle_root_ranks_recursive(unassignedRoots, rootSizes, 0, remainingCounts, &classRank)) {
            FullDeckSketchDiagnostic failure{};
            failure.reason = kSketchRootAssignmentFailed;
            failure.periodMultiplier = periodMultiplier;
            failure.unassignedRootCount = static_cast<int>(unassignedRoots.size());
            failure.largestUnassignedRoot = unassignedRoots.empty() ? 0 : rootSizes[unassignedRoots.front()];
            for (int rank = 0; rank < kRankCount; ++rank) {
                failure.remainingCounts[rank] = remainingCounts[rank];
            }
            maybe_record_full_deck_sketch_failure(diagnostic, failure);
            continue;
        }

        SynthesizedDeckSketch candidateSketch{};
        candidateSketch.exactCycle = true;
        candidateSketch.exactPeriodMultiplier = periodMultiplier;
        for (int player = 0; player < 2; ++player) {
            const int offset = player * playerDeckSize;
            candidateSketch.decks[player].reserve(playerDeckSize);
            for (int index = 0; index < playerDeckSize; ++index) {
                const int token = offset + index;
                const int rank = classRank[dsu.find(token)];
                if (rank < 0 || rank >= kRankCount) {
                    countsValid = false;
                    FullDeckSketchDiagnostic failure{};
                    failure.reason = kSketchMaterializationFailed;
                    failure.periodMultiplier = periodMultiplier;
                    maybe_record_full_deck_sketch_failure(diagnostic, failure);
                    break;
                }
                candidateSketch.decks[player].push_back(static_cast<std::uint8_t>(rank));
                if (tokenTouched[token]) {
                    candidateSketch.activeDecks[player].push_back(static_cast<std::uint8_t>(rank));
                } else {
                    ++candidateSketch.fillerCounts[rank];
                }
            }
            if (!countsValid) {
                break;
            }
        }
        if (!countsValid) {
            continue;
        }
        if (!simulate_cycle_exact_periods(candidate, modules, candidateSketch.decks, periodMultiplier, pickupOrder)) {
            FullDeckSketchDiagnostic failure{};
            failure.reason = kSketchExactReplayMismatch;
            failure.periodMultiplier = periodMultiplier;
            maybe_record_full_deck_sketch_failure(diagnostic, failure);
            continue;
        }
        candidateSketch.valid = true;
        return candidateSketch;
    }
    return sketch;
}

SynthesizedDeckSketch synthesize_cycle_deck_sketch(const CycleCandidate& candidate,
                                                   const std::vector<RelativeModule>& modules,
                                                   const PickupOrder pickupOrder) {
    return synthesize_cycle_deck_sketch_impl(candidate, modules, pickupOrder, nullptr);
}

SynthesizedDeckSketch synthesize_cycle_deck_sketch_with_diagnostic(const CycleCandidate& candidate,
                                                                   const std::vector<RelativeModule>& modules,
                                                                   const PickupOrder pickupOrder,
                                                                   FullDeckSketchDiagnostic* diagnostic) {
    return synthesize_cycle_deck_sketch_impl(candidate, modules, pickupOrder, diagnostic);
}

std::string forward_state_key(const std::deque<std::uint8_t> decks[2], const std::vector<std::uint8_t>& pile,
                              const std::int8_t attacker, const std::uint8_t coverRemaining,
                              const std::uint8_t currentPlayer) {
    std::string key;
    key.reserve(decks[0].size() + decks[1].size() + pile.size() + 16);
    key.push_back(static_cast<char>('0' + currentPlayer));
    key.push_back(static_cast<char>('0' + (attacker + 1)));
    key.push_back(static_cast<char>('0' + coverRemaining));
    key.push_back('|');
    for (const std::uint8_t card : decks[0]) {
        key.push_back(rank_symbol(card));
    }
    key.push_back('|');
    for (const std::uint8_t card : decks[1]) {
        key.push_back(rank_symbol(card));
    }
    key.push_back('|');
    for (const std::uint8_t card : pile) {
        key.push_back(rank_symbol(card));
    }
    return key;
}

ForwardValidationResult validate_forward_decks(const std::vector<std::uint8_t> initialDecks[2],
                                               const std::uint8_t startLeader,
                                               const PickupOrder pickupOrder) {
    ForwardValidationResult result{};
    std::deque<std::uint8_t> decks[2] = {
        std::deque<std::uint8_t>(initialDecks[0].begin(), initialDecks[0].end()),
        std::deque<std::uint8_t>(initialDecks[1].begin(), initialDecks[1].end()),
    };
    std::vector<std::uint8_t> pile;
    pile.reserve(52);
    std::uint8_t currentPlayer = startLeader;
    std::int8_t attacker = -1;
    std::uint8_t coverRemaining = 0;

    std::unordered_map<std::string, std::pair<std::uint64_t, std::uint64_t>> seenStates;
    while (result.cardPlays < 200000 && result.tricks < 100000) {
        const std::string key = forward_state_key(decks, pile, attacker, coverRemaining, currentPlayer);
        const auto [it, inserted] = seenStates.emplace(key, std::make_pair(result.tricks, result.cardPlays));
        if (!inserted) {
            result.valid = true;
            result.repeated = true;
            result.infiniteType = "full-state cycle";
            result.repeatedAfterTricks = result.tricks - it->second.first;
            result.repeatedAfterCardPlays = result.cardPlays - it->second.second;
            std::ostringstream stream;
            stream << "Forward validation repeated the exact full game state after " << result.repeatedAfterTricks
                   << " tricks and " << result.repeatedAfterCardPlays << " card plays, so this is an infinite cyclic solution.";
            result.summary = stream.str();
            return result;
        }

        if (decks[currentPlayer].empty()) {
            result.valid = true;
            result.ended = true;
            result.winner = currentPlayer ^ 1U;
            result.infiniteType = "finite";
            std::ostringstream stream;
            stream << "Forward validation reached a terminal winner after " << result.tricks
                   << " tricks and " << result.cardPlays << " card plays.";
            result.summary = stream.str();
            return result;
        }

        const std::uint8_t card = decks[currentPlayer].front();
        decks[currentPlayer].pop_front();
        pile.push_back(card);
        ++result.cardPlays;

        if (is_face(card)) {
            attacker = static_cast<std::int8_t>(currentPlayer);
            coverRemaining = static_cast<std::uint8_t>(cover_cards(card));
            currentPlayer ^= 1U;
            continue;
        }

        if (coverRemaining > 0) {
            --coverRemaining;
            if (coverRemaining == 0) {
                if (attacker < 0) {
                    result.summary = "Forward validation hit an invalid challenge state.";
                    return result;
                }
                const std::uint8_t winner = static_cast<std::uint8_t>(attacker);
                append_pile_to_bottom(decks, pile, winner, pickupOrder);
                pile.clear();
                ++result.tricks;
                attacker = -1;
                currentPlayer = winner;
            }
            continue;
        }

        currentPlayer ^= 1U;
    }

    result.summary = "Forward validation stopped at the safety cap before reaching an ending or a repeated full state.";
    return result;
}

ForwardValidationResult validate_forward_solution(const CycleCandidate& candidate,
                                                  const SynthesizedDeckSketch& sketch,
                                                  const PickupOrder pickupOrder) {
    if (!sketch.valid) {
        ForwardValidationResult result{};
        result.summary = "No concrete deck was available for forward validation.";
        return result;
    }
    return validate_forward_decks(sketch.decks, candidate.startLeader, pickupOrder);
}

unsigned long long choose_u64(const int n, const int k) {
    if (k < 0 || k > n) {
        return 0;
    }
    const int reducedK = std::min(k, n - k);
    unsigned long long result = 1;
    for (int index = 1; index <= reducedK; ++index) {
        result = (result * static_cast<unsigned long long>(n - reducedK + index)) /
                 static_cast<unsigned long long>(index);
    }
    return result;
}

unsigned long long multiset_ordering_count(const int* counts, const int totalCards) {
    unsigned long long arrangements = 1;
    int remaining = totalCards;
    for (int rank = 0; rank < kRankCount; ++rank) {
        arrangements *= choose_u64(remaining, counts[rank]);
        remaining -= counts[rank];
    }
    return arrangements;
}

bool enumerate_rank_multiset_decks_recursive(int remainingCounts[kRankCount], const int totalCards,
                                             std::vector<std::uint8_t>* current,
                                             std::vector<std::vector<std::uint8_t>>* outDecks,
                                             const std::size_t cap) {
    if (current->size() == static_cast<std::size_t>(totalCards)) {
        outDecks->push_back(*current);
        return outDecks->size() < cap;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (remainingCounts[rank] == 0) {
            continue;
        }
        --remainingCounts[rank];
        current->push_back(static_cast<std::uint8_t>(rank));
        const bool shouldContinue =
            enumerate_rank_multiset_decks_recursive(remainingCounts, totalCards, current, outDecks, cap);
        current->pop_back();
        ++remainingCounts[rank];
        if (!shouldContinue) {
            return false;
        }
    }
    return true;
}

std::vector<std::vector<std::uint8_t>> enumerate_rank_multiset_decks(const int* counts, const int totalCards,
                                                                     const std::size_t cap) {
    int workingCounts[kRankCount] = {0, 0, 0, 0, 0};
    for (int rank = 0; rank < kRankCount; ++rank) {
        workingCounts[rank] = counts[rank];
    }
    std::vector<std::vector<std::uint8_t>> decks;
    std::vector<std::uint8_t> current;
    current.reserve(totalCards);
    decks.reserve(static_cast<std::size_t>(std::min<unsigned long long>(cap, multiset_ordering_count(counts, totalCards))));
    enumerate_rank_multiset_decks_recursive(workingCounts, totalCards, &current, &decks, cap);
    return decks;
}

std::string exact_reservoir_key(const CycleInventoryProfile& inventory, const std::uint8_t startLeader,
                                const PickupOrder pickupOrder) {
    std::string key;
    key.reserve(64);
    key.push_back(static_cast<char>('0' + startLeader));
    key.push_back('|');
    key.push_back(static_cast<char>('0' + pickupOrder));
    key.push_back('|');
    for (int player = 0; player < 2; ++player) {
        key.append(std::to_string(inventory.playerTotals[player]));
        key.push_back(':');
        for (int rank = 0; rank < kRankCount; ++rank) {
            key.append(std::to_string(inventory.playerRankCounts[player][rank]));
            key.push_back(',');
        }
        key.push_back('|');
    }
    return key;
}

bool inventory_matches_target_piece_cards(const CycleInventoryProfile& inventory, const int targetPieceCards) {
    return inventory.valid && targetPieceCards > 0 && inventory.playerTotals[0] == targetPieceCards &&
           inventory.playerTotals[1] == targetPieceCards;
}

bool target_full_balanced_deck_requested(const Options& options) {
    return options.exactTargetFullBalancedDeck || options.exactTargetPieceCards >= 26;
}

const char* forward_validation_status_label(const ForwardValidationResult& validation) {
    if (validation.repeated) {
        return "repeated";
    }
    if (validation.ended) {
        return "finite";
    }
    return "unresolved";
}

ExactReservoirSearchResult exact_search_small_reservoir_inventory(const CycleInventoryProfile& inventory,
                                                                  const std::uint8_t startLeader,
                                                                  const PickupOrder pickupOrder,
                                                                  const int maxExactReservoirPlayerCards,
                                                                  const unsigned long long maxExactReservoirStates) {
    ExactReservoirSearchResult result{};
    result.maxPlayerCards = maxExactReservoirPlayerCards;
    if (!inventory.valid) {
        return result;
    }
    if (inventory.playerTotals[0] > maxExactReservoirPlayerCards ||
        inventory.playerTotals[1] > maxExactReservoirPlayerCards) {
        result.attempted = true;
        result.skippedBySize = true;
        return result;
    }

    const unsigned long long p1Orderings = multiset_ordering_count(inventory.playerRankCounts[0], inventory.playerTotals[0]);
    const unsigned long long p2Orderings = multiset_ordering_count(inventory.playerRankCounts[1], inventory.playerTotals[1]);
    result.estimatedStates = p1Orderings * p2Orderings;
    result.attempted = true;
    if (result.estimatedStates > maxExactReservoirStates) {
        result.skippedByEstimate = true;
        return result;
    }

    const std::vector<std::vector<std::uint8_t>> p1Decks =
        enumerate_rank_multiset_decks(inventory.playerRankCounts[0], inventory.playerTotals[0],
                                      static_cast<std::size_t>(p1Orderings));
    const std::vector<std::vector<std::uint8_t>> p2Decks =
        enumerate_rank_multiset_decks(inventory.playerRankCounts[1], inventory.playerTotals[1],
                                      static_cast<std::size_t>(p2Orderings));
    for (const std::vector<std::uint8_t>& p1Deck : p1Decks) {
        for (const std::vector<std::uint8_t>& p2Deck : p2Decks) {
            std::vector<std::uint8_t> decks[2] = {p1Deck, p2Deck};
            const ForwardValidationResult validation =
                validate_forward_decks(decks, startLeader, pickupOrder);
            ++result.testedStates;
            if (validation.repeated) {
                ++result.repeatedStates;
                if (!result.exampleRepeatedValidation.valid) {
                    result.exampleRepeatedValidation = validation;
                    result.exampleRepeatedDecks[0] = p1Deck;
                    result.exampleRepeatedDecks[1] = p2Deck;
                }
            } else if (validation.ended) {
                ++result.finiteStates;
            } else {
                ++result.unresolvedStates;
            }
        }
    }
    return result;
}

ExactReservoirSearchResult exact_search_small_reservoir(const CycleCandidate& candidate,
                                                        const std::vector<RelativeModule>& modules,
                                                        const PickupOrder pickupOrder,
                                                        const int maxExactReservoirPlayerCards,
                                                        const unsigned long long maxExactReservoirStates) {
    const CycleInventoryProfile inventory = analyze_cycle_inventory(candidate, modules);
    return exact_search_small_reservoir_inventory(inventory, candidate.startLeader, pickupOrder,
                                                  maxExactReservoirPlayerCards, maxExactReservoirStates);
}

ExactReservoirBatchSummary evaluate_exact_small_reservoir_batch(const std::vector<CycleCandidate>& candidates,
                                                                const std::vector<RelativeModule>& modules,
                                                                const PickupOrder pickupOrder, const int maxCandidates,
                                                                const int maxExactReservoirPlayerCards,
                                                                const unsigned long long maxExactReservoirStates) {
    ExactReservoirBatchSummary summary{};
    std::unordered_map<std::string, ExactReservoirSearchResult> cache;
    const int limit = std::min<int>(static_cast<int>(candidates.size()), std::max(0, maxCandidates));
    summary.entries.reserve(limit);
    for (int index = 0; index < limit; ++index) {
        const CycleInventoryProfile inventory = analyze_cycle_inventory(candidates[index], modules);
        const std::string key = exact_reservoir_key(inventory, candidates[index].startLeader, pickupOrder);
        ExactReservoirSearchResult result{};
        const auto it = cache.find(key);
        if (it != cache.end()) {
            result = it->second;
            ++summary.cachedReservoirHits;
        } else {
            result = exact_search_small_reservoir_inventory(inventory, candidates[index].startLeader, pickupOrder,
                                                            maxExactReservoirPlayerCards, maxExactReservoirStates);
            cache.emplace(key, result);
            ++summary.uniqueReservoirsTested;
        }
        summary.entries.push_back({index, inventory, result});
        if (result.skippedBySize) {
            ++summary.skippedBySizeCount;
        } else if (result.skippedByEstimate) {
            ++summary.skippedByEstimateCount;
        } else {
            summary.testedStates += result.testedStates;
            summary.repeatedStates += result.repeatedStates;
            summary.finiteStates += result.finiteStates;
            summary.unresolvedStates += result.unresolvedStates;
        }
        if (summary.bestRepeatedCandidateIndex < 0 && result.repeatedStates > 0) {
            summary.bestRepeatedCandidateIndex = index;
        }
    }
    return summary;
}

double cycle_candidate_score(const CycleCandidate& candidate, const Options* options) {
    const int touchedCards = cycle_total_touched_cards(candidate);
    const int rankOverflow = cycle_rank_overflow(candidate);
    const int playerOverflow = cycle_player_overflow(candidate);
    const int playerImbalance = iabs(candidate.playerTotals[0] - candidate.playerTotals[1]);
    const int minPlayerTotal = std::min(candidate.playerTotals[0], candidate.playerTotals[1]);
    const bool inventoryFitsSingleDeck = rankOverflow == 0 && playerOverflow == 0;
    const bool leaderClosed = candidate.nextLeader == candidate.startLeader;
    const bool targetFullBalancedDeck = options != nullptr && target_full_balanced_deck_requested(*options);

    double score = 0.0;
    score -= static_cast<double>(rankOverflow) * 5000.0;
    score -= static_cast<double>(playerOverflow) * 2500.0;
    score -= static_cast<double>(iabs(candidate.netSwing)) * 180.0;
    score -= static_cast<double>(playerImbalance) * (targetFullBalancedDeck ? 36.0 : 24.0);
    if (targetFullBalancedDeck) {
        const int fullnessGap = iabs(26 - candidate.playerTotals[0]) + iabs(26 - candidate.playerTotals[1]);
        score += static_cast<double>(touchedCards) * 14.0;
        score += static_cast<double>(minPlayerTotal) * 40.0;
        score -= static_cast<double>(fullnessGap) * 28.0;
        score += static_cast<double>(candidate.moduleIndices.size()) * 22.0;
    } else {
        score -= static_cast<double>(touchedCards) * 10.0;
        score += static_cast<double>(candidate.moduleIndices.size()) * 18.0;
    }
    score += candidate.couplingScore * 6.0;
    score += leaderClosed ? 900.0 : 0.0;
    score += inventoryFitsSingleDeck ? 300.0 : 0.0;
    return score;
}

bool better_cycle_candidate(const CycleCandidate& lhs, const CycleCandidate& rhs) {
    if (lhs.score != rhs.score) {
        return lhs.score > rhs.score;
    }
    if (cycle_rank_overflow(lhs) != cycle_rank_overflow(rhs)) {
        return cycle_rank_overflow(lhs) < cycle_rank_overflow(rhs);
    }
    if (cycle_player_overflow(lhs) != cycle_player_overflow(rhs)) {
        return cycle_player_overflow(lhs) < cycle_player_overflow(rhs);
    }
    if (lhs.netSwing != rhs.netSwing) {
        return iabs(lhs.netSwing) < iabs(rhs.netSwing);
    }
    if (cycle_total_touched_cards(lhs) != cycle_total_touched_cards(rhs)) {
        return cycle_total_touched_cards(lhs) < cycle_total_touched_cards(rhs);
    }
    if (lhs.moduleIndices.size() != rhs.moduleIndices.size()) {
        return lhs.moduleIndices.size() > rhs.moduleIndices.size();
    }
    return lhs.moduleIndices < rhs.moduleIndices;
}

bool is_closed_cycle_candidate(const CycleCandidate& candidate) {
    return candidate.moduleIndices.size() > 1 && candidate.netSwing == 0 && candidate.nextLeader == candidate.startLeader;
}

void consider_top_cycle(std::vector<CycleCandidate>& topCycles, const CycleCandidate& candidate, const int topK) {
    for (CycleCandidate& existing : topCycles) {
        if (existing.startLeader == candidate.startLeader && existing.moduleIndices == candidate.moduleIndices) {
            if (better_cycle_candidate(candidate, existing)) {
                existing = candidate;
            }
            std::sort(topCycles.begin(), topCycles.end(), [](const CycleCandidate& lhs, const CycleCandidate& rhs) {
                return better_cycle_candidate(lhs, rhs);
            });
            return;
        }
    }
    topCycles.push_back(candidate);
    std::sort(topCycles.begin(), topCycles.end(), [](const CycleCandidate& lhs, const CycleCandidate& rhs) {
        return better_cycle_candidate(lhs, rhs);
    });
    if (static_cast<int>(topCycles.size()) > topK) {
        topCycles.resize(topK);
    }
}

std::vector<std::vector<int>> build_module_neighbor_table(const std::vector<RelativeModule>& modules,
                                                          const int branchFactor) {
    const int limit = std::max(1, std::min(branchFactor, static_cast<int>(modules.size())));
    std::vector<std::vector<int>> neighbors(modules.size());
    std::vector<std::pair<float, int>> scored;
    scored.reserve(modules.size());
    for (std::size_t row = 0; row < modules.size(); ++row) {
        scored.clear();
        for (std::size_t col = 0; col < modules.size(); ++col) {
            scored.emplace_back(coupling_weight(modules[row], modules[col]), static_cast<int>(col));
        }
        std::partial_sort(scored.begin(), scored.begin() + limit, scored.end(),
                          [](const std::pair<float, int>& lhs, const std::pair<float, int>& rhs) {
                              if (lhs.first != rhs.first) {
                                  return lhs.first > rhs.first;
                              }
                              return lhs.second < rhs.second;
                          });
        neighbors[row].reserve(limit);
        for (int index = 0; index < limit; ++index) {
            neighbors[row].push_back(scored[index].second);
        }
    }
    return neighbors;
}

CycleSearchSummary run_cycle_piece_search(const std::vector<RelativeModule>& modules, const Options& options) {
    CycleSearchSummary summary{};
    summary.searchedDepth = options.cycleSearchDepth;
    summary.beamWidth = options.cycleBeamWidth;
    summary.branchFactor = std::max(1, std::min(options.cycleBranchFactor, static_cast<int>(modules.size())));
    summary.exactTopK = options.exactTopK;
    summary.exactTargetPieceCards = options.exactTargetPieceCards;
    summary.exactMaxPieceCards = options.exactMaxPieceCards;
    summary.exactStateCap = options.exactStateCap;
    summary.exactTargetFullBalancedDeck = target_full_balanced_deck_requested(options);
    summary.pickupOrder = options.pickupOrder;
    summary.topCycles.reserve(options.cycleTopK);
    summary.exactTargetCycles.reserve(options.exactTopK);

    const auto startedAt = std::chrono::steady_clock::now();
    const std::vector<std::vector<int>> neighbors = build_module_neighbor_table(modules, summary.branchFactor);
    std::unordered_set<std::string> seenPrimitiveCycleKeys;
    std::unordered_map<std::string, CachedCycleEvaluation> cycleEvaluationCache;
    std::vector<FullDeckFeasibilityProbe> knownBadStructureProbes;
    const bool hasKnownBadStructureProbe = summary.exactTargetFullBalancedDeck && [&]() {
        knownBadStructureProbes.reserve(3);
        const auto append_known_bad_probe = [&](const auto& moduleIndices) {
            if (!full_deck_cycle_sequence_available(moduleIndices, modules)) {
                return;
            }
            const CycleCandidate knownBadCandidate = make_full_deck_cycle_candidate(moduleIndices, modules);
            FullDeckFeasibilityProbe knownBadStructureProbe =
                probe_partial_full_deck_feasibility(knownBadCandidate, modules, options.pickupOrder);
            if (knownBadStructureProbe.periodOneRootRankConflict) {
                knownBadStructureProbes.push_back(std::move(knownBadStructureProbe));
            }
        };
        append_known_bad_probe(known_bad_full_deck_cycle_sequence());
        append_known_bad_probe(known_bad_full_deck_two_trick_swap_sequence_one());
        append_known_bad_probe(known_bad_full_deck_two_trick_swap_sequence_two());
        return !knownBadStructureProbes.empty();
    }();

    std::vector<CycleCandidate> frontier;
    frontier.reserve(modules.size());
    for (std::size_t moduleIndex = 0; moduleIndex < modules.size(); ++moduleIndex) {
        CycleCandidate candidate{};
        candidate.moduleIndices.push_back(static_cast<std::uint32_t>(moduleIndex));
        candidate.startLeader = 0;
        candidate.nextLeader = next_leader_after_module(candidate.startLeader, modules[moduleIndex]);
        candidate.netSwing = net_swing_after_module(candidate.startLeader, modules[moduleIndex]);
        accumulate_cycle_inventory(&candidate, candidate.startLeader, modules[moduleIndex]);
        candidate.score = cycle_candidate_score(candidate, &options);
        if (summary.exactTargetFullBalancedDeck) {
            candidate.score += partial_full_deck_feasibility_bonus(candidate, modules, options.pickupOrder);
        }
        frontier.push_back(std::move(candidate));
    }
    std::sort(frontier.begin(), frontier.end(), [](const CycleCandidate& lhs, const CycleCandidate& rhs) {
        return better_cycle_candidate(lhs, rhs);
    });
    if (static_cast<int>(frontier.size()) > options.cycleBeamWidth) {
        frontier.resize(options.cycleBeamWidth);
    }

    std::vector<CycleCandidate> nextFrontier;
    for (int depth = 2; depth <= options.cycleSearchDepth && !frontier.empty(); ++depth) {
        nextFrontier.clear();
        nextFrontier.reserve(static_cast<std::size_t>(frontier.size()) * summary.branchFactor);
        for (const CycleCandidate& candidate : frontier) {
            const int lastIndex = static_cast<int>(candidate.moduleIndices.back());
            for (const int nextIndex : neighbors[lastIndex]) {
                CycleCandidate next = candidate;
                next.moduleIndices.push_back(static_cast<std::uint32_t>(nextIndex));
                next.couplingScore += coupling_weight(modules[lastIndex], modules[nextIndex]);
                next.netSwing += net_swing_after_module(candidate.nextLeader, modules[nextIndex]);
                accumulate_cycle_inventory(&next, candidate.nextLeader, modules[nextIndex]);
                next.nextLeader = next_leader_after_module(candidate.nextLeader, modules[nextIndex]);
                if (summary.exactTargetFullBalancedDeck && candidate_contains_known_bad_full_deck_family(next)) {
                    continue;
                }
                if (iabs(next.netSwing) > options.cycleSwingLimit) {
                    continue;
                }
                next.score = cycle_candidate_score(next, &options);
                if (is_closed_cycle_candidate(next)) {
                    ++summary.closedCandidates;
                    CycleCandidate normalized = normalize_closed_cycle_candidate(next, modules, &options);
                    if (summary.exactTargetFullBalancedDeck) {
                        const FullDeckFeasibilityProbe normalizedProbe =
                            probe_partial_full_deck_feasibility(normalized, modules, options.pickupOrder);
                        const bool matchesKnownBadStructure =
                            hasKnownBadStructureProbe &&
                            std::any_of(knownBadStructureProbes.begin(), knownBadStructureProbes.end(),
                                        [&](const FullDeckFeasibilityProbe& knownBadStructureProbe) {
                                            return full_deck_probe_matches_known_bad_structure(normalizedProbe,
                                                                                               knownBadStructureProbe);
                                        });
                        if (matchesKnownBadStructure) {
                            continue;
                        }
                        normalized.score += partial_full_deck_feasibility_bonus(normalized, normalizedProbe);
                    }
                    const std::string cycleKey = cycle_candidate_key(normalized);
                    const auto [seenIt, inserted] = seenPrimitiveCycleKeys.emplace(cycleKey);
                    if (!inserted) {
                        ++summary.duplicatePrimitiveCyclesSkipped;
                        continue;
                    }
                    const CycleInventoryProfile inventory = analyze_cycle_inventory(normalized, modules);
                    if (inventory.valid) {
                        ++summary.inventoryValidCycles;
                        consider_top_cycle(summary.topCycles, normalized, options.cycleTopK);
                        CachedCycleEvaluation evaluation{};
                        const auto cacheIt = cycleEvaluationCache.find(cycleKey);
                        if (cacheIt != cycleEvaluationCache.end()) {
                            evaluation = cacheIt->second;
                        } else {
                            evaluation.sketch = synthesize_cycle_deck_sketch(normalized, modules, options.pickupOrder);
                            if (evaluation.sketch.valid) {
                                evaluation.validation =
                                    validate_forward_solution(normalized, evaluation.sketch, options.pickupOrder);
                            }
                            cycleEvaluationCache.emplace(cycleKey, evaluation);
                        }
                        if (summary.exactTargetFullBalancedDeck) {
                            if (evaluation.sketch.valid) {
                                ++summary.exactTargetMatches;
                                consider_top_cycle(summary.exactTargetCycles, normalized, options.exactTopK);
                            }
                        } else if (inventory_matches_target_piece_cards(inventory, options.exactTargetPieceCards)) {
                            ++summary.exactTargetMatches;
                            consider_top_cycle(summary.exactTargetCycles, normalized, options.exactTopK);
                        }
                        if (evaluation.validation.valid) {
                            ++summary.forwardValidatedCycles;
                            if (!summary.hasForwardValidatedCycle ||
                                better_cycle_candidate(normalized, summary.bestForwardValidatedCycle)) {
                                summary.hasForwardValidatedCycle = true;
                                summary.bestForwardValidatedCycle = normalized;
                                summary.bestForwardValidatedSketch = evaluation.sketch;
                                summary.bestForwardValidation = evaluation.validation;
                            }
                        }
                    }
                }
                nextFrontier.push_back(std::move(next));
            }
        }
        std::unordered_map<PartialCycleSignature, CycleCandidate, PartialCycleSignatureHasher> compressedFrontier;
        compressedFrontier.reserve(nextFrontier.size());
        for (CycleCandidate& candidate : nextFrontier) {
            const PartialCycleSignature signature = partial_cycle_signature(candidate);
            const auto [it, inserted] = compressedFrontier.emplace(signature, candidate);
            if (!inserted) {
                if (better_cycle_candidate(candidate, it->second)) {
                    it->second = std::move(candidate);
                }
                ++summary.frontierCandidatesCollapsed;
            }
        }
        nextFrontier.clear();
        nextFrontier.reserve(compressedFrontier.size());
        for (auto& [signature, candidate] : compressedFrontier) {
            if (summary.exactTargetFullBalancedDeck) {
                candidate.score += partial_full_deck_feasibility_bonus(candidate, modules, options.pickupOrder);
            }
            nextFrontier.push_back(std::move(candidate));
        }
        std::sort(nextFrontier.begin(), nextFrontier.end(), [](const CycleCandidate& lhs, const CycleCandidate& rhs) {
            return better_cycle_candidate(lhs, rhs);
        });
        if (static_cast<int>(nextFrontier.size()) > options.cycleBeamWidth) {
            nextFrontier.resize(options.cycleBeamWidth);
        }
        frontier.swap(nextFrontier);
    }

    summary.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startedAt).count();
    return summary;
}

bool parse_int_arg(const char* text, int* outValue) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    *outValue = static_cast<int>(value);
    return true;
}

bool parse_u64_arg(const char* text, unsigned long long* outValue) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    *outValue = value;
    return true;
}

bool parse_pickup_order_arg(const char* text, PickupOrder* outValue) {
    const std::string_view value = text;
    if (value == "play") {
        *outValue = kPickupPlayOrder;
        return true;
    }
    if (value == "reverse") {
        *outValue = kPickupReverseOrder;
        return true;
    }
    return false;
}

Options parse_options(const int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view arg = argv[index];
        auto require_value = [&](int* outValue) {
            if (index + 1 >= argc || !parse_int_arg(argv[index + 1], outValue)) {
                std::cerr << "Invalid value for " << arg << std::endl;
                std::exit(1);
            }
            ++index;
        };
        auto require_u64_value = [&](unsigned long long* outValue) {
            if (index + 1 >= argc || !parse_u64_arg(argv[index + 1], outValue)) {
                std::cerr << "Invalid value for " << arg << std::endl;
                std::exit(1);
            }
            ++index;
        };
        auto require_pickup_order = [&](PickupOrder* outValue) {
            if (index + 1 >= argc || !parse_pickup_order_arg(argv[index + 1], outValue)) {
                std::cerr << "Invalid value for " << arg << ": expected play or reverse" << std::endl;
                std::exit(1);
            }
            ++index;
        };
        if (arg == "--max-expansions") {
            require_value(&options.maxExpansions);
        } else if (arg == "--max-module-depth") {
            require_value(&options.maxModuleDepth);
        } else if (arg == "--max-module-cards") {
            require_value(&options.maxModuleCards);
        } else if (arg == "--cycle-search-depth") {
            require_value(&options.cycleSearchDepth);
        } else if (arg == "--cycle-beam-width") {
            require_value(&options.cycleBeamWidth);
        } else if (arg == "--cycle-branch-factor") {
            require_value(&options.cycleBranchFactor);
        } else if (arg == "--cycle-top-k") {
            require_value(&options.cycleTopK);
        } else if (arg == "--exact-top-k") {
            require_value(&options.exactTopK);
        } else if (arg == "--exact-target-piece-cards") {
            require_value(&options.exactTargetPieceCards);
        } else if (arg == "--exact-target-full-balanced-deck") {
            options.exactTargetFullBalancedDeck = true;
        } else if (arg == "--exact-max-piece-cards") {
            require_value(&options.exactMaxPieceCards);
        } else if (arg == "--cycle-swing-limit") {
            require_value(&options.cycleSwingLimit);
        } else if (arg == "--child-limit") {
            require_value(&options.childLimit);
        } else if (arg == "--hash-slots") {
            require_value(&options.hashSlots);
        } else if (arg == "--eigen-iters") {
            require_value(&options.eigenIterations);
        } else if (arg == "--combination-scan") {
            require_u64_value(&options.combinationScanCount);
        } else if (arg == "--scan-batch-size") {
            require_value(&options.scanBatchSize);
        } else if (arg == "--scan-top-k") {
            require_value(&options.scanTopK);
        } else if (arg == "--trajectory-cap") {
            require_value(&options.scanTrajectoryCap);
        } else if (arg == "--scan-retries") {
            require_value(&options.scanModuleRetries);
        } else if (arg == "--scan-seed") {
            require_u64_value(&options.combinationSeed);
        } else if (arg == "--exact-state-cap") {
            require_u64_value(&options.exactStateCap);
        } else if (arg == "--pickup-order") {
            require_pickup_order(&options.pickupOrder);
        } else if (arg == "--pickup-regression-demo") {
            options.runPickupRegressionDemo = true;
        } else if (arg == "--print-modules") {
            options.printModules = true;
        } else if (arg == "--no-eigen") {
            options.runEigenDemo = false;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            std::exit(1);
        }
    }
    options.cycleSearchDepth = std::max(0, options.cycleSearchDepth);
    options.cycleBeamWidth = std::max(1, options.cycleBeamWidth);
    options.cycleBranchFactor = std::max(1, options.cycleBranchFactor);
    options.cycleTopK = std::max(1, options.cycleTopK);
    options.exactTopK = std::max(1, options.exactTopK);
    options.exactTargetPieceCards = std::max(0, options.exactTargetPieceCards);
    options.exactMaxPieceCards = std::max(1, options.exactMaxPieceCards);
    options.cycleSwingLimit = std::max(0, options.cycleSwingLimit);
    options.exactStateCap = std::max(1ULL, options.exactStateCap);
    options.scanTopK = std::max(1, options.scanTopK);
    options.scanBatchSize = std::max(1, options.scanBatchSize);
    options.scanModuleRetries = std::max(1, options.scanModuleRetries);
    options.scanTrajectoryCap = std::max(1, std::min(options.scanTrajectoryCap, kMaxScanHistory));
    return options;
}

void print_module_table(const std::vector<RelativeModule>& modules) {
    for (std::size_t index = 0; index < modules.size(); ++index) {
        std::cout << std::setw(3) << index << "  " << module_to_string(modules[index]) << std::endl;
    }
}

std::string bytes_to_string(const std::size_t bytes) {
    static constexpr const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double value = static_cast<double>(bytes);
    int unitIndex = 0;
    while (value >= 1024.0 && unitIndex < 4) {
        value /= 1024.0;
        ++unitIndex;
    }
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(unitIndex == 0 ? 0 : 2) << value << ' ' << kUnits[unitIndex];
    return stream.str();
}

std::string counts_to_string_int(const int* counts) {
    std::ostringstream stream;
    stream << "S:" << counts[kSpot] << " J:" << counts[kJack] << " Q:" << counts[kQueen] << " K:" << counts[kKing]
           << " A:" << counts[kAce];
    return stream.str();
}

std::string ranks_to_string(const std::vector<std::uint8_t>& ranks) {
    std::string output;
    output.reserve(ranks.size());
    for (const std::uint8_t rank : ranks) {
        output.push_back(rank_symbol(rank));
    }
    return output;
}

const char* build_failure_label(const BuildFailureReason reason) {
    switch (reason) {
    case kBuildOk:
        return "ok";
    case kBuildInvalidTotals:
        return "invalid-totals";
    case kBuildInventoryExceeded:
        return "inventory-exceeded";
    case kBuildFrontOverflow:
        return "front-overflow";
    case kBuildDeckTotalMismatch:
        return "deck-total-mismatch";
    case kBuildReplayMismatch:
        return "replay-mismatch";
    default:
        return "unknown";
    }
}

FrontierAnalysis analyze_frontier(const SearchState& state, const std::vector<RelativeModule>& modules,
                                  const PickupOrder pickupOrder) {
    FrontierAnalysis analysis{};
    analysis.remainingSpots = static_cast<int>(kCardLimits[kSpot]) - static_cast<int>(state.knownCounts[kSpot]);
    for (int rank = kJack; rank < kRankCount; ++rank) {
        analysis.remainingFaces += static_cast<int>(kCardLimits[rank]) - static_cast<int>(state.knownCounts[rank]);
    }
    analysis.maxAdditionalTricksByFaces = std::max(0, analysis.remainingFaces);
    analysis.frontHeadroom[0] = kMaxPackedCards - static_cast<int>(state.decks[0].length);
    analysis.frontHeadroom[1] = kMaxPackedCards - static_cast<int>(state.decks[1].length);

    for (const RelativeModule& module : modules) {
        const BuildFailureReason reason = diagnose_predecessor_failure(state, module, kCardLimits.data(), pickupOrder);
        if (reason == kBuildOk) {
            ++analysis.validModules;
        } else {
            ++analysis.failureCounts[reason];
        }
    }
    return analysis;
}

void print_frontier_analysis(const FrontierAnalysis& analysis, const SearchState& state) {
    std::cout << "Best-result frontier analysis:" << std::endl;
    std::cout << "  valid predecessor modules=" << analysis.validModules << std::endl;
    std::cout << "  remaining face inventory=" << analysis.remainingFaces
              << ", remaining spot inventory=" << analysis.remainingSpots << std::endl;
    std::cout << "  front headroom P1/P2=" << analysis.frontHeadroom[0] << '/' << analysis.frontHeadroom[1]
              << ", theoretical max depth under current model="
              << (static_cast<int>(state.depth) + analysis.maxAdditionalTricksByFaces) << std::endl;
    for (int reason = 1; reason < kBuildFailureCount; ++reason) {
        std::cout << "  rejected by " << build_failure_label(static_cast<BuildFailureReason>(reason)) << '='
                  << analysis.failureCounts[reason] << std::endl;
    }
}

void print_combination_trace(const CombinationResult& result, const std::vector<RelativeModule>& modules,
                             const PickupOrder pickupOrder) {
    SearchState current = build_terminal_sink();
    std::cout << "  Trace:" << std::endl;
    for (int index = 0; index < result.storedTraceLength; ++index) {
        const std::uint32_t moduleIndex = result.moduleTrace[index];
        if (moduleIndex >= modules.size()) {
            std::cout << "    " << (index + 1) << ". invalid module index " << moduleIndex << std::endl;
            return;
        }
        SearchState next{};
        if (!build_predecessor(current, modules[moduleIndex], kCardLimits.data(), pickupOrder, &next)) {
            std::cout << "    " << (index + 1) << ". replay failed for module " << moduleIndex << std::endl;
            return;
        }
        std::cout << "    " << std::setw(2) << (index + 1) << ". module=" << moduleIndex << ' '
                  << module_to_string(modules[moduleIndex]) << " => " << state_to_string(next) << std::endl;
        current = next;
    }
    if (result.traceTruncated != 0) {
        std::cout << "    ... trace truncated after " << result.storedTraceLength << " stored tricks" << std::endl;
    }
}

void print_cycle_trace_with_title(const char* title, const CycleCandidate& candidate,
                                  const std::vector<RelativeModule>& modules) {
    const int limit = std::min<int>(static_cast<int>(candidate.moduleIndices.size()), kPrintedCycleTraceLimit);
    std::uint8_t currentLeader = candidate.startLeader;
    std::int32_t netSwing = 0;
    std::cout << "  " << title << ':' << std::endl;
    for (int index = 0; index < limit; ++index) {
        const std::uint32_t moduleIndex = candidate.moduleIndices[index];
        if (moduleIndex >= modules.size()) {
            std::cout << "    " << (index + 1) << ". invalid module index " << moduleIndex << std::endl;
            return;
        }
        const RelativeModule& module = modules[moduleIndex];
        netSwing += net_swing_after_module(currentLeader, module);
        currentLeader = next_leader_after_module(currentLeader, module);
        std::cout << "    " << std::setw(2) << (index + 1) << ". module=" << moduleIndex << ' '
                  << module_to_string(module) << " => next=P" << static_cast<int>(currentLeader + 1)
                  << " cumulative-swing=" << netSwing << std::endl;
    }
    if (static_cast<int>(candidate.moduleIndices.size()) > limit) {
        std::cout << "    ... trace truncated after " << limit << " of " << candidate.moduleIndices.size()
                  << " cycle tricks" << std::endl;
    }
}

void print_cycle_trace(const CycleCandidate& candidate, const std::vector<RelativeModule>& modules) {
    print_cycle_trace_with_title("Best cycle trace", candidate, modules);
}

void print_synthesized_cycle_deck_sketch(const SynthesizedDeckSketch& sketch) {
    if (!sketch.valid) {
        std::cout << "  Deck sketch: unable to synthesize a forward-validatable 26/26 arrangement for this cycle" << std::endl;
        return;
    }
    std::cout << "  Exact repeating reservoir:" << std::endl;
    std::cout << "    closes after " << sketch.exactPeriodMultiplier << " primitive cycle repeat(s)" << std::endl;
    std::cout << "    P1 touched cards inside the exact loop: " << ranks_to_string(sketch.activeDecks[0]) << std::endl;
    std::cout << "    P2 touched cards inside the exact loop: " << ranks_to_string(sketch.activeDecks[1]) << std::endl;
    std::cout << "  Example full 26/26 validation deck:" << std::endl;
    std::cout << "    meaning: the touched cards above are the exact repeating reservoir; the remaining cards stay buried outside the validated loop" << std::endl;
    std::cout << "    P1: " << ranks_to_string(sketch.decks[0]) << std::endl;
    std::cout << "    P2: " << ranks_to_string(sketch.decks[1]) << std::endl;
    std::cout << "    cards left outside the repeating reservoir: {" << counts_to_string_int(sketch.fillerCounts) << "}"
              << std::endl;
}

void print_plain_language_scan_summary(const ScanSummary& summary) {
    std::cout << "Plain-English Summary:" << std::endl;
    std::cout << "  We tested " << summary.tested << " backward game fragments looking for long runs from the chosen endgame sink." << std::endl;
    std::cout << "  Reverse predecessor replay assumed pickup-order=" << pickup_order_name(summary.pickupOrder)
              << "." << std::endl;
    if (!summary.topResults.empty()) {
        const CombinationResult& best = summary.topResults.front();
        std::cout << "  The best fragment lasted " << best.tricks << " tricks before this model ran out of legal predecessor moves." << std::endl;
    }
    std::cout << "  This scan is a short-range diagnostic tool. It cannot reach very long games once all 16 face cards have been materialized in the current reverse-prefix model." << std::endl;
}

void print_plain_language_cycle_summary(const CycleSearchSummary& summary, const std::vector<RelativeModule>& modules,
                                        const ExactReservoirBatchSummary* exactReservoirBatch) {
    std::cout << "Plain-English Summary:" << std::endl;
    std::cout << "  We searched for small repeating trick patterns that can be looped again and again instead of walking backward from a fixed ending." << std::endl;
    std::cout << "  Exact replay assumed pickup-order=" << pickup_order_name(summary.pickupOrder) << "." << std::endl;
    if (!summary.topCycles.empty()) {
        const CycleCandidate& best = summary.topCycles.front();
        const unsigned long long repeatsFor10k =
            (10000ULL + static_cast<unsigned long long>(best.moduleIndices.size()) - 1ULL) /
            static_cast<unsigned long long>(best.moduleIndices.size());
        const bool retainedTopSetProvenFinite =
            exactReservoirBatch != nullptr && exactReservoirBatch->testedStates > 0 && exactReservoirBatch->repeatedStates == 0 &&
            exactReservoirBatch->unresolvedStates == 0 && exactReservoirBatch->skippedBySizeCount == 0 &&
            exactReservoirBatch->skippedByEstimateCount == 0;
        if (retainedTopSetProvenFinite) {
            std::cout << "  The strongest retained heuristic microcycle is " << best.moduleIndices.size()
                      << " tricks long, but exact checking shows the retained top candidates do not realize it as a repeated full-deck state." << std::endl;
        } else {
            std::cout << "  The strongest retained repeating pattern is " << best.moduleIndices.size()
                      << " tricks long, and repeating it about " << repeatsFor10k
                      << " times reaches at least 10,000 tricks." << std::endl;
        }
        const CycleInventoryProfile inventory = analyze_cycle_inventory(best, modules);
        std::cout << "  One period of that pattern fits inside a legal 52-card deck footprint of "
                  << inventory.playerTotals[0] << "/" << inventory.playerTotals[1] << " cards for P1/P2." << std::endl;
        if (exactReservoirBatch != nullptr && exactReservoirBatch->testedStates > 0) {
            if (exactReservoirBatch->repeatedStates == 0 && exactReservoirBatch->unresolvedStates == 0 &&
                exactReservoirBatch->skippedBySizeCount == 0 && exactReservoirBatch->skippedByEstimateCount == 0) {
                std::cout << "  We exhaustively checked " << exactReservoirBatch->testedStates
                          << " exact deck states across the retained top candidates, and every one of them ended finitely." << std::endl;
            } else if (exactReservoirBatch->repeatedStates == 0) {
                std::cout << "  Among the retained top candidates that fit the current exact-state budget, none produced a repeated full-deck state." << std::endl;
            }
        }
        if (summary.hasForwardValidatedCycle) {
            const CycleCandidate& concrete = summary.bestForwardValidatedCycle;
            if (better_cycle_candidate(best, concrete) && best.moduleIndices != concrete.moduleIndices) {
                std::cout << "  The raw #1 microcycle is still heuristic, but a lower-ranked candidate does survive exact forward replay." << std::endl;
            } else {
                std::cout << "  We then built a concrete full deck for that same top candidate and ran it forward." << std::endl;
            }
            std::cout << "  That concrete solution uses a " << concrete.moduleIndices.size() << "-trick microcycle and "
                      << summary.bestForwardValidatedSketch.exactPeriodMultiplier
                      << " microcycle repeat(s) per exact full-deck loop." << std::endl;
            std::cout << "  Result: " << summary.bestForwardValidation.summary << std::endl;
        } else {
            std::cout << "  We do not yet have a concrete forward replay among the inventory-valid candidates from this run." << std::endl;
        }
    } else {
        std::cout << "  This run did not find a closed repeating pattern under the current search limits." << std::endl;
    }
    std::cout << "  These are cycle-piece candidates: strong evidence for repeatable behavior, but not yet a full proof that every reservoir order detail has been solved." << std::endl;
}

void print_forward_validation_summary(const ForwardValidationResult& validation) {
    std::cout << "  Forward replay check:" << std::endl;
    if (!validation.valid) {
        std::cout << "    status: not validated" << std::endl;
        std::cout << "    detail: " << validation.summary << std::endl;
        return;
    }
    std::cout << "    infinite-type: " << (validation.repeated ? validation.infiniteType : "finite") << std::endl;
    std::cout << "    actual forward tricks: " << validation.tricks << std::endl;
    std::cout << "    actual forward card plays: " << validation.cardPlays << std::endl;
    if (validation.repeated) {
        std::cout << "    repeated after: " << validation.repeatedAfterTricks << " tricks / "
                  << validation.repeatedAfterCardPlays << " card plays" << std::endl;
    }
    if (validation.ended) {
        std::cout << "    reached terminal end: yes, winner=P" << (validation.winner + 1) << std::endl;
    } else {
        std::cout << "    reached terminal end: no" << std::endl;
    }
    std::cout << "    detail: " << validation.summary << std::endl;
}

void print_exact_reservoir_search_summary(const ExactReservoirSearchResult& result) {
    std::cout << "  Exact reservoir search:" << std::endl;
    if (!result.attempted) {
        std::cout << "    status: not attempted" << std::endl;
        return;
    }
    if (result.skippedBySize) {
        std::cout << "    status: skipped" << std::endl;
        std::cout << "    detail: reservoir is larger than the current exact-search budget of "
                  << result.maxPlayerCards << '/' << result.maxPlayerCards << " piece cards" << std::endl;
        return;
    }
    if (result.skippedByEstimate) {
        std::cout << "    status: skipped" << std::endl;
        std::cout << "    detail: estimated exact state count " << result.estimatedStates
                  << " exceeds the current exhaustive search cap" << std::endl;
        return;
    }
    std::cout << "    estimated exact states: " << result.estimatedStates << std::endl;
    std::cout << "    tested exact states: " << result.testedStates << std::endl;
    std::cout << "    repeated full-state cycles: " << result.repeatedStates << std::endl;
    std::cout << "    finite terminal games: " << result.finiteStates << std::endl;
    std::cout << "    unresolved within cap: " << result.unresolvedStates << std::endl;
    if (result.exampleRepeatedValidation.valid) {
        std::cout << "    example repeating P1 deck: " << ranks_to_string(result.exampleRepeatedDecks[0]) << std::endl;
        std::cout << "    example repeating P2 deck: " << ranks_to_string(result.exampleRepeatedDecks[1]) << std::endl;
        std::cout << "    example detail: " << result.exampleRepeatedValidation.summary << std::endl;
    }
}

void print_exact_reservoir_batch_summary(const ExactReservoirBatchSummary& summary, const char* title) {
    std::cout << "  " << title << std::endl;
    std::cout << "    unique reservoirs tested: " << summary.uniqueReservoirsTested << std::endl;
    std::cout << "    cached reservoir hits: " << summary.cachedReservoirHits << std::endl;
    if (summary.testedStates > 0) {
        std::cout << "    aggregate exact states tested: " << summary.testedStates << std::endl;
        std::cout << "    aggregate repeated=" << summary.repeatedStates << " finite=" << summary.finiteStates
                  << " unresolved=" << summary.unresolvedStates << std::endl;
        if (summary.repeatedStates == 0 && summary.unresolvedStates == 0 && summary.skippedBySizeCount == 0 &&
            summary.skippedByEstimateCount == 0) {
            std::cout << "    aggregate verdict: every exact state tested here was finite" << std::endl;
        }
    }
    for (const ExactReservoirBatchEntry& entry : summary.entries) {
        std::cout << "    candidate #" << (entry.candidateIndex + 1) << " piece-cards=" << entry.inventory.playerTotals[0]
                  << '/' << entry.inventory.playerTotals[1] << " ranks{" << counts_to_string_int(entry.inventory.rankCounts)
                  << "}";
        if (!entry.result.attempted) {
            std::cout << " status=not-attempted" << std::endl;
            continue;
        }
        if (entry.result.skippedBySize) {
            std::cout << " status=skipped(size)" << std::endl;
            continue;
        }
        if (entry.result.skippedByEstimate) {
            std::cout << " status=skipped(estimate=" << entry.result.estimatedStates << ")" << std::endl;
            continue;
        }
        std::cout << " exact-states=" << entry.result.testedStates << " repeated=" << entry.result.repeatedStates
                  << " finite=" << entry.result.finiteStates << " unresolved=" << entry.result.unresolvedStates
                  << std::endl;
    }
    if (summary.bestRepeatedCandidateIndex >= 0) {
        std::cout << "    best exact repeating candidate: #" << (summary.bestRepeatedCandidateIndex + 1) << std::endl;
    } else if (summary.testedStates > 0 && summary.repeatedStates == 0) {
        std::cout << "    exact repeating candidates in this set: none" << std::endl;
    }
}

void print_targeted_full_balanced_deck_summary(const CycleSearchSummary& summary,
                                               const std::vector<RelativeModule>& modules) {
    std::cout << "  Targeted full balanced deck:" << std::endl;
    std::cout << "    requested deck footprint: 26/26" << std::endl;
    std::cout << "    matching concrete 26/26 deck sketches seen: " << summary.exactTargetMatches << std::endl;
    std::cout << "    retained targeted candidates: " << summary.exactTargetCycles.size() << std::endl;
    if (summary.exactTargetCycles.empty()) {
        std::cout << "    exact status: no matching concrete 26/26 candidates retained" << std::endl;
        const int diagnosticLimit = std::min<int>(3, static_cast<int>(summary.topCycles.size()));
        struct FailedSiblingDiagnostic {
            int candidateIndex = -1;
            const CycleCandidate* candidate = nullptr;
            FullDeckSketchDiagnostic diagnostic;
        };
        std::vector<FailedSiblingDiagnostic> siblingDiagnostics;
        siblingDiagnostics.reserve(2);
        if (diagnosticLimit > 0) {
            std::cout << "    top failed concrete-sketch diagnostics:" << std::endl;
        }
        for (int index = 0; index < diagnosticLimit; ++index) {
            const CycleCandidate& candidate = summary.topCycles[index];
            const CycleInventoryProfile inventory = analyze_cycle_inventory(candidate, modules);
            FullDeckSketchDiagnostic diagnostic{};
            const SynthesizedDeckSketch sketch =
                synthesize_cycle_deck_sketch_with_diagnostic(candidate, modules, summary.pickupOrder, &diagnostic);
            if (index == 0) {
                std::cout << "    closest so far: candidate #1 cycle-tricks=" << candidate.moduleIndices.size()
                          << " piece-cards=" << inventory.playerTotals[0] << '/' << inventory.playerTotals[1]
                          << " failed-at="
                          << (sketch.valid ? "valid" : full_deck_sketch_failure_label(diagnostic.reason));
                if (!sketch.valid) {
                    std::cout << " detail=" << full_deck_sketch_failure_detail(diagnostic);
                }
                std::cout << std::endl;
            }
            std::cout << "      candidate #" << (index + 1) << " piece-cards=" << inventory.playerTotals[0] << '/'
                      << inventory.playerTotals[1] << " sketch="
                      << (sketch.valid ? "valid" : full_deck_sketch_failure_label(diagnostic.reason));
            if (!sketch.valid) {
                std::cout << " detail=" << full_deck_sketch_failure_detail(diagnostic);
            }
            std::cout << std::endl;
            if (index == 0 && !sketch.valid && diagnostic.reason == kSketchRootRankConflict &&
                !diagnostic.rootMemberTokens.empty()) {
                std::cout << "      root-members: " << full_deck_sketch_root_members_detail(diagnostic)
                          << std::endl;
                if (diagnostic.closureConflictSlotToken >= 0 && diagnostic.closureConflictMappedToken >= 0) {
                    std::cout << "      first contradictory closure merge: "
                              << full_deck_sketch_closure_conflict_detail(diagnostic) << std::endl;
                }
                if (!diagnostic.closureConflicts.empty()) {
                    std::cout << "      contradictory closure merges:" << std::endl;
                    for (std::size_t closureIndex = 0; closureIndex < diagnostic.closureConflicts.size(); ++closureIndex) {
                        std::cout << "        " << (closureIndex + 1) << ". "
                                  << full_deck_sketch_closure_conflict_detail(
                                         diagnostic.closureConflicts[closureIndex])
                                  << std::endl;
                    }
                }
                print_cycle_trace_with_title("Failed concrete-sketch cycle trace", candidate, modules);
            }
            if (!sketch.valid && diagnostic.reason == kSketchRootRankConflict && siblingDiagnostics.size() < 2) {
                siblingDiagnostics.push_back({index + 1, &candidate, diagnostic});
            }
        }
        if (siblingDiagnostics.size() == 2) {
            print_full_deck_sketch_family_comparison(siblingDiagnostics[0].candidateIndex,
                                                     siblingDiagnostics[0].diagnostic,
                                                     siblingDiagnostics[1].candidateIndex,
                                                     siblingDiagnostics[1].diagnostic);
            if (siblingDiagnostics[0].candidate != nullptr && siblingDiagnostics[1].candidate != nullptr) {
                print_cycle_module_substitution_comparison(
                    "candidate #" + std::to_string(siblingDiagnostics[0].candidateIndex),
                    *siblingDiagnostics[0].candidate,
                    "candidate #" + std::to_string(siblingDiagnostics[1].candidateIndex),
                    *siblingDiagnostics[1].candidate, modules);
            }
        }
        if (!siblingDiagnostics.empty() && known_bad_full_deck_cycle_available(modules)) {
            FullDeckSketchDiagnostic knownBadDiagnostic{};
            const CycleCandidate knownBadCandidate = make_known_bad_full_deck_cycle_candidate(modules);
            synthesize_cycle_deck_sketch_with_diagnostic(knownBadCandidate, modules, summary.pickupOrder,
                                                         &knownBadDiagnostic);
            if (knownBadDiagnostic.reason == kSketchRootRankConflict && !knownBadDiagnostic.rootMemberTokens.empty()) {
                print_full_deck_sketch_family_comparison_with_labels(
                    "candidate #" + std::to_string(siblingDiagnostics.front().candidateIndex),
                    siblingDiagnostics.front().diagnostic,
                    "pruned bad family", knownBadDiagnostic, "comparison against pruned bad family");
            }
        }
        return;
    }

    unsigned long long repeatedCount = 0;
    unsigned long long finiteCount = 0;
    unsigned long long unresolvedCount = 0;
    struct TargetedFullDeckKpiLeader {
        int candidateIndex = -1;
        const CycleCandidate* candidate = nullptr;
        CycleInventoryProfile inventory;
        SynthesizedDeckSketch sketch;
        ForwardValidationResult validation;
    };
    auto better_targeted_full_deck_kpi_leader = [](const TargetedFullDeckKpiLeader& lhs,
                                                   const TargetedFullDeckKpiLeader& rhs) {
        const bool lhsNonRepeating = !lhs.validation.repeated;
        const bool rhsNonRepeating = !rhs.validation.repeated;
        if (lhsNonRepeating != rhsNonRepeating) {
            return lhsNonRepeating;
        }
        if (lhs.validation.tricks != rhs.validation.tricks) {
            return lhs.validation.tricks > rhs.validation.tricks;
        }
        if (lhs.validation.cardPlays != rhs.validation.cardPlays) {
            return lhs.validation.cardPlays > rhs.validation.cardPlays;
        }
        if (lhs.validation.ended != rhs.validation.ended) {
            return lhs.validation.ended;
        }
        if (lhs.candidate != nullptr && rhs.candidate != nullptr &&
            lhs.candidate->moduleIndices.size() != rhs.candidate->moduleIndices.size()) {
            return lhs.candidate->moduleIndices.size() > rhs.candidate->moduleIndices.size();
        }
        return lhs.candidateIndex < rhs.candidateIndex;
    };
    bool hasKpiLeader = false;
    TargetedFullDeckKpiLeader kpiLeader{};
    for (std::size_t index = 0; index < summary.exactTargetCycles.size(); ++index) {
        const CycleCandidate& candidate = summary.exactTargetCycles[index];
        const CycleInventoryProfile inventory = analyze_cycle_inventory(candidate, modules);
        const SynthesizedDeckSketch sketch = synthesize_cycle_deck_sketch(candidate, modules, summary.pickupOrder);
        const ForwardValidationResult validation = validate_forward_solution(candidate, sketch, summary.pickupOrder);
        if (validation.repeated) {
            ++repeatedCount;
        } else if (validation.ended) {
            ++finiteCount;
        } else {
            ++unresolvedCount;
        }
        const TargetedFullDeckKpiLeader candidateLeader = {
            static_cast<int>(index + 1),
            &candidate,
            inventory,
            sketch,
            validation,
        };
        if (!hasKpiLeader || better_targeted_full_deck_kpi_leader(candidateLeader, kpiLeader)) {
            kpiLeader = candidateLeader;
            hasKpiLeader = true;
        }
        std::cout << "    candidate #" << (index + 1) << " cycle-tricks=" << candidate.moduleIndices.size()
                  << " piece-cards=" << inventory.playerTotals[0] << '/' << inventory.playerTotals[1]
                  << " full-deck-loop-repeats=" << sketch.exactPeriodMultiplier
                  << " forward-status=" << forward_validation_status_label(validation) << std::endl;
    }
    std::cout << "    aggregate repeated=" << repeatedCount << " finite=" << finiteCount
              << " unresolved=" << unresolvedCount << std::endl;
    if (repeatedCount == 0) {
        std::cout << "    exact repeating candidates in this set: none" << std::endl;
    }
    if (hasKpiLeader && kpiLeader.candidate != nullptr) {
        std::cout << "    KPI leader: candidate #" << kpiLeader.candidateIndex
                  << " cycle-tricks=" << kpiLeader.candidate->moduleIndices.size()
                  << " piece-cards=" << kpiLeader.inventory.playerTotals[0] << '/'
                  << kpiLeader.inventory.playerTotals[1]
                  << " forward-status=" << forward_validation_status_label(kpiLeader.validation)
                  << " tricks=" << kpiLeader.validation.tricks
                  << " card-plays=" << kpiLeader.validation.cardPlays << std::endl;
        if (kpiLeader.validation.repeated) {
            std::cout << "    repeated after: " << kpiLeader.validation.repeatedAfterTricks << " tricks / "
                      << kpiLeader.validation.repeatedAfterCardPlays << " card plays" << std::endl;
        }
        std::cout << "    exact P1 deck: " << ranks_to_string(kpiLeader.sketch.decks[0]) << std::endl;
        std::cout << "    exact P2 deck: " << ranks_to_string(kpiLeader.sketch.decks[1]) << std::endl;
        std::cout << "    KPI detail: " << kpiLeader.validation.summary << std::endl;
    }
}

void print_cycle_search_summary(const CycleSearchSummary& summary, const std::vector<RelativeModule>& modules) {
    ExactReservoirBatchSummary exactReservoirBatch{};
    if (!summary.topCycles.empty()) {
        exactReservoirBatch = evaluate_exact_small_reservoir_batch(summary.topCycles, modules, summary.pickupOrder,
                                                                   summary.exactTopK, summary.exactMaxPieceCards,
                                                                   summary.exactStateCap);
    }
    print_plain_language_cycle_summary(summary, modules, summary.topCycles.empty() ? nullptr : &exactReservoirBatch);
    std::cout << "Cycle-piece search:" << std::endl;
    std::cout << "  searched depth=" << summary.searchedDepth << " beam-width=" << summary.beamWidth
              << " branch-factor=" << summary.branchFactor << std::endl;
    std::cout << "  exact pickup-order=" << pickup_order_name(summary.pickupOrder) << std::endl;
    std::cout << std::fixed << std::setprecision(3) << "  elapsed=" << summary.elapsedSeconds << " s"
              << std::endl;
    std::cout << "  closed candidates seen=" << summary.closedCandidates
              << ", unique inventory-valid primitive cycles=" << summary.inventoryValidCycles
              << ", duplicate primitive closures skipped=" << summary.duplicatePrimitiveCyclesSkipped
              << ", frontier candidates collapsed=" << summary.frontierCandidatesCollapsed
              << ", forward-valid exact cycles=" << summary.forwardValidatedCycles << std::endl;
    if (summary.topCycles.empty()) {
        std::cout << "  no closed module cycles found under the current beam limits" << std::endl;
        return;
    }
    std::cout << "  top closed cycle candidates:" << std::endl;
    for (std::size_t index = 0; index < summary.topCycles.size(); ++index) {
        const CycleCandidate& candidate = summary.topCycles[index];
        const CycleInventoryProfile inventory = analyze_cycle_inventory(candidate, modules);
        const unsigned long long repeatsFor10k =
            (10000ULL + static_cast<unsigned long long>(candidate.moduleIndices.size()) - 1ULL) /
            static_cast<unsigned long long>(candidate.moduleIndices.size());
        std::cout << "  " << (index + 1) << ". cycle-tricks=" << candidate.moduleIndices.size()
                  << " repeat-x=" << repeatsFor10k << " => "
                  << (repeatsFor10k * static_cast<unsigned long long>(candidate.moduleIndices.size()))
                  << " tricks net-swing=" << candidate.netSwing << " start=P"
                  << static_cast<int>(candidate.startLeader + 1) << " piece-cards=" << inventory.playerTotals[0]
                  << '/' << inventory.playerTotals[1] << " ranks{" << counts_to_string_int(inventory.rankCounts)
                  << "} score=" << std::fixed << std::setprecision(2) << candidate.score << std::endl;
    }
    const CycleCandidate& explainedCandidate =
        summary.hasForwardValidatedCycle ? summary.bestForwardValidatedCycle : summary.topCycles.front();
    const SynthesizedDeckSketch sketch =
        summary.hasForwardValidatedCycle ? summary.bestForwardValidatedSketch
                                        : synthesize_cycle_deck_sketch(explainedCandidate, modules, summary.pickupOrder);
    const ForwardValidationResult validation =
        summary.hasForwardValidatedCycle ? summary.bestForwardValidation
                                        : validate_forward_solution(explainedCandidate, sketch, summary.pickupOrder);
    const ExactReservoirSearchResult exactReservoirResult =
        exact_search_small_reservoir(explainedCandidate, modules, summary.pickupOrder, summary.exactMaxPieceCards,
                                     summary.exactStateCap);
    std::cout << "  Top solution explained:" << std::endl;
    if (summary.hasForwardValidatedCycle) {
        std::cout << "    using the strongest exact forward-validatable cycle found in this run" << std::endl;
    } else {
        std::cout << "    using retained candidate #: 1" << std::endl;
    }
    std::cout << "    candidate trick-period: " << explainedCandidate.moduleIndices.size() << std::endl;
    std::cout << "    projected long-run size: at least 10000 tricks by repetition" << std::endl;
    print_forward_validation_summary(validation);
    print_exact_reservoir_search_summary(exactReservoirResult);
    print_exact_reservoir_batch_summary(exactReservoirBatch, "Exact reservoir check across retained top candidates:");
    if (summary.exactTargetFullBalancedDeck) {
        print_targeted_full_balanced_deck_summary(summary, modules);
    } else if (summary.exactTargetPieceCards > 0) {
        std::cout << "  Targeted exact reservoir tier:" << std::endl;
        std::cout << "    requested piece-cards=" << summary.exactTargetPieceCards << '/'
                  << summary.exactTargetPieceCards << std::endl;
        std::cout << "    exact search budget: up to " << summary.exactMaxPieceCards << '/'
                  << summary.exactMaxPieceCards << " piece cards, state-cap=" << summary.exactStateCap
                  << std::endl;
        std::cout << "    matching inventory-valid primitive cycles seen: " << summary.exactTargetMatches
                  << std::endl;
        std::cout << "    retained targeted candidates: " << summary.exactTargetCycles.size() << std::endl;
        if (summary.exactTargetCycles.empty()) {
            std::cout << "    exact status: no matching candidates retained for this tier" << std::endl;
        } else {
            const ExactReservoirBatchSummary exactTargetBatch =
                evaluate_exact_small_reservoir_batch(summary.exactTargetCycles, modules, summary.pickupOrder,
                                                     summary.exactTopK, summary.exactMaxPieceCards,
                                                     summary.exactStateCap);
            print_exact_reservoir_batch_summary(exactTargetBatch, "Targeted exact reservoir results:");
        }
    }
    if (sketch.valid && sketch.exactPeriodMultiplier > 1) {
        std::cout << "    exact full-deck loop period: "
                  << (explainedCandidate.moduleIndices.size() * sketch.exactPeriodMultiplier) << " tricks"
                  << std::endl;
    }
    print_synthesized_cycle_deck_sketch(sketch);
    print_cycle_trace(explainedCandidate, modules);
}

void print_scan_summary(const ScanSummary& summary, const std::vector<RelativeModule>& modules) {
    print_plain_language_scan_summary(summary);
    std::cout << "Pickup order: " << pickup_order_name(summary.pickupOrder) << std::endl;
    std::cout << "Combination scan count: " << summary.tested << std::endl;
    std::cout << "Total step attempts: " << summary.totalSteps << std::endl;
    std::cout << "Total accepted tricks: " << summary.totalTricks << std::endl;
    std::cout << "Infinite trajectories: " << summary.infinite << std::endl;
    std::cout << std::fixed << std::setprecision(3)
              << "Scan elapsed: " << summary.scanElapsedSeconds << " s" << std::endl;
    std::cout << std::fixed << std::setprecision(3)
              << "Total elapsed: " << summary.totalElapsedSeconds << " s" << std::endl;
    std::cout << std::fixed << std::setprecision(1)
              << "Combinations per second: " << summary.combinationsPerSecond << std::endl;
    std::cout << "GPU memory headroom: " << bytes_to_string(summary.capacity.freeBytes) << " free / "
              << bytes_to_string(summary.capacity.totalBytes) << " total (" << std::fixed << std::setprecision(1)
              << summary.capacity.freePercent << "%)" << std::endl;
    std::cout << "Scaling headroom: ~" << summary.capacity.maxResultSlots << " result slots, about "
              << std::fixed << std::setprecision(1) << summary.capacity.batchMultiplier
              << "x the current batch buffer (" << bytes_to_string(summary.capacity.batchBytes) << ")"
              << std::endl;
    std::cout << "Top longest trajectories:" << std::endl;
    for (std::size_t index = 0; index < summary.topResults.size(); ++index) {
        const CombinationResult& result = summary.topResults[index];
        std::cout << std::setw(2) << (index + 1) << ". combo=" << result.combinationId << " seed=0x" << std::hex
                  << result.combinationSeed << std::dec << " steps=" << result.steps
                  << " tricks=" << result.tricks
                  << " stop=" << stop_reason_label(result.stopReason) << " "
                  << state_to_string(result.finalState) << std::endl;
    }

    if (!summary.topResults.empty()) {
        print_frontier_analysis(analyze_frontier(summary.topResults.front().finalState, modules, summary.pickupOrder),
                                summary.topResults.front().finalState);
        const CombinationResult& result = summary.topResults.front();
        std::cout << "Best combination trace:" << std::endl;
        std::cout << "  combo=" << result.combinationId << " seed=0x" << std::hex << result.combinationSeed
                  << std::dec << " steps=" << result.steps << " tricks=" << result.tricks
                  << " stop=" << stop_reason_label(result.stopReason) << std::endl;
        print_combination_trace(result, modules, summary.pickupOrder);
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto commandStartedAt = std::chrono::steady_clock::now();
    const Options options = parse_options(argc, argv);
    if (options.runPickupRegressionDemo) {
        return run_pickup_regression_demo() ? 0 : 1;
    }
    const std::vector<RelativeModule> modules = generate_modules(options.maxModuleDepth, options.maxModuleCards);
    if (modules.empty()) {
        std::cerr << "No trick modules generated; raise --max-module-cards or --max-module-depth." << std::endl;
        return 1;
    }

    if (options.printModules) {
        print_module_table(modules);
    }

    if (options.cycleSearchDepth > 0) {
        std::cout << "Generated modules: " << modules.size() << std::endl;
        print_cycle_search_summary(run_cycle_piece_search(modules, options), modules);
        return 0;
    }

    DeviceContext device = make_device_context(modules, options.hashSlots);

    if (options.combinationScanCount > 0) {
        std::cout << "Generated modules: " << modules.size() << std::endl;
        ScanSummary summary = run_combination_scan(device, options);
        summary.totalElapsedSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - commandStartedAt).count();
        print_scan_summary(summary, modules);
        release_device_context(device);
        return 0;
    }

    std::vector<SearchState> stack;
    stack.push_back(build_terminal_sink());

    SearchState best = stack.back();
    bool foundGoal = false;
    SearchState goal{};
    int potentialLoops = 0;

    for (int expansion = 0; expansion < options.maxExpansions && !stack.empty(); ++expansion) {
        SearchState current = stack.back();
        stack.pop_back();
        if (better_state(current, best)) {
            best = current;
        }
        if (is_goal_state(current)) {
            foundGoal = true;
            goal = current;
            break;
        }

        std::vector<KernelResult> rawChildren = get_predecessors(device, current, options.pickupOrder);
        std::vector<SearchState> children;
        children.reserve(rawChildren.size());
        for (const KernelResult& result : rawChildren) {
            if (!result.valid) {
                continue;
            }
            potentialLoops += result.loopHit != 0;
            children.push_back(result.state);
        }
        std::sort(children.begin(), children.end(), [](const SearchState& lhs, const SearchState& rhs) {
            return better_state(lhs, rhs);
        });
        if (static_cast<int>(children.size()) > options.childLimit) {
            children.resize(options.childLimit);
        }
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
            stack.push_back(*it);
        }
    }

    std::cout << "Generated modules: " << modules.size() << std::endl;
    std::cout << "Pickup order: " << pickup_order_name(options.pickupOrder) << std::endl;
    std::cout << "Potential loop hits: " << potentialLoops << std::endl;
    if (foundGoal) {
        std::cout << "Goal state reached." << std::endl;
        std::cout << state_to_string(goal) << std::endl;
    } else {
        std::cout << "Best state reached:" << std::endl;
        std::cout << state_to_string(best) << std::endl;
    }

    if (options.runEigenDemo) {
        const std::vector<float> eigenVector = run_eigen_demo(modules, options.eigenIterations);
        std::vector<int> ordering(modules.size());
        for (std::size_t index = 0; index < ordering.size(); ++index) {
            ordering[index] = static_cast<int>(index);
        }
        std::sort(ordering.begin(), ordering.end(), [&](const int lhs, const int rhs) {
            return eigenVector[lhs] > eigenVector[rhs];
        });

        std::cout << "Top steady-state module weights:" << std::endl;
        const int limit = std::min<int>(5, ordering.size());
        for (int rank = 0; rank < limit; ++rank) {
            const int moduleIndex = ordering[rank];
            std::cout << std::fixed << std::setprecision(4) << eigenVector[moduleIndex] << "  "
                      << module_to_string(modules[moduleIndex]) << std::endl;
        }
    }

    release_device_context(device);
    return 0;
}